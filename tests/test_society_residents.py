"""Pool routing tests use labelled fake workers; no native inference occurs."""
import concurrent.futures
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from society.residents import InferenceError, ResidentPoolAdapter, ResidentRouteError


def messages(actor="a01"):
    return [{"role": "system", "content": "Authored test fixture, not model inference."},
            {"role": "user", "content": json.dumps({"current_observation": {"agent": {"id": actor}}})}]


class FakeProcess:
    def __init__(self, pid):
        self.pid, self.returncode = pid, None

    def poll(self):
        return self.returncode


class FakeWorker:
    """Deliberately authored fixture whose outputs must never count as models."""
    instances = []
    fail_start = None
    fail_close_once = None
    on_generate = None

    def __init__(self, model_id, **settings):
        self.model_id, self.settings = model_id, copy.deepcopy(settings)
        self.process = None
        self.calls, self.token_calls = [], []
        self.closed = 0
        self.last_result = None
        self.__class__.instances.append(self)

    @property
    def metadata(self):
        return {"backend": "labelled_fake_worker", "model": {"id": "authored-test-" + self.model_id},
                "runtime": {"tag": "no-native-runtime"}}

    def start(self):
        self.process = FakeProcess(101 if self.model_id == "lfm" else 202)
        if self.model_id == self.fail_start:
            raise RuntimeError("authored startup failure")
        return self

    def close(self):
        self.closed += 1
        if self.model_id == self.fail_close_once and self.closed == 1:
            raise RuntimeError("authored close failure")
        if self.process is not None:
            self.process.returncode = -15

    def count_tokens(self, prompt):
        self.token_calls.append(copy.deepcopy(prompt))
        return 101 if self.model_id == "lfm" else 202

    def generate(self, prompt, **settings):
        self.calls.append({"messages": copy.deepcopy(prompt), **copy.deepcopy(settings)})
        if self.on_generate is not None:
            self.on_generate(self, prompt, settings)
        self.last_result = {"backend": "labelled_fake_worker", "model": {"id": "authored-test-" + self.model_id},
                            "model_generated": False, "model_output_received": False,
                            "origin": "authored_unit_test_fixture", "rss_bytes": self.process.pid,
                            "raw_text": "authored fixture", "native_request": copy.deepcopy(settings)}
        return self.last_result


class ResidentPoolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        FakeWorker.instances = []
        FakeWorker.fail_start = FakeWorker.fail_close_once = FakeWorker.on_generate = None
        self.worker_patch = patch("society.residents.ResidentLlamaAdapter", FakeWorker)
        self.worker_patch.start()
        self.addCleanup(self.worker_patch.stop)
        self.usage_patch = patch("society.residents.process_usage", side_effect=lambda pid: {
            "pid": pid, "rss_bytes": pid * 10, "pss_bytes": pid * 8,
            "peak_rss_bytes": pid * 12, "cpu_seconds": 0})
        self.usage_patch.start()
        self.addCleanup(self.usage_patch.stop)

    def pool(self, **kwargs):
        return ResidentPoolAdapter({"a01": "lfm", "a02": "sprocket", "a03": "lfm", "a04": "sprocket"},
                                   log_dir=self.temp.name, **kwargs)

    def test_exact_two_residents_and_correct_family_tokenizer(self):
        with self.pool() as pool:
            self.assertEqual(len(FakeWorker.instances), 2)
            self.assertEqual(pool.resident_count, 2)
            self.assertEqual(pool.count_tokens(messages("a01")), 101)
            self.assertEqual(pool.count_tokens(messages("a04")), 202)
            meta = pool.metadata
            self.assertEqual(meta["started_process_count"], 2)
            self.assertEqual(meta["resident_processes"], 2)
            self.assertEqual(meta["logical_resident_count"], 4)
            self.assertEqual(meta["context_tokens_per_slot"], 2048)
            self.assertFalse(meta["cache_prompt"])
            for worker in FakeWorker.instances:
                self.assertEqual(worker.settings["slots"], 1)
                self.assertFalse(worker.settings["cache_prompt"])
            meta["routes"]["a01"] = "sprocket"
            self.assertEqual(pool.routes["a01"], "lfm")
        self.assertTrue(all(w.closed == 1 for w in FakeWorker.instances))

    def test_child_record_and_schema_are_preserved_with_separate_aggregate(self):
        default = {"type": "object", "title": "authored static fixture"}
        override = {"type": "object", "title": "authored per-turn fixture"}
        with self.pool(json_schema=default) as pool:
            first = pool.generate(messages("a04"), seed=7, json_schema_override=override)
            second = pool.generate(messages("a01"), seed=8)
            sp, lf = pool._workers["sprocket"], pool._workers["lfm"]
            self.assertEqual({k: v for k, v in first.items() if k != "resident_route"}, sp.last_result)
            self.assertEqual(first["rss_bytes"], 202)
            self.assertEqual(first["resident_route"]["aggregate_usage_after"]["aggregate_rss_bytes"], 3030)
            self.assertEqual(first["resident_route"]["aggregate_usage_after"]["aggregate_pss_bytes"], 2424)
            self.assertEqual(first["resident_route"]["family"], "sprocket")
            self.assertEqual(second["resident_route"]["family"], "lfm")
            self.assertEqual(sp.calls[0]["json_schema_override"], override)
            self.assertIsNone(lf.calls[0]["json_schema_override"])
            default["title"] = "caller mutated"
            exposed = pool.json_schema
            exposed["title"] = "reader mutated"
            self.assertEqual(pool.json_schema["title"], "authored static fixture")
            self.assertEqual(lf.settings["json_schema"], sp.settings["json_schema"])

    def test_missing_unknown_duplicate_or_invalid_route_has_no_fallback(self):
        bad = [messages("a99"), [{"role": "user", "content": "{}"}],
               [{"role": "assistant", "content": messages()[1]["content"]}],
               [{"role": "user", "content": '{"current_observation":{"agent":{"id":"a01","id":"a02"}}}'}],
               [{"role": "user", "content": '{"current_observation":{"agent":{"id":NaN}}}'}]]
        with self.pool() as pool:
            for prompt in bad:
                with self.subTest(prompt=prompt), self.assertRaises(ResidentRouteError):
                    pool.generate(prompt, seed=1)
            self.assertFalse(any(w.calls or w.token_calls for w in FakeWorker.instances))
        with self.assertRaises(ValueError):
            ResidentPoolAdapter({})
        with self.assertRaises(ValueError):
            ResidentPoolAdapter({"a01": "unadmitted"})
        with self.assertRaises(ValueError):
            self.pool(context=4096)

    def test_start_failure_cleans_both_started_processes_without_fallback(self):
        FakeWorker.fail_start = "sprocket"
        pool = self.pool()
        with self.assertRaisesRegex(RuntimeError, "startup failure"):
            pool.start()
        self.assertTrue(all(w.closed == 1 for w in FakeWorker.instances))
        self.assertTrue(all(w.process.poll() == -15 for w in FakeWorker.instances))
        self.assertEqual(pool.metadata["started_process_count"], 2)
        self.assertEqual(pool.metadata["qualified_worker_count"], 1)
        self.assertEqual(pool.metadata["resident_processes"], 0)
        with self.assertRaises(InferenceError):
            pool.generate(messages(), seed=1)
        lifecycle = [json.loads(l) for l in (Path(self.temp.name) / "resident-pool-lifecycle.jsonl").read_text().splitlines()]
        self.assertEqual(lifecycle[-1]["event"], "startup_failed")

    def test_cleanup_attempts_every_worker_and_can_retry_failed_close(self):
        FakeWorker.fail_close_once = "sprocket"
        pool = self.pool().start()
        with self.assertRaises(InferenceError):
            pool.close()
        self.assertEqual(pool._workers["lfm"].process.poll(), -15)
        self.assertIsNone(pool._workers["sprocket"].process.poll())
        with self.assertRaises(InferenceError):
            pool.start()
        pool.close()
        self.assertEqual(pool._workers["sprocket"].process.poll(), -15)

    def test_queued_call_freezes_actor_prompt_and_override(self):
        prompt, override = messages("a01"), {"title": "first actor"}
        with self.pool() as pool, concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            queued = threading.Event()
            original_lock, main_thread = pool._lock, threading.get_ident()
            class QueueSignal:
                def __enter__(self):
                    if threading.get_ident() != main_thread:
                        queued.set()
                    original_lock.acquire()
                def __exit__(self, *args):
                    original_lock.release()
            pool._lock = QueueSignal()
            with pool._lock:
                future = executor.submit(pool.generate, prompt, seed=1, json_schema_override=override)
                self.assertTrue(queued.wait(2))
                prompt[1]["content"] = messages("a02")[1]["content"]
                override["title"] = "later caller mutation"
            result = future.result(timeout=2)
            self.assertEqual(result["resident_route"]["actor_id"], "a01")
            self.assertEqual(pool._workers["lfm"].calls[0]["messages"], messages("a01"))
            self.assertFalse(pool._workers["sprocket"].calls)
            self.assertEqual(pool._workers["lfm"].calls[0]["json_schema_override"], {"title": "first actor"})

    def test_global_lock_prevents_parallel_calls_across_families(self):
        first_inside, release_first, second_routed = threading.Event(), threading.Event(), threading.Event()
        active, peak = [0], [0]
        def on_generate(worker, _prompt, _settings):
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            if worker.model_id == "lfm":
                first_inside.set()
                if not release_first.wait(2):
                    raise AssertionError("authored fixture release timed out")
            active[0] -= 1
        FakeWorker.on_generate = staticmethod(on_generate)
        with self.pool() as pool, concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            original = pool._route
            def observe_route(value):
                result = original(value)
                if result[1] == "a02":
                    second_routed.set()
                return result
            pool._route = observe_route
            first = executor.submit(pool.generate, messages("a01"), seed=1)
            self.assertTrue(first_inside.wait(2))
            second = executor.submit(pool.generate, messages("a02"), seed=2)
            try:
                self.assertTrue(second_routed.wait(2))
                self.assertFalse(pool._workers["sprocket"].calls)
            finally:
                release_first.set()
            first.result(timeout=2)
            second.result(timeout=2)
            self.assertEqual(peak[0], 1)

    def test_child_exception_is_recorded_and_never_routed_to_other_family(self):
        def fail(_worker, _prompt, _settings):
            raise RuntimeError("authored generation exception")
        FakeWorker.on_generate = staticmethod(fail)
        with self.pool() as pool:
            with self.assertRaisesRegex(RuntimeError, "generation exception"):
                pool.generate(messages("a02"), seed=1)
            self.assertFalse(pool._workers["lfm"].calls)
            self.assertEqual(pool.metadata["raised_pool_calls"], 1)
        records = [json.loads(l) for l in (Path(self.temp.name) / "resident-pool-lifecycle.jsonl").read_text().splitlines()]
        error = next(r for r in records if r["event"] == "generate_raised")
        self.assertEqual(error["actor_id"], "a02")
        self.assertEqual(error["family"], "sprocket")


if __name__ == "__main__":
    unittest.main()
