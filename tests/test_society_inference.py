"""Synthetic protocol tests; no fixture reply counts as model behaviour."""
import json
import hashlib
import os
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from society.inference import InferenceError, ResidentLlamaAdapter, process_usage, _verify_runtime


class FakeProcess:
    pid = os.getpid()
    returncode = None
    def poll(self):
        return self.returncode
    def terminate(self):
        self.returncode = -15
    def kill(self):
        self.returncode = -9
    def wait(self, timeout=None):
        return self.returncode


def fake_adapter(context=1024, slots=1):
    adapter = ResidentLlamaAdapter(context=context, slots=slots)
    adapter.process = FakeProcess()
    adapter._started = True
    adapter._metadata = {"model": {"id": "synthetic-unit-fixture"}, "runtime": {}}
    def prepare(messages):
        ids = [ord(char) for char in messages[0]["content"]]
        return {"rendered_prompt": messages[0]["content"], "prompt_token_ids": ids, "prompt_tokens": len(ids)}
    adapter._prepare = prepare
    return adapter


class InferenceTests(unittest.TestCase):
    def test_schema_override_is_local_to_each_concurrent_call_and_archived_exactly(self):
        adapter = fake_adapter(slots=2)
        baseline = {"type": "object", "properties": {"action": {"const": "wait"}}}
        adapter.json_schema = json.loads(json.dumps(baseline))
        first = {"const": {"action": "move", "target": "forest"}}
        second = {"const": {"action": "gather", "resource": "wood", "amount": 1}}
        def http(path, payload):
            expected = first if payload["seed"] == 1 else second if payload["seed"] == 2 else baseline
            self.assertEqual(payload["json_schema"], expected)
            time.sleep(.01)
            self.assertEqual(payload["json_schema"], expected)
            response = {"content": '{"action":"wait"}', "tokens_predicted": 5, "stop_type": "eos"}
            return {"status": 200, "response": response, "raw_response_body": json.dumps(response), "elapsed_seconds": .01}
        adapter._http = http
        messages = [{"role": "user", "content": "fixture"}]
        got = adapter.generate_many([{"messages": messages, "seed": 1, "json_schema_override": first},
                                     {"messages": messages, "seed": 2, "json_schema_override": second}], max_workers=2)
        first["const"]["target"] = "later mutation"
        self.assertEqual(got["results"][0]["request"]["effective_json_schema"]["const"]["target"], "forest")
        self.assertTrue(all(row["request"]["grammar_override_applied"] for row in got["results"]))
        self.assertEqual(adapter.json_schema, baseline)
        final = adapter.generate(messages, seed=3)
        self.assertFalse(final["request"]["grammar_override_applied"])
        self.assertEqual(final["native_request"]["json_schema"], baseline)
        self.assertNotEqual(got["results"][0]["request"]["effective_json_schema_sha256"],
                            got["results"][1]["request"]["effective_json_schema_sha256"])

    def test_per_slot_context_never_extrapolates_pinned_sprocket(self):
        self.assertEqual(ResidentLlamaAdapter("sprocket").context, 2048)
        self.assertEqual(ResidentLlamaAdapter("lfm").context, 4096)
        self.assertEqual(ResidentLlamaAdapter("sprocket", context=2048, slots=2).context, 2048)
        with self.assertRaisesRegex(ValueError, "declared position limit"):
            ResidentLlamaAdapter("sprocket", context=4096)

    def test_context_overflow_is_archived_without_hidden_truncation_or_generation(self):
        adapter = fake_adapter(context=256)
        with patch.object(adapter, "_http") as http:
            row = adapter.generate([{"role": "user", "content": "x" * 230}], seed=1, max_tokens=40)
        http.assert_not_called()
        self.assertEqual(row["finish_reason"], "context_budget_exceeded")
        self.assertEqual(len(row["prompt_token_ids"]), 230)
        self.assertEqual(row["raw_text"], "")
        self.assertIsNotNone(row["error"])

    def test_exact_native_tokens_and_raw_response_survive_derived_extraction(self):
        adapter = fake_adapter()
        raw = ' {"content":" bad JSON ","tokens_predicted":3,"stop_type":"limit"} '
        def http(path, payload):
            self.assertEqual(path, "/completion")
            self.assertEqual(payload["prompt"], [104, 105])
            self.assertFalse(payload["cache_prompt"])
            return {"status": 200, "raw_response_body": raw, "response": json.loads(raw), "elapsed_seconds": .01}
        adapter._http = http
        row = adapter.generate([{"role": "user", "content": "hi"}], seed=9, max_tokens=4)
        self.assertEqual(row["raw_text"], " bad JSON ")
        self.assertEqual(row["raw_response_body"], raw)
        self.assertEqual(row["finish_reason"], "length")
        self.assertEqual(row["request"]["seed"], 9)
        self.assertFalse(row["request"]["grammar_constrained"])

    def test_http_failure_preserved_without_scripted_action_fallback(self):
        adapter = fake_adapter()
        adapter._http = lambda *args: {"status": 500, "raw_response_body": "server failed",
                                      "response": None, "elapsed_seconds": .01}
        row = adapter.generate([{"role": "user", "content": "hello"}], seed=3)
        self.assertEqual(row["raw_response_body"], "server failed")
        self.assertEqual(row["raw_text"], "")
        self.assertEqual(row["finish_reason"], "error")
        self.assertIsNotNone(row["error"])
        self.assertNotIn("action", row)

    def test_worker_death_records_exit_code_and_append_only_shutdown_receipt(self):
        adapter = fake_adapter()
        def failed_request(*args):
            adapter.process.returncode = -9
            raise ConnectionResetError("synthetic child disappeared")
        adapter._http = failed_request
        with tempfile.TemporaryDirectory() as tmp:
            adapter.log_path = Path(tmp) / "lfm-1234-server.log"
            row = adapter.generate([{"role": "user", "content": "hello"}], seed=3)
            self.assertEqual(row["resident_returncode"], -9)
            self.assertFalse(row["resident_alive_after_request"])
            adapter.close()
            receipt = adapter.log_path.with_name("lfm-1234-shutdown.json")
            original = receipt.read_bytes()
            got = json.loads(original)
            self.assertEqual(got["child_returncode_before_cleanup"], -9)
            self.assertFalse(got["termination_requested_by_adapter"])
            adapter.close()
            self.assertEqual(receipt.read_bytes(), original)

    def test_shared_resident_queue_preserves_per_agent_requests(self):
        adapter = fake_adapter()
        active = {"value": 0, "peak": 0}
        lock = threading.Lock()
        def http(path, payload):
            with lock:
                active["value"] += 1
                active["peak"] = max(active["value"], active["peak"])
            time.sleep(.01)
            with lock:
                active["value"] -= 1
            response = {"content": str(payload["seed"]), "tokens_predicted": 1, "stop_type": "eos"}
            return {"status": 200, "response": response, "raw_response_body": json.dumps(response), "elapsed_seconds": .01}
        adapter._http = http
        requests = [{"messages": [{"role": "user", "content": "agent-" + str(index)}], "seed": index}
                    for index in range(8)]
        got = adapter.generate_many(requests, max_workers=4)
        self.assertEqual([row["raw_text"] for row in got["results"]], [str(index) for index in range(8)])
        self.assertEqual(active["peak"], 1)
        self.assertEqual(got["maximum_inflight_requests_observed"], 1)
        self.assertEqual(len({row["call_index"] for row in got["results"]}), 8)
        self.assertGreater(max(row["queue_seconds"] for row in got["results"]), .005)

    def test_independent_slots_allow_measured_request_overlap(self):
        adapter = fake_adapter(slots=2)
        def http(path, payload):
            self.assertNotIn("id_slot", payload)
            time.sleep(.01)
            response = {"content": "x", "tokens_predicted": 1, "stop_type": "eos"}
            return {"status": 200, "response": response, "raw_response_body": json.dumps(response), "elapsed_seconds": .01}
        adapter._http = http
        got = adapter.generate_many([{"messages": [{"role": "user", "content": "x"}], "seed": n}
                                     for n in range(4)], max_workers=4)
        self.assertEqual(got["maximum_inflight_requests_observed"], 2)

    def test_invalid_decode_bounds_fail_before_any_generation(self):
        adapter = fake_adapter()
        for kwargs in ({"seed": -1}, {"seed": True}, {"seed": 1, "max_tokens": 0},
                       {"seed": 1, "temperature": float("nan")}, {"seed": 1, "top_p": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                adapter.generate([{"role": "user", "content": "x"}], **kwargs)

    def test_no_unknown_model_admission_and_no_missing_prompt_fields(self):
        with self.assertRaises(ValueError):
            ResidentLlamaAdapter("remote-large-model")
        with self.assertRaises(ValueError):
            ResidentLlamaAdapter(checkpoint_min_step=-1)
        with self.assertRaises(ValueError):
            ResidentLlamaAdapter(context_checkpoints=33)
        for messages in ([], [{"role": "admin", "content": "x"}], [{"role": "user"}],
                         [{"role": "user", "content": "x", "extra": 1}]):
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                ResidentLlamaAdapter._check_messages(messages)

    def test_usage_has_current_rss_and_cpu_accounting_when_proc_available(self):
        if not Path("/proc/self/status").exists():
            self.skipTest("Linux /proc unavailable")
        usage = process_usage(os.getpid())
        self.assertGreater(usage["rss_bytes"], 0)
        self.assertGreaterEqual(usage["peak_rss_bytes"], usage["rss_bytes"])
        self.assertGreaterEqual(usage["cpu_seconds"], 0)

    def test_preflight_memo_is_keyed_by_complete_messages_and_preserves_raw_exchange(self):
        adapter = ResidentLlamaAdapter(context=1024)
        adapter._started = True
        adapter.process = FakeProcess()
        counts = {"/apply-template": 0, "/tokenize": 0, "/completion": 0}
        def http(path, payload):
            counts[path] += 1
            if path == "/apply-template":
                response = {"prompt": payload["messages"][0]["content"]}
            elif path == "/tokenize":
                response = {"tokens": [ord(char) for char in payload["content"]]}
            else:
                response = {"content": "".join(chr(token) for token in payload["prompt"]),
                            "tokens_predicted": 1, "stop_type": "eos"}
            return {"status": 200, "response": response, "raw_response_body": json.dumps(response), "elapsed_seconds": .001}
        adapter._http = http
        a = [{"role": "user", "content": "private-a"}]
        b = [{"role": "user", "content": "private-b"}]
        adapter.count_tokens(a)
        first = adapter.generate(a, seed=1)
        second = adapter.generate(b, seed=1)
        replay = adapter.generate(a, seed=1)
        self.assertEqual([first["raw_text"], second["raw_text"], replay["raw_text"]], ["private-a", "private-b", "private-a"])
        self.assertEqual(counts, {"/apply-template": 2, "/tokenize": 2, "/completion": 3})
        self.assertTrue(first["preflight_cache_hit"])
        self.assertTrue(replay["preflight_cache_hit"])
        self.assertEqual(first["template_exchange"], replay["template_exchange"])

    def test_malformed_native_template_body_retained_without_error_message_truncation(self):
        adapter = ResidentLlamaAdapter()
        adapter._started = True
        adapter.process = FakeProcess()
        raw = "failure!" * 1000
        adapter._http = lambda *args, **kwargs: {"status": 500, "raw_response_body": raw, "response": None}
        row = adapter.generate([{"role": "user", "content": "x"}], seed=1)
        self.assertEqual(row["failed_exchange"]["raw_response_body"], raw)
        self.assertFalse(row["generation_requested"])
        self.assertFalse(row["model_output_received"])

    def test_runtime_archive_and_extracted_library_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / "pinned-runtime"
            runtime.mkdir()
            executable = runtime / "llama-server"
            library = runtime / "libllama.so"
            executable.write_bytes(b"synthetic-test-executable")
            library.write_bytes(b"synthetic-test-library")
            archive = root / "runtime.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                bundle.add(runtime, arcname=runtime.name)
            pin = hashlib.sha256(archive.read_bytes()).hexdigest()
            self.assertTrue(_verify_runtime(archive, executable, pin)["actual_runtime_files_verified"])
            library.write_bytes(b"modified")
            with self.assertRaises(InferenceError):
                _verify_runtime(archive, executable, pin)
            with self.assertRaises(InferenceError):
                _verify_runtime(archive, executable, "0" * 64)


if __name__ == "__main__":
    unittest.main()
