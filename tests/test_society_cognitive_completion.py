"""Authored software witnesses for SOCIETY-002; no fixture is model inference."""
import base64
import concurrent.futures
import copy
import hashlib
import http.client
import io
import json
import threading
import unittest
import urllib.error
from unittest.mock import patch

from society.cognition import build_prompt, grounding_brief
from society.inference import ProtocolError, ResidentLlamaAdapter
from society.world import World


class FakeProcess:
    pid = 999999
    returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode


class FakeHTTPResponse:
    status = 200

    def __init__(self, wire):
        self.wire = wire

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        if isinstance(self.wire, Exception):
            raise self.wire
        return self.wire


def adapter_fixture():
    adapter = ResidentLlamaAdapter(context=1024)
    adapter.port = 12345
    adapter.process = FakeProcess()
    adapter._started = True
    adapter._metadata = {"model": {"id": "authored-software-test"}, "runtime": {}}
    adapter._prepare = lambda messages: {
        "prompt_token_ids": [ord(c) for c in messages[0]["content"]],
        "prompt_tokens": len(messages[0]["content"]),
        "rendered_prompt": messages[0]["content"],
    }
    return adapter


class GroundingPresentationTests(unittest.TestCase):
    def setUp(self):
        self.world = World.from_scenario("commons", seed=104729, population=4)
        self.view = self.world.observe("a01")
        self.memories = self.world.memory_for("a01")

    def test_original_prompt_bytes_are_retained_for_original_population(self):
        # Captured from b33a4884 cognition.py on the unchanged public commons.
        expected = {
            ("explicit_v1", "minimal"): "025e5c9d21b395c1bd162e72f8213db162e0c334ac73539afc5b1622df2f7739",
            ("explicit_v1", "episodic"): "d371e964a58807c9b5f9d7193bcb0834cb31a8b7151104da9be65a76c2c35251",
            ("explicit_v1", "situated"): "a3f21ad3865476b85d5395ed82ff0b52b67dd440e4d66421ffb0a33e089b3eee",
            ("compact_v2", "minimal"): "ed82b0130c72f39b48c2234c239ee2943f6312132c18ed754791d88fd730e2d3",
            ("compact_v2", "episodic"): "ae86ed32fcc48410afe97f93842c712da737a03f1e3f8805ad3acc7e09dc418c",
            ("compact_v2", "situated"): "b7db9c7f6c57881ff6eb79a98a6e0ff3afb13e1931293f6824adb1554ad65176",
        }
        for (style, configuration), digest in expected.items():
            with self.subTest(style=style, configuration=configuration):
                packet = build_prompt(self.view, self.memories, configuration,
                                      prompt_style=style, memory_projection="compact_v1")
                self.assertEqual(packet["prompt_sha256"], digest)

    def test_brief_uses_only_named_public_fields_and_does_not_rank_choices(self):
        before = copy.deepcopy(self.view)
        packet = grounding_brief(self.view)
        brief = packet["brief"]
        self.assertEqual(brief["move_target_ids"], self.view["location"]["neighbors"])
        self.assertEqual(brief["other_visible_resident_ids"], [a["id"] for a in self.view["visible_agents"]])
        self.assertEqual(brief["local_project_ids"], [p["id"] for p in self.view["location"]["projects"]])
        self.assertEqual(brief["hunger_reduction_per_food_consumed"], self.view["limits"]["food_restore"])
        changed = copy.deepcopy(self.view)
        changed["agent"]["objectives"] = [{"kind": "authored-conflicting-goal"}]
        changed["agent"]["inventory"]["food"] += 1
        changed["agent"]["needs"]["hunger"] += 5
        changed["unexposed_global_truth"] = {"secret_stock": 1000000}
        self.assertEqual(grounding_brief(changed)["brief"], brief)
        self.assertFalse(packet["receipt"]["action_ranking"])
        self.assertFalse(packet["receipt"]["ground_truth_access"])
        self.assertEqual(self.view, before)
        brief["move_target_ids"].append("mutated")
        self.assertEqual(self.view, before)

    def test_grounded_presentation_does_not_restore_ablated_information(self):
        packet = build_prompt(self.view, self.memories, identity_neutral=True,
                              memory_disabled=True, prompt_style="grounded_v3")
        payload = json.loads(packet["messages"][-1]["content"])
        self.assertEqual(payload["retrieved_memory"], [])
        self.assertNotIn("name", payload["current_observation"]["agent"])
        self.assertNotIn("persona", payload["current_observation"]["agent"])
        self.assertNotIn("beliefs", payload["current_observation"]["agent"])
        self.assertEqual(payload["grounding"], grounding_brief(packet["projected_observation"])["brief"])
        self.assertTrue(packet["retrieval"]["grounding_receipt"]["post_ablation_view_only"])
        sparse = {"agent": {"id": "a01"}, "location": {"id": "unknown"}}
        self.assertEqual(grounding_brief(sparse)["brief"], {"actor_id": "a01", "current_location_id": "unknown"})

    def test_each_budget_trial_binds_exact_candidate_and_keeps_current_brief(self):
        seen = []
        def count(messages):
            snapshot = copy.deepcopy(messages)
            seen.append(snapshot)
            return sum(len(row["content"]) for row in snapshot)
        bare = build_prompt(self.view, [], prompt_style="grounded_v3")
        packet = build_prompt(self.view, self.memories, prompt_style="grounded_v3",
                              count_tokens=count, max_prompt_tokens=bare["retrieval"]["prompt_chars"])
        self.assertEqual(packet["selected_memories"], [])
        trials = packet["retrieval"]["token_budget_trials"]
        self.assertEqual(len(trials), len(seen))
        self.assertGreater(len(trials), 1)
        for trial, messages in zip(trials, seen):
            encoded = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
            self.assertEqual(trial["messages_sha256"], hashlib.sha256(encoded).hexdigest())
            self.assertEqual(trial["tokens"], sum(len(row["content"]) for row in messages))
            self.assertEqual(trial["chars"], trial["tokens"])
            self.assertEqual(json.loads(messages[-1]["content"])["grounding"], grounding_brief(self.view)["brief"])
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            build_prompt(self.view, [], count_tokens=lambda messages: True)


class NativeCustodyTests(unittest.TestCase):
    def test_http_retains_exact_bytes_and_canonical_request(self):
        adapter = adapter_fixture()
        wire = ' {"content":"é","tokens_predicted":1,"stop_type":"eos"}\n'.encode()
        with patch("urllib.request.urlopen", return_value=FakeHTTPResponse(wire)) as opened:
            got = adapter._http("/completion", {"seed": 3, "prompt": [1, 2]})
        self.assertEqual(base64.b64decode(got["raw_response_body_base64"]), wire)
        self.assertEqual(got["raw_response_body_sha256"], hashlib.sha256(wire).hexdigest())
        self.assertEqual(got["raw_response_body_bytes"], len(wire))
        sent = opened.call_args.args[0].data
        self.assertEqual(got["request_body"].encode(), sent)
        self.assertEqual(got["request_body_sha256"], hashlib.sha256(sent).hexdigest())
        self.assertTrue(got["response_body_complete"])

    def test_malformed_utf8_duplicate_keys_and_overflow_remain_raw_failures(self):
        adapter = adapter_fixture()
        wires = [b'{"content":"\xff"}', b'{"content":"first","content":"second"}',
                 b'{"content":"ok","number":1e999}', b'{"content":"\\ud800"}']
        for wire in wires:
            with self.subTest(wire=wire), patch("urllib.request.urlopen", return_value=FakeHTTPResponse(wire)):
                got = adapter._http("/completion", {"prompt": [1]})
            self.assertIsNone(got["response"])
            self.assertEqual(base64.b64decode(got["raw_response_body_base64"]), wire)
            self.assertIn("json_decoding_error", got)
        failure = urllib.error.HTTPError("http://127.0.0.1", 500, "fixture", {}, io.BytesIO(b"\xfferror"))
        with patch("urllib.request.urlopen", side_effect=failure):
            got = adapter._http("/completion", {"prompt": [1]})
        self.assertEqual(got["status"], 500)
        self.assertEqual(base64.b64decode(got["raw_response_body_base64"]), b"\xfferror")

    def test_partial_response_and_timeout_keep_request_custody(self):
        for failure in [http.client.IncompleteRead(b'{"content":', 40), TimeoutError("authored timeout")]:
            adapter = adapter_fixture()
            with self.subTest(error=type(failure).__name__), patch(
                    "urllib.request.urlopen", return_value=FakeHTTPResponse(failure)):
                row = adapter.generate([{"role": "user", "content": "fixture"}], seed=8)
            failed = row["failed_exchange"]
            self.assertEqual(json.loads(failed["request_body"]), row["native_request"])
            self.assertFalse(failed["response_body_complete"])
            self.assertFalse(row["model_output_received"])
            if isinstance(failure, http.client.IncompleteRead):
                self.assertEqual(base64.b64decode(failed["raw_response_body_base64"]), failure.partial)
            else:
                self.assertEqual(row["finish_reason"], "timeout")
                self.assertFalse(row["resident_alive_after_request"])

    def test_queued_messages_and_retained_request_cannot_be_mutated_by_caller(self):
        adapter = adapter_fixture()
        response = {"content": '{"action":"wait"}', "tokens_predicted": 6, "stop_type": "eos"}
        adapter._http = lambda *args: {"status": 200, "response": response,
                                      "raw_response_body": json.dumps(response), "elapsed_seconds": .01}
        prompt = [{"role": "user", "content": "first-actor"}]
        entered = threading.Event()
        lock = threading.Semaphore(0)
        class SignallingLock:
            def __enter__(self):
                entered.set()
                lock.acquire()
            def __exit__(self, *args):
                lock.release()
        adapter._lock = SignallingLock()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(adapter.generate, prompt, seed=1)
            self.assertTrue(entered.wait(1))
            prompt[0]["content"] = "second-actor"
            lock.release()
            row = future.result(timeout=2)
        self.assertEqual(row["request"]["messages"][0]["content"], "first-actor")
        self.assertEqual(row["rendered_prompt"], "first-actor")
        prompt[0]["content"] = "third-actor"
        self.assertEqual(row["request"]["messages"][0]["content"], "first-actor")

    def test_invalid_native_token_metadata_never_becomes_a_zero_token_success(self):
        for predicted in [None, True, -1, 1.5, "6"]:
            adapter = adapter_fixture()
            response = {"content": '{"action":"wait"}', "tokens_predicted": predicted, "stop_type": "eos"}
            adapter._http = lambda *args: {"status": 200, "response": response,
                                          "raw_response_body": json.dumps(response), "elapsed_seconds": .01}
            with self.subTest(predicted=predicted):
                row = adapter.generate([{"role": "user", "content": "fixture"}], seed=1)
            self.assertTrue(row["model_output_received"])
            self.assertEqual(row["raw_text"], response["content"])
            self.assertEqual(row["raw_response"]["tokens_predicted"], predicted)
            self.assertEqual(row["finish_reason"], "protocol_error")
            self.assertIsNotNone(row["error"])

    def test_failed_tokenizer_retains_successful_template_and_attempted_messages(self):
        adapter = ResidentLlamaAdapter(context=1024)
        adapter.port = 12345
        prompt = [{"role": "user", "content": "authored fixture"}]
        def native(request, **kwargs):
            wire = (b'{"prompt":"authored rendered fixture"}' if request.full_url.endswith("/apply-template")
                    else b'{"tokens":[false]}')
            return FakeHTTPResponse(wire)
        with patch("urllib.request.urlopen", side_effect=native), self.assertRaises(ProtocolError) as raised:
            adapter._prepare_uncached(prompt)
        error = raised.exception
        self.assertEqual(error.exchange["path"], "/tokenize")
        self.assertEqual(error.preflight_context["attempted_messages"], prompt)
        self.assertEqual(error.preflight_context["template_exchange"]["path"], "/apply-template")
        self.assertEqual(error.preflight_context["rendered_prompt"], "authored rendered fixture")


class IndependentNativeAuditTests(unittest.TestCase):
    """Use real transport-serialization code around explicitly fake HTTP peers."""

    def native_record(self, completion):
        adapter = ResidentLlamaAdapter(context=1024)
        adapter.port = 12345
        adapter.process = FakeProcess()
        adapter._started = True
        adapter._metadata = {"backend": "local_pinned_llama_cpp",
                             "model": {"id": "authored-unit-peer-not-a-real-model"},
                             "runtime": {}, "json_schema": None,
                             "cache_prompt": False, "slots": 1}
        prompt = [{"role": "user", "content": "authored input"}]
        def native(request, **kwargs):
            if request.full_url.endswith("/apply-template"):
                return FakeHTTPResponse(b'{"prompt":"authored rendered input"}')
            if request.full_url.endswith("/tokenize"):
                return FakeHTTPResponse(b'{"tokens":[1,2]}')
            return FakeHTTPResponse(completion)
        with patch("urllib.request.urlopen", side_effect=native):
            generation = adapter.generate(prompt, seed=1, max_tokens=32, temperature=0, top_p=1)
        record = {"source_kind": "model", "actor_id": "a01", "generation": generation,
                  "request": {"messages": prompt, "seed": 1, "max_tokens": 32, "temperature": 0, "top_p": 1},
                  "retrieval": {"prompt_tokens": 2}}
        metadata = {"custody": {"schema": "society-custody-v2"}, "model": adapter.metadata}
        return record, metadata

    def test_independent_audit_accepts_success_and_complete_negative_protocol_custody(self):
        from society.custody import verify_native_record
        replies = [b'{"content":"{\\"action\\":\\"wait\\"}","tokens_predicted":6,"stop_type":"eos"}',
                   b'{"content":"{\\"action\\":\\"wait\\"}","tokens_predicted":false,"stop_type":"eos"}',
                   b'\xffinvalid utf8',
                   http.client.IncompleteRead(b'{"content":"valid-looking-prefix"}', 20)]
        for reply in replies:
            with self.subTest(reply=repr(reply)):
                record, metadata = self.native_record(reply)
                verify_native_record(record, metadata)

    def test_independent_audit_rejects_derived_output_rewrite_even_with_its_hash_updated(self):
        from society.custody import verify_native_record
        record, metadata = self.native_record(b'{"content":"{\\"action\\":\\"wait\\"}","tokens_predicted":6,"stop_type":"eos"}')
        record["generation"]["raw_text"] = '{"action":"gather","resource":"food","amount":3}'
        record["generation"]["raw_text_sha256"] = hashlib.sha256(record["generation"]["raw_text"].encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, "claimed model output"):
            verify_native_record(record, metadata)


if __name__ == "__main__":
    unittest.main()
