"""Adversarial custody tests. All generated responses here are authored fixtures."""
import base64
import concurrent.futures
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from society.campaign import claim_budget, continuation_contract
from society.custody import verify_http_exchange, verify_prompt_record
from society.records import (digest, iter_records, read_json, strict_json_loads,
                             verify_journal_chain)
from society.recovery import recover_run_checkpoint
from society.runner import run_experiment, verify_run
from society.scenarios import get_scenario
from society.world import World


class SyntheticAdapter:
    """Never used as a research model; explicit authored software fixture."""
    metadata = {"backend": "synthetic_unit_test_fixture", "model_id": "lfm",
                "model": {"id": "not-a-model"}, "runtime": {}}

    def count_tokens(self, messages):
        return 100

    def generate(self, messages, **settings):
        return {"raw_text": '{"action":"wait"}', "finish_reason": "stop", "error": None,
                "generation_requested": True, "model_output_received": True,
                "backend": "synthetic_unit_test_fixture", "completion_tokens": 4, "prompt_tokens": 100}


class CustodyTests(unittest.TestCase):
    def run_fixture(self, path, **overrides):
        settings = dict(run_id="custody-fixture", scenario=get_scenario(), seed=19,
                        population=2, rounds=2, adapter=SyntheticAdapter(), prompt_style="grounded_v3")
        settings.update(overrides)
        return run_experiment(path, **settings)

    def test_journal_chain_and_event_correspondence_recover_without_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.run_fixture(temp)
            journal = list(iter_records(temp, "requests"))
            self.assertEqual(8, len(journal))
            self.assertTrue(verify_journal_chain(journal, run_id="custody-fixture",
                                                header_sha256=digest(result["metadata"]))["verified"])
            verified = verify_run(temp)
            self.assertTrue(verified["journal"]["hash_chained"])
            self.assertEqual(4, verified["journal"]["applied_request_count"])
            self.assertTrue(verified["owned_prompt_attribution"])
            recovered = recover_run_checkpoint(temp)
            self.assertEqual(read_json(Path(temp) / "checkpoint.json"), recovered["checkpoint"])

    def test_deleted_request_journal_cannot_pass_complete_world_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            self.run_fixture(temp)
            for path in Path(temp).glob("requests-*.jsonl"):
                path.unlink()
            with self.assertRaisesRegex(ValueError, "complete request journal"):
                verify_run(temp)

    def test_mutating_raw_response_journal_rejects_even_if_events_are_untouched(self):
        with tempfile.TemporaryDirectory() as temp:
            self.run_fixture(temp)
            path = Path(temp) / "requests-00001.jsonl"
            rows = path.read_text().splitlines()
            changed = json.loads(rows[1])
            changed["generation"]["raw_text"] = '{"action":"consume","resource":"food","amount":1}'
            rows[1] = json.dumps(changed)
            path.write_text("\n".join(rows) + "\n")
            with self.assertRaisesRegex(ValueError, "journal hash mismatch"):
                verify_run(temp)

    def test_prompt_tampering_is_detected_independently_of_event_chain(self):
        with tempfile.TemporaryDirectory() as temp:
            result = self.run_fixture(temp)
            first = next(iter_records(temp))
            initial = World.from_scenario(get_scenario(), 19, 2)
            owned = initial.memory_for(first["actor_id"])
            verify_prompt_record(first, result["metadata"], owned)
            for label in ("privileged_fact", "memory_substitution", "changed_sampling"):
                with self.subTest(label=label):
                    changed = copy.deepcopy(first)
                    if label == "privileged_fact":
                        changed["request"]["messages"][0]["content"] += " Hidden remote food: 20."
                    elif label == "memory_substitution":
                        changed["retrieved_memories"][0]["content"] = "Fabricated memory."
                    else:
                        changed["request"]["seed"] += 1
                    with self.assertRaises(ValueError):
                        verify_prompt_record(changed, result["metadata"], owned)

    def test_ambiguous_json_and_noncontiguous_shards_fail_closed(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            with self.assertRaises(ValueError):
                strict_json_loads(text)
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "events-00002.jsonl").write_text('{"fixture":true}\n')
            with self.assertRaisesRegex(ValueError, "non-contiguous"):
                list(iter_records(temp))

    def exchange(self, wire):
        return {"schema": "society-native-http-exchange-v2", "request_body": "{}",
                "request_body_sha256": hashlib.sha256(b"{}").hexdigest(), "request_body_bytes": 2,
                "raw_response_body_base64": base64.b64encode(wire).decode(),
                "raw_response_body_sha256": hashlib.sha256(wire).hexdigest(), "raw_response_body_bytes": len(wire),
                "raw_response_body": wire.decode("utf-8", errors="replace"), "response": None}

    def test_partial_transport_and_invalid_utf8_remain_exact_negative_evidence(self):
        partial = self.exchange(b'{"content":"a valid-looking prefix"}')
        partial.update(response_body_complete=False, transport_error={"type": "IncompleteRead"})
        self.assertIsNone(verify_http_exchange(partial))
        invalid = self.exchange(b'\xff\xfe{"error":"native failure"}')
        self.assertIsNone(verify_http_exchange(invalid))
        changed = copy.deepcopy(invalid)
        changed["raw_response_body_base64"] = base64.b64encode(b"other bytes").decode()
        with self.assertRaisesRegex(ValueError, "byte hash/count"):
            verify_http_exchange(changed)

    def test_shared_budget_origin_is_atomic_and_cannot_be_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "budget.json"
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: claim_budget(path, 100, plan_sha256="a" * 64), range(8)))
            self.assertTrue(all(value == results[0] for value in results))
            with self.assertRaisesRegex(ValueError, "registered identity"):
                claim_budget(path, 101, plan_sha256="a" * 64)
            self.assertEqual(results[0], read_json(path))

    def test_continuation_preserves_treatment_and_terminal_population(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "parent"
            self.run_fixture(path, rounds=16, stop_when_all_incapacitated=True)
            header = read_json(path / "run.json")
            spec = {"run_id": "child", "continue_from_run_id": "custody-fixture", "seed": 19,
                    "population": 2, "scenario": "commons", "model": "lfm", "rounds": 16}
            contract = continuation_contract(path, spec, {}, runtime={}, cognition={}, generation={})
            self.assertFalse(contract["active"])
            self.assertTrue(contract["parent_run"]["same_dependent_society"])
            changed = {**spec, "memory_disabled": True}
            with self.assertRaisesRegex(ValueError, "changes parent treatment"):
                continuation_contract(path, changed, {}, runtime={}, cognition={}, generation={})


if __name__ == "__main__":
    unittest.main()
