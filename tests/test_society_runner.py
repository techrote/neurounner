"""End-to-end authority/custody regressions; adapters here are synthetic fixtures."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from society.archive import archive_runs, audit_archive
from society.records import iter_records, read_json, write_json
from society.runner import run_experiment, verify_run
from society.scenarios import get_scenario


class FixtureAdapter:
    metadata = {"backend": "synthetic_unit_test_fixture", "model": {"id": "not-a-model"}}

    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = 0

    def count_tokens(self, messages):
        return 100

    def generate(self, messages, **settings):
        self.calls += 1
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return {"raw_text": reply, "error": None, "finish_reason": "stop",
                "generation_requested": True, "model_output_received": True,
                "completion_tokens": 4, "prompt_tokens": 100, "latency_seconds": .01,
                "backend": "synthetic_unit_test_fixture"}


class RunnerTests(unittest.TestCase):
    def test_invalid_raw_and_impossible_action_both_survive_and_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            adapter = FixtureAdapter(["not JSON at all", '{"action":"give","target":"a02","resource":"stone","amount":3}'])
            result = run_experiment(temp, run_id="fixture-invalid", scenario=get_scenario("commons"),
                                    seed=7, population=2, rounds=1, adapter=adapter)
            records = list(iter_records(temp))
            self.assertEqual(len(records), 3)
            self.assertEqual(records[0]["generation"]["raw_text"], "not JSON at all")
            self.assertFalse(records[0]["validation"]["accepted"])
            self.assertFalse(records[1]["validation"]["accepted"])
            self.assertEqual(result["status"]["status"], "complete")
            self.assertTrue(verify_run(temp)["replayed"])
            self.assertEqual(adapter.calls, 2)
            self.assertEqual(len(list(iter_records(temp, "requests"))), 4)

    def test_adapter_error_is_not_fabricated_model_wait(self):
        with tempfile.TemporaryDirectory() as temp:
            run_experiment(temp, run_id="fixture-error", scenario=get_scenario(), seed=3,
                           population=1, rounds=1, adapter=FixtureAdapter([TimeoutError("fixture timeout")]))
            record = next(iter_records(temp))
            self.assertIsNone(record["proposed_action"])
            self.assertFalse(record["generation"]["model_output_received"])
            self.assertFalse(record["validation"]["accepted"])
            self.assertIn("fixture timeout", record["generation"]["error"])
            self.assertTrue(verify_run(temp)["replayed"])

    def test_context_ablations_reach_model_exactly_and_no_cross_resident_memory(self):
        with tempfile.TemporaryDirectory() as temp:
            run_experiment(temp, run_id="fixture-ablation", scenario=get_scenario(), seed=3,
                           population=2, rounds=2, memory_disabled=True, identity_neutral=True,
                           adapter=FixtureAdapter(['{"action":"wait"}'] * 4))
            for record in iter_records(temp):
                if record["source_kind"] == "model":
                    self.assertEqual(record["retrieved_memory_ids"], [])
                    self.assertNotIn("persona", record["projected_observation"]["agent"])
                    self.assertIn("objectives", record["projected_observation"]["agent"])
            self.assertTrue(verify_run(temp)["replayed"])

    def test_checkpoint_continuation_is_separate_linked_history(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp)/"a", Path(temp)/"b"
            run_experiment(a, run_id="fixture-parent", scenario=get_scenario("crossroads"), seed=17,
                           population=4, rounds=2, control_policy="cooperative")
            original = (a/"events-00001.jsonl").read_bytes()
            checkpoint = read_json(a/"checkpoint.json")
            result = run_experiment(b, run_id="fixture-child", scenario=get_scenario("crossroads"), seed=17,
                                   population=4, rounds=2, control_policy="cooperative", initial_checkpoint=checkpoint,
                                   parent_run={"run_id":"fixture-parent"})
            self.assertEqual(result["metadata"]["start_round"], 2)
            self.assertEqual(read_json(b/"final_state.json")["round"], 4)
            self.assertEqual((a/"events-00001.jsonl").read_bytes(), original)
            self.assertTrue(verify_run(b)["replayed"])

    def test_full_archive_roundtrip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            run, archive = Path(temp)/"run", Path(temp)/"archive"
            run_experiment(run, run_id="fixture-custody", scenario=get_scenario("storm"), seed=23,
                           population=4, rounds=2, control_policy="wait")
            result = archive_runs([run], archive)
            self.assertEqual(result["model_responses"], 0)
            self.assertEqual(result["verified_runs"], 1)
            self.assertTrue(audit_archive(archive)["inventory"]["verified"])
            archive_runs([run], archive)
            (archive/"raw/runs/fixture-custody/final_state.json").write_text("{}")
            with self.assertRaises(ValueError):
                audit_archive(archive)

    def test_no_overwrite_and_checkpoint_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            run_experiment(temp, run_id="fixture-immutability", scenario=get_scenario(), seed=1,
                           population=1, rounds=1, control_policy="wait")
            with self.assertRaises(FileExistsError):
                run_experiment(temp, run_id="fixture-immutability", scenario=get_scenario(), seed=1,
                               population=1, rounds=1, control_policy="wait")
            checkpoint = read_json(Path(temp)/"checkpoint.json")
            checkpoint["tampered"] = True
            write_json(Path(temp)/"checkpoint.json", checkpoint)
            with self.assertRaises(ValueError):
                verify_run(temp)


if __name__ == "__main__":
    unittest.main()
