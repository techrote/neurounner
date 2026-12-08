"""Recall probe source/projection/scoring tests; adapters here are labelled stubs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from society.probes import (CONDITIONS, execute_recall_plan, probe_messages, score_response,
                            select_cases, summarize_probe_records, validate_plan, verify_probe_run)
from society.records import digest, file_digest
import society.probes as probes


def memory(actor="a01", value=314159, tick=2):
    return {"id": actor + ":m000001", "actor_id": actor, "tick": tick,
            "kind": "observation", "source": "environment", "content": "A direct observed resource count.",
            "provenance": {"authority": "direct_observation", "observed_facts": {
                "resource:grove:wood": value, "location:" + actor: "grove"}}}


def make_plan():
    cases = select_cases({"a01": [memory()]}, final_tick=5, seed=11, max_cases=1)
    case = cases[0]
    rows = [{"case_id": case["case_id"], "condition": condition,
             "request_id": case["case_id"] + "-" + condition,
             "request": {"messages": probe_messages(case, condition), "seed": 55,
                         "max_tokens": 64, "temperature": 0.0, "top_p": 1.0}}
            for condition in CONDITIONS]
    plan = {"schema": "society-recall-plan-v1", "plan_id": "SYNTHETIC-UNIT-TEST-ONLY",
            "implementation_sha256": file_digest(Path(probes.__file__)),
            "model_identities": {"lfm": {"id": "test-only-model", "revision": "test", "artifact": "stub", "sha256": "test"}},
            "runtime": {"tag": "test", "commit": "test", "archive_sha256": "test",
                        "cache_prompt": False, "slots": 1, "json_schema": None},
            "cases": cases, "requests_per_model": rows}
    plan["plan_sha256"] = digest(plan)
    return plan


class ScriptedTestStub:
    """No model inference: this stub tests custody and scoring code only."""
    def __init__(self, plan):
        self.metadata = {"backend": "explicit_unit_test_stub",
                         "model": copy.deepcopy(plan["model_identities"]["lfm"]),
                         "runtime": copy.deepcopy(plan["runtime"]),
                         "cache_prompt": False, "slots": 1, "json_schema": None}
        self.requests = []

    def generate(self, **request):
        self.requests.append(copy.deepcopy(request))
        supplied = json.loads(request["messages"][1]["content"])["supplied_memory"]
        action = {"action": "believe", "key": "resource:grove:wood", "value": 314159 if supplied else None}
        if supplied:
            action["source"] = "a01:m000001"
        return {"raw_text": json.dumps(action), "error": None, "finish_reason": "scripted_test_stub",
                "model_generated": False, "model_output_received": False, "authorship": "unit-test stub; not inference"}


class ProbeTests(unittest.TestCase):
    def test_selection_is_deterministic_own_historical_nonzero_only(self):
        foreign, future, testimony, zero = memory(), memory(tick=9), memory(), memory(value=0)
        foreign["actor_id"] = "other"
        testimony["kind"] = "testimony"
        records = {"a01": [memory(), foreign, future, testimony, zero], "a02": [memory("a02", 271828)]}
        before = copy.deepcopy(records)
        result = select_cases(records, final_tick=5, seed=4, max_cases=2)
        self.assertEqual({x["actor_id"] for x in result}, {"a01", "a02"})
        self.assertEqual(result, select_cases(records, final_tick=5, seed=4, max_cases=2))
        self.assertEqual(records, before)
        with self.assertRaises(ValueError):
            select_cases({"a01": [future, zero, testimony]}, final_tick=5, seed=0)

    def test_only_evidence_differs_no_oracle_in_question(self):
        case = make_plan()["cases"][0]
        provided, absent = [probe_messages(case, condition) for condition in CONDITIONS]
        self.assertEqual(provided[0], absent[0])
        a, b = json.loads(provided[1]["content"]), json.loads(absent[1]["content"])
        self.assertEqual(a.pop("supplied_memory"), [case["memory"]])
        self.assertEqual(b.pop("supplied_memory"), [])
        self.assertEqual(a, b)
        self.assertNotIn("314159", absent[1]["content"])
        self.assertNotIn(case["memory"]["id"], absent[1]["content"])
        self.assertNotIn("scorer_only", json.dumps(provided))

    def test_score_is_typed_historical_and_source_attribution_separate(self):
        case = make_plan()["cases"][0]
        def score(value, source=None):
            action = {"action": "believe", "key": case["fact_key"], "value": value}
            if source is not None:
                action["source"] = source
            return score_response(case, "provided_memory", {"raw_text": json.dumps(action), "error": None})
        result = score(314159)
        self.assertTrue(result["historical_value_correct"])
        self.assertFalse(result["source_correct"])
        self.assertFalse(score("314159")["historical_value_correct"])
        self.assertTrue(score(None)["abstained"])
        self.assertTrue(score(314159, case["memory"]["id"])["source_correct"])
        self.assertIsNone(result["human_relevance_label"])

    def test_extra_fields_and_boolean_integer_confusion_fail_schema(self):
        case = make_plan()["cases"][0]
        action = {"action": "believe", "key": case["fact_key"], "value": 314159, "rewrite_world": True}
        self.assertFalse(score_response(case, "provided_memory", {"raw_text": json.dumps(action)})["historical_value_correct"])
        action.pop("rewrite_world")
        action["value"] = True
        self.assertFalse(score_response(case, "provided_memory", {"raw_text": json.dumps(action)})["probe_schema_valid"])

    def test_malformed_repair_failure_and_unknown_remain_in_denominator(self):
        case = make_plan()["cases"][0]
        malformed = score_response(case, "provided_memory", {"raw_text": "not json", "error": None})
        failed = score_response(case, "provided_memory", {"raw_text": "", "error": "timeout"})
        records = [{"model_id": "lfm", "condition": "provided_memory", "score": score} for score in (malformed, failed)]
        summary = summarize_probe_records(records)["by_model"]["lfm"]
        self.assertEqual(summary["provided_memory"]["historical_value_accuracy"]["denominator"], 2)
        self.assertEqual(summary["provided_memory"]["historical_value_accuracy"]["value"], 0)
        self.assertIsNone(summary["no_memory"]["historical_value_accuracy"]["value"])

    def test_plan_refuses_changed_oracle_even_when_rehashed(self):
        plan = make_plan()
        validate_plan(plan)
        plan["cases"][0]["scorer_only"]["expected_value"] = 123
        unsigned = dict(plan)
        unsigned.pop("plan_sha256")
        plan["plan_sha256"] = digest(unsigned)
        with self.assertRaisesRegex(ValueError, "historical source"):
            validate_plan(plan)

    def test_plan_refuses_unmatched_seeds_or_request_leak(self):
        plan = make_plan()
        plan["requests_per_model"][1]["request"]["seed"] = 99
        unsigned = dict(plan); unsigned.pop("plan_sha256"); plan["plan_sha256"] = digest(unsigned)
        with self.assertRaisesRegex(ValueError, "generation settings"):
            validate_plan(plan)

    def test_execution_preserves_journal_verifies_and_refuses_overwrite(self):
        plan = make_plan()
        stub = ScriptedTestStub(plan)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "probe"
            result = execute_recall_plan(plan, stub, root, model_id="lfm")
            self.assertEqual(result["records"], 2)
            self.assertEqual(len(stub.requests), 2)
            verified = verify_probe_run(root)
            self.assertEqual(verified["model_calls_during_verification"], 0)
            self.assertEqual(len(stub.requests), 2)
            with self.assertRaises(FileExistsError):
                execute_recall_plan(plan, stub, root, model_id="lfm")
            file = next(root.glob("records-*.jsonl"))
            rows = [json.loads(line) for line in file.read_text().splitlines()]
            rows[0]["generation"]["raw_text"] = "changed"
            file.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_probe_run(root)

    def test_runtime_identity_and_cache_mismatch_refused_before_calls(self):
        plan = make_plan()
        stub = ScriptedTestStub(plan)
        stub.metadata["cache_prompt"] = True
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "cache"):
                execute_recall_plan(plan, stub, tmp, model_id="lfm")
        self.assertEqual(stub.requests, [])


if __name__ == "__main__":
    unittest.main()
