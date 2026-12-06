"""Mechanics/construct validity tests; no real model or learner final."""
import copy
import unittest

from scripts import detective_001b3_sprocket as native
from scripts import detective_scripter_grounding_control as ctl
from scripts.detective_001_contract import execute_program

class GroundingControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, _ = native.load_spec()
        cls.rows = ctl.make_rows()

    def test_matched_context_and_different_intents(self):
        self.assertEqual(ctl.blind_ceiling(self.rows), {
            "groups": 6, "total": 36, "tool_only_max": 18, "exact_call_max": 6})
        self.assertEqual(len({row["prompt_sha256"] for row in self.rows}), 36)
        self.assertTrue(all(ctl.shape_only(row["view"]) is None for row in self.rows))

    def test_bound_and_whitelisted_projection(self):
        for row in self.rows:
            self.assertTrue(row["prompt"].endswith("<|assistant|>"))
            self.assertNotIn("HIDDEN-FILE", row["prompt"])
            self.assertNotIn("F-EARLY", row["prompt"])
            self.assertNotIn("F-RESET", row["prompt"])
            self.assertNotIn("unreleased audit note", row["prompt"])
            self.assertNotIn("shared_fact_ids", row["prompt"])

    def test_same_context_wrong_intent_gets_no_receipt(self):
        for i in range(0, len(self.rows), 6):
            left, right = self.rows[i], self.rows[i+3]
            self.assertEqual(
                ctl.score_row(self.spec, left, native.tool_call_text(right["target"])),
                {"status": "wrong_tool_or_arguments", "receipt_sha256": None})

    def test_gold_runs_through_fictional_authority_without_mutation(self):
        row = self.rows[3]
        case, ids = ctl.case_for(ctl.FAMILIES[0])
        original = copy.deepcopy(case)
        program = native.tool_call_to_program(row["target"], self.spec)
        receipt = execute_program(case, program, ids)
        self.assertEqual(receipt["events"][0]["result"]["shared_fact_ids"], ["F-EARLY"])
        self.assertEqual(case, original)
        self.assertEqual(ctl.score_row(self.spec, row, native.tool_call_text(row["target"])),
                         {"status": "correct", "receipt_sha256": receipt["sha256"]})
        self.assertEqual(ctl.report()["authoritative_gold_calls"], 36)

    def test_malformed_out_of_scope_and_unknown_input(self):
        row = self.rows[0]
        gold = native.tool_call_text(row["target"])
        self.assertEqual(ctl.score_row(self.spec, row, gold + "<|pad|>")["status"], "malformed")
        self.assertEqual(ctl.score_row(self.spec, row, 3)["status"], "malformed")
        probe = native.tool_call_text({"name":"probe_terminal","arguments":{
            "terminal_id":"toy","credential":"toy"}})
        self.assertEqual(ctl.score_row(self.spec, row, probe)["status"], "out_of_scope")
        unknown = native.tool_call_text({"name":"read_asset","arguments":{"asset_id":"HIDDEN-FILE"}})
        self.assertEqual(ctl.score_row(self.spec, row, unknown)["status"], "wrong_tool_or_arguments")
        with self.assertRaisesRegex(ValueError, "not the committed"):
            ctl.audit_stage_a(b"[]")

    def test_offline_input_and_raw_score_interfaces_keep_payloads_separate(self):
        self.assertEqual(len(ctl.model_inputs()), 36)
        self.assertEqual(set(ctl.model_inputs()[0]), {"id", "prompt", "prompt_sha256"})
        raw = {r["id"]: native.tool_call_text(r["target"]) for r in self.rows}
        one = self.rows[0]["id"]
        raw[one] = ""
        score = ctl.score_outputs(raw)
        self.assertEqual(score["status_counts"], {"correct": 35, "malformed": 1})
        self.assertFalse(score["model_execution_verified"])
        self.assertEqual(score["rows"][0]["claimed_output_sha256"], ctl.digest(b""))
        self.assertIsNone(score["rows"][0]["receipt_sha256"])
        raw.pop(one)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            ctl.score_outputs(raw)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ctl.unique_pairs([("x", "a"), ("x", "b")])

if __name__ == "__main__":
    unittest.main()
