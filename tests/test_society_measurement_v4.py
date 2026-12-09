"""Independent denominator, material-flow and interruption-display checks.

Synthetic rows below are explicitly authored software fixtures, not model runs.
"""
import base64
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from society.metrics import compute_metrics
from society.observatory import load_run
from society.world import World


def fixture_event(index, action, accepted=False, health=6, source="model"):
    return {"event_index": index, "actor_id": "a01", "source_kind": source,
            "proposed_action": action, "parse": {"action": action, "raw_valid": bool(action)},
            "observation": {"agent": {"needs": {"health": health}}},
            "validation": {"accepted": accepted, "reason": "accepted" if accepted else "fixture_rejection", "effects": []},
            "generation": {"raw_text": json.dumps(action), "model_output_received": True}}


class MeasurementV4Tests(unittest.TestCase):
    def test_omitted_arguments_are_not_hidden_by_parse_success(self):
        rows = [fixture_event(1, {"action": "move"}),
                fixture_event(2, {"action": "gather", "resource": "food", "amount": "wrong-type"}),
                fixture_event(3, {"action": "invented"}), fixture_event(4, None)]
        result = compute_metrics(rows, {}, {})["by_source"]["model"]
        self.assertEqual(result["raw_validity"]["numerator"], 3)
        self.assertEqual(result["accepted_action_rate"]["denominator"], 4)
        fields = result["argument_fields"]
        self.assertEqual(fields["required_fields_present"], {"numerator": 1, "denominator": 2, "value": .5})
        self.assertEqual(fields["missing_field_counts"], {"target": 1})
        self.assertEqual(fields["unknown_action_proposals"], 1)
        self.assertEqual(fields["unparsed_attempts"], 1)
        # Field presence must not be described as a full type/schema pass.
        self.assertIn("Types, values", fields["note"])

    def test_material_ledger_matches_real_world_consumption_and_regrowth(self):
        world = World.from_scenario("commons", seed=104729, population=4)
        initial = world.snapshot()
        rows = []
        for index, actor in enumerate(world.agent_ids, 1):
            observation = world.observe(actor)
            action = {"action": "consume", "resource": "food", "amount": 1} if actor == "a01" else {"action": "wait"}
            receipt = world.step(actor, action)
            self.assertTrue(receipt["accepted"])
            rows.append({"event_index": index, "actor_id": actor, "source_kind": "scripted_control",
                         "observation": observation, "proposed_action": action, "validation": receipt})
        environment = world.advance_round()
        rows.append({"event_index": 5, "source_kind": "environment", "validation": environment[0]})
        before = copy.deepcopy(rows)
        result = compute_metrics(rows, initial, world.snapshot())["resources"]
        self.assertTrue(result["initial_stocks"]["complete_snapshot"])
        self.assertEqual(result["recorded_flow_units"]["consumed"], {"food": 1})
        self.assertEqual(result["consumption"]["measured_need_reduction"], 1)
        self.assertEqual(result["consumption"]["unused_need_reduction_capacity"], 2)
        self.assertEqual(result["consumption"]["measured_potential_need_reduction"], 3)
        self.assertTrue(all(value["accounting_residual"] == 0 for value in result["balance"].values()))
        self.assertEqual(rows, before)

    def test_missing_stock_or_effects_is_not_a_conservation_pass(self):
        result = compute_metrics([{"source_kind": "environment"}], {}, {})["resources"]
        self.assertFalse(result["initial_stocks"]["complete_snapshot"])
        self.assertEqual(result["events_without_effect_records"], 1)
        self.assertIsNone(result["balance"]["food"]["accounting_residual"])
        self.assertIsNone(result["consumption"]["zero_need_reduction_rate"]["value"])

    def test_rejected_plan_followups_keep_endpoint_censoring(self):
        rows = [fixture_event(1, {"action": "move", "target": "absent"}),
                fixture_event(2, {"action": "move", "target": "absent"}),
                fixture_event(3, {"action": "wait"}, accepted=True),
                fixture_event(4, None)]
        result = compute_metrics(rows, {}, {})["failure_followups"]
        self.assertEqual(result["observed_next_turns"], 2)
        self.assertEqual(result["accepted_next_turn_rate"]["numerator"], 1)
        self.assertEqual(result["same_proposal_rejected_again_rate"]["numerator"], 1)
        self.assertEqual(result["terminal_rejections_without_next_turn"], 1)

    def test_queued_information_does_not_become_delivery_or_native_exposure(self):
        claim = {"key": "resource:well:water", "value": 3}
        final = {"communications": [{"claim": claim, "recipients": [], "pending_recipients": ["a02"]}]}
        row = fixture_event(1, {"action": "wait"}, accepted=True)
        row["request"] = {"messages": [{"role": "user", "content": "fixture"}]}
        row["projected_observation"] = {"messages": [{"claim": claim}]}
        row["generation"]["model_output_received"] = False
        result = compute_metrics([row], {}, final)["social"]
        self.assertEqual(result["claim_messages_with_actual_recipients"], 0)
        self.assertEqual(result["pending_claim_recipient_slots"], 1)
        self.assertEqual(list(result["distinct_delivered_recipients_by_claim"].values()), [[]])
        self.assertTrue(result["distinct_model_prompt_recipients_by_claim"])
        self.assertEqual(result["distinct_native_output_conditioned_recipients_by_claim"], {})


class ObservatoryJournalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.write_json("run.json", {"run_id": "journal-fixture"})
        self.write_json("initial_state.json", {"round": 0, "agents": {}})
        self.write_json("run_status.json", {"status": "interrupted"})

    def write_json(self, name, value):
        (self.root / name).write_text(json.dumps(value) + "\n")

    def record(self, kind, request_id, value):
        return {"kind": kind, "request_id": request_id, "actor_id": "a01", "round": 0,
                "source_kind": "model", "request" if kind == "request_started" else "generation": value}

    def test_unapplied_native_response_is_visible_without_becoming_action(self):
        rows = [self.record("request_started", "q1", {"messages": []}),
                self.record("response_received", "q1", {"raw_text": "unapplied fixture response"}),
                self.record("request_started", "q2", {"messages": []})]
        raw = b"".join((json.dumps(row) + "\r\n").encode() for row in rows)
        (self.root / "requests-00001.jsonl").write_bytes(raw)
        self.write_json("checkpoint.json", {"fixture": True})
        view = load_run(self.root)
        self.assertEqual(view["events"], [])
        self.assertEqual(view["summary"]["model_generation"]["attempts"], 0)
        self.assertEqual(view["journal"]["unapplied_response_ids"], ["q1"])
        self.assertEqual(view["journal"]["pending_request_ids"], ["q2"])
        self.assertEqual(view["raw_files"]["requests-00001.jsonl"].encode(), raw)
        self.assertIn("checkpoint.json", view["raw_files"])
        self.assertFalse(view["journal"]["audit"]["hash_chained"])

    def test_partial_utf8_journal_tail_preserved_byte_for_byte(self):
        prefix = (json.dumps(self.record("request_started", "q1", {"messages": []})) + "\n").encode()
        raw = prefix + b'{"response":"\xc3'
        (self.root / "requests-00001.jsonl").write_bytes(raw)
        view = load_run(self.root)
        self.assertEqual(base64.b64decode(view["raw_files_base64"]["requests-00001.jsonl"]), raw)
        self.assertEqual(view["file_sha256"]["requests-00001.jsonl"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(view["journal"]["complete_records"], 1)
        self.assertEqual(len(view["journal"]["parse_issues"]), 1)
        self.assertFalse(view["journal"]["audit"]["verified"])

    def test_stored_metrics_remain_original_and_display_is_rederived(self):
        self.write_json("summary.json", {"schema": "old-fixture", "event_count": 999})
        original = (self.root / "summary.json").read_bytes()
        view = load_run(self.root)
        self.assertEqual(view["stored_summary"]["event_count"], 999)
        self.assertEqual(view["summary"]["event_count"], 0)
        self.assertEqual((self.root / "summary.json").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
