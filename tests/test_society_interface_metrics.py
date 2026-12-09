"""Synthetic audit fixtures. No fixture represents a model inference result."""
import copy
import json
import unittest

from society.interface_metrics import CONTROL_SCOPES, interface_audit, native_termination
from society.records import digest


def fixture(interface="physical_affordances_v1", control=None):
    menu = [{"action": "gather", "resource": "food", "amount": 1}, {"action": "wait"}]
    observation = {"agent": {"id": "a01", "needs": {"health": 6}}}
    schema, static = {"fixture": "dynamic"}, {"fixture": "static"}
    receipt = {"source_kind": "authored_scaffolding", "menu_sha256": digest(menu),
               "observation_sha256": digest(observation), "physical_choice_count": 2,
               "physical_menu_forced_wait": False, "json_schema_sha256": digest(schema),
               "all_schema_outputs_guaranteed_accepted": False}
    dynamic = interface == "physical_affordances_v1"
    metadata = {"source_kind": "scripted_control" if control else "model", "action_interface": interface,
                "control_policy": control, "control_action_scope": CONTROL_SCOPES.get(control),
                "model": None if control else {"json_schema": static}}
    generation = {"model_output_received": not bool(control), "generation_requested": not bool(control),
                  "model_generated": not bool(control), "error": None,
                  "finish_reason": "scripted_control" if control else "stop", "stop_type": "eos"}
    if control:
        generation.update(control_policy=control, authorship="human-authored deterministic policy")
    else:
        effective = schema if dynamic else static
        generation["request"] = {"effective_json_schema": effective, "effective_json_schema_sha256": digest(effective),
                                 "grammar_override_applied": dynamic}
    row = {"event_index": 1, "source_kind": metadata["source_kind"], "actor_id": "a01",
           "observation": observation, "affordances": {"menu": menu, "json_schema": schema, "receipt": receipt},
           "retrieval": {"offered_physical_actions_sha256": digest(menu), "offered_physical_action_count": 2,
                         "physical_menu_is_explicit_scaffolding": True},
           "request": {"messages": [{"role": "user", "content": json.dumps({"offered_physical_actions": menu})}]},
           "generation": generation, "proposed_action": copy.deepcopy(menu[0]),
           "parse": {"raw_valid": True, "repaired": False}, "validation": {"accepted": True}}
    if dynamic:
        row["request"]["json_schema_override"] = schema
    return row, metadata


class InterfaceAuditTests(unittest.TestCase):
    def test_complete_prompt_and_grammar_receipts_are_separate_from_acceptance(self):
        row, metadata = fixture()
        result = interface_audit([row], metadata)
        self.assertTrue(result["receipt_checks_passed"])
        self.assertEqual(result["physical_menu_membership"]["value"], 1)
        self.assertEqual(result["first_entry_on_live_nontrivial_menu_turns"]["numerator"], 1)
        row["validation"]["accepted"] = False
        result = interface_audit([row], metadata)
        self.assertTrue(result["receipt_checks_passed"])
        self.assertEqual(result["physical_action_acceptance"]["value"], 0)

    def test_advice_has_menu_but_no_dynamic_override(self):
        row, metadata = fixture("physical_advice_v1")
        self.assertTrue(interface_audit([row], metadata)["receipt_checks_passed"])
        row["generation"]["request"]["grammar_override_applied"] = True
        result = interface_audit([row], metadata)
        self.assertFalse(result["receipt_checks_passed"])
        self.assertIn("native_grammar_receipt_mismatch", result["issues"][0]["errors"])

    def test_transport_payload_cannot_disagree_with_the_effective_receipt(self):
        row, metadata = fixture()
        g = row["generation"]
        g.update(backend="local_pinned_llama_cpp", prompt_token_ids=[1, 2, 3],
                 native_request={"json_schema": row["affordances"]["json_schema"], "prompt": [1, 2, 3]})
        g["request"]["messages"] = row["request"]["messages"]
        result = interface_audit([row], metadata)
        self.assertTrue(result["receipt_checks_passed"])
        self.assertEqual(result["counts"]["native_transport_receipts_checked"], 1)
        g["native_request"].update(json_schema={"fixture": "wrong"}, prompt=[9])
        result = interface_audit([row], metadata)
        self.assertIn("native_transport_schema_mismatch", result["issues"][0]["errors"])
        self.assertIn("native_transport_prompt_tokens_mismatch", result["issues"][0]["errors"])

    def test_social_proposal_is_not_a_menu_violation(self):
        row, metadata = fixture()
        row["proposed_action"] = {"action": "say", "target": "all", "text": "fixture"}
        result = interface_audit([row], metadata)
        self.assertTrue(result["receipt_checks_passed"])
        self.assertEqual(result["social_action_acceptance"]["numerator"], 1)
        self.assertIsNone(result["physical_menu_membership"]["value"])
        self.assertIsNone(result["proof"][0]["physical_member"])

    def test_control_scope_and_first_entry_are_checked_not_native_successes(self):
        row, metadata = fixture(control="menu_first")
        result = interface_audit([row], metadata)
        self.assertTrue(result["receipt_checks_passed"])
        self.assertEqual(result["counts"]["native_outputs"], 0)
        self.assertEqual(result["counts"]["control_outputs"], 1)
        row["proposed_action"] = {"action": "wait"}
        result = interface_audit([row], metadata)
        self.assertIn("first_entry_control_did_not_select_first", result["issues"][0]["errors"])
        row["generation"]["model_generated"] = True
        self.assertIn("control_native_flags_not_explicit_false", interface_audit([row], metadata)["issues"][0]["errors"])

    def test_menu_hash_and_prompt_change_cannot_hide_behind_world_acceptance(self):
        row, metadata = fixture()
        row["request"]["messages"][0]["content"] = '{"offered_physical_actions":[{"action":"wait"}]}'
        self.assertIn("prompt_menu_mismatch", interface_audit([row], metadata)["issues"][0]["errors"])
        row["affordances"]["receipt"]["menu_sha256"] = "tampered"
        self.assertIn("menu_hash_mismatch", interface_audit([row], metadata)["issues"][0]["errors"])

    def test_incapacitated_turns_do_not_count_as_live_choices(self):
        row, metadata = fixture()
        row["observation"]["agent"]["needs"]["health"] = 0
        row["affordances"]["receipt"]["observation_sha256"] = digest(row["observation"])
        result = interface_audit([row], metadata)
        self.assertEqual(result["counts"]["incapacitated_turns"], 1)
        self.assertIsNone(result["first_entry_on_live_nontrivial_menu_turns"]["value"])


class NativeTerminationTests(unittest.TestCase):
    def test_accepted_token_cap_is_separate_from_naturally_stopped_action(self):
        row, _ = fixture()
        capped = copy.deepcopy(row)
        capped["event_index"] = 2
        capped["generation"].update(finish_reason="length", stop_type="limit")
        result = native_termination([row, capped])
        self.assertEqual(result["native_outputs"], 2)
        self.assertEqual(result["reported_natural_stop_rate"]["value"], .5)
        self.assertEqual(result["accepted_unrepaired_natural_stop_rate"]["value"], .5)
        self.assertFalse(result["strict_all_outputs_naturally_stopped_without_failure"])

    def test_controls_and_missing_native_flags_never_receive_a_gate_pass(self):
        control, _ = fixture(control="menu_random")
        result = native_termination([control])
        self.assertEqual(result["native_outputs"], 0)
        self.assertIsNone(result["reported_natural_stop_rate"]["value"])
        self.assertIsNone(result["strict_all_outputs_naturally_stopped_without_failure"])
        row, _ = fixture()
        del row["generation"]["model_output_received"]
        self.assertIsNone(native_termination([row])["strict_all_outputs_naturally_stopped_without_failure"])

    def test_native_eos_is_not_inferred_from_stop_alone(self):
        row, _ = fixture()
        del row["generation"]["stop_type"]
        result = native_termination([row])
        self.assertEqual(result["reported_natural_stop_rate"]["value"], 1)
        self.assertEqual(result["explicit_eos_rate"]["value"], 0)
        self.assertTrue(result["strict_all_outputs_naturally_stopped_without_failure"])


if __name__ == "__main__":
    unittest.main()
