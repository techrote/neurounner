"""Adversarial metric/partial-observation controls; no inference is fabricated."""
import copy
import random
import unittest

from society.controls import choose_action, candidate_actions, CONTROL_PROVENANCE, _known_places
from society.metrics import compute_metrics


def resident():
    return {"id": "a01", "name": "Aster", "location": "camp",
            "inventory": {"food": 2, "water": 1},
            "needs": {"hunger": 1, "thirst": 1, "health": 10},
            "objectives": [{"kind": "survive", "target": 1, "progress": 1, "complete": True},
                           {"kind": "give", "target": 3, "progress": 0, "complete": False}],
            "beliefs": {}}


def world():
    return {"round": 0, "scenario_id": "test", "agents": {"a01": resident()},
            "facts": {"water:well": 2}, "projects": {}, "commitments": [], "communications": []}


def event(index=0, source="model", accepted=True, raw_valid=True, repaired=False):
    return {"event_index": index, "run_id": "witness", "tick": index, "actor_id": "a01", "source_kind": source,
            "generation": {"raw_text": '{"action":"wait"}', "finish_reason": "stop", "stop_type": "eos",
                           "latency_seconds": 2., "completion_tokens": 4, "prompt_tokens": 50,
                           "peak_rss_bytes": 1024, "rss_bytes": 512, "queue_seconds": .25,
                           "generation_requested": True, "model_output_received": True, "model_generated": True},
            "parse": {"action": {"action": "wait"}, "raw_valid": raw_valid, "repaired": repaired},
            "proposed_action": {"action": "wait"},
            "validation": {"accepted": accepted, "reason": "ok" if accepted else "insufficient_inventory"},
            "retrieved_memories": [], "retrieved_memory_ids": [], "state_after": world()}


class MetricsTests(unittest.TestCase):
    def test_invalid_and_repaired_actions_remain_separate(self):
        rows = [event(), event(1, accepted=False), event(2, raw_valid=False, repaired=True),
                event(3, accepted=False, raw_valid=False)]
        rows[-1]["proposed_action"] = None
        rows[-1]["parse"]["action"] = None
        metrics = compute_metrics(rows, world(), world())["by_source"]["model"]
        self.assertEqual(metrics["raw_validity"]["numerator"], 2)
        self.assertEqual(metrics["accepted_action_rate"]["numerator"], 2)
        self.assertEqual(metrics["accepted_unrepaired_rate"]["numerator"], 1)
        self.assertEqual(metrics["repair_rate"]["numerator"], 1)
        self.assertEqual(metrics["accepted_action_rate"]["denominator"], 4)

    def test_controls_never_inflate_generation_count(self):
        result = compute_metrics([event(), event(1, source="scripted_control")], world(), world())
        self.assertEqual(result["model_generation"]["attempts"], 1)
        self.assertEqual(result["by_source"]["scripted_control"]["attempts"], 1)
        self.assertEqual(result["model_generation"]["total_measured_completion_tokens"], 4)

    def test_environment_null_fields_do_not_crash(self):
        env = {"event_index": 1, "tick": 1, "actor_id": None, "source_kind": "environment",
               "generation": None, "parse": None, "request": None,
               "validation": {"effects": [{"type": "disruption", "description": "storm"}]}, "state_after": world()}
        result = compute_metrics([event(), env], world(), world())
        self.assertEqual(result["event_count"], 2)
        self.assertEqual(result["by_source"]["model"]["attempts"], 1)
        self.assertEqual(len(result["disruption"]["events"]), 1)

    def test_missing_measurements_are_null(self):
        result = compute_metrics([], world(), world())
        self.assertIsNone(result["model_generation"]["token_cap_rate"]["value"])
        self.assertIsNone(result["beliefs"]["assessable_false_belief_rate"]["value"])
        self.assertIsNone(result["memory"]["semantic_retrieval_precision"])
        self.assertIsNone(result["social"]["reciprocal_gift_dyad_rate"]["value"])
        self.assertIsNone(result["model_generation"]["model_responses_recorded"])
        self.assertIsNone(result["model_generation"]["submitted_call_attempts"])

    def test_constraint_scaffolding_is_disclosed(self):
        row = event()
        row["generation"]["request"] = {"grammar_constrained": True}
        result = compute_metrics([row], world(), world())["model_generation"]
        self.assertEqual(result["grammar_constraint_counts"], {"True": 1})

    def test_configured_memory_may_deliver_no_memory(self):
        row = event()
        row["request"] = {"messages": [{"role": "user", "content": "current observation only"}]}
        row["retrieval"] = {"available_count": 3, "method": "recency", "memory_disabled": False,
                            "budget_removed_ids": ["a01:m1", "a01:m2"]}
        result = compute_metrics([row], world(), world())["memory"]
        self.assertTrue(result["configured_memory_without_realized_selection"])
        self.assertEqual(result["enabled_available_turns_with_selected_memory"],
                         {"numerator": 0, "denominator": 1, "value": 0})
        self.assertEqual(result["budget_removed_memory_selections"], 2)
        self.assertEqual(result["turns_with_all_selected_memories_removed_by_budget"], 1)
        self.assertEqual(result["received_outputs_with_selected_memory"]["numerator"], 0)

    def test_retrieval_missingness_and_native_execution_remain_distinct(self):
        unknown, failed = event(0), event(1)
        unknown.pop("retrieved_memory_ids")
        unknown.pop("retrieved_memories")
        failed["retrieved_memory_ids"] = ["a01:m1"]
        failed["retrieved_memories"] = [{"id": "a01:m1", "kind": "observation", "source": "world"}]
        failed["request"] = {"messages": [{"role": "user", "content": "selected observation"}]}
        failed["generation"]["model_output_received"] = False
        result = compute_metrics([unknown, failed], world(), world())["memory"]
        self.assertEqual(result["selection_record_coverage"]["value"], .5)
        self.assertEqual(result["archived_requests_with_selected_memory"]["value"], 1)
        self.assertIsNone(result["received_outputs_with_selected_memory"]["value"])
        self.assertIsNone(result["configured_memory_without_realized_selection"])
        self.assertIsNone(result["budget_removed_memory_selections"])
        self.assertIsNone(compute_metrics([unknown], world(), world())["memory"]["retrieved_memory_records"])

    def test_failed_attempt_breaks_consecutive_repetition(self):
        failed = event(1, accepted=False, raw_valid=False)
        failed["proposed_action"] = None
        failed["parse"]["action"] = None
        failed["generation"]["raw_text"] = ""
        result = compute_metrics([event(0), failed, event(2)], world(), world())["repetition"]
        self.assertEqual(result["longest_identical_action_streak"], 1)
        self.assertEqual(result["consecutive_same_action_rate"]["denominator"], 0)
        self.assertEqual(result["consecutive_same_model_text_rate"]["denominator"], 0)

    def test_actual_adapter_timing_peak_and_flags(self):
        metrics = compute_metrics([event()], world(), world())["model_generation"]
        self.assertEqual(metrics["latency_s"]["median"], 2)
        self.assertEqual(metrics["maximum_reported_rss_bytes"], 1024)
        self.assertEqual(metrics["completion_tokens_per_generation_wall_second"], 2)
        self.assertEqual(metrics["queue_wait_s"]["median"], .25)
        self.assertEqual(metrics["explicit_eos_rate"]["numerator"], 1)
        self.assertEqual(metrics["submitted_call_attempts"], 1)
        self.assertEqual(metrics["model_responses_recorded"], 1)

    def test_prompt_failure_is_not_model_output(self):
        row = event()
        row["generation"] = {"raw_text": "", "finish_reason": "prompt_error", "error": "budget",
                             "generation_requested": False, "model_output_received": False,
                             "model_generated": False, "completion_tokens": 0, "latency_seconds": 0}
        result = compute_metrics([row], world(), world())["model_generation"]
        self.assertEqual(result["logical_turn_attempts"], 1)
        self.assertEqual(result["model_responses_recorded"], 0)
        self.assertEqual(result["submitted_call_attempts"], 0)
        self.assertEqual(result["scaffolding_failures_without_generation"], 1)
        self.assertEqual(result["failure_rate"]["value"], 1)

    def test_http_submission_is_not_received_output(self):
        row = event()
        row["generation"].update(finish_reason="error", error="HTTP500",
                                 generation_requested=True, model_output_received=False, model_generated=False)
        result = compute_metrics([row], world(), world())["model_generation"]
        self.assertEqual(result["submitted_call_attempts"], 1)
        self.assertEqual(result["model_responses_recorded"], 0)

    def test_belief_types_and_unknown_propositions(self):
        final = world()
        final["facts"]["truthy"] = 1
        final["agents"]["a01"]["beliefs"] = {
            "water:well": {"value": 9, "source": "rumour", "kind": "testimony"},
            "unknown": {"value": 5, "source": None, "kind": "unsupported_assertion"},
            "truthy": {"value": True, "source": "heard", "kind": "testimony"}}
        result = compute_metrics([], world(), final)["beliefs"]
        self.assertEqual(result["declared_beliefs"], 3)
        self.assertEqual(result["assessable_false_belief_rate"],
                         {"numerator": 2, "denominator": 2, "value": 1})
        self.assertEqual(final["facts"]["water:well"], 2)

    def test_survival_is_not_task_progress(self):
        result = compute_metrics([], world(), world())
        self.assertEqual(result["outcomes"]["objective_completion"]["value"], .5)
        self.assertEqual(result["outcomes"]["non_survival_objective_completion"]["value"], 0)
        self.assertEqual(result["task_goal_completion_change"], 0)

    def test_delivery_and_model_prompt_exposure_differ(self):
        final = world()
        claim = {"key": "water:well", "value": 12}
        final["communications"] = [{"claim": claim, "recipients": ["a01", "a02"], "source_kind": "scenario_fixture"}]
        row = event()
        row["request"] = {"messages": [{"role": "user", "content": "source-bound test fixture"}]}
        row["projected_observation"] = {"messages": [{"claim": claim}]}
        result = compute_metrics([row], world(), final)["social"]
        self.assertEqual(list(result["distinct_delivered_recipients_by_claim"].values()), [["a01", "a02"]])
        self.assertEqual(list(result["distinct_model_prompt_recipients_by_claim"].values()), [["a01"]])

    def test_inputs_are_not_mutated(self):
        rows, initial, final = [event()], world(), world()
        prior = copy.deepcopy((rows, initial, final))
        compute_metrics(rows, initial, final)
        self.assertEqual((rows, initial, final), prior)


class ControlTests(unittest.TestCase):
    def observation(self):
        return {"agent": resident(), "location": {"id": "camp", "resources": {"food": 4, "water": 3},
                                                "neighbors": ["field", "well"], "projects": []},
                "visible_agents": [], "commitments": [],
                "limits": {"inventory_capacity": 18, "max_transfer": 3,
                           "food_restore": 3, "water_restore": 4}}

    def test_determinism_and_nonmutation(self):
        observation = self.observation()
        before, rng = copy.deepcopy(observation), random.getstate()
        first = choose_action(observation, "random", 55)
        self.assertEqual(first, choose_action(observation, "random", 55))
        self.assertEqual(observation, before)
        self.assertEqual(random.getstate(), rng)

    def test_needs_use_owned_food_or_local_gather(self):
        observation = self.observation()
        observation["agent"]["needs"]["hunger"] = 6
        self.assertEqual(choose_action(observation), {"action": "consume", "resource": "food", "amount": 2})
        observation["agent"]["inventory"]["food"] = 0
        self.assertEqual(choose_action(observation), {"action": "gather", "resource": "food", "amount": 3})

    def test_batch_consumption_never_exceeds_owned_inventory_or_limit(self):
        observation = self.observation()
        observation["agent"]["needs"]["hunger"] = 7
        observation["agent"]["inventory"]["food"] = 1
        self.assertEqual(choose_action(observation), {"action": "consume", "resource": "food", "amount": 1})
        observation["agent"]["inventory"]["food"] = 3
        observation["limits"]["max_transfer"] = 2
        self.assertEqual(choose_action(observation), {"action": "consume", "resource": "food", "amount": 2})

    def test_invisible_resources_and_agents_not_invented(self):
        observation = self.observation()
        observation["location"] = {"id": "sealed", "resources": {}, "neighbors": [], "projects": []}
        observation["agent"]["inventory"] = {}
        for policy in ("random", "cooperative", "selfish"):
            self.assertEqual(choose_action(observation, policy), {"action": "wait"})

    def test_public_capacity_and_incapacitated_residents(self):
        observation = self.observation()
        observation["limits"]["inventory_capacity"] = 4
        gathers = [a for a in candidate_actions(observation) if a["action"] == "gather"]
        self.assertTrue(gathers)
        self.assertTrue(all(a["amount"] == 1 for a in gathers))
        observation["agent"]["needs"]["health"] = 0
        self.assertEqual(candidate_actions(observation), [{"action": "wait"}])
        self.assertEqual(choose_action(observation), {"action": "wait"})

    def test_selected_memory_routes_without_mutation_or_testimony_oracle(self):
        observation = self.observation()
        observation["agent"]["location"] = "junction"
        observation["agent"]["inventory"]["food"] = 0
        observation["agent"]["needs"]["hunger"] = 5
        observation["location"] = {"id": "junction", "resources": {}, "neighbors": ["left", "right"], "projects": []}
        memory = {"id": "a01:m1", "actor_id": "a01", "tick": 1, "kind": "observation",
                  "provenance": {"observed_facts": {"location:a01": "left", "resource:left:food": 4},
                                 "observed_neighbors": ["junction"], "observed_projects": []}}
        memories = [memory]
        previous = copy.deepcopy(memories)
        self.assertEqual(choose_action(observation, memories=memories), {"action": "move", "target": "left"})
        self.assertEqual(memories, previous)
        memory["kind"] = "testimony"
        self.assertNotIn("left", _known_places(observation, memories))
        memory["kind"] = "observation"
        memory["actor_id"] = "another"
        self.assertNotIn("left", _known_places(observation, memories))

    def test_authorship_and_bad_policy(self):
        self.assertFalse(CONTROL_PROVENANCE["model_generated"])
        with self.assertRaises(ValueError):
            choose_action(self.observation(), "clairvoyant")


if __name__ == "__main__":
    unittest.main()
