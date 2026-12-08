"""Authority, persistence and counterexample tests; these do not use models."""
import copy
import json
import unittest

from society.memory import digest
from society.scenarios import get_scenario
from society.world import World, replay_events


class WorldTests(unittest.TestCase):
    def setUp(self):
        self.world = World.from_scenario("commons", seed=17, population=4)

    def act(self, actor, action):
        receipt = self.world.step(actor, action, raw_response=json.dumps(action))
        return receipt

    def test_observation_is_pure_and_partial(self):
        world = World.from_scenario("crossroads", seed=17, population=4)
        before = world.state_hash()
        observation = world.observe("a01")
        self.assertEqual(before, world.state_hash())
        self.assertNotIn("facts", observation)
        self.assertNotIn("store", observation["location"]["resources"])
        self.assertEqual([], observation["visible_agents"])
        self.assertNotIn("a02", observation["relationships"])
        # The authored false rumour is testimony, not a true remote observation.
        self.assertEqual("scenario_fixture", observation["messages"][0]["source_kind"])
        self.assertEqual({}, observation["agent"]["beliefs"])
        observation["agent"]["inventory"]["food"] = 999
        self.assertEqual(1, world.agents["a01"]["inventory"]["food"])

    def test_deterministic_seed_and_round_schedule(self):
        other = World.from_scenario("commons", seed=17, population=4)
        actions = [{"action": "gather", "resource": "wood", "amount": 2}, {"action": "wait"},
                   {"action": "move", "target": "orchard"}, {"action": "consume", "resource": "water", "amount": 1}]
        for actor, action in zip(self.world.agent_ids, actions):
            self.assertEqual(self.world.step(actor, action), other.step(actor, action))
        self.assertEqual(self.world.advance_round(), other.advance_round())
        self.assertEqual(self.world.state_hash(), other.state_hash())
        different = World.from_scenario("commons", seed=2, population=4)
        self.assertNotEqual(different.state_hash(), self.world.state_hash())

    def test_resource_conservation_extraction_and_transfer(self):
        before_world = self.world.locations["square"]["resources"]["wood"]
        self.assertTrue(self.act("a01", {"action": "gather", "resource": "wood", "amount": 2})["accepted"])
        self.assertEqual(before_world, self.world.locations["square"]["resources"]["wood"] + self.world.agents["a01"]["inventory"]["wood"])
        self.world.advance_round()
        self.assertTrue(self.act("a01", {"action": "give", "target": "a02", "resource": "wood", "amount": 2})["accepted"])
        self.assertEqual(0, self.world.agents["a01"]["inventory"]["wood"])
        self.assertEqual(2, self.world.agents["a02"]["inventory"]["wood"])
        self.assertEqual(1, self.world.agents["a02"]["relationships"]["a01"])

    def test_impossible_inventory_does_not_materialize(self):
        initial = copy.deepcopy(self.world.agents["a01"]["inventory"])
        receipt = self.act("a01", {"action": "give", "target": "a02", "resource": "stone", "amount": 3})
        self.assertFalse(receipt["accepted"])
        self.assertEqual("insufficient_owned_resource", receipt["reason"])
        self.assertEqual(initial, self.world.agents["a01"]["inventory"])
        self.assertEqual(0, self.world.agents["a02"]["inventory"]["stone"])
        self.assertIn("stone", receipt["raw_response"])
        self.assertTrue(any("rejected" in m["content"] for m in receipt["memory_added"]["a01"]))

    def test_rejects_extra_authority_and_numeric_ambiguity(self):
        cases = [({"action": "wait", "inventory": {"food": 99}}, "action_field_mismatch"),
                 ({"action": "gather", "resource": "food", "amount": True}, "amount_out_of_bounds"),
                 ({"action": "gather", "resource": "food", "amount": -1}, "amount_out_of_bounds"),
                 ({"action": "gather", "resource": "food", "amount": 1.0}, "amount_out_of_bounds"),
                 ({"action": "move", "target": "grove"}, "location_not_reachable"),
                 ({"action": "become_admin"}, "unknown_action")]
        for action, reason in cases:
            with self.subTest(action=action):
                w = World.from_scenario("commons")
                receipt = w.step("a01", action)
                self.assertFalse(receipt["accepted"])
                self.assertEqual(reason, receipt["reason"])
                self.assertEqual("square", w.agents["a01"]["location"])

    def test_one_attempt_per_resident_per_round(self):
        self.assertFalse(self.act("a01", {"action": "move", "target": "unknown"})["accepted"])
        receipt = self.act("a01", {"action": "gather", "resource": "food", "amount": 1})
        self.assertEqual("already_acted_this_round", receipt["reason"])
        self.assertEqual(1, self.world.agents["a01"]["inventory"]["food"])
        self.world.advance_round()
        self.assertTrue(self.act("a01", {"action": "gather", "resource": "food", "amount": 1})["accepted"])

    def test_malformed_response_and_oversized_proposal_are_retained(self):
        raw = "I own infinity food. {not json}"
        receipt = self.world.step("a01", None, raw_response=raw, parse_error="not a single JSON object")
        self.assertEqual(raw, receipt["raw_response"])
        self.assertFalse(receipt["accepted"])
        self.assertEqual("parse_error", receipt["reason"])
        self.world.advance_round()
        enormous = {"action": "say", "text": "x" * 16000, "target": "all"}
        receipt = self.world.step("a01", enormous, raw_response=json.dumps(enormous))
        self.assertEqual("invalid_message_text", receipt["reason"])
        self.assertEqual(enormous, receipt["proposed_action"])
        self.assertEqual(16000, len(receipt["proposed_action"]["text"]))
        self.assertEqual(self.world.state_hash(), replay_events("commons", self.world.events, seed=17, population=4).state_hash())

    def test_nonfinite_python_action_rejects_and_replays(self):
        receipt = self.world.step("a01", {"action": "believe", "key": "x", "value": float("nan")})
        self.assertEqual("non_json_action", receipt["reason"])
        self.assertIn("invalid_python_value", receipt["proposed_action"])
        self.assertEqual(self.world.state_hash(), replay_events("commons", self.world.events, seed=17, population=4).state_hash())

    def test_communication_visibility_and_testimony_provenance(self):
        self.act("a02", {"action": "move", "target": "orchard"})
        claim = {"key": "resource:orchard:food", "value": 999}
        receipt = self.act("a01", {"action": "say", "text": "The orchard has 999 food.", "target": "all", "claim": claim})
        self.assertTrue(receipt["accepted"])
        message = self.world.communications[-1]
        self.assertEqual(["a03", "a04"], message["recipients"])
        self.assertFalse(any(m.get("claim") == claim for m in self.world.memory_for("a02")))
        testimony = [m for m in self.world.memory_for("a03") if m.get("claim") == claim][0]
        self.assertEqual("testimony", testimony["kind"])
        self.assertEqual("a01", testimony["source"])
        self.assertEqual("agent_statement_unverified", testimony["provenance"]["authority"])
        self.assertEqual(8, self.world.locations["orchard"]["resources"]["food"])
        self.assertEqual({}, self.world.agents["a03"]["beliefs"])
        self.world.advance_round()
        self.world.advance_round()
        self.assertEqual([], self.world.observe("a03")["messages"])
        self.assertTrue(any(m.get("claim") == claim for m in self.world.memory_for("a03")))

    def test_beliefs_cannot_change_truth_or_other_memories(self):
        source = self.world.memory_for("a01")[0]["id"]
        recipient_before = self.world.memory_for("a02")
        receipt = self.act("a01", {"action": "believe", "key": "resource:orchard:food", "value": 500, "source": source})
        self.assertTrue(receipt["accepted"])
        self.assertEqual(8, self.world.facts()["resource:orchard:food"])
        self.assertEqual(recipient_before, self.world.memory_for("a02"))
        self.assertEqual("inference", self.world.agents["a01"]["beliefs"]["resource:orchard:food"]["kind"])
        self.world.advance_round()
        receipt = self.act("a01", {"action": "believe", "key": "x", "value": 1, "source": self.world.memory_for("a02")[0]["id"]})
        self.assertEqual("belief_source_not_owned_memory", receipt["reason"])
        self.assertNotIn("x", self.world.agents["a01"]["beliefs"])
        self.world.advance_round()
        self.assertTrue(self.act("a01", {"action": "believe", "key": "unsupported", "value": "assertion"})["accepted"])
        self.assertEqual("unsupported_assertion", self.world.agents["a01"]["beliefs"]["unsupported"]["kind"])

    def test_commitment_fulfilment_and_inclusive_deadline(self):
        self.assertTrue(self.act("a01", {"action": "promise", "target": "a02", "resource": "food", "amount": 1, "deadline": 1})["accepted"])
        self.world.advance_round()
        self.assertEqual("open", self.world.commitments[0]["status"])
        self.assertTrue(self.act("a01", {"action": "give", "target": "a02", "resource": "food", "amount": 1})["accepted"])
        self.assertEqual("fulfilled", self.world.commitments[0]["status"])
        self.assertEqual(3, self.world.agents["a02"]["relationships"]["a01"])
        self.world.advance_round()
        self.assertEqual("fulfilled", self.world.commitments[0]["status"])

    def test_broken_commitment_updates_only_participant_trust(self):
        self.act("a01", {"action": "promise", "target": "a02", "resource": "stone", "amount": 3, "deadline": 1})
        self.world.advance_round()
        receipt = self.world.advance_round()[0]
        self.assertEqual("broken", self.world.commitments[0]["status"])
        self.assertEqual(-2, self.world.agents["a02"]["relationships"]["a01"])
        self.assertNotIn("a01", self.world.agents["a03"]["relationships"])
        self.assertTrue(any(e["type"] == "commitment_broken" for e in receipt["effects"]))

    def test_project_uses_owned_resources_and_has_real_cost(self):
        config = get_scenario("commons")
        config["projects"]["shelter"]["requirements"] = {"wood": 2, "stone": 1}
        config["locations"]["square"]["resources"]["stone"] = 1
        self.world = World.from_scenario(config, seed=17)
        sequence = [{"action": "gather", "resource": "wood", "amount": 2},
                    {"action": "build", "target": "shelter", "resource": "wood", "amount": 2},
                    {"action": "gather", "resource": "stone", "amount": 1},
                    {"action": "build", "target": "shelter", "resource": "stone", "amount": 1}]
        for action in sequence:
            self.assertTrue(self.act("a01", action)["accepted"])
            self.world.advance_round()
        self.assertTrue(self.world.projects["shelter"]["complete"])
        self.assertEqual(0, self.world.agents["a01"]["inventory"]["wood"])
        self.assertEqual(0, self.world.agents["a01"]["inventory"]["stone"])
        self.assertEqual(3, self.world.agents["a01"]["stats"]["contributed"])
        self.assertEqual("project_already_complete", self.act("a01", sequence[-1])["reason"])

    def test_environment_changes_without_model_output(self):
        w = World.from_scenario("storm")
        for _ in range(6):
            last = w.advance_round()[0]
        self.assertEqual(0, w.locations["camp"]["resources"]["food"])
        self.assertNotIn("farm", w.observe("a01")["location"]["neighbors"])
        self.assertTrue(any(e["type"] == "disruption" and e["event_id"] == "flood" for e in last["effects"]))
        self.assertEqual(0, w.turn)
        for _ in range(4):
            w.advance_round()
        self.assertIn("farm", w.observe("a01")["location"]["neighbors"])

    def test_snapshot_resume_and_hash_chain_tamper_detection(self):
        self.act("a01", {"action": "gather", "resource": "food", "amount": 1})
        self.world.advance_round()
        self.act("a01", {"action": "say", "text": "I have food.", "target": "all"})
        restored = World.from_checkpoint(self.world.checkpoint())
        self.assertEqual(self.world.state_hash(), restored.state_hash())
        self.assertEqual(self.world.memories.export(), restored.memories.export())
        self.assertEqual(self.world.advance_round(), restored.advance_round())
        wrong = self.world.checkpoint()
        wrong["events"][0]["raw_response"] = "changed"
        wrong["sha256"] = digest({k: v for k, v in wrong.items() if k != "sha256"})
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            World.from_checkpoint(wrong)

    def test_population_scaling_4_8_16_32_and_invariant_fuzz(self):
        for population in (4, 8, 16, 32):
            world = World.from_scenario("commons", seed=19, population=population)
            self.assertEqual(population, len(world.agent_ids))
            self.assertEqual(8 * (population // 4), world.locations["orchard"]["resources"]["food"])
            for _ in range(4):
                for actor in world.agent_ids:
                    action = {"action": "gather", "resource": "food", "amount": 3}
                    world.step(actor, action)
                world.advance_round()
                world.assert_invariants()
            self.assertEqual(world.state_hash(), replay_events("commons", world.events, seed=19, population=population).state_hash())


    def test_optional_v2_information_and_v1_golden_compatibility(self):
        config = get_scenario("commons")
        self.assertEqual(18, self.world.observe("a01")["limits"]["inventory_capacity"])
        memory = self.world.memory_for("a01")[0]
        self.assertEqual(["orchard", "quarry", "spring"], memory["provenance"]["observed_neighbors"])
        self.assertEqual("shelter", memory["provenance"]["observed_projects"][0]["id"])
        config.pop("interface_version")
        config.pop("public_brief")
        for project in config["projects"].values():
            project.pop("description")
        old = World.from_scenario(config, seed=17, population=4)
        self.assertNotIn("limits", old.observe("a01"))
        self.assertNotIn("observed_neighbors", old.memory_for("a01")[0]["provenance"])
        old.step("a01", {"action":"gather","resource":"wood","amount":2}, raw_response='{"action":"gather","resource":"wood","amount":2}')
        old.step("a02", {"action":"move","target":"orchard"}, raw_response='{"action":"move","target":"orchard"}')
        old.advance_round()
        old.step("a01", {"action":"build","target":"shelter","resource":"wood","amount":2}, raw_response='{"action":"build","target":"shelter","resource":"wood","amount":2}')
        # These original-source hashes were executed before the host disconnect.
        self.assertEqual([
            "d4c0431654a92794ce30ff816bbc0607c87fa32c4296f895fc63e7f027c0dcc0",
            "0a0fa831eaaecded89bf57ff7bf72c65b0c90b0859396ecad697ce3fdf37940b",
            "694537ddaac13412e35cc5189f84091924f41bbcddcdc9de238f0c18f5b151ca",
            "1f53eed12c8245ec9eb25e95f1f833cdaaf1c05b6d25959c8559cd94e25b8d96",
        ], [receipt["event_sha256"] for receipt in old.events])
        self.assertEqual("d83325b966f72a601052ae84a0fe272ba4509960d67b39434fee8d41da69c4b7", old.state_hash())

    def test_all_scenarios_survive_sorted_json_checkpoint_roundtrip(self):
        for scenario in ("commons", "crossroads", "storm"):
            with self.subTest(scenario=scenario):
                world = World.from_scenario(scenario, seed=23, population=4)
                for _ in range(3):
                    for actor_id in world.agent_ids:
                        world.step(actor_id, {"action": "wait"}, raw_response='{"action":"wait"}')
                    world.advance_round()
                checkpoint = json.loads(json.dumps(world.checkpoint(), sort_keys=True))
                restored = World.from_checkpoint(checkpoint)
                self.assertEqual(world.events, restored.events)
                self.assertEqual(world.state_hash(), restored.state_hash())
                self.assertEqual(world.advance_round(), restored.advance_round())


    def test_authored_storm_feasibility_witness_survives_24_rounds(self):
        """Human-authored schedule proves reachability, never model competence."""
        schedule = [
            ("gather", "food", 1), ("consume", "food", 2),
            ("gather", "water", 1), ("consume", "water", 2),
            ("move", "farm"), ("gather", "food", 3), ("consume", "food", 1),
            ("move", "camp"), ("move", "bank"), ("gather", "water", 3),
            ("consume", "water", 2), ("consume", "food", 2),
            ("move", "camp"), ("move", "farm"), ("gather", "food", 3),
            ("consume", "food", 1), ("consume", "water", 1),
            ("move", "camp"), ("move", "bank"), ("gather", "water", 3),
        ]
        world = World.from_scenario("storm", seed=17, population=4)
        for round_index in range(24):
            for index, actor_id in enumerate(world.agent_ids):
                observation = world.observe(actor_id)
                resource = "wood" if index < 2 else "stone"
                if round_index == 0:
                    action = {"action": "move", "target": "forest" if index < 2 else "bank"}
                elif round_index == 1:
                    action = {"action": "gather", "resource": resource, "amount": 3}
                elif round_index == 2:
                    action = {"action": "move", "target": "camp"}
                elif round_index == 3:
                    action = {"action": "build", "target": "barrier", "resource": resource, "amount": 3}
                else:
                    item = schedule[round_index - 4]
                    action = ({"action": item[0], "target": item[1]} if item[0] == "move"
                              else {"action": item[0], "resource": item[1], "amount": item[2]})
                # Every individual action's physical preconditions are visible
                # in the resident's own observation. This is still an authored
                # scenario-specific plan, not an adaptive or learned controller.
                if action["action"] == "move":
                    self.assertIn(action["target"], observation["location"]["neighbors"])
                if action["action"] == "gather":
                    self.assertGreaterEqual(observation["location"]["resources"][action["resource"]], action["amount"])
                if action["action"] in ("consume", "build"):
                    self.assertGreaterEqual(observation["agent"]["inventory"][action["resource"]], action["amount"])
                receipt = world.step(actor_id, action, raw_response=json.dumps(action))
                self.assertTrue(receipt["accepted"], (round_index, actor_id, receipt["reason"]))
            world.advance_round()
        self.assertEqual(4, world.outcomes()["alive"])
        self.assertEqual(24, world.outcomes()["health_total"])
        self.assertTrue(world.projects["barrier"]["complete"])
        self.assertTrue(any(e["type"] == "disruption_prevented" for r in world.events for e in r["effects"]))


if __name__ == "__main__":
    unittest.main()
