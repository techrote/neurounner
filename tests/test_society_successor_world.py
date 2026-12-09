"""Versioned world qualification; controls here are authored, never inference."""
import copy
import json
import unittest

from society.controls import relay_witness_action
from society.memory import digest
from society.runner import round_order
from society.scenarios import get_scenario
from society.world import World, replay_events


def witness(world, through, *, version=1, repairs=True):
    for round_number in range(world.round, through):
        for actor_id in round_order(world.agent_ids, world.seed, round_number):
            action = relay_witness_action(world.observe(actor_id), schedule_version=version, perform_repairs=repairs)
            world.step(actor_id, action, raw_response=json.dumps(action, sort_keys=True, separators=(",", ":")))
        world.advance_round()
    return world


class SuccessorWorldTests(unittest.TestCase):
    def test_original_v2_configuration_and_transition_hashes_stay_identical(self):
        # Captured from b33a4884 before this successor was implemented.
        originals = {
            "commons": ("96384065a5c0ccc1193093e0143a9f6baa1d95c5fdcac58c638733a8035e23df", "9fe41c195b63231ba3e067b328a56e813c48886dfab29d467a2b87ce35e0e108", "9aed94c01885c40b14c19d614c40156804a144c50f1e8891e2d9280cac38eb6c"),
            "crossroads": ("c8eb43e6914ec5d0e4838757c594195e83cfc82a56746d7d56050c34bd5df880", "3d9460d2c09d8e50cfb24ba94b9aa2b56b6990a78c0442c1acc4312af02c7803", "11db4b6afc7f9c468455110ec768dafd6f0e82a83556c05d712835953ed67dc4"),
            "storm": ("fc3ee3c754a3f1dac87852771a150cd7dc241074efd0e03895a094391dd31d18", "21f9ab492f484aee0735d1f9e1ad8b58d8ea1ad2cef6b4192c41ce746ff4fe3d", "794f610da0c825369297523271926017c3c6ba2a35e382522d9d1b3f899c3b4b"),
        }
        for name, (config_hash, final_hash, receipt_hash) in originals.items():
            with self.subTest(name=name):
                self.assertEqual(config_hash, digest(get_scenario(name)))
                world = World.from_scenario(name, seed=104729, population=4)
                for _ in range(3):
                    for actor_id in world.agent_ids:
                        world.step(actor_id, {"action": "wait"}, raw_response='{"action":"wait"}')
                    world.advance_round()
                self.assertEqual(final_hash, world.state_hash())
                self.assertEqual(receipt_hash, world.events[-1]["event_sha256"])

    def test_successor_is_fresh_and_mechanics_are_explicit(self):
        first, second = get_scenario("relay_v1"), get_scenario("relay_v1")
        first["locations"]["relay"]["resources"]["food"] = 999
        self.assertEqual(4, second["locations"]["relay"]["resources"]["food"])
        self.assertEqual(3, second["mechanics_version"])
        second.pop("mechanics_version")
        with self.assertRaisesRegex(ValueError, "requires explicit successor mechanics"):
            World.from_scenario(second)
        for bad in (-1, True, 1.5, 13):
            config = get_scenario("relay_v1")
            config["rules"]["remote_message_delay_rounds"] = bad
            with self.assertRaisesRegex(ValueError, "remote message delay"):
                World.from_scenario(config)

    def test_delayed_remote_delivery_survives_interruption_without_early_exposure(self):
        world = witness(World.from_scenario("relay_v1", seed=104729), 14)
        before_remote = {a: world.memory_for(a) for a in ("a03", "a04")}
        receipt = world.step("a01", relay_witness_action(world.observe("a01")))
        self.assertTrue(receipt["accepted"])
        message = world.communications[-1]
        self.assertEqual(["a02"], message["recipients"])
        self.assertEqual(["a03", "a04"], message["pending_recipients"])
        self.assertEqual(15, message["deliver_round"])
        local_view = world.observe("a02")["messages"][0]
        for hidden_key in ("pending_recipients", "recipients", "delivery_rounds", "deliver_round"):
            self.assertNotIn(hidden_key, local_view)
        for actor_id in ("a03", "a04"):
            self.assertEqual([], world.observe(actor_id)["messages"])
            self.assertEqual(before_remote[actor_id], world.memory_for(actor_id))
        restored = World.from_checkpoint(json.loads(json.dumps(world.checkpoint(), sort_keys=True)))
        self.assertEqual(world.advance_round(), restored.advance_round())
        self.assertEqual(world.state_hash(), restored.state_hash())
        for actor_id in ("a03", "a04"):
            view = restored.observe(actor_id)["messages"][0]
            self.assertEqual(14, view["dispatched_round"])
            self.assertEqual(15, view["delivered_round"])
            record = restored.memory_for(actor_id)[-1]
            self.assertEqual("testimony", record["kind"])
            self.assertEqual("agent_statement_unverified", record["provenance"]["authority"])
            self.assertEqual(15, record["provenance"]["delivered_round"])
        restored.advance_round()
        self.assertTrue(restored.observe("a03")["messages"])
        restored.advance_round()
        self.assertEqual([], restored.observe("a03")["messages"])
        self.assertTrue(any(m["kind"] == "testimony" for m in restored.memory_for("a03")))

    def test_damage_requires_real_materials_and_only_local_witnesses_learn_it(self):
        world = witness(World.from_scenario("relay_v1", seed=104729), 8)
        project = world.projects["floodgate"]
        self.assertFalse(project["complete"])
        self.assertEqual({"stone": 2, "wood": 2}, project["contributed"])
        damage = next(e for e in world.events[-1]["effects"] if e["type"] == "project_damage")
        self.assertEqual({"stone": 2, "wood": 2}, damage["materials_removed"])
        self.assertTrue(damage["was_complete"])
        self.assertFalse(damage["complete"])
        self.assertFalse(any(m["provenance"].get("disruption_id") == "wear" for m in world.memory_for("a01")))
        self.assertTrue(any(m["provenance"].get("disruption_id") == "wear" for m in world.memory_for("a03")))
        before = copy.deepcopy(world.agents["a03"]["inventory"])
        self.assertEqual(2, before["wood"])
        witness(world, 9)
        self.assertTrue(world.projects["floodgate"]["complete"])
        self.assertEqual(0, world.agents["a03"]["inventory"]["wood"])
        self.assertEqual(0, world.agents["a04"]["inventory"]["stone"])
        self.assertEqual(12, sum(world.projects["floodgate"]["contributors"].values()))

    def test_authored_reachability_and_no_repair_counterfactual_keep_distinct_outcomes(self):
        for seed in (104729, 130363):
            with self.subTest(seed=seed):
                world = witness(World.from_scenario("relay_v1", seed=seed), 24)
                self.assertEqual(4, world.outcomes()["alive"])
                self.assertEqual(15, world.outcomes()["health_total"])
                self.assertEqual(96, sum(e["kind"] == "action" and e["accepted"] for e in world.events))
                self.assertEqual(1, world.outcomes()["commitments_fulfilled"])
                # One witnessed construction contribution, then +1 for the gift
                # and +2 for the commitment it actually fulfills.
                self.assertEqual(4, world.agents["a01"]["relationships"]["a02"])
                self.assertTrue(any(e["type"] == "disruption_prevented" and e["event_id"] == "surge" for r in world.events for e in r["effects"]))
                self.assertEqual(world.state_hash(), replay_events(get_scenario("relay_v1"), world.events, seed=seed).state_hash())
                failed = witness(World.from_scenario("relay_v1", seed=seed), 24, repairs=False)
                self.assertEqual(0, failed.outcomes()["alive"])
                self.assertFalse(failed.projects["floodgate"]["complete"])
                self.assertTrue(any(e["type"] == "disruption" and e["event_id"] == "surge" for r in failed.events for e in r["effects"]))
                self.assertTrue(any(e["reason"] == "location_not_reachable" for e in failed.events))
                self.assertEqual(failed.state_hash(), replay_events(get_scenario("relay_v1"), failed.events, seed=seed).state_hash())

    def test_failed_first_witness_is_retained_instead_of_redefined_as_success(self):
        world = witness(World.from_scenario("relay_v1", seed=104729), 24, version=0)
        self.assertEqual(2, world.outcomes()["alive"])
        self.assertEqual(6, world.outcomes()["health_total"])
        self.assertEqual(2, sum(e["kind"] == "action" and not e["accepted"] for e in world.events))
        self.assertTrue(world.projects["floodgate"]["complete"])

    def test_recovery_from_a_rejected_road_plan_has_an_observable_route(self):
        world = witness(World.from_scenario("relay_v1", seed=104729), 12, repairs=False)
        actor_id = "a03"
        rejected = world.step(actor_id, {"action": "move", "target": "relay"}, raw_response='{"action":"move","target":"relay"}')
        self.assertEqual("location_not_reachable", rejected["reason"])
        world.advance_round()
        for target in ("workshop", "spring"):
            self.assertIn(target, world.observe(actor_id)["location"]["neighbors"])
            receipt = world.step(actor_id, {"action": "move", "target": target})
            self.assertTrue(receipt["accepted"])
            world.advance_round()
        self.assertEqual("spring", world.agents[actor_id]["location"])
        self.assertGreater(world.agents[actor_id]["needs"]["health"], 0)
        self.assertTrue(any("location_not_reachable" in m["content"] for m in world.memory_for(actor_id)))

    def test_continuation_preserves_personal_memory_and_exact_transition_chain(self):
        world = witness(World.from_scenario("relay_v1", seed=130363), 9)
        checkpoint = json.loads(json.dumps(world.checkpoint(), sort_keys=True))
        resumed = World.from_checkpoint(checkpoint)
        self.assertEqual(world.memories.export(), resumed.memories.export())
        witness(world, 24)
        witness(resumed, 24)
        self.assertEqual(world.events, resumed.events)
        self.assertEqual(world.state_hash(), resumed.state_hash())


if __name__ == "__main__":
    unittest.main()
