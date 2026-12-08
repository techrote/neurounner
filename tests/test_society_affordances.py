"""Physical alternatives are authored support; the independent world decides."""
import copy
import importlib.util
import json
import unittest

from society.affordances import AffordanceError, FREE_KINDS, build_affordances
from society.memory import canonical_json, digest
from society.schema import action_json_schema
from society.scenarios import get_scenario
from society.world import World


class AffordanceTests(unittest.TestCase):
    def assert_all_offered_actions_validate_on_cloned_world(self, world, actor_id):
        observation = world.observe(actor_id)
        before = world.checkpoint()
        packet = build_affordances(observation)
        self.assertEqual(before, world.checkpoint())
        self.assertEqual(observation, world.observe(actor_id))
        self.assertEqual(digest(observation), packet['receipt']['observation_sha256'])
        self.assertEqual(digest(packet['menu']), packet['receipt']['menu_sha256'])
        self.assertEqual(digest(packet['json_schema']), packet['receipt']['json_schema_sha256'])
        self.assertEqual(sorted(packet['menu'], key=canonical_json), packet['menu'])
        for action in packet['menu']:
            clone = World.from_checkpoint(json.loads(json.dumps(before, sort_keys=True)))
            receipt = clone.step(actor_id, action, raw_response=canonical_json(action))
            self.assertTrue(receipt['accepted'], (world.scenario_id, actor_id, action, receipt['reason']))
        return packet

    def test_all_offered_physical_actions_apply_across_three_worlds_and_varied_states(self):
        for scenario in ('commons', 'crossroads', 'storm'):
            world = World.from_scenario(scenario, seed=23, population=4)
            for actor_id in world.agent_ids:
                with self.subTest(scenario=scenario, state='initial', actor=actor_id):
                    self.assert_all_offered_actions_validate_on_cloned_world(world, actor_id)
            # Exercise actual resource ownership and incomplete construction,
            # then the authored round-six environmental change without models.
            actor_id = world.agent_ids[0]
            available = world.observe(actor_id)['location']['resources']['wood']
            self.assertGreater(available, 0)
            result = world.step(actor_id, {'action': 'gather', 'resource': 'wood', 'amount': min(3, available)})
            self.assertTrue(result['accepted'])
            world.advance_round()
            self.assert_all_offered_actions_validate_on_cloned_world(world, actor_id)
            for _ in range(5):
                world.advance_round()
            for actor_id in world.agent_ids:
                with self.subTest(scenario=scenario, state='post_disruption', actor=actor_id):
                    self.assert_all_offered_actions_validate_on_cloned_world(world, actor_id)

    def test_exhaustive_physical_subset_matches_authoritative_validator(self):
        world = World.from_scenario('commons', seed=7, population=4)
        actor_id = world.agent_ids[0]
        # An explicitly authored state fixture makes every quantity boundary
        # observable at once; it is not an experimental society history.
        world.agents[actor_id]['inventory'] = {'food': 2, 'water': 3, 'wood': 3, 'stone': 2}
        world.agents[actor_id]['needs']['hunger'] = 0
        world.agents[actor_id]['needs']['thirst'] = 0
        world.projects['shelter']['contributed']['stone'] = 3
        world.assert_invariants()
        packet = build_affordances(world.observe(actor_id))
        candidates = [{'action': 'wait'}]
        candidates += [{'action': 'move', 'target': loc} for loc in world.locations]
        for kind in ('gather', 'consume'):
            candidates += [{'action': kind, 'resource': resource, 'amount': amount}
                           for resource in ('food', 'water', 'wood', 'stone') for amount in range(1, 5)]
        candidates += [{'action': 'build', 'target': project, 'resource': resource, 'amount': amount}
                       for project in world.projects for resource in ('wood', 'stone') for amount in range(1, 5)]
        expected = {canonical_json(a) for a in candidates if world.validate_action(actor_id, a)['accepted']}
        self.assertEqual(expected, {canonical_json(a) for a in packet['menu']})
        # Retain even consumption with zero current need; a policy would drop it.
        for amount in (1, 2, 3):
            self.assertIn({'action': 'consume', 'resource': 'water', 'amount': amount}, packet['menu'])
        self.assertIn({'action': 'build', 'target': 'shelter', 'resource': 'stone', 'amount': 1}, packet['menu'])
        self.assertNotIn({'action': 'build', 'target': 'shelter', 'resource': 'stone', 'amount': 2}, packet['menu'])

    def test_capacity_and_incapacitation_are_physical_not_policy_filters(self):
        config = get_scenario('storm')
        config['rules']['initial_food'] = 9
        config['rules']['initial_water'] = 9
        world = World.from_scenario(config, seed=1, population=4)
        packet = self.assert_all_offered_actions_validate_on_cloned_world(world, 'a01')
        self.assertFalse(any(a['action'] == 'gather' for a in packet['menu']))
        for _ in range(12):
            world.advance_round()
        packet = self.assert_all_offered_actions_validate_on_cloned_world(world, 'a01')
        self.assertEqual([{'action': 'wait'}], packet['menu'])
        self.assertTrue(packet['receipt']['physical_menu_forced_wait'])
        self.assertFalse(packet['receipt']['all_schema_outputs_guaranteed_accepted'])

    def test_hidden_recipient_inventory_and_preferences_do_not_change_menu(self):
        first = World.from_scenario('commons', seed=23, population=4)
        second = World.from_scenario('commons', seed=23, population=4)
        second.agents['a02']['inventory'] = {'food': 9, 'water': 9, 'wood': 0, 'stone': 0}
        second.assert_invariants()
        self.assertEqual(first.observe('a01'), second.observe('a01'))
        packet = build_affordances(first.observe('a01'))
        self.assertEqual(packet, build_affordances(second.observe('a01')))
        changed = first.observe('a01')
        changed['agent']['objectives'] = [{'kind': 'arbitrary preference', 'target': 999}]
        changed['agent']['persona'] = 'No action should be favoured by this text.'
        changed['relationships'] = {'a02': -10}
        altered = build_affordances(changed)
        self.assertEqual(packet['menu'], altered['menu'])
        self.assertEqual(packet['json_schema'], altered['json_schema'])
        self.assertNotEqual(packet['receipt']['observation_sha256'], altered['receipt']['observation_sha256'])
        self.assertFalse(second.validate_action('a01', {'action': 'give', 'target': 'a02', 'resource': 'food', 'amount': 1})['accepted'])

    def test_free_social_branches_are_unchanged_and_all_outputs_are_fresh(self):
        observation = World.from_scenario('commons', seed=23, population=4).observe('a01')
        original = copy.deepcopy(observation)
        first = build_affordances(observation)
        second = build_affordances(observation)
        expected_free = [b for b in action_json_schema()['oneOf']
                         if b['properties']['action']['const'] in FREE_KINDS]
        actual_free = first['json_schema']['oneOf'][len(first['menu']):]
        self.assertEqual(expected_free, actual_free)
        self.assertEqual(first, second)
        first['menu'][0]['action'] = 'tampered'
        first['receipt']['free_action_kinds'].clear()
        first['json_schema']['oneOf'][-1]['properties'].clear()
        self.assertEqual(second, build_affordances(observation))
        self.assertEqual(original, observation)

    def test_missing_or_inconsistent_public_fields_fail_explicitly(self):
        observation = World.from_scenario('storm', seed=23, population=4).observe('a01')
        variants = []
        missing = copy.deepcopy(observation)
        missing.pop('limits')
        variants.append(missing)
        malformed = copy.deepcopy(observation)
        malformed['agent']['inventory']['food'] = True
        variants.append(malformed)
        inconsistent = copy.deepcopy(observation)
        inconsistent['location']['projects'][0]['complete'] = True
        variants.append(inconsistent)
        for value in variants:
            with self.subTest(value=value), self.assertRaises(AffordanceError):
                build_affordances(value)

    @unittest.skipUnless(importlib.util.find_spec('jsonschema'), 'optional independent JSON Schema validator is absent')
    def test_standard_schema_accepts_menu_and_rejects_unoffered_physical_actions(self):
        from jsonschema import Draft7Validator
        observation = World.from_scenario('commons', seed=23, population=4).observe('a01')
        packet = build_affordances(observation)
        Draft7Validator.check_schema(packet['json_schema'])
        validator = Draft7Validator(packet['json_schema'])
        for action in packet['menu']:
            self.assertTrue(validator.is_valid(action))
        for action in ({'action': 'move', 'target': 'unobserved_place'},
                       {'action': 'gather', 'resource': 'wood', 'amount': 3},
                       {'action': 'consume', 'resource': 'food', 'amount': 2},
                       {'action': 'wait', 'world_state': {}}):
            self.assertFalse(validator.is_valid(action), action)
        # Typed social proposals are intentionally not restricted to feasible
        # targets; this condition does not guarantee whole-output acceptance.
        self.assertTrue(validator.is_valid({'action': 'give', 'target': 'unseen', 'resource': 'food', 'amount': 1}))


if __name__ == '__main__':
    unittest.main()
