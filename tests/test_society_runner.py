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
        if isinstance(reply, dict):
            return reply
        return {"raw_text": reply, "error": None, "finish_reason": "stop",
                "generation_requested": True, "model_output_received": True,
                "completion_tokens": 4, "prompt_tokens": 100, "latency_seconds": .01,
                "backend": "synthetic_unit_test_fixture"}


class RunnerTests(unittest.TestCase):
    def test_advice_menu_does_not_constrain_or_repair_an_invalid_model_choice(self):
        from society.records import digest
        from society.schema import action_json_schema
        class AdviceFixture(FixtureAdapter):
            metadata = {**FixtureAdapter.metadata, "json_schema": action_json_schema()}
            def generate(self, messages, **settings):
                self.assert_no_override = "json_schema_override" not in settings
                result = super().generate(messages, **settings)
                result["request"] = {"effective_json_schema": self.metadata["json_schema"],
                                     "grammar_override_applied": False,
                                     "effective_json_schema_sha256": digest(self.metadata["json_schema"])}
                return result
        with tempfile.TemporaryDirectory() as temp:
            adapter = AdviceFixture(['{"action":"move","target":"a01"}'])
            run_experiment(temp, run_id="fixture-advice", scenario=get_scenario("commons"), seed=19,
                           population=1, rounds=1, adapter=adapter, action_interface="physical_advice_v1")
            self.assertTrue(adapter.assert_no_override)
            first = next(e for e in iter_records(temp) if e["source_kind"] == "model")
            self.assertEqual(first["proposed_action"], {"action":"move", "target":"a01"})
            self.assertFalse(first["validation"]["accepted"])
            self.assertFalse(first["parse"]["repaired"])
            self.assertTrue(verify_run(temp)["replayed"])

    def test_declared_affordances_bind_prompt_native_grammar_replay_and_recovery(self):
        from society.records import digest
        from society.recovery import recover_run_checkpoint
        from society.runner import verify_affordance_record
        class MenuFixture(FixtureAdapter):
            def generate(self, messages, **settings):
                result = super().generate(messages, **settings)
                schema = settings["json_schema_override"]
                result["request"] = {"effective_json_schema": copy.deepcopy(schema),
                                     "grammar_override_applied": True,
                                     "effective_json_schema_sha256": digest(schema)}
                return result
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)/"run"
            result = run_experiment(run, run_id="fixture-affordances", scenario=get_scenario("commons"),
                                    seed=19, population=2, rounds=2,
                                    adapter=MenuFixture(['{"action":"wait"}']*4),
                                    action_interface="physical_affordances_v1", prompt_style="compact_v2")
            self.assertTrue(verify_run(run)["replayed"])
            recovered = recover_run_checkpoint(run)
            self.assertEqual(recovered["checkpoint"], read_json(run/"checkpoint.json"))
            first = next(e for e in iter_records(run) if e["source_kind"] == "model")
            self.assertGreater(first["affordances"]["receipt"]["physical_choice_count"], 1)
            altered = copy.deepcopy(first)
            altered["affordances"]["menu"].pop()
            with self.assertRaisesRegex(ValueError, "affordance packet"):
                verify_affordance_record(altered, result["metadata"])
            altered = copy.deepcopy(first)
            altered["generation"]["request"]["effective_json_schema"] = {}
            with self.assertRaisesRegex(ValueError, "native response"):
                verify_affordance_record(altered, result["metadata"])

    def test_native_affordance_transport_receipts_must_match_schema_prompt_and_tokens(self):
        """Authored negative wire fixtures; no native inference is executed."""
        from society.affordances import build_affordances
        from society.records import digest
        from society.runner import verify_affordance_record
        from society.schema import action_json_schema
        from society.world import World
        observation = World.from_scenario('commons', seed=19, population=1).observe('a01')
        packet = build_affordances(observation)
        messages = [{'role': 'user', 'content': json.dumps({'offered_physical_actions': packet['menu']})}]
        for interface in ('physical_affordances_v1', 'physical_advice_v1'):
            with self.subTest(interface=interface):
                dynamic = interface == 'physical_affordances_v1'
                effective = packet['json_schema'] if dynamic else action_json_schema()
                request = {'messages': copy.deepcopy(messages)}
                if dynamic:
                    request['json_schema_override'] = copy.deepcopy(effective)
                metadata = {'action_interface': interface, 'model': {'json_schema': action_json_schema()}}
                record = {
                    'observation': observation, 'affordances': packet, 'request': request,
                    'generation': {
                        'backend': 'local_pinned_llama_cpp', 'model_output_received': True,
                        'request': {'messages': copy.deepcopy(messages), 'effective_json_schema': copy.deepcopy(effective),
                                    'effective_json_schema_sha256': digest(effective), 'grammar_override_applied': dynamic},
                        'native_request': {'json_schema': copy.deepcopy(effective), 'prompt': [11, 22, 33]},
                        'prompt_token_ids': [11, 22, 33],
                    },
                }
                verify_affordance_record(record, metadata)
                altered = copy.deepcopy(record)
                altered['generation']['native_request']['json_schema'] = {}
                with self.assertRaisesRegex(ValueError, 'native transport grammar'):
                    verify_affordance_record(altered, metadata)
                altered = copy.deepcopy(record)
                altered['generation']['request']['messages'] = [{'role': 'user', 'content': 'Different input'}]
                with self.assertRaisesRegex(ValueError, 'native response prompt messages'):
                    verify_affordance_record(altered, metadata)
                altered = copy.deepcopy(record)
                altered['generation']['native_request']['prompt'] = [11, 22, 99]
                with self.assertRaisesRegex(ValueError, 'native transport prompt tokens'):
                    verify_affordance_record(altered, metadata)

    def test_physical_menu_control_is_deterministic_and_explicitly_authored(self):
        with tempfile.TemporaryDirectory() as temp:
            results = []
            for suffix in ("one", "two"):
                path = Path(temp)/suffix
                result = run_experiment(path, run_id="fixture-menu-"+suffix,
                    scenario=get_scenario("storm"), seed=19, population=4, rounds=3,
                    control_policy="menu_random", action_interface="physical_affordances_v1")
                self.assertTrue(verify_run(path)["replayed"])
                self.assertEqual(result["metadata"]["source_kind"], "scripted_control")
                events = [e for e in iter_records(path) if e["source_kind"] != "environment"]
                self.assertTrue(all(e["validation"]["accepted"] for e in events))
                self.assertTrue(all(not e["generation"]["model_output_received"] for e in events))
                results.append([e["proposed_action"] for e in events])
            self.assertEqual(*results)

    def test_auto_prompt_budget_reserves_output_inside_actual_context(self):
        adapter = FixtureAdapter(['{"action":"wait"}'])
        adapter.context = 2048
        with tempfile.TemporaryDirectory() as temp:
            result = run_experiment(Path(temp)/"auto", run_id="fixture-auto-budget",
                                    scenario=get_scenario("commons"), seed=7, population=1,
                                    rounds=1, adapter=adapter, max_tokens=96)
            self.assertEqual(result["metadata"]["cognition"]["max_prompt_tokens"], 1936)
            with self.assertRaisesRegex(ValueError, "per-slot context"):
                run_experiment(Path(temp)/"oversized", run_id="fixture-too-large",
                               scenario=get_scenario("commons"), seed=7, population=1,
                               rounds=1, adapter=adapter, max_prompt_tokens=2000, max_tokens=96)
            self.assertFalse((Path(temp)/"oversized").exists())

    def test_partial_round_continuation_does_not_repeat_applied_actor(self):
        from society.world import World
        config = get_scenario("commons")
        world = World.from_scenario(config, 31, 2)
        world.step("a01", {"action": "wait"}, raw_response='{"action":"wait"}')
        with tempfile.TemporaryDirectory() as temp:
            run_experiment(temp, run_id="fixture-partial", scenario=config, seed=31,
                           population=2, rounds=1, control_policy="wait", initial_checkpoint=world.checkpoint())
            actions = [e for e in iter_records(temp) if e["source_kind"] != "environment"]
            self.assertEqual([e["actor_id"] for e in actions], ["a02"])
            self.assertTrue(verify_run(temp)["replayed"])
            self.assertEqual(read_json(Path(temp)/"final_state.json")["turn"], 2)

    def test_checkpoint_cadence_preserves_every_applied_transition(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp)/name for name in ("turn", "round")]
            for path in paths:
                run_experiment(path, run_id="fixture-"+path.name, scenario=get_scenario("storm"), seed=31,
                               population=4, rounds=3, control_policy="cooperative", checkpoint_cadence=path.name)
                self.assertTrue(verify_run(path)["replayed"])
            self.assertEqual((paths[0]/"checkpoint.json").read_bytes(), (paths[1]/"checkpoint.json").read_bytes())
            self.assertEqual([r["validation"] for r in iter_records(paths[0])],
                             [r["validation"] for r in iter_records(paths[1])])

    def test_checkpoint_world_identity_cannot_be_mislabelled(self):
        from society.world import World
        checkpoint = World.from_scenario(get_scenario("storm"), 7, 2).checkpoint()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "scenario/seed"):
                run_experiment(temp, run_id="fixture-wrong-world", scenario=get_scenario("commons"), seed=7,
                               population=2, rounds=1, control_policy="wait", initial_checkpoint=checkpoint)

    def test_native_dictionary_error_survives_sorted_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = {"raw_text": "", "error": {"type": "OSError", "message": "worker disconnected"},
                   "finish_reason": "error", "generation_requested": True, "model_output_received": False}
            run_experiment(temp, run_id="fixture-dict-error", scenario=get_scenario(), seed=3,
                           population=1, rounds=1, adapter=FixtureAdapter([raw]))
            self.assertTrue(verify_run(temp)["replayed"])
            record = next(iter_records(temp))
            self.assertEqual(record["generation"]["error"], raw["error"])
            self.assertEqual(record["parse"]["error"], 'generation_error: {"message":"worker disconnected","type":"OSError"}')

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
