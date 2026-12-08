"""Mixed runner integration uses labelled authored fixtures, never native inference."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from society.__main__ import _adapter, parser
from society.records import digest, iter_records
from society.runner import run_experiment, verify_resident_record, verify_run
from society.scenarios import get_scenario


class AuthoredPoolFixture:
    context = 2048
    resident_count = 2
    routes = {"a01": "lfm", "a02": "sprocket"}

    @property
    def metadata(self):
        return {"backend": "local_pinned_llama_cpp_pool", "model_id": "mixed",
                "fixture_authorship": "human-authored unit-test fixture; zero native calls",
                "routes": self.routes, "routes_sha256": digest(self.routes),
                "resident_count": 2, "logical_resident_count": 2,
                "started_process_count": 2, "qualified_worker_count": 2, "resident_processes": 2,
                "family_workers": {f: {"model": {"id": "fake-" + f}} for f in self.routes.values()}}

    def count_tokens(self, messages):
        return 100

    def generate(self, messages, **kwargs):
        actor = json.loads(messages[-1]["content"])["current_observation"]["agent"]["id"]
        family = self.routes[actor]
        return {"raw_text": '{"action":"wait"}', "error": None,
                "backend": "labelled_authored_fixture", "model": {"id": "fake-" + family},
                "finish_reason": "fixture", "model_output_received": True,
                "generation_requested": True, "latency_seconds": 0,
                "prompt_tokens": 100, "completion_tokens": 5,
                "request": {"messages": copy.deepcopy(messages)},
                "resident_route": {"actor_id": actor, "family": family,
                    "routes_sha256": digest(self.routes), "messages_sha256": digest(messages),
                    "declared_resident_count": 2, "logical_resident_count": 2,
                    "scheduling": "globally_serial", "fallback_used": False}}


class MixedIntegrationTests(unittest.TestCase):
    def test_serial_runner_replay_and_recovery_bind_each_fixture_actor(self):
        from society.recovery import recover_run_checkpoint
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            result = run_experiment(run, run_id="authored-mixed-fixture", scenario=get_scenario("commons"),
                                    seed=19, population=2, rounds=2, adapter=AuthoredPoolFixture())
            self.assertEqual(result["metadata"]["scheduler"]["model_instances"], 2)
            self.assertEqual(result["metadata"]["scheduler"]["simultaneous_model_executions"], 1)
            self.assertTrue(verify_run(run)["replayed"])
            recovered = recover_run_checkpoint(run, out_checkpoint=Path(temp) / "recovered.json")
            self.assertTrue(recovered)
            event = next(e for e in iter_records(run) if e["source_kind"] == "model")
            for field, value in [("actor_id", "unknown"), ("family", "wrong"),
                                 ("messages_sha256", "0" * 64), ("fallback_used", True)]:
                changed = copy.deepcopy(event)
                changed["generation"]["resident_route"][field] = value
                with self.assertRaises(ValueError):
                    verify_resident_record(changed, result["metadata"])
            changed = copy.deepcopy(event)
            changed["generation"]["model"] = {"id": "wrong-pinned-worker"}
            with self.assertRaises(ValueError):
                verify_resident_record(changed, result["metadata"])
            changed = copy.deepcopy(event)
            changed["generation"].pop("resident_route")
            with self.assertRaises(ValueError):
                verify_resident_record(changed, result["metadata"])

    def test_population_must_match_explicit_routes(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "exactly the world actor"):
                run_experiment(Path(temp) / "run", run_id="bad-routes", scenario=get_scenario("commons"),
                               seed=19, population=4, rounds=1, adapter=AuthoredPoolFixture())

    def test_cli_constructs_two_unstarted_pinned_workers_without_native_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "routes.json"
            path.write_text(json.dumps(AuthoredPoolFixture.routes))
            args = parser().parse_args(["run", "--model", "mixed", "--routes", str(path),
                                        "--out", str(Path(temp) / "out"), "--run-id", "constructor-only"])
            adapter = _adapter(args)
            self.assertEqual(adapter.resident_count, 2)
            self.assertEqual(adapter.metadata["started_process_count"], 0)
            self.assertEqual(adapter.context, 2048)
            self.assertEqual(adapter.routes, AuthoredPoolFixture.routes)
            with self.assertRaisesRegex(ValueError, "one slot"):
                _adapter(args, settings={"slots": 2})


if __name__ == "__main__":
    unittest.main()
