"""Synthetic unit fixtures for the read-only campaign analysis, never model evidence."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.society_analyze_campaign import (analyze, markdown_report,
                                             declaration_checks, decision_inputs, matched_comparisons, memory_gate, paired_input_check, profile,
                                             verify_committed_cache)
from society.records import digest


def memory(identifier="a01:m1", tick=18):
    return {"id": identifier, "actor_id": "a01", "tick": tick, "kind": "observation",
            "source": "environment", "provenance": {"authority": "direct_observation"}}


def event(ids=None):
    return {"event_index": 1, "tick": 2, "actor_id": "a01", "source_kind": "model",
            "generation": {"model_output_received": True},
            "retrieved_memory_ids": ["a01:m1"] if ids is None else ids,
            "retrieval": {"method": "recency", "available_count": 1},
            "validation": {"memory_added": {}, "accepted": True},
            "state_after": {"tick": 21, "round": 2, "agents": {}}}


class MemoryGateTests(unittest.TestCase):
    def test_global_tick_is_not_round_or_action_count(self):
        row = event()
        result = memory_gate([row], {"tick": 20, "round": 2}, {"a01": [memory()]},
                             {"configuration": "episodic"})
        self.assertEqual(result["eligible_received_outputs"], 1)
        self.assertTrue(result["passes"])
        self.assertEqual(result["proof"][0]["historical_owned_ids"], ["a01:m1"])
        self.assertEqual(result["proof"][0]["pre_action_global_tick"], 20)

    def test_current_record_selection_and_historical_selection_are_separate(self):
        row = event(["a01:m2"])
        row["retrieval"]["available_count"] = 2
        initial = {"a01": [memory(), memory("a01:m2", 20)]}
        result = memory_gate([row], {"tick": 20}, initial, {"configuration": "situated"})
        self.assertTrue(result["passes"])
        self.assertEqual(result["selected_owned_rate"]["value"], 1)
        self.assertEqual(result["selected_historical_rate"]["value"], 0)

    def test_missing_selection_is_unknown_not_a_failed_zero(self):
        row = event()
        del row["retrieved_memory_ids"]
        result = memory_gate([row], {"tick": 20}, {"a01": [memory()]}, {"configuration": "episodic"})
        self.assertEqual(result["eligible_received_outputs"], 1)
        self.assertEqual(result["unknown_selection_records"], 1)
        self.assertIsNone(result["selected_owned_rate"]["value"])
        self.assertIsNone(result["passes"])

    def test_disabled_empty_and_unknown_native_flags_do_not_pass(self):
        for metadata, start in [({"configuration": "minimal"}, 20),
                                ({"configuration": "situated", "memory_disabled": True}, 20),
                                ({"configuration": "episodic"}, 18)]:
            result = memory_gate([event()], {"tick": start}, {"a01": [memory()]}, metadata)
            self.assertEqual(result["eligible_received_outputs"], 0)
            self.assertIsNone(result["passes"])
        row = event()
        row["generation"] = {}
        result = memory_gate([row], {"tick": 20}, {"a01": [memory()]}, {"configuration": "episodic"})
        self.assertEqual(result["native_flag_coverage"]["value"], 0)
        self.assertIsNone(result["passes"])

    def test_foreign_selection_is_not_owned_memory(self):
        result = memory_gate([event(["a02:m1"])], {"tick": 20}, {"a01": [memory()]},
                             {"configuration": "episodic"})
        self.assertEqual(result["selected_owned_rate"]["value"], 0)
        self.assertEqual(result["selected_id_membership_violations"][0]["ids"], ["a02:m1"])
        self.assertIsNone(result["passes"])

    def test_new_memory_is_available_only_after_the_receipt(self):
        first = event([])
        first["retrieval"]["available_count"] = 0
        first["validation"]["memory_added"] = {"a01": [memory("a01:m1", 20)]}
        second = event()
        second["event_index"] = 2
        second["state_after"]["tick"] = 22
        result = memory_gate([first, second], {"tick": 20}, {"a01": []}, {"configuration": "episodic"})
        self.assertEqual([x["eligible"] for x in result["proof"]], [False, True])
        self.assertTrue(result["passes"])


class CampaignTests(unittest.TestCase):
    def test_prompt_styles_keep_cognitive_pairs_and_add_exact_prompt_contrast(self):
        def row(name, configuration, prompt):
            return {"run_id": name, "profile": configuration,
                    "declared": {"model": "lfm", "scenario": "commons", "seed": 7, "population": 4, "rounds": 16},
                    "actual": {"source_kind": "model", "configuration": configuration, "action_interface": "direct_v1"},
                    "actual_cognition_settings": {"prompt_style": prompt, "max_prompt_tokens": 3072},
                    "actual_generation_settings": {"max_tokens": 128},
                    "metrics": {"by_source": {"model": {"accepted_action_rate": {"value": .5}}}},
                    "achieved_complete_rounds": 1, "round_timeline": [{"round": 0, "accepted": 2, "model_attempts": 4}],
                    "memory_gate": {"retrieval_enabled": False, "passes": None}, "final_outcome": {},
                    "verification": {"verified": True}, "archive_custody_verified": True,
                    "declaration_disagreements": {}, "interface_audit": {"receipt_checks_passed": True}}
        rows = [row("ground-min", "minimal", "grounded_v3"), row("ground-sit", "situated", "grounded_v3"),
                row("old-min", "minimal", "compact_v2"), row("old-sit", "situated", "compact_v2")]
        pairs = matched_comparisons(rows)
        self.assertEqual(sum(p["comparison_kind"] == "cognitive_configuration" for p in pairs), 2)
        self.assertEqual(sum(p["comparison_kind"] == "prompt_interface" for p in pairs), 2)
        # A changed token budget is a second treatment, not a pure prompt pair.
        rows[-1]["actual_generation_settings"]["max_tokens"] = 96
        pairs = matched_comparisons(rows)
        self.assertEqual(sum(p["comparison_kind"] == "prompt_interface" for p in pairs), 1)

    def test_interface_pair_checks_actual_prompts_before_trajectory_divergence(self):
        request = {"messages": [{"role": "user", "content": "same initial observed world"}],
                   "seed": 10, "temperature": .7, "top_p": .95, "max_tokens": 96}
        first = {"source_kind": "model", "event_index": 1, "tick": 0, "actor_id": "a01", "request": request}
        left = [first, {**copy.deepcopy(first), "event_index": 2, "actor_id": "a02"}]
        right = copy.deepcopy(left)
        right[0]["request"]["json_schema_override"] = {"intentionally_changed": True}
        right[1]["request"]["messages"][0]["content"] = "observed world after a different action"
        result = paired_input_check({"decision_inputs": decision_inputs(left)}, {"decision_inputs": decision_inputs(right)})
        self.assertTrue(result["first_pair_exact"])
        self.assertEqual(result["exact_prompt_and_sampling_agreement"]["value"], .5)
        self.assertEqual(result["first_different_pair"]["right"]["event_index"], 2)

    def test_control_declaration_has_no_native_runtime_and_keeps_scope(self):
        plan = {"plan_id": "synthetic-plan", "action_interface": "physical_affordances_v1",
                "runtime": {"context": 4096}, "cognition": {"max_prompt_tokens": 3072}}
        declared = {"control": "menu_first", "configuration": "situated"}
        metadata = {"plan_id": plan["plan_id"], "plan_sha256": "file-hash", "source_kind": "scripted_control",
                    "model": None, "control_policy": "menu_first", "configuration": "situated",
                    "action_interface": "physical_affordances_v1", "cognition": {"max_prompt_tokens": None},
                    "control_action_scope": "first canonical physical menu entry; free social proposals excluded"}
        actual, drift = declaration_checks(metadata, declared, plan, "file-hash")
        self.assertEqual(drift, {})
        self.assertIn("menu_first", profile(actual))
        metadata["action_interface"] = "physical_advice_v1"
        metadata["control_action_scope"] = "all model actions"
        _, drift = declaration_checks(metadata, declared, plan, "file-hash")
        self.assertEqual(set(drift), {"action_interface", "control_action_scope"})

    def test_advice_and_dynamic_profiles_cannot_collapse_to_one_configuration(self):
        declared = {"model": "lfm", "scenario": "commons", "seed": 7, "population": 4, "rounds": 16}
        base = {"run_id": "advice", "declared": declared,
                "actual": {**declared, "source_kind": "model", "configuration": "situated", "action_interface": "physical_advice_v1"},
                "metrics": {"by_source": {"model": {"accepted_action_rate": {"value": .5}}}},
                "achieved_complete_rounds": 1, "round_timeline": [{"round": 0, "accepted": 2, "model_attempts": 4}],
                "memory_gate": {"retrieval_enabled": True, "passes": True}, "final_outcome": {},
                "verification": {"verified": True}, "archive_custody_verified": True, "declaration_disagreements": {},
                "interface_audit": {"receipt_checks_passed": True}}
        base["profile"] = profile(base["actual"])
        dynamic = copy.deepcopy(base)
        dynamic["run_id"] = "dynamic"
        dynamic["actual"]["action_interface"] = "physical_affordances_v1"
        dynamic["profile"] = profile(dynamic["actual"])
        self.assertNotEqual(base["profile"], dynamic["profile"])
        pairs = matched_comparisons([base, dynamic])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["comparison_kind"], "offered_prompt_with_static_vs_dynamic_grammar")
        self.assertEqual(pairs[0]["left_run"], "advice")
        self.assertEqual(pairs[0]["right_run"], "dynamic")
        self.assertTrue(pairs[0]["verification_and_declaration_checks_passed"])

    def test_committed_mode_cannot_disable_verification(self):
        with self.assertRaises(ValueError):
            analyze("unopened", [], verify=False, committed_archives=True)

    def test_pairs_report_common_prefix_and_unequal_duration(self):
        left = {"run_id": "a", "profile": "minimal", "declared": {"model": "lfm", "scenario": "commons", "seed": 7, "population": 4, "rounds": 3},
                "metrics": {"by_source": {"model": {"accepted_action_rate": {"value": .5}}}},
                "achieved_complete_rounds": 2, "round_timeline": [
                    {"round": 0, "accepted": 1, "model_attempts": 2},
                    {"round": 1, "accepted": 1, "model_attempts": 2}],
                "memory_gate": {"retrieval_enabled": False, "passes": None},
                "final_outcome": {}, "verification": {"verified": True}, "declaration_disagreements": {}}
        right = copy.deepcopy(left)
        right.update(run_id="b", profile="situated", achieved_complete_rounds=3,
                     memory_gate={"retrieval_enabled": True, "passes": True})
        right["round_timeline"].append({"round": 2, "accepted": 0, "model_attempts": 2})
        pairs = matched_comparisons([left, right])
        self.assertEqual(len(pairs), 1)
        self.assertFalse(pairs[0]["same_achieved_duration"])
        self.assertEqual(pairs[0]["common_completed_rounds"], 2)
        self.assertEqual(pairs[0]["common_prefix_acceptance"]["right"]["denominator"], 4)

    def test_missing_and_unreadable_runs_are_not_zero_performance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            declared = [{"run_id": name, "model": "lfm", "scenario": "commons", "seed": 1,
                         "population": 4, "rounds": 2, "configuration": "minimal"} for name in ("broken", "missing")]
            plan = {"plan_id": "test-only-not-model-evidence", "runs": declared}
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan))
            run = root / "archive/raw/runs/broken"
            run.mkdir(parents=True)
            (run / "run.json").write_text(json.dumps({**declared[0], "plan_id": plan["plan_id"], "plan_sha256": digest(plan)}))
            (run / "initial_state.json").write_text('{"tick":0,"agents":{}}')
            (run / "events-00001.jsonl").write_text('{"broken":\n')
            result = analyze(plan_path, [root / "archive"], verify=False)
            self.assertEqual(result["analyzed_runs"], 0)
            self.assertEqual(result["missing_run_ids"], ["missing"])
            self.assertEqual(result["unreadable_runs"][0]["run_id"], "broken")
            self.assertEqual(result["maximum_planned_actions"], 16)
            self.assertIn("missing or unreadable source", markdown_report(result))
            self.assertEqual(result["model_calls_during_analysis"], 0)

    def test_duplicate_sources_are_ambiguous_not_arbitrarily_chosen(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan = {"plan_id": "test-only", "runs": [{"run_id": "same", "population": 4, "rounds": 2}]}
            (root / "plan.json").write_text(json.dumps(plan))
            for name in ("a", "b"):
                (root / name).mkdir()
                (root / name / "run.json").write_text('{"run_id":"same"}')
            result = analyze(root / "plan.json", [root / "a", root / "b"], verify=False)
            self.assertEqual(result["ambiguous_run_ids"], ["same"])
            self.assertEqual(result["analyzed_runs"], 0)
            self.assertEqual(result["missing_run_ids"], [])


class CommittedCacheTests(unittest.TestCase):
    def fixture(self, root):
        dataset = root / "datasets/test-archive"
        (dataset / "raw").mkdir(parents=True)
        (dataset / "provenance").mkdir()
        raw, compiled = b'{"unit_fixture":true}\n', b'<html>derived unit fixture</html>'
        sha = lambda value: hashlib.sha256(value).hexdigest()
        inventory = (sha(raw) + "  raw/records.jsonl\n" + sha(compiled) + "  compiled/observatory.html\n").encode()
        (dataset / "raw/records.jsonl").write_bytes(raw)
        (dataset / "provenance/hashes.sha256").write_bytes(inventory)
        receipt = {"verified": True, "commit": "1" * 40, "inventory_sha256": sha(inventory),
                   "files": {"raw/records.jsonl": {"sha256": sha(raw), "git_blob": "2" * 40, "bytes": len(raw)},
                             "compiled/observatory.html": {"sha256": sha(compiled), "git_blob": "3" * 40, "bytes": len(compiled)}}}
        def auditor(path, *, ref, repo):
            self.assertEqual(path, "datasets/test-archive")
            self.assertEqual(ref, "immutable-evidence-ref")
            return copy.deepcopy(receipt)
        return dataset, receipt, auditor

    def test_only_missing_derived_cache_is_resolved_from_pinned_objects(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset, _, auditor = self.fixture(root)
            result = verify_committed_cache(dataset, ref="immutable-evidence-ref", repo=root, auditor=auditor)
            self.assertTrue(result["verified"])
            self.assertEqual(result["commit"], "1" * 40)
            self.assertEqual(result["derived_files_resolved_from_pinned_git"][0]["path"], "compiled/observatory.html")
            self.assertFalse((dataset / "compiled/observatory.html").exists())
            (dataset / "raw/records.jsonl").unlink()
            result = verify_committed_cache(dataset, ref="immutable-evidence-ref", repo=root, auditor=auditor)
            self.assertFalse(result["verified"])
            self.assertEqual(result["missing_or_unsafe_local_raw_sources"], ["raw/records.jsonl"])

    def test_committed_failure_is_not_hidden_by_repaired_worktree(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset, receipt, auditor = self.fixture(root)
            receipt.update(verified=False, missing_files=["raw/omitted.log"])
            result = verify_committed_cache(dataset, ref="immutable-evidence-ref", repo=root, auditor=auditor)
            self.assertFalse(result["verified"])
            self.assertEqual(result["committed_archive_audit"]["missing_files"], ["raw/omitted.log"])

    def test_tampered_or_unlisted_materialized_bytes_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset, _, auditor = self.fixture(root)
            (dataset / "raw/records.jsonl").write_text("changed")
            (dataset / "raw/extra.json").write_text("{}")
            result = verify_committed_cache(dataset, ref="immutable-evidence-ref", repo=root, auditor=auditor)
            self.assertFalse(result["verified"])
            self.assertEqual(result["local_hash_mismatches"][0]["path"], "raw/records.jsonl")
            self.assertEqual(result["local_unlisted_files"], ["raw/extra.json"])


if __name__ == "__main__":
    unittest.main()
