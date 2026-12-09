#!/usr/bin/env python3
"""Read-only run-level campaign analysis; preserves missing and failed evidence.

This is a derived analysis version, not a modification of the frozen campaign.
Historical memory uses authoritative global world ticks, never round numbers.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from society.metrics import compute_metrics, ratio
import society.metrics as metrics_module
from society.interface_metrics import CONTROL_SCOPES, interface_audit, native_termination
import society.interface_metrics as interface_module
from society.records import digest, file_digest, iter_records, read_json, verify_chain, verify_hash_inventory, write_json


def verify_committed_cache(dataset, *, ref=None, repo=ROOT, auditor=None):
    """Allow only missing compiled files, after verifying their pinned Git bytes."""
    repo, dataset = Path(repo).resolve(), Path(dataset).resolve()
    relative = dataset.relative_to(repo).as_posix()
    ref = ref or "refs/remotes/origin/evidence/" + dataset.name
    if auditor is None:
        from scripts.society_verify_committed_dataset import audit_committed_dataset
        auditor = audit_committed_dataset
    committed = auditor(relative, ref=ref, repo=str(repo))
    files = committed.get("files", {})
    missing_raw, mismatches, resolved_derived = [], [], []
    present = set()
    for name, entry in sorted(files.items()):
        path = dataset / name
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(dataset):
            present.add(name)
            actual = file_digest(path)
            if actual != entry["sha256"]:
                mismatches.append({"path": name, "expected": entry["sha256"], "actual": actual})
        elif not path.exists() and name.startswith("compiled/"):
            resolved_derived.append({"path": name, **entry})
        else:
            missing_raw.append(name)
    inventory_path = dataset / "provenance/hashes.sha256"
    if not inventory_path.is_file() or file_digest(inventory_path) != committed.get("inventory_sha256"):
        missing_raw.append("provenance/hashes.sha256 (absent or different from committed bytes)")
    extras = sorted(p.relative_to(dataset).as_posix() for p in dataset.rglob("*")
                    if p.is_file() and p.relative_to(dataset).as_posix() not in files
                    and p.relative_to(dataset).as_posix() != "provenance/hashes.sha256")
    return {"verified": committed.get("verified") is True and not missing_raw and not mismatches and not extras,
            "mode": "pinned_committed_archive_with_derived_cache_omissions",
            "dataset": relative, "requested_ref": ref, "commit": committed.get("commit"),
            "inventory_sha256": committed.get("inventory_sha256"),
            "committed_archive_audit": {k: v for k, v in committed.items() if k != "files"},
            "committed_files": len(files), "present_local_files_verified": len(present) - len(mismatches),
            "derived_files_resolved_from_pinned_git": resolved_derived,
            "missing_or_unsafe_local_raw_sources": missing_raw,
            "local_hash_mismatches": mismatches, "local_unlisted_files": extras}


def selected_ids(event):
    if isinstance(event.get("retrieved_memory_ids"), list):
        return list(event["retrieved_memory_ids"])
    if isinstance(event.get("retrieved_memories"), list):
        return [m["id"] for m in event["retrieved_memories"] if isinstance(m, dict) and m.get("id")]
    return None


def memory_gate(events, initial_state, initial_memory, metadata, threshold=0.8):
    """Reconstruct owned memory before every event and retain eligibility proof.

    Primary eligibility: explicit native output, enabled retrieval, at least one
    owned memory strictly older than pre-action state.tick. A selected current
    owned record satisfies the declared selection gate; selection of an older
    record is separately measured. Unknown measurements are never failed zeros.
    """
    enabled = metadata.get("configuration") in ("episodic", "situated") and not metadata.get("memory_disabled", False)
    known = {}
    ledger_complete = isinstance(initial_memory, dict)
    for actor, records in (initial_memory or {}).items():
        known[actor] = {r["id"]: r for r in records}
    before = initial_state
    eligible = exposed = historical_exposed = unknown = 0
    output_flags_known = native_outputs = model_turns = 0
    membership_violations = []
    availability_disagreements = []
    proof = []
    for event in events:
        actor = event.get("actor_id")
        if event.get("source_kind") == "model":
            model_turns += 1
            flag = (event.get("generation") or {}).get("model_output_received")
            if type(flag) is bool:
                output_flags_known += 1
                native_outputs += flag
            owned = known.get(actor, {})
            global_tick = before.get("tick") if isinstance(before, dict) else None
            historical = sorted(k for k, m in owned.items()
                                if type(m.get("tick")) is int and type(global_tick) is int
                                and m["tick"] < global_tick)
            ids = selected_ids(event)
            invalid = sorted(set(ids or []) - set(owned)) if ledger_complete else []
            if invalid:
                membership_violations.append({"event_index": event.get("event_index"), "actor_id": actor, "ids": invalid})
            available = (event.get("retrieval") or {}).get("available_count")
            if ledger_complete and type(available) is int and available != len(owned):
                availability_disagreements.append({"event_index": event.get("event_index"),
                                                   "recorded": available, "reconstructed": len(owned)})
            is_eligible = bool(flag is True and enabled and historical and ledger_complete and type(global_tick) is int)
            selected_owned = sorted(set(ids or []) & set(owned))
            selected_historical = sorted(set(ids or []) & set(historical))
            if is_eligible:
                eligible += 1
                if ids is None:
                    unknown += 1
                else:
                    exposed += bool(selected_owned)
                    historical_exposed += bool(selected_historical)
            proof.append({
                "event_index": event.get("event_index"), "actor_id": actor,
                "event_round": event.get("tick"), "pre_action_global_tick": global_tick,
                "native_output_received": flag if type(flag) is bool else None,
                "retrieval_enabled": enabled, "historical_owned_ids": historical,
                "selected_ids": ids, "selected_owned_ids": selected_owned if ids is not None else None,
                "selected_historical_ids": selected_historical if ids is not None else None,
                "eligible": is_eligible if ledger_complete and type(global_tick) is int else None,
            })
        added = (event.get("validation") or {}).get("memory_added")
        if isinstance(added, dict):
            for owner, records in added.items():
                bucket = known.setdefault(owner, {})
                for record in records:
                    if record["id"] in bucket and bucket[record["id"]] != record:
                        raise ValueError("conflicting source memory identity")
                    bucket[record["id"]] = record
        elif ledger_complete:
            ledger_complete = False
        before = event.get("state_after")
    selected_rate, historical_rate = ratio(exposed, eligible), ratio(historical_exposed, eligible)
    if unknown or not ledger_complete:
        selected_rate["value"] = historical_rate["value"] = None
    complete_measurement = (ledger_complete and not unknown and not membership_violations
                            and not availability_disagreements and output_flags_known == model_turns)
    return {
        "operationalization": "native output + retrieval enabled + owned memory.tick < pre-action authoritative state.tick",
        "global_tick_not_round": True, "threshold": threshold, "retrieval_enabled": enabled,
        "model_turns": model_turns, "native_outputs_recorded": native_outputs,
        "native_flag_coverage": ratio(output_flags_known, model_turns),
        "eligible_received_outputs": eligible, "unknown_selection_records": unknown,
        "selected_owned_rate": selected_rate, "selected_historical_rate": historical_rate,
        "owned_ledger_complete": ledger_complete,
        "selected_id_membership_violations": membership_violations,
        "available_count_disagreements": availability_disagreements,
        "passes": (selected_rate["value"] >= threshold) if eligible and complete_measurement else None,
        "proof": proof,
        "interpretation": "Selection is an exposure manipulation check, not recall or semantic retrieval precision. Disabled/minimal or empty eligibility has no gate score.",
    }


def outcome(state):
    agents = state.get("agents", {})
    agents = list(agents.values()) if isinstance(agents, dict) else agents
    goals = [g for a in agents for g in a.get("objectives", []) if g.get("kind") != "survive"]
    projects = state.get("projects", {})
    projects = list(projects.values()) if isinstance(projects, dict) else projects
    return {"alive": ratio(sum(a.get("needs", {}).get("health", 0) > 0 for a in agents), len(agents)),
            "task_goals": ratio(sum(g.get("complete") is True for g in goals), len(goals)),
            "projects": ratio(sum(p.get("complete") is True for p in projects), len(projects)),
            "total_health": sum(a.get("needs", {}).get("health", 0) for a in agents)}


def round_timeline(events):
    by_round = defaultdict(lambda: {"model_attempts": 0, "native_outputs": 0, "accepted": 0,
                                   "scripted_attempts": 0, "scripted_accepted": 0,
                                   "rejections": Counter(), "environment_effects": []})
    for event in events:
        tick = event.get("tick")
        row = by_round[tick]
        if event.get("source_kind") == "model":
            row["model_attempts"] += 1
            row["native_outputs"] += (event.get("generation") or {}).get("model_output_received") is True
            row["accepted"] += (event.get("validation") or {}).get("accepted") is True
            if not (event.get("validation") or {}).get("accepted"):
                row["rejections"][(event.get("validation") or {}).get("reason", "unrecorded")] += 1
        elif event.get("source_kind") == "scripted_control":
            row["scripted_attempts"] += 1
            row["scripted_accepted"] += (event.get("validation") or {}).get("accepted") is True
        elif event.get("source_kind") == "environment":
            row["environment_effects"].extend((event.get("validation") or {}).get("effects", []))
        if isinstance(event.get("state_after"), dict):
            row["last_observed_outcome"] = outcome(event["state_after"])
            row["last_event_index"] = event.get("event_index")
    return [{"round": key, **value, "rejections": dict(sorted(value["rejections"].items()))}
            for key, value in sorted(by_round.items(), key=lambda item: (-1 if item[0] is None else item[0]))]


def cognitive_profile(row):
    if row.get("memory_disabled"):
        return str(row.get("configuration")) + "_memory_disabled"
    if row.get("identity_neutral"):
        return str(row.get("configuration")) + "_identity_neutral"
    return row.get("configuration")


def profile(row):
    policy = row.get("control_policy", row.get("control"))
    value = "scripted_control:" + policy if policy else cognitive_profile(row)
    interface = row.get("action_interface", "direct_v1")
    value = str(value) + " / " + interface if interface != "direct_v1" else value
    return str(value) + " / " + row["prompt_style"] if row.get("prompt_style") else value


def declaration_checks(metadata, declared, plan, plan_file_sha256):
    """Model runtime is inapplicable to explicit authored control cohorts."""
    control = declared.get("control")
    expected_source = "scripted_control" if control is not None else "model"
    actual = {
        "model": (metadata.get("model") or {}).get("model_id"),
        "configuration": metadata.get("configuration"), "memory_disabled": metadata.get("memory_disabled", False),
        "identity_neutral": metadata.get("identity_neutral", False), "scenario": metadata.get("scenario_id"),
        "population": metadata.get("population"), "seed": metadata.get("seed"), "rounds": metadata.get("rounds"),
        "action_interface": metadata.get("action_interface", "direct_v1"),
        "source_kind": metadata.get("source_kind"), "control_policy": metadata.get("control_policy"),
        "control_action_scope": metadata.get("control_action_scope"),
        "stop_when_all_incapacitated": metadata.get("stop_when_all_incapacitated", False),
    }
    expected = {k: declared.get(k, False if k in ("memory_disabled", "identity_neutral", "stop_when_all_incapacitated") else None)
                for k in actual}
    expected.update(action_interface=declared.get("action_interface", plan.get("action_interface", "direct_v1")),
                    source_kind=expected_source, control_policy=control,
                    control_action_scope=CONTROL_SCOPES.get(control))
    drift = {k: {"declared": expected[k], "actual": value}
             for k, value in actual.items() if value != expected[k]}
    if metadata.get("plan_id") != plan.get("plan_id") or metadata.get("plan_sha256") != plan_file_sha256:
        drift["plan_binding"] = {"declared_id": plan.get("plan_id"), "actual_id": metadata.get("plan_id"),
                                 "declared_file_sha256": plan_file_sha256, "actual_sha256": metadata.get("plan_sha256")}
    for section in ("generation", "cognition", "runtime"):
        if section == "runtime" and expected_source == "scripted_control":
            continue
        settings = {**plan.get(section, {}), **declared.get(section, {})}
        observed = (metadata.get(section) or {}) if section != "runtime" else (metadata.get("model") or {})
        for key, value in settings.items():
            observed_key = "context_tokens_per_slot" if section == "runtime" and key == "context" else key
            if section == "cognition" and key == "max_prompt_tokens" and expected_source == "scripted_control":
                value = None  # Controls receive the declared character-bounded projection without a native tokenizer.
            if observed.get(observed_key) != value:
                drift[section + "." + key] = {"declared": value, "actual": observed.get(observed_key)}
    if expected_source == "scripted_control" and metadata.get("model") is not None:
        drift["control_model_identity"] = {"declared": None, "actual": metadata.get("model")}
    actual["prompt_style"] = (metadata.get("cognition") or {}).get("prompt_style")
    return actual, drift


def decision_inputs(events):
    """Hash nominal prompt/sampling inputs without the intentionally changed grammar."""
    rows = []
    for event in events:
        if event.get("source_kind") != "model":
            continue
        request = event.get("request") or {}
        messages = request.get("messages")
        keys = ("seed", "temperature", "top_p", "max_tokens")
        complete = isinstance(messages, list) and bool(messages) and all(k in request for k in keys)
        rows.append({"event_index": event.get("event_index"), "round": event.get("tick"),
                     "actor_id": event.get("actor_id"), "complete_request": complete,
                     "request_without_grammar_sha256": digest({"messages": messages, **{k: request.get(k) for k in keys}}) if complete else None,
                     "observation_sha256": digest(event["observation"]) if isinstance(event.get("observation"), dict) else None,
                     "native_output_received": (event.get("generation") or {}).get("model_output_received")})
    return rows


def paired_input_check(left, right):
    """Same prompt construction need not mean equal prompts after worlds diverge."""
    pairs = list(zip(left.get("decision_inputs", []), right.get("decision_inputs", [])))
    aligned = [(a, b) for a, b in pairs if a["actor_id"] == b["actor_id"] and a["round"] == b["round"]]
    measured = [(a, b) for a, b in aligned if a["complete_request"] and b["complete_request"]]
    exact = [(a, b) for a, b in measured if a["request_without_grammar_sha256"] == b["request_without_grammar_sha256"]]
    different = [(a, b) for a, b in measured if a["request_without_grammar_sha256"] != b["request_without_grammar_sha256"]]
    return {"paired_ordinal_requests": len(pairs), "same_actor_and_round": ratio(len(aligned), len(pairs)),
            "complete_request_pair_coverage": ratio(len(measured), len(aligned)),
            "exact_prompt_and_sampling_agreement": ratio(len(exact), len(measured)),
            "first_pair_exact": (pairs[0][0]["request_without_grammar_sha256"] == pairs[0][1]["request_without_grammar_sha256"])
                if pairs and pairs[0] in measured else None,
            "first_different_pair": {"left": different[0][0], "right": different[0][1]} if different else None,
            "intentional_grammar_override_excluded": True,
            "interpretation": "Exact archived messages and sampling inputs are compared by actor/round. Later prompts may differ because earlier choices changed the world. This check does not equate those later decision states."}


def summarize_run(path, declared, plan, plan_file_sha256, verify=True):
    metadata, initial = read_json(path / "run.json"), read_json(path / "initial_state.json")
    events = list(iter_records(path))
    final = read_json(path / "final_state.json") if (path / "final_state.json").exists() else next(
        (e["state_after"] for e in reversed(events) if isinstance(e.get("state_after"), dict)), initial)
    status = read_json(path / "run_status.json") if (path / "run_status.json").exists() else {"status": "unrecorded"}
    memories = read_json(path / "initial_memory.json") if (path / "initial_memory.json").exists() else None
    source_hashes = {f.relative_to(path).as_posix(): file_digest(f) for f in sorted(path.rglob("*")) if f.is_file()}
    verification = {"verified": None, "replayed": False, "requested": verify}
    if verify:
        try:
            verify_chain(events, run_id=metadata["run_id"], header_sha256=digest(metadata))
            from society.runner import verify_run
            verification = {**verify_run(path), "requested": True}
        except Exception as exc:
            verification = {"verified": False, "replayed": False, "requested": True,
                            "error": type(exc).__name__ + ": " + str(exc)}
    metrics = compute_metrics(events, initial, final, metadata)
    actual, drift = declaration_checks(metadata, declared, plan, plan_file_sha256)
    rows = [e for e in events if e.get("source_kind") in ("model", "scripted_control")]
    rejected = Counter((e.get("validation") or {}).get("reason", "unrecorded")
                       for e in rows if not (e.get("validation") or {}).get("accepted"))
    threshold = plan.get("memory_manipulation_gate", {}).get("minimum_fraction_with_at_least_one_selected_memory", 0.8)
    gate = memory_gate(events, initial, memories, metadata, threshold)
    return {
        "run_id": metadata["run_id"], "declared": declared, "actual": actual, "profile": profile(actual),
        "source_directory": path.as_posix(), "source_files_sha256": source_hashes,
        "metadata_sha256": digest(metadata), "source_identity": metadata.get("source"),
        "native_model_and_runtime": metadata.get("model"), "host": metadata.get("runner"),
        "actual_generation_settings": metadata.get("generation"), "actual_cognition_settings": metadata.get("cognition"),
        "status": status, "verification": verification, "declaration_disagreements": drift,
        "achieved_complete_rounds": status.get("rounds_completed"),
        "final_observed_world_round": final.get("round"), "planned_rounds": declared.get("rounds"),
        "terminal_or_censoring_reason": status.get("termination_reason", status.get("failure")),
        "final_outcome": outcome(final), "metrics": metrics, "memory_gate": gate,
        "interface_audit": interface_audit(events, metadata), "native_termination": native_termination(events),
        "decision_inputs": decision_inputs(events),
        "declaration_check_scope": "Native runtime applies only to model cohorts; authored controls are explicitly character-bounded without native tokenizer, and their policy/action scope is checked separately.",
        "round_timeline": round_timeline(events),
        "validator_rejection_reasons": dict(sorted(rejected.items())),
        "action_field_mismatch_count": rejected.get("action_field_mismatch", 0),
        "source_kinds": dict(sorted(Counter(e.get("source_kind", "unknown") for e in events).items())),
        "qualification": [
            "Parser raw_valid recognizes a JSON action; complete required fields and physical feasibility are separate.",
            "Achieved duration and termination reason are retained. Early incapacitation and time limits are not planned-duration completions.",
            "A failed or missing memory exposure gate prevents attribution to delivered episodic support.",
            "Observed trust changes are authored world rules. No consciousness or learned personality is inferred.",
        ],
    }


def _pair_result(left, right, matched_on, comparison_kind, interpretation):
    sources = [(row.get("actual") or {}).get("source_kind", "model") for row in (left, right)]
    rates = [row["metrics"]["by_source"][source]["accepted_action_rate"]["value"]
             for row, source in zip((left, right), sources)]
    durations = [left["achieved_complete_rounds"], right["achieved_complete_rounds"]]
    common = min(durations) if all(type(x) is int for x in durations) else None
    prefix = []
    for row, source in zip((left, right), sources):
        selected = [t for t in row["round_timeline"] if common is not None and type(t["round"]) is int and t["round"] < common]
        accepted_key, attempts_key = ("scripted_accepted", "scripted_attempts") if source == "scripted_control" else ("accepted", "model_attempts")
        prefix.append(ratio(sum(t.get(accepted_key, 0) for t in selected), sum(t.get(attempts_key, 0) for t in selected)))
    memory_rows = [row for row in (left, right) if row["memory_gate"]["retrieval_enabled"] and (row.get("actual") or {}).get("source_kind", "model") == "model"]
    return {
        "comparison_kind": comparison_kind, "matched_on": matched_on,
        "left_run": left["run_id"], "right_run": right["run_id"],
        "left_profile": left["profile"], "right_profile": right["profile"],
        "left_source_kind": sources[0], "right_source_kind": sources[1],
        "accepted_fraction_difference_right_minus_left": rates[1] - rates[0] if all(x is not None for x in rates) else None,
        "endpoint_rounds": durations, "same_achieved_duration": durations[0] == durations[1] if common is not None else None,
        "common_completed_rounds": common, "common_prefix_acceptance": {"left": prefix[0], "right": prefix[1]},
        "endpoint_outcomes": {"left": left["final_outcome"], "right": right["final_outcome"]},
        "memory_exposure_gates_all_passed": all(row["memory_gate"]["passes"] is True for row in memory_rows) if memory_rows else None,
        "strict_native_termination_diagnostics": {name: row.get("native_termination", {}).get("strict_all_outputs_naturally_stopped_without_failure")
                                                 for name, row in (("left", left), ("right", right))},
        "interface_receipts_passed": {name: row.get("interface_audit", {}).get("receipt_checks_passed")
                                      for name, row in (("left", left), ("right", right))},
        "paired_request_inputs": paired_input_check(left, right)
            if comparison_kind == "offered_prompt_with_static_vs_dynamic_grammar" else None,
        "verification_and_declaration_checks_passed": all(row["verification"].get("verified") is True
            and row.get("archive_custody_verified") is True and not row["declaration_disagreements"]
            and row.get("interface_audit", {}).get("receipt_checks_passed", True) is True for row in (left, right)),
        "interpretation": interpretation,
    }


def matched_comparisons(runs):
    groups = defaultdict(lambda: defaultdict(list))
    interface_groups = defaultdict(lambda: defaultdict(list))
    prompt_groups = defaultdict(lambda: defaultdict(list))
    for row in runs:
        d, actual = row["declared"], row.get("actual", {})
        if actual.get("source_kind", "model") != "model":
            continue
        key = (d.get("model"), d.get("scenario"), d.get("seed"), d.get("population"), d.get("rounds"))
        interface = actual.get("action_interface", d.get("action_interface", "direct_v1"))
        cognitive = cognitive_profile(actual) if "configuration" in actual else row["profile"]
        cognition = dict(row.get("actual_cognition_settings") or {})
        prompt_style = cognition.pop("prompt_style", actual.get("prompt_style"))
        model = row.get("native_model_and_runtime") or {}
        # A prompt comparator can change only prompt_style. Cognitive and menu
        # contrasts retain their own prompt style, native settings and source.
        # Worker PID/load timing are intentionally not matching requirements.
        support = {"cognition_except_prompt_style": cognition,
                   "generation": row.get("actual_generation_settings"),
                   "runtime": {k: model.get(k) for k in ("threads", "slots", "context_tokens_per_slot", "cache_prompt", "json_schema", "batch_size", "ubatch_size", "timeout_seconds")},
                   "source_sha256": (row.get("source_identity") or {}).get("source_sha256")}
        support_hash = digest(support)
        groups[(key, interface, prompt_style, support_hash)][cognitive].append(row)
        interface_groups[(key, cognitive, prompt_style, support_hash)][interface].append(row)
        prompt_groups[(key, cognitive, interface, support_hash)][prompt_style].append(row)
    pairs = (("minimal", "episodic"), ("episodic", "situated"), ("minimal", "situated"),
             ("situated", "situated_memory_disabled"), ("situated", "situated_identity_neutral"))
    result = []
    def matching(key):
        return {"model": key[0], "scenario": key[1], "seed": key[2], "population": key[3], "planned_rounds": key[4]}
    for (key, interface, prompt_style, support_hash), group in sorted(groups.items(), key=lambda item: str(item[0])):
        for left_name, right_name in pairs:
            if len(group.get(left_name, [])) != 1 or len(group.get(right_name, [])) != 1:
                continue
            result.append(_pair_result(group[left_name][0], group[right_name][0],
                {**matching(key), "action_interface": interface, "prompt_style": prompt_style,
                 "shared_settings_source_sha256": support_hash}, "cognitive_configuration",
                "Descriptive paired run contrast. Composite profiles differ in multiple supports; ablation removes its declared support. No turn-level independence, p-value or causal adaptation estimate."))
    for (key, cognitive, prompt_style, support_hash), group in sorted(interface_groups.items(), key=lambda item: str(item[0])):
        left_name, right_name = "physical_advice_v1", "physical_affordances_v1"
        if len(group.get(left_name, [])) == 1 and len(group.get(right_name, [])) == 1:
            result.append(_pair_result(group[left_name][0], group[right_name][0],
                {**matching(key), "cognitive_profile": cognitive, "prompt_style": prompt_style,
                 "shared_settings_source_sha256": support_hash}, "offered_prompt_with_static_vs_dynamic_grammar",
                "Both arms use the complete offered-menu prompt construction; the dynamic arm additionally masks physical output choices. Subsequent observations and menus may diverge with their trajectories. Validity supplied by the mask is authored support; endpoint selection quality remains separate."))
    for (key, cognitive, interface, support_hash), group in sorted(prompt_groups.items(), key=lambda item: str(item[0])):
        left_name, right_name = "compact_v2", "grounded_v3"
        if len(group.get(left_name, [])) == 1 and len(group.get(right_name, [])) == 1:
            result.append(_pair_result(group[left_name][0], group[right_name][0],
                {**matching(key), "cognitive_profile": cognitive, "action_interface": interface,
                 "shared_settings_source_sha256": support_hash}, "prompt_interface",
                "Same declared cognitive profile, model family, scenario/seed, native settings and executed source; prompt_style changes from compact_v2 to grounded_v3. Both prompts expose only the resident's local evidence. Later world states can diverge. This is a small public development contrast, not an independent confirmation or learned grounding claim."))
    return result


def physical_reference_comparisons(runs):
    controls = [r for r in runs if (r.get("actual") or {}).get("control_policy") in CONTROL_SCOPES]
    models = [r for r in runs if (r.get("actual") or {}).get("source_kind") == "model"
              and (r.get("actual") or {}).get("action_interface") == "physical_affordances_v1"]
    result = []
    fields = ("scenario", "seed", "population", "rounds")
    for model in models:
        for control in controls:
            if not all(model["actual"].get(k) == control["actual"].get(k) for k in fields):
                continue
            result.append(_pair_result(control, model, {k: model["actual"].get(k) for k in fields},
                "narrower_authored_physical_choice_reference",
                "The authored reference selects only physical menu entries; model grammar also permits four free social branches. These are not identical action spaces. Reference prompts are character-bounded without a native tokenizer. The first-entry control measures an ordering/default reference, not learned planning."))
    return result


def analyze(plan_path, roots, verify=True, committed_archives=False, committed_refs=None):
    if committed_archives and not verify:
        raise ValueError("committed archive verification cannot be combined with no-replay mode")
    plan_path = Path(plan_path)
    plan = read_json(plan_path)
    plan_file_sha256 = file_digest(plan_path)
    declared = {r["run_id"]: r for r in plan["runs"]}
    if len(declared) != len(plan["runs"]):
        raise ValueError("duplicate declared run identity")
    discovered, archives, read_errors, ambiguous = {}, [], [], set()
    for supplied in sorted({Path(p).resolve() for p in roots}):
        if committed_archives and not (supplied / "provenance/hashes.sha256").is_file():
            raise ValueError("committed archive mode requires dataset roots with original inventories")
        if (supplied / "provenance/hashes.sha256").exists():
            receipt = {"directory": supplied.as_posix()}
            try:
                if committed_archives:
                    relative = supplied.relative_to(ROOT).as_posix()
                    receipt.update(verify_committed_cache(supplied, ref=(committed_refs or {}).get(relative)))
                else:
                    receipt.update(verify_hash_inventory(supplied) if verify else {"verified": None, "requested": False})
            except Exception as exc:
                receipt.update(verified=False, error=type(exc).__name__ + ": " + str(exc))
            archives.append(receipt)
        candidates = [supplied] if (supplied / "run.json").is_file() else [p.parent for p in supplied.rglob("run.json")]
        for path in sorted(candidates):
            try:
                run_id = read_json(path / "run.json")["run_id"]
                if run_id in ambiguous:
                    raise ValueError("already ambiguous run identity: " + run_id)
                if run_id in discovered and discovered[run_id] != path:
                    ambiguous.add(run_id)
                    del discovered[run_id]
                    raise ValueError("duplicate run identity across supplied archives: " + run_id)
                discovered[run_id] = path
            except Exception as exc:
                read_errors.append({"source": path.as_posix(), "error": type(exc).__name__ + ": " + str(exc)})
    rows, failed = [], []
    for run_id, declaration in declared.items():
        if run_id not in discovered:
            continue
        try:
            row = summarize_run(discovered[run_id], declaration, plan, plan_file_sha256, verify=verify)
            custody = [a for a in archives if discovered[run_id].is_relative_to(Path(a["directory"]))]
            row["archive_custody_verified"] = all(a.get("verified") is True for a in custody) if custody else None
            rows.append(row)
        except Exception as exc:
            failed.append({"run_id": run_id, "source": discovered[run_id].as_posix(),
                           "error": type(exc).__name__ + ": " + str(exc)})
    model_events = sum(r["source_kinds"].get("model", 0) for r in rows)
    known_native = sum(r["metrics"]["model_generation"].get("model_responses_recorded") or 0 for r in rows)
    analysis_sources = [Path(__file__), Path(metrics_module.__file__), Path(interface_module.__file__), ROOT / "society/records.py"]
    if verify:
        analysis_sources += [ROOT / "society/runner.py", ROOT / "society/world.py", ROOT / "society/parsing.py"]
    if committed_archives:
        analysis_sources.append(ROOT / "scripts/society_verify_committed_dataset.py")
    return {
        "schema": "society-campaign-analysis-v4", "phase": "exploratory derived analysis", "disposition": "Draft / HOLD",
        "plan_id": plan.get("plan_id"), "plan_file_sha256": file_digest(plan_path), "plan_canonical_sha256": digest(plan),
        "analysis_source_sha256": {p.relative_to(ROOT).as_posix(): file_digest(p) for p in analysis_sources if p.is_file()},
        "model_calls_during_analysis": 0, "independent_unit": "run, never resident, turn, or token",
        "declared_runs": list(declared.values()), "planned_runs": len(declared),
        "maximum_planned_actions": sum(r["population"] * r["rounds"] for r in declared.values()),
        "maximum_planned_model_actions": sum(r["population"] * r["rounds"] for r in declared.values() if r.get("control") is None),
        "maximum_planned_authored_control_actions": sum(r["population"] * r["rounds"] for r in declared.values() if r.get("control") is not None),
        "analyzed_runs": len(rows), "missing_run_ids": sorted(set(declared) - set(discovered) - ambiguous),
        "ambiguous_run_ids": sorted(ambiguous),
        "unreadable_runs": failed, "discovery_errors": read_errors,
        "unplanned_discovered_run_ids": sorted(set(discovered) - set(declared)),
        "archive_verification": archives, "runs": rows, "matched_comparisons": matched_comparisons(rows),
        "physical_reference_comparisons": physical_reference_comparisons(rows),
        "archive_verification_mode": ("pinned_committed_archive_with_derived_cache_omissions" if committed_archives
                                      else "fully_materialized" if verify else "not_performed"),
        "recorded_model_turns": model_events, "explicitly_recorded_native_outputs": known_native,
        "recorded_authored_control_turns": sum(r["source_kinds"].get("scripted_control", 0) for r in rows),
        "native_output_flag_coverage": ratio(sum(r["memory_gate"]["native_flag_coverage"]["numerator"] for r in rows), model_events),
        "statistical_tests": None, "semantic_retrieval_precision": None,
        "interpretation_limits": [
            "Missing runs or unknown output flags are not successful zero-error observations.",
            "Early incapacitation is a behavioral endpoint; time/runtime interruption is a separate censoring event.",
            "Displayed acceptance includes accepted wait; useful action and goal outcomes remain separate.",
            "Two seeds provide descriptive replication, not population-wide significance.",
            "Grammar constrains syntax and fields; it is not a model achievement in free generation.",
            "Dynamic physical masks additionally supply observed feasibility; physical-only authored references exclude the models' free social branches.",
            "The strict all-native-outputs-stop diagnostic is derived, not an added preregistered efficacy threshold.",
            "Initial survival is already satisfied; task goals exclude it.",
        ],
    }


def markdown_report(result):
    def fraction(x):
        return "unmeasured" if not x or x.get("value") is None else str(x["numerator"]) + "/" + str(x["denominator"])
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["# Society campaign analysis", "",
             "**Experimental / Draft / HOLD.** Descriptive independent-run comparisons; no turn-level significance test.", "",
             f"Analyzed {result['analyzed_runs']} of {result['planned_runs']} declared runs. "
             f"Recorded {result['recorded_model_turns']} logical model turns and "
             f"{result['explicitly_recorded_native_outputs']} explicitly flagged native outputs. "
             f"Authored control turns are separate: {result.get('recorded_authored_control_turns', 0)}. "
             "See output-flag coverage before treating the latter as a complete total.", "",
             f"Source checks: {sum(r['verification'].get('verified') is True for r in result['runs'])}/{result['analyzed_runs']} run replays verified; "
             f"{sum(a.get('verified') is True for a in result['archive_verification'])}/{len(result['archive_verification'])} supplied archive inventories verified. "
             "Failed or unperformed checks remain recorded and prevent qualified comparisons.", "",
             "## Achieved outcomes", "",
             "| Run | Profile / interface | Rounds achieved / planned | Native / actor turns | Parser valid | World accepted | Alive | Task goals | Memory gate | Native stop | Endpoint reason |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    indexed = {r["run_id"]: r for r in result["runs"]}
    for d in result["declared_runs"]:
        r = indexed.get(d["run_id"])
        if r is None:
            lines.append("| " + cell(d["run_id"]) + " | " + cell(profile(d)) + " | unrecorded | unrecorded | unrecorded | unrecorded | unrecorded | unrecorded | unmeasured | unmeasured | missing or unreadable source |")
            continue
        m, g, gate = r["metrics"], r["metrics"]["model_generation"], r["memory_gate"]
        source = r["actual"].get("source_kind", "model")
        source_metrics = m["by_source"].get(source, m["by_source"]["model"])
        scripted = source == "scripted_control"
        gate_text = "not native (scripted)" if scripted else fraction(gate["selected_owned_rate"]) + " / " + str(gate["passes"])
        termination_text = "not native (scripted)" if scripted else fraction(r["native_termination"]["reported_natural_stop_rate"])
        values = [r["run_id"], r["profile"], str(r["achieved_complete_rounds"]) + "/" + str(r["planned_rounds"]),
                  str(r["native_termination"]["native_outputs"]) + "/" + str(source_metrics["attempts"]), fraction(source_metrics["raw_validity"]),
                  fraction(source_metrics["accepted_action_rate"]), fraction(r["final_outcome"]["alive"]),
                  fraction(r["final_outcome"]["task_goals"]), gate_text, termination_text, r["terminal_or_censoring_reason"]]
        lines.append("| " + " | ".join(cell(v) for v in values) + " |")
    lines += ["", "## Memory exposure and provenance", "",
              "The gate reconstructs each owner's ledger before each action. Historical means memory.tick is strictly less "
              "than the authoritative pre-action global world tick. Event round and observation action count are different "
              "time axes. Exact eligible IDs, selected IDs, ownership checks and selected-historical coverage are in analysis.json.",
              "", "A gate pass means a declared support was delivered often enough. It does not measure recall, semantic "
              "retrieval precision or understanding. Disabled/minimal configurations and empty denominators have no gate score.",
              "", "## Action interface and termination", "",
              "Each run declares its action interface and authorship. Menu audits bind the exact observation, complete offered "
              "list, prompt and effective native grammar to archived receipts. Dynamic physical validity is supplied by the "
              "authored decoder mask; free social proposals remain independently validated. Physical-only random and first-entry "
              "controls are narrower references, not fully action-space-matched model substitutes. Live turns, physical-only "
              "forced waits, menu membership and first-entry selection are reported separately in analysis.json.",
              "", "Native stop fractions condition on explicit received outputs. Explicit EOS, token caps, unknown finishes "
              "and accepted unrepaired naturally stopped actions are separate. The strict all-output stop diagnostic is derived "
              "and does not amend the frozen plan or imply useful behavior. Scripted controls have no native termination score.",
              "", "## Comparisons and limits", "",
              "analysis.json retains paired contrasts within model family, scenario, seed, population and planned duration. "
              "It also reports achieved durations and acceptance over their common completed-round prefix. Endpoint differences "
              "after unequal observation durations remain explicitly qualified.",
              "", "Raw parser validity recognizes an action object; omitted fields may still fail action_field_mismatch. "
              "Accepted waits, authored trust rules and short initial survival are not evidence of collective problem solving. "
              "No consciousness, human-equivalent cognition or learned personality claim follows from these records.",
              "", "## Custody", "",
              "Every consumed run file has an SHA-256 identity in analysis.json. The plan and analysis implementation are "
              "bound separately. Replay/checksum failures, missing runs and unreadable sources remain visible; raw files are unchanged.",
              "", "Archive verification mode: " + result.get("archive_verification_mode", "unrecorded") + ". "
              "In committed-cache mode only absent compiled files may be resolved from immutable Git objects; missing raw sources still fail.",
              "", "Plan file SHA-256: " + result["plan_file_sha256"], ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--no-replay", action="store_true", help="Explicitly mark source verification unperformed")
    modes.add_argument("--committed-archives", action="store_true", help="Verify pinned Git archives; allow absent compiled caches only")
    parser.add_argument("--committed-ref-map", type=Path, help="Optional JSON map of repo-relative dataset paths to immutable evidence refs")
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    output = args.out_dir.resolve()
    if output.exists():
        raise FileExistsError("refusing to replace derived analysis")
    if any(output.is_relative_to(p.resolve()) for p in args.archives):
        raise ValueError("derived output must not mutate a supplied source archive")
    if args.committed_ref_map and not args.committed_archives:
        raise ValueError("a committed ref map requires committed archive mode")
    result = analyze(args.plan, args.archives, verify=not args.no_replay,
                     committed_archives=args.committed_archives,
                     committed_refs=read_json(args.committed_ref_map) if args.committed_ref_map else None)
    output.mkdir(parents=True)
    write_json(output / "analysis.json", result, exclusive=True)
    with (output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(markdown_report(result))
    print(json.dumps({"analyzed_runs": result["analyzed_runs"], "missing_runs": len(result["missing_run_ids"]),
                      "native_outputs": result["explicitly_recorded_native_outputs"],
                      "model_calls": 0, "analysis_sha256": file_digest(output / "analysis.json")}))


if __name__ == "__main__":
    main()

