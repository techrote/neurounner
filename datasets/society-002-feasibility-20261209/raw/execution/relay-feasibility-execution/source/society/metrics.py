"""Descriptive run-level science for persistent societies.

Raw syntax, repairs, physical validation, termination and task outcomes remain
separate. A run is the replication unit. Missing measures are null, never zero.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import re
from typing import Any, Iterable

SCHEMA = "society-metrics-v4"
SOURCE_KINDS = ("model", "scripted_control")


def ratio(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def _numeric(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _number(record: dict, *names: str) -> float | None:
    for name in names:
        value = record.get(name)
        if _numeric(value):
            return float(value)
    return None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    x = (len(values) - 1) * q
    low, high = math.floor(x), math.ceil(x)
    return values[low] + (values[high] - values[low]) * (x - low)


def _distribution(values: list[float]) -> dict:
    return {"samples": len(values), "min": min(values) if values else None,
            "median": _percentile(values, .5), "p95": _percentile(values, .95),
            "max": max(values) if values else None,
            "mean": sum(values) / len(values) if values else None}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _items(value: Any) -> list[dict]:
    if isinstance(value, dict):
        return [dict(v, id=v.get("id", k)) for k, v in value.items() if isinstance(v, dict)]
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _agents(state: dict) -> dict[str, dict]:
    return {str(a["id"]): a for a in _items(state.get("agents", {})) if "id" in a}


def _action(event: dict) -> dict:
    action = event.get("proposed_action")
    if not isinstance(action, dict):
        action = (event.get("parse") or {}).get("action")
    return action if isinstance(action, dict) else {}


def _accepted(event: dict) -> bool:
    return (event.get("validation") or {}).get("accepted") is True


def _effects(event: dict) -> list[dict]:
    return (event.get("validation") or {}).get("effects", event.get("effects", [])) or []


def _source_metrics(events: list[dict]) -> dict:
    n = len(events)
    repaired = [e for e in events if (e.get("parse") or {}).get("repaired") is True]
    rejected = Counter(str((e.get("validation") or {}).get("reason", "unrecorded")) for e in events if not _accepted(e))
    return {
        "attempts": n,
        "raw_validity": ratio(sum((e.get("parse") or {}).get("raw_valid") is True for e in events), n),
        "parsed_action_rate": ratio(sum(bool(_action(e)) for e in events), n),
        "repair_rate": ratio(len(repaired), n),
        "accepted_action_rate": ratio(sum(_accepted(e) for e in events), n),
        "accepted_unrepaired_rate": ratio(sum(_accepted(e) and (e.get("parse") or {}).get("raw_valid") is True
                                             and (e.get("parse") or {}).get("repaired") is not True for e in events), n),
        "repair_acceptance_rate": ratio(sum(_accepted(e) for e in repaired), len(repaired)),
        "rejection_reasons": dict(sorted(rejected.items())),
        "proposed_action_counts": dict(sorted(Counter(str(_action(e).get("action", "unparsed")) for e in events).items())),
        "accepted_action_counts": dict(sorted(Counter(str(_action(e).get("action", "unparsed")) for e in events if _accepted(e)).items())),
        "argument_fields": _argument_fields(events),
    }


def _argument_fields(events: list[dict]) -> dict:
    """Count omitted fields independently of JSON parsing and world outcomes.

    A correctly named field may still contain an invalid type/value. This audit
    deliberately does not call field presence a full schema or semantic pass.
    """
    from .schema import ACTION_JSON_SCHEMA
    schemas = {branch["properties"]["action"]["const"]: branch
               for branch in ACTION_JSON_SCHEMA["oneOf"]}
    known = complete = extra_free = unknown = unparsed = 0
    omitted, unexpected = Counter(), Counter()
    for event in events:
        action = _action(event)
        if not action:
            unparsed += 1
            continue
        schema = schemas.get(action.get("action")) if isinstance(action.get("action"), str) else None
        if schema is None:
            unknown += 1
            continue
        known += 1
        missing = set(schema["required"]) - set(action)
        extras = set(action) - set(schema["properties"])
        complete += not missing
        extra_free += not extras
        omitted.update(missing)
        unexpected.update(extras)
    return {"known_action_proposals": known, "unknown_action_proposals": unknown,
            "unparsed_attempts": unparsed,
            "required_fields_present": ratio(complete, known),
            "no_unexpected_fields": ratio(extra_free, known),
            "missing_field_counts": dict(sorted(omitted.items())),
            "unexpected_field_counts": dict(sorted(unexpected.items())),
            "note": "Field-presence denominators contain parsed proposals with a known action only. Types, values, grounding and physical validity remain separate world checks."}


def _generation_metrics(events: list[dict]) -> dict:
    gs = [e.get("generation") or {} for e in events]
    latency = [x for g in gs if (x := _number(g, "latency_seconds", "latency_s", "wall_s")) is not None and x >= 0]
    inputs = [x for g in gs if (x := _number(g, "prompt_tokens", "input_tokens")) is not None and x >= 0]
    outputs = [x for g in gs if (x := _number(g, "completion_tokens", "generated_tokens", "output_tokens")) is not None and x >= 0]
    paired = [(t, w) for g in gs if (t := _number(g, "completion_tokens", "generated_tokens", "output_tokens")) is not None
              and (w := _number(g, "latency_seconds", "latency_s", "wall_s")) is not None and w > 0 and t >= 0]
    rss = [x for g in gs if (x := _number(g, "peak_rss_bytes", "rss_peak_bytes", "rss_bytes")) is not None]
    queue = [x for g in gs if (x := _number(g, "queue_seconds", "queue_wait_s")) is not None]
    received = [g for g in gs if g.get("model_output_received") is True or g.get("model_generated") is True]
    received_known = [g for g in gs if type(g.get("model_output_received", g.get("model_generated"))) is bool]
    submitted_known = [g for g in gs if type(g.get("generation_requested")) is bool]
    return {
        "attempts": len(gs), "logical_turn_attempts": len(gs),
        "submitted_call_attempts": sum(g.get("generation_requested") is True for g in gs) if submitted_known else None,
        "submission_flag_coverage": ratio(len(submitted_known), len(gs)),
        "model_responses_recorded": len(received) if received_known else None,
        "native_output_flag_coverage": ratio(len(received_known), len(gs)),
        "explicit_model_generated_flags": sum(g.get("model_generated") is True for g in gs),
        "scaffolding_failures_without_generation": sum(g.get("model_generated") is False and g.get("error") is not None for g in gs),
        "finish_reasons": dict(sorted(Counter(str(g.get("finish_reason", "unrecorded")) for g in gs).items())),
        "nonempty_rate": ratio(sum(bool(str(g.get("raw_text", "")).strip()) for g in gs), len(gs)),
        "explicit_eos_rate": ratio(sum(g.get("finish_reason") == "eos" or g.get("stop_type") == "eos" or g.get("eos_terminated") is True for g in gs), len(gs)),
        "reported_stop_rate": ratio(sum(g.get("finish_reason") == "stop" for g in gs), len(gs)),
        "token_cap_rate": ratio(sum(g.get("finish_reason") in {"length", "max_tokens", "token_limit"} for g in gs), len(gs)),
        "failure_rate": ratio(sum(bool(g.get("error")) or g.get("finish_reason") in {"error", "timeout", "cancelled", "context_budget_exceeded", "prompt_error", "adapter_exception"} for g in gs), len(gs)),
        "latency_s": _distribution(latency), "prompt_tokens": _distribution(inputs),
        "completion_tokens": _distribution(outputs), "total_measured_completion_tokens": int(sum(outputs)),
        "completion_tokens_per_generation_wall_second": sum(t for t, _ in paired) / sum(w for _, w in paired) if paired else None,
        "throughput_paired_records": len(paired),
        "measured_generation_wall_s": sum(latency) if latency else None,
        "maximum_reported_rss_bytes": max(rss) if rss else None, "rss_records": len(rss),
        "queue_wait_s": _distribution(queue),
        "grammar_constraint_counts": dict(Counter(
            str((g.get("request") or {}).get("grammar_constrained", "unrecorded"))
            for g in gs)),
        "note": "Throughput includes prefill and decoding. RSS is the maximum worker observation, not a sum across logical residents. Submission attempted is not proof the server executed. Unknown legacy response flags are unmeasured. Grammar-constrained syntax validity includes decoder scaffolding and is not free-generation competence.",
    }


def _repetition(events: list[dict]) -> dict:
    action_previous, raw_previous, streaks = {}, {}, defaultdict(int)
    action_pairs = action_repeats = raw_pairs = raw_repeats = trigrams = repeated_trigrams = longest = 0
    for event in events:
        actor, action = str(event.get("actor_id", "unknown")), _action(event)
        if action:
            encoded = _canonical(action)
            if actor in action_previous:
                action_pairs += 1
                equal = encoded == action_previous[actor]
                action_repeats += equal
                streaks[actor] = streaks[actor] + 1 if equal else 1
            else:
                streaks[actor] = 1
            action_previous[actor] = encoded
            longest = max(longest, streaks[actor])
        else:
            # A failed parse interrupts a streak. Do not join two valid actions
            # across an intervening malformed attempt and call them consecutive.
            action_previous.pop(actor, None)
            streaks[actor] = 0
        if event.get("source_kind") != "model":
            continue
        raw = str((event.get("generation") or {}).get("raw_text", ""))
        normalized = " ".join(raw.lower().split())
        if normalized:
            if actor in raw_previous:
                raw_pairs += 1
                raw_repeats += normalized == raw_previous[actor]
            raw_previous[actor] = normalized
        else:
            raw_previous.pop(actor, None)
        words = re.findall(r"\w+|[^\w\s]", raw.lower())
        grams = [tuple(words[i:i + 3]) for i in range(max(0, len(words) - 2))]
        trigrams += len(grams)
        repeated_trigrams += len(grams) - len(set(grams))
    return {
        "consecutive_same_action_rate": ratio(action_repeats, action_pairs),
        "consecutive_same_model_text_rate": ratio(raw_repeats, raw_pairs),
        "within_response_repeated_trigram_rate": ratio(repeated_trigrams, trigrams),
        "longest_identical_action_streak": longest,
        "note": "Repeated gathering/eating may be appropriate. Unparseable attempts are not invented waits. These are descriptive text/action counts.",
    }


def _js_divergence(distributions: list[Counter]) -> float | None:
    if len(distributions) < 2 or any(not sum(d.values()) for d in distributions):
        return None
    vocabulary = set().union(*(d.keys() for d in distributions))
    normalized = [{k: d.get(k, 0) / sum(d.values()) for k in vocabulary} for d in distributions]
    mean = {k: sum(p[k] for p in normalized) / len(normalized) for k in vocabulary}
    return sum(sum(p[k] * math.log(p[k] / mean[k]) for k in vocabulary if p[k]) for p in normalized) / len(normalized)


def _goal_summary(state: dict) -> dict:
    residents = _agents(state)
    objectives = [o for a in residents.values() for o in a.get("objectives", []) if isinstance(o, dict)]
    by_kind = defaultdict(list)
    for objective in objectives:
        by_kind[str(objective.get("kind", "unknown"))].append(objective)
    tasks = [o for o in objectives if o.get("kind") != "survive"]
    health = [float(n) for a in residents.values() if _numeric(n := a.get("needs", {}).get("health"))]
    projects = _items(state.get("projects", {}))
    commitments = _items(state.get("commitments", []))
    statuses = Counter(str(c.get("status", "unknown")) for c in commitments)
    closed = sum(statuses[k] for k in ("fulfilled", "broken"))
    return {
        "objective_completion": ratio(sum(o.get("complete") is True for o in objectives), len(objectives)),
        "non_survival_objective_completion": ratio(sum(o.get("complete") is True for o in tasks), len(tasks)),
        "by_objective_kind": {k: ratio(sum(o.get("complete") is True for o in v), len(v)) for k, v in sorted(by_kind.items())},
        "project_completion": ratio(sum(p.get("complete") is True for p in projects), len(projects)),
        "projects": {p["id"]: {k: p.get(k) for k in ("requirements", "contributed", "contributors", "complete")} for p in projects if "id" in p},
        "health": _distribution(health), "surviving_residents": sum(h > 0 for h in health) if health else None,
        "commitment_status_counts": dict(statuses),
        "fulfilled_closed_commitment_rate": ratio(statuses["fulfilled"], closed),
        "open_commitments_censored": statuses["open"],
    }


def _belief_summary(state: dict) -> dict:
    facts = state.get("facts", {})
    assessed = false = unsupported = total = 0
    records = []
    for actor, resident in _agents(state).items():
        for key, belief in resident.get("beliefs", {}).items():
            if not isinstance(belief, dict):
                continue
            total += 1
            unsupported += belief.get("kind") in {"unsupported", "unsupported_assertion"} or not belief.get("source")
            if key in facts:
                assessed += 1
                mismatch = _canonical(belief.get("value")) != _canonical(facts[key])
                false += mismatch
                records.append({"actor_id": actor, "key": key, "value": belief.get("value"),
                                "ground_truth": facts[key], "false": mismatch,
                                "source": belief.get("source"), "kind": belief.get("kind")})
    return {
        "declared_beliefs": total, "assessable_false_belief_rate": ratio(false, assessed),
        "unsupported_declared_belief_rate": ratio(unsupported, total), "records": records,
        "note": "Only explicit structured declarations are assessed. No belief is not correct knowledge. Dynamic resource facts can change, so disagreement can reflect stale observation, not deception. JSON types are compared exactly.",
    }


def _memory_metrics(events: list[dict]) -> dict:
    retrieved = valid_ids = checked_ids = provenance_missing = 0
    by_kind, retrieval_counts = Counter(), []
    logical_turns = measured_turns = request_turns = request_selected_turns = 0
    received_turns = received_selected_turns = available_turns = 0
    memory_enabled_available_turns = enabled_available_selected_turns = 0
    budget_measured_turns = budget_omissions = budget_empty_turns = 0
    available_counts = []
    for event in events:
        if event.get("source_kind") != "model":
            continue
        logical_turns += 1
        memories = event.get("retrieved_memories")
        ids = event.get("retrieved_memory_ids")
        recorded = isinstance(ids, list) or isinstance(memories, list)
        memories = memories if isinstance(memories, list) else []
        if not isinstance(ids, list):
            ids = [m.get("id") for m in memories if isinstance(m, dict) and m.get("id")]
        if recorded:
            measured_turns += 1
            retrieval_counts.append(float(len(ids)))
        retrieved += len(ids)
        retrieval = event.get("retrieval") or {}
        available = retrieval.get("available_count")
        if type(available) is int and available >= 0:
            available_counts.append(float(available))
            available_turns += available > 0
            enabled = retrieval.get("method") not in (None, "none") and not retrieval.get("memory_disabled")
            if enabled and available > 0 and recorded:
                memory_enabled_available_turns += 1
                enabled_available_selected_turns += bool(ids)
        omitted = retrieval.get("budget_removed_ids")
        if isinstance(omitted, list):
            budget_measured_turns += 1
            budget_omissions += len(omitted)
            budget_empty_turns += bool(omitted) and not ids and recorded
        has_request = bool((event.get("request") or {}).get("messages"))
        if has_request and recorded:
            request_turns += 1
            request_selected_turns += bool(ids)
            if (event.get("generation") or {}).get("model_output_received") is True:
                received_turns += 1
                received_selected_turns += bool(ids)
        for memory in memories:
            if not isinstance(memory, dict):
                provenance_missing += 1
                continue
            by_kind[str(memory.get("kind", "unrecorded"))] += 1
            if not memory.get("source") and not memory.get("source_id") and not memory.get("provenance"):
                provenance_missing += 1
        eligible = event.get("eligible_memory_ids")
        if isinstance(eligible, list):
            checked_ids += len(ids)
            valid_ids += sum(i in set(eligible) for i in ids)
    return {
        "retrieved_memory_records": retrieved if measured_turns else None,
        "selection_record_coverage": ratio(measured_turns, logical_turns),
        "retrieval_count_per_model_turn": _distribution(retrieval_counts),
        "available_memory_count_per_model_turn": _distribution(available_counts),
        "turns_with_available_memory": available_turns if available_counts else None,
        "archived_requests_with_selected_memory": ratio(request_selected_turns, request_turns),
        "received_outputs_with_selected_memory": ratio(received_selected_turns, received_turns),
        "enabled_available_turns_with_selected_memory": ratio(enabled_available_selected_turns, memory_enabled_available_turns),
        "budget_removed_memory_selections": budget_omissions if budget_measured_turns else None,
        "turns_with_all_selected_memories_removed_by_budget": budget_empty_turns if budget_measured_turns else None,
        "configured_memory_without_realized_selection": (
            enabled_available_selected_turns == 0 if memory_enabled_available_turns else None),
        "retrieved_provenance_kinds": dict(sorted(by_kind.items())),
        "retrieval_membership_precision": ratio(valid_ids, checked_ids),
        "retrieved_records_missing_source_provenance": provenance_missing,
        "semantic_retrieval_precision": None, "memory_retention": None,
        "note": "Selection and request exposure are manipulation checks, not remembered understanding. A configured episodic profile may deliver zero memories after budget trimming. Archived requests alone do not prove native execution; received-output coverage uses the explicit adapter flag. Membership requires an explicit eligibility set; semantic relevance needs independent labels.",
    }


def _information(events: list[dict], final_state: dict) -> dict:
    delivered, exposed, output_exposed = defaultdict(set), defaultdict(set), defaultdict(set)
    messages = final_state.get("messages", final_state.get("communications", []))
    claim_messages = [m for m in messages if isinstance(m, dict) and isinstance(m.get("claim"), dict)] if isinstance(messages, list) else []
    for message in claim_messages:
        delivered[_canonical(message["claim"])].update(str(x) for x in message.get("recipients", []))
    for event in events:
        if event.get("source_kind") != "model" or not (event.get("request") or {}).get("messages"):
            continue
        view = event.get("projected_observation")
        if not isinstance(view, dict):
            continue
        evidence = list(view.get("messages", [])) + list(event.get("retrieved_memories") or [])
        for record in evidence:
            if isinstance(record, dict) and isinstance(record.get("claim"), dict):
                exposed[_canonical(record["claim"])].add(str(event.get("actor_id")))
                if (event.get("generation") or {}).get("model_output_received") is True:
                    output_exposed[_canonical(record["claim"])].add(str(event.get("actor_id")))
    return {
        "claim_message_count": len(claim_messages),
        "claim_messages_with_actual_recipients": sum(bool(m.get("recipients")) for m in claim_messages),
        "claim_messages_with_pending_recipients": sum(bool(m.get("pending_recipients")) for m in claim_messages),
        "pending_claim_recipient_slots": sum(len(m.get("pending_recipients") or []) for m in claim_messages),
        "distinct_delivered_recipients_by_claim": {k: sorted(v) for k, v in sorted(delivered.items())},
        "distinct_model_prompt_recipients_by_claim": {k: sorted(v) for k, v in sorted(exposed.items())},
        "distinct_native_output_conditioned_recipients_by_claim": {k: sorted(v) for k, v in sorted(output_exposed.items())},
        "note": "Queued recipients are not delivery. World delivery, archived request exposure and exposure on an explicitly received native output are distinct. None proves understanding or use. Scenario-fixture rumours remain authored stimuli.",
    }


def _resource_stocks(state: dict) -> dict:
    """Observer-only material accounting; these totals never enter cognition."""
    locations = state.get("locations")
    agents = state.get("agents")
    projects = state.get("projects")
    complete = all(isinstance(x, (dict, list)) for x in (locations, agents, projects))
    buckets = {"at_locations": Counter(), "owned_inventory": Counter(), "committed_projects": Counter()}
    invalid = 0
    for label, collection, field in (("at_locations", locations, "resources"),
                                     ("owned_inventory", agents, "inventory"),
                                     ("committed_projects", projects, "contributed")):
        for item in _items(collection):
            values = item.get(field)
            if not isinstance(values, dict):
                invalid += 1
                continue
            for resource, amount in values.items():
                if _numeric(amount) and amount >= 0:
                    buckets[label][str(resource)] += amount
                else:
                    invalid += 1
    measured = complete and invalid == 0
    resources = sorted(set(("food", "water", "wood", "stone")).union(*(b.keys() for b in buckets.values())))
    return {"complete_snapshot": measured, "invalid_stock_fields": invalid,
            "by_resource": {resource: {**{label: values[resource] for label, values in buckets.items()},
                                        "total": sum(values[resource] for values in buckets.values()) if measured else None}
                            for resource in resources}}


def _resources(events: list[dict], initial_state: dict, final_state: dict) -> dict:
    initial, final = _resource_stocks(initial_state), _resource_stocks(final_state)
    flows = {name: Counter() for name in ("gathered", "consumed", "given", "built", "regrown", "disruption_delta", "project_material_lost")}
    source_flows = {kind: {name: Counter() for name in ("gathered", "consumed", "given", "built")}
                    for kind in SOURCE_KINDS}
    consumed_events = measured_need = measured_capacity = zero_reduction = 0
    need_reduction = potential_reduction = excess_reduction_capacity = 0
    missing_effects = 0
    for event in events:
        effects = (event.get("validation") or {}).get("effects", event.get("effects"))
        if not isinstance(effects, list):
            missing_effects += 1
            continue
        for effect in effects:
            if not isinstance(effect, dict):
                continue
            kind, resource, amount = effect.get("type"), effect.get("resource"), effect.get("amount")
            label = {"gather": "gathered", "consume": "consumed", "give": "given",
                     "build": "built", "regrowth": "regrown"}.get(kind)
            if label and isinstance(resource, str) and _numeric(amount):
                flows[label][resource] += amount
                if event.get("source_kind") in source_flows and label in source_flows[event["source_kind"]]:
                    source_flows[event["source_kind"]][label][resource] += amount
            if kind == "disruption" and isinstance(resource, str) and _numeric(effect.get("resource_delta")):
                flows["disruption_delta"][resource] += effect["resource_delta"]
            if kind == "project_damage":
                for material, removed in (effect.get("materials_removed") or {}).items():
                    if _numeric(removed):
                        flows["project_material_lost"][material] += removed
            if kind == "consume":
                consumed_events += 1
                reduction = effect.get("need_reduction")
                if _numeric(reduction) and reduction >= 0:
                    measured_need += 1
                    need_reduction += reduction
                    zero_reduction += reduction == 0
                    restore = ((event.get("observation") or {}).get("limits") or {}).get(str(resource) + "_restore")
                    if _numeric(restore) and restore > 0 and _numeric(amount) and amount >= 0:
                        measured_capacity += 1
                        potential_reduction += amount * restore
                        excess_reduction_capacity += max(0, amount * restore - reduction)
    resources = sorted(set(initial["by_resource"]) | set(final["by_resource"]))
    balance = {}
    for resource in resources:
        start = initial["by_resource"].get(resource, {}).get("total")
        end = final["by_resource"].get(resource, {}).get("total")
        delta = -flows["consumed"][resource] + flows["regrown"][resource] + flows["disruption_delta"][resource] - flows["project_material_lost"][resource]
        covered = start is not None and end is not None and not missing_effects
        balance[resource] = {"initial": start, "final": end,
                             "recorded_external_delta": delta if not missing_effects else None,
                             "accounting_residual": end - start - delta if covered else None}
    return {"initial_stocks": initial, "final_stocks": final,
            "recorded_flow_units": {key: dict(sorted(value.items())) for key, value in flows.items()},
            "recorded_actor_flow_units_by_source": {source: {key: dict(sorted(value.items())) for key, value in group.items()}
                                                     for source, group in source_flows.items()},
            "events_without_effect_records": missing_effects, "balance": balance,
            "consumption": {"events": consumed_events,
                            "need_reduction_coverage": ratio(measured_need, consumed_events),
                            "measured_need_reduction": need_reduction if measured_need else None,
                            "zero_need_reduction_rate": ratio(zero_reduction, measured_need),
                            "public_restore_capacity_coverage": ratio(measured_capacity, consumed_events),
                            "measured_potential_need_reduction": potential_reduction if measured_capacity else None,
                            "unused_need_reduction_capacity": excess_reduction_capacity if measured_capacity else None},
            "note": "Observer-only stocks include incapacitated residents' retained inventory and invested project material. Gather, give and build move material rather than create it. Consumption, regrowth and recorded losses explain total changes; a residual is a diagnostic, not automatic proof of conservation. Unused restoration capacity is measured from public limits; it is not a normative reward or revised objective."}


def _failure_followups(events: list[dict]) -> dict:
    previous, failures = {}, {}
    followups = accepted = repeat_denominator = repeated = 0
    live_followups = live_accepted = 0
    proof = []
    for event in events:
        if event.get("source_kind") not in SOURCE_KINDS:
            continue
        key = (event.get("source_kind"), str(event.get("actor_id")))
        prior = previous.get(key)
        if prior is not None and not _accepted(prior):
            followups += 1
            accepted += _accepted(event)
            first, second = _action(prior), _action(event)
            same = _canonical(first) == _canonical(second) if first and second else None
            repeat_denominator += same is not None
            repeated += same is True and not _accepted(event)
            health = ((event.get("observation") or {}).get("agent") or {}).get("needs", {}).get("health")
            alive = health > 0 if _numeric(health) else None
            live_followups += alive is True
            live_accepted += alive is True and _accepted(event)
            proof.append({"actor_id": event.get("actor_id"), "source_kind": event.get("source_kind"),
                          "rejected_event_index": prior.get("event_index"), "next_event_index": event.get("event_index"),
                          "next_accepted": _accepted(event), "same_proposal": same,
                          "next_actor_alive": alive})
        previous[key] = event
        if not _accepted(event):
            failures[key] = event
        else:
            failures.pop(key, None)
    return {"observed_next_turns": followups, "accepted_next_turn_rate": ratio(accepted, followups),
            "live_next_turn_acceptance": ratio(live_accepted, live_followups),
            "same_proposal_rejected_again_rate": ratio(repeated, repeat_denominator),
            "terminal_rejections_without_next_turn": len(failures), "proof": proof,
            "note": "A next accepted action is an observable one-turn recovery proxy. It does not establish that the model repaired a plan or understood feedback. Final rejections without a later actor turn are censored. Parsed proposal repetition excludes pairs with an unparsed attempt."}


def compute_metrics(events: Iterable[dict], initial_state: dict, final_state: dict,
                    metadata: dict | None = None) -> dict:
    """Read-only run descriptions. Every failed logical model turn stays counted."""
    rows, metadata = list(events), metadata or {}
    actor_rows = [e for e in rows if e.get("source_kind") in SOURCE_KINDS]
    model_rows = [e for e in rows if e.get("source_kind") == "model"]
    by_actor = defaultdict(list)
    for event in actor_rows:
        by_actor[str(event.get("actor_id", "unknown"))].append(event)
    initial_agents, final_agents = _agents(initial_state), _agents(final_state)
    gifts, action_distributions = Counter(), []
    cooperative = accepted_count = 0
    for actor, subset in by_actor.items():
        action_distributions.append(Counter(_action(e).get("action", "unparsed") for e in subset))
        for event in subset:
            if not _accepted(event):
                continue
            accepted_count += 1
            action = _action(event)
            cooperative += action.get("action") in {"give", "build"}
            if action.get("action") == "give" and isinstance(action.get("target"), str):
                gifts[actor, action["target"]] += int(action.get("amount", 0))
    dyads = {tuple(sorted(pair)) for pair in gifts}
    reciprocal = sum(gifts[a, b] > 0 and gifts[b, a] > 0 for a, b in dyads)
    disruptions = [(e.get("event_index", i), effect) for i, e in enumerate(rows)
                   for effect in _effects(e) if isinstance(effect, dict) and effect.get("type") == "disruption"]
    first = min((index for index, _ in disruptions), default=None)
    before = [e for e in actor_rows if first is not None and e.get("event_index", -1) < first]
    after = [e for e in actor_rows if first is not None and e.get("event_index", -1) > first]
    individuals = {}
    for actor in sorted(set(initial_agents) | set(final_agents) | set(by_actor)):
        subset, resident = by_actor[actor], final_agents.get(actor, {})
        individuals[actor] = {
            "name": resident.get("name"), "persona": resident.get("persona"),
            "source_kinds": dict(Counter(e.get("source_kind", "unknown") for e in subset)),
            **_source_metrics(subset), "repetition": _repetition(subset),
            "initial_location": initial_agents.get(actor, {}).get("location"),
            "final_location": resident.get("location"), "final_inventory": resident.get("inventory", {}),
            "final_needs": resident.get("needs", {}), "objectives": resident.get("objectives", []),
            "prompt_tokens": _distribution([x for e in subset if (x := _number(e.get("generation") or {}, "prompt_tokens", "input_tokens")) is not None]),
        }
    round_states = {}
    for event in rows:
        state = event.get("state_after")
        if isinstance(state, dict):
            round_states[state.get("round", event.get("tick", 0))] = state
    false_rounds = assessed_rounds = 0
    for state in round_states.values():
        r = _belief_summary(state)["assessable_false_belief_rate"]
        false_rounds += r["numerator"]
        assessed_rounds += r["denominator"]
    initial_outcomes, final_outcomes = _goal_summary(initial_state), _goal_summary(final_state)
    return {
        "schema": SCHEMA, "run_id": metadata.get("run_id", rows[0].get("run_id") if rows else None),
        "experimental_unit": "independent run; turns/residents/tokens are dependent observations",
        "scenario_id": metadata.get("scenario_id", initial_state.get("scenario_id")),
        "configuration": metadata.get("configuration", metadata.get("cognition")),
        "world_seed": metadata.get("world_seed", metadata.get("seed")),
        "population": len(initial_agents), "event_count": len(rows),
        "source_counts": dict(sorted(Counter(e.get("source_kind", "unrecorded") for e in rows).items())),
        "by_source": {kind: _source_metrics([e for e in rows if e.get("source_kind") == kind]) for kind in SOURCE_KINDS},
        "model_generation": _generation_metrics(model_rows), "repetition": _repetition(actor_rows),
        "initial_outcomes": initial_outcomes, "outcomes": final_outcomes,
        "task_goal_completion_change": final_outcomes["non_survival_objective_completion"]["numerator"] - initial_outcomes["non_survival_objective_completion"]["numerator"],
        "social": {"accepted_give_or_build_rate": ratio(cooperative, accepted_count),
                   "reciprocal_gift_dyad_rate": ratio(reciprocal, len(dyads)),
                   "directed_gift_units": [{"from": a, "to": b, "units": n} for (a, b), n in sorted(gifts.items())],
                   **_information(rows, final_state),
                   "interpretation": "Gifts/construction are observed acts, not altruistic motives. Trust updates are authored environment rules, not learned reputation assessment."},
        "beliefs": _belief_summary(final_state),
        "false_belief_round_burden": ratio(false_rounds, assessed_rounds),
        "memory": _memory_metrics(rows),
        "resources": _resources(rows, initial_state, final_state),
        "failure_followups": _failure_followups(actor_rows),
        "differentiation": {"between_resident_action_js_nats": _js_divergence(action_distributions),
                            "matched_context_consistency": None,
                            "note": "Differences include location, needs and assigned objectives; they do not establish learned personality."},
        "disruption": {"events": [{"event_index": i, **effect} for i, effect in disruptions],
                       "before_acceptance": ratio(sum(_accepted(e) for e in before), len(before)),
                       "after_acceptance": ratio(sum(_accepted(e) for e in after), len(after)),
                       "causal_adaptation_effect": None,
                       "note": "Before/after is not causal adaptation without matched no-disruption runs."},
        "individuals": individuals,
        "limitations": ["No independence assumed across residents or turns.",
                        "No semantic quality, consciousness, intention or human-equivalent cognition inferred.",
                        "Null means unmeasured or empty denominator, never a successful zero-error result.",
                        "Survival starts satisfied; task goals and their initial/final change are reported separately."],
    }
