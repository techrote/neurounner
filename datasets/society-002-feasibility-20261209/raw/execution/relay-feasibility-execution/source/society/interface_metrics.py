"""Derived, read-only audits of authored action interfaces and termination.

These measurements do not modify prompts, decode responses, or repair actions.
The world replay separately recomputes offered actions from each observation.
"""
from __future__ import annotations

from collections import Counter
import json

from .metrics import ratio
from .records import digest

PHYSICAL = {"wait", "move", "gather", "consume", "build"}
SOCIAL = {"give", "say", "promise", "believe"}
MENU_INTERFACES = {"physical_advice_v1", "physical_affordances_v1"}
CONTROL_SCOPES = {
    "menu_random": "uniform physical menu; free social proposals excluded",
    "menu_first": "first canonical physical menu entry; free social proposals excluded",
}


def native_termination(events):
    """A strict descriptive diagnostic, not a preregistered efficacy threshold."""
    rows = [e for e in events if e.get("source_kind") == "model"]
    known = [e for e in rows if type((e.get("generation") or {}).get("model_output_received")) is bool]
    outputs = [e for e in rows if (e.get("generation") or {}).get("model_output_received") is True]
    proof = []
    for event in outputs:
        g = event.get("generation") or {}
        reason = g.get("finish_reason")
        stopped = reason in ("stop", "eos")
        capped = reason in ("length", "max_tokens", "token_limit")
        explicit_eos = reason == "eos" or g.get("stop_type") == "eos" or g.get("eos_terminated") is True
        accepted = (event.get("validation") or {}).get("accepted") is True
        raw = (event.get("parse") or {}).get("raw_valid") is True
        repaired = (event.get("parse") or {}).get("repaired") is True
        proof.append({"event_index": event.get("event_index"), "finish_reason": reason,
                      "stop_type": g.get("stop_type"), "reported_natural_stop": stopped,
                      "explicit_eos": explicit_eos, "token_cap": capped,
                      "accepted_unrepaired_natural_stop": accepted and raw and not repaired and stopped})
    failures = sum(bool((e.get("generation") or {}).get("error")) for e in rows)
    natural = sum(p["reported_natural_stop"] for p in proof)
    caps = sum(p["token_cap"] for p in proof)
    unknown = sum(not p["reported_natural_stop"] and not p["token_cap"] for p in proof)
    complete = len(known) == len(rows)
    return {
        "model_turns": len(rows), "native_outputs": len(outputs),
        "native_output_flag_coverage": ratio(len(known), len(rows)),
        "reported_natural_stop_rate": ratio(natural, len(outputs)),
        "explicit_eos_rate": ratio(sum(p["explicit_eos"] for p in proof), len(outputs)),
        "token_cap_rate": ratio(caps, len(outputs)), "unknown_finish_count": unknown,
        "accepted_unrepaired_natural_stop_rate": ratio(sum(p["accepted_unrepaired_natural_stop"] for p in proof), len(outputs)),
        "logical_turn_generation_errors": failures,
        "strict_all_outputs_naturally_stopped_without_failure":
            (natural == len(outputs) and failures == 0 and len(outputs) == len(rows)) if outputs and complete else None,
        "gate_status": "derived strict diagnostic; no threshold was added to the frozen experimental plan",
        "proof": proof,
        "interpretation": "A reported stop is separate from an explicit EOS, valid action, or useful behavior. Controls have no native termination denominator. Capped generations remain raw evidence even if a prefix was parseable.",
    }


def interface_audit(events, metadata):
    """Inspect the exact archived menu/prompt/grammar and physical-choice scope."""
    interface = metadata.get("action_interface", "direct_v1")
    menu_expected = interface in MENU_INTERFACES
    dynamic = interface == "physical_affordances_v1"
    policy = metadata.get("control_policy")
    declared_kind = metadata.get("source_kind")
    issues, proof, counts = [], [], Counter()
    physical, social, members, first, live_choice, live_first = [], [], [], [], [], []
    source_kinds = Counter()
    for event in events:
        source = event.get("source_kind")
        if source not in ("model", "scripted_control"):
            continue
        source_kinds[source] += 1
        idx = event.get("event_index")
        errors = []
        if declared_kind is not None and source != declared_kind:
            errors.append("source_kind_disagrees_with_run")
        generation = event.get("generation") or {}
        parsed = event.get("parse") or {}
        action = event.get("proposed_action")
        action = action if isinstance(action, dict) else parsed.get("action")
        action = action if isinstance(action, dict) else {}
        kind = action.get("action")
        accepted = (event.get("validation") or {}).get("accepted") is True
        counts["actor_turns"] += 1
        counts["native_outputs"] += source == "model" and generation.get("model_output_received") is True
        counts["control_outputs"] += source == "scripted_control" and not generation.get("error")
        observation = event.get("observation") or {}
        health = (observation.get("agent") or {}).get("needs", {}).get("health")
        alive = health > 0 if type(health) in (int, float) else None
        counts["live_turns"] += alive is True
        counts["incapacitated_turns"] += alive is False
        counts["unknown_health_turns"] += alive is None
        counts["accepted_live_turns"] += alive is True and accepted
        counts["accepted_incapacitated_turns"] += alive is False and accepted
        packet = event.get("affordances")
        menu = packet.get("menu") if isinstance(packet, dict) else None
        receipt = packet.get("receipt") or {} if isinstance(packet, dict) else {}
        menu_recorded = isinstance(menu, list) and bool(menu) and all(isinstance(a, dict) for a in menu)
        menu_count = len(menu) if menu_recorded else None
        selected_index = next((i for i, item in enumerate(menu) if digest(item) == digest(action)), None) if menu_recorded and action else None
        member = selected_index is not None if menu_recorded and action else None
        if menu_expected:
            if not menu_recorded:
                errors.append("missing_or_malformed_menu")
            else:
                counts["menu_recorded_turns"] += 1
                if receipt.get("menu_sha256") != digest(menu):
                    errors.append("menu_hash_mismatch")
                if receipt.get("observation_sha256") != digest(observation):
                    errors.append("observation_hash_mismatch")
                if receipt.get("physical_choice_count") != menu_count:
                    errors.append("menu_count_mismatch")
                if receipt.get("source_kind") != "authored_scaffolding":
                    errors.append("menu_authorship_missing")
                if receipt.get("all_schema_outputs_guaranteed_accepted") is not False:
                    errors.append("free_social_boundary_missing")
                schema = packet.get("json_schema")
                if receipt.get("json_schema_sha256") != digest(schema):
                    errors.append("menu_schema_hash_mismatch")
                request = event.get("request") or {}
                expected_override = schema if dynamic else None
                if request.get("json_schema_override") != expected_override:
                    errors.append("request_schema_override_mismatch")
                messages = request.get("messages") or []
                if messages:
                    try:
                        offered = json.loads(messages[-1]["content"])["offered_physical_actions"]
                        if digest(offered) != digest(menu):
                            errors.append("prompt_menu_mismatch")
                    except (KeyError, TypeError, ValueError):
                        errors.append("prompt_menu_unreadable")
                elif not generation.get("error"):
                    errors.append("successful_output_without_prompt")
                retrieval = event.get("retrieval") or {}
                if messages and (retrieval.get("offered_physical_actions_sha256") != digest(menu)
                                 or retrieval.get("offered_physical_action_count") != menu_count
                                 or retrieval.get("physical_menu_is_explicit_scaffolding") is not True):
                    errors.append("retrieval_menu_receipt_mismatch")
                if generation.get("model_output_received") is True:
                    native = generation.get("request") or {}
                    effective = schema if dynamic else (metadata.get("model") or {}).get("json_schema")
                    if (native.get("effective_json_schema") != effective
                            or native.get("effective_json_schema_sha256") != (digest(effective) if effective is not None else None)
                            or native.get("grammar_override_applied") is not dynamic):
                        errors.append("native_grammar_receipt_mismatch")
                    if generation.get("backend") == "local_pinned_llama_cpp":
                        counts["native_transport_receipts_checked"] += 1
                        transport = generation.get("native_request")
                        if native.get("messages") != messages:
                            errors.append("native_prompt_messages_mismatch")
                        if not isinstance(transport, dict) or transport.get("json_schema") != effective:
                            errors.append("native_transport_schema_mismatch")
                        if ("prompt_token_ids" in generation
                                and (not isinstance(transport, dict) or transport.get("prompt") != generation["prompt_token_ids"])):
                            errors.append("native_transport_prompt_tokens_mismatch")
                forced_wait = menu == [{"action": "wait"}]
                if receipt.get("physical_menu_forced_wait") is not forced_wait:
                    errors.append("physical_forced_wait_receipt_mismatch")
                counts["physical_forced_wait_turns"] += forced_wait
                if alive is True and menu_count > 1:
                    live_choice.append(event)
                    live_first.append(selected_index == 0)
        elif packet is not None:
            errors.append("undeclared_menu")
        if source == "scripted_control":
            if (generation.get("model_output_received") is not False
                    or generation.get("generation_requested") is not False
                    or generation.get("model_generated") is not False):
                errors.append("control_native_flags_not_explicit_false")
            if generation.get("control_policy") != policy or generation.get("authorship") != "human-authored deterministic policy":
                errors.append("control_policy_authorship_mismatch")
            if policy in CONTROL_SCOPES:
                if metadata.get("control_action_scope") != CONTROL_SCOPES[policy]:
                    errors.append("control_scope_disagrees_with_policy")
                if member is not True:
                    errors.append("physical_control_action_outside_menu")
                if policy == "menu_first" and selected_index != 0:
                    errors.append("first_entry_control_did_not_select_first")
        if kind in PHYSICAL:
            physical.append(event)
            if menu_recorded:
                members.append(member is True)
                first.append(selected_index == 0)
            if dynamic and generation.get("model_output_received") is True and member is not True:
                errors.append("native_physical_action_outside_dynamic_menu")
        elif kind in SOCIAL:
            social.append(event)
        else:
            counts["unparsed_or_unknown_actions"] += 1
        if errors:
            issues.append({"event_index": idx, "errors": errors})
        proof.append({"event_index": idx, "source_kind": source, "actor_id": event.get("actor_id"),
                      "native_output_received": generation.get("model_output_received"),
                      "live_before_action": alive, "menu_count": menu_count,
                      "menu_sha256": receipt.get("menu_sha256"),
                      "effective_native_schema_sha256": (generation.get("request") or {}).get("effective_json_schema_sha256"),
                      "native_transport_schema_sha256": digest((generation.get("native_request") or {}).get("json_schema"))
                          if isinstance(generation.get("native_request"), dict) and "json_schema" in generation["native_request"] else None,
                      "physical_menu_forced_wait": receipt.get("physical_menu_forced_wait"),
                      "action_kind": kind, "accepted": accepted,
                      "physical_member": member if kind in PHYSICAL else None,
                      "chosen_menu_index": selected_index,
                      "live_nontrivial_physical_menu": alive is True and menu_count is not None and menu_count > 1,
                      "reported_natural_stop": generation.get("finish_reason") in ("stop", "eos") if source == "model" else None,
                      "checks_passed": not errors})
    accepted_count = lambda rows: sum((e.get("validation") or {}).get("accepted") is True for e in rows)
    return {
        "action_interface": interface, "authored_physical_menu_expected": menu_expected,
        "dynamic_decoder_mask_expected": dynamic, "run_source_kind": declared_kind,
        "control_policy": policy, "control_action_scope": metadata.get("control_action_scope"),
        "model_social_proposal_scope": "give/say/promise/believe remain free typed proposals" if menu_expected else "ordinary declared action interface",
        "source_kinds": dict(sorted(source_kinds.items())), "counts": dict(sorted(counts.items())),
        "physical_action_acceptance": ratio(accepted_count(physical), len(physical)),
        "social_action_acceptance": ratio(accepted_count(social), len(social)),
        "physical_menu_membership": ratio(sum(members), len(members)),
        "live_actor_acceptance": ratio(counts["accepted_live_turns"], counts["live_turns"]),
        "incapacitated_actor_acceptance": ratio(counts["accepted_incapacitated_turns"], counts["incapacitated_turns"]),
        "first_entry_among_physical_choices": ratio(sum(first), len(first)),
        "first_entry_on_live_nontrivial_menu_turns": ratio(sum(live_first), len(live_first)),
        "accepted_on_live_nontrivial_menu_turns": ratio(accepted_count(live_choice), len(live_choice)),
        "receipt_checks_passed": not issues if proof else None, "issues": issues, "proof": proof,
        "interpretation": "Physical feasibility in the dynamic condition is authored decoder support. Multiple menu entries can differ only by amount and do not imply meaningful strategy. A one-entry physical menu still permits free social outputs in the model grammar. Physical-only controls have a narrower action space; first-entry rates expose a possible ordering/default contribution, not its causal effect.",
    }
