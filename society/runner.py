"""Serial, authoritative experiment runner and independent deterministic replay."""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Callable

from .records import (EventWriter, JournalWriter, canonical_bytes, digest,
                      host_identity, iter_records, read_json, source_identity,
                      utc_now, verify_chain, write_json)


def round_order(agent_ids: list[str], seed: int, round_number: int) -> list[str]:
    """Same predeclared order across matched profiles; no model chooses priority."""
    order = sorted(agent_ids)
    derived = int(digest(["scheduler-v1", seed, round_number])[:16], 16)
    random.Random(derived).shuffle(order)
    return order


def generation_error_text(error, encoding: str = "canonical-json-v1") -> str:
    """Stable error identity across sorted JSON; preserve the original v0 witness.

    The first adapter emitted dictionaries in type/message insertion order. Its
    Python repr was archived before sorted JSON reordered those keys. This
    explicit legacy reader reconstructs that declared two-field wire; new runs
    bind canonical JSON instead. No original raw error or receipt is rewritten.
    """
    if encoding == "python-dict-v0":
        if isinstance(error, dict) and set(error) == {"type", "message"}:
            return str({"type": error["type"], "message": error["message"]})
        return str(error)
    if encoding != "canonical-json-v1":
        raise ValueError("unknown generation error encoding")
    return canonical_bytes(error).decode("utf-8")


def _base_world(metadata: dict):
    from .world import World
    if metadata.get("initial_checkpoint") is not None:
        return World.from_checkpoint(metadata["initial_checkpoint"])
    return World.from_scenario(metadata["scenario"], metadata["seed"], metadata["population"])


def _get_metrics(events, initial, final, metadata):
    from .metrics import compute_metrics
    return compute_metrics(events, initial, final, metadata)


def verify_affordance_record(record: dict, metadata: dict) -> None:
    """Recompute authored choices from the verified own observation, without inference."""
    interface = metadata.get("action_interface", "direct_v1")
    if interface not in ("physical_affordances_v1", "physical_advice_v1"):
        if record.get("affordances") is not None:
            raise ValueError("undeclared physical affordance packet")
        return
    from .affordances import build_affordances
    expected = build_affordances(record["observation"])
    if record.get("affordances") != expected:
        raise ValueError("physical affordance packet differs from owned observation")
    request = record["request"]
    requested_schema = expected["json_schema"] if interface == "physical_affordances_v1" else None
    if request.get("json_schema_override") != requested_schema:
        raise ValueError("requested grammar differs from declared affordances")
    messages = request.get("messages", [])
    if messages:
        try:
            offered = json.loads(messages[-1]["content"])["offered_physical_actions"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("exact prompt lacks the offered physical actions") from exc
        if offered != expected["menu"]:
            raise ValueError("offered physical actions differ from exact prompt")
    elif not record["generation"].get("error"):
        raise ValueError("successful affordance turn lacks exact prompt")
    generation = record["generation"]
    if generation.get("model_output_received"):
        receipt = generation.get("request", {})
        effective = requested_schema if requested_schema is not None else metadata["model"].get("json_schema")
        if (receipt.get("effective_json_schema") != effective
                or receipt.get("grammar_override_applied") is not (requested_schema is not None)
                or receipt.get("effective_json_schema_sha256") != (digest(effective) if effective is not None else None)):
            raise ValueError("native response is not bound to the requested affordance grammar")
        if generation.get("backend") == "local_pinned_llama_cpp":
            if receipt.get("messages") != messages:
                raise ValueError("native response prompt messages differ from the archived request")
            native = generation.get("native_request")
            if not isinstance(native, dict) or native.get("json_schema") != effective:
                raise ValueError("native transport grammar differs from the declared effective grammar")
            if "prompt_token_ids" in generation and native.get("prompt") != generation["prompt_token_ids"]:
                raise ValueError("native transport prompt tokens differ from the measured template tokens")


def verify_resident_record(record: dict, metadata: dict) -> None:
    """Bind a mixed-pool reply to its declared actor, exact prompt and pinned worker."""
    model = metadata.get("model") or {}
    generation = record.get("generation") or {}
    receipt = generation.get("resident_route")
    if model.get("backend") != "local_pinned_llama_cpp_pool":
        if receipt is not None:
            raise ValueError("undeclared resident-pool route")
        return
    routes = model.get("routes", {})
    families = set(routes.values())
    if (model.get("routes_sha256") != digest(routes)
            or model.get("resident_count") != len(families)
            or model.get("logical_resident_count") != metadata["population"]
            or len(routes) != metadata["population"]
            or model.get("started_process_count") != len(families)
            or model.get("qualified_worker_count") != len(families)
            or model.get("resident_processes") != len(families)):
        raise ValueError("mixed-pool header route identity differs")
    if receipt is None:
        if generation.get("model_output_received"):
            raise ValueError("mixed-pool native output lacks a route receipt")
        return  # A retained preflight/raised-call failure is not a native reply.
    actor = record["actor_id"]
    messages = record["request"]["messages"]
    expected = {"actor_id": actor, "family": routes.get(actor),
                "routes_sha256": digest(routes), "messages_sha256": digest(messages),
                "declared_resident_count": len(families),
                "logical_resident_count": metadata["population"],
                "scheduling": "globally_serial", "fallback_used": False}
    if any(receipt.get(key) != value for key, value in expected.items()) or expected["family"] is None:
        raise ValueError("resident route differs from actor, exact prompt or declared route")
    try:
        prompt_actor = json.loads(messages[-1]["content"])["current_observation"]["agent"]["id"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("mixed resident prompt lacks its acting identity") from exc
    if prompt_actor != actor:
        raise ValueError("mixed resident prompt belongs to another actor")
    worker = model.get("family_workers", {}).get(expected["family"], {})
    if generation.get("model") != worker.get("model"):
        raise ValueError("mixed resident output model differs from its pinned worker")
    if generation.get("backend") == "local_pinned_llama_cpp":
        runtime = {key: worker.get("runtime", {}).get(key) for key in
                   ("tag", "commit", "archive_sha256", "executable_sha256", "version")}
        if generation.get("runtime") != runtime:
            raise ValueError("mixed resident output runtime differs from its pinned worker")
    if generation.get("model_output_received") and generation.get("request", {}).get("messages") != messages:
        raise ValueError("mixed resident native transport messages differ")


def run_experiment(
    output: str | Path, *, run_id: str, scenario: dict, seed: int,
    population: int = 4, rounds: int = 12, configuration: str = "situated",
    adapter=None, control_policy: str | None = None,
    identity_neutral: bool = False, memory_disabled: bool = False,
    max_tokens: int = 128, temperature: float = 0.7, top_p: float = 0.95,
    max_memories: int = 6, max_prompt_chars: int = 14000,
    max_prompt_tokens: int | None = None, phase: str = "exploratory",
    prompt_style: str = "explicit_v1", memory_projection: str = "full_v1",
    max_memory_chars: int = 500,
    plan_id: str | None = None, plan_sha256: str | None = None,
    initial_checkpoint: dict | None = None, parent_run: dict | None = None,
    progress: Callable[[dict], None] | None = None,
    wall_budget_seconds: float | None = None,
    stop_when_all_incapacitated: bool = False,
    checkpoint_cadence: str = "round",
    action_interface: str = "direct_v1",
    execution_budget: dict | None = None,
) -> dict:
    from .cognition import build_prompt, seed_for_turn
    from .controls import choose_action
    from .parsing import parse_action

    if (adapter is None) == (control_policy is None):
        raise ValueError("select exactly one real model adapter or labelled control")
    if not isinstance(run_id, str) or not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in run_id):
        raise ValueError("run_id must be nonempty ASCII letters, digits, hyphen or underscore")
    if type(rounds) is not int or rounds < 1 or rounds > 10000:
        raise ValueError("rounds must be 1..10000")
    if type(seed) is not int or type(population) is not int or not 1 <= population <= 32:
        raise ValueError("integer seed and population 1..32 required")
    if checkpoint_cadence not in ("round", "turn"):
        raise ValueError("checkpoint_cadence must be round or turn")
    if action_interface not in ("direct_v1", "physical_affordances_v1", "physical_advice_v1"):
        raise ValueError("unknown action interface")
    if control_policy in ("menu_random", "menu_first") and action_interface == "direct_v1":
        raise ValueError("menu controls require the declared physical affordance interface")
    if adapter is not None:
        context = getattr(adapter, "context", None)
        if max_prompt_tokens is None:
            max_prompt_tokens = min(3072, context - max_tokens - 16) if context else 3072
        if max_prompt_tokens < 1 or (context and max_prompt_tokens + max_tokens > context):
            raise ValueError("prompt and generation budgets must fit the resident per-slot context")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite an existing experiment: {output}")
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    kind = "model" if adapter is not None else "scripted_control"
    started = time.monotonic()
    metadata = {
        "schema": "society-run-v1", "run_id": run_id, "created_at": utc_now(),
        "disposition": "Experimental research / Draft / HOLD",
        "phase": phase, "plan_id": plan_id, "plan_sha256": plan_sha256,
        "scenario": copy.deepcopy(scenario), "scenario_id": scenario["scenario_id"],
        "seed": seed, "population": population, "rounds": rounds,
        "configuration": configuration, "identity_neutral": identity_neutral,
        "memory_disabled": memory_disabled, "source_kind": kind,
        "action_interface": action_interface,
        "control_action_scope": ("uniform physical menu; free social proposals excluded" if control_policy == "menu_random"
                                 else "first canonical physical menu entry; free social proposals excluded" if control_policy == "menu_first" else None),
        "control_policy": control_policy, "source": source_identity(root),
        "runner": host_identity(), "model": copy.deepcopy(adapter.metadata) if adapter else None,
        "generation": {"max_tokens": max_tokens, "temperature": temperature,
                       "top_p": top_p, "seed_method": "sha256(run_seed,actor_id,world_turn,attempt=0)"},
        "cognition": {"max_memories": max_memories, "max_prompt_chars": max_prompt_chars,
                      "max_prompt_tokens": max_prompt_tokens if adapter else None,
                      "prompt_style": prompt_style, "memory_projection": memory_projection,
                      "max_memory_chars": max_memory_chars,
                      "semantic_repair": False, "fenced_json_repair": True},
        "scheduler": {"type": "serial_seeded_round_permutation", "logical_agents": population,
                      "simultaneous_model_executions": 1 if adapter else 0,
                      "model_instances": getattr(adapter, "resident_count", 1) if adapter else 0,
                      "world_updates": "serial_authoritative"},
        "initial_checkpoint": copy.deepcopy(initial_checkpoint), "parent_run": parent_run,
        "execution_budget": copy.deepcopy(execution_budget), "wall_budget_seconds": wall_budget_seconds,
        "stop_when_all_incapacitated": stop_when_all_incapacitated,
        "training": False, "paid_inference": False, "protected_holdouts": False,
        "generation_error_encoding": "canonical-json-v1",
        "custody": {"schema": "society-custody-v2", "request_journal": "hash_chained_v1",
                    "prompt_attribution": "owned_observation_and_memory_with_recorded_token_trials",
                    "raw_transport": "exact_native_http_bytes"},
        "checkpoint_policy": {"cadence": checkpoint_cadence, "every_event_fsynced": True,
                              "raw_prefix_recovery": "replay hash-verified applied events; retain pending responses separately"},
    }
    world = _base_world(metadata)
    if initial_checkpoint is not None:
        if digest(world.config) != digest(scenario) or world.seed != seed:
            raise ValueError("checkpoint scenario/seed differs from requested world identity")
    metadata["start_round"] = world.round
    metadata["end_round_exclusive"] = world.round + rounds
    metadata["schedule"] = [round_order(list(world.agent_ids), seed, r)
                            for r in range(world.round, world.round + rounds)]
    initial_acted = world.snapshot().get("acted_this_round", [])
    metadata["initial_acted_this_round"] = initial_acted
    if initial_acted:
        metadata["schedule"][0] = [a for a in metadata["schedule"][0] if a not in initial_acted]
    metadata["rounds_semantics"] = "environment transitions, completing an initial partial round if present"
    if len(world.agent_ids) != population:
        raise ValueError("checkpoint population differs from requested population")
    if adapter is not None and hasattr(adapter, "routes") and set(adapter.routes) != set(world.agent_ids):
        raise ValueError("resident routes must cover exactly the world actor IDs")
    write_json(output / "run.json", metadata, exclusive=True)
    initial = world.snapshot()
    write_json(output / "initial_state.json", initial, exclusive=True)
    write_json(output / "initial_memory.json", {a: world.memory_for(a) for a in world.agent_ids}, exclusive=True)
    header_hash = digest(metadata)
    events = []
    status = "running"
    failure = None
    summary = None
    termination_reason = None
    write_json(output / "run_status.json", {"status": status, "started_at": metadata["created_at"]})
    event_writer = EventWriter(output, run_id, header_hash)
    journal = JournalWriter(output, run_id, header_hash)
    try:
        for order in metadata["schedule"]:
            current_round = world.round
            for actor_id in order:
                if wall_budget_seconds is not None and time.monotonic() - started >= wall_budget_seconds:
                    raise TimeoutError("declared experiment wall budget exhausted before next turn")
                before = world.state_hash()
                observation = world.observe(actor_id)
                affordances = None
                if action_interface != "direct_v1":
                    from .affordances import build_affordances
                    affordances = build_affordances(observation)
                turn_seed = seed_for_turn(seed, actor_id, world.turn)
                cognitive = None
                generation = None
                prompt_error = None
                prompt_failure = None
                try:
                    cognitive = build_prompt(
                        observation, world.memory_for(actor_id), configuration,
                        identity_neutral=identity_neutral, memory_disabled=memory_disabled,
                        max_memories=max_memories, max_prompt_chars=max_prompt_chars,
                        prompt_style=prompt_style, memory_projection=memory_projection,
                        max_memory_chars=max_memory_chars,
                        offered_physical_actions=affordances["menu"] if affordances else None,
                        max_prompt_tokens=max_prompt_tokens if adapter else None,
                        count_tokens=adapter.count_tokens if adapter else None,
                    )
                except Exception as exc:
                    # This is a retained scaffolding/inference failure, not a
                    # fabricated model response or a successful model wait.
                    prompt_error = f"{type(exc).__name__}: {exc}"
                    prompt_failure = {"type": type(exc).__name__, "message": str(exc),
                                      "failed_exchange": copy.deepcopy(getattr(exc, "exchange", None)),
                                      "preflight_context": copy.deepcopy(getattr(exc, "preflight_context", None))}
                messages = cognitive["messages"] if cognitive else []
                request = {"messages": messages, "seed": turn_seed,
                           "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p}
                if action_interface == "physical_affordances_v1":
                    request["json_schema_override"] = affordances["json_schema"]
                request_id = f"{run_id}:q{event_writer.count + 1:06d}"
                request_receipt = journal.append({"kind": "request_started", "request_id": request_id,
                                "actor_id": actor_id, "round": current_round,
                                "source_kind": kind, "request": request,
                                "prompt_error": prompt_error, "created_at": utc_now()})
                if prompt_error is not None:
                    generation = {"raw_text": "", "finish_reason": "prompt_error",
                                  "error": prompt_error, "model_generated": False,
                                  "generation_requested": False, "model_output_received": False,
                                  "latency_seconds": 0.0, "completion_tokens": 0}
                    generation["prompt_failure"] = prompt_failure
                elif adapter is not None:
                    try:
                        generation = adapter.generate(messages, seed=turn_seed, max_tokens=max_tokens,
                                                      temperature=temperature, top_p=top_p,
                                                      **({"json_schema_override": request["json_schema_override"]}
                                                         if "json_schema_override" in request else {}))
                    except Exception as exc:
                        generation = {"raw_text": "", "finish_reason": "adapter_exception",
                                      "error": f"{type(exc).__name__}: {exc}",
                                      "model_generated": False, "generation_requested": None,
                                      "model_output_received": False}
                else:
                    # Controls use the same ablated projection the model would
                    # see, and their authorship is explicit in every record.
                    if control_policy in ("menu_random", "menu_first"):
                        action = copy.deepcopy(affordances["menu"][0] if control_policy == "menu_first"
                                               else random.Random(turn_seed).choice(affordances["menu"]))
                    else:
                        action = choose_action(cognitive["projected_observation"],
                                               policy=control_policy, seed=turn_seed,
                                               memories=cognitive["selected_memories"])
                    generation = {"raw_text": canonical_bytes(action).decode("utf-8"),
                                  "finish_reason": "scripted_control", "error": None,
                                  "model_generated": False, "latency_seconds": 0.0,
                                  "generation_requested": False, "model_output_received": False,
                                  "completion_tokens": None, "control_policy": control_policy,
                                  "authorship": "human-authored deterministic policy"}
                response_receipt = journal.append({"kind": "response_received", "request_id": request_id,
                                "actor_id": actor_id, "round": current_round,
                                "source_kind": kind, "generation": generation,
                                "received_at": utc_now()})
                raw = generation.get("raw_text", "")
                parsed = parse_action(raw)
                if generation.get("error"):
                    parsed = {**parsed, "action": None, "raw_valid": False,
                              "error": "generation_error: " + generation_error_text(generation["error"]),
                              "repaired": False}
                proposal = parsed.get("action")
                receipt = world.step(actor_id, proposal, raw_response=raw,
                                     parse_error=parsed.get("error") if proposal is None else None)
                after = world.state_hash()
                if receipt["world_before_hash"] != before or receipt["world_after_hash"] != after:
                    raise RuntimeError("world receipt disagrees with observed transition")
                record = event_writer.append({
                    "tick": current_round, "turn": world.turn, "actor_id": actor_id,
                    "source_kind": kind, "request_id": request_id, "request": request,
                    "request_record_sha256": request_receipt["record_sha256"],
                    "response_record_sha256": response_receipt["record_sha256"],
                    "generation": generation, "parse": parsed, "proposed_action": proposal,
                    "validation": receipt, "observation": observation,
                    "projected_observation": cognitive["projected_observation"] if cognitive else None,
                    "affordances": affordances,
                    "retrieval": cognitive["retrieval"] if cognitive else None,
                    "retrieved_memories": cognitive["selected_memories"] if cognitive else [],
                    "retrieved_memory_ids": cognitive["retrieval"]["selected_ids"] if cognitive else [],
                    "world_before_hash": before, "world_after_hash": after,
                    "state_after": world.snapshot(), "recorded_at": utc_now(),
                })
                events.append(record)
                if checkpoint_cadence == "turn":
                    write_json(output / "checkpoint.json", world.checkpoint())
            for receipt in world.advance_round():
                record = event_writer.append({
                    "tick": current_round, "turn": world.turn, "actor_id": None,
                    "source_kind": "environment", "request": None, "generation": None,
                    "parse": None, "proposed_action": None, "validation": receipt,
                    "observation": None, "retrieved_memories": [], "retrieved_memory_ids": [],
                    "world_before_hash": receipt["world_before_hash"],
                    "world_after_hash": receipt["world_after_hash"],
                    "state_after": world.snapshot(), "recorded_at": utc_now(),
                })
                events.append(record)
            write_json(output / "checkpoint.json", world.checkpoint())
            if progress:
                progress({"run_id": run_id, "round_completed": world.round,
                          "round_target": metadata["end_round_exclusive"],
                          "events": len(events), "elapsed_seconds": time.monotonic() - started})
            if stop_when_all_incapacitated and all(
                    actor["needs"]["health"] <= 0 for actor in world.snapshot()["agents"].values()):
                termination_reason = "all_residents_incapacitated"
                break
        status = "complete"
        termination_reason = termination_reason or "planned_rounds_completed"
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, TimeoutError)) else "failed"
        failure = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        event_writer.close()
        journal.close()
        final = world.snapshot()
        write_json(output / "final_state.json", final)
        write_json(output / "final_memory.json", {a: world.memory_for(a) for a in world.agent_ids})
        write_json(output / "checkpoint.json", world.checkpoint())
        run_status = {"status": status, "finished_at": utc_now(), "failure": failure,
                      "termination_reason": termination_reason,
                      "rounds_completed": world.round - metadata["start_round"],
                      "events": len(events), "elapsed_seconds": time.monotonic() - started,
                      "last_record_sha256": event_writer.last_hash,
                      "journal_records": journal.count,
                      "last_journal_record_sha256": journal.last_hash,
                      "world_final_sha256": world.state_hash(), "run_header_sha256": header_hash}
        write_json(output / "run_status.json", run_status)
        # Derivation failures cannot erase the source or the failure receipt.
        try:
            summary = _get_metrics(events, initial, final, metadata)
            summary["run_status"] = run_status
            write_json(output / "summary.json", summary)
        except Exception as exc:
            write_json(output / "summary-error.json", {"error": f"{type(exc).__name__}: {exc}"})
    return {"metadata": metadata, "status": run_status, "summary": summary, "output": str(output)}


def verify_run(path: str | Path, *, replay: bool = True) -> dict:
    """Verify raw custody and re-execute only authority logic, never inference."""
    from .parsing import parse_action
    from .custody import verify_request_journal, verify_prompt_record, verify_native_record
    path = Path(path)
    metadata = read_json(path / "run.json")
    initial = read_json(path / "initial_state.json")
    final = read_json(path / "final_state.json")
    events = list(iter_records(path))
    chain = verify_chain(events, run_id=metadata["run_id"], header_sha256=digest(metadata))
    status = read_json(path / "run_status.json")
    if chain["last_record_sha256"] != status["last_record_sha256"] or len(events) != status["events"]:
        raise ValueError("run status does not bind the complete event stream")
    if status.get("run_header_sha256") != digest(metadata):
        raise ValueError("run status does not bind the immutable run header")
    journal_audit = verify_request_journal(path, metadata, events, status=status)
    if not replay:
        return {**chain, "replayed": False, "journal": journal_audit}
    world = _base_world(metadata)
    if world.snapshot() != initial:
        raise ValueError("initial state differs from scenario/seed/checkpoint")
    if {a: world.memory_for(a) for a in world.agent_ids} != read_json(path / "initial_memory.json"):
        raise ValueError("initial memory differs from scenario/checkpoint")
    environment_receipts = []
    for record in events:
        if record["world_before_hash"] != world.state_hash():
            raise ValueError(f"world before mismatch at event {record['event_index']}")
        if record["source_kind"] == "environment":
            if not environment_receipts:
                environment_receipts = list(world.advance_round())
            receipt = environment_receipts.pop(0)
        else:
            if record["source_kind"] != metadata["source_kind"]:
                raise ValueError("event source differs from declared run authorship")
            observed = world.observe(record["actor_id"])
            if observed != record["observation"]:
                raise ValueError(f"observation mismatch at event {record['event_index']}")
            verify_affordance_record(record, metadata)
            verify_resident_record(record, metadata)
            verify_prompt_record(record, metadata, world.memory_for(record["actor_id"]))
            verify_native_record(record, metadata)
            raw = record["generation"].get("raw_text", "")
            parsed = parse_action(raw)
            if record["generation"].get("error"):
                parsed = {**parsed, "action": None, "raw_valid": False,
                          "error": "generation_error: " + generation_error_text(
                              record["generation"]["error"], metadata.get("generation_error_encoding", "python-dict-v0")),
                          "repaired": False}
            if parsed != record["parse"] or parsed.get("action") != record["proposed_action"]:
                raise ValueError(f"parse/proposal mismatch at event {record['event_index']}")
            receipt = world.step(record["actor_id"], record["proposed_action"], raw_response=raw,
                                 parse_error=parsed.get("error") if parsed.get("action") is None else None)
        if receipt != record["validation"]:
            raise ValueError(f"transition receipt mismatch at event {record['event_index']}")
        if world.state_hash() != record["world_after_hash"] or world.snapshot() != record["state_after"]:
            raise ValueError(f"world after mismatch at event {record['event_index']}")
    if world.snapshot() != final or world.state_hash() != status["world_final_sha256"]:
        raise ValueError("final state does not replay")
    if world.checkpoint() != read_json(path / "checkpoint.json"):
        raise ValueError("checkpoint differs from replay")
    if {a: world.memory_for(a) for a in world.agent_ids} != read_json(path / "final_memory.json"):
        raise ValueError("final memory does not replay")
    return {**chain, "replayed": True, "world_final_sha256": world.state_hash(),
            "model_calls_during_replay": 0, "run_status": status["status"], "journal": journal_audit,
            "owned_prompt_attribution": metadata.get("custody", {}).get("schema") == "society-custody-v2"}
