"""Local CPU execution, control cohorts, replay, archive and observatory CLI."""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

from .records import file_digest, read_json


def emit(value):
    print(json.dumps(value, ensure_ascii=False, sort_keys=True), flush=True)


def _adapter(args, *, model=None, log_dir=None, settings=None):
    from .inference import ResidentLlamaAdapter
    settings = settings or {}
    schema = settings.get("json_schema")
    if schema is None and getattr(args, "shape_json", False):
        from .schema import action_json_schema
        schema = action_json_schema()
    if (model or getattr(args, "model", None)) == "mixed":
        from .residents import ResidentPoolAdapter
        routes = settings.get("routes")
        if routes is None and getattr(args, "routes", None):
            routes = read_json(args.routes)
        if settings.get("slots", 1) != 1 or settings.get("cache_prompt", args.cache_prompt):
            raise ValueError("mixed resident pools require one slot per worker and prompt caching disabled")
        return ResidentPoolAdapter(
            routes, cache_dir=args.cache_dir,
            log_dir=log_dir or Path(args.out).parent / "runtime-logs" / args.run_id,
            threads=settings.get("threads", args.threads),
            context=settings.get("context", args.context) or 2048,
            timeout_seconds=settings.get("timeout_seconds", 120),
            startup_timeout_seconds=settings.get("startup_timeout_seconds", 120),
            json_schema=schema, batch_size=settings.get("batch_size", 128),
            ubatch_size=settings.get("ubatch_size", 128),
        )
    if settings.get("routes") is not None or getattr(args, "routes", None):
        raise ValueError("explicit resident routes require --model mixed")
    return ResidentLlamaAdapter(
        model or args.model, cache_dir=args.cache_dir,
        log_dir=log_dir or Path(args.out).parent / "runtime-logs" / args.run_id,
        threads=settings.get("threads", args.threads),
        context=settings.get("context", args.context),
        slots=settings.get("slots", 1),
        cache_prompt=settings.get("cache_prompt", args.cache_prompt),
        timeout_seconds=settings.get("timeout_seconds", 120),
        json_schema=schema,
        batch_size=settings.get("batch_size", 128),
        ubatch_size=settings.get("ubatch_size", 128),
        checkpoint_min_step=settings.get("checkpoint_min_step"),
        context_checkpoints=settings.get("context_checkpoints"),
    )


def command_run(args):
    from .runner import run_experiment, verify_run
    from .scenarios import get_scenario
    checkpoint = None
    parent = None
    scenario = get_scenario(args.scenario)
    if args.continue_from:
        parent_path = Path(args.continue_from)
        verify_run(parent_path)
        previous = read_json(parent_path / "run.json")
        checkpoint = read_json(parent_path / "checkpoint.json")
        previous_status = read_json(parent_path / "run_status.json")
        if previous_status["status"] != "complete":
            raise ValueError("continuation requires a complete round-boundary run; retain interrupted evidence separately")
        scenario = previous["scenario"]
        args.population = previous["population"]
        args.seed = previous["seed"]
        parent = {"run_id": previous["run_id"], "run_file_sha256": file_digest(parent_path / "run.json"),
                  "last_record_sha256": previous_status["last_record_sha256"],
                  "checkpoint_sha256": file_digest(parent_path / "checkpoint.json")}
    if args.checkpoint:
        if args.continue_from:
            raise ValueError("select either --continue-from or --checkpoint")
        checkpoint = read_json(args.checkpoint)
        scenario, args.seed, args.population = checkpoint["config"], checkpoint["seed"], checkpoint["population"]
        parent = {"checkpoint_sha256": file_digest(args.checkpoint), "source": "explicit recovered checkpoint"}
    context = _adapter(args) if args.model else contextlib.nullcontext(None)
    with context as adapter:
        result = run_experiment(
            args.out, run_id=args.run_id, scenario=scenario, seed=args.seed,
            population=args.population, rounds=args.rounds, configuration=args.configuration,
            adapter=adapter, control_policy=args.control,
            identity_neutral=args.identity_neutral, memory_disabled=args.memory_disabled,
            max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
            max_memories=args.max_memories, max_prompt_tokens=args.max_prompt_tokens,
            prompt_style=args.prompt_style, memory_projection=args.memory_projection,
            max_memory_chars=args.max_memory_chars,
            phase=args.phase, initial_checkpoint=checkpoint, parent_run=parent,
            wall_budget_seconds=args.wall_budget_seconds, progress=emit,
            stop_when_all_incapacitated=args.stop_when_all_incapacitated,
            checkpoint_cadence=args.checkpoint_cadence,
            action_interface=args.action_interface,
        )
    emit({"run_id": result["metadata"]["run_id"], "status": result["status"],
          "verification": verify_run(args.out), "output": str(args.out)})


def command_campaign(args):
    from .runner import run_experiment, verify_run
    from .scenarios import get_scenario
    from .campaign import claim_budget, continuation_contract, nonexecution_receipt
    plan = read_json(args.plan)
    if plan.get("schema") != "society-campaign-plan-v1" or not isinstance(plan.get("runs"), list):
        raise ValueError("campaign requires an explicit frozen runs list")
    runs = plan["runs"]
    run_ids = [row["run_id"] for row in runs]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("campaign has duplicate run IDs")
    selected = set(args.only.split(",")) if args.only else set(run_ids)
    if selected - set(run_ids):
        raise ValueError("unknown selected run ID")
    runs = [spec for spec in runs if spec["run_id"] in selected
            and (not args.lane or (spec.get("model") or "controls") == args.lane)
            and (not args.group or spec.get("group") == args.group)]
    if not runs:
        raise ValueError("no predeclared run matches the selection")
    if args.dry_run:
        emit({"plan_id": plan["plan_id"], "plan_sha256": file_digest(args.plan),
              "runs": runs})
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    adapter = None
    adapter_key = None
    completed = []
    not_executed = []
    plan_hash = file_digest(args.plan)
    primary_plan_hash = plan.get("parent_plan_sha256", plan_hash)
    budget_seconds = plan.get("resource_budget", {}).get("total_campaign_wall_seconds")
    budget_path = Path(args.budget_file) if getattr(args, "budget_file", None) else out / "campaign-budget.json"
    if budget_path.exists() and budget_seconds is None:
        budget_seconds = read_json(budget_path)["wall_budget_seconds"]
    try:
        for spec in runs:
            if spec["run_id"] not in selected:
                continue
            if args.lane and (spec.get("model") or "controls") != args.lane:
                continue
            if args.group and spec.get("group") != args.group:
                continue
            destination = out / spec["run_id"]
            if destination.exists():
                if args.skip_verified_complete:
                    old = read_json(destination / "run.json")
                    result = verify_run(destination)
                    if result["run_status"] == "complete" and old.get("plan_sha256") == file_digest(args.plan):
                        emit({"run_id": spec["run_id"], "already_verified": True})
                        continue
                raise FileExistsError(f"run exists; never replace raw evidence: {destination}")
            runtime = {**plan.get("runtime", {}), **spec.get("runtime", {})}
            model = spec.get("model")
            controls = {**plan.get("generation", {}), **spec.get("generation", {})}
            cognition = {**plan.get("cognition", {}), **spec.get("cognition", {})}
            continuation = None
            if spec.get("continue_from_run_id"):
                continuation = continuation_contract(out / spec["continue_from_run_id"], spec, plan,
                    runtime=runtime, cognition=cognition, generation=controls)
                if not continuation["active"]:
                    receipt = nonexecution_receipt(out, spec=spec, plan_sha256=plan_hash,
                        reason="not_started_terminal_population", parent_run=continuation["parent_run"])
                    not_executed.append(receipt)
                    emit(receipt)
                    continue
            budget = None
            if model and budget_seconds is not None and budget_path.exists():
                budget = claim_budget(budget_path, budget_seconds, plan_sha256=primary_plan_hash)
                if time.time() >= budget["deadline_epoch_seconds"]:
                    receipt = nonexecution_receipt(out, spec=spec, plan_sha256=plan_hash,
                        reason="not_started_global_wall_budget", parent_run=(continuation or {}).get("parent_run"))
                    not_executed.append(receipt)
                    emit(receipt)
                    continue
            key = (model, json.dumps(runtime, sort_keys=True)) if model else None
            if key != adapter_key or continuation is not None:
                if adapter is not None:
                    adapter.close()
                    adapter = None
                adapter_key = key
                if model:
                    adapter = _adapter(args, model=model,
                                       log_dir=out / "runtime-logs" / spec["run_id"], settings=runtime)
                    adapter.start()
            if model and budget_seconds is not None:
                budget = claim_budget(budget_path, budget_seconds, plan_sha256=primary_plan_hash)
            if continuation is not None:
                from .records import source_identity
                if (continuation["parent_run"]["source"]["source_sha256"] != source_identity(Path(__file__).resolve().parents[1])["source_sha256"]
                        or adapter.metadata.get("model") != continuation["pinned_model"]
                        or adapter.metadata.get("runtime") != continuation["pinned_runtime"]):
                    raise ValueError("continuation source/model/runtime differs from its parent")
            wall_budget = spec.get("wall_budget_seconds")
            if budget is not None:
                remaining = max(0.0, budget["deadline_epoch_seconds"] - time.time())
                wall_budget = min(wall_budget, remaining) if wall_budget is not None else remaining
            result = run_experiment(
                destination, run_id=spec["run_id"], scenario=(continuation["scenario"] if continuation else get_scenario(spec["scenario"])),
                seed=spec["seed"], population=spec.get("population", 4),
                rounds=spec.get("rounds", 12), configuration=spec.get("configuration", "situated"),
                adapter=adapter, control_policy=spec.get("control"),
                identity_neutral=spec.get("identity_neutral", False),
                memory_disabled=spec.get("memory_disabled", False),
                phase=spec.get("phase", plan.get("phase", "exploratory")),
                plan_id=plan["plan_id"], plan_sha256=file_digest(args.plan),
                progress=emit, wall_budget_seconds=wall_budget,
                execution_budget=budget,
                initial_checkpoint=(continuation or {}).get("initial_checkpoint"),
                parent_run=(continuation or {}).get("parent_run"),
                stop_when_all_incapacitated=spec.get("stop_when_all_incapacitated", False),
                checkpoint_cadence=spec.get("checkpoint_cadence", plan.get("checkpoint_cadence", "round")),
                action_interface=spec.get("action_interface", plan.get("action_interface", "direct_v1")),
                **controls, **cognition,
            )
            verified = verify_run(destination)
            completed.append(spec["run_id"])
            emit({"run_id": spec["run_id"], "status": result["status"], "verification": verified})
    finally:
        if adapter is not None:
            adapter.close()
    emit({"campaign": plan["plan_id"], "completed_runs": completed, "nonexecuted_slots": not_executed})


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="execute one real-model or labelled control society")
    run.add_argument("--out", required=True)
    run.add_argument("--run-id", required=True)
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=("lfm", "sprocket", "mixed"))
    run.add_argument("--routes", help="JSON object mapping every actor ID to pinned lfm or sprocket; --model mixed only")
    mode.add_argument("--control", choices=("wait", "random", "cooperative", "selfish", "menu_random", "menu_first",
                                           "relay_witness", "relay_witness_v0", "relay_no_repair"))
    run.add_argument("--scenario", default="commons", choices=("commons", "crossroads", "storm", "relay_v1"))
    run.add_argument("--seed", type=int, default=104729)
    run.add_argument("--population", type=int, default=4)
    run.add_argument("--rounds", type=int, default=12)
    run.add_argument("--configuration", choices=("minimal", "episodic", "situated"), default="situated")
    run.add_argument("--identity-neutral", action="store_true")
    run.add_argument("--memory-disabled", action="store_true")
    run.add_argument("--max-tokens", type=int, default=96)
    run.add_argument("--temperature", type=float, default=0.7)
    run.add_argument("--top-p", type=float, default=0.95)
    run.add_argument("--max-memories", type=int, default=6)
    run.add_argument("--max-prompt-tokens", type=int, help="default is the smaller of 3072 and context minus generation reserve")
    run.add_argument("--max-memory-chars", type=int, default=500)
    run.add_argument("--prompt-style", choices=("explicit_v1", "compact_v2", "grounded_v3"), default="explicit_v1")
    run.add_argument("--memory-projection", choices=("full_v1", "compact_v1"), default="full_v1")
    run.add_argument("--action-interface", choices=("direct_v1", "physical_affordances_v1", "physical_advice_v1"), default="direct_v1")
    run.add_argument("--phase", default="exploratory")
    run.add_argument("--continue-from", help="verified complete parent run; creates a separate linked continuation")
    run.add_argument("--checkpoint", help="resume a verified world checkpoint, including a partial round")
    run.add_argument("--checkpoint-cadence", choices=("round", "turn"), default="round")
    run.add_argument("--wall-budget-seconds", type=float)
    run.add_argument("--stop-when-all-incapacitated", action="store_true")
    run.add_argument("--shape-json", action="store_true", help="explicit static JSON shape grammar; does not validate world semantics")
    run.set_defaults(func=command_run)
    campaign = commands.add_parser("campaign", help="run an explicit predeclared campaign plan")
    campaign.add_argument("--plan", required=True)
    campaign.add_argument("--out", required=True)
    campaign.add_argument("--only", help="comma-separated predeclared run IDs")
    campaign.add_argument("--lane", choices=("lfm", "sprocket", "mixed", "controls"))
    campaign.add_argument("--group", help="execute only this predeclared plan group")
    campaign.add_argument("--dry-run", action="store_true")
    campaign.add_argument("--skip-verified-complete", action="store_true")
    campaign.add_argument("--budget-file", help="shared preregistered wall-clock origin for independent lanes and continuations")
    campaign.set_defaults(func=command_campaign)
    for cmd in (run, campaign):
        cmd.add_argument("--cache-dir", default=str(Path.cwd() / ".cache/neurounner"))
        cmd.add_argument("--threads", type=int, default=4)
        cmd.add_argument("--context", type=int, help="per-slot context; default LFM4096 or Sprocket2048")
        cmd.add_argument("--cache-prompt", action="store_true")
    verify = commands.add_parser("verify", help="verify records and replay physical transitions without inference")
    verify.add_argument("runs", nargs="+")
    verify.add_argument("--hash-only", action="store_true")
    def verify_command(args):
        from .runner import verify_run
        for item in args.runs:
            emit({"run": item, **verify_run(item, replay=not args.hash_only)})
    verify.set_defaults(func=verify_command)
    recover = commands.add_parser("recover", help="replay a verified complete event prefix into a separate recovery checkpoint")
    recover.add_argument("run")
    recover.add_argument("--out", required=True)
    def recover_command(args):
        from .recovery import recover_run_checkpoint
        result = recover_run_checkpoint(args.run, out_checkpoint=args.out)
        emit({key: value for key, value in result.items() if key != "checkpoint"})
    recover.set_defaults(func=recover_command)
    view = commands.add_parser("observatory", help="export a self-contained offline replay/comparison viewer")
    view.add_argument("runs", nargs="+")
    view.add_argument("--out", required=True)
    view.add_argument("--title", default="NEUROUNNER · Synthetic societies")
    def view_command(args):
        from .observatory import render_observatory
        emit({"observatory": str(render_observatory(args.runs, args.out, title=args.title))})
    view.set_defaults(func=view_command)
    archive = commands.add_parser("archive", help="promote exact run bytes into the mandatory durable dataset layout")
    archive.add_argument("runs", nargs="+")
    archive.add_argument("--out", required=True)
    def archive_command(args):
        from .archive import archive_runs
        emit(archive_runs(args.runs, args.out))
    archive.set_defaults(func=archive_command)
    audit = commands.add_parser("audit-archive", help="verify every durable dataset byte and scientific run")
    audit.add_argument("dataset")
    def audit_command(args):
        from .archive import audit_archive
        emit(audit_archive(args.dataset))
    audit.set_defaults(func=audit_command)
    return root


def main():
    args = parser().parse_args()
    try:
        args.func(args)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        emit({"error": str(exc), "type": type(exc).__name__})
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
