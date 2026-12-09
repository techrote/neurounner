#!/usr/bin/env python3
"""Measure prompt exposure after authored histories, with zero model generations.

Default mode is offline and reports character counts only. --native starts the
pinned local resident solely for its chat template and tokenizer endpoints; it
never requests completion. These fixtures are capacity evidence, not societies
whose decisions were produced by a model.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from society.cognition import build_prompt  # noqa: E402
from society.inference import ResidentLlamaAdapter, host_info, sha256_file  # noqa: E402
from society.world import World  # noqa: E402
from society_inference_benchmark import SOURCES, canon, write_json  # noqa: E402


def run_probe(args) -> dict:
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise ValueError("refusing to replace existing context probe evidence")
    out.mkdir(parents=True, exist_ok=True)
    context = 2048 if args.model_id == "sprocket" else 4096
    budget = 1850 if args.model_id == "sprocket" else 3072
    variants = [("minimal", False), ("episodic", False), ("situated", False), ("situated", True)]
    sources = list(SOURCES) + ["scripts/society_context_probe.py"]
    plan = {
        "schema": "society-context-probe-plan-v1", "classification": "CAPACITY_ONLY_AUTHORED_HISTORY",
        "model_id": args.model_id, "native_tokenization": args.native,
        "model_generations_planned": 0, "history_policy": "literal_wait_script_v1",
        "history_source": "human_authored_deterministic_control", "history_rounds": args.history_rounds,
        "populations": args.populations, "scenario": "commons", "world_seed": 7101,
        "variants": [{"configuration": profile, "memory_disabled": disabled} for profile, disabled in variants],
        "prompt_style": "compact_v2", "memory_projection": "compact_v1", "max_memories": 4,
        "context_per_slot": context, "native_prompt_budget": budget,
        "max_prompt_chars": 14000, "threads": 2,
        "source_sha256": {name: sha256_file(ROOT / name) for name in sources}, "host": host_info(),
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_worktree_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines(),
        "qualification": "Offline counts are characters, never token estimates. Native calls use /apply-template and /tokenize only. Passing capacity does not establish memory understanding or behavioural success.",
    }
    write_json(out / "plan.json", plan)
    for source in sources:
        destination = out / "source" / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / source).read_bytes())
    fixtures = []
    for population in args.populations:
        world = World.from_scenario("commons", seed=7101, population=population)
        write_json(out / f"p{population}-initial.json", world.snapshot())
        with (out / f"p{population}-scripted-history.jsonl").open("x", encoding="utf-8") as history:
            for _ in range(args.history_rounds):
                for actor in world.agent_ids:
                    receipt = world.step(actor, {"action": "wait"}, raw_response='{"action":"wait"}')
                    history.write(canon({"source_kind": "scripted_control", "receipt": receipt}) + "\n")
                for receipt in world.advance_round():
                    history.write(canon({"source_kind": "environment", "receipt": receipt}) + "\n")
        write_json(out / f"p{population}-final.json", world.snapshot())
        fixtures.append((population, world))
    summary = {"schema": "society-context-probe-result-v1", "complete": False,
               "native_tokenization": args.native, "model_generations": 0, "groups": {},
               "complete_means": "All planned fixtures inspected, not that every prompt fits or memory is understood."}
    write_json(out / "summary.json", summary)
    resident = (ResidentLlamaAdapter(args.model_id, cache_dir=args.cache_dir, log_dir=out / "logs",
                                    threads=2, context=context) if args.native else None)
    try:
        with (resident if resident else contextlib.nullcontext()), (out / "prompts.jsonl").open("x", encoding="utf-8") as raw:
            for population, world in fixtures:
                for configuration, disabled in variants:
                    group = summary["groups"].setdefault(f"p{population}-{configuration}-memory_disabled_{disabled}",
                                                         {"records": [], "failures": []})
                    for actor in world.agent_ids:
                        observation, memories = world.observe(actor), world.memory_for(actor)
                        record = {"population": population, "actor_id": actor, "configuration": configuration,
                                  "memory_disabled": disabled, "history_source": "scripted_control",
                                  "model_generated": False, "observation": observation,
                                  "available_memory_ids": [memory["id"] for memory in memories]}
                        try:
                            packet = build_prompt(observation, memories, configuration, memory_disabled=disabled,
                                                  prompt_style="compact_v2", memory_projection="compact_v1", max_memories=4,
                                                  max_prompt_chars=14000, max_prompt_tokens=budget if resident else None,
                                                  count_tokens=resident.count_tokens if resident else None)
                            record["cognition"] = packet
                            if resident:
                                # Preserve the actual native preprocessing response, not an estimated count.
                                record["native_preparation"] = resident._prepare(packet["messages"])
                            group["records"].append({"actor_id": actor, "prompt_chars": packet["retrieval"]["prompt_chars"],
                                                     "prompt_tokens": packet["retrieval"]["prompt_tokens"],
                                                     "selected_memories": packet["retrieval"]["selected_count"],
                                                     "budget_removed_count": len(packet["retrieval"]["budget_removed_ids"])})
                        except Exception as exc:
                            record["error"] = {"type": type(exc).__name__, "message": str(exc)}
                            if hasattr(exc, "exchange"):
                                record["failed_native_exchange"] = exc.exchange
                            group["failures"].append({"actor_id": actor, **record["error"]})
                            # The irreducible current view is retained even when its native size exceeds the budget.
                            try:
                                record["unbudgeted_current_view"] = build_prompt(
                                    observation, [], configuration, memory_disabled=disabled,
                                    prompt_style="compact_v2", memory_projection="compact_v1", max_prompt_chars=131072)
                            except Exception as detail:
                                record["unbudgeted_view_error"] = {"type": type(detail).__name__, "message": str(detail)}
                        raw.write(canon(record) + "\n")
                        raw.flush()
                    records = group["records"]
                    group["successful_prompt_count"] = len(records)
                    group["failure_count"] = len(group["failures"])
                    group["with_memory_count"] = sum(row["selected_memories"] > 0 for row in records)
                    group["mean_selected_memories"] = statistics.mean(row["selected_memories"] for row in records) if records else None
                    token_counts = [row["prompt_tokens"] for row in records if row["prompt_tokens"] is not None]
                    group["maximum_native_prompt_tokens"] = max(token_counts, default=None)
                    write_json(out / "summary.json", summary)
            if resident and resident._calls != 0:
                raise AssertionError("context-only probe unexpectedly requested model generation")
            summary["complete"] = True
    except Exception as exc:
        summary["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        summary["resident"] = resident.metadata if resident else None
        summary["model_generations"] = resident._calls if resident else 0
        write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model-id", choices=("lfm", "sprocket"), default="sprocket")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--populations", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--history-rounds", type=int, default=8)
    args = parser.parse_args()
    if len(args.populations) != len(set(args.populations)) or any(value not in (4, 8, 16, 32) for value in args.populations):
        parser.error("populations must be distinct values from4,8,16,32")
    if not 1 <= args.history_rounds <= 16:
        parser.error("history-rounds must be within1..16")
    result = run_probe(args)
    print(json.dumps({"complete": result["complete"], "model_generations": result["model_generations"],
                      "groups": len(result["groups"]), "native_tokenization": result["native_tokenization"]}))


if __name__ == "__main__":
    main()
