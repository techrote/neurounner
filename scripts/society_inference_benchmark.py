#!/usr/bin/env python3
"""Freeze then execute small real-model scheduling measurements.

This is an inference capacity experiment on immutable initial world views. It
does not advance a society or count successful social behaviour. Exact prompts,
native replies, failures and model/runtime checks survive every attempt.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from society.cognition import build_prompt  # noqa: E402
from society.inference import ResidentLlamaAdapter, host_info, process_usage, sha256_file  # noqa: E402
from society.parsing import parse_action  # noqa: E402
from society.world import World  # noqa: E402

SOURCES = ["society/inference.py", "society/cognition.py", "society/parsing.py",
           "society/world.py", "society/memory.py", "society/scenarios.py",
           "society/schema.py", "config/pins.env", "scripts/society_inference_benchmark.py"]


def canon(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def make_plan(path: Path, *, mode: str = "thread-cache", model_id: str = "lfm") -> dict:
    if path.exists():
        raise ValueError("refusing to replace frozen benchmark plan")
    world = World.from_scenario("commons", seed=7101, population=4)
    packets = []
    for actor in world.agent_ids:
        observation = world.observe(actor)
        packet = build_prompt(observation, [], "minimal")
        packets.append({"agent_id": actor, "observation": observation, **packet})
    if mode == "thread-cache":
        lanes = [
            {"id": "lfm-t1-cold", "model_id": "lfm", "threads": 1, "slots": 1, "processes": 1, "cache_prompt": False, "packet_indices": [0]},
            {"id": "lfm-t2-cold", "model_id": "lfm", "threads": 2, "slots": 1, "processes": 1, "cache_prompt": False, "packet_indices": [0]},
            {"id": "lfm-t4-cold", "model_id": "lfm", "threads": 4, "slots": 1, "processes": 1, "cache_prompt": False, "packet_indices": [0]},
            {"id": "lfm-t2-prefix-cache", "model_id": "lfm", "threads": 2, "slots": 1, "processes": 1, "cache_prompt": True, "packet_indices": [0, 1, 2, 0]},
            {"id": "sprocket-t2-cold", "model_id": "sprocket", "threads": 2, "slots": 1, "processes": 1, "cache_prompt": False, "packet_indices": [0, 1]},
        ]
    elif mode == "topology":
        lanes = [
            {"id": "shared-serial", "model_id": model_id, "threads": 2, "slots": 1, "processes": 1, "cache_prompt": False, "packet_indices": list(range(4))},
            {"id": "shared-two-slots", "model_id": model_id, "threads": 2, "slots": 2, "processes": 1, "cache_prompt": False, "packet_indices": list(range(4))},
            {"id": "two-independent", "model_id": model_id, "threads": 1, "slots": 1, "processes": 2, "cache_prompt": False, "packet_indices": list(range(4))},
        ]
    elif mode == "scheduling":
        checkpoint = {"checkpoint_min_step": 128, "context_checkpoints": 4}
        lanes = [
            {"id": "shared-serial-default-checkpoints", "model_id": model_id, "threads": 4, "slots": 1, "processes": 1, "cache_prompt": True, "packet_indices": list(range(4))},
            {"id": "shared-serial-checkpoint128", "model_id": model_id, "threads": 4, "slots": 1, "processes": 1, "cache_prompt": True, "packet_indices": list(range(4)), "resident": checkpoint},
            {"id": "shared-two-slots-checkpoint128", "model_id": model_id, "threads": 4, "slots": 2, "processes": 1, "cache_prompt": True, "packet_indices": list(range(4)), "resident": checkpoint},
            {"id": "two-independent-checkpoint128", "model_id": model_id, "threads": 2, "slots": 1, "processes": 2, "cache_prompt": True, "packet_indices": list(range(4)), "resident": checkpoint},
        ]
    else:
        raise ValueError("unknown benchmark mode")
    plan = {
        "schema": "society-inference-benchmark-plan-v1", "experiment": "SYNTHETIC-CIVILISATIONS-RENAISSANCE-001",
        "classification": "EXPLORATORY_CAPACITY_NOT_SOCIAL_EVIDENCE", "mode": mode,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources_sha256": {file: sha256_file(ROOT / file) for file in SOURCES},
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_worktree_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines(),
        "fixture": {"scenario": world.config, "seed": 7101, "population": 4, "snapshot": world.snapshot()},
        "packets": packets, "lanes": lanes,
        "generation": {"seed": 88301, "max_tokens": 64, "temperature": 0.0, "top_p": 1.0},
        "resident": {"context": 2048, "timeout_seconds": 120, "batch_size": 128, "ubatch_size": 128},
        "prompt_token_budget": 1536,
        "method": "Initial observations held fixed; no world transitions; no social-quality attribution. Thread/cache changes are declared interventions; small unreplicated timing samples are descriptive.",
        "metrics": ["wall_seconds", "generation_seconds", "queue_seconds", "prompt_tokens", "completion_tokens", "timings", "rss_bytes", "peak_rss_bytes", "raw_syntax", "repeated_prompt_byte_equality"],
    }
    if mode == "scheduling":
        from society.schema import action_json_schema
        plan["resident"]["json_schema"] = action_json_schema()
        plan["classification"] = "EXPLORATORY_RESIDENT_SCHEDULING_NOT_SOCIETY_OUTCOMES"
        plan["logical_population_accounting"] = {
            "world_inhabitants": 4, "distinct_observed_actor_ids": 4, "requests_per_lane": 4,
            "actual_total_model_requests": 16, "model_thread_budget_per_lane": 4,
            "projected_population_counts": [4, 8, 16, 32], "projections_are_not_executed_histories": True,
            "maximum_parallel_server_requests": 2, "maximum_resident_model_processes": 2,
        }
        plan["method"] = (
            "Same four initial partial views, greedy seed and64-token cap, shape-only JSON schema in all lanes. "
            "Four model CPU threads per lane; HTTP/OS scheduling may differ. Compare native default checkpoint spacing8192 "
            "with explicit128(max4), shared serial versus two slots versus two independent two-thread residents. "
            "No world transitions. Raw outputs, native cache_n and100ms sampled aggregate RSS/PSS are retained. "
            "Small shared-host timings are descriptive; population projections are not actual histories."
        )
    write_json(path, plan)
    return plan


def run_plan(path: Path, out: Path, cache_dir: Path) -> dict:
    plan = json.loads(path.read_text())
    if plan.get("schema") != "society-inference-benchmark-plan-v1":
        raise ValueError("unknown benchmark plan")
    for source, expected in plan["sources_sha256"].items():
        if sha256_file(ROOT / source) != expected:
            raise ValueError("source changed since benchmark plan freeze: " + source)
    if out.exists() and any(out.iterdir()):
        raise ValueError("refusing to replace an existing benchmark attempt")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "plan.json", plan)
    source_inventory = []
    for source, expected in plan["sources_sha256"].items():
        relative = Path(source)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("source inventory requires repository-relative paths")
        destination = out / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / relative).read_bytes())
        source_inventory.append({"path": source, "sha256": expected})
    write_json(out / "source/source-identity.json", {
        "local_commit": plan["source_head"], "source_worktree_status": plan.get("source_worktree_status"),
        "files": source_inventory,
        "custody": "Exact source bytes copied and verified before any model requests; later publication commit IDs may differ.",
    })
    raw_path = out / "raw.jsonl"
    report = {"schema": "society-inference-benchmark-result-v1", "plan_sha256": sha256_file(path),
              "classification": plan["classification"], "complete": False, "host": host_info(), "lanes": []}
    write_json(out / "summary.json", report)
    for lane in plan["lanes"]:
        adapters = []
        lane_start = time.perf_counter()
        info: dict[str, Any] = {"lane": lane, "complete": False, "results": []}
        report["lanes"].append(info)
        sampler_stop = threading.Event()
        resource_samples = []
        def sample_resources():
            with (out / (lane["id"] + "-resources.jsonl")).open("x", encoding="utf-8") as handle:
                while not sampler_stop.is_set():
                    usages = [process_usage(adapter.pid) for adapter in list(adapters)
                              if adapter.process is not None and adapter.process.poll() is None]
                    if usages:
                        sample = {"elapsed_seconds": time.perf_counter() - lane_start,
                                  "processes": usages,
                                  "rss_sum_bytes": sum(row.get("rss_bytes") or 0 for row in usages),
                                  "pss_sum_bytes": sum(row.get("pss_bytes") or 0 for row in usages)
                                                   if all(row.get("pss_bytes") is not None for row in usages) else None}
                        resource_samples.append(sample)
                        handle.write(canon(sample) + "\n")
                        handle.flush()
                    sampler_stop.wait(.1)
        sampler = threading.Thread(target=sample_resources, daemon=True)
        sampler.start()
        try:
            for index in range(lane["processes"]):
                resident_settings = {**plan["resident"], **lane.get("resident", {})}
                adapter = ResidentLlamaAdapter(lane["model_id"], cache_dir=cache_dir,
                    log_dir=out / "logs" / lane["id"] / str(index), threads=lane["threads"],
                    slots=lane["slots"], cache_prompt=lane["cache_prompt"], **resident_settings)
                adapters.append(adapter)
                adapter.start()
            requests = []
            for index, packet_index in enumerate(lane["packet_indices"]):
                packet = plan["packets"][packet_index]
                requests.append({"messages": packet["messages"], **plan["generation"]})
            run_start = time.perf_counter()
            write_lock = threading.Lock()
            def call(index: int) -> dict:
                adapter = adapters[index % len(adapters)]
                count = adapter.count_tokens(requests[index]["messages"])
                if count > plan["prompt_token_budget"]:
                    raise ValueError("immutable benchmark prompt exceeds declared input budget")
                row = adapter.generate(**requests[index])
                parsed = parse_action(row["raw_text"])
                entry = {"lane_id": lane["id"], "index": index,
                         "agent_id": plan["packets"][lane["packet_indices"][index]]["agent_id"],
                         "inference": row, "parse": parsed}
                with write_lock:
                    with raw_path.open("a", encoding="utf-8") as raw:
                        raw.write(canon(entry) + "\n")
                        raw.flush()
                        os.fsync(raw.fileno())
                    info["results"].append({"index": index, "agent_id": entry["agent_id"],
                        **{key: row.get(key) for key in ("prompt_tokens", "completion_tokens", "latency_seconds", "generation_seconds", "queue_seconds", "finish_reason", "error", "timings", "rss_bytes", "peak_rss_bytes", "reused_prompt_tokens")},
                        "raw_valid": parsed["raw_valid"], "repaired": parsed["repaired"],
                        "raw_text_sha256": row["raw_text_sha256"]})
                    write_json(out / "summary.json", report)
                    print(json.dumps({"lane": lane["id"], "index": index, "latency": row["latency_seconds"], "raw_text": row["raw_text"], "error": row["error"]}), flush=True)
                return row
            caller_threads = max(len(adapters), lane["slots"])
            if caller_threads == 1:
                rows = [call(index) for index in range(len(requests))]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=caller_threads) as pool:
                    rows = list(pool.map(call, range(len(requests))))
            info["generation_wall_seconds"] = time.perf_counter() - run_start
            info["schedule"] = {"caller_threads": caller_threads, "resident_processes": len(adapters),
                                "server_slots_per_process": lane["slots"], "logical_requests": len(requests),
                                "maximum_inflight_requests_per_process": [adapter._max_active_calls for adapter in adapters]}
            info["completion_tokens"] = sum(row["completion_tokens"] for row in rows)
            info["aggregate_tokens_per_second"] = info["completion_tokens"] / info["generation_wall_seconds"]
            info["latency_median_seconds"] = statistics.median(row["latency_seconds"] for row in rows)
            if len(lane["packet_indices"]) > 1 and lane["packet_indices"][0] == lane["packet_indices"][-1]:
                info["repeated_prompt_byte_equality"] = rows[0]["raw_text"] == rows[-1]["raw_text"]
                info["repeated_prompt_token_equality"] = rows[0].get("prompt_token_ids") == rows[-1].get("prompt_token_ids")
            info["complete"] = True
        except Exception as exc:
            info["error"] = {"type": type(exc).__name__, "message": str(exc)}
            print(json.dumps({"lane": lane["id"], "error": info["error"]}), flush=True)
        finally:
            for adapter in adapters:
                adapter.close()
            sampler_stop.set()
            sampler.join(timeout=5)
            info["resource_sampling"] = {
                "nominal_interval_seconds": .1, "sample_count": len(resource_samples),
                "peak_sampled_aggregate_rss_bytes": max((row["rss_sum_bytes"] for row in resource_samples), default=None),
                "peak_sampled_aggregate_pss_bytes": max((row["pss_sum_bytes"] for row in resource_samples
                                                       if row["pss_sum_bytes"] is not None), default=None),
                "rss_note": "Sum of process RSS counts shared mapped weight pages more than once; PSS apportions shared pages. Sampled aggregate peaks may miss shorter spikes.",
            }
            info["residents"] = [adapter.metadata for adapter in adapters]
            info["lane_total_seconds"] = time.perf_counter() - lane_start
            write_json(out / "summary.json", report)
    report["complete"] = all(lane["complete"] for lane in report["lanes"])
    write_json(out / "summary.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("plan")
    freeze.add_argument("path", type=Path)
    freeze.add_argument("--mode", choices=("thread-cache", "topology", "scheduling"), default="thread-cache")
    freeze.add_argument("--model-id", choices=("lfm", "sprocket"), default="lfm")
    run = sub.add_parser("run")
    run.add_argument("plan", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        result = make_plan(args.path, mode=args.mode, model_id=args.model_id)
        print(json.dumps({"path": str(args.path), "sha256": sha256_file(args.path), "calls": sum(len(lane["packet_indices"]) for lane in result["lanes"])}))
    else:
        run_plan(args.plan, args.out, args.cache_dir)


if __name__ == "__main__":
    main()
