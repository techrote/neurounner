#!/usr/bin/env python3
"""Derive descriptive pilot counts without changing or executing archived runs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from society.metrics import compute_metrics  # noqa: E402
import society.metrics as metrics_module  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(archives: list[Path]) -> dict:
    result = {
        "schema": "society-pilot-audit-v1", "disposition": "exploratory / Draft / HOLD",
        "model_calls_during_audit": 0,
        "source_code_sha256": {"scripts/society_pilot_audit.py": sha(Path(__file__)),
                               "society/metrics.py": sha(Path(metrics_module.__file__))},
        "source_files_sha256": {}, "runs": [], "matched_request_checks": [],
        "qualification": "Descriptive counts; independent unit is run, not turn or resident. Configured memory is distinct from realized selection. No semantic or causal effect is inferred.",
    }
    request_sets = {}
    for archive in sorted(archives):
        inventory = archive / "provenance/hashes.sha256"
        result["source_files_sha256"][f"{archive.name}/provenance/hashes.sha256"] = sha(inventory)
        for run in sorted((archive / "raw/runs").iterdir()):
            if not run.is_dir():
                continue
            for file in sorted(run.rglob("*")):
                if file.is_file():
                    result["source_files_sha256"][f"{archive.name}/{file.relative_to(archive).as_posix()}"] = sha(file)
            single, shards = run / "events.jsonl", sorted(run.glob("events-*.jsonl"))
            if single.exists() and shards:
                raise ValueError("ambiguous event files")
            files = [single] if single.exists() else shards
            events = [json.loads(line) for file in files for line in file.read_text().splitlines() if line.strip()]
            metadata, initial, final = read(run / "run.json"), read(run / "initial_state.json"), read(run / "final_state.json")
            status = read(run / "run_status.json")
            metrics = compute_metrics(events, initial, final, metadata)
            model = [e for e in events if e.get("source_kind") == "model"]
            actors = [e for e in events if e.get("source_kind") in ("model", "scripted_control")]
            short = [e for e in actors if e.get("tick", 0) < 2]
            accepted = [e for e in actors if (e.get("validation") or {}).get("accepted") is True]
            result["runs"].append({
                "run_id": metadata.get("run_id", run.name),
                "archive": archive.name, "source_kind_counts": metrics["source_counts"],
                "world_seed": metadata.get("world_seed"), "population": metrics["population"],
                "configuration": metadata.get("configuration"), "model": metadata.get("model"),
                "status": status, "source_validity": metrics["by_source"],
                "native_generation": metrics["model_generation"], "memory": metrics["memory"],
                "final_outcomes": metrics["outcomes"], "repetition": metrics["repetition"],
                "accepted_actions": dict(sorted(Counter((e.get("proposed_action") or {}).get("action", "unknown") for e in accepted).items())),
                "validator_rejection_reasons": dict(sorted(Counter(e["validation"].get("reason", "unknown") for e in actors if e["validation"].get("accepted") is not True).items())),
                "first_two_rounds": {"attempts": len(short), "accepted": sum(e["validation"].get("accepted") is True for e in short)},
                "final_projects": final.get("projects", {}),
                "literal_placeholder_target_attempts": sum((e.get("proposed_action") or {}).get("target") in ("agent_id", "location_id", "project_id", "all|agent_id") for e in model),
            })
            if model:
                request_sets[metadata.get("run_id", run.name)] = model
    for run_id, episodic in sorted(request_sets.items()):
        if "-episodic-" not in run_id:
            continue
        minimal_id = run_id.replace("-episodic-", "-minimal-")
        minimal = request_sets.get(minimal_id)
        if minimal is None:
            continue
        identities_match = len(episodic) == len(minimal) and all(
            (a.get("actor_id"), a.get("tick")) == (b.get("actor_id"), b.get("tick"))
            for a, b in zip(minimal, episodic))
        result["matched_request_checks"].append({
            "minimal_run": minimal_id, "episodic_run": run_id,
            "same_actor_tick_sequence": identities_match,
            "paired_turns": len(episodic) if identities_match else None,
            "identical_request_objects": sum(a.get("request") == b.get("request") for a, b in zip(minimal, episodic)) if identities_match else None,
            "identical_raw_outputs": sum((a.get("generation") or {}).get("raw_text") == (b.get("generation") or {}).get("raw_text") for a, b in zip(minimal, episodic)) if identities_match else None,
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.archives)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    print(json.dumps({"runs": len(result["runs"]), "output_sha256": sha(args.out), "model_calls": 0}))


if __name__ == "__main__":
    main()
