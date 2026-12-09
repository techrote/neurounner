"""Predeclared campaign budget and unchanged checkpoint continuation contracts."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import os
from pathlib import Path
import time
import uuid

from .records import canonical_bytes, digest, file_digest, read_json, write_json


def claim_budget(path: str | Path, seconds: float, *, plan_sha256: str) -> dict:
    """Share one wall deadline between independent local model lanes.

    A complete JSON temp file is hard-linked into place atomically. This starts
    conservatively just before the first native run, never after its first call.
    An existing origin is reused, not reset by a new lane or continuation.
    """
    if not isinstance(seconds, (int, float)) or not 0 < seconds <= 86400:
        raise ValueError("campaign wall budget must be positive and at most one day")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        result = read_json(path)
    else:
        now = time.time()
        result = {"schema": "society-campaign-budget-v1", "origin_epoch_seconds": now,
                  "origin_utc": datetime.fromtimestamp(now, timezone.utc).isoformat(),
                  "deadline_epoch_seconds": now + seconds, "wall_budget_seconds": seconds,
                  "primary_plan_sha256": plan_sha256,
                  "origin_rule": "before_first_native_run; conservative of first native request"}
        temp = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        write_json(temp, result, exclusive=True)
        try:
            try:
                os.link(temp, path)
            except FileExistsError:
                result = read_json(path)
        finally:
            temp.unlink()
    if (result.get("schema") != "society-campaign-budget-v1"
            or result.get("primary_plan_sha256") != plan_sha256
            or result.get("wall_budget_seconds") != seconds
            or result.get("deadline_epoch_seconds") != result.get("origin_epoch_seconds", 0) + seconds):
        raise ValueError("existing shared wall budget differs from its registered identity")
    return result


def continuation_contract(parent_path, spec, plan, *, runtime, cognition, generation):
    """Verify parent custody and all decision treatments before continuing state."""
    from .runner import verify_run
    parent_path = Path(parent_path)
    verified = verify_run(parent_path)
    previous = read_json(parent_path / "run.json")
    status = read_json(parent_path / "run_status.json")
    checkpoint = read_json(parent_path / "checkpoint.json")
    if verified["run_status"] != "complete":
        raise ValueError("registered continuation requires a verified complete parent")
    if previous["run_id"] != spec["continue_from_run_id"]:
        raise ValueError("continuation parent run identity differs")
    if plan.get("parent_plan_sha256") and previous.get("plan_sha256") != plan["parent_plan_sha256"]:
        raise ValueError("continuation parent plan identity differs")
    comparisons = {"seed": spec["seed"], "population": spec.get("population", 4),
                   "scenario_id": spec["scenario"], "configuration": spec.get("configuration", "situated"),
                   "identity_neutral": spec.get("identity_neutral", False),
                   "memory_disabled": spec.get("memory_disabled", False),
                   "action_interface": spec.get("action_interface", plan.get("action_interface", "direct_v1"))}
    for field, expected in comparisons.items():
        if previous.get(field) != expected:
            raise ValueError(f"continuation changes parent treatment: {field}")
    for field, expected in generation.items():
        if previous["generation"].get(field) != expected:
            raise ValueError(f"continuation changes generation setting: {field}")
    for field, expected in cognition.items():
        if previous["cognition"].get(field) != expected:
            raise ValueError(f"continuation changes cognitive setting: {field}")
    model = previous.get("model") or {}
    if model.get("model_id") != spec.get("model"):
        raise ValueError("continuation changes pinned model family")
    for field, expected in runtime.items():
        if field in ("timeout_seconds", "startup_timeout_seconds"):
            continue  # Operational timeout, recorded in the frozen plan.
        key = "context_tokens_per_slot" if field == "context" else field
        if model.get(key) != expected:
            raise ValueError(f"continuation changes native runtime setting: {field}")
    linkage = {"run_id": previous["run_id"], "run_file_sha256": file_digest(parent_path / "run.json"),
               "last_record_sha256": status["last_record_sha256"],
               "last_journal_record_sha256": status.get("last_journal_record_sha256"),
               "checkpoint_sha256": file_digest(parent_path / "checkpoint.json"),
               "source": copy.deepcopy(previous.get("source")),
               "same_dependent_society": True, "worker_restart_required": True}
    active = any(actor["needs"]["health"] > 0 for actor in read_json(parent_path / "final_state.json")["agents"].values())
    return {"initial_checkpoint": checkpoint, "parent_run": linkage, "scenario": previous["scenario"],
            "active": active, "pinned_model": model.get("model"), "pinned_runtime": model.get("runtime")}


def nonexecution_receipt(output, *, spec, plan_sha256, reason, parent_run=None):
    """Keep a declared missing/terminal slot without manufacturing a society run."""
    path = Path(output) / "nonexecution" / (spec["run_id"] + ".json")
    receipt = {"schema": "society-nonexecution-v1", "run_id": spec["run_id"],
               "spec": copy.deepcopy(spec), "spec_sha256": digest(spec),
               "plan_sha256": plan_sha256, "reason": reason, "parent_run": parent_run,
               "model_calls": 0, "world_actions": 0, "successful_society": False}
    write_json(path, receipt, exclusive=True)
    return receipt
