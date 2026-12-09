"""Run and preserve the six declared authored relay controls on a frozen source."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent / "neurounner"
sys.path.insert(0, str(REPO))

from society.archive import archive_runs, audit_archive
from society.controls import RELAY_WITNESS_PROVENANCE
from society.memory import digest
from society.records import file_digest, iter_records, read_json, source_identity, write_hash_inventory, write_json
from society.runner import run_experiment, verify_run
from society.scenarios import get_scenario


def main():
    plan_path = REPO / "experiments/society-002/relay-feasibility-plan.json"
    plan = read_json(plan_path)
    scenario = get_scenario("relay_v1")
    assert digest(scenario) == plan["scenario_canonical_sha256"]
    stage = REPO.parent / "relay-feasibility-runs"
    execution = REPO.parent / "relay-feasibility-execution"
    dataset = REPO / "datasets/society-002-feasibility-20261209"
    if dataset.exists():
        raise FileExistsError("Refusing to replace an existing feasibility archive")
    identity = source_identity(REPO)
    write_json(execution / "source-identity.json", identity, exclusive=True)
    write_json(execution / "control-provenance.json", RELAY_WITNESS_PROVENANCE, exclusive=True)
    for name, expected in identity["files"].items():
        source, target = REPO / name, execution / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert file_digest(target) == expected
    shutil.copyfile(__file__, execution / "reproduce-archive.py")
    paths, results = [], []
    for spec in plan["runs"]:
        assert source_identity(REPO)["source_sha256"] == identity["source_sha256"], "Source moved during execution"
        path = stage / spec["run_id"]
        run_experiment(
            path, run_id=spec["run_id"], scenario=scenario, seed=spec["seed"],
            population=spec["population"], rounds=spec["rounds"], configuration=spec["configuration"],
            control_policy=spec["control"], phase=plan["phase"],
            plan_id=plan["plan_id"], plan_sha256=file_digest(plan_path),
            checkpoint_cadence=plan["checkpoint_cadence"], action_interface=plan["action_interface"],
            wall_budget_seconds=spec["wall_budget_seconds"], stop_when_all_incapacitated=False,
            **plan["cognition"], **plan["generation"],
        )
        assert source_identity(REPO)["source_sha256"] == identity["source_sha256"], "Source moved during execution"
        integrity = verify_run(path)
        state = read_json(path / "final_state.json")
        events = list(iter_records(path))
        actions = [e for e in events if e["source_kind"] == "scripted_control"]
        effects = [effect for e in events for effect in e["validation"]["effects"]]
        row = {
            "run_id": spec["run_id"], "control": spec["control"], "seed": spec["seed"],
            "world_rounds": state["round"], "action_attempts": len(actions),
            "accepted_actions": sum(e["validation"]["accepted"] for e in actions),
            "alive": sum(a["needs"]["health"] > 0 for a in state["agents"].values()),
            "health_total": sum(a["needs"]["health"] for a in state["agents"].values()),
            "projects_complete": sum(p["complete"] for p in state["projects"].values()),
            "fulfilled_commitments": sum(c["status"] == "fulfilled" for c in state["commitments"]),
            "local_deliveries": sum(len(e["recipients"]) for e in effects if e["type"] == "communication"),
            "delayed_deliveries": sum(len(e["recipients"]) for e in effects if e["type"] == "communication_delivered"),
            "surge_prevented": any(e["type"] == "disruption_prevented" and e["event_id"] == "surge" for e in effects),
            "source_sha256": identity["source_sha256"], "integrity": integrity,
        }
        paths.append(path)
        results.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    write_json(execution / "qualification.json", {"schema": "society-relay-feasibility-v1", "model_calls": 0, "runs": results}, exclusive=True)
    result = archive_runs(paths, dataset, extra_raw=[execution], plan_files=[plan_path])
    provenance = read_json(dataset / "provenance/source-artifacts.json")
    provenance["original_execution_boundary"] = "New local Python execution of explicitly authored relay feasibility schedules on one frozen source. No model or remote inference was invoked."
    provenance["control_provenance"] = RELAY_WITNESS_PROVENANCE
    provenance["source_snapshot"] = "raw/execution/relay-feasibility-execution/source"
    write_json(dataset / "provenance/source-artifacts.json", provenance)
    write_json(dataset / "compiled/qualification.json", {"schema": "society-relay-feasibility-v1", "model_calls": 0, "runs": results})
    text = [
        "# SOCIETY-002 relay feasibility and retained negative controls", "",
        "**Experimental research / Draft / HOLD. Zero model responses.**", "",
        "This append-only archive contains six complete 24-round, four-resident control histories.",
        "The controls are openly authored scenario-specific schedules. They establish mechanical",
        "reachability and the causal effects of maintenance, not autonomous competence.", "",
        "The original three scenarios and historical model failures remain separate and unchanged.",
        "The relay schedule was developed in public software tests before these archive runs; this",
        "is exploratory feasibility validation, not a blind or confirmatory model population.", "",
        "| Control | Seed | Accepted / attempted | Alive / 4 | Health / 24 | Delayed deliveries | Surge prevented |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in results:
        text.append(f"| {row['control']} | {row['seed']} | {row['accepted_actions']} / {row['action_attempts']} | {row['alive']} / 4 | {row['health_total']} / 24 | {row['delayed_deliveries']} | {row['surge_prevented']} |")
    text += [
        "", "The v0 condition reexecutes the unsuccessful first physical schedule with the current",
        "witness message wording. It retains late-consumption failure rather than redefining",
        "construction completion as societal success. The no-repair condition changes exactly two",
        "repair actions to waits and retains every subsequent failed road or resource proposal.", "",
        "The successful witness uses four new material units after wear, fulfills one real promise,",
        "and survives with incomplete health recovery. It does not achieve every private objective.", "",
        "## Exact records and reproduction", "",
        "Each raw run contains exact control prompt projections, output action text, source kind,",
        "parse/validation receipts, state transitions, owned memories, request journals, chained",
        "records and a replay-checked checkpoint. They are not model-generated transcripts.",
        "The exact Python/configuration source is included under the source snapshot recorded in",
        "provenance/source-artifacts.json and bound by each run header's file hashes.", "",
        "```sh",
        "python -m society campaign --plan experiments/society-002/relay-feasibility-plan.json --out fresh-relay-feasibility",
        "python -m society audit-archive datasets/society-002-feasibility-20261209",
        "```", "",
        "See docs/SOCIETY_002_ENVIRONMENTS.md for rules, original replay preservation, message",
        "exposure limits, physical losses and interpretation. Failed cases remain in every table.", "",
    ]
    (dataset / "README.md").write_text("\n".join(text), encoding="utf-8")
    write_hash_inventory(dataset)
    audit = audit_archive(dataset)
    assert not audit["retained_unverified_runs"]
    print(json.dumps({"archive": str(dataset), "model_calls": 0, "verified_runs": len(audit["verified_runs"]), "inventory": audit["inventory"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
