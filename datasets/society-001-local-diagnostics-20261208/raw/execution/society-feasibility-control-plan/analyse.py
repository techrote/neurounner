"""Read-only, source-frozen summary of the predeclared authored control cohort."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PLAN_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PLAN_ROOT / "source"))

from society.runner import verify_run


def main() -> None:
    run_root = Path(sys.argv[1]).resolve()
    output = Path(sys.argv[2]).resolve()
    if output.exists():
        raise FileExistsError(output)
    plan_bytes = (PLAN_ROOT / "plan.json").read_bytes()
    plan = json.loads(plan_bytes)
    rows = []
    for scenario in plan["scenarios"]:
        for seed in plan["seeds"]:
            run = run_root / f"feasibility-v3-{scenario}-s{seed}-p4-r24"
            verified = verify_run(run)
            header = json.loads((run / "run.json").read_bytes())
            state = json.loads((run / "final_state.json").read_bytes())
            summary = json.loads((run / "summary.json").read_bytes())
            events = [json.loads(line) for path in sorted(run.glob("events-*.jsonl"))
                      for line in path.read_text().splitlines()]
            controls = [e for e in events if e["source_kind"] == "scripted_control"]
            environment = [e for e in events if e["source_kind"] == "environment"]
            first_inactive = {}
            for event in environment:
                for actor_id, agent in event["state_after"]["agents"].items():
                    if agent["needs"]["health"] <= 0:
                        first_inactive.setdefault(actor_id, {
                            "round": event["validation"]["round"],
                            "event_index": event["event_index"],
                        })
            rows.append({
                "run_id": run.name,
                "scenario": scenario,
                "seed": seed,
                "verified": verified,
                "header_file_sha256": hashlib.sha256((run / "run.json").read_bytes()).hexdigest(),
                "run_header_sha256": events[0]["run_header_sha256"],
                "source_counts": summary["source_counts"],
                "control_action_acceptance": summary["by_source"]["scripted_control"]["accepted_action_rate"],
                "action_counts": summary["by_source"]["scripted_control"]["accepted_action_counts"],
                "alive": sum(a["needs"]["health"] > 0 for a in state["agents"].values()),
                "health_total": sum(a["needs"]["health"] for a in state["agents"].values()),
                "projects": state["projects"],
                "task_goals_complete": summary["outcomes"]["non_survival_objective_completion"],
                "first_inactive": first_inactive,
                "waits_while_inactive": sum(
                    e["observation"]["agent"]["needs"]["health"] <= 0
                    and e["proposed_action"].get("action") == "wait"
                    for e in controls
                ),
                "selected_memory_counts": sorted(set(len(e["retrieved_memories"]) for e in controls)),
                "selected_memory_records": sum(len(e["retrieved_memories"]) for e in controls),
                "disruptions": [
                    {"event_index": e["event_index"], "round": e["validation"]["round"], **effect}
                    for e in environment for effect in e["validation"]["effects"]
                    if effect["type"] in ("disruption", "disruption_prevented")
                ],
                "agents": {actor_id: {
                    "location": agent["location"], "inventory": agent["inventory"],
                    "needs": agent["needs"], "objectives": agent["objectives"],
                } for actor_id, agent in state["agents"].items()},
            })
    result = {
        "schema": "society-authored-feasibility-analysis-v1",
        "plan_id": plan["plan_id"],
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "source_kind": "scripted_control", "model_inference": False,
        "phase": "exploratory", "runs": rows,
        "comparison_boundary": "Character-bounded reference controls; no model tokenizer/token cap. Not a token-matched ablation.",
        "independence": "Runs are experimental units; residents and turns within each run are dependent.",
        "interpretation": "Mechanical action acceptance does not establish survival, cooperation, understanding, or autonomous model competence.",
    }
    output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"output": str(output), "runs": len(rows), "verified": all(r["verified"]["verified"] for r in rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
