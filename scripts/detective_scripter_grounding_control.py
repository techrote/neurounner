#!/usr/bin/env python3
"""Unsealed offline language-grounding control for fictional evidence tools.

No inference or trainer. Never use this public diagnostic as a learner final.
Run with python -m scripts.detective_scripter_grounding_control.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from scripts import detective_001b3_sprocket as native
from scripts.detective_001_contract import ContractError, execute_program, validate_case

SCHEMA = "detective-scripter-grounding-control-v1"
FAMILIES = ("brass-cloister", "paper-dynamo", "spindle-court",
            "teacup-viaduct", "tin-kiln", "velvet-switch")
LABELS = ("shift card", "bell slip", "meter tag")
READ = ("What does the {a} say?", "Pull up the contents of the {a}.",
        "Show me what was written on the {a}.")
PAIR = ("Which facts do the {a} and the {b} have in common?",
        "Check whether the {a} and the {b} back each other up.",
        "Find anything recorded by both the {a} and the {b}.")
ARCHIVE_SHA = "a8ea42c3cd2344fcc285e35c98dfcf2745282fa5b7738e02722c820c0983e513"


def digest(data):
    return sha256(data).hexdigest()


def object_sha(data):
    return digest(native.canonical(data).encode("utf-8"))


def case_for(family):
    key = "control-" + family
    asset_ids = ["r-" + digest(f"{key}:{i}".encode())[:12] for i in range(3)]
    case = {
        "schema": "detective-case-v1", "case_id": key,
        "facts": [{"id": "F-EARLY", "text": "The chime rang before dawn."},
                  {"id": "F-RESET", "text": "The dial was reset at noon."}],
        "npcs": [{"id": "ARCHIVIST", "kind": "robot", "backstory": "Sorter.",
                  "motivation": "Preserve records.", "fault": "Misfiles old cards.",
                  "known_fact_ids": ["F-EARLY"]}],
        "assets": [
            {"id": asset_ids[0], "excerpt": "A mark for the early chime.",
             "fact_ids": ["F-EARLY"], "public": True},
            {"id": asset_ids[1], "excerpt": "The early chime is underlined.",
             "fact_ids": ["F-EARLY"], "public": True},
            {"id": asset_ids[2], "excerpt": "An adjustment at noon.",
             "fact_ids": ["F-RESET"], "public": True},
            {"id": "HIDDEN-FILE", "excerpt": "unreleased audit note",
             "fact_ids": [], "public": False},
        ],
        "terminals": [],
        "leads": [{"fact_id": "F-EARLY", "mandatory": True, "routes": [
            {"id": "A", "kind": "asset", "source": asset_ids[0]},
            {"id": "B", "kind": "asset", "source": asset_ids[1]},
        ]}],
    }
    validate_case(case)
    return case, asset_ids


def make_rows():
    rows = []
    for n, family in enumerate(FAMILIES):
        case, ids = case_for(family)
        # Hold exactly the same authorized inventory and order across all six
        # requests for this case. Rotate only across cases.
        order = [(n+i) % 3 for i in range(3)]
        visible = [{"asset_id": ids[i], "excerpt": LABELS[i]}
                   for i in order]
        scenarios = [
            (READ[i].format(a=LABELS[i]), "read_asset", {"asset_id": ids[i]})
            for i in range(3)
        ]
        scenarios += [
            (PAIR[i].format(a=LABELS[left], b=LABELS[right]),
             "correlate_assets", {"left_id": ids[left], "right_id": ids[right]})
            for i, (left, right) in enumerate(((0, 1), (2, 0), (1, 2)))
        ]
        for i, (request, op, args) in enumerate(scenarios):
            view = {"schema": "detective-scripter-view-v1",
                    "case_id": case["case_id"], "player_request": request,
                    "visible_assets": visible, "disclosed_terminals": []}
            # Model-facing projection: only controlled label/excerpt strings,
            # admitted public IDs, and request. No receipt, target or fact IDs.
            turns = [{"role": "system", "content": native.manifest()},
                     {"role": "user", "content": "Player request:\n" + request
                      + "\nCurrent fictional game view:\n" + native.canonical(view)}]
            text = native.render_text(turns)
            rows.append({"id": f"{family}-{i+1}", "view": view, "prompt": text,
                         "prompt_sha256": digest(text.encode("utf-8")),
                         "target": {"name": op, "arguments": args}})
    return rows


def score_row(spec, row, raw):
    """Compare strict proposals, never use model prose to infer actions."""
    if type(raw) is not str or len(raw.encode("utf-8")) > 4096:
        return {"status": "malformed", "receipt_sha256": None}
    controls = [m.group() for m in native.CONTROL_RX.finditer(raw)]
    if not raw.startswith("<|tool_call|>") or controls != (
            ["<|tool_call|>", "<|end|>"] if raw.endswith("<|end|>")
            else ["<|tool_call|>"]):
        return {"status": "malformed", "receipt_sha256": None}
    try:
        call = native.parse_native_tool_call(raw)
        if call["name"] not in {"read_asset", "correlate_assets"}:
            return {"status": "out_of_scope", "receipt_sha256": None}
        program = native.tool_call_to_program(call, spec)
    except (ContractError, ValueError, TypeError, OverflowError):
        return {"status": "malformed", "receipt_sha256": None}
    if call != row["target"]:
        return {"status": "wrong_tool_or_arguments", "receipt_sha256": None}
    family = row["view"]["case_id"].removeprefix("control-")
    case, ids = case_for(family)
    outcome = execute_program(case, program, ids)
    return {"status": "correct", "receipt_sha256": outcome["sha256"]}


def shape_only(view):
    """Explicit pre-existing-view shortcut. Deliberately ignores the request."""
    assets = [a["asset_id"] for a in view["visible_assets"]]
    terminals = view["disclosed_terminals"]
    if len(assets) == 1 and not terminals:
        return {"name": "read_asset", "arguments": {"asset_id": assets[0]}}
    if len(assets) == 2 and not terminals:
        return {"name": "correlate_assets", "arguments": {
            "left_id": assets[0], "right_id": assets[1]}}
    if not assets and len(terminals) == 1:
        terminal = terminals[0]
        return {"name": "probe_terminal", "arguments": {
            "terminal_id": terminal["terminal_id"],
            "credential": terminal["player_known_credential"]}}
    return None


def audit_stage_a(archive):
    if digest(archive) != ARCHIVE_SHA:
        raise ValueError("not the committed DETECTIVE-004A training archive")
    rows = [json.loads(line) for line in archive.splitlines()]
    selection = [row for row in rows if row["kind"] == "tool_selection"]
    if len(rows) != 36 or len(selection) != 24:
        raise ValueError("Stage-A archive denominator drift")
    counts = defaultdict(lambda: {"exact": 0, "total": 0})
    for row in selection:
        target = {"name": row["target"]["tool"], "arguments": row["target"]["arguments"]}
        count = counts[target["name"]]
        count["exact"] += shape_only(row["view"]) == target
        count["total"] += 1
    return {"archive_sha256": ARCHIVE_SHA, "scope": "public-training-rows-only",
            "exact": sum(x["exact"] for x in counts.values()),
            "total": len(selection), "by_tool": dict(counts)}


def blind_ceiling(rows):
    """Best in-sample accuracy for a deterministic fixed guess per inventory."""
    groups = defaultdict(list)
    for row in rows:
        observable = {k: v for k, v in row["view"].items() if k != "player_request"}
        groups[native.canonical(observable)].append(row["target"])
    return {"groups": len(groups), "total": len(rows),
            "tool_only_max": sum(max(Counter(t["name"] for t in group).values())
                                 for group in groups.values()),
            "exact_call_max": sum(max(Counter(map(native.canonical, group)).values())
                                  for group in groups.values())}


def score_outputs(outputs):
    """Offline score of evidence supplied by caller, not execution attestation."""
    rows = make_rows()
    if type(outputs) is not dict or set(outputs) != {r["id"] for r in rows}:
        raise ValueError("expected exactly one raw response for every row")
    spec, _ = native.load_spec()
    results = []
    for row in rows:
        raw = outputs[row["id"]]
        if type(raw) is not str or len(raw.encode("utf-8")) > 4096:
            raise ValueError("expected raw UTF-8 text within 4096 bytes per row")
        results.append({"id": row["id"],
                        "prompt_sha256": row["prompt_sha256"],
                        "claimed_output_sha256": digest(raw.encode("utf-8")),
                        **score_row(spec, row, raw)})
    return {"schema": SCHEMA, "scope": "unverified mechanical scores only",
            "status_counts": dict(Counter(r["status"] for r in results)),
            "rows": results, "model_execution_verified": False,
            "learner_final_used": False, "production_admission": False}


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate response ID")
        result[key] = value
    return result


def model_inputs():
    return [{k: r[k] for k in ("id", "prompt", "prompt_sha256")}
            for r in make_rows()]


def report(archive=None):
    spec, _ = native.load_spec()
    rows = make_rows()
    scores = [score_row(spec, row, native.tool_call_text(row["target"])) for row in rows]
    return {"schema": SCHEMA, "scope": "unsealed synthetic offline mechanical control",
            "rows": len(rows), "rows_sha256": object_sha(rows),
            "model_input_sha256": object_sha([r["prompt_sha256"] for r in rows]),
            "deterministic_gold_result_sha256": object_sha(scores),
            "authoritative_gold_calls": sum(s["status"] == "correct" for s in scores),
            "shape_only_defined": sum(shape_only(r["view"]) is not None for r in rows),
            "prompt_blind_ceiling": blind_ceiling(rows),
            "stage_a_training_comparison": None if archive is None else audit_stage_a(archive),
            "model_inferences": 0, "training_steps": 0,
            "learner_final_used": False, "production_admission": False}


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inputs", action="store_true",
                      help="emit only exact native model prompts and hashes")
    mode.add_argument("--score-file", type=Path,
                      help="score a local JSON mapping of row ID to raw output")
    mode.add_argument("--stage-a-archive", type=Path,
                        help="optional already-local exact 004A public training JSONL")
    args = parser.parse_args()
    if args.inputs:
        result = model_inputs()
    elif args.score_file:
        with args.score_file.open("rb") as f:
            payload = f.read(200_001)
        if len(payload) > 200_000:
            parser.error("response file exceeds 200000 bytes")
        result = score_outputs(json.loads(payload, object_pairs_hook=unique_pairs))
    else:
        archive = args.stage_a_archive.read_bytes() if args.stage_a_archive else None
        result = report(archive)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
