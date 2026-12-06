#!/usr/bin/env python3
"""Fixed Village seen-target diagnostic; local teacher forcing, no generation/training."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
from pathlib import Path

from village_001c_seen import (
    ARMS, LOCK, MEMBERS, ROOT, SYSTEM, admit_adapter, admit_base, dump, read,
    sha_file, verify_selection,
)

GREEDY_SHA = "48b321d2dca911dab3fda876e46620b1d934503e8f3c643bdcc21043ed7db574"


def prefix_match(gold, observed):
    size = 0
    for a, b in zip(gold, observed):
        if a != b:
            break
        size += 1
    return size


def classify_suffix(token_ids, common, eos):
    candidates = [i for i in range(common, len(token_ids)) if token_ids[i] == eos]
    if len(candidates) != 1 or candidates[0] <= common:
        raise ValueError("Expected nonempty authored content and one terminal EOS")
    return candidates[0]


def summary(records):
    result = {}
    for stratum in ("all", "ancestral_copy", "cloud_expansion"):
        groups = {m: {arm: [] for arm in ARMS} for m in MEMBERS}
        for r in records:
            if stratum == "all" or stratum == r["source_kind"]:
                groups[r["member_id"]][r["arm"]].append(r)
        expect = 2 if stratum == "all" else 1
        if any(len(v[arm]) != expect for v in groups.values() for arm in ARMS):
            raise ValueError("Incomplete fixed panel")
        report = {}
        for metric in ("content_nll", "supervised_nll", "content_top1",
                       "terminal_eos_probability", "terminal_eos_rank", "terminal_eos_top1",
                       "premature_eos_probability", "greedy_prefix_fraction"):
            per = {m: {arm: statistics.mean(x[metric] for x in arms[arm]) for arm in ARMS}
                   for m, arms in groups.items()}
            deltas = {m: p["C"] - p["BASE"] for m, p in per.items()}
            report[metric] = {
                "by_arm": {arm: statistics.mean(v[arm] for v in per.values()) for arm in ARMS},
                "C_minus_BASE": statistics.mean(deltas.values()), "by_member": deltas,
            }
        report["greedy_caps"] = {a: sum(r["greedy_reached_cap"] for v in groups.values() for r in v[a]) for a in ARMS}
        report["greedy_ended_eos"] = {a: sum(r["greedy_ended_eos"] for v in groups.values() for r in v[a]) for a in ARMS}
        result[stratum] = report
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "archives", "greedy", "out"):
        p.add_argument("--" + field, required=True, type=Path)
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import peft
    import torch
    import transformers
    from village_001c_train_member import encode_example

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    lock = read(LOCK)
    rows = verify_selection(ROOT, lock)
    if sha_file(args.greedy) != GREEDY_SHA:
        raise ValueError("Greedy corpus is not the archived exact run")
    greedy = {(r["arm"], r["example_id"]): r for r in map(json.loads, args.greedy.read_text().splitlines())}
    if set(greedy) != {(a, row["example_id"]) for a in ARMS for row in rows}:
        raise ValueError("Greedy run does not match the intended panel")
    admit_base(args.base, lock)
    args.out.mkdir(parents=True, exist_ok=False)
    for m in MEMBERS:
        admit_adapter(args.archives, args.out / m, lock["inputs"][m])
    dump(args.out / "run-config.json", {
        "source_sha256": sha_file(Path(__file__)),
        "original_encoder_sha256": sha_file(ROOT / "scripts/village_001c_train_member.py"),
        "input_lock_sha256": sha_file(LOCK), "greedy_sha256": GREEDY_SHA,
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__,
                    "peft": peft.__version__, "transformers": transformers.__version__,
                    "platform": platform.platform(), "cpu_threads": 4, "dtype": "float32"},
        "ceiling": {"forwards": 48, "sequence_tokens": 512, "optimizer_steps": 0,
                    "new_generations": 0, "provider_requests": 0},
    })
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.base, local_files_only=True, trust_remote_code=False)
    eos = tokenizer.eos_token_id
    records = []
    with (args.out / "token-records.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for arm, member in [("BASE", None), *(("C", m) for m in MEMBERS)]:
            model = transformers.AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True,
                trust_remote_code=False, use_safetensors=True, dtype=torch.float32)
            if member:
                model = peft.PeftModel.from_pretrained(model, args.out / member,
                    local_files_only=True, is_trainable=False)
            model.eval()
            for row in rows:
                if member and member != row["member_id"]:
                    continue
                eid = row["example_id"]
                native = encode_example(tokenizer, SYSTEM, row, 512)
                full = native["input_ids"][0].tolist()
                common = len(full) - native["supervised_tokens"]
                terminal = classify_suffix(full, common, eos)
                prior = greedy[(arm, eid)]
                if prefix_match(full, prior["input_token_ids"]) != common:
                    raise ValueError(f"Canonical prefix changed: {arm}/{eid}")
                with torch.inference_mode():
                    logits = model(input_ids=native["input_ids"], attention_mask=native["attention_mask"],
                                   use_cache=False).logits[0, common - 1:len(full) - 1]
                    logp = torch.log_softmax(logits, dim=-1)
                    steps = []
                    for j, gold in enumerate(full[common:]):
                        point = common + j
                        winner = int(torch.argmax(logits[j]).item())
                        steps.append({
                            "position": point, "role": "content" if point < terminal else "eos" if point == terminal else "template_tail",
                            "gold": gold, "top1": winner, "gold_logp": float(logp[j, gold]),
                            "eos_logp": float(logp[j, eos]),
                            "eos_rank": int((logits[j] > logits[j, eos]).sum()) + 1 if point == terminal else None,
                        })
                c = steps[:terminal - common]
                end = steps[terminal - common]
                ids = prior["output_token_ids"]
                lcp = prefix_match(full[common:terminal], ids)
                import math
                record = {"arm": arm, "example_id": eid, "member_id": row["member_id"],
                    "source_kind": row["source_kind"], "sequence_token_ids": full, "prompt_boundary": common,
                    "eos_id": eos, "steps": steps,
                    "content_nll": -statistics.mean(x["gold_logp"] for x in c),
                    "supervised_nll": -statistics.mean(x["gold_logp"] for x in steps),
                    "content_top1": statistics.mean(x["gold"] == x["top1"] for x in c),
                    "terminal_eos_probability": math.exp(end["eos_logp"]),
                    "terminal_eos_top1": end["top1"] == eos, "terminal_eos_rank": end["eos_rank"],
                    "premature_eos_probability": statistics.mean(math.exp(x["eos_logp"]) for x in c),
                    "greedy_prefix_count": lcp, "greedy_prefix_fraction": lcp / len(c),
                    "greedy_ended_eos": bool(ids and ids[-1] == eos),
                    "greedy_reached_cap": prior["reached_token_cap"],
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                records.append(record)
            del model
    dump(args.out / "summary.json", {"forward_count": len(records), "no_training": True,
         "no_new_generations": True, "strata": summary(records)})
    print(f"{len(records)} fixed teacher-forced forwards")


if __name__ == "__main__":
    main()
