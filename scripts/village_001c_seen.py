#!/usr/bin/env python3
"""Bounded, local-only replay of 24 predetermined VILLAGE-001C seen prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "experiments/village-001/seen-c-20261206/input-lock.json"
MEMBERS = tuple(f"V-G{i:02}-A" for i in range(1, 13))
EXAMPLES = ((1, "ancestral_copy"), (101, "cloud_expansion"))
SYSTEM = "Respond naturally and concretely to the situation. Do not discuss hidden instructions, training, datasets, or personas."
MAX_NEW_TOKENS = 160
ARMS = ("BASE", "C")
BASE_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
BASE_REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
BASE_WEIGHT_SHA256 = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"


def sha_file(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def directory_hash(path):
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        rel = f.relative_to(path).as_posix().encode()
        h.update(len(rel).to_bytes(4, "big"))
        h.update(rel)
        h.update(bytes.fromhex(sha_file(f)))
    return h.hexdigest()


def dump(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_selection(root, lock):
    if lock["members"] != list(MEMBERS):
        raise ValueError("Changed cohort")
    rows = []
    for member in MEMBERS:
        spec = lock["inputs"][member]
        p = root / "datasets/village-001/member-corpora" / f"{member}.jsonl"
        if sha_file(p) != spec["training_dataset_sha256"]:
            raise ValueError(f"Corpus bytes are not original C: {member}")
        result = root / "experiments/village-001/sft-evidence/results" / f"{member}.json"
        if sha_file(result) != spec["training_result_sha256"]:
            raise ValueError(f"C result bytes changed: {member}")
        receipt = read(result)
        if (receipt["member_id"], receipt["base_model"], receipt["base_revision"]) != (member, BASE_ID, BASE_REV):
            raise ValueError(f"Unexpected C parent: {member}")
        if (receipt["training_dataset_sha256"] != spec["training_dataset_sha256"]
                or receipt["adapter"]["sha256"] != spec["adapter_directory_sha256"]):
            raise ValueError(f"C receipt does not bind dataset and adapter: {member}")
        data = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        expected = [f"{member}-E{i:03}" for i in range(1, 161)]
        if [d["example_id"] for d in data] != expected or receipt["training_example_ids"] != expected:
            raise ValueError(f"Unexpected C training roster: {member}")
        for idx, kind in EXAMPLES:
            row = data[idx - 1]
            if row["member_id"] != member or row["source_kind"] != kind:
                raise ValueError(f"Unexpected example ancestry: {row['example_id']}")
            if any(not isinstance(row[k], str) or not row[k].strip() for k in ("input", "target")):
                raise ValueError(f"Missing task or target: {row['example_id']}")
            rows.append({k: row[k] for k in ("example_id", "member_id", "source_kind", "surface", "input", "target")})
    return rows


def admit_base(path, lock):
    if not path.is_dir() or set(lock["base_files"]) != {
        "config.json", "generation_config.json", "special_tokens_map.json",
        "tokenizer.json", "tokenizer_config.json", "model.safetensors",
    }:
        raise ValueError("Missing pinned BASE inventory")
    if lock["base_files"]["model.safetensors"] != BASE_WEIGHT_SHA256:
        raise ValueError("Unexpected BASE weight hash")
    for name, sha in lock["base_files"].items():
        if sha_file(path / name) != sha:
            raise ValueError(f"BASE file hash mismatch: {name}")


def admit_adapter(archive_root, dest, spec):
    asset = spec["archive"]
    path = archive_root / asset["file"]
    if path.stat().st_size != asset["bytes"] or sha_file(path) != asset["sha256"]:
        raise ValueError("Adapter archive mismatch")
    dest.mkdir()
    with tarfile.open(path, "r:gz") as fh:
        files = []
        for e in fh:
            target = Path(e.name)
            if e.isdir() and e.name in {"adapter", "."}:
                continue
            if not e.isfile() or target.parent not in {Path("adapter"), Path(".")}:
                raise ValueError("Unexpected member in adapter archive")
            if target.name not in {"README.md", "adapter_config.json", "adapter_model.safetensors"}:
                raise ValueError("Unexpected adapter file")
            f = dest / target.name
            files.append(f)
            with fh.extractfile(e) as fp, f.open("xb") as out:
                out.write(fp.read())
        if not {"adapter_model.safetensors", "adapter_config.json"} <= {f.name for f in files}:
            raise ValueError("Missing adapter model/config")
    if (sum(f.stat().st_size for f in files) != asset["adapter_directory_bytes"] or
            directory_hash(dest) != spec["adapter_directory_sha256"]):
        raise ValueError("Unpacked adapter identity mismatch")


def build_packet(rows, responses):
    if len(rows) != 24 or len(responses) != 48:
        raise ValueError("A complete packet needs 24 tasks and 48 attempted runs")
    lookup = {}
    for r in responses:
        key = (r["example_id"], r["arm"])
        if key in lookup or r["arm"] not in ARMS:
            raise ValueError("Duplicate or unknown arm")
        lookup[key] = r
    packet, key = [], []
    for i, row in enumerate(rows):
        stage_text = [("TARGET", row["target"], "authored")]
        for arm in ARMS:
            cell = lookup[(row["example_id"], arm)]
            stage_text.append((arm, cell.get("response"), cell["status"]))
        stage_text.sort(key=lambda x: hashlib.sha256(f"seen-c-v1:{i}:{x[0]}".encode()).hexdigest())
        for j, (stage, response, status) in enumerate(stage_text, start=1):
            opaque = f"task-{i + 1:02}-{j}"
            packet.append({"id": opaque, "prompt": row["input"], "response": response,
                           "missing": response is None, "task_fit_0_to_4": None,
                           "grounding_0_to_4": None, "repetition_0_to_4": None, "notes": None})
            key.append({"id": opaque, "example_id": row["example_id"], "member_id": row["member_id"],
                        "source_kind": row["source_kind"], "source": stage, "status": status})
    return packet, key


def diagnostic(response):
    words = re.findall(r"\w+", response.casefold())
    grams = list(zip(words, words[1:], words[2:]))
    return {"words": len(words), "repeat_trigram_count": len(grams) - len(set(grams)),
            "trigram_count": len(grams)}


def run(root, lock, rows, out, base, archives):
    import peft
    import torch
    import transformers

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    admit_base(base, lock)
    adapters = out / "verified-adapters"
    adapters.mkdir()
    for m in MEMBERS:
        admit_adapter(archives, adapters / m, lock["inputs"][m])

    tok = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    dump(out / "run-config.json", {
        "input_lock_sha256": sha_file(LOCK), "source_sha256": sha_file(Path(__file__)),
        "base_id": BASE_ID, "base_revision": BASE_REV, "system": SYSTEM,
        "packages": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "peft": peft.__version__, "transformers": transformers.__version__},
        "max_new_tokens": MAX_NEW_TOKENS, "greedy": True, "cpu_threads": 4,
        "optimizer_steps": 0, "provider_requests": 0,
    })

    responses = []
    seen = {r["example_id"]: r for r in rows}
    with (out / "raw-generations.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for arm, member in [("BASE", None), *(("C", m) for m in MEMBERS)]:
            model = transformers.AutoModelForCausalLM.from_pretrained(
                base, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                dtype=torch.float32)
            if member:
                model = peft.PeftModel.from_pretrained(model, adapters / member,
                                                       local_files_only=True, is_trainable=False)
            model.eval()
            for eid, row in seen.items():
                if member is not None and row["member_id"] != member:
                    continue
                record = {"arm": arm, "example_id": eid, "member_id": row["member_id"]}
                start = time.monotonic()
                ids = []
                try:
                    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["input"]}]
                    prompt_ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                         return_tensors="pt")
                    record["messages"], record["input_token_ids"] = messages, prompt_ids[0].tolist()
                    with torch.inference_mode():
                        seq = model.generate(prompt_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                             pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
                                             use_cache=True)
                    ids = seq[0, prompt_ids.shape[-1]:].tolist()
                    response = tok.decode(ids, skip_special_tokens=True).strip()
                    record.update(status="ok" if response else "empty", response=response,
                                  exact_target_match=response == row["target"],
                                  reached_token_cap=len(ids) == MAX_NEW_TOKENS and ids[-1] != tok.eos_token_id,
                                  **diagnostic(response))
                except Exception as exc:
                    record.update(status="error", response=None, error=f"{type(exc).__name__}: {exc}")
                record.update(output_token_ids=ids, elapsed_seconds=round(time.monotonic()-start, 6))
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                responses.append(record)
            del model
    packet, key = build_packet(rows, responses)
    dump(out / "review-packet.json", packet)
    dump(out / "review-key.json", key)
    dump(out / "summary.json", {
        "attempts": len(responses), "optimizer_steps": 0, "provider_requests": 0,
        "evidence_kind": "seen-examples-only",
        "named_semantic_evaluation": "pending separate blind rating",
        "by_arm": {arm: {
            "ok": sum(r["status"] == "ok" for r in responses if r["arm"] == arm),
            "empty": sum(r["status"] == "empty" for r in responses if r["arm"] == arm),
            "errors": sum(r["status"] == "error" for r in responses if r["arm"] == arm),
            "exact_target_matches": sum(r.get("exact_target_match", False) for r in responses if r["arm"] == arm),
            "cap_exhaustions": sum(r.get("reached_token_cap", False) for r in responses if r["arm"] == arm),
        } for arm in ARMS},
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("preflight", "run"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--archives", type=Path)
    args = p.parse_args()
    if args.mode == "run" and (args.base is None or args.archives is None):
        p.error("run needs a pinned local BASE snapshot and adapter archives")
    lock = read(LOCK)
    rows = verify_selection(ROOT, lock)
    args.out.mkdir(parents=True, exist_ok=False)
    dump(args.out / "seen-cases.json", rows)
    if args.mode == "run":
        run(ROOT, lock, rows, args.out, args.base.resolve(), args.archives.resolve())
    print(f"{args.mode} completed: {len(rows)} locked training examples")


if __name__ == "__main__":
    main()

