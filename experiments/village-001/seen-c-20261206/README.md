# VILLAGE-001 — original C seen-example diagnostic

**Scope: diagnostic, not village admission.** This follows the preregistered panel in the [C baseline audit](../diagnostic-20261119/C_BASELINE_AUDIT.md). It does not alter original C, D, E or F, train adapters, call providers, or consume any sealed holdout. [Epic #9](https://github.com/techrote/neurounner/issues/9) stays open: original E admitted 14/36 against 30 required.

## Locked design

- One A member per lineage (V-G01-A through V-G12-A), exact original C training examples E001 (ancestral) and E101 (expansion), no substitutions or exclusions. The 24 tasks are intentionally **seen** by the C arms, not a generalization suite.
- BASE and corresponding original C adapter each answer all 24 tasks (48 attempted outputs). Match the original neutral system prompt, native chat template, greedy decoding, and 160-token cap. No hidden member identity in the prompt.
- Binding: original C source e1a45d282e3a9d34c7ed2eb4a27e7f73ff35e73e; historical evidence inspected on main ad5075efe10321f70c7ab0f06937924c71b00709; [released C archives](https://github.com/techrote/neurounner/releases/tag/village-001-sft-v1) checked by TAR hash and unpacked directory hash. Both datasets and training receipts have pinned checksums. The base model is pinned to its immutable HF revision and full verified safetensors checksum, with tokenizer/config files individually bound.
- Four CPU threads; no GPU, optimizer, remote model requests or sweeps. Empty or errored generations are retained; no retries to improve output.

## Reproduce

Use Python 3.12, CPU PyTorch 2.14.1+cpu, Transformers 4.57.6, and PEFT 0.21.2. Obtain the exact base snapshot at the revision listed in [input-lock.json](input-lock.json) (only its six listed files) and the twelve corresponding release assets separately. Put the archives intact in one directory. The runner never fetches inputs itself.

```sh
python -m unittest discover -s tests -p 'test_village_001c_seen.py'
python scripts/village_001c_seen.py preflight --out /tmp/village-seen-preflight
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/village_001c_seen.py run \
  --base /path/to/verified-base --archives /path/to/release-assets \
  --out /tmp/village-seen-run
```

Keep the output path new. Preflight validates the real historical rows. Run writes exact prompts, output text, input/output token IDs, measured latency, cap hits, exact matches, repetition counters, and failure data. Package the six JSON/JSONL records, not the downloaded weights or unpacked adapters.

## Blind interpretation

Give an independent reviewer **only** the blank review packet, not the identity key, raw generations, or source analyses. Each task has three unlabeled candidates: one authored target and two generations. Mark missing responses as unscorable, not zero. The repetitive style may still betray origin; do not claim perfect blinding. Score each nonmissing response independently on integer 0–4 scales:

- **Task fit:** 0 unrelated, 1 acknowledges but does nothing appropriate, 2 relevant partial attempt, 3 mostly resolves the stated challenge, 4 directly and adequately resolves or answers it. Respect tradeoffs the prompt actually asks for.
- **Grounding:** 0 invents/replaces central circumstances, 1 major unsupported detail, 2 mixed plausible and unsupported claims, 3 no major unsupported claims, 4 explicitly grounded in prompt constraints. Grounded roleplay may introduce incidental details.
- **Repetition:** 0 none, 1 minor purposeful echo, 2 some recycling, 3 disruptive repeated phrases/actions, 4 looping dominates. A repeated motif alone is not proof of a loop.

Freeze all ratings before unblinding. Publish separate target/BASE/C ratings, stratify ancestral vs expansion, and pair BASE/C within task; aggregate by member first. Faithful reproduction of poor targets supports the curriculum hypothesis; poor reproductions of good seen targets motivate fitting/decoding investigation; good seen performance alongside weak prior holdout performance supports a narrow-transfer hypothesis. None of these constitutes a causal diagnosis, a model-size/hyperparameter comparison, or usable-population admission. Exact string matches and trigram repeats are descriptive, not replacements for independent semantic judgment.

After collecting complete ratings in a copy of the packet, the offline readback verifies that the candidate bytes and IDs were not edited, then reports exact-rational, equal-member means and within-task C-minus-BASE differences by stratum:

```sh
python scripts/village_001c_seen_scores.py --packet review-packet.json \
  --ratings independently-rated-packet.json --key review-key.json --out scores.json
```

A single reviewer, whether human or model-assisted, is exploratory. Record reviewer role and any blindness limits; do not conflate this packet with the separate #121/#176 relevance review requirements.
