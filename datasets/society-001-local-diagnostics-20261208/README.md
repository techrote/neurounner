# society-001-local-diagnostics-20261208

Experimental research / Draft / HOLD.

This archive retains exact society prompts, raw responses (including failures), native request/response bodies,
model/runtime identities, seeds, contextual memory selections, validated actions and deterministic world transitions.
Scripted controls are explicitly human-authored and are never included in model-response counts.

Raw files are append-only. Summaries and metrics are derived. Missing or failed integrity checks remain recorded;
a file inventory verifies bytes, while run replay separately verifies transitions.

| Run | Source | Scenario | Profile | Residents | Status | Model responses |
|---|---|---|---|---:|---|---:|
| control-json-roundtrip-negative | scripted_control | storm | situated | 4 | complete | 0 |
| control-vertical-smoke | scripted_control | commons | situated | 4 | complete | 0 |
| feasibility-v3-commons-s17-p4-r24 | scripted_control | commons | situated | 4 | complete | 0 |
| feasibility-v3-commons-s31-p4-r24 | scripted_control | commons | situated | 4 | complete | 0 |
| feasibility-v3-crossroads-s17-p4-r24 | scripted_control | crossroads | situated | 4 | complete | 0 |
| feasibility-v3-crossroads-s31-p4-r24 | scripted_control | crossroads | situated | 4 | complete | 0 |
| feasibility-v3-storm-s17-p4-r24 | scripted_control | storm | situated | 4 | complete | 0 |
| feasibility-v3-storm-s31-p4-r24 | scripted_control | storm | situated | 4 | complete | 0 |
| pilot2-lfm-free-minimal-s104729 | model | commons | minimal | 4 | complete | 4 |

## Reproduction

Use the exact source commit and hashes in each run header. Bootstrap the existing pinned CPU models with
scripts/bootstrap.sh, then use python -m society run/campaign. To verify without inference:
python -m society audit-archive DATASET. To view: python -m society observatory RUN_DIR... --out society.html.

Three main cognitive profiles are composite scaffolding comparisons. Memory-disabled and identity-neutral
cohorts are separately identified. Mechanical validity, natural stopping and goal progress are different outcomes.
Resource telemetry describes the recorded host; logical residents do not imply simultaneous model execution.
No population admission, training effectiveness or consciousness inference follows from these records.

## Local diagnostic boundaries

This dataset includes 12 actual native diagnostic replies in addition to the society-response count above. They comprise one LFM startup smoke, nine fixed-view thread/cache calls, and two shape-only grammar calls. The interrupted initial benchmark returned no native replies. The initial local society attempted eight turns but received four native responses; runtime disconnections remain explicit. Tokenizer-only probes and world/checkpoint benchmarks generated no model decisions.

Six additional 24-round cooperative-policy histories are human-authored reference controls. Their budgets use characters and are not native-token-matched model ablations. The original interface-v1 JSON round-trip negative witness is deliberately unqualified for replay; no raw bytes were replaced. The repaired reader can replay the error-containing local society.

The recoverable source bundle requires the public baseline ad5075efe10321f70c7ab0f06937924c71b00709. The compact engine archive contains its own inventory, source bundle and lossless compressed checkpoints. Model weights are not archived; exact admitted pins and measured identities are retained.
