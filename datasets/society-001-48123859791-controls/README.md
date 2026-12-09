# society-001-48123859791-controls

Experimental research / Draft / HOLD.

This archive retains exact society prompts, raw responses (including failures), native request/response bodies,
model/runtime identities, seeds, contextual memory selections, validated actions and deterministic world transitions.
Scripted controls are explicitly human-authored and are never included in model-response counts.

Raw files are append-only. Summaries and metrics are derived. Missing or failed integrity checks remain recorded;
a file inventory verifies bytes, while run replay separately verifies transitions.

| Run | Source | Scenario | Profile | Residents | Status | Model responses |
|---|---|---|---|---:|---|---:|
| hosted-control3-commons-cooperative-s104729 | scripted_control | commons | situated | 4 | complete | 0 |
| hosted-control3-commons-random-s104729 | scripted_control | commons | situated | 4 | complete | 0 |
| hosted-control3-commons-selfish-s104729 | scripted_control | commons | situated | 4 | complete | 0 |
| hosted-control3-commons-wait-s104729 | scripted_control | commons | situated | 4 | complete | 0 |
| hosted-control3-crossroads-cooperative-s104729 | scripted_control | crossroads | situated | 4 | complete | 0 |
| hosted-control3-crossroads-random-s104729 | scripted_control | crossroads | situated | 4 | complete | 0 |
| hosted-control3-crossroads-selfish-s104729 | scripted_control | crossroads | situated | 4 | complete | 0 |
| hosted-control3-crossroads-wait-s104729 | scripted_control | crossroads | situated | 4 | complete | 0 |
| hosted-control3-storm-cooperative-s104729 | scripted_control | storm | situated | 4 | complete | 0 |
| hosted-control3-storm-random-s104729 | scripted_control | storm | situated | 4 | complete | 0 |
| hosted-control3-storm-selfish-s104729 | scripted_control | storm | situated | 4 | complete | 0 |
| hosted-control3-storm-wait-s104729 | scripted_control | storm | situated | 4 | complete | 0 |

## Reproduction

Use the exact source commit and hashes in each run header. Bootstrap the existing pinned CPU models with
scripts/bootstrap.sh, then use python -m society run/campaign. To verify without inference:
python -m society audit-archive DATASET. To view: python -m society observatory RUN_DIR... --out society.html.

Three main cognitive profiles are composite scaffolding comparisons. Memory-disabled and identity-neutral
cohorts are separately identified. Mechanical validity, natural stopping and goal progress are different outcomes.
Resource telemetry describes the recorded host; logical residents do not imply simultaneous model execution.
No population admission, training effectiveness or consciousness inference follows from these records.
