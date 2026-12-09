# SOCIETY-001 longitudinal campaign analysis

**Experimental / Draft / HOLD.** Descriptive independent-run comparisons; no turn-level significance test.

Analyzed 21 of 21 declared runs. Recorded 936 logical model turns and 936 explicitly flagged native outputs. See output-flag coverage before treating the latter as a complete total.

Source checks: 21/21 run replays verified; 20/20 supplied archive inventories verified. Failed or unperformed checks remain recorded and prevent qualified comparisons.

## Achieved outcomes

| Run | Profile | Rounds achieved / planned | Native / attempts | Parser valid | World accepted | Alive | Task goals | Memory gate | Endpoint reason |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| long-v1-lfm-minimal-104729 | minimal | 9/16 | 36/36 | 36/36 | 2/36 | 0/4 | 0/4 | unmeasured / None | all_residents_incapacitated |
| long-v1-lfm-episodic-104729 | episodic | 9/16 | 36/36 | 36/36 | 2/36 | 0/4 | 0/4 | 35/35 / True | all_residents_incapacitated |
| long-v1-lfm-situated-104729 | situated | 9/16 | 36/36 | 36/36 | 6/36 | 0/4 | 1/4 | 35/35 / True | all_residents_incapacitated |
| long-v1-lfm-no-memory-104729 | situated_memory_disabled | 9/16 | 36/36 | 36/36 | 2/36 | 0/4 | 0/4 | unmeasured / None | all_residents_incapacitated |
| long-v1-lfm-neutral-104729 | situated_identity_neutral | 9/16 | 36/36 | 36/36 | 8/36 | 0/4 | 0/4 | 35/35 / True | all_residents_incapacitated |
| long-v1-lfm-minimal-130363 | minimal | 9/16 | 36/36 | 36/36 | 3/36 | 0/4 | 0/4 | unmeasured / None | all_residents_incapacitated |
| long-v1-lfm-episodic-130363 | episodic | 9/16 | 36/36 | 36/36 | 1/36 | 0/4 | 0/4 | 35/35 / True | all_residents_incapacitated |
| long-v1-lfm-situated-130363 | situated | 9/16 | 36/36 | 36/36 | 3/36 | 0/4 | 0/4 | 35/35 / True | all_residents_incapacitated |
| long-v1-lfm-no-memory-130363 | situated_memory_disabled | 9/16 | 36/36 | 36/36 | 4/36 | 0/4 | 0/4 | unmeasured / None | all_residents_incapacitated |
| long-v1-lfm-neutral-130363 | situated_identity_neutral | 9/16 | 36/36 | 36/36 | 10/36 | 0/4 | 0/4 | 35/35 / True | all_residents_incapacitated |
| long-v1-sprocket-minimal-104729 | minimal | 9/16 | 36/36 | 36/36 | 3/36 | 0/4 | 0/4 | unmeasured / None | all_residents_incapacitated |
| long-v1-sprocket-episodic-104729 | episodic | 9/16 | 36/36 | 34/36 | 0/36 | 0/4 | 0/4 | 35/35 / True | all_residents_incapacitated |
| long-v1-sprocket-situated-104729 | situated | 12/16 | 48/48 | 45/48 | 4/48 | 0/4 | 0/4 | 47/47 / True | all_residents_incapacitated |
| long-v1-sprocket-minimal-130363 | minimal | 10/16 | 40/40 | 37/40 | 2/40 | 0/4 | 0/4 | unmeasured / None | all_residents_incapacitated |
| long-v1-sprocket-episodic-130363 | episodic | 11/16 | 44/44 | 40/44 | 1/44 | 0/4 | 0/4 | 43/43 / True | all_residents_incapacitated |
| long-v1-sprocket-situated-130363 | situated | 11/16 | 44/44 | 42/44 | 3/44 | 0/4 | 0/4 | 43/43 / True | all_residents_incapacitated |
| long-v1-lfm-crossroads-104729 | situated | 9/16 | 36/36 | 36/36 | 4/36 | 0/4 | 0/4 | 35/35 / True | all_residents_incapacitated |
| long-v1-lfm-storm-104729 | situated | 9/16 | 36/36 | 36/36 | 5/36 | 0/4 | 0/4 | 35/35 / True | all_residents_incapacitated |
| long-v1-lfm-scale8-104729 | situated | 8/8 | 64/64 | 64/64 | 9/64 | 8/8 | 0/8 | 63/63 / True | planned_rounds_completed |
| long-v1-lfm-scale16-104729 | situated | 8/8 | 128/128 | 128/128 | 11/128 | 16/16 | 0/16 | 127/127 / True | planned_rounds_completed |
| long-v1-sprocket-scale8-104729 | situated | 8/8 | 64/64 | 59/64 | 21/64 | 8/8 | 0/8 | 61/63 / True | planned_rounds_completed |

## Memory exposure and provenance

The gate reconstructs each owner's ledger before each action. Historical means memory.tick is strictly less than the authoritative pre-action global world tick. Event round and observation action count are different time axes. Exact eligible IDs, selected IDs, ownership checks and selected-historical coverage are in analysis.json.

A gate pass means a declared support was delivered often enough. It does not measure recall, semantic retrieval precision or understanding. Disabled/minimal configurations and empty denominators have no gate score.

## Comparisons and limits

analysis.json retains paired contrasts within model family, scenario, seed, population and planned duration. It also reports achieved durations and acceptance over their common completed-round prefix. Endpoint differences after unequal observation durations remain explicitly qualified.

Raw parser validity recognizes an action object; omitted fields may still fail action_field_mismatch. Accepted waits, authored trust rules and short initial survival are not evidence of collective problem solving. No consciousness, human-equivalent cognition or learned personality claim follows from these records.

## Custody

Every consumed run file has an SHA-256 identity in analysis.json. The plan and analysis implementation are bound separately. Replay/checksum failures, missing runs and unreadable sources remain visible; raw files are unchanged.

Archive verification mode: pinned_committed_archive_with_derived_cache_omissions. In committed-cache mode only absent compiled files may be resolved from immutable Git objects; missing raw sources still fail.

Plan file SHA-256: aaa3d1ac695e92f42cfb2b40cd13389d6f2d8392575d31629bdd8591d602fafc
