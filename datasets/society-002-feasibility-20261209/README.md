# SOCIETY-002 relay feasibility and retained negative controls

**Experimental research / Draft / HOLD. Zero model responses.**

This append-only archive contains six complete 24-round, four-resident control histories.
The controls are openly authored scenario-specific schedules. They establish mechanical
reachability and the causal effects of maintenance, not autonomous competence.

The original three scenarios and historical model failures remain separate and unchanged.
The relay schedule was developed in public software tests before these archive runs; this
is exploratory feasibility validation, not a blind or confirmatory model population.

| Control | Seed | Accepted / attempted | Alive / 4 | Health / 24 | Delayed deliveries | Surge prevented |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| relay_witness | 104729 | 96 / 96 | 4 / 4 | 15 / 24 | 2 | True |
| relay_witness | 130363 | 96 / 96 | 4 / 4 | 15 / 24 | 2 | True |
| relay_witness_v0 | 104729 | 94 / 96 | 2 / 4 | 6 / 24 | 2 | True |
| relay_witness_v0 | 130363 | 94 / 96 | 2 / 4 | 6 / 24 | 2 | True |
| relay_no_repair | 104729 | 63 / 96 | 0 / 4 | 0 / 24 | 0 | False |
| relay_no_repair | 130363 | 63 / 96 | 0 / 4 | 0 / 24 | 0 | False |

The v0 condition reexecutes the unsuccessful first physical schedule with the current
witness message wording. It retains late-consumption failure rather than redefining
construction completion as societal success. The no-repair condition changes exactly two
repair actions to waits and retains every subsequent failed road or resource proposal.

The successful witness uses four new material units after wear, fulfills one real promise,
and survives with incomplete health recovery. It does not achieve every private objective.

## Exact records and reproduction

Each raw run contains exact control prompt projections, output action text, source kind,
parse/validation receipts, state transitions, owned memories, request journals, chained
records and a replay-checked checkpoint. They are not model-generated transcripts.
The exact Python/configuration source is included under the source snapshot recorded in
provenance/source-artifacts.json and bound by each run header's file hashes.

```sh
python -m society campaign --plan experiments/society-002/relay-feasibility-plan.json --out fresh-relay-feasibility
python -m society audit-archive datasets/society-002-feasibility-20261209
```

See docs/SOCIETY_002_ENVIRONMENTS.md for rules, original replay preservation, message
exposure limits, physical losses and interpretation. Failed cases remain in every table.
