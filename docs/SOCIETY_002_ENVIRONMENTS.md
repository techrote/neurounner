# SOCIETY-002: persistent environments and mechanical qualification

Disposition: **Experimental research / Draft / HOLD**.

The original `commons`, `crossroads` and `storm` experiments remain the primary
comparison populations. Their configuration bytes, costs, survival rules,
objectives, initial resources and published histories have not been replaced.
The additional `relay_v1` environment is a separately identified public
development scenario. Its purpose is to make maintenance, communication delay
and recovery after a failed route observable in a small world.

## Preservation and the reason for the successor

The current SOCIETY-001 source already contains substantial genuine negative
evidence. Twenty-one longitudinal societies generated 936 model decisions;
the report is `SOCIETY_LONGITUDINAL_RESULTS.md`. Those results do not become
successful when a different environment or interface is introduced.

The original world already implements inventory conservation, scarcity,
movement, construction, personal objectives, local communication, commitments,
trust, private memory and independent environmental disruption. Two narrowly
bounded mechanisms were missing: a completed project could never require
maintenance, and an extended broadcast was delivered instantaneously.

The successor adds opt-in `mechanics_version: 3`. The original configurations
retain their previous behavior, including their old observation and memory
formats. The new tests pin the three original configuration hashes and a
three-round v2 transition/state sequence captured at `b33a4884`; the existing
v1 golden replay is also retained. No old history is regenerated in place.

## Public scenario and resource requirements

`relay_v1` contains four locations and one shared project. Four residents begin
at relay, relay, orchard and spring. Their descriptive roles and existing
non-survival objectives still rotate with the seed. Needs, consumption effects,
health limits, inventory capacity, transfer limit and initial private food/water
are identical to the original interface-v2 rules.

| Location | Initial communal supplies | Connections |
| --- | --- | --- |
| Relay | 4 food, 4 water, 2 wood, 2 stone | Orchard, spring, workshop |
| Orchard | 12 food, 4 wood; food regrows by 2 per round | Relay, workshop |
| Spring | 18 water, 4 stone; water regrows by 3 per round | Relay, workshop |
| Workshop | 6 wood, 6 stone | Relay, orchard, spring |

Resources and project requirements retain the existing scaling rule:
`ceil(population / 4)`. The authored feasibility schedule is registered only for
four residents and 24 rounds. No model weights are needed to run it. The actual
model evaluation uses the same pinned local resident adapters and their
separately documented resource requirements.

The floodgate/signal station at relay initially requires four wood and four
stone. At round eight, independent wear removes up to two contributed wood and
two contributed stone. The loss is capped by material actually present. It
does not create material in anybody's inventory. The project's completion flag
becomes false and its broadcast capability stops until ordinary `build` actions
restore the missing material. Cumulative contributions remain a history of
effort; current installed material and damage receipts describe physical state.

At round twelve, an incomplete floodgate allows a surge to spoil food at relay
and close the direct relay–orchard road. Completion prevents that disruption.
The road reopens at round eighteen. The workshop route remains available, but
agents only learn its connections through their permitted local observations
or their own selected historical records. A fixed public forecast announces
the timing and consequences. It is an authored initial condition, not hidden
global knowledge acquired by a resident.

The canonical JSON SHA-256 of this scenario is
`39a8419e23ab183e517b883cf1d3b01f9f1cc522fb9e96211782dbebf5ba7209`.

## Communication, uncertainty and interruption

Ordinary local statements remain immediate. When a complete signal station
supports a broadcast from relay, local recipients receive it immediately while
remote recipients receive the same text one environment round later.
Dispatch does not count as remote delivery. A statement remains unverified
testimony; delivery does not make its content true or current.

The authoritative observer record retains dispatched time, actual recipients,
pending recipients and each recipient's delivery round. The resident view
omits pending recipients, global delivery maps and other recipient identities.
A resident sees a message only after its own delivery, and the transient
message window begins then. Its personal testimony memory survives the
message window. Pending transmission also survives a checkpoint interruption
without early exposure or duplicate delivery.

The new effect records are explicit:

| Effect | Meaning |
| --- | --- |
| `project_damage` | Project ID, actual material removed, previous and resulting completion state, and local location. |
| `communication` | Dispatch and recipients actually served immediately. |
| `communication_queued` | Observer-only pending recipients and their scheduled delivery round. |
| `communication_delivered` | Later recipients actually served, source, original dispatch round, delivery round and unchanged optional claim. |

Project wear is remembered only by residents at its location. Remote residents
do not receive an automatic world-state update. The public forecast says what
can happen; it does not reveal whether somebody completed repairs elsewhere.

## Authored feasibility controls and retained negative results

The [separate feasibility plan](../experiments/society-002/relay-feasibility-plan.json)
defines both original seeds, `104729` and `130363`, and a fixed 24-round,
96-attempt horizon for each of three controls. The schedule was developed and
tested before this archival registration; it is therefore an exploratory
reachability witness, not a blind confirmatory experiment. It was declared
before successor model evaluation.

| Authored control | Accepted / attempted per seed | Alive at round 24 | Total endpoint health / 24 | Physical result |
| --- | ---: | ---: | ---: | --- |
| `relay_witness` | 96 / 96 | 4 / 4 | 15 / 24 | Build, damage, repair, surge prevention, one fulfilled promise, one local delivery and two delayed remote deliveries. |
| `relay_witness_v0` | 94 / 96 | 2 / 4 | 6 / 24 | First exploratory schedule repairs the project but consumes food too late. Its two incapacitated action rejections remain evidence. |
| `relay_no_repair` | 63 / 96 | 0 / 4 | 0 / 24 | The same corrected schedule replaces only its two repairs with explicit waits. The surge closes the road; subsequent failed plans are retained. |

The controls use an openly authored scenario-specific schedule. They do not
receive live full-world state, but the schedule itself contains scenario
knowledge. They must not be described as adaptive intelligence, spontaneous
cooperation or an action-space-matched random baseline. The original wait,
random, selfish and cooperative policies remain separate controls.

The successful witness does not maintain full health or satisfy every private
goal. The failed witness shows why project completion alone is insufficient.
The no-repair intervention establishes that maintenance has a physical
consequence under a fixed action schedule; it does not prove that repair is the
only possible survival strategy. A separate authority test demonstrates a
surviving resident's recovery after a rejected direct-road plan by observing
and using the workshop route. It does not silently insert that recovery into
the no-repair history.

Complete control histories, plans, source identities, personal memories,
checkpoints, negative records and hash inventory are archived separately under
`datasets/society-002-feasibility-20261209`. They contain **zero model responses**.
Real model results belong to their own preregistered campaign and cannot inherit
these control outcomes.

## Reproduction and verification

From the exact source identified by an archive run header:

```sh
python -m society campaign --plan experiments/society-002/relay-feasibility-plan.json --out relay-feasibility-runs
python -m society run --run-id relay-owner-control --scenario relay_v1 --control relay_witness --seed 104729 --population 4 --rounds 24 --out relay-owner-control
python -m society audit-archive datasets/society-002-feasibility-20261209
python -m unittest discover -s tests -p 'test_society_successor_world.py' -v
```

The tests cover original replay preservation; exact needs/resource accounting;
physical wear and repair; local-only change observations; no early testimony;
pending-message checkpoint restoration; message visibility relative to delivery;
personal-memory continuation; the original failed schedule; the matched
no-repair intervention; and the observable alternative route after rejection.
Every action still passes the independent authoritative validator. No action
schema or model response is completed on the model's behalf.
