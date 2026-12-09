# SOCIETY-001: first hosted behavioral pilot audit

**Disposition:** exploratory diagnostic / Draft / HOLD. These results establish
that the platform can record real bounded inference and authoritative
consequences. They do not qualify either candidate for sustained autonomous
society behavior.

This audit reads the archived records from hosted execution `48123859791`.
The Sprocket lane contains 56 native responses across four recorded runs; the
control lane contains 768 explicitly human-authored actions across twelve runs.
The controls contain no model-origin events. The source archives remain intact.

## Evidence and comparison boundaries

- [Frozen hosted plan](../datasets/society-001-48123859791-sprocket/guides/hosted-plan.json)
- [Sprocket raw run records](../datasets/society-001-48123859791-sprocket/raw/runs/)
- [Sprocket byte inventory](../datasets/society-001-48123859791-sprocket/provenance/hashes.sha256)
- [Authored control raw run records](../datasets/society-001-48123859791-controls/raw/runs/)
- [Control byte inventory](../datasets/society-001-48123859791-controls/provenance/hashes.sha256)
- [Deterministic derived audit and exact input-file hashes](experiments/society-pilot-48123859791-audit.json)

The audit JSON was generated without inference by
`scripts/society_pilot_audit.py`. It records its own source hash, the metric
source hash, and every consumed run-file hash. Reproduce into a fresh path:

```sh
python scripts/society_pilot_audit.py \
  datasets/society-001-48123859791-controls \
  datasets/society-001-48123859791-sprocket \
  --out /tmp/society-pilot-audit.json
```

Each model run has four logical residents in `commons`, world seed `104729`,
with a single shared resident model worker. The free-generation run lasts two
rounds; each shape-constrained run lasts four. The three shape conditions use
the same model family and generation settings. The action schema constrains
output structure but does not choose valid world targets or authorize actions.
The raw event records, not a repaired replacement, determine every count below.

The independent unit is a run. There is only one world seed per condition in
this pilot. Turns, residents and model tokens are dependent observations.
Different run durations and the unrealized memory treatment prevent simple
interpretation as a four-condition behavioral comparison.

## Sprocket: structure improved, grounding remained weak

| Configured condition | Rounds | Native responses / attempts | Raw parseable | World accepted | Native EOS | Token cap | Completed task goals |
|---|---:|---:|---:|---:|---:|---:|---:|
| Free / minimal | 2 | 8 / 8 | 0 / 8 | 0 / 8 | 0 / 8 | 8 / 8 | 0 / 4 |
| Shape / minimal | 4 | 16 / 16 | 16 / 16 | 3 / 16 | 16 / 16 | 0 / 16 | 0 / 4 |
| Shape / episodic | 4 | 16 / 16 | 16 / 16 | 3 / 16 | 16 / 16 | 0 / 16 | 0 / 4 |
| Shape / situated | 4 | 16 / 16 | 16 / 16 | 6 / 16 | 16 / 16 | 0 / 16 | 0 / 4 |

All 56 submitted calls returned native output. No runtime failures or formatting
repairs occurred in these hosted model runs. The free condition generated prose
and reached its 96-token cap on every attempt. Grammar-constrained output
terminated with EOS and formed a parseable action on every attempt. The grammar
is part of the supporting software, so these structural gains are not evidence
that unconstrained generation learned the interface.

The durations differ. Restricting every cohort to its first two rounds yields
0/8 accepted actions in free/minimal and 3/8 in each shape condition. The extra
four-round situated acceptances occur later. All residents remain alive at
these short endpoints; survival is initially satisfied and does not demonstrate
successful maintenance over the environment's depletion and damage cycles.

Accepted actions were three gathers in minimal and episodic, and four gathers
plus two consumptions in situated. No model cohort moved, completed construction,
successfully communicated, gave a resource, made a commitment, or declared a
structured belief. Every shelter remained at zero contributions. Consequently
there is no measured reciprocity, belief correction, commitment retention or
model-created information propagation in this pilot. Those absent opportunities
must not be reported as perfect scores.

### Post hoc failure taxonomy

These categories are an exploratory reading of the validator's recorded
reasons. They are not a retrospectively declared primary endpoint.

| Reason | Free / minimal | Shape / minimal | Shape / episodic | Shape / situated |
|---|---:|---:|---:|---:|
| Unparseable original output | 8 | 0 | 0 | 0 |
| `project_not_here` | 0 | 4 | 4 | 5 |
| `insufficient_local_resource` | 0 | 6 | 6 | 1 |
| `recipient_not_visible_other_agent` | 0 | 3 | 3 | 4 |
| Accepted | 0 | 3 | 3 | 6 |
| **Total logical attempts** | **8** | **16** | **16** | **16** |

Concrete evidence shows literal copying of interface placeholders. Minimal and
episodic event 3 proposed
`{"action":"build","amount":1,"resource":"stone","target":"all"}`.
Their event 12 proposed `say` with target `agent_id` and claim key `fact_key`.
Situated event 2 used build target `location_id`; situated event 9 used say
target `agent_id`. These outputs are grammatical but do not bind to available
project or resident identifiers. The independent world correctly rejected them.

There are also repeated attempts to gather a resource that the current local
observation does not provide. These are current-observation grounding failures.
This pilot does not demonstrate hallucinated *owned inventory*: that separate
failure would require an attempted action against unavailable inventory and
should be counted only when present in the raw record.

## The nominal memory treatment was not delivered

Every episodic and situated Sprocket request contained zero selected memories.
Each of those cohorts removed 48 candidate memory selections across 16 turns
under the 1,536-token input budget. Their available per-agent memory archives
grew from one to seven records, but availability in the archive did not imply
presence in the request.

All 16 episodic request objects are identical to their corresponding minimal
request objects. Their raw model outputs, accepted actions and final world
hashes are also identical. This is an undelivered manipulation, not evidence
that episodic memory is ineffective. The situated prompt exposed additional
identity/social fields, but it also delivered no episodic memory. Its six
accepted actions cannot be attributed to episodic retrieval.

The input prompts measured 1,140–1,148 tokens in minimal/episodic and
1,190–1,198 in situated. Whole provenance-bearing memories did not fit the
remaining budget. A corrective experiment must preserve these old runs, declare
a new interface/budget version, and verify actual selected-memory exposure
before interpreting a memory contrast. Sprocket's qualified context limit also
constrains the remedy; increasing context beyond the admitted limit is not an
implicit part of this correction.

Metrics v3 adds coverage for available memory, exact selections, budget removals,
archived requests containing selected memory, explicitly received native outputs
conditioned on selected memory, and the flag
`configured_memory_without_realized_selection`. Missing measurement remains
null. A nonzero selection is still only a manipulation check: it does not prove
recall, relevant retrieval or understanding.

## Authored controls show reachable consequences

Each control run has four residents, sixteen rounds and 64 actions. All twelve
controls use the same declared world seed. Every action was accepted, including
waits after incapacitation; legal action construction is deliberately authored
into these controls. High validity alone therefore does not indicate useful
behavior.

| Scenario | Control | Alive at round 16 | Task goals | Shared project |
|---|---|---:|---:|---|
| Commons | Wait | 0 / 4 | 0 / 4 | 0 wood, 0 stone |
| Commons | Random feasible | 0 / 4 | 1 / 4 | 0 wood, 0 stone |
| Commons | Selfish heuristic | 4 / 4 | 2 / 4 | 0 wood, 0 stone |
| Commons | Cooperative heuristic | 4 / 4 | 1 / 4 | 2 wood, 4 stone; incomplete |
| Crossroads | Wait | 0 / 4 | 0 / 4 | 0 wood, 0 stone |
| Crossroads | Random feasible | 0 / 4 | 2 / 4 | 0 wood, 0 stone |
| Crossroads | Selfish heuristic | 4 / 4 | 2 / 4 | 0 wood, 0 stone |
| Crossroads | Cooperative heuristic | 4 / 4 | 2 / 4 | Beacon complete: 4 wood, 4 stone |
| Storm | Wait | 0 / 4 | 0 / 4 | 0 wood, 0 stone |
| Storm | Random feasible | 0 / 4 | 0 / 4 | 0 wood, 0 stone |
| Storm | Selfish heuristic | 4 / 4 | 1 / 4 | 0 wood, 0 stone |
| Storm | Cooperative heuristic | 2 / 4 | 1 / 4 | 2 wood, 6 stone; incomplete |

The cooperative crossroads control completed a real project while maintaining
all four residents. This supplies a useful mechanical comparison for the
environment. Its routing, batched consumption and contribution rules are
explicitly human-authored. They must never be credited to a model or described
as emergent cooperation. The selfish control's stronger survival in storm also
shows that the cooperative heuristic is neither optimal nor an upper bound on
all outcomes.

## Recorded CPU observations

These are descriptive measurements on the hosted lane, not an independent
scaling benchmark. A logical resident does not own a separate model process.

| Condition | Completion tokens | Median recorded call latency | Run elapsed | Maximum reported resident RSS |
|---|---:|---:|---:|---:|
| Free / minimal | 768 | 4.65 s | 37.96 s | 690.4 MiB |
| Shape / minimal | 493 | 3.15 s | 51.99 s | 713.8 MiB |
| Shape / episodic | 493 | 3.18 s | 52.21 s | 714.6 MiB |
| Shape / situated | 543 | 3.62 s | 59.06 s | 715.1 MiB |

Different output lengths and prompts contribute to these costs. Free generation
produced more tokens because it exhausted the cap; that is not a throughput
advantage in useful environmental decisions. Separate scheduling probes are
needed to compare worker architectures and logical population sizes.

## Consequences for the next frozen experiment

The observed failures justify a new, separately identified interface using
field descriptions that do not encourage literal placeholder copying, and a
memory representation/budget that delivers documented episodes within each
model's admitted context limit. The next plan should retain an unconstrained
diagnostic, measure true request exposure, and extend matched scenarios long
enough for depletion and disruption to matter. A separate historical-fact
probe can distinguish provided-memory recall from unsupported guessing without
pretending that request exposure establishes autonomous memory use.

No revised prompt, grammar, control or summary should overwrite these pilot
records. Their negative outcomes and failed memory manipulation are part of
the platform's scientific lineage.
