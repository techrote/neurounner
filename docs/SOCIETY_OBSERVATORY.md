# Society observatory and behavioural measures

The society observatory is an **offline replay of recorded experiments**. It
never calls a model or changes the simulation. Model actions, deterministic
human-authored controls, and autonomous environment transitions keep distinct
source labels. Disposition remains **Experimental research / Draft / HOLD**.

## Open a recorded society

From the repository root:

```sh
python -m society.observatory datasets/society-001 --out /tmp/society-observatory.html
```

Open the resulting HTML in a desktop browser. A run directory is also accepted
instead of an archive root. The output includes its own data and styles and
needs neither a server nor internet access. The viewer supports:

- initial state and every recorded transition, playback, keyboard arrows and
  filtering by resident, evidence origin or text;
- locations, inventories, needs, projects, commitments and communication;
- original unmodified output, exact request messages, parsed/derived action,
  rejection reason, physical effects and state hashes;
- the **projected** observation actually used by cognition, with the full
  preprojection observation explicitly separated as observer-only material;
- individual histories, relationships, explicitly declared beliefs and final
  episodic memory; final memory is clearly labelled as potentially later than
  the current replay position;
- comparisons across recorded runs, with denominators and missing measures;
- exported replay bundles, event JSON and byte-preserving original UTF-8 files;
- local SHA-256 verification of embedded originals against their inventory.

The export/import bundle is a derived JSON representation. The **Original
bytes** export instead restores a recorded source file, including line endings.
An interrupted run is inspectable; its final state falls back to the latest
recorded snapshot when a final-state file is absent. Malformed records,
duplicate/out-of-order event indices, mismatched run IDs and ambiguous mixed
single/sharded event logs are errors, not silently discarded evidence.

Cryptographic agreement is a byte-custody check. Full deterministic replay uses
the experiment runner's authority verifier; it does not replay inference.

## Metric contract

`society.metrics.compute_metrics(events, initial_state, final_state, metadata)`
returns `society-metrics-v3`. A rate includes `numerator`, `denominator`, and
`value`; the value is `null` when its denominator is zero. No missing observation
is converted to a successful zero-error result.

| Measure | Definition and interpretation |
|---|---|
| Raw validity | Original output parsed as an action without repair. Separate from environmental validity. |
| Parsed action rate | A proposal could be extracted, including explicit formatting repair. |
| Acceptance | Proposal passed the independent world validator; includes separately reported repaired outputs. |
| Accepted unrepaired | Raw-valid, unrepaired proposals that also passed world validation. |
| Repair rate / acceptance | Frequency of formatting repair and acceptance conditional on repair. Original output remains present. |
| Generation attempts | Logical model turns, including retained prompt/adapter failures; recorded model-response and scaffolding-failure counts are separate. |
| Termination | Native EOS, reported stop and token-cap rates stay distinct. A stop does not prove correct decision timing. |
| Throughput | Recorded completion tokens / matched generation wall seconds, including prompt preparation and decoding; logical agent count is not concurrency. |
| RSS | Maximum recorded resident-worker RSS/peak observation. Logical residents do not each own this memory. |
| Context | Measured prompt-token distribution, including per-resident distributions. No character/token substitution is made. |
| Repetition | Consecutive equal proposals or normalized raw model strings, and duplicate within-response trigrams. Repetition can be appropriate. |
| Objective completion | World-owned objectives marked complete, grouped by kind. Task goals exclude survival, which starts satisfied; initial/final task change is separate. |
| Commitments | Fulfilled / closed commitments. Open commitments are censored, not automatically failures or successes. |
| Cooperative acts | Accepted `give` or `build` proposals / accepted actions. This is observable action choice, not inferred altruism. |
| Reciprocity | Gift dyads with transfers in both directions / dyads with any transfer. No opportunity to reciprocate means no denominator. |
| Information delivery / exposure | World-inbox recipients and actual model-request recipients of structured claims are separate. Neither proves understanding or belief adoption. |
| False beliefs | Explicit structured `believe` values compared with observer-only facts. Unassessable propositions are excluded from that denominator; no belief is not correct knowledge. |
| False-belief burden | False / assessable declared propositions in the latest snapshot of each observed round. These are dependent observations. |
| Retrieval membership | IDs present in an explicitly recorded eligibility set / checked retrieved IDs. It is not semantic relevance. |
| Realized memory selection | Available memories, exact selections, budget removals, requests containing selected records and received outputs conditioned on those records. A configured memory treatment with no realized selection is explicitly flagged. |
| Differentiation | Generalized Jensen–Shannon divergence between residents' action distributions, in nats. Includes location, objective and prompt-identity effects. |
| Disruption | Recorded disruption events and before/after acceptance; causal adaptation remains unmeasured without a matched control. |

Semantic memory retention, semantic retrieval precision, matched-context
individual consistency and causal adaptation are **null** until an actual
separately defined probe measures them. Presence in context, word overlap or a
plausible narrative is not substituted for those outcomes.

Check realized selection before comparing cognitive configurations. The first
hosted Sprocket pilot configured episodic memory but its 1,536-token input
budget removed every selected memory. Its episodic and minimal requests were
identical. That is an interface-budget failure and an undelivered treatment;
it cannot establish that episodic memory has no behavioral effect. Metrics v3
records this distinction without changing the archived requests or outcomes.

The viewer also derives request selection coverage directly from its embedded
events, including older archives whose stored summary predates metrics v3.
Its comparison table shows memory-bearing request denominators. A visible
notice identifies a configured retrieval condition whose measured selections
were all empty. The stored original summary remains available unchanged.

The independent experimental unit is the **run**. Within-run residents, turns
and tokens are not independent replicates. The module performs no statistical
significance test and makes no claim about consciousness, intention or
human-equivalent cognition.

## Authored controls

`society.controls.choose_action(observation, policy, seed)` has four explicitly
human-authored policies: `wait`, `random`, `cooperative` and `selfish`. Each sees
only the same projected partial observation and exact selected episodic memories
available to the corresponding model condition. Pass `memories=selected_memories`
after context-budget removal; memory-disabled conditions pass an empty list. There is no world-object, hidden-fact or filesystem access.
The deterministic seed combines the declared seed, policy and observation;
Python's process-randomized hash and global random state are not used.

These heuristics are comparison scaffolding, not normative optimal policies or
evidence for emergent model cooperation. An observation-justified proposal must
still pass authoritative validation. In particular, another resident's hidden
inventory can make a seemingly reasonable transfer fail capacity validation.

## Focused verification

```sh
python -m unittest discover -s tests -p 'test_society_metrics_controls.py' -v
python -m unittest discover -s tests -p 'test_society_observatory.py' -v
```

Tests cover rejected/repair denominators, control/model separation, unmeasured
rates, actual adapter timing fields, prompt failure, belief/ground-truth
separation, nonmutation, deterministic partial-observation controls, shard
custody, interrupted runs and script-delimiter containment. The viewer renders
untrusted archive strings through `textContent`; the inert data block escapes
HTML delimiters. No external scripts, styles or network connection are used.

## Control version 2

The selected-memory control reads only its own direct-observation provenance
(`observed_facts`, `observed_neighbors`, `observed_projects`). It routes over
observed adjacency and uses publicly supplied capacity and need limits. It also
has an explicitly authored lexical prior associating orchard/garden/farm with
food, spring/well/bank with water, and grove/forest/quarry/ridge with materials.
This prior is not hidden access to real resource counts, and memories can be
stale. The prior and material-allocation tie-break are control scaffolding, not
model emergent coordination. Earlier memoryless control evidence remains a
distinct source-versioned baseline.

## Inspecting physical affordance conditions

The viewer identifies `direct_v1`, `physical_advice_v1` and
`physical_affordances_v1` in the run metadata and comparison rows. A visible
notice explains whether a complete physical menu was offered as advice or
also enforced through the decoder. Authored physical references display their
policy and narrower action scope. The decision view exposes the exact menu,
chosen object, provenance, effective grammar and explicit native-output/stop
flags alongside the original generation. Menu row numbers are observer labels;
they were never used to convert an index into a model action.

![Real LFM decision with explicit authored feasibility disclosure](assets/society-affordance-decision.png)

This screenshot is a real archived LFM minimal-context decision from
`aff-v1-lfm-commons-minimal-104729`, not a synthetic demonstration. Its 60/60
accepted actions include eight waits after individual incapacitation. The
run ended with all four residents incapacitated at round 15 and zero completed
task goals; perfect menu-constrained acceptance does not establish planning.
The first-entry authored reference is separately available in the tested
two-run replay bundle.

The updated viewer passed its six loader/custody tests and JavaScript syntax
check. A headless Firefox 153 smoke test loaded both real runs, inspected the
native physical-menu panel, switched to the authored control, confirmed
interface labels in the comparison, and checked a 390-pixel mobile viewport.
It observed no JavaScript errors or horizontal document overflow. The viewer
made no model calls or external requests. Earlier browser-cache absence was
resolved by downloading a reproducible browser executable to temporary storage;
no experimental record changed.
