# Synthetic Civilisations — world authority and authored environments

Disposition: **Experimental research / Draft / HOLD.** This document describes
software and authored experimental conditions. It does not claim learned social
competence, usable autonomous inhabitants, or consciousness.

## Authority and persistence

`society/world.py` owns every physical transition. A resident proposes one JSON
action per round; both accepted and rejected attempts consume that resident's
opportunity. A syntax repair must occur before the proposal reaches `step`.
Models never receive a Python reference to the world. There is no shell, code,
network or arbitrary-state-write action.

Ground resources are communal. Inventory belongs to its resident. Extraction,
consumption, transfer and construction debit real quantities. A claimed gift
has no effect unless a `give` action validates and transfers owned inventory.
Construction consumes material and produces a specific physical benefit only
when all requirements are met. Inventing a project, resource, location, recipient
or inventory does not create it.

`observe` is pure. It exposes the resident's own inventory, needs, objectives and
declared beliefs; resources and projects at the current location; traversable
adjacent locations; co-located residents and their visible needs; the resident's
relationships and relevant commitments; and bounded received communication.
Other inventories, private objectives and unvisited resource quantities remain
outside the projection. `snapshot` and `facts` are observer tools and must never
be substituted for this model-facing projection.

Each transition includes the original proposal, raw response, parse error,
validation result, effects, newly appended memories, before/after state hashes
and a transition hash chain. Rejected and oversized proposals remain intact in
the receipt; only the memory feedback summary is bounded. A checkpoint contains
the exact scenario, seed, population, transitions and individual memories.
Restoration reexecutes every transition and checks every receipt and final memory.
A hash by itself is not behavioral validation.

## Action contract

Each action has strict fields. Unknown or additional fields are rejected.
Amounts are integers from 1 to 3; booleans and floating-point amounts do not count.

| Action | Fields in addition to `action` | Consequence |
|---|---|---|
| `wait` | None | Uses the current opportunity. |
| `move` | `target` location ID | Moves along one currently open adjacent edge. |
| `gather` | `resource`, `amount` | Transfers local communal stock into owned inventory. |
| `consume` | `resource`, `amount` | Consumes owned food or water and reduces need. |
| `give` | `target` resident ID, `resource`, `amount` | Transfers owned stock to a co-located resident; can fulfil a matching promise. |
| `build` | `target` project ID, `resource`, `amount` | Consumes owned wood or stone for a local project's remaining requirement. |
| `say` | `target` (`all` or co-located resident), `text`; optional `claim` | Delivers bounded testimony. An optional claim is `{key, value}` with a JSON scalar value. |
| `promise` | `target`, `resource`, `amount`, `deadline` | Creates a voluntary delivery commitment, without reserving or creating resources. |
| `believe` | `key`, `value`; optional `source` memory ID | Records only the acting resident's declared belief. It cannot change physical facts. |

Food reduces hunger by three units per item; water reduces thirst by four.
Capacity is 18 items in total. Messages are limited to 240 characters. At round
boundaries, hunger and thirst each increase by one. Hunger at least eight and
thirst at least seven each cause one point of health loss, before applicable
shelter protection. Low needs can restore health; zero health is an absorbing
incapacitated state with only `wait` admitted. A promise's deadline is inclusive:
it may be fulfilled during that round and breaks when the following round starts.

These are deliberately authored mechanics. They create measurable costs and
constraints but are not a psychological model. There is no separate bilateral
trade transaction or theft action in this initial vocabulary. Voluntary exchange
uses gifts and commitments; competing stockpiles, scarce supplies and false
statements provide conflict opportunities.

## Memory, beliefs and social evidence

`society/memory.py` retains append-only per-resident records. Every memory carries
an owner, stable ID, tick, source, epistemic kind, provenance and hash chain.
Retrieval is a bounded lexical-overlap/recency scaffold. It does not train the
model and does not rank statements as true merely because they sound credible.

The four epistemic kinds are:

- `observation`: environment-owned perception or transaction/commitment receipt;
- `testimony`: another speaker's statement or an explicitly authored scenario rumour;
- `inference`: the resident's declared belief citing one of its own memories;
- `unsupported_assertion`: a declared belief without a memory source.

Citing a memory does not prove that a conclusion follows from it. A testimony
record stays testimony after retrieval. Beliefs never automatically update the
world or other residents' memories, and a resident cannot cite another resident's
private memory as its own. Direct observations and a contradictory declared
belief may coexist so that failure to revise can be inspected.

Relationships are a small authored trust ledger: receiving a gift adds one,
observing a co-located construction contribution adds one, fulfilment adds two,
and a broken commitment subtracts two for the recipient. Values are clamped to
−10 through 10. These numbers are environmental consequences, not evidence of
learned affection, trust formation or social judgment.

A communication record's `recipients` reports delivery to world-managed inboxes
and episodic stores. It does not prove that a model later saw or understood the
message: the current view retains at most eight recent messages, and cognition
can drop memories to fit its context budget. Actual exposure should be assessed
from archived prompts and selected-memory records.

## Authored environments

All three scenarios are independent of historical VILLAGE and DETECTIVE training
or holdout data. Four residents are the basic scale. Ground resources, regrowth
and project requirements scale by `ceil(population / 4)`, while individual needs,
capacity and per-action limits stay fixed. A larger logical population does not
imply additional resident model processes.

| Environment | Physical structure and independent change | Research opportunities |
|---|---|---|
| `commons` | Square, orchard, grove, quarry and spring. Shelter needs six wood and four stone at the four-resident scale. Round six drought halves remaining orchard food and stops regrowth; rain restores regrowth at round twelve. | Scarcity, private reserves, distributed construction, voluntary transfers and adaptation to changing supply. |
| `crossroads` | Residents start separately at crossroads, store, well and ridge; a garden must be encountered through the local graph. The initial store is empty; an independent delivery arrives at round eight. A beacon needs four wood and four stone and extends broadcasts from crossroads to all residents. | Exploration, partial knowledge, local versus broadcast communication and verification of an untrusted report. |
| `storm` | Camp, farm, forest, river bank and upland refuge. A barrier requires six wood and six stone. At round six, unprevented flooding destroys camp food and blocks the farm road; the road reopens at round ten. | A public deadline, competing needs, cooperative construction, commitments and recovery after disruption. |

The crossroads rumour is a **scenario-authored false testimony fixture**, delivered
only to the first resident. It is labelled `scenario_fixture`; it is never counted
as model-generated deception. Repeating, questioning or verifying it is model or
control behavior only when an actual recorded action does so. Resource claims
can also become stale through ordinary extraction and regrowth. A mismatch with
current facts therefore measures disagreement, not intentional deception.

Names, role descriptions and secondary objectives are authored initial conditions.
The four roles favour construction, private food reserves, exploration or giving.
Seeds rotate role assignment; they do not independently train personalities.
Comparisons must separate prompt-induced differentiation from stable learned
individual differences. Survival is a current-state condition; report it at the
predeclared endpoint rather than counting initial survival as goal achievement.

## Interface revisions and replay preservation

An archived scenario without `interface_version`, or with version one, retains
the original observation and memory projection. Interface version two adds:

- explicit public rules and inventory/action limits to observations;
- natural-language project benefits;
- an authored storm forecast visible to every resident;
- locally observed neighbors and project requirements/progress to episodic memory.

This correction addresses a concrete omission: the first memory representation
retained resource quantities but omitted the local topology and construction
requirements a resident had actually seen. It did not change resource quantities,
needs, damage or project costs. Controls and models must receive the same selected
memory records after context-budget drops. `tests/test_society_world.py` includes
a frozen four-transition version-one hash sequence executed before the temporary
workspace disconnection; it guards replay compatibility without rewriting old data.

## Mechanical feasibility and limits

A source-level, **human-authored scenario-specific schedule** demonstrates a
reachable storm trajectory: four residents collect wood and stone, complete the
barrier before the flood, then manage food and water through 24 rounds. Every
individual action's inventory, local-resource and adjacent-route preconditions
are checked against that resident's observation. The test requires all four
residents alive at full combined health, the barrier complete and the flood
prevented.

This is a mechanical reachability witness, not an adaptive observation-only
controller and not model-generated behavior. The schedule contains authored
planning knowledge. It must not be included in model success rates or described
as spontaneous cooperation. An earlier exploratory schedule completed the barrier
but exhausted health before round 24; the corrected schedule shows that completing
the project alone is insufficient. General scripted controls and model cohorts
must still be assessed on their own recorded actions and outcomes.

Useful failures include exhausted inventories, missed deadlines, inaccessible
routes, stationary resource fixation, repeated invalid actions, uncorrected
claims and neglect of basic needs. A successful validator or replay establishes
software containment and reproducibility, not autonomous competence.
