# Observed physical alternatives: a separate scaffolding condition

This interface is an experimental response to recorded grounding failures. It
does not change the world, its scenarios, the earlier campaign, or the authority
of the action validator. It provides a finite set of physical proposals derived
from the resident's current partial view. A model still generates an ordinary
action JSON object. Its contribution must be assessed through selection and
outcomes relative to declared controls; feasible physical arguments are supplied
by authored software.

## Contract

`society.affordances.build_affordances(observation)` returns three fresh values:

| Field | Contents |
| --- | --- |
| `menu` | Canonically ordered ordinary action objects for `wait`, `move`, `gather`, `consume`, and `build`. |
| `json_schema` | Draft-07 `oneOf` with one exact physical object branch per menu entry, followed by the existing typed `give`, `say`, `promise`, and `believe` branches. |
| `receipt` | Version, supplied-view hash, menu hash and count, grammar hash, base grammar hash, actor/round, provenance, and limitations. |

The builder imports no world instance and reads no files, memories, other
inventories, objectives, or future events. It derives choices from own inventory
and health, local resources and projects, visible adjacent locations, and the
public inventory capacity and transfer limit. Missing or inconsistent physical
fields fail explicitly. The complete supplied observation is hashed for custody;
unused persona or goal text can therefore change that input hash without changing
the menu.

Every physically permitted quantity from one through the observed transfer
limit is retained. A resident may consume food or water even when the corresponding
need is already zero. The builder does not remove wasteful actions, rank utility,
choose a project, reserve supplies, or prescribe survival. All actions are ordered
by ascending canonical JSON; ordering is part of the disclosed intervention and
should not be interpreted as preference.

Each physical grammar branch uses ordinary `object`, `properties`, scalar
`const`, `required`, and `additionalProperties: false`, matching constructs in the
existing shape grammar. No index interpretation, alias mapping, or response repair
is involved. Native compiler failures remain failed generation evidence.

## Authority and social boundary

The complete menu must be built from a fresh observation immediately before an
eligible actor's serial turn. The actor must not already have attempted an action
that round, and no intervening world mutation may stale the view. These are runner
preconditions; the builder cannot infer turn eligibility from the partial view.
Every actual output still goes through the ordinary parser and `World.step`.

Recipient inventory and remaining capacity are not visible. Consequently, the
builder cannot guarantee a gift's feasibility from its permitted inputs. The
four social branches retain exactly the existing shape grammar and may be
rejected for unavailable inventory, full recipients, invisible targets, bad
deadlines, inaccessible memory sources, or other authoritative reasons. A claim
is never made true by being syntactically admissible.

An incapacitated resident's physical menu contains only `wait`. The receipt calls
this `physical_menu_forced_wait`; it does **not** assert that every branch in the
combined schema is forced or legal. Typed social proposals remain in the grammar
and can be rejected. `all_schema_outputs_guaranteed_accepted` is explicitly false.

## Recording and experimental interpretation

Archive the exact menu, schema, derivation receipt, final prompt, raw generated
object, parse result, and ordinary world receipt for every turn. Recompute the
affordances during replay and recovery from the archived supplied observation;
do not trust an altered menu merely because its hash was recomputed. Preserve
the complete offered set through prompt budgeting; a budget failure must be
recorded rather than silently dropping alternatives.

Treat this as a new interface condition with its own predeclared plan. Compare
survival, health, project and objective progress, resource use, and meaningful
non-forced selections against the original grammar condition and an explicitly
authored uniform physical-menu control. The latter samples menu objects uniformly,
so action kinds with more quantity alternatives receive more probability. Its
action space excludes the four unbounded social proposal branches; that difference
must be reported. A random-menu comparator is a viability reference, not a fully
matched social-language ablation.

Physical feasibility supplied by the menu must not be counted as learned model
grounding. Repetition can remain sensible or harmful; high menu-validity alone
does not distinguish either. Endpoint survival and project completion also need
the raw histories and controls to identify the contribution of scaffolding.

## Verification

Focused tests execute every offered physical action on an independently restored
world checkpoint across the three authored scenarios, four residents, initial
states, resource acquisition, and round-six disruptions. A separate exhaustive
candidate set is compared with the world's validator at quantity and remaining-
project boundaries, including consumption at zero need. Other checks cover full
inventories, incapacitation, unchanged social branches, missing-view failures,
hidden recipient capacity, preference independence, fresh mutable returns, and
standard Draft-07 validation. These are authored software checks, not model
experiments or evidence of autonomous planning.
