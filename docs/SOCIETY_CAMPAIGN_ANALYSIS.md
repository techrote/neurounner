# Read-only society campaign analysis

`scripts/society_analyze_campaign.py` joins a frozen plan to independently
archived runs. It creates a fresh `analysis.json` and `report.md`; it never
modifies a source archive or calls a model. The active experimental source and
plan remain unchanged. This script is a separately versioned derived analysis.

```sh
python scripts/society_analyze_campaign.py \
  --plan experiments/society-001/longitudinal-plan.json \
  --out-dir /tmp/society-longitudinal-analysis \
  datasets/society-001-48128217766-*
```

Supply only completed/fetched archive directories for the intended snapshot.
The output directory must not already exist and must be outside every supplied
source archive. To update an interim analysis after more runs arrive, create a
new output directory. Missing declared runs remain listed, never scored zero.

## Archives with unmaterialized derived files

The explicit `--committed-archives` mode supports a local checkout in which
large derived viewers have been omitted to conserve space. It uses Specialist
B's `audit_committed_dataset` to resolve each evidence ref once and verify the
complete inventory directly from that immutable Git commit. It then checks
every materialized local file against those committed bytes. Only absent
`compiled/*` files may be resolved from the verified Git objects; missing raw,
runtime, guide or provenance files still fail. Extra local files and changed
local inventory bytes also fail. No viewer is recreated and no raw source is
modified.

```sh
python scripts/society_analyze_campaign.py \
  --committed-archives \
  --plan experiments/society-001/longitudinal-plan.json \
  --out-dir /tmp/society-longitudinal-analysis-git \
  datasets/society-001-48128217766-*
```

The default ref is `refs/remotes/origin/evidence/DATASET_ID`; the result binds
its resolved commit, file hashes and Git object IDs. An optional
`--committed-ref-map` JSON maps repository-relative dataset paths to explicitly
chosen immutable commits. The default fully materialized verifier is unchanged.
Committed mode cannot be combined with `--no-replay`. The report labels its
mode and retains committed-tree errors even when the local checkout contains
recovered files that have not yet been published. Analysis schema v2 records
the analysis, metrics, record reader, replay and committed-verifier source hashes.

The default verifies archive inventories, event chains and full deterministic
world replay. `--no-replay` explicitly marks those checks unperformed and is
useful only for separately labeled development inspection. Verification uses
the installed repository's world implementation; a changed implementation can
produce a recorded verification failure and must not be mistaken for a model
failure. Exact raw run-file, plan-file and analysis-source hashes are retained.
The runner's plan binding is the SHA-256 of the original plan **file bytes**;
the analysis also records a separate canonical-content digest.

## Memory exposure gate

The frozen longitudinal plan requires at least 80% selection coverage on
eligible native outputs. Its operational definition was made explicit before
inspection of longitudinal outcomes:

- The adapter must explicitly report a received native output.
- The configured cohort must enable episodic/situated retrieval.
- The acting resident must already own at least one record with `memory.tick`
  strictly less than the **authoritative pre-action global world tick**.

The pre-action state starts at `initial_state.json` and advances through each
event's `state_after`. The owned ledger starts at `initial_memory.json` and
adds each validation receipt's `memory_added` only after that event. The
event's round number and the observation's action count are different clocks;
neither substitutes for the global memory tick.

An exact selected ID owned before the action satisfies the declared selection
criterion. The script separately measures whether a *historical* owned record
was selected. Every model event retains proof IDs, ownership membership,
pre-action tick, native-output flag and eligibility. Missing selection/native
flags, contradictory available counts or membership violations prevent an
unqualified gate pass. Empty denominators, disabled memory and minimal context
yield null, not success.

This is a treatment-delivery check. It cannot establish recall, semantic
relevance, autonomous memory use or learning. Semantic retrieval precision
remains null without independently authored relevance labels.

## Run-level comparisons

Pairs match model family, scenario, seed, population and planned duration.
The report retains actual duration and endpoint reason, and supplies acceptance
over the common completed-round prefix when durations differ. Early
incapacitation is a behavioral endpoint; wall/runtime interruption is a
separate censoring event. Neither is presented as completing the planned
sixteen rounds.

Parser validity recognizes a JSON action. Required-field failures such as
`action_field_mismatch` remain separate from physical rejections and acceptance.
Accepted waits are legal actions, not successful task progress. Task goals
exclude initially satisfied survival. Full metrics preserve per-resident
outcomes, projects, repetition, communication, beliefs and runtime costs.

The script makes no turn-level significance test, independence assumption
across residents, semantic-quality inference or consciousness claim. Two
world seeds provide descriptive independent-run replication. A composite
profile contrast and a targeted support ablation remain distinct analyses.

## Verification performed during development

Nine focused unit tests cover global-tick eligibility, current versus historical
selection, missing and foreign memory, ledger ordering, unequal-duration
comparison, missing/unreadable runs and ambiguous duplicate identities. A
read-only integration over the eight real hosted pilot model runs reproduced
112 received native outputs. Historical exposure was 15/15 for both LFM
memory conditions and 0/15 for both Sprocket memory conditions; first-event
same-tick initial memory was ineligible. This development invocation explicitly
disabled replay; the source pilot histories had already been replay-verified
by the parent runner. No model call occurred during analysis.

The committed-cache extension brings the suite to thirteen focused tests,
including missing-derived acceptance, missing-raw rejection, committed failures
despite a repaired worktree, and tampered/unlisted materialized bytes. A real
longitudinal archive at commit `4251c2b16c2ea39d9bcbc5f316c59a59ab889918`
passed the combined check with 29 materialized files and its viewer resolved
from the pinned object. That check did not generate or change evidence.

## Affordance and authored-reference analysis, version 3

The analysis also accepts `experiments/society-001/affordance-plan.json`.
Version 3 checks the declared action interface, source kind, control policy,
control action scope and stop rule in addition to the existing plan, model,
sampling and cognition checks. Native runtime/tokenizer settings apply to
model cohorts. Authored controls have no native runtime and use the declared
character-bounded prompt projection; that limitation is recorded, not treated
as hidden model equivalence. Their actor turns are counted separately from
native requests and outputs.

`society/interface_metrics.py` audits each archived offered menu, the exact
prompt, observation hash, menu/schema hash, retrieval receipt, requested
override and effective native grammar receipt. Pinned native backends also
bind that receipt to the actual transport's schema, messages and prompt token
IDs. Full run replay separately
recomputes the menu from the owned observation. The audit reports physical
versus social proposals, physical-menu membership, acceptance during live
versus incapacitated turns, and first-entry selection among live turns with
more than one physical option. Multiple options can differ only in amount;
this count does not itself establish a meaningful strategic choice. An
incapacitated actor's single physical wait option does **not** force the model
to wait: the grammar still allows the four typed social branches.

The dynamic mask supplies physical feasibility. Its acceptance rate cannot
be interpreted as learned physical reasoning. The advice-only and dynamic
cohorts share the offered-menu prompt construction, with static versus dynamic
grammar as the intended intervention; their later prompts and menus can differ
as their histories diverge. The paired analysis hashes exact archived messages
and sampling inputs, excluding the deliberately changed grammar, and records
the first differing aligned request. Uniform physical-menu and first-entry controls
exclude the models' free social proposal branches, so the script labels these
as narrower authored physical-choice references. It never silently merges
these policies or interfaces into one situated profile.

The native termination audit conditions on explicit received model outputs.
It reports natural-stop flags, explicit EOS, token caps, unknown finishes and
accepted unrepaired naturally stopped actions separately. A strict diagnostic
asks whether every logical model turn produced a naturally stopped output
without a generation error. This diagnostic is **derived**, not an efficacy
threshold added to the frozen plan. It does not confer behavioral competence;
controls and empty/unknown native denominators receive no pass.

The suite now contains 26 focused tests across campaign and interface audits.
A read-only check of the first four completed affordance archives verified
all 756 actor-turn menu/prompt/grammar/scope receipts: 76 native outputs and
680 authored control turns. All four complete committed archives passed their
inventories with compiled files resolved from pinned Git objects. These are
development checks of actual archived records, not additional inference.
