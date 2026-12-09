# SOCIETY-001 shared implementation contract

Schema family: `society-001`, version 1. All actions are JSON data. The world
executes no model-authored code, shell, filesystem or network operation.

## Authority and turns

`World.from_scenario(config, seed, population)` creates deterministic state.
`observe(actor_id)` is a pure, partially observable projection. `step(actor_id,
action, raw_response='', parse_error=None)` records one attempt per resident per
round, including rejections. `advance_round()` applies independent needs,
resource and scheduled environmental changes. `state_hash()`, `snapshot()`,
`checkpoint()` and `from_checkpoint()` support integrity and persistence.

The action vocabulary is wait, move, gather, consume, give, build, say, promise,
and believe. Strict field and type validation precedes physical validation.
Communication and assertions are never world truth. Beliefs are separate from
facts, with observation, testimony, inference and unsupported provenance.

## Inference and cognition

A resident adapter receives exact messages plus seed/max_tokens/temperature/
top_p and returns raw text, raw server response, finish reason, exact prompt
rendering and token records where available, timing, process RSS, and pinned
model/runtime identity. Logical residents share model weights, not personal
memory. The default scientific scheduler serializes inference and world updates.

`parse_action()` distinguishes strict raw JSON, syntactic repair, and rejection.
It cannot invent an action on behalf of a model. A parsing failure is an attempted
turn with no physical action, not a successful model-generated wait.

Three main profiles are minimal, episodic, and situated. Additional memory-disabled
and identity-neutral controls are explicit. Identity-neutral removes descriptive
persona/name while retaining the same physical needs and assigned objectives.
The three-way profile comparison is composite; matched ablations are needed to
attribute differences to memory or descriptive identity alone.

## Durable record envelope

Each run has immutable `run.json`, `initial_state.json`, sequential
`events-00001.jsonl` shards (target 1 MiB), `final_state.json`,
`final_memory.json`, `summary.json`, and `run_status.json`.
The event envelope contains:

- run_id, event_index, tick, actor_id, source_kind (`model`,
  `scripted_control`, `environment`);
- exact request, raw generation, parse result, proposed_action, validation;
- observation, retrieved_memories/retrieved_memory_ids, prompt profile metadata;
- world_before_hash, world_after_hash, state_after;
- previous_record_sha256 and record_sha256, binding the whole record.

Per-run request/response journals preserve interrupted work before physical
application. Simulation receipts have their own deterministic chain; the outer
record chain additionally binds nondeterministic timing and exact model output.
Raw source records are append-only. Metrics and the viewer are derived outputs.

## Observatory and controls

`compute_metrics(events, initial_state, final_state, metadata)` reports explicit
denominators and null for unavailable measures. `render_observatory(run_dirs,
output_path, title=...)` creates a self-contained offline viewer. Timeline views
must distinguish observer-visible full state from each actor's actual prompt.
`choose_action(observation, policy, seed)` is a labelled human-authored control
using only the same observation interface, never a hidden world-state shortcut.

## Filing and experiment phases

All unique prompts, responses, failed attempts, settings, seeds, source hashes and
world transitions are archived under `datasets/society-001/`, with required
README, manifest, source-artifacts and SHA-256 inventory. Exploratory pilots are
identified as exploratory. A frozen campaign plan precedes its inference;
corrections trigger a new source/run identity and preserve the original evidence.
