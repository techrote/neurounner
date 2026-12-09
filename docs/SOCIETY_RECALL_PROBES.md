# Historical-fact recall probes

These probes are a **separate task-directed experiment**. They test whether a
pinned small model can use an explicitly provided episodic record to answer a
historical resource question. They do not change the simulated world, measure
training loss, or establish autonomous memory learning.

## Declare before inference

```sh
python -m society.probes plan \
  --run datasets/society-001/runs/VERIFIED-RUN \
  --plan-id society-recall-001 --seed 701 --cases 4 \
  --models lfm,sprocket --out /tmp/society-recall-plan.json
```

The planner first performs the society runner's full deterministic verification,
including the final individual memory archive. It selects nonzero integer
resource facts from each resident's **own direct historical observations**.
Selection uses a declared seed and rotates among owners; responses and outcomes
play no role in choosing questions. The positive-count restriction avoids an
uninformative majority of zero resources and is recorded as a sampling bias.

Four cases, two matched conditions and two existing model families produce
**16 declared native calls**. Fewer eligible cases reduce that declared count
explicitly. Each pair shares the same question, generation settings and sampling
seed; only `supplied_memory` differs. Pair order is deterministically
counterbalanced. Exact prompts, targets, source hashes, model identities,
runtime pins and implementation SHA are sealed in the plan checksum before any
call. Commit/archive the plan before interpreting results.

The `provided_memory` request includes its original own observation record. The
`no_memory` request includes no episodic record. The question supplies the
historical tick and proposition key, but no expected value or memory source ID.
Scoring targets stay outside requests. The provided record naturally contains
the evidence being tested; that is the intended intervention, not an oracle
added to the question.

The plan defaults to unconstrained generation. `--schema-constrained` declares
a shape-only JSON grammar requiring `believe`, a key and an integer-or-null
value. It does **not** insert the correct key, value or source into a grammar.
Grammar constraints are scaffolding and must be reported with the result.

## Execute using an existing pinned resident

After publishing the declaration, a supervising runner can reuse a matching
resident adapter:

```python
from society.inference import ResidentLlamaAdapter
from society.probes import execute_recall_plan, verify_probe_run
from society.records import read_json

plan = read_json("/tmp/society-recall-plan.json")
with ResidentLlamaAdapter(
    "lfm", cache_dir="/path/to/verified/model-cache", threads=2,
    context=4096, slots=1, cache_prompt=False,
    json_schema=plan["runtime"]["json_schema"],
) as adapter:
    execute_recall_plan(plan, adapter, "/tmp/recall-lfm", model_id="lfm")
print(verify_probe_run("/tmp/recall-lfm"))
```

The executor refuses altered model bytes/revision, runtime pins, enabled prompt
caching, multiple slots, or a different grammar. Every call supplies its complete
explicit prompt. Logical residents do not retain an unobserved model process
state between requests. A no-memory result is therefore a **no-external-context
baseline**, not evidence for or against learned long-term memory.

Original requests are flushed before submission. Original raw responses,
errors, refusals, malformed text and adapter exceptions are flushed before
deriving scores. Existing output directories cannot be overwritten. Interrupted
journals remain inspectable, including a started call with no returned output.
The runner performs no `World.step` and records `world_effect: null`.

## Scoring and custody

| Quantity | Meaning |
|---|---|
| Historical value accuracy | Valid probe action/key plus exact JSON-typed equality to the value in the historical observation. Current world counts are not the target. |
| Raw validity | Original output parsed without relying on formatting repair; independent of correct recall. |
| Probe schema validity | Only `action`, `key`, `value` and optional string `source`; integer or null values only. Extra state-changing fields do not qualify. |
| Abstention | A valid matching `believe` action with value `null`; kept distinct from correct recall. |
| Source attribution | Correct original memory ID in the provided-memory condition. No-memory source attribution has no denominator. |
| Generation failures | Errors remain in the attempted-call denominator. |
| Semantic retrieval precision / human relevance | Unmeasured (`null`); no invented labels or model self-scoring. |

All rates include their numerator and denominator. The summary is descriptive:
residents and questions from one source run are dependent observations. These
task-directed probes do not establish spontaneous remembering, useful society
coordination, persistent internal beliefs, or human-equivalent cognition.

```sh
python -m society.probes verify --run /tmp/recall-lfm
python -m unittest discover -s tests -p 'test_society_probes.py' -v
```

Verification rechecks plan integrity, exact declared request order, original
request/response custody, record hashes and scores derived independently from
the original generation. It makes zero model calls. The scored output and plan
must be promoted under the society dataset's durable filing authority, with
the runtime logs and complete raw journals. Actions artifacts alone are not the
archive. Unit-test adapters in `test_society_probes.py` are explicitly scripted
test stubs and are never research inference evidence.
