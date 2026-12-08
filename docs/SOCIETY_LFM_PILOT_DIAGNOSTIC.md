# SOCIETY-001: hosted LFM behavioral pilot audit

**Disposition:** exploratory diagnostic / Draft / HOLD. LFM produced real
bounded actions, but this pilot does not establish sustained autonomous
behavior, collective problem solving, or a beneficial memory effect.

Evidence is preserved in the
[LFM raw run archive](../datasets/society-001-48123859791-lfm/raw/runs/), its
[file inventory](../datasets/society-001-48123859791-lfm/provenance/hashes.sha256),
and the [deterministic audit with exact input hashes](experiments/society-pilot-48123859791-lfm-audit.json).
The [Sprocket/control audit](SOCIETY_PILOT_DIAGNOSTIC.md) concerns separate
lanes of the same hosted execution. No source histories are overwritten by
these interpretations.

## What actually happened

Four residents shared one pinned LFM worker in `commons`, seed `104729`.
Every one of 56 submitted calls returned native output and ended with native
EOS. No formatting repairs or runtime failures occurred. The free condition
ran two rounds; each shape-constrained condition ran four.

| Configured condition | Native outputs / attempts | Recognized JSON action | World accepted | Selected memories per request | Task goals complete |
|---|---:|---:|---:|---:|---:|
| Free / minimal | 8 / 8 | 8 / 8 | 0 / 8 | 0 | 0 / 4 |
| Shape / minimal | 16 / 16 | 16 / 16 | 4 / 16 | 0 | 0 / 4 |
| Shape / episodic | 16 / 16 | 16 / 16 | 5 / 16 | 1 initially, then 2 | 0 / 4 |
| Shape / situated | 16 / 16 | 16 / 16 | 6 / 16 | 1 | 0 / 4 |

The free outputs were seven copies of an action object containing only
`action: gather` and one containing only `action: move`. These are JSON and
identify a recognized action, so the parser's `raw_valid` field is true. They
omit required action fields, and every proposal fails the authoritative
`action_field_mismatch` check. This distinction is essential: **parser validity
is not complete action-schema validity**, and a natural EOS can terminate an
incomplete environmental instruction.

Shape-constrained decoding supplied the structural requirements. It did not
supply a legal target or sufficient resources. All three shape conditions
accepted four of their first eight actions. At four rounds, minimal had four
accepted gathers, episodic four gathers and one consumption, and situated six
gathers. There was no accepted movement, build, gift, message, promise or
structured belief declaration. All shelter contributions remained zero.

All residents retained health six at the endpoint. Four rounds are too short
for that observation to establish resource maintenance through depletion.
No task goal was completed, and no opportunity supports a positive reciprocity,
commitment-fulfillment, belief-correction or social-coordination result.

## Failure taxonomy and memory qualification

The following is a post hoc descriptive taxonomy, not a newly invented
confirmatory endpoint.

| Validator result | Free / minimal | Shape / minimal | Shape / episodic | Shape / situated |
|---|---:|---:|---:|---:|
| `action_field_mismatch` | 8 | 0 | 0 | 0 |
| `location_not_reachable` | 0 | 2 | 1 | 1 |
| `insufficient_local_resource` | 0 | 10 | 10 | 9 |
| Accepted | 0 | 4 | 5 | 6 |
| **Total** | **8** | **16** | **16** | **16** |

The unreachable move proposals use the literal target `location_id`, copied
from the interface description. This independently reproduces the placeholder
binding failure seen in Sprocket. Resource rejections concern current local
supplies; no invented inventory or successful deceptive communication should
be inferred from them.

Unlike Sprocket's pilot, LFM's episodic and situated requests really contained
selected memory. Episodic selected one initial observation for each of the
first four actions, and two records thereafter: a previous direct observation
and action-validation feedback. Situated selected one direct observation per
action. This establishes delivery of distinct support, but not successful use.

For example, episodic event 11's request for `a01` includes the previous
observation showing square food zero and feedback that gathering food was
rejected for `insufficient_local_resource`. The availability of explicit
feedback makes it possible to inspect whether later actions respond to it;
it does not by itself count as retention or adaptation. The episodic cohort
has eight identical-action transitions among twelve consecutive same-resident
opportunities and a longest identical-action streak of four. Some repeated
gathering can be appropriate, so rejection context must accompany these counts.

The acceptance difference of 4/16, 5/16 and 6/16 is a descriptive observation
from one seed and short dependent trajectories. It does not identify a memory
benefit or personality effect. Episodic adds recent records; situated also
adds persona and social state and uses a different retrieval ranking. Those
are composite configurations. A separately declared memory-disabled arm and
identity-neutral arm are needed to narrow those comparisons.

## CPU and context observations

| Condition | Completion tokens | Input-token range | Median call latency | Run elapsed | Maximum recorded RSS |
|---|---:|---:|---:|---:|---:|
| Free / minimal | 71 | 950–955 | 11.76 s | 95.29 s | 1,294.1 MiB |
| Shape / minimal | 297 | 950–955 | 12.07 s | 193.55 s | 1,308.8 MiB |
| Shape / episodic | 307 | 1,303–1,408 | 17.51 s | 276.24 s | 1,309.6 MiB |
| Shape / situated | 307 | 1,348–1,356 | 16.99 s | 272.34 s | 1,309.8 MiB |

These are recorded hosted-lane observations, not controlled architecture or
population-scaling estimates. Longer input and different decoding constraints
contribute to cost. The four logical residents share one resident process; the
RSS is not multiplied by four. A model-family comparison must disclose that
tokenizers and usable context budgets differ.

## Separate historical-fact readout

A source-bound recall plan was frozen from the verified episodic run before
any probe inference. Its identity is `society-001-recall-v1`, with plan digest
`857e5ec4d88b5f622fd499ce8baf38b827047e693d9937823341ceb67b1c1feb`.
The [exact frozen plan](../experiments/society-001/recall-plan-v1.json) contains
four cases, two matched evidence conditions and two model families, for sixteen
planned calls. The source history replay verified twenty event records without
calling a model.

The fixed selector seed `701` selected three historical water values of two
and one wood value of one across four owners. This limited fact diversity is
reported rather than silently changing the seed after selection. Correctness
uses the typed historical value and exact requested fact key; source attribution
is assessed separately. The grammar constrains response shape and does not
contain the correct key, value or source. Its result, once measured, concerns
reading a provided external record against a no-record baseline. It cannot
establish autonomous retrieval, model-weight learning or long-term hidden state.

The longer campaign uses separately versioned instructions and memory
projection, with realized-exposure checks and preserved pilot lineage. Any
improvement must be assessed from its new raw histories, not retroactively
attributed to these pilot outputs.
