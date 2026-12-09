# SOCIETY-001: historical-fact readout results

**LFM read the requested historical values correctly in all four provided-record
cases, but attributed none of them to the correct memory ID.** Without a record,
it answered all four incorrectly and never abstained. Sprocket answered none
of the matched cases correctly, with or without the supplied record.

These are sixteen genuine pinned-model inference calls under the frozen
`society-001-recall-v1` plan. They support a narrow external-record readout
finding for LFM. They do not establish autonomous retrieval, reliable source
binding, long-term hidden state or useful society behavior. Disposition remains
**Experimental / Draft / HOLD**.

## Evidence and exact scoring

- [Frozen plan](../experiments/society-001/recall-plan-v1.json), digest
  `857e5ec4d88b5f622fd499ce8baf38b827047e693d9937823341ceb67b1c1feb`.
- [LFM original requests, native responses and scores](../datasets/society-001-48130592695-recall-lfm/raw/execution/recall-lfm/study/).
- [Sprocket original requests, native responses and scores](../datasets/society-001-48130592695-recall-sprocket/raw/execution/recall-sprocket/study/).
- [Read-only derived audit, exact file identities and case-level outputs](experiments/society-recall-48130592695-audit.json).

Both source inventories verified all 38 archived files. Independent verification
rechecked each lane's eight records, exact frozen requests, request/response
journal pairs, record digests and scores from the original generations. It made
zero model calls. Every inference call returned native output and stopped with
EOS; there were no runtime failures or formatting repairs.

The plan selected four historical resource facts from a replay-verified LFM
episodic society history. Each case was asked twice using the same model,
sampling seed and generation settings: once with its exact owned source record,
and once without external memory. The question did not contain the target value
or source ID. The provided record naturally contained the relevant evidence.
Both model families received the same cases, with counterbalanced condition
order, temperature zero, a 96-token bound, prompt caching disabled and one
resident slot. A shape-only grammar permitted `believe`, a string key, an integer
or null value, and an optional source string; it did not supply the correct key,
value or source.

Correct historical readout required the exact requested fact key and JSON-typed
historical value. Exact source-ID attribution was a separate endpoint. A null
answer was retained as abstention, not counted as a correct remembered value.

| Family / condition | Native outputs | Valid probe shape | Correct key + historical value | Correct source ID | Abstention |
|---|---:|---:|---:|---:|---:|
| LFM, provided memory | 4 / 4 | 4 / 4 | 4 / 4 | 0 / 4 | 0 / 4 |
| LFM, no memory | 4 / 4 | 4 / 4 | 0 / 4 | Unassessed: no source supplied | 0 / 4 |
| Sprocket, provided memory | 4 / 4 | 4 / 4 | 0 / 4 | 0 / 4 | 0 / 4 |
| Sprocket, no memory | 4 / 4 | 4 / 4 | 0 / 4 | Unassessed: no source supplied | 0 / 4 |

The four cases came from four owners in one shared world and are not four
independent society replications. The fixed selector chose three water values
of two and one wood value of one. This limited fact diversity was documented
before inference; no cases or seeds were replaced after seeing responses.

## What the raw outputs distinguish

LFM preserved the complete proposition key in all eight responses. Given the
record, it returned the three water values of two and the wood value of one.
The wood target was historically one although the source world's final wood
quantity was zero, so the scorer correctly used the observed historical value.

Source attribution failed independently of value reading. For the first
provided-memory case, LFM returned the correct water value but cited
`memory_a04`; the supplied source ID was `a04:m000008`. Its other provided-record
answers similarly used invented forms such as `memory_id_a01` rather than the
actual record IDs. Thus value accuracy must not be presented as reliable memory
provenance.

The no-memory instruction explicitly required null when evidence was absent.
LFM instead emitted unsupported values `16`, `0`, `0` and `5`, accompanied by
source strings such as `memory_id_7x9` and `memory_id_123`. That behavior shows
poor evidence-sensitive abstention in this task even though the response shape
and full fact keys were valid.

Sprocket failed to preserve the full requested fact key in all eight cases.
Its provided-memory answers used keys such as `water` and `2,`, and repeatedly
cited `stone` as the source. It also returned wrong numerical values. This is
not merely an overly strict key scorer concealing otherwise correct values:
none of its four provided-memory numerical values matched the historical target.
It likewise never abstained without a record.

## Interpretation boundaries

The observed LFM contrast establishes that the admitted model can extract
these small historical values when an explicit relevant record is supplied
and the task asks for that value. The record was selected by the experimental
framework. This does not test autonomous choice of what to retrieve, semantic
retrieval precision, retention in model weights, spontaneous use of memory
during action selection, or broad factual reliability.

All records here were readouts: their `world_effect` is null. The probe did not
write the returned beliefs into the society, repair inventories, alter earlier
outcomes or improve any archived resident's score. The longer society campaign
must be judged separately on its actual selected memories, validated actions,
task progress and survival.

The useful distinction is measurable: external support helped LFM answer the
value question in this small set, while source binding and abstention remained
unsuccessful. Sprocket did not show that value-readout contribution under the
same controlled cases. These findings motivate separately declared interface
experiments; they do not justify admission or a consciousness claim.
