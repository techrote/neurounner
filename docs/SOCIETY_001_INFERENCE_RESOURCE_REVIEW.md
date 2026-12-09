# SOCIETY-001: resident inference and context capacity

**Status: experimental research / Draft / HOLD.** The measured default remains one shared resident model, one native slot, and serial authoritative world updates. Multiple inhabitants have separate explicit prompts and source-labelled histories; they do not require separate model processes. The tested two-slot LFM configuration crashed and is not qualified for reliable execution.

This review concerns execution capacity and evidence custody. It does not establish useful collective intelligence, learned personality, autonomous survival, or understanding of the memories supplied in a prompt.

## Measured resident scheduling

The frozen [scheduling plan](../experiments/society-001/resident-scheduling-plan.json) specifies four initial partial views from a four-resident commons, the pinned LFM GGUF and llama.cpp build b11852, greedy sampling with seed 88301, a 64-token output cap, a 2,048-token context per slot, batch/ubatch 128, and the same static shape-only action schema. The prompts were held fixed: no world transitions occurred in this study. Each condition had four total model CPU threads. The hosted runner reported four CPUs and an Intel Xeon 6975P-C.

| Arrangement | Planned / recorded completion attempts / native replies | Four-request wall time | Median individual latency | Peak sampled aggregate RSS / PSS |
|---|---:|---:|---:|---:|
| One resident, one slot, native checkpoint defaults | 4 / 4 / 4 | 16.403 s | 4.098 s | 1,415.1 / 1,410.0 MiB |
| One resident, one slot, checkpoint interval 128, maximum 4 | 4 / 4 / 4 | 16.453 s | 4.053 s | 1,415.2 / 1,410.1 MiB |
| One resident, two slots, checkpoint interval 128 | 4 / 2 / 0 | Incomplete | Unqualified | 1,423.5 / 1,418.5 MiB before failure |
| Two independent residents, one slot and two threads each | 4 / 4 / 4 | 15.392 s | 7.609 s | 2,829.5 / 2,154.4 MiB |

The [raw scheduling records and summary](../datasets/society-001-48130592695-scheduling-lfm/raw/execution/scheduling-lfm/study/summary.json) preserve 12 native replies from 14 recorded completion attempts. Sixteen requests were planned. The two-slot worker closed both HTTP connections and exited with POSIX return code **−11**, consistent with signal 11 termination. Its recovered server log ends after launching the two slots, without a further textual diagnosis. The remaining two request positions have no individual preflight receipt; a lane-level connection-refused error is preserved. Consequently the study reports `complete: false`. A successful Actions archival job is not a successful parallel execution result.

All 12 completed replies were identical JSON gathering one unit of food, and each completed naturally after 20 generated tokens. This is a useful matched workload observation, not evidence of cooperative behaviour: all views were initial fixtures and no resources were actually consumed between benchmark requests.

Two independent processes completed this one four-request batch about one second sooner than the default shared resident. Their individual request latency was higher, and aggregate proportional memory was about 53% greater. There was one batch per condition, in a fixed order, so the difference does not establish a stable throughput advantage. RSS sums count shared mapped pages more than once; PSS apportions those pages. Memory sampling occurred nominally every 100 ms and may miss shorter peaks. The failed two-slot condition's partial peak does not describe the memory needed to complete that workload.

Both serial cache-enabled conditions reported **zero reused prompt tokens**. Setting the recurrent checkpoint interval to 128 did not demonstrate a cache benefit for these prompts. Native `tokens_cached` denotes retained cache extent and must not be substituted for the measured `timings.cache_n` reuse count. These results do not exclude a benefit from a different, separately qualified cache configuration.

## Context capacity and realized memory exposure

The pinned Sprocket GGUF declares 2,048 context positions; the pinned LFM GGUF declares 128,000. The adapter now rejects Sprocket contexts above its declared limit and defaults to 2,048 for Sprocket and 4,096 for LFM. This programme used bounded contexts rather than extrapolating Sprocket's position range.

The initial 1,536-token Sprocket pilot removed every candidate memory in its episodic and situated cohorts. The episodic requests were therefore identical to the minimal requests. That pilot cannot establish an episodic-memory effect, irrespective of its configured cohort label.

The later `compact_v1` projection removes only mechanically verified duplication in authored observation memories. It preserves the source, kind, identifier, tick, provenance and observed fact records; round and needs remain explicit. Unknown, extra or conflicting content is retained in full. Whole optional memories may then be excluded by the declared native token budget. The exact selected records and exclusions remain observable.

Two hosted native-tokenizer probes inspected all inhabitants after eight rounds of an explicitly authored wait policy. Their contexts were 4,096/2,048 and input budgets 3,072/1,850 for LFM/Sprocket respectively. Each family had 112 final views: four cognitive variants across populations 4, 8 and 16. All views fit their budget. These probes made **zero generation calls**.

| Population | LFM episodic / situated memories retained | Sprocket episodic / situated memories retained | Maximum LFM situated prompt | Maximum Sprocket situated prompt |
|---:|---:|---:|---:|---:|
| 4 | 4 / 4 | 4 / 2 | 1,824 tokens | 1,589 tokens |
| 8 | 4 / 4 | 3 / 2 | 1,945 tokens | 1,742 tokens |
| 16 | 4 / 4 | 2 / 1 | 2,186 tokens | 1,778 tokens |

The minimal and memory-disabled variants included no selected episodic records. These counts come from the [LFM](../datasets/society-001-48130592695-context-lfm/raw/execution/context-lfm/study/summary.json) and [Sprocket](../datasets/society-001-48130592695-context-sprocket/raw/execution/context-sprocket/study/summary.json) raw summaries. They characterize these co-located authored histories. Different communications, commitments, locations or record lengths can consume a different budget; the actual model cohorts must report their own exposure.

A separate local check used the pinned `llama-tokenize` vocabulary-only executable, without starting a resident server or generating model output. Its rendered two-message prompt and exact token IDs were first matched to an archived native-server request for each model. It then inspected 168 common final views through 282 tokenizer calls, including intermediate budget trials. All 168 exact prompts, selected memory records and token-ID lists subsequently matched the hosted-server route. Peak child RSS was 35.9 MiB. This establishes a lightweight token-budget measurement route for the string system/user templates exercised here; it does not qualify arbitrary future tool-message templates.

## Custody and reproducibility

The first auxiliary Git publication omitted 28 runtime files because the repository's `logs/` ignore rule matched nested archived log directories. The prepublication filesystem inventories included those files, so auditing only that filesystem missed the publication defect. The original Actions ZIPs recovered all 28 bytes-for-byte: 20 scheduling files and four for each context probe. Their ZIP SHA-256 values matched the job's upload digests. The unchanged original inventories then verified 64 scheduling files and 53 files per context archive. The repair must be committed with forced dataset staging and checked from the committed tree; inventory entries must never be removed to conceal missing evidence.

The [machine-readable review](../experiments/society-001/resource-review.json) gives exact source hashes, lane counts, memory measurements and artifact digests. The recovered records establish a native two-slot failure, not an inferred out-of-memory cause. Earlier local host transport interruptions remain separate failed attempts where a child exit code was unavailable.

The frozen benchmark source remains attached to its evidence. Later prompt, projection, grammar or publication fixes require their own source identities and do not retroactively alter these measurements. Logical populations of 8 or 16 in tokenizer fixtures are not simultaneous model executions, and this study does not claim a 32-resident inference campaign.
