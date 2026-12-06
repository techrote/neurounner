# VILLAGE-001 — Original C seen-example execution

**Result: 48/48 native generations completed; one isolated blind assessment completed. No new population qualification.** This reproduces the bounded seen-example test proposed in the [C baseline audit](../diagnostic-20261119/C_BASELINE_AUDIT.md). #9 remains open and the historical E gate remains failed.

| Native observation | BASE | Original C |
|---|---:|---:|
| Nonempty outputs / attempts | 24/24 | 24/24 |
| Generated tokens | 3,138 | 1,480 |
| Reached 160-token cap without terminal EOS | 13/24 | 2/24 |
| Exact full-string match to the historical positive target | 0/24 | 0/24 |
| Repeated trigram occurrences / all trigrams | 1,020/2,582 | 243/1,135 |
| Median wall time per generation | 3.731 s | 1.964 s |

All **24 BASE/C pairs used identical prompt text and input token sequences**. No pair returned identical decoded response text across arms. BASE cap exhaustion was 7/12 ancestral and 6/12 expansion; C was 1/12 in each stratum. For C, trigram repeats were 94/557 ancestral and 149/578 expansion; BASE was 606/1,286 and 414/1,296 respectively. These are pooled descriptive text counts and do not by themselves measure grounding or task completion. Shorter answers account for some of the latency difference; neither wall-time nor surface diversity here is a population admission metric. No exact matching is not evidence of failed style imitation or failed task fit.

Execution used four CPU threads on Intel Xeon Platinum 8573C / Linux, Python 3.12.16, Torch 2.14.1+cpu, Transformers 4.57.6, and PEFT 0.21.2. Native input rendering, model bytes, original runtime package versions for the three ML packages, and the bounded greedy parameters are recorded. The environment is not identical to historical C: OS, CPU and transitive dependencies can differ. The original generation call supplies unpadded IDs without an explicit mask; this run kept that behavior, including Transformers' pad/EOS ambiguity warning. No code/training/model asset from D/E/F/Q was loaded.

## Evidence and assessment

- [Run config](evidence/run-config.json), [24 fixed seen tasks](evidence/seen-cases.json), [raw generation and token records](evidence/raw-generations.jsonl), [machine summary](evidence/summary.json), [file checksums](SHA256SUMS.txt).
- [Blind reviewer packet](https://github.com/techrote/neurounner/blob/c2e11a1611f6d906da2a7c102fb3700a5e3e6d53/experiments/village-001/seen-c-20261206/review-packet.json) is pinned to the earlier commit containing the packet but not the [identity key](evidence/review-key.json). Do not give the key, this report or raw logs to the reviewer before ratings are frozen.
- Ten regression tests pass in ordinary Python and with optimization enabled. Readback checked byte equality for each committed evidence file and source/input-lock hashes against the run config.
- No generation result was rejected or rerun. No provider requests, optimizer steps, or model weights were published.

## Independent blind readback

One isolated model-assisted reviewer rated all 72 unlabeled candidates on the published rubric. No human rating is claimed. The reviewer received only the pinned blank packet and rubric, not the source labels or evidence report. [All 72 ratings were frozen](https://github.com/techrote/neurounner/blob/4b5c2bfcc7c832d372506814fa5eb38802d05ea1/experiments/village-001/seen-c-20261206/evidence/independent-blind-ratings.json) before joining the key; see the [computed readback](evidence/scores.json). This is one reviewer and style may still be recognizable.

| Equal-member mean, 0–4 | BASE | Original C | Authored target | Paired C − BASE |
|---|---:|---:|---:|---:|
| Task fit | 1.292 | 2.375 | 3.667 | +1.083 (13/12) |
| Grounding | 1.750 | 2.333 | 3.542 | +0.583 (7/12) |
| Repetition, lower is better | 2.375 | 1.542 | 0.167 | −0.833 (−5/6) |

C improves task fit for 11/12 member means, one unchanged. The task-fit gain is +1.417 for ancestral examples and +0.750 for expansion cases. C still trails its own authored targets by 1.292 on average on these seen tasks. The chosen target sample is mostly suitable by this rubric, so a blanket bad-target explanation is not supported here; the previously documented counterexamples outside this narrow selection remain real. The next discriminating check is fitting versus decoding: compare teacher-forced target likelihood and termination behavior on the same data without training or opening a seal, then request a matched preregistration before any training. Different input difficulty by stratum and BASE's higher cap exhaustion can influence the observed gap; the design does not attribute a causal mechanism.

This was an intentionally seen 12-member panel; the twelve member means are the replication units, not 72 independent models. It cannot qualify other siblings, establish generalization, authorize 36-way retraining, replace sealed E/F evidence or satisfy the separate detective human relevance review.
