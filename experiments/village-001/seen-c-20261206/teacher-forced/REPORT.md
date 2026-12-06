# VILLAGE-001C — Seen-target fitting versus free rollout

**48/48 preregistered native forward passes complete.** Original C assigns substantially more probability to its authored targets than BASE, but remains far from retracing those targets from its own generated context. This diagnostic neither trains models nor changes the failed usable-village gate.

| Equal-member statistic | BASE | Original C | C − BASE |
|---|---:|---:|---:|
| Authored content NLL, nats/token (lower is better) | 4.191 | 1.955 | −2.237 |
| Original supervised suffix NLL | 4.080 | 1.891 | −2.189 |
| Authored content next-token top-1, conditioned on gold history | 27.42% | 54.75% | +27.33 pp |
| Authored terminal EOS mean probability | 17.81% | 73.03% | +55.22 pp |
| Authored terminal EOS top-1 | 8/24 | 22/24 | +14/24 |
| EOS average probability at authored content positions | 0.484% | 0.356% | −0.128 pp |
| Previously generated greedy gold-prefix fraction | 0.32% | 1.73% | +1.41 pp |
| Previously generated EOS endings | 11/24 | 22/24 | +11/24 |
| Previously generated cap exhaustions | 13/24 | 2/24 | −11/24 |

C content NLL is lower on **24/24 individual rows**. The paired mean difference is −2.369 nats on ancestral examples and −2.104 on expansion examples. These metrics answer different questions: conditional fit improved, exact continuation is not assured (C top-1 is only ~55% even under gold history), and the measured archived free rollout diverged almost immediately from exact gold wording. That does not mean alternate wording is wrong; [#264](https://github.com/techrote/neurounner/pull/264) found higher C task fit despite no verbatim reproductions. Conversely, a well-ranked terminal EOS after the authored text proves neither correct timing nor good decisions in free rollout. This is evidence against *no learned conditional fit* on this panel, not proof that optimizing decoding alone will fix the remaining semantic gap or that exposure bias, capacity, overfitting or target quality is its cause.

## Reproduction and custody

The [preregistration](PREREGISTRATION.md) was committed before the model forwards at `d27037a879ce9a87252b218ccd187ed2d0873f64`. This stacked draft targets #264's branch; it contains only the witness delta. Keep the parent archived greedy outputs at exactly the run-config SHA. Use the [same locked assets and runtime](../README.md), on the same 24 intentionally seen rows. The witness imports the actual historical C encoder, checks that the canonical prefix matches the archived greedy-input tokens, then scores with shifted next-token logits. It never generates new text.

```sh
python -m unittest discover -s tests -p 'test_village_001c_teacher_forced.py'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/village_001c_teacher_forced.py \
  --base /path/to/exact-base --archives /path/to/verified-original-C-archives \
  --greedy experiments/village-001/seen-c-20261206/evidence/raw-generations.jsonl \
  --out /tmp/village-teacher-forced
```

[Run config](run-config.json) records the exact code and source provenance; [summary](summary.json) retains all member and stratum effects. The eight `token-records-*.jsonl` shards concatenate in numerical order to the original complete 462,244-byte native record, SHA-256 `a79ffce8d467e13dd62cd31330bcaec13f2590e3d593f0b7e2862aea7a5e85cd`. [Checksums](SHA256SUMS.txt) cover shards and configuration. Readback matched every archived shard; an independent-from-aggregator pass recomputed content NLL for all rows and checked BASE/C full input tokens and mask boundary equality. Four new tests passed, including optimized Python; the 14 combined Village tests also passed.

Zero optimizer steps, no generated continuations, provider calls, or sealed evaluation data. Issue #9 stays open. No training expansion or acceptance change.
