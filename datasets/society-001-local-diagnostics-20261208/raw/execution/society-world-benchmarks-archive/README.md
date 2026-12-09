# Society engine and checkpoint measurements

Experimental research / Draft / HOLD. No model inference.

Host CPU: Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz. Each condition used one fresh Python worker on a shared Linux host. All actions were the explicitly authored `wait` control.

The experiment measures deterministic world transitions, compact event/state serialization, and a full checkpoint built, serialized and atomically written with file fsync. Timing fields are retained per round; the original exact inputs and final checkpoints are preserved.

## Measurements

| Residents | Rounds | Checkpoint cadence | Wall s | CPU s | World step s | Checkpoint build + JSON s | Bytes rewritten MiB | Peak RSS MiB |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 12 | turn | 1.385 | 1.103 | 0.100 | 0.870 | 9.55 | 14.87 |
| 4 | 24 | round | 0.954 | 0.824 | 0.157 | 0.499 | 7.39 | 16.98 |
| 4 | 24 | turn | 4.300 | 3.838 | 0.273 | 3.012 | 36.00 | 16.93 |
| 8 | 12 | turn | 3.011 | 2.751 | 0.233 | 2.233 | 32.94 | 17.26 |
| 8 | 24 | round | 3.293 | 3.038 | 0.779 | 1.872 | 14.41 | 21.19 |
| 8 | 24 | turn | 18.011 | 16.396 | 0.716 | 14.558 | 125.52 | 21.05 |
| 16 | 12 | turn | 14.464 | 12.997 | 0.789 | 11.794 | 121.69 | 22.31 |
| 16 | 24 | round | 4.491 | 4.259 | 1.200 | 2.340 | 28.45 | 29.67 |
| 16 | 24 | turn | 55.114 | 50.847 | 1.781 | 48.325 | 466.45 | 29.39 |
| 32 | 12 | turn | 43.915 | 41.994 | 1.789 | 37.797 | 467.34 | 30.13 |
| 32 | 24 | round | 10.634 | 10.385 | 3.962 | 4.603 | 56.60 | 46.71 |
| 32 | 24 | turn | 416.926 | 249.140 | 8.701 | 384.500 | 1797.23 | 46.48 |

## Interpretation

Rebuilding and pretty-printing the complete growing history after every resident decision dominated this workload. At 32 residents and 24 rounds, world.step used 8.70 seconds of wall time, while checkpoint rebuilding plus JSON serialization used 384.50 seconds. The resulting 4.62 MB checkpoint was repeatedly rewritten for a cumulative 1.885 GB.

Writing the same full checkpoint once per round produced a byte-identical final checkpoint for every population. At 32 residents, cumulative rewritten bytes fell to 59.34 MB. The measured wall-time ratio was 39.21; the CPU-time ratio was 23.99. Shared-host contention means neither ratio should be treated as a precise general speedup estimate. Component work and byte counts identify the concrete repeated-history cost.

Round checkpoints require an independently durable event journal and verified prefix recovery for mid-round interruptions. This microbenchmark does not itself establish that recovery property; the society recovery regressions exercise it separately.

The wait policy becomes incapacitated and is not a social-performance success. These are execution/scaling measurements, separate from model-generated behavior and from the authored construction feasibility witness.

## Exact-byte custody

Each raw condition keeps inputs.json, rounds.jsonl and summary.json byte-for-byte. Its original hashes.sha256 is retained as original-hashes.sha256. The exact original latest_checkpoint.json is losslessly gzip-compressed with mtime=0; manifest.json binds both compressed and original SHA-256/size. Decompress before checking the original inventory. No raw source directory was modified.

The source snapshot matches every measured source-file SHA-256. source/world-source.bundle preserves the exact local source commit dbac07e8d8613a9d8d9ff83b2de5f70d3e1c532c with public main ad5075efe10321f70c7ab0f06937924c71b00709 as its prerequisite. Thus local execution remains recoverable even when integration uses a different commit SHA.

## Reproduce

From the exact source checkout, run each condition in a fresh process:

```bash
python3 scripts/society_world_benchmark.py --population 32 --rounds 24 --checkpoint-cadence turn --output NEW_OUTPUT_DIRECTORY
python3 scripts/society_world_benchmark.py --population 32 --rounds 24 --checkpoint-cadence round --output ANOTHER_NEW_DIRECTORY
```

Use populations 4, 8, 16 and 32; the turn-cadence baseline also includes 12 rounds. The script refuses to overwrite prior evidence. Single-host timing is descriptive; independent replications are needed for a stable performance estimate.

## Context metadata diagnostic

`diagnostics/resident-context-metadata.json` preserves the separate exact GGUF metadata inspection. It records declared context lengths of 128,000 for the LFM artifact and 2,048 for Sprocket Chat, plus the existing parser source hash. It starts no model worker and is not a generation or context-quality qualification. No model weights are included.
