# Recovery qualification on a copied native society history

**Operational qualification / Experimental / Draft / HOLD. Zero new model
inference.** This deliberately damages a copy of existing native evidence, checks
exact prefix recovery, and resumes the remaining partial-round turn using an
explicitly human-authored `wait` control. It does not establish model-discovered
disruption recovery or add independent native measurements.

## Source and predeclaration

The original source is `long-v1-lfm-situated-104729` from dataset
`society-001-48128217766-lfm-situated-104729`, seed **104729**, population **4**.
Its 21 source-run files were checked against the original archive inventory
before the trial, then hashed again afterward. All remained unchanged.

The plan was saved before fault execution. Its SHA-256 is
`f870bb74bef86f465b2294921d449c364575d151fd1746b3df2a1e316d4a9048`.
It binds the exact qualification script, original run files, event-prefix choice,
expected prefix state, pending response, continuation policy, and frozen source.
The frozen implementation was read from Git commit
`a72e25bdefdcaf1acd26534f11ca867604bbaed3`, including the verification-only native
transport consistency hardening. `source-identity.json` identifies every copied
source file. No model weights were copied or loaded.

The prefix was selected as original events **1–3**, without selecting for action
success. Their authoritative receipts report:

| Event | Resident | Original result |
| ---: | --- | --- |
| 1 | `a04` | Rejected: insufficient local resource |
| 2 | `a03` | Accepted: move to orchard |
| 3 | `a01` | Rejected: location not reachable |

The copy retains those exact complete event frames, followed by the first **64
bytes** of original event 4 without its framing newline. The exact original
request journal is retained through the complete native response
`long-v1-lfm-situated-104729:q000004` for `a02`. That response remains evidence and
is never applied or reused. Original final-state and status derivatives are not
copied into the deliberately interrupted history.

## Observed qualification result

Recovery verified and restored the three complete events. The recovered state
equals the original event-3 state exactly, including memories, rejected attempts,
and already-acted residents. Its world SHA-256 is
`b58acf2ab91b73a5d545a6b24d6f9fcb4179700ec7bdee23e7a33cf4a743709c`.
The recovered checkpoint SHA-256 is
`d6615b4fcfe5dd0c74e23fd59ea5b3a53c9b2467018246719955d2830168cb9a`.

The full recovery report identifies one unapplied native response and the exact
64-byte unterminated event tail at byte offset **428532**. It records no inference,
no semantic repair, no reuse of the unapplied response, and no modification to its
input copy. The already-acted set is `a01`, `a03`, and `a04`; rejected attempts
correctly remain consumed turns.

The new run `qualification-real-prefix-wait-s104729` continues only `a02`'s
remaining turn with an authored `wait`, then advances the environment once. It
contains **one scripted-control action and one environmental transition**, with
zero new model calls. It completed and replayed exactly. The pending native
response proposed a gather action; the continuation does not substitute or reuse
that response. Its separate run header binds the original parent, recovered
checkpoint, plan, and frozen implementation source.

`result/result.json` contains the machine-readable outcome and complete
before/after original-file identities. `result/recovery/` contains the full
checkpoint and recovery report. `result/continuation/` retains the complete new
authored-control run, including prompts, response, validation, and replayable
state. These outputs are operational evidence, not a behavioural treatment effect.

## Lossless input custody and reproduction

The interrupted copy is stored in `result/interrupted-copy.tar.gz` with a member
inventory in `result/interrupted-copy-members.json`. The archive was read back and
every member hash matched its pre-recovery bytes. Its SHA-256 is
`cdd5f7cd31ecca97b5a0b389d0c603d63041902e0d72581c8ee416239e38a967`.
Packaging the copied original run prevents recursive analysis from discovering it
as a second independent run with the same native run identity.

To repeat the whole qualification using the original source-run directory,
write to a new output directory:

```bash
python3 -B reproduce.py \
  --plan plan.json \
  --source-run /path/to/original/long-v1-lfm-situated-104729 \
  --out /path/to/new-qualification-output
```

The script checks the frozen source and original-file hashes before proceeding,
uses a temporary copy for deliberate truncation, and refuses to overwrite its
result directory. Alternatively, extract the five archived input files into a
new directory and call the frozen `recover_run_checkpoint` implementation on that
directory, writing the checkpoint outside it. The temporary input path recorded
in the original recovery report is provenance for this execution, not a required
future location.
