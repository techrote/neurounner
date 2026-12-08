# SOCIETY-001 recovery qualification — 8 December 2026

**Experimental research / Draft / HOLD. Zero new model inference.**

This durable dataset preserves all 49 files of the completed real-history recovery
qualification byte-for-byte. It verifies operational persistence after a deliberately
torn copy of existing native evidence, then completes the remaining partial-round
turn using an explicitly human-authored control.

## What was qualified

The input derives from `long-v1-lfm-situated-104729` in
`society-001-48128217766-lfm-situated-104729`, seed 104729 and population 4. The copy
retains original events 1–3: one accepted action and two rejected proposals. It then
contains a 64-byte unterminated fragment of event 4 and the complete journaled native
response for that unapplied turn. The recovery system restores the exact original
prefix state, reports both the torn tail and unapplied response, and reuses neither.
All 21 original source-run files remained unchanged.

The separately identified continuation `qualification-real-prefix-wait-s104729`
contains **one authored wait action and one environmental transition**. It resumes
only `a02`; the three residents whose original attempts were already recorded are
not allowed to act twice. This continuation replays exactly.

Four historical native responses are preserved as copied evidence: three in the
complete prefix and one journaled but unapplied response. They are **zero new
native calls** and are not independent behavioural observations. The manifest has
one primary run, the authored continuation. The copied original run metadata is
inside a lossless tar archive, preventing automatic discovery as a duplicate model
run. No model-discovered disruption recovery or new autonomous competence is claimed.

## Evidence and reproduction

- [Original qualification report and reproduction route](raw/qualification/README.md)
- [Predeclared fault plan](raw/qualification/plan.json)
- [Machine-readable result](raw/qualification/result/result.json)
- [Complete recovery report](raw/qualification/result/recovery/checkpoint.json.recovery.json)
- [Recovered checkpoint](raw/qualification/result/recovery/checkpoint.json)
- [Lossless interrupted input copy](raw/qualification/result/interrupted-copy.tar.gz) and [member hashes](raw/qualification/result/interrupted-copy-members.json)
- [Authored continuation header](raw/qualification/result/continuation/run.json)
- [Frozen implementation identity](raw/qualification/source-identity.json)
- [Exact 49-file promotion map](provenance/qualification-file-map.json)
- [Derived summary](compiled/qualification-summary.json)

From the repository root:

```sh
python -m society verify datasets/society-001-recovery-qualification-20261208/raw/qualification/result/continuation
python scripts/society_verify_committed_dataset.py --ref HEAD --dataset datasets/society-001-recovery-qualification-20261208
```

The first command checks authoritative replay without model inference. The second
reads the inventory and all dataset bytes from Git, independently of the checkout.
The frozen qualification script can reproduce the test into a new directory using
the original source run; see its preserved report for the complete command.

## Filing and lineage

`raw/qualification/` is the unchanged completed qualification bundle, including
its original source snapshots, prompts, exact copied native input, recovery report,
checkpoint and control continuation. `compiled/` contains an additional derived
summary. Provenance links the source dataset, original native execution commit,
qualification implementation commit, predeclared plan, file identities and counts.
The outer hash inventory covers every durable file except itself, including the
qualification bundle's original inventory. No existing dataset, training record,
protected holdout, model pin or raw source history was modified.
