# Neurounner completion checkpoint · 2026-12-06

Scope: [DETECTIVE-001 #103](https://github.com/techrote/neurounner/issues/103), [STORY-001 #43](https://github.com/techrote/neurounner/issues/43), and [VILLAGE-001 #9](https://github.com/techrote/neurounner/issues/9). This is a checkpoint and test handoff, not a parent-issue closure or permission to merge, spend, train, or promote a cast.

## Read or play now

- **Read:** [The Shift That Kept Turning](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/datasets/story-001-v2/compiled/story.md). One 3,057-word Sprocket story, with its exact accepted bytes untouched.
- **Play from the candidate:** [Bay Seventeen, offline edition](https://github.com/techrote/neurounner/pull/261). From the candidate checkout, use the [player recipe and measured report](https://github.com/techrote/neurounner/blob/617790951d4872b2bde774e831bdac51becff347/experiments/detective-001e/PLAYTEST_REPORT.md). This is a playable CLI case with fixture dialogue; it is not a live model game or engine port.

## Delivery and admission

| Scope | Evidence available | What this does not establish |
|---|---|---|
| #43 Story | Canonical edition merged via [#44](https://github.com/techrote/neurounner/pull/44). New [reader and evidence handoff #259](https://github.com/techrote/neurounner/pull/259) verifies 108/108 archive hashes, 5/5 original source files, and the exact three deleted paragraphs from the pre-audit provider draft. The canonical digest remains `e9f010b40d81ab55e0a65c2b331284e5245c272f4142e4bb9558f467135d570f`. | No rewrite or new provider run; the document-only candidate is still Draft. |
| #103 Offline case | [#261](https://github.com/techrote/neurounner/pull/261) is the clean successor to #225, with a notebook, adjudicated ending, real no-dialogue CLI path and a narrowly scoped LF checkout fix. Windows devrig: historical 34 errors in 69 tests from checkout bytes; corrected 72/72 passing, including both mandatory clues and the no-dialogue ending. The case and pinned authority blobs did not change. | This is not full Stage E live game integration. See exact-head [CI](https://github.com/techrote/neurounner/actions/runs/47700456068) before admission. |
| #103 Cast | [#176's 144-generation run](https://github.com/techrote/neurounner/actions/runs/40974067617) completed. All 144 responses are durably retained; mechanical screen 144/144, with zero optimizer or judge steps. [#260](https://github.com/techrote/neurounner/pull/260) records custody and the next reviewer action. | Latest evidenced result has **0/144 human fun scores**. No cast shortlist or production admission. #121's objective relevance gate was **retired**, not passed. Do not re-run the 144; use the original private reviewer kit. |
| #103 Fictional scripter | [#149](https://github.com/techrote/neurounner/pull/149) is the original Stage A draft. Its archived [offline CI](https://github.com/techrote/neurounner/actions/runs/40946800861) is evidence for that pinned head only. Fictional dialogue, typed proposals, and deterministic world authority stay separate. | No optimizer authorization, no genuine operational cyber actions, and no claim that the model reliably understands the player's evidence requests. |
| #9 Village | All 36 artifacts are retained; D–F evidence is on main. [E readback](https://github.com/techrote/neurounner/blob/498cbfb8caed6e962ee4dd7af951aa34281352e6/experiments/village-001/qualification-20261119/review/COMPLETION.md): 14/36 members passed all individual checks, below 30 required. [F readback](https://github.com/techrote/neurounner/blob/ad5075efe10321f70c7ab0f06937924c71b00709/experiments/village-001/diagnostic-20261119/review/COMPLETION.md): exactly zero mean relevance gain. | Completed experiments are not a usable-village pass. The next fixed BASE/C seen-example diagnostic is exploratory, not another E final. Preserve all failures and sealed evaluation data. |

## Decision and verification order

1. Review the pinned story handoff without changing accepted story bytes.
2. Review the offline case's exact-head Windows/Linux CI and no-dialogue workaround before considering admission. Preserve untrusted dialogue, mandatory independent physical clue routes, typed fictional operations, and replay hashes.
3. For the cast, send only the original reviewer-only ZIP to a human who has not seen the identity-labelled archive. Return ratings JSON, freeze and witness the hash, then follow the existing authorized reveal protocol. The custodian handoff is **not** blind-review material.
4. Treat Village BASE/C diagnostics and scripter experimentation as distinct. No population retraining, model-judged replacement for human ratings, holdout reuse, or permission expansion. Before any optimizer run, verify exact tool/runtime, original Stage A acceptance and a separately approved resource envelope.
