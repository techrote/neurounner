# Bay Seventeen: Windows playtest and successor handoff

**Disposition: playable offline fixture; reviewable, not admitted for live cast or production.**

The original [draft #225](https://github.com/techrote/neurounner/pull/225) already had a useful case adapter, but had not been reconciled with current main. This successor retains all five draft commits through e232df322e4c2109e9466b439e9570e7c89976f9 and replays them onto main ad5075efe10321f70c7ab0f06937924c71b00709. The accepted 001A/003A/003C Python authorities and case JSON remain byte-identical.

## Results

| Check | Observed |
| --- | --- |
| Windows Python 3.12, original adapter at the new merge base | 35/69 passed, 34 authority drift errors. Working-tree CRLF was not the same byte stream as the pinned Git blobs. |
| Same devrig and Python after the fix | 72/72 passed. The three Git blobs and working-tree files match byte-for-byte; no hash bypass. |
| Case smoke | 2/2 mandatory leads, same canonical case digest (66292469cf712e1a3b18042b783bc23ae56c8b904e1ffe0433bdc1fbbf4978fa), zero optimizer steps. |
| Actual stdin CLI playthrough, no dialogue | Premature conclusion refused; inspection recovered both records; incorrect theory could be retried; correct conclusion resolved the case. |
| Authority regressions | Original session, actor-local projection, strict fictional grammar, denial, stale and tampered receipt rejection and separate evidence application tested. |

The pre-existing discrepancy between a CRLF working tree and Git bytes is corrected at checkout for exactly three assets. No normalization is applied in the bridge. Only the player adapter defines notebook/choice presentation; it reads validated source-pinned state and leaves case truth untouched. The original fixture includes a testimony and a public-record route per mandatory clue; testimony may suggest exploration but cannot establish truth. The tested guaranteed route requires neither testimony nor script.

## Still open

This is not a graphical game integration, a live model or fine-tuning result, a persistent multi-process session service, or a cast-quality decision. The later no-training #176 campaign and original Stage-D scripter competence must be assessed independently. CI is configured for Ubuntu and Windows; inspect exact-head jobs before any merge. No merge is requested by this patch.
