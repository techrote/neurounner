# DETECTIVE #103: Which words actually change the tool call?

**Disposition: offline diagnostic verified; not model qualification, Stage B, or game admission.** Draft [#149](https://github.com/techrote/neurounner/pull/149) and its frozen corpus were not changed. No model or tokenizer ran, no weights were downloaded, and no learner-final rows or private relevance material were opened or created.

## What was measured

A deterministic rule that reads inventory shape only earns **24/24 exact calls** on the committed #149 training selections, including all arguments. One visible asset is always a read; two visible assets are always a correlation, in their displayed order; zero assets plus one disclosed fictional terminal yields its one possible call. The rule never looks at the request. This does not establish what any trained model would do, nor measure the unmaterialized final. The same frozen recipe uses the same view builder for selection, so changing only case families/identifiers cannot, by itself, establish language grounding.

To isolate that confound, this lane generates **36 unsealed diagnostic rows** (six new invented case families, no terminals, three reads + three correlations per case). All six requests in a family get byte-identical inventory apart from the request itself. IDs are opaque, requests refer to item labels instead of raw IDs, and visible ordering rotates across families. Every row admits a single correct typed call. Case truth and hidden assets remain out of the model prompt. Correct calls go through the existing deterministic fictional authority; wrong/invalid calls are recorded and do not execute.

| Measurement | Result |
|---|---:|
| 004A archive-only shape rule, read / correlate / fictional probe | 8/8 / 8/8 / 8/8 |
| Original shape rule applicable on new inventory | 0/36 |
| Best fixed guess per inventory, tool family only | 18/36 |
| Best fixed guess per inventory, exact call | 6/36 |
| Hand-authored gold calls accepted by existing authority | 36/36 |
| New direct regression tests | 6/6 |
| Model inferences or optimizer steps | 0 |

The fixed-guess ceiling assumes independent row scoring with no model access to row IDs, row order, or answers. Use only the archived native `prompt` when a future inference run is approved; externally associate the ID with the response. Each family has three distinct exact reads and three distinct exact correlations. This is a public development diagnostic (including fixed templates), not an independent unseen final, test of intent beyond these contrasts, or substitute for production qualification.

## Reproduce

```sh
python -m unittest discover -s tests -p test_detective_scripter_grounding_control.py -v
python -m scripts.detective_scripter_grounding_control
# Optional: audit an already-local, checksum-matched copy of the public Stage-A training JSONL.
python -m scripts.detective_scripter_grounding_control --stage-a-archive /path/to/training.jsonl
# Emits native prompt + ID/digest; only the prompt is model input.
python -m scripts.detective_scripter_grounding_control --inputs
# Scores an already-local JSON object {row_id: raw_native_output}, one entry per row.
python -m scripts.detective_scripter_grounding_control --score-file /path/to/raw-responses.json
```

The scorer returns wrong/malformed rows plus output hashes, and hash-bound fictional authority receipts for accepted calls. It does not attest any invocation; preserve exact raw response files as evidence in any separately approved run.

## Evidence custody and next decision

- [Exact draft #149 source](https://github.com/techrote/neurounner/commit/c3e1557dda5c1dedfed8c739b124ae15aecfff39); [Stage-A offline CI](https://github.com/techrote/neurounner/actions/runs/40946800861) passed on that head. It is distinct from the six local Python 3.12.16 tests above, which copied byte-matching B3 and 001A authority sources from `main` and regenerated the frozen training archive against its expected SHA and manifest. The former verifies Stage-A preparations, not language grounding. The GitHub status of #149 remains draft/unmerged; this review addresses this one documented confound, not merge approval.
- Authority Git blobs: B3 runner `214c16301075113b51123db4afeca550b4226fb9`, B3 spec `b2a4eaff9194160d2afd5455c6d658d9434d90b0`, 001A `b10254b7de26a8df676a26c89b00c6ccb8b9829e`. The pinned built-in B3 golden case is read by the existing provenance loader only; the diagnostic never uses it as a case or prompt.
- Exact committed 004A training SHA-256 `a8ea42c3cd2344fcc285e35c98dfcf2745282fa5b7738e02722c820c0983e513`. New row objects `e427fc50a91d37d5da738cfa034f2296d0794e386333d04fc7e880b5b98ac71b`; ordered prompt-hash list `250bab0f2f2678055027bdd867a43eac07aa75b12da42a7079c609bc90a73aa9`; deterministic gold score/receipt objects `9f220085d1564768fb234c446ed777e628c5077c92bbe442c1ef9aaedaffe7e7` (canonical UTF-8 JSON before SHA-256).
- Treat a future original-recipe gain as **selection under a narrowed view**, not competence on richer ambiguous scenes. If authorized later, run same exact root and adapted endpoints on the same native prompts, randomizing evaluation order and retaining raw responses, and report exact vs prompt-blind ceiling separately. Expand to an independently locked richer suite before using any score for admission, keeping these public fixtures out of training/final. No Stage B ahead of Stage A review/merge, frozen optimizer/runtime/real tokenizer qualification, separate bounded execution approval, and post-adapter-hash custody.
