# SOCIETY-002 cognitive interface and native custody handoff

Disposition: **Experimental research / Draft / HOLD.** This document records
software changes and their authored verification. The parent campaign supplies
the actual native model measurements and behavioral interpretation separately.

## Starting evidence and causal target

Intake source was `b33a4884cc5cae24f36dc9b864a9744ccc2c75d4` on the retained
`renaissance/synthetic-civilisations-001` branch. Its implementation and committed
longitudinal report are substantially ahead of the stale PR description. The
[longitudinal report](SOCIETY_LONGITUDINAL_RESULTS.md) records 936 model responses
across 21 societies: 917 strict parses, 19 capped Sprocket outputs, and 104 accepted
actions. The four-resident societies all reached incapacitation. Those historical
failures are unchanged.

The available interface already included compact instructions, compact memory
projection, native token budgeting, a shape grammar, observation-derived physical
menus, and a separately labeled physical-advice condition. The next experiment
therefore must not present those features as newly discovered or equate an
additional syntax pass with useful autonomy. Grounding and need maintenance remain
the concrete behavioral questions.

## Opt-in grounded presentation

`society.cognition.PROMPT_STYLES` now includes `grounded_v3`. Existing
`explicit_v1` and `compact_v2` remain available and retain their exact message
bytes. Six initial commons prompts spanning both old styles and all three
cognitive profiles were compared against the original source module. Their
message hashes are pinned in the new regression test.

The new style keeps the same projected current observation and selected memory
records. It adds a concise `grounding` object derived only from that **post-ablation
view**:

- The acting resident's ID and current location ID.
- Adjacent location IDs, other visible resident IDs, and local project IDs in
  separate fields.
- Renamed public limits describing consumption effects, needs growth, and damage
  thresholds, where those limits are actually present in the supplied view.

The brief never consults global world state, private recipient inventories,
future disruptions, model output, or a policy. It neither scores nor recommends
actions. Completed projects remain listed because pruning them would be an
additional intervention. Missing public limits remain missing. Its receipt binds
the exact projected view and derived brief, and lists the source path for every
copied value.

The instructions distinguish local ground stock from owned inventory and state
the required field meanings without example placeholder targets. They explicitly
request one JSON object and termination after its closing brace. This is a prompt
request, not a guarantee that the model will comply. The runtime's declared token
cap remains the enforcement boundary. There is no new output alias, index
interpretation, automatic retry, semantic repair, or substituted action. The
existing parser's optional whole-reply Markdown-fence removal remains the only
format repair.

This is a composite presentation intervention. It cannot establish which part of
the wording or brief caused any observed change. Dynamic physical menus and
shape grammars remain separate declared conditions, with their existing
authored-scaffolding interpretation.

## Context and continuity custody

Every prompt construction now records `retrieval.token_budget_trials`: the exact
message hash, character count, and observed native token count for each candidate
render, including candidates from which a whole optional memory was subsequently
dropped. The final projected observation, grounding brief, and complete offered
physical menu are never silently pruned. An irreducible over-budget prompt still
fails explicitly.

The brief consumes context and can change realized memory exposure. Comparisons
must inspect actual selected memory IDs and token-budget trials instead of
assuming an enabled-memory label means delivery occurred. Context limits and
model pins remain unchanged: Sprocket is bounded to its declared 2,048 positions;
the established LFM default remains 4,096. Suggested campaign reservations are
128 output tokens, at most 1,872 input tokens for Sprocket and 3,072 for LFM, subject
to the preregistered plan and native preflight measurements. These are budgets,
not newly claimed model capabilities.

## Native request and response custody

`ResidentLlamaAdapter` still owns the same SHA-verified resident llama.cpp process
and uses exact native template/token IDs for completion. The adapter now freezes
the caller's message containers before queueing, so later caller mutation cannot
change another actor's request or its retained evidence. The per-call message
hash is recorded. Schema overrides were already frozen independently and remain
so.

Native HTTP exchanges now carry `society-native-http-exchange-v2` receipts with
the exact canonical request body, its byte count and SHA-256, plus response bytes
in base64, response byte count and SHA-256, and a body-completeness flag. Valid
UTF-8 text is also retained for inspection. Invalid UTF-8, duplicate JSON fields,
numeric overflow, unpaired Unicode surrogates, malformed bodies, HTTP failures,
partial reads, and transport failures remain explicit evidence. Replacement text
does not replace the original bytes. A timeout continues to close the worker so
unseen native work cannot overlap a later logical turn.

A failed tokenizer also retains its successful template exchange, rendered prompt,
and attempted message snapshot in `ProtocolError.preflight_context`. The parent
runner preserves this context even when token preflight aborts prompt construction
before a generation request is made.

Completion token counts must be nonnegative native integers. Missing, boolean,
floating, negative, or string counts produce a protocol error while preserving
any actual returned text and the raw response. They are not coerced into an
apparently successful zero-token response. These checks improve auditability;
they do not improve or simulate model competence.

## Verification and integration

The focused verification passed 21 pre-existing cognition/parser tests, 14
pre-existing inference tests, eight resident-pool tests, and twelve new adversarial witnesses in
`tests/test_society_cognitive_completion.py`. The new tests cover historical prompt
identity, post-ablation grounding, no recommendation or hidden-state dependence,
exact per-candidate budget receipts, exact HTTP bytes, malformed native protocols,
partial transport custody, timeout cleanup, queued caller mutation, and invalid
token-count metadata. The independent parent custody verifier was also exercised
against real request-serialization code wrapped around explicitly authored fake
HTTP peers, including complete negative protocol records. A rewritten derived
action remains rejected even when its standalone text checksum is recomputed.

The specialist made no native generation claims from these authored fixtures.
No model pin, historical dataset, scenario, world rule, or action validator was
changed by this handoff. The parent owns the preregistered genuine-inference
campaign, independent prompt reconstruction, replay, checkpoint continuation,
complete unsuccessful histories, and final integrated report.

Files changed by this specialist are `society/cognition.py`,
`society/inference.py`, the new focused test, and this handoff. The existing
`parsing.py`, `affordances.py`, and `residents.py` were inspected and remain
unchanged.
