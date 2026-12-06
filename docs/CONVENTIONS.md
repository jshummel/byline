# Conventions

<!-- Only rules a linter can't enforce. Be concrete; include a tiny good/bad example for each. -->

Enforced in practice since Phase 0; all examples below are real rules the code follows.

## Commits
- Conventional Commits, short subject line, e.g. `feat: ...`, `fix: ...`, `docs: ...`. No multi-paragraph messages unless asked.
- The user commits and pushes by default; the agent commits/pushes only on the user's explicit instruction (AGENTS.md rule 9, amended 2026-12-06).

## Data boundaries (load-bearing, SPEC §8)
- `corpus/arts-and-culture-feature-pairs/` and `data/raw/` are read-only after creation.
  - Good: `byline normalize` writes cleaned text to `data/raw/01/article.txt`.
  - Bad: fixing a typo directly in the corpus file.
- Derived objects are regenerated, never hand-edited; fix the pipeline instead.

## Naming & IDs
- Pairs are identified by the 2-digit prefix (`pair_id: "01"`); filenames keep their existing names — reference via the manifest, don't rename.
- Span IDs are stable and stored (excerpts for interviews, passages for articles); derived objects reference span IDs, not offsets recomputed later.
- Removed data stays removed: pair 60 was deleted as bad data (2026-12-06) — do not re-add it.

## Provenance (SPEC §3.5, App. B)
- Every derived editorial element carries `tier` ∈ {author_documented, model_inferred, hypothesis} + confidence.
- Author's own notes ⇒ `author_documented`, even when the article only partially reflects it.
- Never silently merge tiers; an output may not assert a tier above its supporting evidence.

## Models & config
- LLM calls go through the `openai` client against `llama-server`; endpoints/models live in `.env` (git-ignored) with defaults in `src/byline/common/config.py`, never hardcoded at call sites.
- Retrieval weights are config per query/writing type (SPEC §6.1), not hardcoded — `configs/retrieval_weights.json`.
- Holdout pairs (`configs/holdout.json`: 06 28 33 53 59 63 75 81) are excluded from chain extraction, the retrieval store, context assembly, and demos.
- Thinking-off on the chat server requires BOTH `enable_thinking:false` and `reasoning_effort:off` per request (one alone → HTTP 500).

## Prompts & experiments
- Prompts are versioned files under `prompts/` (`base.md`, `condition_b/c/d.md`); record the prompt version in every experiment log under `experiments/`.
- Each experiment changes exactly one variable (ablation ladder A–D must stay cumulative and attributable).

## Copyright (SPEC §13 #6)
- Nothing that publishes corpus text leaves the repo; generated outputs are git-ignored. Check quotes against this before any commit that would go public.