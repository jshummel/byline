# Conventions

<!-- Filled in by the bootstrap-project skill from repo evidence; refined by evolve-kit. -->
<!-- Only rules a linter can't enforce. Be concrete; include a tiny good/bad example for each. -->

No code exists yet, so these are grounded in SPEC.md decisions and will be enforced once code lands.

## Commits
- Conventional Commits, short subject line, e.g. `feat: scaffold project per SPEC §9-10`, `fix: ...`, `test: ...`, `docs: ...`. No multi-paragraph messages unless asked.
- The user commits and pushes (AGENTS.md rule 9); the agent only prepares work.

## Data boundaries (load-bearing, SPEC §8)
- `arts-and-culture-feature-pairs/` and `data/raw/` are read-only after creation.
  - Good: `byline normalize` writes cleaned text to `data/raw/01/article.txt`.
  - Bad: fixing a typo directly in the corpus file.
- Derived objects are regenerated, never hand-edited; fix the pipeline instead.

## Naming & IDs
- Pairs are identified by the 2-digit prefix (`pair_id: "01"`); filenames keep their existing names — reference via the manifest, don't rename.
- Span IDs are stable and stored (excerpts for interviews, passages for articles); derived objects reference span IDs, not offsets recomputed later.

## Provenance (SPEC §3.5, App. B)
- Every derived editorial element carries `tier` ∈ {author_documented, model_inferred, hypothesis} + confidence.
- Author's own notes ⇒ `author_documented`, even when the article only partially reflects it.
- Never silently merge tiers; an output may not assert a tier above its supporting evidence.

## Models & config
- LLM calls go through the `openai` client against `llama-server`; model choice lives in `.env`/`configs/`, never in code.
- Retrieval weights are config per query/writing type (SPEC §6.1), not hardcoded.
- Holdout pairs (Phase 5, 8–10 pairs) are marked `held_out: true` in the manifest and excluded from chain extraction.

## Prompts & experiments
- Prompts are versioned files under `prompts/`; record the prompt version in every experiment log under `experiments/`.
- Each experiment changes exactly one variable (ablation ladder A–D must stay cumulative and attributable).