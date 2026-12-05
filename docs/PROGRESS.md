# Progress log (append-only, newest at bottom)

## 2026-12-05
- Done: Ran bootstrap-project. Kit filled in (AGENTS.md CONFIGURED; docs/ARCHITECTURE, CONVENTIONS, TESTING, SECURITY, DECISIONS). Verified: 116 corpus files = 58 pairs (each prefix exactly twice); uv 0.10.9 and a local llama-server build exist; no code/pyproject/git/CI exist yet.
- State: Spec-only repo (SPEC.md v1.1, build-ready). No scaffold, no dependencies installed, not a git repo.
- Next: Decide on `git init` + scaffold (pyproject/uv, SPEC §9–10), or run the SPEC §16 hand experiment on pair 01 first.
- Open questions: git init? Python 3.12 pin via uv (system python is 3.14)? Confirm actx authorship; locate/start llama-server models.

## 2026-12-05 (2)
- Done: Scaffolded project. uv sync on Python 3.12.16; SPEC §9.7 deps installed (openai, pydantic, pydantic-settings, spacy, numpy, typer, rich; dev: pytest, ruff). Created SPEC §10 layout; `byline.common.config` (pydantic-settings) + `byline config` CLI; 3 smoke tests passing; ruff check+format clean. Moved corpus to `corpus/arts-and-culture-feature-pairs/` per SPEC §10 (116 files intact, git-ignored). Standing rule: agent never commits/pushes (see DECISIONS).
- State: Scaffold complete and verified (`uv run pytest` → 3 passed; `uv run ruff check` → clean). Uncommitted — awaiting user commit.
- Next: SPEC §16 pair-01 hand experiment, then Phase 0 (corpus audit → manifest.jsonl).
- Open questions: spaCy model `en_core_web_sm` not yet downloaded (needed Phase 1; ~12 MB, ask first).

## 2026-12-05 (3)
- Done: SPEC §16 pair-01 hand experiment. Artifacts in `experiments/pair01-hand-experiment/` (FINDINGS.md, thought_chain_001.json, alignment_001.jsonl — all JSON-validated). Format classified: hybrid notes (header / press boilerplate L5-9 / question prompts / shorthand). 13 excerpt→passage alignments recorded, 7+ verbatim or near-verbatim. One `theme_extraction` thought chain built per §4.2 with per-element provenance tiers. `title_link` CONFIRMED: "A prayer in gold" verbatim at notes L19 → article title + L10 quote. Byline "LINDSEY WILSON" present (pair 01 author_confirmed).
- State: §16 validates schema + provenance tiering + notes-as-input. 5 schema gaps documented in FINDINGS.md §6 (evidence offsets, notes sub-types, speaker field, narrative tier, alignment tier).
- Next: user decision on folding gaps into §4.2 (schema change = ask first), then Phase 0 corpus audit → manifest.jsonl.
- Open questions: scaffold still uncommitted; llama-server model not located/started (not needed for hand work, needed for Phase 2+); spaCy model pending.

## 2026-12-05 (4)
- Done: (a) SPEC §4.2 schema revised to v1.2 — additive fields from pair-01 findings: evidence offsets/source_section/speaker, top-level alignments[], narrative_structure as tiered object; recorded in DECISIONS.md. (b) Phase 0 steps 1-2 complete: `src/byline/ingest/manifest.py` + `byline manifest` CLI; `data/derived/manifest.jsonl` = 58 rows. Audit: formats notes 35 / qa 19 / verify 4 (pairs 30, 50, 55, 58 need human look); article_complete 37 complete / 21 verify; author_confirmed 51/58 (missing: pairs 13, 26, 47, 68, 83, 84, 85); dates in 11/58 headers; sections a+c 55 / actx 3. Corpus untouched (116 files). 14 tests pass; ruff clean.
- State: manifest is the Phase 0 data foundation; interviewee/venue/exhibition deliberately `"verify"` (regex-unsafe; Phase 2 human/LLM pass). Phase 0 step 3 (segmentation w/ span IDs) and step 4 (permissions check) NOT done.
- Next: Phase 0 step 3 segmentation, or Phase 1 (needs spaCy en_core_web_sm — ask first). Permissions question (step 4) needs user answer.
- Open questions: actx articles for pairs 84/85 have "_wilson" in filename but no byline text — feeds the actx-authorship question; 21 articles need completeness verification.
