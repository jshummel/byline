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
