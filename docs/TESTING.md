# Testing

**State as of 2026-12-06:** pytest + ruff installed via uv dev group. Verified run:
**399 passed / 6 skipped** (~10 s), `ruff check .` clean across the package.

- Framework: pytest (dev dep) + ruff (lint/format). Config lives in `pyproject.toml`
  (`testpaths = ["tests"]`).
- Commands (all verified):
  - All: `.venv/bin/pytest` (or `uv run pytest` when the lockfile resolves offline)
  - One: `.venv/bin/pytest tests/test_retrieval_store.py::test_name`
  - Lint/format: `.venv/bin/ruff check .` / `.venv/bin/ruff format .`
- Layout: `tests/test_<module>.py` mirroring `src/byline/` modules (e.g.
  `test_retrieval_hybrid.py` ↔ `retrieval/hybrid.py`); 27 test files at Phase 6 close.
- Fixtures: real corpus files (read-only) used via normalized `data/` artifacts where
  practical; synthetic JSONL for schema tests.
- Live-LLM tests: gated behind `BYLINE_LIVE=1` — the 6 skipped tests in a normal run.
  Without the env var, LLM/embedding interactions are mocked (httpx mock transport in
  `common/llm.py`).
- Deterministic-first: lexical/syntactic hashing, alignment, schema, and retrieval-scoring
  tests need no model (SPEC §9.3); only live tests touch servers.
- Full check before "done": `ruff check .` + `pytest` must both pass — report real output, never a guess (AGENTS.md rule 5).