# Testing

<!-- Filled in by the bootstrap-project skill from repo evidence; refined by evolve-kit. -->

**Current state: no code, no tests, no test framework installed.** The approved stack
(SPEC §9.7) designates `pytest` (dev) + `ruff`; neither is installed because there is no
`pyproject.toml`/venv yet. All commands below are unverified placeholders for after scaffolding.

- Framework and how to run: `uv run pytest` (all), `uv run pytest tests/test_seg.py::test_notes_segmentation` (one) — unverified.
- Layout and naming: `tests/` mirroring `src/byline/` packages; behavior-level tests (manifest row for pair 01, tier validation, segmentation of a real notes file) — convention, not yet established.
- Fixtures/factories: use real corpus files (read-only) as fixtures where practical, e.g. pair 01 notes ("a prayer in gold" title-link case, SPEC §16); synthetic JSONL for schema tests.
- Required services: tests that hit an LLM must not run in CI-by-default; guard behind an opt-in marker (llama-server must be running separately).
- Deterministic-first: lexical/syntactic profile and alignment tests need no model; keep them model-free per SPEC §9.3.