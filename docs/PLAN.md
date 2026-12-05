# Plan: SPEC §4.2 schema revision (v1.2) + Phase 0 corpus audit

Goal: Fold the 5 schema gaps found in the pair-01 hand experiment (FINDINGS.md §6) into SPEC §4.2,
then build `data/derived/manifest.jsonl` covering 100% of 58 pairs (SPEC §11 Phase 0 steps 1–2).
Out of scope: segmentation (Phase 0 step 3), permissions sign-off (step 4, user decision),
normalized copies in data/raw/ (not needed — corpus is already UTF-8), any LLM calls.

Approved by user in conversation 2026-12-05 ("complete both ... and then Phase 0").

Approach: Schema changes are additive fields only (offsets, speaker, source_section,
narrative_structure.tier, alignments block) — no restructuring. For the manifest, a deterministic
Python module `src/byline/ingest/manifest.py` + `byline manifest` CLI command: parse pair files,
classify format heuristically (filename hints + content shape), detect byline/completeness, extract
header metadata where a clear pattern exists, and mark everything else `"verify"` rather than
guessing. Rejected: LLM-assisted extraction (no llama-server running; Phase 0 acceptance does not
require it) and hand-editing JSONL (not reproducible).

Files to touch:
- SPEC.md — §4.2 schema + version header v1.2, DECISIONS note
- docs/DECISIONS.md — record approved schema revision
- src/byline/ingest/manifest.py — new: pair scan, format classify, manifest row builder
- src/byline/cli.py — add `manifest` command
- tests/test_manifest.py — new: format classification + completeness heuristics on fixtures
- data/derived/manifest.jsonl — generated output (58 rows)
- docs/PROGRESS.md, docs/LESSONS.md — close-out

Risks / unknowns:
- Pair numbering is non-contiguous (58 pairs, numbers to 59) — derive pair_id from filename, not sequence.
- Interviewee/venue/extraction heuristics vary wildly across notes files → emit `"verify"` when unsure.
- `article_complete` is a heuristic verdict; byline-missing articles get `"verify"`.

Steps:
- [x] 1. Edit SPEC.md §4.2 (schema fields + prose); bump version to v1.2 (verify: read diff; ruff n/a)
- [x] 2. Record decision in docs/DECISIONS.md (verify: file updated)
- [x] 3. Write src/byline/ingest/manifest.py + CLI command (verify: `uv run byline manifest --help`)
- [x] 4. Tests for classify/complete heuristics (verify: `uv run pytest -q`)
- [x] 5. Generate data/derived/manifest.jsonl (verify: 58 rows, every row has format + article_complete verdict, corpus untouched: `git status`/checksums n/a — corpus is untracked, verify via file count 116)
- [x] 6. Close-out: full check, PROGRESS.md, LESSONS.md

Done when: `uv run pytest` + `uv run ruff check .` pass; manifest.jsonl has 58 rows each with a
format class and article_complete verdict; SPEC §4.2 v1.2 in place; corpus file count still 116.