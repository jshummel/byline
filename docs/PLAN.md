# Plan: Phase 0 step 3 — format-adaptive segmentation with stable span IDs

Goal: Segment every interview (format-adaptive: Q&A blocks / line-based notes) and every article
(paragraph passages) into stable span-ID'd excerpts/passages, written to `data/derived/segments.jsonl`
+ a SQLite `spans` table (SPEC §11 Phase 0 step 3, §4.2 v1.2 offsets).
Out of scope: semantic `source_section` labeling beyond clear structural patterns (press_boilerplate vs
author_shorthand is a Phase 2 semantic pass), alignment (Phase 2), permissions sign-off (step 4),
spaCy/sentence segmentation (Phase 1), any LLM calls.

Approach: Pure-Python, deterministic (stdlib only — no new deps). Span IDs follow the pair-01
experiment convention: `ex_NNN` / `pass_NNN` where NNN is the source line number (verified:
`ex_015` ↔ notes line 15, `pass_008` ↔ article line 8). Q&A files segment on question lines
(`—...?` pattern): each question is a `question_prompt` excerpt, the following block is one
`qa_answer` excerpt. Notes files use non-empty lines as excerpt units, with `header` (leading block
before first blank line) and `question_prompt` (lines ending "?") labeled structurally; everything
else is `author_shorthand` (boilerplate detection deferred — press copy in notes is formal prose
indistinguishable from shorthand by regex without false positives; LESSONS: pair 01 boilerplate).
Articles segment on blank-line-separated paragraphs (corpus articles are one line per paragraph, so
passage number == start line); first line labeled `title` when a second line follows. Files with
`interview_format == "verify"` fall back to line-based segmentation + `format_uncertain` flag rather
than being skipped. Rejected: spaCy sentence segmentation (model not installed; Phase 1 owns it);
LLM-assisted segmentation (no llama-server; Phase 0 must be deterministic); separate DB-per-pair
(one `spans.db` is simpler and pairs are queryable via `pair_id` column).

Files to touch:
- src/byline/segment/segments.py — new: segmentation logic (interview qa/notes, article passages)
- src/byline/segment/store.py — new: SQLite writer + schema (stdlib sqlite3)
- src/byline/cli.py — add `segment` command (JSONL + SQLite outputs, `--dry-run`)
- tests/test_segments.py — new: behavior tests on real corpus fixtures (pairs 01 notes, 02 qa, article 01)
- data/derived/segments.jsonl — generated output
- data/derived/byline.db — generated SQLite
- docs/PLAN.md, docs/PROGRESS.md, docs/LESSONS.md — close-out

Risks / unknowns:
- Q&A question-line shape may vary beyond `—...?` (e.g. pairs 30/50/55/58 are format `verify`);
  fallback path + audit flags cover this, but a mis-split Q&A block is possible → spot-check summary stats.
- Notes header extent (how many leading lines are header) is heuristic: use the leading block up to
  the first blank line; mislabels are cheap (structural only, no meaning asserted).
- SQLite schema changes later need a migration note; keep schema minimal (span_id PK).

Steps:
- [ ] 1. Write src/byline/segment/segments.py + tests/test_segments.py (verify: `uv run pytest -q`)
- [ ] 2. Write src/byline/segment/store.py (SQLite schema + upsert writer) (verify: pytest)
- [ ] 3. Add `byline segment` CLI (verify: `uv run byline segment --dry-run` prints per-format stats)
- [ ] 4. Generate data/derived/segments.jsonl + data/derived/byline.db; sanity: pair 01 ex_015 text ==
  "Sending this stuff..." and article pass_008 == the "act of faith" passage (verify: jq/python check)
- [ ] 5. Close-out: full check (`uv run pytest` + `uv run ruff check .`), PROGRESS.md, LESSONS.md

Done when: `uv run pytest` + `uv run ruff check .` pass; segments.jsonl covers 58/58 pairs
(every pair has ≥1 interview excerpt and ≥1 article passage); span IDs stable and matching the
pair-01 experiment convention; corpus untouched (116 files); SQLite queryable by pair_id.