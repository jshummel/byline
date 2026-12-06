# Lessons (project gotchas)
<!-- Short, specific, actionable. Each line should prevent a repeat mistake. -->

- System Python is 3.14 but SPEC pins 3.12 — always let uv manage the interpreter (`uv python pin 3.12`); never assume `python3` is the project interpreter.
- Byline detection in corpus articles is messy (case variants, `—`/`--` prefixes, some missing; only ~37/58 article files contain "LINDSEY WILSON" verbatim) — treat byline/authorship as a detection task, not a grep.
- Interviewee names can be misspelled inside the notes themselves (pair 01: header "Shackleford" vs body/article "Shackelford") — resolve names against the article text, not the notes header.
- Pair IDs are non-contiguous (01…85, 58 pairs) — always key off filename prefixes, never sequence assumptions.
- 2 of the 3 actx articles (pairs 84, 85) have "_wilson" in the filename but NO byline text in the body — actx authorship still unconfirmed; don't infer from filenames.
- Pair-01 notes contain pasted press-release boilerplate (lines 5–9) mixed with author shorthand — never treat every notes line as an author observation.
- `llama-server` is a local build at `~/Applications/projects/llama.cpp/build/bin/`, not on PATH — models must be started manually before any LLM-backed run.
- Lindsey's quote-integration idiom is mostly quote-FIRST with trailing attribution (`"…," he says` / `"…," says Shackelford`) — the inverted form puts the subject AFTER the verb, so subject extraction needs a forward-look fallback, not just nsubj-dep search.
- Article paragraph joins must handle title/byline lines with NO terminal punctuation and wrapped mid-paragraph lines — a naive "join unless blank line" rule over-merges; end `cur` after the title span.
- Q&A question prompts often continue past the "?" ("—Can I get a bio? Feel free to use bullet points.") and answers often END with a rhetorical "?" — classify both directions conservatively (interrogative + aux inversion; short fragments); a wrong prompt label never loses text.
- A span added to output AND kept in the paragraph accumulator silently duplicates its span_id — SQLite UNIQUE only catches it if you run the store; assert uniqueness in tests.
- (2026-12-05) All packages/models must live in `.venv`, never global-installed (user rule). spaCy models: `uv run python -m spacy download` installs into .venv, but `uv sync` prunes it unless pinned in pyproject — en_core_web_sm now pinned as a direct URL dep (needs `tool.hatch.metadata.allow-direct-references = true` for hatchling).
- (2026-12-05) 3 article files (30/84/85) have no title line — the lede is the first line, so segment "title" spans can be lede paragraphs. Guard long-candidate titles (>200 chars) in `_title_pattern`; don't trust `source_section == "title"` blindly.
- (2026-12-05) Nearest-neighbor checks must exclude the same pair's other side (article↔its own interview) or the top hit is trivially leakage; `cosine_nn` now takes `pair_ids` for this.
- (2026-12-05) Pair 30's article has no repeated n-grams → zero signature vector. Zero rows are valid (cosine 0); don't assert all-norms>0.
- (2026-12-06) `segments.jsonl` has `side` = interview|article only; the fine-grained role (author_shorthand, qa_answer, press header, question_prompt, paragraph, title, byline) is in `source_section` — filter on `source_section`, not `side` (cost a silent zero-alignment bug in step 3).
- (2026-12-06) Hand-made quality labels in the pair-01 experiment are generous human judgments — the article reworded quotes the notes called "near_verbatim" (ex_015 actual coverage 0.54). Don't treat hand labels as ground truth for automated classifiers; acceptance-test passage recovery + verbatim-level, not exact label equality.
- (2026-12-06) 6 QA-format pairs (05, 41, 51, 60, 69, 81 — includes holdout 81) have interviews whose answers are meta-advice with zero string overlap against their articles; extraction will legitimately produce thin/empty chains for them — the failures file must distinguish "no overlap" from "model failed".
- (2026-12-06) Some files already exist tracked from earlier phases (`.env.example`, `src/byline/align/__init__.py` empty placeholder) — `git status` before assuming a file is new; rewriting `.env.example` silently dropped `CORPUS_DIR` once.
- (2026-12-06) LLM-cited evidence spans need spot-checking, not just existence-checking: the taxonomy pilot's "fire metaphor" label cited spans that only said "That passion spreads" — the imagery was authored in the article, not in the notes. Existence ≠ content match; exemplars need a human read.
- 2026-12-06: LLM JSON replies drift on optional nested shapes (pair-01 `title_link` came back as a bare span id, twice) — normalize tolerated shapes in postprocess and feed pydantic ValidationError (not just custom errors) into the repair loop, instead of failing the pair.
- (2026-12-06) Span ids (`ex_NNN`, `pass_NNN`) are per-pair line numbers, NOT globally unique — any audit/join keyed on span_id alone silently mismatches (~938 false mismatches in the step-6 audit). Always key on `(pair_id, span_id)`.
- (2026-12-06) An empty `evidence: []` reply can be the model correctly refusing to fabricate over bad source data, not a prompt bug: pair 60's interview and article were about different theaters. When validation rejects empty evidence, inspect the source pair before tweaking prompts.

- 2026-12-06: manifest.jsonl `interviewee`/`venue`/`exhibition` hold literal "verify" placeholders on Phase 0-flagged pairs — label pairs by article title (segments.jsonl title span), never by interviewee field.
- 2026-12-06: extraction can cite the same span many times (pair 05: 24 citations → 2 unique spans, ×17 on one). Dedup at render time; never mutate derived chains for this — the calibration verdict judges parsimony.
