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
