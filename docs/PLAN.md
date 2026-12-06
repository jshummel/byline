# Plan: Phase 1 — Normalization, parsing, and lexical + syntactic style profiles (SPEC §11 steps 5–7, §3 Layers 1–2, §6.3)

Goal: Turn the 58-pair corpus into (a) normalized text in `data/raw/`, (b) spaCy-parsed sentence/token data,
(c) per-document and corpus-wide style profiles for Layer 1 (lexical) and Layer 2 (syntactic) stored under
`data/derived/style/`, and (d) deterministic structural vectors (§6.3: hashed POS-ngram and signature-gram
bags) in `data/indices/` — the model-free retrieval substrate for RQ1.

Out of scope: thought chains (Phase 3), embeddings (Phase 4), retrieval evaluation (Phase 5), narrative
layer (Layer 4), any LLM calls, any change to `corpus/` (read-only).

Approach: Reuse the existing ingest/segment modules as the pattern: a small pure-python extractor module per
layer + a store module + CLI commands, each step tested against pair 01 first. spaCy `en_core_web_sm` parses
article text and interview `author_shorthand`/`qa_answer` lines (segments already identify span roles).
Style features are computed from parsed spans only — no heuristics on raw bytes beyond normalization.
Rejected: computing features on the fly at query time (spec wants persisted profiles + vectors);
transformer-based features (violates §9 stack gate; §6.3 explicitly wants model-free vectors first).

Files to touch:
- `src/byline/ingest/normalize.py` (new) — corpus → `data/raw/` normalized copies (BOM, line endings, CRLF)
- `src/byline/parse/spacy_parse.py` (new) — run en_core_web_sm over documents; persist sentence/token POS/dep data
- `src/byline/style/lexical.py` (new) — Layer 1: freq/distribution, TTR, verbs/adjectives, signature n-grams,
  formality markers, title-pattern ("Metaphor: literal") detection
- `src/byline/style/syntactic.py` (new) — Layer 2: POS sequences, sentence-length dist, subordination,
  active/passive, sentence openings, quote-integration idioms (attributions around direct quotes)
- `src/byline/style/store.py` (new) — write profiles to `data/derived/style/*.json` + vectors to
  `data/indices/` (numpy)
- `src/byline/cli.py` — `normalize`, `parse`, `style-profile`, `build-vectors` commands
- `tests/test_normalize.py`, `tests/test_lexical.py`, `tests/test_syntactic.py`, `tests/test_vectors.py` (new)
- `pyproject.toml` — numpy already present; no new deps expected

Risks / unknowns:
- Passive-voice detection via spaCy deps is approximate (aux:pass) — validate on a few sentences by hand.
- 58 small docs → corpus-wide profiles may be noisy; per-document profiles are the unit of record, corpus
  aggregates are summaries only.
- spaCy parse time on ~100k words: seconds-to-a-minute; fine.

Steps:
- [x] 1. `normalize` command: copy corpus files to `data/raw/` with BOM stripped + LF endings, manifest of
      original→normalized paths (verify: 116 files written; `diff` of a sample pair shows only line-ending deltas)
- [x] 2. `parse` command: spaCy-parse all interviews + articles into `data/derived/parse/` (one JSONL per doc:
      sentence, tokens, POS, deps) (verify: 116 JSONL files; pair 01 article sentences have POS tags)
- [x] 3. `style/lexical.py` + tests on pair 01 (verify: profile JSON has TTR, top verbs/adj, signature n-grams;
      "Metaphor: literal" title detected where present)
- [x] 4. `style/syntactic.py` + tests on pair 01 (verify: quote-integration idioms surface actual attributions
      from pair 01's article; sentence-length stats plausible)
- [x] 5. Corpus-wide run: profiles for all 58 articles (+ interview shorthand docs) (verify: 58 profile JSONs;
      spot-check 3 pairs against manual reading) — 2026-12-05: 116 article + 116 interview profiles (232);
      pairs 01/42/85 hand-checked. Bug found+fixed: pairs 30/84/85 have no title line (lede is first line),
      segmenter labeled it a title span; `_title_pattern` now guards >200-char candidates as `no_title` +
      `suspected_lede: true` (real headlines run ≤117 chars in this corpus).
- [x] 6. `build-vectors`: hashed POS-ngram bags + signature-gram bags → numpy matrices + id maps in
      `data/indices/` (verify: nearest-neighbor of each article returns a plausible same-genre article;
      self-similarity = 1) — 2026-12-05: `pos_ngrams.npy` + `signature_ngrams.npy` (116×1024 float32,
      L2-normalized, blake2b signed hashing) + JSON row maps. All 58 articles self-similarity = 1; NN
      spot-checks plausible (01 Kimbell ↔ 51 Kimbell/63 Amon Carter; 42 Teatro Dallas ↔ 60 Latinx theater
      0.732 / 28 Teatro Dallas 0.559). `cosine_nn` excludes same-pair rows (leakage guard). Pair-30 article
      has zero signature n-grams → legitimately all-zero row. Plan's "quote-integration channel" wording
      folded into the two SPEC-mandated stores (§9.3); a quote-integration vector channel can be added in
      Phase 4 if RQ1 needs it.
- [ ] 7. Full check + closeout: `uv run ruff check . && uv run pytest -q`, update PLAN/PROGRESS (verify: clean)

Done when: all steps ticked; `uv run ruff check .` and `uv run pytest -q` pass; `data/derived/style/` has 58
article profiles; `data/indices/` has the two vector stores; corpus untouched (`git status` on corpus dir clean);
work left uncommitted for user review.