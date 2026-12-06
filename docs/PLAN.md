# Plan: Phase 2 — Cognitive layer: taxonomy, alignment, thought-chain extraction (SPEC §11 steps 8–11, §3 Layer 3, §4)

Goal: Build the thought-chain library for all **non-holdout** pairs: a trimmed editorial-operation taxonomy,
per-pair passage alignments (string + LLM-asserted semantic), and per-pair thought chains conforming to schema
§4.2 v1.2 with provenance tier + confidence on every element — extracted via the **shared** llama-server
(127.0.0.1:1234, DECISIONS 2026-12-06) — plus a human-calibration sheet for ~10 pairs (RQ2 gate).

Out of scope: embedding-based semantic alignment (Phase 4 — no VRAM for the embedding server yet; semantic
alignment here is LLM-asserted, tiered `model_inferred` until string-verified); narrative templates (Phase 3);
**any extraction from holdout pairs** (Phase 5 rule, hard); generation/eval; corpus mutation; new deps.

Approach: Deterministic string alignment first (normalize smart quotes/case → difflib ratio → match-quality
buckets verbatim/near_verbatim/paraphrase/thematic), reusing existing span IDs from `segments.jsonl`. Per-pair
LLM extraction gets (author_shorthand/qa_answer spans, aligned passages, full article) and must emit §4.2 JSON,
validated by a new pydantic schema; thinking **off** per request (spike recipe: `enable_thinking:false` +
`reasoning_effort:off`), with generous `max_tokens` fallback if quality demands it (decided in step 5 by
comparing against the pair-01 gold chain). Pair-01's hand experiment (`experiments/pair01-hand-experiment/`)
serves as the few-shot gold exemplar. Taxonomy is trimmed from an open-label pilot, not assumed. Rejected:
embedding semantic alignment (needs 2nd server, deferred); one-shot corpus extraction without taxonomy pilot
(unvalidated labels); auto-accepting model output without calibration (RQ2 gate).

Holdout: 8 pairs chosen deterministically (random, recorded seed) **before** any extraction, user-approved,
listed in `configs/holdout.json`; extraction asserts they are excluded.

Files to touch:
- `.env` (new, git-ignored) + `.env.example` — `LLAMA_BASE_URL=http://127.0.0.1:1234/v1`, `LLAMA_MODEL=<GGUF path>`
- `src/byline/common/llm.py` (new) — OpenAI client factory + `chat_json()` helper (thinking-off kwargs,
  timeout, JSON-fence strip, retry-once-on-bad-JSON, typed errors that surface connection failures)
- `configs/holdout.json` (new) — 8 holdout pair ids + seed + rationale
- `src/byline/align/string_align.py` (new) — excerpt×passage alignment → `data/derived/alignments.jsonl`
- `configs/editorial_taxonomy.json` (new) — trimmed operation taxonomy w/ definitions + corpus exemplars
- `src/byline/editorial/schema.py` (new) — pydantic model of §4.2 v1.2 (incl. v1.2 additive fields)
- `src/byline/editorial/extract.py` (new) — per-pair extraction prompt + validation + persistence
- `src/byline/cli.py` — `llm-ping`, `align`, `extract-chain`, `calibration-sheet` commands
- `tests/test_llm.py`, `tests/test_string_align.py`, `tests/test_editorial_schema.py`,
  `tests/test_extract.py` (new; live-server tests marked and skipped unless `BYLINE_LIVE=1`)
- `outputs/review-phase2-calibration.md` (generated, git-ignored) — step 11 sheet

Risks / unknowns:
- Thinking-off caused one 15.7s outlier in the spike (slot-cache churn?) — keep kwargs identical across calls;
  measure per-call latency in step 6; if pathological, switch to thinking-on + max_tokens≥4096.
- Model JSON validity: pydantic + retry-once; failures are recorded in a failures file, never silently dropped.
- Alignment thresholds are guesses until validated — step 3 verifies against pair-01's 13 hand alignments.
- 3 articles have no title span (30/84/85 lede-as-title, LESSONS) — alignment/extraction must not assume a title.
- Shared-server contention will slow the harness during the ~50-pair run (user accepted; batch ~1 call/pair).
- Holdout choice is a research decision — user approves the 8 pairs in step 2.

Steps:
- [x] 1. LLM client + config: `.env`/`.env.example`, `common/llm.py`, `byline llm-ping`, mocked tests
      (verify: `byline llm-ping` → real PONG; `pytest` green with mocks, no server needed)
      — 2026-12-06: done; live ping PONG 0.8s; BYLINE_LIVE=1 suite 12/12; mocked 76 pass.
- [x] 2. Holdout selection: deterministic 8/58 pick, seed + list recorded in DECISIONS.md +
      `configs/holdout.json` (verify: file validates; disjoint from a dry-run extraction pair list) — **user approves**
      — 2026-12-06: done; pairs 06 28 33 53 59 63 75 81 (seed 20261206); user-approved; DECISIONS entry written.
- [x] 3. String alignment: normalize + difflib over interview first-class spans × article passages, all 58 pairs →
      `data/derived/alignments.jsonl` (verify: pair 01 recovers the hand experiment's alignments incl. the
      near-verbatim ex_015→pass links; corpus-wide match-quality distribution plausible; holdout pairs aligned
      is fine — alignment is not chain extraction)
      — 2026-12-06: done; `align/string_align.py` (5-gram index + SequenceMatcher coverage ladder) +
      `byline align` → 6,696 alignments (46 verbatim / 841 near / 3,723 paraphrase / 2,086 thematic).
      Pair-01 acceptance test reproduces all 13 hand alignments; string method is honestly stricter than
      generous hand labels (ex_015: hand near_verbatim, actual coverage 0.54). 6 QA-format pairs
      (05 41 51 60 69 81) have zero overlap — legitimate: their answers are meta-advice, not article
      content; extraction (step 6) must handle their thin chains via the failures file.
- [x] 4. Taxonomy pilot: open-label editorial operations on 5 diverse pairs (museum/casting/theater/actx/qa-format),
      trim/merge §3's ten ops on evidence → `configs/editorial_taxonomy.json` + one-line rationale per change
      (verify: every pilot label maps to a taxonomy op; each op has ≥1 exemplar span id)
      — 2026-12-06: done; pairs 01/42/84/85/05 open-labeled (30 labels, ~10s/pair, thinking off). Taxonomy v1.0:
      6 SPEC ops kept (theme_extraction widened to metaphor adoption; generalization absorbs detail-elevation;
      tension_identification extended to sourced-opening tension) + 2 NEW (selective_compression 6 labels,
      contextual_framing 5 labels) + 4 dropped (contradiction_discovery, causal_reconstruction,
      implication_discovery, counterargument — 0/30 pilot labels; revival rule: step-6 'other' bucket).
      Verified: 30/30 pilot labels mapped exactly once; all exemplar spans exist pair-matched in segments.jsonl.
- [x] 5. Schema + extraction module: pydantic §4.2 v1.2; `byline extract-chain --pair 01`; run on pair 01
      (verify: chain validates; operation + central_theme agree with the gold hand chain; notes-derived evidence
      carries `author_documented`; decide thinking-off vs on and record in PROGRESS)
      — 2026-12-06: done; `editorial/{schema,extract}.py` + `byline extract-chain`. Pair-01 zero-shot
      thinking-off run: 18.9s, no repair round; operation MATCH; all 6 gold evidence spans recalled
      (precision 0.32, over-cites); theme semantically equivalent; title_link exact. Evidence tiers forced
      author_documented by backfill (SPEC §3.5). DECISION: thinking-off for step 6 (PROGRESS 2026-12-06 (5)).
      +36 tests → 123 pass; live pair-01 test green under BYLINE_LIVE=1.
- [x] 6. Corpus extraction run: all non-holdout pairs → `data/derived/thought_chains.jsonl` + failures file
      (verify: every chain validates; zero holdout pairs present; spot-check 3 pairs vs manual reading;
      report operation distribution + tier counts + mean latency)
      — 2026-12-06: done; `run_corpus_extract` resumable batch (`byline extract-chain --all`), thinking off,
      few-shot exemplar = pair-01 gold chain. 49 chains (+ pair 01 zero-shot kept); 49/49 re-validate;
      0 holdout ids; ops: narrative_synthesis 26, theme_extraction 13, selective_compression 6,
      tension_identification/contextual_framing/pattern_recognition 1; obs/interp tiers 100 author_documented
      / 247 model_inferred; mean latency 23.6s; 7 repair rounds; spot-checks 42/85/05 match manual reading.
      Pair 60 failed (`evidence: []` twice) → root-caused as corpus mispairing → removed from corpus and
      `data/raw/` (user-approved; DECISIONS 2026-12-06 pair-60); derived artifacts regenerated (57 pairs).
      Evidence-text audit: 984/984 spans match segments.jsonl exactly (pair-aware key).
- [x] 7. Calibration sheet (step 11 prep): `outputs/review-phase2-calibration.md` for ~10 stratified pairs
      (incl. pair 01) with per-element checkboxes + agreement rubric (verify: sheet renders, every chain element
      reviewable; agreement computable after user verdicts)
      — 2026-12-06: done. `src/byline/editorial/calibration.py` + `byline calibration-sheet` (generate / `--score`).
      Deterministic stratified selection by (operation × interview_format), smallest strata first, pair 01 forced:
      01 02 04 05 09 46 54 64 82 85 (all 6 ops; 4 qa / 6 notes; 116 scored elements: op, theme, evidence
      sufficiency as one set-level verdict, each obs/interp, narrative, title). Relationships/alignments render
      as unscored context; headers use article titles from segments (manifest `interviewee` is a "verify"
      placeholder for flagged pairs). `--score` computes agreement = (agree + 0.5·partial)/(verdicts);
      unchecked elements count as unanswered (reported, exit 0); ambiguous (2+ boxes) = gap, exit 1.
      Rendering dedups repeated citations with ×N (pair 05 cites only 2 unique spans 24 times — surfaced
      for the user's evidence verdict, data not mutated). +18 tests → 149 pass + 2 skips; ruff clean.
- [x] 8. Full check + closeout: `uv run ruff check . && uv run pytest -q`, update PLAN/PROGRESS
      (verify: clean) — 2026-12-06: ruff check + format clean; 149 pass + 2 skips; corpus untouched;
      work left uncommitted for user review. Phase 2 acceptance (measured agreement) still pending
      user verdicts on outputs/review-phase2-calibration.md.

Done when: all steps ticked; ruff + pytest pass; `data/derived/alignments.jsonl` covers 57 pairs
(pair 60 removed 2026-12-06, mispaired);
`data/derived/thought_chains.jsonl` covers all non-holdout pairs with 100% schema validation (failures listed);
`author_documented` vs `model_inferred` counts reported and separated; calibration sheet generated;
holdout pairs appear in **no** chain artifact; corpus untouched; work left uncommitted for user review.
Phase 2 acceptance (measured agreement rate) completes after the user reviews the calibration sheet.
**2026-12-06: ACCEPTED — user scored the sheet: 96% agreement (106 agree / 10 partial / 0 disagree, 116/116 answered). Phase 2 closed.**