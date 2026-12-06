# Plan: Phase 3 — Narrative layer (SPEC §11 steps 12–13, §3 Layer 4, risk 11.3)

Goal: Per-article **narrative records** for all non-holdout pairs (opening strategy, central-theme
introduction point, quote density/pacing, evidence placement, transitions, conclusion type,
resolution-vs-ambiguity, template assignment) + a **template-distribution report** answering RQ4
and risk 11.3 (dominant-template warning).

Out of scope: narrative retrieval vectors (Phase 4); generating anything (Phase 5); modifying the 49
existing thought chains (calibration judged them as-is — their free-text `narrative_structure` stays;
Phase 3 records are a separate, article-level store); interview-side analysis; embedding work;
new deps; corpus mutation.

Approach: Hybrid. **Deterministic metrics** from `segments.jsonl` (article side only) + parse data:
paragraph token counts (pacing curve), per-paragraph quote density, opening-sentence classification
(question/anecdote/statement/quote-first — reusing the syntactic layer's quote-first idiom),
conclusion detection (final paragraph, question/quote/call-to-action/close-the-loop patterns),
transition marker counts. **LLM pass** (shared server, thinking-off per PROGRESS 2026-12-06 (5))
assigns structural *roles* per paragraph (opening, context, evidence, theme-introduction, transition,
climax, conclusion), picks a template from `configs/narrative_templates.json` (the 5 SPEC candidates
+ mandatory `no_template` + optional `other_proposed` with rationale), and labels the qualitative
attributes (resolution vs ambiguity, emphasis/repetition). The model cites span ids only; all
measured quantities come from the deterministic pass — no model-computed statistics.
Rejected: pure-LLM analysis (stats would be hallucinated); pure-deterministic (role attribution and
template choice need judgment); reusing chains' free-text templates (not comparable across pairs,
overfits per pair).

**Holdout:** narrative records are library artifacts → the 8 holdout pairs are EXCLUDED (49 pairs),
guarded by the same `HoldoutPairError` as extraction. If the user wants holdout *articles* analyzed
for the distribution report alone (no chains), that's a separate opt-in decision — ask before doing.

Files to touch:
- `src/byline/narrative/schema.py` (new) — pydantic `NarrativeRecord` (attributes + paragraph roles + template + tiered fields, §3.5 provenance on every inferred element)
- `src/byline/narrative/metrics.py` (new) — deterministic pacing/quote-density/opening/conclusion/transitions from segments + parse JSONL
- `src/byline/narrative/analyze.py` (new) — LLM role/template pass (prompt, validation, one repair round, upsert `data/derived/narrative/narrative.jsonl`)
- `configs/narrative_templates.json` (new) — template definitions + `no_template` + pilot evidence
- `src/byline/cli.py` — `byline narrative` (`--pair`, `--all`, `--dry-run`, `--show-prompt`, `--failures`), `byline narrative-report`
- `tests/test_narrative_metrics.py`, `tests/test_narrative_analyze.py` (mocked; live under `BYLINE_LIVE=1`)
- `outputs/narrative-template-report.md` (generated, git-ignored — distribution table + dominant-template warning)

Risks / unknowns:
- Template overfitting (risk 11.3): `no_template` mandatory; if >60% land on one template, report
  says so explicitly (that's a finding, not a bug to hide).
- Pair-01 chain's `narrative_structure` mapping is a useful gold-ish reference for the pair-01 test,
  but free-text — acceptance is "roles/template plausibly cover the same skeleton", not exact match.
- 3 articles (30/84/85) have lede-as-title spans — narrative pass must not assume a title (LESSONS).
- Shared-server contention: ~49 pairs × ~20s ≈ 17 min, same profile as Phase 2 step 6 (user accepted).
- Quote detection reuses syntactic layer idioms — smart/straight quotes only (no nested quotes).
- Deterministic opening/conclusion classifiers are heuristic; verify against manual reading of
  pairs 01/42/85 before the corpus run (same spot-check protocol as Phase 1 step 5).

Steps:
- [x] 1. `narrative/schema.py` — pydantic `NarrativeRecord`: pair_id, article title/lede flag,
      opening_strategy, theme_intro_position, pacing_curve (tokens-per-paragraph array), quote_density
      per paragraph, transitions summary, conclusion_type, template {name, tier}, paragraph_roles[],
      qualitative attrs (resolution/ambiguity, emphasis), provenance tier per inferred field
      (verify: unit tests round-trip + `validate_record()` cross-checks span ids exist article-side).
      — 2026-12-06: done; schema + `validate_record()` (one role per paragraph, opening/conclusion
      roles required, template ∈ config, parallel metrics lists); 11 unit tests pass.
- [x] 2. `narrative/metrics.py` — deterministic pass over segments + parse data; verify pacing curve
      and quote density by hand on pair 01 (32 sentences / 8 quoted — matches step-4 findings);
      opening + conclusion classification spot-checked on pairs 01/42/85 (incl. lede-as-title 85).
      — 2026-12-06: done; ordered containment assignment (lede-as-title sentences surface as
      `n_unmatched_sentences`, never dropped), byline-glued final sentence stripped, paired-quote
      definition matches syntactic layer. Pair-01 acceptance test: 32 sents / 8 quoted / mean 30.2 /
      lede-as-title 30/84/85 have no title. 10 unit tests pass.
- [x] 3. Template config — open-label pass (thinking off) over 5 diverse pairs (01 museum, 42
      theater, 84 actx, 05 qa, 46) using the 5 SPEC candidates + free-label option →
      `configs/narrative_templates.json` v1.0 with per-template exemplars (span ids, pair-matched)
      (verify: every pilot label maps exactly once; exemplars exist; `no_template` present).
      — 2026-12-06: done; pilot = `spikes/2026-12-06-narrative-template-pilot/` (throwaway).
      5/5 labels valid, zero free labels used: 4/5 pairs → observation→evidence→interpretation→
      conclusion (01/42/84/05), 46 → initial_belief→contradiction→realization→broader_insight.
      80% single-template concentration = early risk-11.3 signal (recorded in config `pilot_findings`).
      All exemplars exist pair-matched + human-read; acceptance checks scripted and passing.
- [x] 4. `narrative/analyze.py` + `byline narrative --pair 01`: LLM assigns paragraph roles +
      template + qualitative attrs; deterministic metrics attached; holdout guard; repair loop
      (verify: pair-01 record validates; template plausibly matches chain's skeleton — done: matched
      the gold JSON's `narrative_structure.template` = observation → evidence → interpretation →
      conclusion; the plan text's "anecdote/…→climax" sketch was the free-text mapping, not the
      gold template name; BYLINE_LIVE=1 test green).
- [x] 5. Corpus run: `byline narrative --all` over 49 non-holdout pairs, resumable + failures file
      (verify: 49/49 validate; 0 holdout ids; 49/49 article spans exist; operation-distribution and
      tier counts printed; spot-check 3 more pairs vs manual reading).
      — 2026-12-06: done; `run_corpus_narrative` (resumable, per-pair error isolation, holdout audit,
      failures file) + `narrative --all/--force/--dry-run` CLI + 8 mocked tests. Run: 48 analyzed +
      pair 01 existing = **49/49 records, 0 failures, 0 repair rounds**, mean latency 3.8s. Audit:
      all 49 re-validate via `validate_record` (paragraph-only span set — title/byline spans carry no
      role by design; a first audit keyed on all article-side spans was wrong), 0 holdout ids, full
      non-holdout coverage, 0 dangling span ids. Templates: observation 24 / anecdote 18 / question 5 /
      problem 2 (49% dominant — under the 60% risk-11.3 threshold; `no_template`/`other_proposed` unused;
      pilot's `initial_belief` template got 0 picks and pair 46 drifted to anecdote). Openings: statement
      46 / question 3. Conclusions: statement_close 37 / quoted_close 12. Spot-checks 43/45/41 match
      manual reading (43 question-driven profile; 45 "not the end of live performances" → resolved;
      41 anecdote arc). Corpus untouched.
- [x] 6. `byline narrative-report` → `outputs/narrative-template-report.md`: template distribution,
      opening/conclusion strategy breakdown, pacing medians, dominant-template warning, RQ4 notes
      (verify: report renders; every record accounted for; holdout absence stated in report).
      — 2026-12-06: done; `narrative/report.py` (load_records strict audit + audit_records
      hard rules: holdout contamination / missing coverage raise, never render partial) +
      `narrative-report` CLI + 12 tests. Report: 49/49 covered, holdout absence stated with ids,
      distribution obs 24 / anecdote 18 / question 5 / problem 2 → **risk 11.3 not triggered**
      (49.0% < 60%); pilot drift listed for pairs 42 AND 46 (PROGRESS had only noted 46); unused
      templates incl. initial_belief/no_template/other_proposed; pacing medians (12 ¶s, 27.5 tok/sent,
      0.23 quote ratio); RQ4 notes + model_inferred provenance caveat; per-pair appendix (49 rows).
      1 percent-formatting bug caught by manual render + regression-tested.
- [x] 7. Full check + closeout: `uv run ruff check . && uv run ruff format --check . && uv run pytest -q`;
      update PLAN/PROGRESS (verify: clean; corpus untouched).
      — 2026-12-06: done; ruff check + format clean, **209 passed + 2 skipped**; fresh
      closeout audit re-verified all Done-when data criteria from scratch (49/49 coverage,
      0 holdout ids, 49/49 re-validate, 0 failures, 11.3 verdict in report); corpus untouched
      (114 files, git clean). **PHASE 3 COMPLETE.**

Done when: `data/derived/narrative/narrative.jsonl` holds 49 records (one per non-holdout pair),
100% schema-valid, no holdout ids, all cited span ids exist article-side; template-distribution
report generated with the 11.3 verdict stated; `ruff check` + `pytest` pass; corpus untouched;
work left uncommitted for user review (standing rule).

**SPEC Phase 3 acceptance:** per-article narrative records + template-distribution report. ✔ criteria above.