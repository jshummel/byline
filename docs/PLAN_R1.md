# PLAN_R1 — Plan for the R1 revision (REVISION.md → phases R0–R5)

**Status:** proposed, 2026-12-06. Planning only — no implementation, experiments,
model calls, or installs happened while writing this. Approving this plan is not
approval to start.
**Governing documents:** SPEC.md v1.2 (unchanged source of truth) and
REVISION.md (proposed extension). Where they conflict on process, REVISION.md wins
*after approval*; SPEC.md wins everywhere else.
**Baseline:** Phase 5 complete (399 tests / 6 skipped at closeout, PROGRESS entry
"(30) Phase 5 human eval complete" and "(31) Phase 6 gate closed"). All existing
code, prompts, `configs/`, `data/`, and `outputs/` stay as-is and reproducible.

---

## 1. Reality check — where REVISION.md is wrong, already handled, or in tension

Citations are to files as they exist on 2026-12-06.

### 1.1 R0 item 1 — "replace corpus-derived examples in `base.md`": correct, but the list is incomplete

`prompts/base.md` contains **four** corpus-derived examples, not two:

1. "24 years" vs "25 years" figure-conflict example (pair 06, Dufilho press
   header vs answers — PROGRESS entry 27).
2. "trammel crow" → "Trammell Crow" spelling example (pair 06 notes; PROGRESS
   entry 28 round 3).
3. The reporter-shorthand quote example *"Reason it's successful: Danette,
   gallery director, been with me for 25 years"* — lifted nearly verbatim from
   pair 06 notes lines 69–71 (PROGRESS entry 28 round 3).
4. The period-merge example ("gallery was at place A 'until we moved to' place
   B ... never write 'at A until 2002'") — generalized from pair 06's Deep
   Ellum/Undermain timeline error (PROGRESS entry 28 rounds 3–4).

**Tension with the add-don't-replace rule:** REVISION.md wants `base.md` edited
in place, but `outputs/generation/*/manifest.json` records `prompt_sha256` of
the current `base.md` (PROGRESS entry 24), so editing it in place would break
reproducibility of the Phase 5 results it fingerprints. **Plan:** create
`prompts/base_v2.md` (cleaned) as a new file; `base.md` stays frozen for
reproducing Phase 5. Existing prompt files are never mutated (also an
ANTI_PATTERNS-adjacent norm: existing results stay reproducible).

**Caveat from LESSONS/PROGRESS:** the current examples are not decoration — each
was added after a measured prompt failure (4 review rounds, PROGRESS entries
27–29; the lesson "soft rules fail; concrete examples work"). Replacing them
with invented examples is a *behavioral risk*, not just a copyright cleanup.
R0 must re-run the pair-06 pilot with `base_v2.md` and confirm the round-4
behaviors (Trammell spelling, no computed durations, no period-merge) still hold.

### 1.2 R0 item 2 — "trace each invented name through the 32 prompts": wording off, intent fine

There are not 32 prompts; there are **32 generation units** (8 dev pairs ×
4 conditions, `outputs/generation/`, PROGRESS entry step 8) whose prompts embed
retrieved contexts. The tracing task is real: find every corpus-specific token
that leaked into `base.md` and verify the *invented* replacements don't collide
with corpus entities. Cheap to do mechanically once the token list exists.

### 1.3 R0 item 3 — mismatch audit: new work, correctly scoped

28 and 63 mismatches are already documented (RESEARCH_BRIEF.md §14 limitation 5;
DECISIONS/PROGRESS trail), but a full 57-pair audit is new and is **user-owned**
(§3 below). Note 28/63 are already in the dev partition (old holdout,
`configs/holdout.json`), so they can never enter `sealed` regardless — the
audit's value is finding *other* mismatched library pairs before they anchor
prediction/E2 work.

### 1.4 R0 item 4 — "held-out queries use interview-side vectors only": largely already handled

- `src/byline/generate/context.py` (docstring + code, lines ~277–290): the
  semantic query vector is the target pair's own stored **interview** row;
  lexical/syntactic queries are built from first-class interview text.
- Holdout is enforced three ways in `context.py` (store-level filter, target-row
  exclusion, post-assembly audit raising `ContextError`) with canary tests in
  `tests/test_generate_context.py`.
- `src/byline/eval/auto_metrics.py`: author-profile cosine excludes holdout
  pairs (PROGRESS step-6 entry).

**Gap:** no test *specifically* fails if an **article-side** vector is ever used
as a query for the target. A small targeted test (assert the semantic query row
is the interview side; a monkeypatched article-side query raises) is a
reasonable R0 addition. Also note the Phase 5 rule "semantic query = target's
own interview row" only applied because the target was held out; R1 development
on library pairs needs the same self-exclusion discipline (REVISION §2 last
bullet) — that is genuinely new code.

### 1.5 R0 item 5 — "reconcile the brief": one real error, two near-resolved items

- **116 vs 355 — real inconsistency.** RESEARCH_BRIEF.md line ~184 says the
  calibration run "checked every element of every chain: 106 agree / 10
  partial / 0 disagree" — but there are 355 elements across the 49 chains (same
  section), and 106+10 = 116. Calibration reviewed ~10 pairs
  (SPEC.md §11 Phase 2 step 11: "manually review ~10 pairs"; artifact
  `outputs/review-phase2-calibration.md`), i.e. 116 elements of 355, *before*
  corpus-wide extraction. The brief's "every element of every chain" is wrong
  and the plan must fix the sentence, not the numbers.
- **91% vs 96%.** REVISION.md §0.4 restates the gate as "106/116 (91%)"; the
  brief reports 96% (RESEARCH_BRIEF.md lines 185–186, 762). The 96% evidently
  gives partial credit (106 + 0.5×10 ≈ 95.7%). Neither doc states the formula.
  Reconciliation = pick one convention, state it, use it everywhere.
- **Who calibrated:** RESEARCH_BRIEF.md line ~403 already says the *user*
  scored the sheet. Likely just needs surfacing earlier; verify wording.
- **0.936 with lexical 0.000:** the brief already explains the 01→02 anchor as
  narrative-channel-driven with zero lexical overlap (lines ~299, ~410) — that
  *is* the vocabulary-independent-transfer point, not a contradiction. Verify
  and leave.

### 1.6 R0 item 6 — condition A description: probably already consistent

RESEARCH_BRIEF.md line ~471 defines A as "interview + base prompt + semantic-RAG
neighbor articles" and lines ~304–305 describe the ladder identically. Spot-
check §9/§10 wording; likely a one-line fix or nothing. Low effort.

### 1.7 R0 item 7 — "add `no_template` and rerun narrative labels": wrong premise, drop it

`no_template` already exists and is enforced: `src/byline/narrative/schema.py`
defines `NO_TEMPLATE` as a mandatory bucket (risk 11.3 comment), and
`src/byline/narrative/analyze.py` line ~64 instructs the model that
"no_template" is a valid honest choice. `data/derived/narrative_failures.jsonl`
is empty and all 49 library articles received templates (24/18/5/2 —
RESEARCH_BRIEF.md Layer 4). **No rerun needed.** This item collapses to
"confirm and report the distribution," which the brief already does.

### 1.8 R0 item 8 — provenance-tier boosting: answer already recorded

PROGRESS entry 19 (Phase 4 step 5): "SPEC §6.1 extras (per-query weights,
metadata filters, reranking, diversity, provenance boosting) deferred — logged
as conscious deferrals." `configs/retrieval_weights.json` carries only the
`default` prior profile; `writing_types` is an empty reserved slot. The task is
done except for writing one line into DECISIONS.md so future readers don't
re-derive it.

### 1.9 R0 item 9 — permissions record: exists; outlet rights is the only delta

`docs/DECISIONS.md` already has "2026-12-05: Corpus permissions cleared by
author's spouse (Phase 0.4 sign-off)". REVISION's addition ("including any
outlet rights still to confirm") needs one user conversation, then one appended
DECISIONS entry. Note SPEC §13 risk #6 still gates anything *distributable*;
R1 stays local-only, so no new clearance is strictly required.

### 1.10 Partition plan (REVISION §2) — workable, with three real frictions

- **Exclusion arithmetic:** sealed 12 must come from the old 49 minus pair 01,
  minus the ~10 calibration-reviewed pairs (list in
  `outputs/review-phase2-calibration.md` / PROGRESS Phase 2), minus mismatched
  pairs, minus pairs the owner remembers well. Worst case is unknown — the
  "remembers well" list is user memory and could be large. **Unknown:** the
  actual qualifying count. Fallback (shrink sealed, report) is already in
  REVISION §2 and is the right call.
- **"Rebuild chains, indices, style aggregates without sealed" is expensive and
  partly irreversible:** chains for the 12 sealed pairs don't exist yet (good),
  but the *style aggregate* and *embeddings/indices* currently cover all 49
  non-holdout pairs. Rebuilding means excluding sealed rows from
  `data/derived/style/`, `data/indices/*` — which would mutate artifacts that
  Phase 5 results were computed against. **Resolution:** build partition-aware
  *new* artifact dirs (e.g. `data/indices_r1/` or filtered views via a new
  `configs/partitions.json` + loader), never overwrite the Phase 5 ones; old
  results stay reproducible against old artifacts.
- **Store change:** `RetrievalStore` filters `configs/holdout.json` only
  (`src/byline/retrieval/store.py`). R1 needs sealed (and later self-pair)
  filtering. Keep `holdout.json` semantics untouched; add a partitions layer so
  existing tests and results are unaffected.

### 1.11 Experiment claims vs code reality

- **E1 (72 drafts)** arithmetic checks out: 2 prompts × 3 contexts × 4 pairs
  (06/33/53/75) × 3 samples = 72. All four are dev pairs — fine. "Interview
  only" context is new (Phase 5 condition A always included neighbors); needs a
  new context path, not a new condition letter.
- **E2 "token probabilities if the server build provides them": unknown.**
  `src/byline/common/llm.py` `chat_text`/`chat_json` never pass `logprobs`, and
  we have not verified that the shared llama-server build
  (`Qwen4-35B-A3B IQ4_XS` on :1234) supports them. Treat as a 15-minute spike
  in R2; if unsupported, drop to behavioral variance only.
- **E4 research packets** require *internet* research. The local-only constraint
  covers model inference (SPEC §9.2), but web search for oracle/blind packets is
  external and the queries must not contain note text (REVISION §E4). Who runs
  the searches, and with what tooling, is an **open question** (§7), not a
  solved design point.
- **§6 "drop author_cos and POS-Jaccard from headline results"** agrees with
  RESEARCH_BRIEF.md §14 #6 — easy, adopt.
- **E5/E1 "no new retrieval channels, no graph DB, no fine-tune"** are
  consistent with the closed stack (SPEC §9.7/§9.8; ANTI_PATTERNS) — no
  conflict, but any new code must stay numpy/stdlib-only.
- **REVISION §0.4 "fabrication baked-in is provisional until E1/E2"** is a fair
  downgrade of the Phase 5 headline; the plan adopts it (final report §7 already
  parked the hedge-prompt experiment as an open thread).

### 1.12 What REVISION.md does not mention but the repo requires

- `docs/PROGRESS.md` / `docs/DECISIONS.md` entries at each milestone (memory
  protocol, AGENTS.md).
- Test conventions: deterministic-first, live calls gated behind `BYLINE_LIVE=1`
  (`docs/TESTING.md`).
- The rater-identity disclosure (owner/spouse built the system) must appear in
  the R5 report, not just REVISION §6.
- Corpus stays read-only; damage experiments mutate **copies** under
  `data/derived/`, never `corpus/` or `data/raw/` originals.

---

## 2. Phases R0–R5: goals, tasks, files, reuse, tests, gates, dependencies

Convention for all phases: **add, don't replace.** New prompts/configs/outputs
get new files and new directories (`outputs/r1/...`); nothing under existing
`outputs/`, `prompts/` (except additive new files), `configs/holdout.json`, or
`data/derived/` existing artifacts is modified. `src/byline/cli.py` grows new
commands additively. Full check (`ruff check` + `ruff format --check` + pytest)
must pass at every phase close.

### R0 — Repairs, audit, partitions

**Goal:** trust the baseline before extending it; partitions recorded.

Ordered tasks:
1. Write `configs/partitions.json` (new): dev/sealed/library membership, seed,
   exclusion rules + exclusion list with reasons (pair 01, calibration pairs
   from `outputs/review-phase2-calibration.md`, mismatched pairs, owner-remembered
   pairs), "not pristine" disclosure. **Blocked on user input** (remembers-well
   list, §7 Q2).
2. Add `src/byline/common/partitions.py`: loader/validator (pydantic), mirroring
   `common/config.py` style. Store stays on `holdout.json`; partitions is
   additive metadata until R4 wiring.
3. Create `prompts/base_v2.md`: same hard rules, corpus examples replaced with
   invented ones preserving structure (spelling-fix, figure-conflict,
   shorthand-paraphrase, period-merge). Add `prompts/flag_unclear_v1.md` (E1's
   hedging variant: flag-unclear policy, no silent spelling fixes) now so R1 has
   it.
4. Mechanical trace: grep the four original example tokens (and a corpus-entity
   list) across `prompts/`, `outputs/generation/**/manifest.json` context
   sections; record in `outputs/r1/r0-token-trace.md`.
5. Mismatch audit sheet: generate `outputs/r1/mismatch-audit.md` (filenames +
   metadata only from code; user fills verdicts). **User task, §3.**
6. Targeted leakage test: semantic query must be the interview-side row;
   article-side query for the target raises. (`tests/test_generate_context.py`
   additions.)
7. Brief corrections: the "every element of every chain" sentence, the 91%/96%
   convention, condition-A wording check, provenance-boosting deferral note in
   DECISIONS.md, permissions addendum in DECISIONS.md.
8. Regenerate pair-06 pilot with `base_v2.md` (4 calls) and diff behaviors
   against round-4 results.

**Files:** add `configs/partitions.json`, `src/byline/common/partitions.py`,
`prompts/base_v2.md`, `prompts/flag_unclear_v1.md`,
`tests/test_partitions.py`, `outputs/r1/*`; edit (additive) `cli.py`,
`docs/RESEARCH_BRIEF.md`, `docs/DECISIONS.md`, `docs/PROGRESS.md`.
**Reuse:** `common/config.py` validation patterns; existing generate pipeline
for the pilot regeneration; existing token-estimate/hash machinery.
**Tests:** partitions validation (bad seed, overlap between partitions, empty
partition); interview-side query test; `base_v2` loads through
`generate/prompts.py` (may need a prompts-dir/prompt-file parameter — check
`build_prompt` signature; if it hardcodes `base.md`, add an optional arg,
defaulting to current behavior).
**Gate:** all R0 items closed or explicitly dropped (§1.7); partitions recorded
with user-approved exclusion list; `base_v2` pilot shows no regression on the
four round-4 behaviors; full check green.
**Dependencies:** none. User input needed mid-phase (Q1, Q2, audit).

### R1 — Hand predictions + E1 hedging

**Goal:** Q2 feasibility signal from hand predictions; Q1 verdict on whether
hedging can break the "baked-in" claim.

Ordered tasks:
1. `prompts/predict_v1.md` + `src/byline/predict/` (`record.py` schema per
   REVISION §3.2, `freeze.py` hash-and-log). **User hand-predicts 3 library
   pairs first** (§3), no code path for the model yet.
2. Score hand predictions against revealed articles: `predict/score.py`
   (keep/cut precision-recall via span IDs from `data/derived/segments.jsonl`;
   text fields scored by user per REVISION §3.3).
3. Decide scorable/not-scorable → if yes, define `predict_v1` fields v2 if
   needed (versioned file, never in-place edit after first use).
4. E1 harness: `src/byline/experiments/e1_hedging.py` — context variants
   (interview-only / A / C via a thin wrapper on `generate/context.py`), prompt
   variants (`base_v2` vs `flag_unclear_v1`), 3 samples each, manifest per unit
   reusing `generate/run.py` manifest shape. Damaged/clear control spans: derive
   from `eval/auto_metrics.py` fidelity traces + user-confirmed list for the 4
   pairs (§3). 72 units → `outputs/r1/e1/<pair>/<prompt>/<ctx>/sN/`.
5. Score each span: preserved / flagged / omitted / invented (auto pre-screen
   via string traceability, user confirms). Withdraw "baked in" per REVISION
   thresholds (invention halves, ≤10% clear-span flags) **only if thresholds
   were frozen before viewing** — freeze them in `configs/r1_thresholds.json`
   (new) at plan-approval time.

**Files:** add `src/byline/predict/{__init__,record,freeze,score}.py`,
`src/byline/experiments/{__init__,e1_hedging}.py`, `configs/r1_thresholds.json`,
`prompts/predict_v1.md`, tests; `outputs/r1/predictions/`, `outputs/r1/e1/`.
**Reuse:** `generate/context.py` (A/C), `generate/run.py` (manifest/resume/
failure log), `common/llm.py chat_text`, `align/string_align.py`,
`eval/auto_metrics.py` span traceability, segment store for span IDs.
**Tests:** prediction record schema + hash log (hash stored beside, not over,
the record); freeze before-reveal ordering; E1 unit counting/mocks (no server);
threshold config validation.
**Gate:** 3 hand predictions scored with miss-tags; E1 complete (72/72 units or
documented failures); hedging verdict stated against frozen thresholds; full
check green.
**Dependencies:** R0 (partitions for pair selection; `base_v2` +
`flag_unclear_v1` prompts).

### R2 — Fact sheet + grounded pipeline; E2 damage; E3 staged-vs-one-shot

**Goal:** Q1 machinery; test garble-repair causally with controlled damage.

Ordered tasks:
1. `prompts/factsheet_v1.md`, `prompts/plan_v1.md`, `prompts/draft_v1.md`,
   `prompts/check_v1.md` (REVISION §4 schemas).
2. `src/byline/factsheet/{extract,check}.py`: extract → hand-check on 3 library
   pairs (**user task**); `check.py` = code-side name/number/quote matcher
   (reuse `string_align` + `align`), model handles the rest.
3. Pipeline runner `src/byline/experiments/pipeline.py`:
   notes(+research) → fact sheet → plan → draft → check; `[VERIFY: ...]` gaps;
   retrieved neighbor text never evidence (assert via provenance, mirroring
   `context.py` audit).
4. Damage generator `src/byline/experiments/damage.py`: deterministic seeded
   mutations (name→plausible-famous, number, phrase-garble, speaker-label swap)
   on **copies** under `data/derived/r1/damaged/`; corpus never touched.
   Local and widely-known names per REVISION §E2.
5. E2 runner: 3 clean library pairs × 4 damage types × 3 samples × {current
   prompt(`base_v2`), `flag_unclear_v1`, pipeline} → invention rate by damage
   type; invented-name variance across samples. Token-probability logging only
   if the R2 spike confirms server support (unknown — §1.11).
6. E3: staged (pipeline) vs one-shot on the same pairs/contexts, reusing E2's
   pipeline arms where contexts match; add editing-minutes capture (user timer)
   and blind preference packets.
7. Miss-tag loop from R1 predictions: apply REVISION §3.5 tagging; chain-rule
   changes only on ≥3-pair recurrence, versioned as new prompt files.

**Files:** add the four prompts, `src/byline/factsheet/`,
`src/byline/experiments/{pipeline,damage,e2_damage,e3_staged}.py`,
`data/derived/r1/{damaged,factsheets}/`, tests.
**Reuse:** everything in R1 plus `parse/spacy_parse.py` (damage targeting),
`eval/packets.py` (blind-preference packet rendering).
**Tests:** fact-sheet schema; damage determinism (same seed → same file) +
corpus-untouched assertion; `[VERIFY]` gap emission; check-stage matcher on
fixtures; pipeline resume/failure behavior (mirror `test_generate_run.py`).
**Gate:** fact sheet passes user hand review on 3 pairs; E2 invention-rate table
by damage type; E3 measurement complete or explicitly deferred (§6 cut line);
full check green.
**Dependencies:** R1 (miss tags feed §3.5 rules; E1 verdict frames E2).

### R3 — Automated prediction + E4 research gap *(first cut candidate)*

**Goal:** Q2 at scale (model-as-predictor vs baselines); Q4 how much of an
article came from outside the notes.

Ordered tasks:
1. `src/byline/predict/predict.py`: model predictor producing REVISION §3.2
   records with `prompt_version`; baselines per §3.4 (first lines, longest
   quote, random spans at matched keep rate, model-without-chains); blind
   shuffled scoring packets.
2. Self-exclusion rule: when predicting/developing on library pair P, exclude
   P's own artifacts from all retrieval (new filter in the experiments layer;
   store stays neutral per entry-18 design).
3. E4 step 1: article-claim labeling (press / outside background /
   interpretation / untraceable) on a subset of library pairs (recommend 8, not
   37 — see §6), model-assisted + user spot-check.
4. E4 step 2: blind/oracle packets for 3–5 pairs. **Open question on search
   tooling (§7 Q6).** Oracle packets live in a separate directory with a
   code-level guard: the scoring CLI refuses to mix oracle packets into
   editorial-quality scoring.
5. E4 step 3: drafts × {no packet, blind, oracle}; fidelity comparison only
   (oracle never scores editorial quality).

**Files:** add `predict/predict.py`, `src/byline/experiments/{e4_research,
packets_r1}.py`, `data/derived/r1/research/`, `outputs/r1/{predictions,e4}/`,
tests.
**Reuse:** R1 predict schema/freeze/score; `eval/auto_metrics.py` claim
traceability; `eval/packets.py`.
**Tests:** baseline determinism (seeded); blind-shuffle invariance; oracle
quarantine guard; self-exclusion test (pair P artifacts absent from P's
context).
**Gate:** miss patterns documented (recurrence table); Q4 share-of-outside-claims
number per pair with blind/oracle delta; full check green.
**Dependencies:** R2 (fact-sheet `research` slots feed packets); R1 schema.

### R4 — E5 carriage test + freeze

**Goal:** Q3 — what actually carries the author: guide, random chains, retrieved
chains, or nothing.

Ordered tasks:
1. `src/byline/experiments/e5_carriage.py`: five arms per REVISION §E5 on
   library pairs (recommend 8–12, decided at plan approval), same fact sheet
   across arms, 3 samples. Arm 1 needs the fixed author guide: build
   `prompts/guide_v1.md` **from library-pair artifacts only** (no sealed, no
   dev-pair chains — dev pairs' chains were never extracted, so this is
   automatic; sealed must be excluded by partitions).
2. Arm 4 = arm 3 + rules learned in R1/R2 §3.5 (versioned rule file).
3. Partition-aware retrieval: `RetrievalStore` gains an *optional* partitions
   argument (default `None` = today's holdout-only behavior, so all 399+
   existing tests pass untouched); experiments pass sealed-excluding view.
4. Blind-rating packets for arm comparison (reuse `eval/packets.py` rendering).
5. Freeze everything: prompts, configs, thresholds, rule files — record a
   freeze manifest (hashes) in `outputs/r1/freeze.md`; **user approves freeze**
   (§3).

**Files:** add `e5_carriage.py`, `prompts/guide_v1.md`, rule files, tests;
modify (additively) `retrieval/store.py` for the optional partitions arg.
**Reuse:** hybrid ranking, context assembly, fact-sheet pipeline, packets.
**Tests:** store backward-compat (existing suite green unchanged); sealed-row
exclusion canary (mirror the holdout canary in `test_generate_context.py`);
arm-context provenance audits; freeze-manifest completeness.
**Gate:** E5 complete on chosen pair count; guide-vs-retrieval verdict stated
(arm 1 vs 3 tie rule; arm 3 vs 2 value rule); freeze approved by user; full
check green.
**Dependencies:** R2 (fact sheet), R3-if-kept (learned rules; arm 4 can fall
back to "no learned rules" version if R3 was cut).

### R5 — Sealed run + report

**Goal:** the one-shot final test; honest report.

Ordered tasks:
1. Pre-run check: partitions file, freeze manifest, threshold config all hash-
   verified; sealed pairs have no chains/artifacts anywhere in retrieval paths
   (automated audit).
2. Run prediction (model predictor + baselines) and E5 on sealed, 3 samples
   per arm **unless §7 Q5 reduces it** (recommendation: 1 sample → ~60–72
   rated units instead of 180–216).
3. Blind shuffled rating: user primary rater; disclosure of rater identity in
   the report; fidelity scored separately from theme/relationships/depth/
   coherence/voice; unit of analysis = interview (§6).
4. Q2 success check against the frozen two-thirds rule, field by field.
5. Report `outputs/r1/REPORT.md`: wins, losses, inconclusive; per-pair results
   with/without outliers; small differences labeled inconclusive; no
   `author_cos`/POS-Jaccard headlines; rater disclosure; "not pristine"
   partition disclosure.
6. Docs: PROGRESS + DECISIONS entries; SPEC revision only if the user asks
   (REVISION.md says R1 revises §7/§11/§12 — that edit happens **after** the
   report, as a separate approved step).

**Files:** add `src/byline/experiments/sealed_run.py` (thin orchestration over
R1/R4 runners), report + rating worksheets under `outputs/r1/sealed/`.
**Reuse:** all runners; freeze manifest; packets.
**Tests:** sealed-run resume/failure behavior; pre-run audit test (fails if any
sealed artifact is retrievable).
**Gate:** report states wins/losses/inconclusive with per-pair numbers; full
check green; nothing committed by the agent (rule 9).
**Dependencies:** R4 freeze; all of R0–R4.

---

## 3. User-owned tasks (counts and rough hours)

| # | Task | Phase | Items | Est. hours |
|---|------|-------|-------|-----------|
| 1 | Approve plan + open decisions (§7) | start | — | 0.5 |
| 2 | "Remembers well" pair list + exclusion approvals | R0 | ≤49 | 0.5 |
| 3 | Mismatch audit, all pairs | R0 | 57 pairs × ~5 min | 4.5–5 |
| 4 | Review `base_v2.md` examples + pilot outputs | R0 | 4 drafts | 0.5–1 |
| 5 | Hand predictions (notes-only) on pilot pairs | R1 | 3 pairs × ~60 min | 3 |
| 6 | Score hand predictions + miss-tagging | R1 | 3 pairs × ~30 min | 1.5 |
| 7 | Confirm damaged/clear control spans for E1 pairs | R1 | 4 pairs × ~20 min | 1.5 |
| 8 | E1 draft spot-review (auto pre-screened) | R1 | 72 drafts skim | 1–2 |
| 9 | Fact-sheet hand check | R2 | 3 pairs × 15 min | 0.75 |
| 10 | Damage spot-check + E2 invention confirmations | R2 | ~108 units skim | 2–3 |
| 11 | E3 editing-minutes capture + blind preference | R2 | ~24–36 units | 1–2 |
| 12 | E4 claim-label spot-check *(if kept)* | R3 | 8 pairs × ~30 min | ~4 |
| 13 | E5 arm output review | R4 | ~120–180 drafts skim | 3–4 |
| 14 | Approve freeze | R4 | — | 0.5 |
| 15 | Sealed blind rating (primary rater) | R5 | 60 units (1-sample rec.) or 180–216 | 4–6 (rec.) / 10–14 (3-sample) |
| 16 | Report review + SPEC-revision decision | R5 | — | 1 |

**Total (recommended scope, §6 cuts applied): ~24–30 hours.** Full scope with
E4, 3-sample E3, and 3-sample sealed: ~40–48 hours. Phase 5 calibration precedent:
32 eval packets were completed in one focused session, which anchors the sealed
rating estimate at roughly 2 h per 30 packets for criterion scoring (blind
rating is lighter than the Phase 5 worksheet).

---

## 4. Model calls and runtime per experiment

**Assumptions** (from measured Phase 5 data, PROGRESS step-8 entry): shared
server :1234, Qwen4-35B-A3B IQ4_XS, thinking off; mean **11.9 s** latency and
**~930 completion tokens** per full-article unit at ~5–10k prompt tokens;
shorter contexts (interview-only) run faster, multi-stage pipeline units run
~4× the calls at smaller sizes. All numbers below are ±50% planning estimates;
none were run for this plan.

| Experiment | Units | Calls | Input tok (est.) | Output tok (est.) | Wall time (est.) |
|---|---|---|---|---|---|
| R0 pilot regen (`base_v2`) | 4 | 4 | ~40k | ~3.5k | ~1 min |
| R1 hand predictions | 3 | 0 (human) | — | — | — |
| R1 E1 hedging | 72 drafts | 72 | ~0.45M (varies: interview-only much cheaper) | ~65k | 15–25 min |
| R2 fact sheets (hand-check) | 3 pairs | 3 | ~15k | ~5k | ~1 min |
| R2 E2 damage | 3 pairs × 4 dmg × 3 samples: 2 single-shot prompts + 4-call pipeline = 6 calls/unit | 216 | ~1.2M | ~250k | 45–70 min |
| R2 E3 staged vs one-shot | 4 pairs × 3 samples × 2 modes (one-shot 1 call; staged reuses E2 arms where contexts match, else 4) | ~36–60 (net of reuse) | ~0.2M | ~40k | 10–20 min |
| R3 model prediction | 37 library pairs | 37 | ~0.1M | ~30k | ~8 min |
| R3 E4 claim labeling | 8 pairs | 8 | ~0.1M | ~30k | ~2 min |
| R3 E4 packets+drafts | 4 pairs × 3 conditions × 2 samples | 24 | ~0.2M | ~40k | 5–10 min |
| R4 E5 carriage | 12 pairs × 5 arms × 3 samples + 12 fact sheets | ~192 | ~1.6M | ~200k | 40–60 min |
| R5 sealed run | 12 pairs: prediction+baselines (~50 calls) + E5 (12×5×3=180) — or 1-sample E5 (60+50) | ~230 (3-sample) / ~110 (1-sample rec.) | ~1.5M / ~0.7M | ~250k / ~120k | 50–70 min / 25–35 min |

**Grand totals (recommended scope):** roughly **750–850 model calls**, ~5M input
tokens, ~0.9M output tokens, **~3.5–5 hours of unattended server time**, spread
across R1–R5. E2 (damage) and R5 (sealed) are the two heaviest phases. If the
shared server is busy, everything is serializable and resumable (the
`generate/run.py` resume/failure-log pattern is reused everywhere).

---

## 5. Risks (including sealed-set leakage) and how each is checked

1. **Sealed-set leakage into retrieval/contexts.** The store filters only
   `holdout.json` today. *Check:* partition-aware canary test in R4 (mirror of
   the holdout canary in `tests/test_generate_context.py`) + automated
   pre-run audit in R5 asserting no sealed pair ID appears in any provenance
   section of any unit.
2. **Sealed-set contamination is historical, not just mechanical.** Chains
   never covered the old holdout, but style aggregates, embeddings, indices, the
   retrieval demo, and prompt-hardening reviews all saw the old 49. REVISION
   §2 concedes "not pristine." *Check:* rebuild-derived-artifacts-excluding-
   sealed (R4), plus an explicit contamination disclosure paragraph in the R5
   report; list which artifacts predate the partition.
3. **Owner-memory bias in exclusions.** "Pairs the owner remembers well" is
   self-reported and unknowable. *Check:* exclusions recorded with reasons in
   `partitions.json`; disclose as self-report; do not let the owner *add*
   exclusions after seeing any sealed output (freeze the list at R0).
4. **Prompt-regression from example replacement** (LESSONS: examples are
   load-bearing). *Check:* R0 pair-06 regeneration diff against round-4
   behaviors before any phase proceeds; if `base_v2` regresses, iterate on the
   invented examples (new versions only).
5. **Oracle-packet leakage (E4).** Oracle packets are built from article
   claims. *Check:* REVISION rule (never score editorial quality with oracle)
   enforced in code — separate directory + scoring CLI refuses oracle
   manifests; note text banned from search queries; packets labeled
   "reconstructed".
6. **Prediction freezing integrity.** *Check:* hash computed and logged beside
   (never inside) the record per REVISION §3.2; `freeze.py` writes an append-only
   log with timestamps; scoring code verifies the hash before reveal.
7. **Corpus mutation via damage experiments.** *Check:* damage writes only to
   `data/derived/r1/damaged/`; a test asserts corpus and `data/raw/` checksums
   unchanged after the damage suite (cheap: mtimes + a manifest hash).
8. **Evaluator bias / no blinding.** The owner built the system. *Check:*
   shuffled blind labels (REVISION §6), fidelity scored separately from voice,
   explicit rater-identity disclosure in the report; second rater optional
   (§7 Q4).
9. **Threshold fishing.** E1/E5 thresholds could be tuned after seeing outputs.
   *Check:* thresholds frozen in `configs/r1_thresholds.json` at plan approval;
   hash recorded in the freeze manifest; any change requires a new version and
   re-declaration.
10. **Breakage of existing results.** New store/partitions code could alter
    Phase 5 behavior. *Check:* additive-only defaults (partitions arg defaults
    to `None`); full 399-test suite must pass unchanged at every phase; old
    `outputs/` never rewritten (new runs go to `outputs/r1/`).
11. **Server-support unknowns (logprobs, thinking-eats-budget).** *Check:* R2
    spike for logprobs; `chat_text`'s existing empty-reply retry already covers
    the thinking-budget failure mode (LESSONS spike lesson).
12. **Scope creep into a product.** REVISION §8.1 asks research-vs-tool.
    *Check:* this plan treats everything as research instrumentation; a drafting
    tool is a future project (§7 Q1).

---

## 6. If you only have half the time — what I would cut

**Keep (the spine, ~50% of the work):**
- R0 in full (repairs + partitions are cheap and everything depends on them).
- R1: hand predictions on 3 pairs + E1 hedging — E1 directly tests the
  project's headline claim and needs zero new infrastructure beyond a context
  wrapper.
- R2: fact sheet + damage generator + E2 — E2 is the causal version of the
  garble-repair finding; it is the most scientifically valuable new result.
- R5: sealed run with **E5 at 1 sample** and **no R3** — one-shot fidelity +
  carriage check on sealed pairs, reduced rating load.

**Cut (defer to a possible R2-revision):**
- **R3 entirely** (automated prediction at 37-pair scale + E4 research-gap
  experiment). It is the largest user burden (claim labeling, packet curation),
  has an external dependency (web research tooling), and its Q2 signal is
  already approximated by the 3-pair hand pilot. E5 arm 4 falls back to
  "no learned rules."
- **E3** as a separate experiment — fold staged-vs-one-shot measurement into
  E2's pipeline arm (contexts already match); skip the editing-minutes capture.
- **Second rater** — disclose single-rater instead.
- Sealed-run **3-sample** design → 1 sample (this is the single biggest
  user-hours saving: ~6–8 hours of rating).

This keeps Q1 (fidelity), a scoped Q2 (prediction feasibility), Q3 (carriage),
and drops Q4 (research gap) — the honest trade is that the report then cannot
answer Q4 at all, and Q2 rests on 3 hand pairs + sealed-pair model predictions
without the automated baseline apparatus.

---

## 7. Open questions (with my recommendations)

**RESOLVED 2026-12-06: user accepted all eight recommendations below.**
Recorded answers: (1) research first; (2) "remembers well" list still owed by
user at R0 start — sealed may shrink per §2 fallback; (3) `[VERIFY]` markup OK
in research drafts; (4) no second rater, disclose single-rater; (5) sealed E5
at **1 sample** (dev-side E5 keeps 3); (6) if R3 is kept, agent runs web
searches under the no-note-text rule with query logging — moot if R3 cut;
(7) verify the calibration pair list from
`outputs/review-phase2-calibration.md` at R0 task 1, don't trust recollection;
(8) E1/E5 thresholds frozen in `configs/r1_thresholds.json` at R0 start,
before any outputs exist.

**R0 is approved-in-principle but NOT started** (user instruction, 2026-12-06).

1. **Research finding or drafting tool first?** (REVISION §8.1)
   **Recommend: research first.** Everything in R0–R5 is measurement
   instrumentation; a drafting tool is a different project with different
   users. The plan above assumes research.
2. **What is your "remembers well" list, and is sealed still 12?**
   I cannot know this; it gates `configs/partitions.json`. **Recommend:** give
   me the list at R0 start; if fewer than 12 pairs remain after all exclusions,
   take what exists and report the shrinkage (REVISION §2 fallback).
3. **Is `[VERIFY: ...]` markup acceptable in drafts?** (REVISION §8.2)
   **Recommend: yes** for research drafts — it is the measurable behavior Q1
   asks about, and stripping it for any "reader-facing" variant is trivial
   post-processing.
4. **Second rater?** (REVISION §8.4)
   **Recommend: no,** given the hours budget; disclose single-rater identity
   and the C-vs-D-style tension risk in the report. If you know someone
   willing, it slot into R5 without changing any code.
5. **Sealed E5 at 3 samples or 1?** REVISION §6 says 3 samples per arm; that
   means 180 sealed drafts for you to rate (~10–14 h). **Recommend 1 sample**
   for sealed (the dev-side E5 in R4 keeps 3 samples for variance), with the
   unit-of-analysis rule ("samples don't increase cases") already enforcing
   honesty. This deviates from REVISION §6 and needs your explicit sign-off.
6. **E4 web research: who runs the searches, and with what?** Local llama-server
   covers inference, but blind/oracle packets need external search, and queries
   must exclude note text. **Recommend:** if R3 is kept, I run searches via the
   harness web tools under the no-note-text rule and log every query; you
   confirm acceptability. If R3 is cut (recommended under time pressure), the
   question is moot.
7. **Which pairs count as "calibration-reviewed" for the sealed exclusion?**
   I believe it is the ~10 pairs in `outputs/review-phase2-calibration.md`,
   but I have not re-derived the exact list; **verify at R0 task 1** rather
   than trust my recollection.
8. **May E1/E5 thresholds be frozen at plan approval** (before any outputs
   exist), given REVISION §5 says "freeze before viewing outputs"?
   **Recommend: yes** — write `configs/r1_thresholds.json` with the proposed
   numbers (E1: invention halves + ≤10% clear-flag; Q2: 2/3 of sealed pairs)
   at approval time.

**Explicitly unknown (not guessed anywhere in this plan):** qualifying sealed
count after exclusions; llama-server logprob support; exact calibration pair
list; per-unit latency for interview-only and multi-stage contexts (extrapolated
from Phase 5 measurements).

---

*Plan written 2026-12-06 by the agent. No code, configs, prompts, docs (other
than this file), models, or experiments were touched. Per the working rules:
this file is left uncommitted for your review, and approval of this plan is
not approval to start.*
