# Byline: Revision Specification (R1)

**Status:** proposed, 2026-12-06. Not yet approved.
**Basis:** SPEC.md v1.2 and RESEARCH_BRIEF.md. Code, prompts and eval packets were not reviewed, so "not built" means "not described in the brief".
**Relationship to SPEC.md:** once approved, R1 revises §7 (workflow), §11 (Phases 5-6) and §12 (evaluation). Everything else stands.

> **Guiding principle (unchanged):** model the transformation of information into writing.
> **Added rule:** a reasoning chain must predict before it sees the answer.

---

## 0. Scope

### 0.1 Questions

| ID | Question |
|---|---|
| **Q1 Fidelity** | Can the system write only what its sources support, and mark what it does not know? |
| **Q2 Prediction** | From notes alone, can a reasoning chain predict the author's editorial choices better than simple baselines? |
| **Q3 Carriage** | Which context helps: a fixed guide, retrieved chains, or neither? |
| **Q4 Research gap** | How much of a published article comes from outside the notes, and does supplying it reduce invention? |

### 0.2 Constraints

- **The author is not involved** as rater or informant. The project owner reports having her full permission for this work.
- The corpus stays read-only. Model access stays local through `llama-server`.
- No new runtime dependencies. No fine-tuning, graph database or new retrieval channels.

### 0.3 Known fact

The project owner, her spouse, reports that she does internet research to go with her interview notes. The corpus does not contain it.

### 0.4 Status of earlier findings

- Thought-chain extraction agreement stands, restated as 106/116 (91%) strict.
- "Fabrication is context-invariant and baked into the model" is **provisional** until E1 and E2.
- RQ5 remains untested.

---

## 1. Repairs (Phase R0)

| # | Task | Done when |
|---|---|---|
| 1 | Replace corpus-derived examples in `base.md` (24-vs-25, Trammell Crow from pair 06) with invented ones | No corpus text in any prompt |
| 2 | Trace each invented name through the 32 prompts and retrieved contexts | Each is labeled: in context, or not found |
| 3 | Audit all pairs for interview/article mismatch (28 and 63 are reported) | Each pair is matched, partial or mismatched |
| 4 | Confirm held-out queries use interview-side vectors only | A test fails if article vectors are used |
| 5 | Reconcile in the brief: who calibrated; 116 vs 355 elements; the 0.936 score with lexical 0.000 | Brief corrected |
| 6 | Describe condition A consistently (it includes neighbor articles) | §9 and §10 agree |
| 7 | Add `no_template` and rerun narrative labels | Distribution reported |
| 8 | Check whether provenance-tier boosting exists | Implemented, or recorded as dropped |
| 9 | Record the permission in the Phase 0.4 check, including any outlet rights still to confirm | Entry in DECISIONS.md |

---

## 2. Data partitions

| Set | Size | Contents | Use |
|---|---|---|---|
| `dev` | 8 | Old holdout (06 28 33 53 59 63 75 81) | Fidelity development |
| `sealed` | 12 | Drawn from the old 49 | Final test, opened once |
| `library` | 37 | The rest of the 49 | Retrieval, guide, prediction development |

- Draw `sealed` with a recorded seed, excluding pair 01, calibration-reviewed pairs, mismatched pairs and any the owner remembers well.
- If too few pairs qualify, shrink `sealed` and report it.
- Rebuild chains, indices, style aggregates and the guide without `sealed`.
- When developing on a library pair, exclude its own artifacts from context.
- These are not pristine: earlier extraction and aggregates saw them.

---

## 3. Prediction protocol (Q2)

### 3.1 Procedure

1. Show the notes only.
2. Record predictions.
3. **Freeze** them: save and hash the file.
4. Reveal the article.
5. Score, then write down why each miss happened.

Run it **by hand on 3 library pairs** first. Automate only after the fields prove scorable.

### 3.2 Prediction record

```json
{
  "pair_id": "NN",
  "predictor": "owner | model | baseline",
  "prompt_version": "predict_v1",
  "title_angle": {"text": "", "evidence_ids": [], "confidence": 0.0},
  "lede":        {"text": "", "evidence_ids": [], "confidence": 0.0},
  "thesis":      {"text": "", "evidence_ids": [], "confidence": 0.0},
  "keep":        ["span_id"],
  "cut":         ["span_id"],
  "research":    [{"question": "", "trigger_span_id": "", "reason": ""}],
  "tier": "hypothesis",
  "frozen_sha256": ""
}
```

The hash is stored beside the record in a log, not computed over itself.

### 3.3 Scoring

| Field | Score |
|---|---|
| Title angle, lede, thesis | hit / partial / miss, with one line of reason |
| Keep and cut | precision and recall against hand-checked use of each note span |
| Research | share of outside-the-notes article claims that a predicted question would cover |

### 3.4 Baselines

First lines of the notes; longest quote; random spans at the same keep rate; the model with no chains. Score model and baseline outputs blind and shuffled.

### 3.5 Learning from misses

Tag each miss: `not_in_notes`, `salience`, `framing`, `structure`, `unexplained`. Change a chain rule only when the same miss recurs on at least 3 pairs. Version every change.

---

## 4. Grounded drafting pipeline (Q1)

```
notes (+ research) -> fact sheet -> plan -> draft -> check
```

### 4.1 Fact sheet

```json
{
  "fact_id": "f_001",
  "text": "",
  "kind": "name | number | quote | event | description",
  "source": "interview | research",
  "span_ids": [],
  "url": null,
  "status": "clear | ambiguous | damaged",
  "speaker": "author | interviewee | unknown"
}
```

Check it by hand on 3 pairs before relying on it.

### 4.2 Stages

| Stage | Rule |
|---|---|
| Plan | 2-3 candidate theses, each citing fact IDs; choose one and outline |
| Draft | Facts come only from the sheet; gaps become `[VERIFY: ...]` |
| Check | Code matches names, numbers and quotes; model then human review other claims |

- Retrieved neighbor text is never evidence for a fact.
- Claim labels: `supported`, `interpretation`, `unsupported`, `contradicted`.
- Unsupported does not mean false.
- A short, honest draft is allowed. Do not force the 650-word floor when facts run out.

---

## 5. Experiments

Thresholds are proposals. Freeze them before viewing outputs.

### E1. Hedging

- Pairs 06, 33, 53, 75. Two prompts (cleaned current; flag-unclear, without silent spelling fixes) × three contexts (interview only, A, C) × 3 samples = 72 drafts.
- List damaged and clear control spans first.
- Score each: preserved, flagged, omitted, invented.
- **Withdraw "baked in"** if invention at least halves and no more than 10% of clear spans are flagged.

### E2. Controlled damage

- Damage known names, numbers, phrases and speaker labels in clean library interviews.
- Compare current prompt, flag-unclear and the §4 pipeline.
- Report invention rate by damage type.
- Include local and widely known names, to see whether repairs pull toward fame.
- Repeat samples to see whether invented names vary. Use token probabilities if the server build provides them.

### E3. Staged versus one-shot

Same model, pairs and context. Measure unsupported claims, false flags, editing minutes and blind preference.

### E4. Research gap

1. Label article claims absent from the notes: press material, outside background, interpretation, untraceable. Use library pairs only.
2. For 3-5 pairs build two packets:

| Packet | Built from | What it can show |
|---|---|---|
| `blind` | Research questions predicted from notes (§3) | A realistic gain |
| `oracle` | Searches for claims found in the article | An upper bound on fidelity only |

3. Compare drafts with no packet, `blind` and `oracle`.

The oracle packet leaks her selections, so never use it to score editorial quality. Exclude the article and its copies, prefer sources that predate it, and keep note text out of search queries. Label packets as reconstructed.

### E5. What carries the author (Q3)

| Arm | Context |
|---|---|
| 0 | Interview only |
| 1 | Fixed author guide |
| 2 | Random chains |
| 3 | Retrieved chains |
| 4 | Retrieved chains plus rules learned in §3.5 |

Use the same fact sheet in every arm. If arm 1 ties arm 3, keep the guide. If 3 does not beat 2, retrieval has not shown value.

---

## 6. Evaluation

- **Sealed run:** freeze prompts, rules and thresholds; then run prediction and E5 on `sealed`, 3 samples per arm.
- **Blind rating:** shuffled labels. The owner is the primary rater; a second rater is optional but valuable. Disclose that the rater is her spouse and system builder.
- **Separate scores:** fidelity (claim counts); theme, relationships, depth, coherence; voice.
- **Unit:** the interview. Samples do not increase the number of cases.
- **Q2 success:** the chain beats the strongest baseline on at least two thirds of sealed pairs for title, lede or thesis, reported field by field.
- **Reporting:** per-pair results, with and without outliers. Small differences are inconclusive.
- Drop `author_cos` and POS-Jaccard from headline results.

---

## 7. Phases and gates

| Phase | Work | Gate |
|---|---|---|
| R0 | Repairs and partitions | All §1 items closed; partitions recorded |
| R1 | Hand predictions; E1 | Fields are scorable; hedging verdict |
| R2 | Fact sheet and pipeline; E2, E3 | Fact sheet passes hand review |
| R3 | Automated prediction; E4 | Miss patterns documented |
| R4 | E5; freeze everything | Owner approves freeze |
| R5 | Sealed run and report | Report states wins, losses and inconclusive results |

### 7.1 Proposed additions to the repo

```
src/byline/predict/     predict, freeze, score
src/byline/factsheet/   extract, check
prompts/                predict_v1, factsheet_v1, plan_v1, draft_v1
configs/partitions.json
data/derived/predictions/  factsheets/  research/
```

---

## 8. Open decisions

1. Research finding or drafting tool first?
2. Is `[VERIFY]` markup acceptable in drafts?
3. Are the sizes and thresholds above acceptable?
4. Will there be a second rater?

## 9. Later branches

- Sentence-level retrieval of quote framing across unrelated topics (RQ1).
- A second local model on E1 and E2.
- A questions-back mode that asks the user about ambiguous spans before drafting.
- Passage-level operation labels in place of one label per article.
