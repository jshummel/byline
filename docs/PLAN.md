# Plan: Research Brief — the definitive in-repo write-up of Byline

Goal: Produce one long-form, paper-style markdown document (`docs/RESEARCH_BRIEF.md`)
that tells the *entire* Byline story in extreme detail: the initial idea and goal,
the considerations and rejected alternatives, every significant decision and why,
the tech stack and its rationale, how the RAG knowledge bases are built and how
retrieval shapes generation, how it was developed phase by phase, and the results
including the headline negative finding. Synthesized from SPEC.md, docs/DECISIONS.md,
docs/PROGRESS.md, docs/LESSONS.md, docs/ANTI_PATTERNS.md, docs/ARCHITECTURE.md,
outputs/phase5-final-report.md, outputs/eval/HUMAN_EVAL_SUMMARY.md, and
outputs/eval/metrics_table.md.

Out of scope: README (deferred by user); code or config changes; external
publication or submission; new literature research beyond a short, cited
"how the science frames this" section (RAG, persona/style prompting, faithfulness
vs. fluency); modifying any corpus-adjacent generated data.

Approach: A single narrative document (length whatever completeness requires; user removed the
4–6k cap on approval), written section-by-section
from existing in-repo evidence — no new experiments, no new data. Paper-style
structure (abstract → motivation → system → results → discussion) but far more
disclosure than the 145-line final report: design *rationale* and *rejected
alternatives* get their own treatment (from DECISIONS.md and SPEC §5/§9), and the
RAG machinery (5-channel store, hybrid scoring, context assembly, provenance
invariant) is explained from first principles for a technically literate reader
who wasn't in the room. A short science-context section anchors the finding
against known RAG/hallucination literature (a handful of real citations, verified
via literature search — no invented references). Corpus text is kept to short
fragments only (names, single phrases) to respect the SPEC §13 #6 caution; the
file lives in tracked `docs/` but the user reviews before any commit/push (rule 9).
Rejected: putting it in `outputs/` (git-ignored → would vanish on fresh clone, the
exact problem we're solving); splitting into multiple files (user asked for one
document); rewriting SPEC.md (it stays the design source of truth; the brief is the
retrospective narrative).

Files to touch:
- `docs/PLAN.md` — this plan (overwrites the closed Phase 5 plan; its record lives
  in PROGRESS.md/git history)
- `docs/RESEARCH_BRIEF.md` — the deliverable (new)
- `docs/PROGRESS.md` — append completion entry at the end

Risks / unknowns:
- Length vs. quality: "extreme detail" invites bloat; mitigated by the fixed
  section outline below and a soft 4–6k word target.
- Citations: only include references I can verify exist (feynman literature
  search); if a claim lacks a real anchor, state it as project observation instead.
- Corpus-quote caution: fragments only; if the user later publishes the brief
  anywhere, fragments get a second look (flagged in the doc itself).
- The 4–6k words is a lot of synthesis; steps are chunked so each section can be
  reviewed/edited before the next is written.

Outline (fixed):
1. Abstract — the question, the system, the headline result in ~200 words.
2. Origin & goals — the idea (model one author's editorial reasoning), what
   "success" meant up front (SPEC §2 research objectives, §14 open questions),
   what was explicitly out of scope from day one (§15).
3. The corpus as ground truth — 58→57 pairs, format heterogeneity, the
   telegraphic-shorthand problem, pair-60 removal as a data-integrity lesson.
4. The four-layer author representation — profiles, thought chains, narrative
   templates, style vectors; provenance tiers and the EXTRACTED_FROM invariant.
5. The knowledge store & the graph question — SQLite+JSONL+numpy; why NOT
   FAISS/Qdrant/graph-DB at this scale (§5.4, §9.5); RQ4 outcome.
6. Retrieval, explained — the 5 channels and what each measures; hybrid scoring;
   how a channel's vectors are built (embeddings vs. deterministic structural
   vectors); how retrieval results become prompt context and thereby shape
   generation (A–D ladder as the vehicle); the holdout guarantee.
7. Tech stack & why — uv/Python 3.12, the OpenAI-compatible HTTP boundary
   (model-agnosticism), llama-server for both chat and embeddings, spaCy,
   pydantic/typer/rich, and the explicit rejected list (torch, Ollama, FAISS,
   orchestration frameworks) with the reasoning from SPEC §9.
8. How it was built — phases 0–5 as a development narrative (PLAN/PROGRESS as
   evidence), prompt-hardening history (soft rules fail; examples work), the
   user-gate points (pilot review, round-4 go/no-go), test culture (399 tests).
9. The experiment — ablation ladder design, cumulative conditions, metrics
   (auto secondary / human primary per §12), zero-leakage verification.
10. Results — auto metrics table, human eval tally, the C-rubric vs
    D-ranking split, per-layer ablation attribution.
11. The headline finding — garble-repair fabrication: constant across context
    depth; the 75/D metric inversion; what it means for RAG systems generally.
12. What the science says — short section: RAG (Lewis et al. 2020),
    attribution/faithfulness work, hallucination-in-summarization literature;
    3–6 verified citations positioning the finding. No invented references.
13. Research questions answered — RQ1–RQ6 table with outcomes.
14. Limitations & threats to validity — n=8, single model, grading hazards,
    auto-metric ceilings.
15. Verdict & what would come next — Phase 6 gate (no fine-tune), the three
    parked threads (hedge prompt, garble-detection gate, external write-up).

Steps:
- [x] 1. Literature anchors: verify 3–6 real citations for §12 via
      feynman_science_database_search (RAG, faithfulness/hallucination).
      (verify: each citation has a resolvable ID/DOI/URL recorded in a scratch
      note; zero unverifiable references make it into the doc.)
      — DONE 2026-12-06: 6 verified: arXiv 2005.11401 (Lewis RAG, NeurIPS 20),
      2312.10997 (Gao RAG survey), 2202.03629 (Ji hallucination survey, ACM
      CSUR, DOI 10.1145/3571730), 2111.09525 (Laban SummaC, TACL), 2305.06311
      (Yue attribution eval, EMNLP F), NAACL 10.18653/v1/2021.naacl-main.383
      (Pagnoni FRANK). Rejected 2 wrong ID guesses (2005.00741 = 5G paper;
      2203.08913 = Memorizing Transformers) — verified by lookup, not memory.
- [ ] 2. Draft §1–3 (abstract, origin, corpus).
      (verify: user-readable; every factual claim traces to SPEC/PROGRESS;
      no corpus quotes longer than a phrase.)
- [ ] 3. Draft §4–7 (representation, store, retrieval-explained, stack).
      (verify: the retrieval section correctly describes the shipped 5-channel
      store — cross-checked against src/byline retrieval code, not just SPEC.)
- [ ] 4. Draft §8–9 (development narrative, experiment design).
      (verify: dates/numbers match PROGRESS.md entries.)
- [ ] 5. Draft §10–12 (results, headline finding, science context).
      (verify: every number matches metrics_table.md / HUMAN_EVAL_SUMMARY.md;
      citations from step 1 only.)
- [ ] 6. Draft §13–15 (RQ table, limitations, verdict) + final polish pass:
      internal consistency, word count in 4–6k, read the whole doc end-to-end.
      (verify: spot-check 5 numeric
      claims against sources; corpus-fragment audit.)
- [ ] 7. Closeout: append PROGRESS.md entry; leave uncommitted for user review
      (rule 9). (verify: `git status` shows only PLAN/PROGRESS/RESEARCH_BRIEF.)

Done when: `docs/RESEARCH_BRIEF.md` exists as a complete, internally consistent,
complete paper-style narrative covering all 15 outlined sections; all numbers
trace to in-repo evidence; all citations are real; no full corpus passages
quoted; work left uncommitted for the user.