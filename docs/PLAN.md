# Plan: Phase 5 — Generation PoC (SPEC §11 steps 16–18, §12)

Goal: Produce one article per held-out interview under four cumulative ablation
conditions (A baseline → D full hybrid), with full retrieval provenance, then
evaluate (automated metrics + human-review packets). Generation runs on the
shared 1234 model (same as extraction/calibration; DECISIONS 2026-12-06),
retrieval from the finished Phase-4 store.

Out of scope: fine-tuning (Phase 6 gate); graph DB vs flat decision (RQ4 —
observe retrieval-relevance data, decide later); per-writing-type weights
(RQ5 — `writing_types` stays reserved until eval evidence); LLM-judge scoring
(secondary metric — deferred, human eval is primary per §12); prompt-engineering
iterations beyond one pilot review; the "By" paragraph-role quirk (carried).

Approach: Build a per-condition **context assembler** (`generate/context.py`)
that turns a held-out interview into typed sections — A: semantic-RAG neighbor
examples; B: + lexical/syntactic refs + author style profile; C: + retrieved
thought chains; D: + narrative structures via hybrid retrieval — each carrying
provenance (pair id, channel, score) so every generated sentence budget is
auditable. Conditions are cumulative: B⊃A, C⊃B, D⊃C, so gains attribute
cleanly (§12). Prompts live in `prompts/` as one base + three small addenda.
`byline generate` runs pair×condition, writes `outputs/generation/<pair>/<cond>/`
(article + manifest with tokens/latency/retrieved ids), mocked in tests, live on
1234 for the real run. Evaluation reuses existing machinery: `align/string_align`
(source fidelity, quote accuracy), POS n-gram + sentence-length distance
(structural), style vectors (lexical consistency), manifest accounting (efficiency,
provenance integrity). Human eval is a rendered side-by-side packet per pair with
the §12 rubric — the user is the primary judge. Rejected: LangChain/prompt
frameworks (no new deps, SPEC §9.7 closed); generating from held-out *articles*
(leaks the reference); one shared prompt with conditional blocks instead of
addenda (attribution gets murky).

Holdout guard (step 16, pre-verified): library = 49 non-holdout pairs
(chains/narrative/style/vectors all built without holdout); `RetrievalStore`
excludes holdout rows by default; demo + generator assert the queried interview
IS a holdout pair and every retrieved id is non-holdout.

Files to touch:
- `src/byline/common/llm.py` — add `chat_text` (plain completion + usage capture); reuse client/retry
- `src/byline/generate/context.py` — condition contexts A–D + provenance + holdout assertions
- `src/byline/generate/prompts.py` — assemble base + cumulative addenda; token estimates
- `src/byline/generate/run.py` — generation runner + manifest writer
- `prompts/base.md`, `prompts/condition_b.md`, `condition_c.md`, `condition_d.md`
- `src/byline/eval/auto_metrics.py` — automated §12 metrics from outputs + sources
- `src/byline/cli.py` — `byline generate`, `byline eval-packets` commands
- `tests/test_generate_context.py`, `tests/test_generate_run.py`, `tests/test_auto_metrics.py`
- `outputs/generation/`, `outputs/eval/` (git-ignored artifacts)

Risks / unknowns:
- Shared 1234 server may freeze mid-run (DECISIONS consequence) → runner writes
  per-condition files immediately and resumes (`--skip-done`); user restarts server if needed.
- Held-out interview length vs model context → runner trims to interview-only
  (articles never enter prompts), logs prompt tokens; pilot on pair 06 first.
- QA-format pair 81 → its interview is meta-advice style; generate as-is (honest
  test of format heterogeneity, risk #7).
- Hallucinated quotes in generated articles → quote-accuracy metric measures it;
  this is expected output to evaluate, not a bug to pre-filter.
- n=8 holdout → evaluation noise (risk #10); paired A–D comparison per interview
  cancels variance; human eval primary.

Steps:
- [x] 1. `chat_text` in `common/llm.py` (plain text completion, retries, usage
      capture). (verify: unit tests with mocked httpx; live ping optional.) — DONE
      2026-12-06: `ChatResult` dataclass (text + prompt/completion/total tokens);
      retry trigger = empty reply only (thinking-server gotcha); connection errors
      surface, not retried. 8 mocked tests + 1 live test (passed on 1234).
- [x] 2. `generate/context.py` — context assembler A–D from interview +
      RetrievalStore + chains/narrative/style artifacts, typed sections with
      provenance, holdout assertions, per-section token caps. — DONE
      2026-12-06: `CONDITION_SECTIONS` registry + cumulative assemble; offline
      semantic query (stored interview row) + hashed lexical/syntactic queries;
      D ranks side channels (pair channels have no query shape — DECISIONS).
      15 synthetic tests; pair-06 smoke totals A 4.8k / B 6.7k / C 8.4k /
      D 8.7k est. tokens, zero holdout leakage.
      (verify: synthetic-store unit tests; real-data smoke — pair 06 interview →
      4 contexts, all retrieved ids non-holdout, B⊃A ⊂ C ⊂ D section nesting.)
- [x] 3. `prompts/` base + addenda + `generate/prompts.py` assembly. — DONE
      2026-12-06: base.md + condition_{b,c,d}.md (cumulative addenda); 
      `build_prompt(sections, condition)` -> `PromptBundle` (messages, section_names,
      token estimate, sha256 for manifests); section/condition mismatch raises.
      (verify: snapshot test — condition prompts contain exactly the expected
      sections, cumulative ordering, base identical across conditions.) — 15 tests
      green; real pair-06 smoke: A 5.2k / B 7.4k / C 9.2k / D 9.7k est. tokens,
      prefix property + base identity hold on real data.
- [x] 4. `generate/run.py` + `byline generate --pair --conditions --dry-run`
      (manifest: prompt hash, token estimate, latency, retrieved ids; `--skip-done`).
      (verify: mocked-LLM end-to-end test writes article+manifest per condition.)
      — DONE 2026-12-06: `generate_one` + resumable `run_holdout_generation`
      (unit = pair×condition; article.md + manifest.json written per unit
      immediately; failures file, never silent); `byline generate --pair
      --conditions --all --dry-run --show-prompt --force`. Manifest carries
      prompt_sha256, per-section token estimates + retrieved ids, server token
      usage, latency. 12 mocked tests; dry-run verified on pair 06 (A 5,180 /
      D 9,695 est. tokens — matches step-3 smoke); non-holdout pair refused.
- [x] 5. Live pilot: generate pair 06 × conditions A–D on 1234.
      (verify: outputs exist, plausible length; **user reviews pilot** before
      the full batch — go/no-go on prompt quality.) — DONE 2026-12-06:
      4/4 units generated on shared 1234 (Qwen4-35B-A3B IQ4_XS), 1373/1072/
      1412/1406 words (A/B/C/D), zero failures, quote spot-check verbatim
      against pair-06 interview. **User review pending (go/no-go).**
- [x] 6. `eval/auto_metrics.py` — DONE 2026-12-06. `byline eval-metrics --pair NN`
      → `outputs/eval/<pair>/metrics.json`; quote ladder (verbatim/near/
      paraphrase/unsupported, min-match-block=4), sentence traceability, POS
      2g/3g jaccard+containment + sentence-length distance, TTR/signature/
      author-profile cosine (holdout excluded), manifest provenance checks.
      23 fixture tests; pilot run: 0 unsupported quotes, prov OK ×4, D
      lowest-fidelity sentence = known round-4 residue (convergent validity).
      File is `src/byline/eval/auto_metrics.py`, tests `tests/test_auto_metrics.py`.
- [x] 7. `byline eval-packets` — render `outputs/eval/<pair>.md`: A–D side by
      side + reference article + §12 rubric checklist. — DONE 2026-12-06:
      `src/byline/eval/packets.py` + `byline eval-packets --pair NN | --all
      --conditions` → packet with auto-metrics table (if metrics.json exists),
      source interview, reference article, per-condition article + manifest
      snapshot + §12 human rubric (5 criteria + fidelity flag, 24 checkboxes),
      overall ranking questions. 11 fixture tests. Pilot 06 rendered; all 8
      pairs rendered. **User format review pending with the human-eval pass.**
- [x] 8. Full ladder run: 8 pairs × 4 conditions on 1234; auto metrics on all.
      — DONE 2026-12-06: 28 units generated (06 skipped as done) + 4 pilot =
      32/32, **0 failures** (`outputs/generation_failures.jsonl` empty),
      29,706 completion tokens, mean latency 11.9s. Auto metrics on all 8
      pairs; aggregate table `outputs/eval/metrics_table.md`. Notable: pair
      28/A 11/11 unsupported quotes (fidelity 0.045); 59/B 4 unsupported;
      33/D, 59/A 1 each. Aggregate unsupported: A 12 / B 4 / C 0 / D 1.
- [x] 9. Full check + closeout. — DONE 2026-12-06: `ruff check` ✓,
      `ruff format --check` ✓, pytest **399 passed / 6 skipped**. PLAN/PROGRESS/
      LESSONS updated; corpus untouched; work left uncommitted (rule 9).

Done when: comparable A–D outputs exist for all 8 held-out interviews with
provenance manifests; automated metrics table produced; human-eval packets
rendered for user review; full check passes; corpus untouched; work left
uncommitted for user review (standing rule).

**SPEC Phase 5 acceptance:** comparable outputs per condition on the same
held-out interview; ablation attribution (which layer earns its context budget).