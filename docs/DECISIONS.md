# Decision log (newest first)
<!-- Format: ADR-lite. Agents: check here before proposing an alternative to an existing choice. -->

## 2026-12-05: Thought-chain schema v1.2 (5 additive fields from pair-01 hand experiment)
- Status: accepted (user-approved; recorded in SPEC.md §4.2 + version header)
- Context: SPEC §16 pair-01 hand experiment validated §4.2 but found 5 gaps (experiments/pair01-hand-experiment/FINDINGS.md §6).
- Decision: Additive-only fields — `evidence[].offset`, `evidence[].source_section` (notes hybrid sub-types), `evidence[].speaker`, top-level `alignments[]` (excerpt→passage as tiered assertions), `narrative_structure` as object with own `tier`. SPEC bumped v1.1 → v1.2.
- Alternatives considered: No change until Phase 2 code exists (rejected — schema is cheaper to fix on paper); separate sidecar schema files (rejected — keeps §4.2 authoritative).
- Consequences: Extraction prompts (Phase 2) must emit these fields; retrieval may weight `match` quality and `speaker`.

## 2026-12-05: Tech stack approved (Python 3.12 + uv, llama-server-only LLM access, SQLite/JSONL/numpy)
- Status: accepted (recorded in SPEC.md §9; this entry is the kit's copy)
- Context: Local-first authorial-research system over a 58-pair corpus; spec v1.1 stack approval.
- Decision: Python 3.12 via uv; deps closed at openai, pydantic(+settings), spacy, numpy, typer, rich; dev: pytest, ruff. LLM/embeddings only via OpenAI-compatible `llama-server` HTTP. Storage: SQLite + JSONL + brute-force numpy vectors.
- Alternatives considered: Ollama / in-venv inference (rejected); sentence-transformers+torch (fallback only); FAISS/Qdrant/Postgres/graph DB (deferred until evidence); orchestration frameworks (rejected — linear pipeline).
- Consequences: Stack changes require a decision update here and in SPEC; fine-tuning gated behind Phase 6 (RQ6).

## 2026-12-05: User is sole commit/push authority
- Status: accepted
- Context: First commit made at user request; user then set a standing rule.
- Decision: The agent never commits or pushes. User commits/pushes after reviewing completed work with passing tests (typically per phase/feature).
- Consequences: Agents leave work staged-but-uncommitted (or just uncommitted); never run `git commit`/`git push` unprompted.

## 2026-12-05: Kit configured for a spec-only repo
- Status: accepted
- Context: bootstrap-project found no code, no git, no CI, no tests — only SPEC.md + corpus.
- Decision: Commands in AGENTS.md marked unverified until scaffolding exists; skills kept (code will follow the spec) but write-tests/investigate-bug procedures are provisional.
- Alternatives considered: Pruning code-oriented skills (rejected — SPEC §11 commits to building the pipeline).
- Consequences: Re-run evolve-kit after the first scaffold so commands become verified.

## 2026-12-05: Corpus permissions cleared by author's spouse (Phase 0.4 sign-off)
- Status: accepted
- Context: SPEC §13 risk #6 required confirming the right to process the corpus before Phase 1.
- Decision: User is married to Lindsey Wilson (author of the articles under study) and holds her explicit permission
  for this research. Local processing AND authorizing future use of corpus-derived material are cleared.
- Consequences: The "ask before publishing corpus text" boundary is lifted for research outputs the user produces;
  repo hygiene (corpus git-ignored, derived data regenerable) stays unchanged.

## 2026-12-06: Phase 2 uses the shared harness llama-server (127.0.0.1:1234)
- Status: accepted (Phase 2 plan approved 2026-12-06; client built in step 1 and verified live)
- Context: GPU (24GB) has no headroom for a second model server; SPEC §9.2 is model-agnostic. Spike `spikes/2026-12-06-shared-llm-server/` verified Byline-style calls to the harness's own llama-server work: ping, pair-01 JSON extraction, 5-call batch, no collisions.
- Decision: Point Byline at `http://127.0.0.1:1234/v1` (model = Qwen4-35B-A3B GGUF path) for Phase 2 LLM calls instead of launching `launch/chat.sh` on 8080. Thinking mode off per request (`enable_thinking:false` + `reasoning_effort:off`) or generous max_tokens; generous client timeouts.
- Consequences: No 8080 chat server needed; embedding server (8081) still deferred to Phase 4. If sharing causes session freezes, user restarts server and we revisit (e.g., CPU-offloaded E4B on 8080).

## 2026-12-06: Phase 5 holdout pairs selected (8/58, seed 20261206)
- Status: accepted (user-approved 2026-12-06)
- Context: Phase 5 requires 8-10 held-out pairs whose interviews are unseen; selection must precede Phase 2 extraction to avoid leakage. Method: random.Random(20261206).sample(sorted ids, 8) — deterministic, uncurated.
- Decision: Holdout = pairs 06, 28, 33, 53, 59, 63, 75, 81 (configs/holdout.json). 7 notes + 1 qa format; no actx pairs held out.
- Consequences: These pairs appear in NO thought-chain/alignment-consuming artifact before Phase 5. String alignment (step 3) may cover them (alignment is not chain extraction), but extraction (step 6) must assert exclusion.

## 2026-12-06: Editorial taxonomy trimmed to 8 ops after open-label pilot (Phase 2 step 4)
- Status: accepted
- Context: SPEC §3 lists ten base operations "trim/merge based on what actually appears in the corpus". Pilot: 5 diverse pairs (01 museum, 42 theater, 84 actx, 85 actx-casting, 05 qa) open-labeled by the LLM with no taxonomy shown — 30 labels, all span-cited.
- Decision: configs/editorial_taxonomy.json v1.0 — keep theme_extraction (widened to cover unifying-metaphor adoption), perspective_reversal, pattern_recognition, tension_identification, generalization (absorbs concrete-detail/statistic elevation), narrative_synthesis (absorbs scene-setting leads + timeline linearization); ADD selective_compression (keep/drop/foreground moves — 6/30 labels; none of SPEC's ten covers selection) and contextual_framing (beyond-interview material — 5/30 labels; critical provenance signal for thin-interview pairs). DROP contradiction_discovery, causal_reconstruction, implication_discovery, counterargument (0/30 pilot labels).
- Consequences: 5/58 pairs is a small pilot — dropped ops may reappear corpus-wide. Step-6 extraction must allow an "other_operation" escape (quote recorded, failures-file logged for a taxonomy patch) rather than force-fitting. Every op carries ≥1 verified exemplar span id.

## 2026-12-06: Pair 60 removed from the corpus as mispaired bad data
- Status: accepted (user-approved 2026-12-06: "bad data and can be removed"; raw copies removed on user follow-up)
- Context: Step-6 extraction failed pair 60 reproducibly with `evidence: []` — the model refused to cite evidence because the pair is a mispairing: `60-interview-circle theatre notes.txt` (Circle Theatre co-production notes) joined with `60-article-a+c_latinx theater.txt` (Teatro Dallas / Cara Mia / Cardona / Lozano), zero subject overlap (grep-verified).
- Decision: Delete both pair-60 files from `corpus/arts-and-culture-feature-pairs/` and from `data/raw/` (no recoverable copy remains — deliberate, user-approved exception to corpus immutability). Regenerate derived artifacts: segments (3,459 spans), manifest (57 rows), alignments (6,696, unchanged — pair 60 had zero overlaps), vectors, style profiles; delete pair-60 style files and the stale extraction_failures.jsonl. Update count assertions in tests (58→57 pairs, 116→114 files).
- Consequences: Corpus is now 57 pairs; extraction coverage is 49/49 non-holdout with zero unexplained failures. The QA-pair zero-overlap lesson now covers 5 pairs (05, 41, 51, 69 + holdout 81). Holdout set unaffected (60 was not held out).

### Addendum (2026-12-06, user-confirmed): port roles are settled
- **1234** = chat/generation (shared harness server) for all Byline LLM calls, Phases 2–6.
- **8081** = embeddings (`launch/embedding.sh`, EmbeddingGemma-2).
- **8080 / `launch/chat.sh`** = dormant artifact only — kept as a possible future fallback server, not used. Don't wire new code to it.

## 2026-12-06: Phase 5 context assembler — side-channel hybrid, offline query vectors
- Status: accepted (implementation follows the approved Phase 5 plan; deviation below is a corpus-format consequence, not a stack change)
- Context: SPEC §12 wants conditions A–D over held-out interviews. The cognitive/narrative pair channels are categorical label bags — hybrid.py notes they have no text-query shape, and holdout pairs have no pair-channel rows (extracting them is forbidden).
- Decision: (1) D's "hybrid retrieval" scores the three side channels (semantic/lexical/syntactic) under `configs/retrieval_weights.json` and attaches the thought chains / narrative records of the pairs those channels rank. (2) The semantic query vector is read from the target's own stored interview row, so context assembly is offline and deterministic (no embedding server). (3) Token estimates use chars/4 (conservative vs measured ~4.6); caps drop whole items, never mid-paragraph.
- Consequences: "retrieved thought chains/narratives" in §12 means retrieval-neighbor artifacts, not query-vector-similar ones — eval must judge them as such. If pair channels later get queryable structure (e.g. label-bag queries), D can be upgraded without touching A–C.

## 2026-12-06: Phase 5 human eval results + Phase 6 gate — NO FINE-TUNE
- Status: accepted (user decision 2026-12-06, after reviewing the human-eval tally)
- Context: User completed the §12 human-eval pass (all 8 pairs × 4 conditions × 5 criteria + rankings). Tally: criterion means A 0.513 / B 0.588 / C 0.700 / D 0.613; 1st-place wins B 3 / D 3 / C 2 / A 0. Full summary in `outputs/eval/HUMAN_EVAL_SUMMARY.md`.
- Evidence relevant to the SPEC Phase 6 rule ("fine-tune only if B–D reveal a systematic, retrieval-unfixable gap"):
  - No retrieval layer reliably improves over its predecessor on editorial quality.
  - The dominant systematic failure (garble-repair: inventing plausible content for damaged source lines) was constant across context depth — retrieval did not fix it and more retrieval did not worsen it.
  - User's own verdict: "partly" retrieval-fixable (missing entity names, speaker attribution); garble-repair "baked in"; any fine-tune should target hedging/flagging uncertainty on garbled text.
- Decision: **skip fine-tuning** — the SPEC Phase 6 trigger (B–D reveal a systematic, retrieval-unfixable gap in the modeled editorial behavior) is not met: no layer showed a systematic editorial deficit, and the dominant failure (garble-repair) is constant across context depth. If a future publish path needs it, garble-detection + hedging is the targeted fix, not general fine-tuning.
- Consequences: Phase 6 closes as "no fine-tune"; the project's remaining open threads are optional (hedge-prompt experiment, garble-detection ingestion gate, external write-up). RQ4: no graph-retrieval evidence emerged — flat store stands. RQ5: no per-writing-type evidence — `writing_types` stays reserved.
