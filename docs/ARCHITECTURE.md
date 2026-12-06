# Architecture

<!-- Map of the built system. Update when structure changes, not per-commit. -->

**State as of 2026-12-06:** Phases 0–6 of SPEC.md complete. ~50 source modules under
`src/byline/`, 20 CLI commands, 27 test files (399 tests), full derived-data pipeline
built and run. The narrative retrospective lives in `docs/RESEARCH_BRIEF.md`.

## Data flow (pipeline order)

```
corpus/arts-and-culture-feature-pairs/  (READ-ONLY, 57 pairs / 114 files)
  │  byline normalize            → data/raw/ (cleaned text) + data/derived/normalize_manifest.jsonl
  │  byline manifest             → data/derived/manifest.jsonl (57 rows; held_out flags for 8 pairs)
  │  byline parse                → data/derived/parse/*.jsonl (spaCy sentences/tokens)
  │  byline align                → data/derived/alignments.jsonl (interview↔article spans)
  │  byline segment              → data/derived/segments.jsonl (3,459 spans)
  │  byline extract-chain        → data/derived/thought_chains.jsonl (49 chains, 8-op taxonomy,
  │                                tiered elements: author_documented vs model_inferred)
  │  byline narrative            → data/derived/narrative/narrative.jsonl (49 chains, 4 templates;
  │                                failures → data/derived/narrative_failures.jsonl, empty in final run)
  │  byline style-profile        → data/derived/style/ (228 profiles)
  │  byline build-vectors        → data/indices/*.npy/.json (semantic 768-d EmbeddingGemma-2;
  │                                lexical & syntactic 1024-d blake2b signed hashing; cognitive/narrative channels)
  │  byline retrieve             → hybrid 5-channel retrieval (store excludes holdout pairs)
  │  byline generate             → A/B/C/D conditions (baseline / +cognitive / +narrative / full)
  │  byline eval-metrics, eval-packets → outputs/eval/ (git-ignored)
```

## Source layout (`src/byline/`)

- `cli.py` — Typer app; all commands (`byline <cmd>`): config, llm-ping, embed-ping,
  extract-chain, calibration-sheet, align, manifest, style-profile, build-vectors, parse,
  normalize, segment, narrative, embed, channels, retrieve, retrieval-demo,
  narrative-report, generate, eval-metrics, eval-packets.
- `common/` — config (pydantic-settings, `.env`), LLM client, embedding client.
- `ingest/` — normalize + manifest (corpus intake, provenance).
- `parse/`, `align/` — spaCy parsing; string alignment of interview→article spans.
- `segment/` — span segmentation + segment store.
- `editorial/` — thought-chain schema, extraction, calibration (SPEC §4.2 format).
- `narrative/` — narrative analysis (4 templates), metrics, report.
- `style/` — lexical / syntactic / semantic style profiles.
- `store/`, `retrieval/` — vector store (numpy `.npy` + `.json`), 5 channels, hybrid
  scoring with per-channel weights (`configs/retrieval_weights.json`).
- `generate/` — context assembly + prompts (`prompts/base.md`, `condition_{b,c,d}.md`) + runner.
- `eval/` — automatic fidelity metrics + human-eval packet assembly.

## Services (never in-venv inference — SPEC §9.2)

- **Chat:** OpenAI-compatible `llama-server`. Code default `127.0.0.1:8080`
  (`launch/chat.sh`, gemma-4-E4B); during development the shared harness server at
  `127.0.0.1:1234` (Qwen4-35B-A3B) was used via `.env` `LLAMA_BASE_URL` (DECISIONS 2026-12-06).
  Thinking-off requires BOTH `enable_thinking:false` and `reasoning_effort:off` per request.
- **Embeddings:** second `llama-server` at `127.0.0.1:8081` (`launch/embedding.sh`,
  EmbeddingGemma-2, 768-d, symmetric, no task prefixes); `--ctx-size/--batch-size 4096`
  needed for long paragraphs.

## Config & holdout

- `configs/`: `editorial_taxonomy.json` (8 ops), `narrative_templates.json` (4 templates),
  `retrieval_weights.json` (semantic .4 / lexical .2 / syntactic .2 / cognitive .1 / narrative .1),
  `holdout.json` (pairs 06 28 33 53 59 63 75 81, seed 20261206 — excluded from chain
  extraction, store, and generation).
- `.env` (git-ignored): `LLAMA_BASE_URL`, `LLAMA_MODEL`, `EMBED_BASE_URL`, `EMBED_MODEL`, `EMBED_DIM`.

## Data directories (all git-ignored except code)

- `data/raw/`, `data/derived/` — pipeline artifacts; **regenerate, never hand-edit**.
- `data/indices/` — vector arrays + id maps.
- `outputs/` — eval packets, metrics, reports.
- `corpus/` — the raw interview/article pairs; **read-only, never mutate**.