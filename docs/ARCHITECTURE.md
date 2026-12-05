# Architecture

<!-- Filled in by the bootstrap-project skill from repo evidence; refined by evolve-kit. -->
<!-- Agents read this to avoid exploring blindly. Keep it a map, not a manual. -->

## Purpose and scope
Local-first system that learns one author's editorial reasoning from interview→article
pairs and reproduces it via structured multi-channel retrieval. Research hypotheses RQ1–RQ6
and the phase plan live in `SPEC.md` (§2, §11) — this file is only the map.

**Current state: spec-only.** No code, no `pyproject.toml`, no `src/`, no git repo exists yet.

## Planned components (SPEC §8, §10 — none built yet)
| Piece | Role |
|---|---|
| Corpus Ingestion → `data/raw/` | normalize encoding, strip headers; corpus stays read-only |
| Segmenter | format-adaptive: notes / Q&A / answers-only → span-ID'd excerpts & passages |
| NLP (spaCy) | POS, dependency, sentence segmentation (deterministic vectors) |
| Style Analyzer | Layers 1–2: lexical + syntactic profiles |
| Passage Aligner | excerpt ↔ passage matching (feeds editorial analysis + fidelity metric) |
| Editorial Analyzer / Thought-Chain Extractor | Layer 3; schema §4.2; provenance tier on every element |
| Narrative Analyzer | Layer 4; template mapping incl. `no_template` bucket |
| Knowledge Store | SQLite + JSONL + numpy `.npy` vectors (no FAISS/Qdrant/graph DB) |
| Retrieval Orchestrator | 5 independent channels + weighted hybrid scoring + rerank |
| Generate / Eval | context assembly → `llama-server` chat; ablation ladder A–D; human eval primary |

## Data flow
`corpus/` (raw, read-only) → `data/raw/` (normalized, read-only) → `data/derived/`
(segments, profiles, chains — all mutation happens here) → `data/indices/` (.npy) →
retrieval → `outputs/` (generated articles + provenance-attributed explanations).
Invariant: every derived object references original source spans; provenance tiers
(`author_documented` > `model_inferred` > `hypothesis`) never merge or upgrade (SPEC §3.5, App. B).

## Integrations
- **LLM:** only via OpenAI-compatible HTTP to local `llama-server` instances
  (chat :8080, embeddings :8081); config via `.env` (`LLAMA_*`, `EMBED_*`).
  Binary present at `~/Applications/projects/llama.cpp/build/bin/llama-server` (verified 2026-12-05).
- **Prompts:** versioned files in `prompts/` — never inline prompt strings in code paths that change results.
- **Packaging:** uv-managed venv; `byline` CLI via `uv run`. System Python is 3.14 —
  the spec pins Python 3.12; let uv manage the interpreter (`uv python pin 3.12`).

## Key corpus facts (verified)
- 116 `.txt` files = 58 pairs, prefixes 01–85 with gaps; every prefix appears exactly twice.
- Sections: 55 `a+c`, 3 `actx` (authorship of `actx` files unconfirmed).
- Interview files are heterogeneous: author field notes vs Q&A transcripts vs answers-only — segmentation must adapt (SPEC §1.1).