# Plan: Phase 4 — Hybrid retrieval (SPEC §11 steps 14–15, §6, §9.3/§9.5)

Goal: All five retrieval channels (semantic, lexical, syntactic, cognitive, narrative) in a numpy
vector store, hybrid scoring with config-driven weights (RQ5), and the vocabulary-independent
cross-topic retrieval demo (step 15).

Out of scope: reranking / metadata filtering / retrieval diversity / context dedup (§6.1 extras —
add in Phase 5 only if the ablation ladder needs them); generation (Phase 5); fine-tuning (Phase 6);
modifying the existing lexical/syntactic channels (Phase 1, calibrated); new dependencies
(`openai` client already in stack); corpus mutation; starting/managing servers ourselves (user runs
`launch/embedding.sh`; CLI errors with a clear pointer if 8081 is down).

Approach: Two deterministic channels already exist (`data/indices/{pos,signature}_ngrams.npy`,
114×1024, blake2b signed hashing). Add three more in the same style: **semantic** — EmbeddingGemma-2
(768-d) served by the user's second llama-server on 8081 (§9.3 approved path), embedded per
paragraph with a disk cache, side-level vector = mean of paragraph vectors, L2-normalized;
**cognitive** — hashed bag over thought-chain operation labels + narrative-structure template steps
(49 non-holdout chains; model-free per §9.3); **narrative** — hashed bag over narrative
record template name + opening/conclusion/resolution attributes (49 records). Hybrid scoring is
weighted sum of per-channel cosine, weights in `configs/retrieval_weights.json` (per-writing-type
overrides optional, single default profile first). Rejected: FAISS/server (SPEC §9.5 numpy-only);
sentence-transformers fallback (§9.3 — excluded, pulls torch); pair-level whole-text embeddings
(article side can exceed the 8192-ctx server; paragraph level also future-proofs passage retrieval).

Holdout: thought chains and narrative records exist only for the 49 non-holdout pairs, so
cognitive/narrative rows are 49. Semantic/lexical/syntactic cover all 57 pairs; `byline retrieve`
excludes holdout ids by default (from `configs/holdout.json`) with `--include-holdout` override —
library semantics for Phase 5 stay clean.

Files to touch:
- `src/byline/common/embed.py` (new) — 8081 client: batch `/v1/embeddings`, retries, connection
  error pointing at `launch/embedding.sh`; `byline embed-ping`
- `src/byline/store/vectors.py` (new) — paragraph embedding cache + side aggregation →
  `data/indices/semantic_embeddings.npy` (+ JSON row map, matching Phase 1 sidecar format)
- `src/byline/retrieval/channels.py` (new) — cognitive + narrative deterministic vector builders
  from thought_chains.jsonl / narrative.jsonl (same hashing idioms as style/vectors.py)
- `src/byline/retrieval/store.py` (new) — loads all 5 `.npy` channels + row maps, per-channel
  cosine, holdout filtering
- `src/byline/retrieval/hybrid.py` (new) — weighted scoring, `configs/retrieval_weights.json`
  loading + validation
- `src/byline/cli.py` — `byline embed-ping`, `byline embed --side all` (cache-aware),
  `byline channels-cognitive/narrative`, `byline retrieve` (query text, --channels, --weights,
  --top-k, --include-holdout), `byline retrieval-demo`
- `configs/retrieval_weights.json` (new) — default weights + provenance
- `tests/test_embed.py`, `tests/test_retrieval_store.py`, `tests/test_retrieval_hybrid.py`,
  `tests/test_retrieval_channels.py` (mocked HTTP; live test under `BYLINE_LIVE=1`)
- `outputs/retrieval-demo.md` (generated, git-ignored) — cross-topic demo results

Risks / unknowns:
- EmbeddingGemma task prefixes: model card recommends a query/document convention; verify
  empirically in step 1 (same-topic vs unrelated cosine, with/without prefix) before the batch job
  and record the choice in the sidecar metadata.
- VRAM contention with the harness's chat server: embeddinggemma-2 Q4_K_XL is ~176 MB; smoke test
  in step 1 must confirm the chat server on 1234 stays healthy after 8081 is up.
- Cognitive channel with only 4 operation labels in heavy use (narrative_synthesis 26) — vectors
  will be coarse; acceptance is "sensible neighbors", not fine-grained discrimination.
- Cross-topic demo (step 15) needs a real transfer example; Phase 1 nearest-neighbor work
  (01 Kimbell gold ↔ 51 Kimbell Maya, POS 0.91) is the starting candidate, but 63 is holdout —
  demo must use non-holdout pairs; if no clean example exists we report honestly (finding, not bug).
- Existing `.npy` row counts: verify 114 (post pair-60 removal) before building on them.

Steps:
- [x] 1. `common/embed.py` + `byline embed-ping`: batch embedding client against 8081, clear error
      if server down. (verify: ping OK; live test embeds 2 texts; same-topic pair-01
      article↔interview cosine > unrelated-pair cosine; chat server 1234 still healthy after;
      prefix decision recorded.)
      — 2026-12-06: done; `EmbedConfigError`/`EmbedServerError` (connection → points at
      `launch/embedding.sh`; 501 → points at `--embeddings`), batched `embed_texts` re-sorts by
      index and raises on count mismatch, `byline embed-ping` → dim 768 in 0.2s. Live checks:
      same-topic (01 art↔01 int) 0.833 vs unrelated (01 art↔42 int) 0.647 — clear separation;
      `query: ` prefix changes cosines by ≤0.008 (noise) → **DECISION: no prefixes, symmetric
      embedding** (recorded for the step-2 sidecar). Chat server 1234 healthy (PONG) after 8081
      traffic. 9 tests (8 mocked + 1 live-gated).
- [x] 2. Semantic vectors: paragraph-level embed job with disk cache (`data/indices/embed_cache/`
      keyed by span-id hash) → aggregate to 114 side vectors → `semantic_embeddings.npy` + JSON
      row map. (verify: row map covers all 57 pairs × 2 sides; re-run is a cache no-op; L2 norms
      ≈ 1; pair-01 spot-check sensible.)
      — 2026-12-06: done; `store/vectors.py` + `byline embed` (--side/--dry-run). Cache key hashes
      (pair, span_id, **text**) — deviation from span-id-only so regenerated text re-embeds
      (noted in PROGRESS). Scope: article `paragraph` + interview FIRST_CLASS_SECTIONS = 3142 spans.
      Required a `launch/embedding.sh` fix (--batch-size/--ubatch-size 4096; a 539-tok paragraph
      exceeded the default 512 physical batch). Built in 30s; re-run = cache no-op (0.7s, 0 misses);
      114 rows, norms = 1.000000, row order matches pos_ngrams sidecar; pair-01 art↔int 0.950 >
      unrelated 0.877; 01 art↔51 art 0.893 (step-6 transfer anchor looks viable). 15 tests.
- [x] 3. Cognitive + narrative channel vectors from thought_chains.jsonl + narrative.jsonl
      (deterministic hashed bags, §9.3 model-free idioms). (verify: 49 rows each; pair-01
      neighbors plausible — observation-template chains cluster; unit tests on feature builders.)
      — 2026-12-06: done; `retrieval/channels.py` + `byline channels` CLI (--channel
      cognitive|narrative|all, --dry-run; single command instead of the plan's
      channels-cognitive/narrative pair). Cognitive = op label (+ other_operation_label) +
      arrow-normalized narrative_structure steps (handles both "->" 36 / "→" 13 drifts);
      narrative = template name + opening/conclusion/resolution + paragraph-role histogram
      (role counts = superset of plan, for discrimination at n=49). Outputs
      `data/indices/{cognitive,narrative}_features.npy` (49×1024, pair-level rows,
      sidecar `row_kind: "pair"` for the step-4 join) + holdout guard reuses
      editorial HoldoutPairError. Verified: pair-01 narrative top-3 all observation-template
      (34/73/02, 0.96/0.95/0.94), cognitive top-3 all theme_extraction; norms=1, no zero rows,
      both pair sets = the 49 non-holdout pairs. 10 new tests → 241 pass + 4 skips; ruff clean.
- [x] 4. `retrieval/store.py` — load 5 channels + row maps, brute-force cosine, holdout
      filtering. (verify: unit tests; every channel returns its own top-1 for an exact-match
      query vector; missing-channel error is clear.) Done 2026-12-06: `RetrievalStore` lazy-loads
      all 5 channels with sidecar validation (dim/rows/dup/side-kind/NaN → ChannelCorruptError;
      missing → ChannelMissingError naming the build command); registry order = SPEC §6.1
      (semantic, lexical, syntactic, cognitive, narrative). Row-kind reconciliation (PROGRESS 17
      open question resolved): channels keep native rows; `pair_row_indices` is the step-5 join
      helper — a pair-level channel contributes the same score to both sides of its pair.
      Holdout pairs excluded from `search`/`candidate_indices`/`pair_ids` by default
      (`include_holdout=True` override → CLI `--include-holdout`); self/same-pair exclusion is
      caller policy via `exclude_indices` (Phase-1 leakage rule lives in demos/hybrid, not the
      substrate). Brute-force dot product on L2-normalized rows (§9.5); zero rows (pair 30)
      score 0; ties break by row index. Verified: 31 new tests (synthetic + real-data
      acceptance: all 5 channels exact-match top-1, 98/98/98/49/49 candidates, no holdout leak)
      → 272 pass + 4 skips; ruff check + format clean.
- [x] 5. Hybrid scoring + `configs/retrieval_weights.json` + `byline retrieve` CLI.
      (verify: mocked tests — weights actually change ranking; semantic-only query on
      "gold artifacts" returns pair 51-type Kimbell neighbors; weights file validated on load.)
      Done 2026-12-06: `retrieval/hybrid.py` (weighted-mean `hybrid_rank` over per-channel
      cosines; pair channels join both sides via pair id; rows missing a channel renormalize
      over active weights; pair-only queries return pair-level hits with side=None) +
      validated `load_weights` (unknown channels/negative/NaN/bool/zero-sum rejected) +
      deterministic text→vector builders (`lexical_query_vector`, `syntactic_query_vector` —
      same feature texts/streams as the corpus channels; count>=1 for short queries) +
      `byline retrieve` CLI (cognitive/narrative rejected for text with a pointer to
      `RetrievalStore.search`). 35 new tests; live acceptance ran: "gold artifacts" semantic-only
      → #1 pair 01 article (Kimbell gold), pair 51 article #7; narrative query → 51/04/01.
      Full check: ruff clean, 306 pass + 5 skips (311 with BYLINE_LIVE=1).
- [x] 6. Cross-topic demo (step 15) → `byline retrieval-demo` → `outputs/retrieval-demo.md`:
      vocabulary-independent move transfer across topics, each channel's independent top-3 shown
      side by side, hybrid vs single-channel comparison. (verify: demo renders; acceptance anchor
      met — a pair whose editorial move transfers across a different topic is located and
      documented; user reviews.)
- [x] 7. Full check + closeout: `uv run ruff check . && uv run ruff format --check . &&
      uv run pytest -q`; update PLAN/PROGRESS/LESSONS. (verify: clean; corpus untouched.)

Done when: all five channels produce vectors and return sensible results independently;
`byline retrieve` scores hybrid with config-driven weights; the cross-topic retrieval demo succeeds
(or the failure is documented as a finding); `ruff check` + `pytest` pass; corpus untouched; work
left uncommitted for user review (standing rule).

**SPEC Phase 4 acceptance:** each channel independently returns sensible results; the cross-topic
retrieval demo succeeds; weights are config-driven.