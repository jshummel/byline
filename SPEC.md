# Byline — Authorial Cognition & Writing System

**Project name:** Byline
**Repo:** `byline`
**Project type:** Local-first LLM / RAG / NLP research
**Status:** Build-ready specification (v1.2, grounded in the actual corpus; stack approved 2026-12-05; §4.2 schema revised 2026-12-05 after the pair-01 hand experiment — approved by user)
**Author modeled:** Lindsey Wilson (Dallas–Fort Worth arts & culture feature writer)
**Primary objective:** Learn observable writing patterns, editorial reasoning, and narrative construction from an author's existing interview → article pairs, and reproduce them via structured multi-channel retrieval before considering fine-tuning.

> **Guiding principle:** Model the *transformation* of information into writing, not merely the appearance of the resulting text.

---

## 0. Executive summary

We have a concrete, single-author corpus of **58 interview/article pairs** in `arts-and-culture-feature-pairs/` — well past the 10–20 pair proof-of-concept target. The central research hypothesis: an author's distinctive writing is not just vocabulary + grammar, but **recurring patterns in how information is interpreted, relationships are discovered, ideas are prioritized, and narratives are constructed**. A system that explicitly represents and retrieves these patterns should outperform conventional semantic RAG and, for our use case, likely fine-tuning.

**What makes this corpus special (and shapes the whole design):** for a large fraction of pairs, the "interview" file is **the author's own shorthand field notes**, not a transcript. These notes contain her intermediate editorial thinking — juxtapositions, reactions, emerging angles. In pair 01 the notes literally contain the phrase *"a prayer in gold,"* which becomes the article's title. This is a partial, direct window into editorial decision-making that the finished article alone never reveals. It downgrades the project's biggest stated risk (reverse-engineering private reasoning) and makes **notes a first-class, higher-trust input**.

The design consequence is a core architectural rule this project introduces: **provenance tiering.** Every derived editorial claim carries a tag for how well it is grounded — *author_documented* (stated in her notes), *model_inferred* (implied by source→output alignment), or *hypothesis*. Nothing downstream (retrieval weighting, evaluation, output attribution) is allowed to blur these.

---

## 1. Corpus inventory (ground truth)

All facts below verified against the directory on 2026-12-05.

| Property | Value |
|---|---|
| Location | `arts-and-culture-feature-pairs/` |
| Pairs | 58 (116 `.txt` files: 58 interviews + 58 articles) |
| Numbering | `01`–`85` with gaps; each pair shares a 2-digit prefix |
| Sections | `a+c` = 55 (Arts & Culture), `actx` = 3 (separate outlet) |
| Author | Overwhelmingly **Lindsey Wilson** (byline `LINDSEY WILSON` / `—LINDSEY WILSON`); **3 `actx` files need authorship confirmation** |
| Article length | 619–1,248 words each; ~48,000 words total |
| Genre | DFW arts & culture feature; single author, single dominant genre |
| Title convention | "Metaphor: literal" — e.g. *A Prayer in Gold: …*, *Dance of Death: …* |

### 1.1 Interview files are heterogeneous (primary architecture driver)

Formats observed across the 58 interviews:

- **Author field notes** (`*-notes.txt`): fragmentary, typo-laden shorthand. Contains the author's *editorial framing*, not a transcript. Highest-trust source for editorial reasoning. Coarser evidence than a transcript.
- **Q&A transcripts** (`*-answers.txt`, `*-interview...txt`): question marker + answer, or interleaved. Segment on question boundaries.
- **Answers-only / freeform**: answers without explicit questions.
- **Header blocks**: some files carry metadata (date, venue, exhibition, interviewee bio, date-stamp like `11-5-25`). Must be extracted and stripped from body.

**Design consequence:** segmentation and the source-fidelity metric must be **format-adaptive** and must weight evidence by format class. A "note" and a "verbatim transcript quote" are not the same kind of source.

### 1.2 Data-quality issues to resolve before dependent phases

- **Truncated / incomplete articles:** several end mid-flow with no closing byline (candidates: 13, 25, 26, 30, 68, 83, …). Must verify completeness before narrative/closing analysis (Phase 3). Repair, truncate, or exclude — per pair.
- **Inconsistent bylines:** byline detection is messy (case variants, `—` / `--` / `-` prefixes, some missing entirely). Treat byline location as a *detection* task, not an assumption.
- **Encoding:** em/en dashes, smart quotes, stray characters, heavy typos in notes. Normalize once in `data/raw/`, never mutate `corpus/`.
- **`actx` authorship:** confirm the 3 `actx` files are the same author before including them in the author model.

### 1.3 Corpus limitations (state them honestly in all findings)

- **Genre homogeneity:** almost all pieces are DFW arts features. The author model may be confounded with "arts-feature template." The 3 `actx` pieces are the only counterexamples.
- **Limited type diversity:** the spec's "multiple article types" ambition is not fully supported by this corpus.
- **Small holdout budget:** with 58 pairs, a clean test set is 8–10 pairs → high evaluation noise. Human evaluation is primary; automated metrics are secondary (consistent with the spec's own caveat).

---

## 2. Research objectives

| ID | Question |
|---|---|
| **RQ1** Syntactic abstraction | Can the author's grammatical/syntactic patterns be extracted and retrieved *independently of vocabulary*? |
| **RQ2** Editorial reasoning | Can an LLM identify *repeatable* editorial patterns by comparing source → finished writing? (Directly testable here via notes.) |
| **RQ3** Thought-chain retrieval | Can previously observed editorial reasoning be retrieved and applied to new source material? |
| **RQ4** Narrative construction | Can the system identify how the author turns individual observations into a cohesive argument? |
| **RQ5** Hybrid retrieval | Does combining semantic + syntactic + lexical + cognitive + narrative retrieval beat conventional RAG? |
| **RQ6** Fine-tuning necessity | Can these capabilities be achieved with structured retrieval + prompting, *without* fine-tuning? |

**Priority order (do not reorder without a decision gate):**
1. **Editorial thought-chain extraction** (RQ2) — the differentiator.
2. **Syntactic/structural abstraction** (RQ1).
3. **Hybrid retrieval** (RQ5).

Do not begin fine-tuning. Establish that representations + retrieval yield measurable improvement first (RQ6 is a *gate*, not a starting point).

---

## 3. Four-layer author representation

Four independently queryable representations of the author. All are derived from the corpus and stored separately from `raw`.

### Layer 1 — Lexical
Word/phrase level. Attributes to extract: word frequency & distribution, vocabulary complexity, preferred verbs/adjectives, characteristic expressions & repeated phrases, figurative language, metaphor usage, formality/conversational markers, lexical diversity (TTR), **title-pattern structure** (the "Metaphor: literal" convention).

*Objective:* how the author expresses ideas at the word/phrase level.

### Layer 2 — Syntactic
Sentence/paragraph construction, **independent of subject matter and vocabulary**.
- POS sequences (Level A), grammatical-role abstractions (Level B), dependency/hierarchical structure (Level C).
- Sentence-length distributions, clause ordering, subordinate-clause frequency, active/passive ratio, sentence-opening patterns, punctuation patterns, paragraph length, rhythm/cadence.
- **Corpus-specific priority pattern:** the **quote-integration idiom** — how the author frames attributions and pivots around direct quotes (*"says," "reveals," "insists," "he says," "X points out"*). This is likely one of the strongest stylistic fingerprints and the first retrieval target to validate RQ1.

*Objective:* capture sentence construction so it can be retrieved without matching topic or vocabulary.

### Layer 3 — Cognitive / Editorial (the differentiator)
Observable patterns in how source material → ideas → arguments. Base taxonomy (trim/merge based on what actually appears in the corpus):

| Operation | Description |
|---|---|
| `theme_extraction` | Identify recurring or implicit themes |
| `contradiction_discovery` | Conflicts between statements, beliefs, actions |
| `causal_reconstruction` | Connect events, motivations, consequences |
| `perspective_reversal` | Reframe an idea from another vantage |
| `pattern_recognition` | Connect seemingly unrelated observations |
| `tension_identification` | Competing motivations or ideas |
| `implication_discovery` | Consequences not explicitly stated |
| `generalization` | Broader lesson from a specific instance |
| `counterargument` | Alternative interpretations |
| `narrative_synthesis` | Combine observations into a cohesive argument |

Each operation is a **reusable pattern with supporting examples** (a thought chain, §4).

> **Critical honesty boundary (spec §11.1):** the system can infer *observable* editorial patterns from published work + source/output pairs. It **cannot** establish the author's actual private thoughts or intentions. Provenance tiering (§3.5) is the mechanism that keeps this boundary enforced rather than merely asserted.

### Layer 4 — Narrative
How the author organizes ideas into a cohesive piece. Attributes: opening strategy, central-theme introduction point, context establishment, progression, tension development, transitions, evidence placement, argument progression, emphasis/repetition, conclusion strategy, resolution vs. ambiguity, pacing.

Candidate templates (plus an explicit **`no_template`** bucket — mandatory, to detect overfitting):
- `initial_belief → contradiction → realization → broader_insight`
- `observation → evidence → interpretation → conclusion`
- `problem → complication → discovery → resolution`
- `anecdote → underlying_theme → broader_implication`
- `question → exploration → competing_perspectives → conclusion`

*Objective:* understand how the author organizes information into a cohesive reading experience.

### 3.5 Provenance tiering (core design rule — NEW)

Every derived editorial object (observation, interpretation, relationship, theme, operation instance) carries a **provenance tier** and a **confidence** score:

| Tier | Meaning | Trust |
|---|---|---|
| `author_documented` | Stated in the author's own notes or an explicit editorial decision | highest |
| `model_inferred` | Implied by source→output alignment; not stated by the author | medium |
| `hypothesis` | Speculative, weakly supported | lowest |

Rules:
- **Notes are a first-class input.** When a thought-chain element appears in the author's notes, it is `author_documented`, even if the article only partially reflects it.
- **Retrieval weights provenance.** `author_documented` chains outrank `model_inferred` ones at equal structural similarity.
- **Evaluation and output attribution use the tier.** The generated article and its explanation must distinguish *source-supported fact / editorial interpretation / speculative inference* (spec §7 Phase 7) — mechanically, not rhetorically.
- **Never silently merge tiers.** A chain can contain mixed-tier elements; each element keeps its own tier.

---

## 4. Editorial thought-chain library

A searchable library of **transformations** from source information → editorial interpretation → narrative construction. It stores *structure*, not just summaries or finished articles.

### 4.1 Chain = a transformation instance

Each entry links: evidence (source excerpts) → observations → relationships → interpretations → theme → central argument → narrative structure → output passages, **with provenance tier on each element**.

### 4.2 Data structure (initial schema — illustrative, not final)

```json
{
  "id": "thought_001",
  "pair_id": "01",
  "source_document": "interview_01",
  "output_document": "article_01",
  "interview_format": "notes",
  "operation": "contradiction_discovery",
  "evidence": [
    { "source_id": "interview_01", "excerpt_id": "ex_013",
      "text": "It's really about acts of faith",
      "format": "notes", "tier": "author_documented",
      "offset": { "line": 13, "char_start": 0, "char_end": 28 },
      "source_section": "author_shorthand",
      "speaker": "interviewee" }
  ],
  "observations": [
    { "text": "Professional/religious grandeur is an act of faith, not mere display.",
      "tier": "author_documented", "evidence_ids": ["ex_013"] }
  ],
  "relationships": [
    { "source": "secular_audience", "target": "faith_in_materiality",
      "relationship": "tension", "tier": "model_inferred" }
  ],
  "interpretations": [
    { "text": "The dazzling objects are a 'prayer in gold' — devotion made material.",
      "confidence": 0.9, "tier": "author_documented",
      "evidence_ids": ["ex_013", "ex_017"] }
  ],
  "alignments": [
    { "excerpt_id": "ex_013", "passage_id": "pass_008",
      "match": "near_verbatim", "confidence": 0.9, "tier": "model_inferred" }
  ],
  "central_theme": "Faith made material / rarity of survival",
  "narrative_structure": {
    "template": "anecdote -> underlying_theme -> broader_implication",
    "mapping": ["…which article passage plays which role…"],
    "tier": "model_inferred"
  },
  "title_link": { "article_title": "A Prayer in Gold: …", "note_source": "ex_013" },
  "output_references": [
    { "document_id": "article_01", "passage_id": "pass_008" }
  ],
  "confidence_overall": 0.88
}
```

**Schema fields added 2026-12-05 (v1.2, after the pair-01 hand experiment — see
`experiments/pair01-hand-experiment/FINDINGS.md` §6):**

- `evidence[].offset` — line/char span in the source file. Excerpt IDs alone are not
  reproducible; notes-format files use lines as the natural excerpt unit.
- `evidence[].source_section` — where in the source the excerpt came from:
  `header` | `press_boilerplate` | `question_prompt` | `author_shorthand` | `qa_answer` | `article`.
  Notes files are often *hybrid* (header + pasted press copy + question prompts + shorthand);
  only `author_shorthand` (and `qa_answer`) count as first-class author/editorial input.
- `evidence[].speaker` — `author` | `interviewee` | `unknown`. Notes entangle the author's own
  framing with near-verbatim interviewee phrasing; both stay `author_documented` per §3.5, but the
  speaker field is required for honest retrieval and interpretation.
- `alignments[]` — excerpt→passage links are first-class assertions with their own
  `match` quality (`verbatim` | `near_verbatim` | `paraphrase` | `thematic`), `confidence`, and
  tier. The tier tiers the *alignment*, not the content: a `verbatim` string match can be
  `author_documented`-grade evidence, but an alignment asserted by the model is `model_inferred`
  until string-verified.
- `narrative_structure` is an object with `template`, `mapping` (passage → role), and `tier` —
  template assignment is an inference, so it carries its own tier (default `model_inferred`).

`title_link` is a corpus-specific addition: when a title phrase appears in the notes, that is a high-value `author_documented` editorial move worth capturing and retrieving.

### 4.3 Thought-chain retrieval

Queries operate on **operation + structural characteristics**, not only semantic similarity. Supported query types:
- "Examples of implicit contradiction discovery."
- "Where the author identifies a theme across multiple statements."
- "Where an ordinary interaction becomes the narrative turning point."
- "Where a personal experience is generalized into a broader observation."
- "Where a title-level metaphor is derived from a single source detail."

**Vocabulary-independent requirement (spec §6.2):** retrieval must find structurally similar editorial moves *across topics*. This corpus already contains the test case — e.g., an "anecdote → broader insight" move in a dance-company piece should be retrievable to support a museum-piece article. This is a primary reason for maintaining abstract editorial representations.

---

## 5. Knowledge store & graph

### 5.1 Storage decision (initial)

**SQLite + JSONL + numpy vectors. No FAISS, no Qdrant, no graph database until Phase 5 evidence demands one** (spec §5.4 is explicit). A relational representation with `EXTRACTED_FROM`/`SUPPORTS`/`CONTRADICTS` edges stored as a join table is sufficient for the prototype and keeps provenance queryable. At this corpus size (a few thousand vectors), brute-force in-process cosine is the right tool — see §9.5.

### 5.2 Node types
`source_document`, `source_excerpt`, `observation`, `interpretation`, `editorial_operation`, `theme`, `central_argument`, `narrative_structure`, `output_passage`, `lexical_pattern`, `syntactic_pattern`.

### 5.3 Edge types
`EXTRACTED_FROM`, `SUPPORTS`, `CONTRADICTS`, `IMPLIES`, `RELATES_TO`, `CONTRIBUTES_TO`, `REFLECTS_PATTERN`, `USED_IN`, `PRECEDES`, `TRANSFORMS_INTO`.

### 5.4 Provenance invariant
Every significant interpretation traces back to supporting evidence via `EXTRACTED_FROM`/`SUPPORTS` edges, and the edge carries the element's provenance tier. **RQ (graph value):** determine whether graph traversal meaningfully improves relationship discovery over flat vector retrieval — decide with data in Phase 5, not in advance.

---

## 6. Retrieval architecture

Five **independent** channels; a hybrid combiner with configurable, experimentally-tuned weights.

| Channel | Objective |
|---|---|
| Semantic | Similar subject matter |
| Lexical | Characteristic vocabulary/expressions |
| Syntactic | Structurally similar sentences/paragraphs (topic-independent) |
| Cognitive | Similar editorial operations / thought chains |
| Narrative | Similar narrative structures / progression |

### 6.1 Hybrid scoring
`FinalScore = w1·Semantic + w2·Syntactic + w3·Cognitive + w4·Narrative + w5·Lexical`, with weights **configurable per query and per writing type**, plus: metadata filtering, reranking, context deduplication, retrieval diversity, and **provenance-tier boosting** (cognitive channel).

### 6.2 Indexes (local, in-process)
Separate vector spaces:
- semantic text embeddings (served by a second `llama-server`, §9.3),
- characteristic n-gram / lexical vectors (deterministic, model-free),
- POS + dependency structure vectors (deterministic, model-free),
- thought-chain vectors (operation + structural fields),
- narrative-template vectors.

**numpy only** — a few thousand vectors at 58 pairs makes brute-force in-process cosine trivial (vectors stored as `.npy` + embedding cache). No FAISS, no vector server; add FAISS only if the corpus grows by 10–100×.

---

## 7. End-to-end generation workflow

| Phase | Steps |
|---|---|
| 1. Source processing | Ingest interview; classify format; segment into excerpts; extract header metadata; preserve source/span IDs. |
| 2. Editorial analysis | Candidate themes, contradictions/tensions, causal & contextual relationships, recurring concepts, competing interpretations, candidate central arguments — **each tagged with provenance tier + confidence.** |
| 3. Thought-chain retrieval | Retrieve editorial patterns, similar reasoning operations, narrative structures, supporting corpus examples (provenance-boosted). |
| 4. Narrative planning | Generate multiple central arguments; score supporting evidence; pick strongest direction; build outline (opening, progression, transitions, conclusion). |
| 5. Context assembly | Combine: author style profile + lexical refs + syntactic refs + retrieved thought chains + narrative examples + source evidence + outline. |
| 6. Generation | Generate the article from assembled context (local LLM). |
| 7. Evaluation & revision | Faithfulness, interpretation quality, argument coherence, narrative progression, stylistic/syntactic consistency, retrieval relevance. **Distinguish source-supported facts / editorial interpretations / speculative inferences** (mechanically, via tiers). |

---

## 8. Component architecture

| Component | Responsibility |
|---|---|
| Corpus Ingestion | Import pairs; classify format; normalize into `data/raw/` |
| Segmenter (format-adaptive) | Interviews → excerpts; articles → passages; span IDs |
| NLP Processor | Tokenize, POS, dependency parse, sentence segment (spaCy primary; Stanza if dependency quality insufficient) |
| Style Analyzer | Lexical + syntactic profiles (Layers 1–2) |
| Passage Aligner | Match interview excerpts → article passages (prerequisite for editorial analysis **and** the source-fidelity metric) |
| Editorial Analyzer | Observations, relationships, themes, interpretations + provenance tiers |
| Thought-Chain Extractor | Build reusable editorial representations (schema §4.2) |
| Narrative Analyzer | Structure, progression, opening/closing patterns; template mapping |
| Knowledge Store | SQLite + JSONL + numpy vectors; provenance invariants |
| Retrieval Orchestrator | Coordinate 5 channels + hybrid scoring + reranking |
| Context Assembler | Build generation context within token budget |
| LLM Inference | Generate + revise (local) |
| Evaluation Engine | Automated metrics + human rubric harness |

**Architectural principle (load-bearing):** keep the author corpus, derived representations, and generated outputs **separate**. Every derived object references original source material. `corpus/` is read-only; `data/raw/` is a normalized read-only copy; all mutation happens in `data/derived/` and `outputs/`.

---

## 9. Tech stack (approved)

Approved 2026-12-05. Local-first, minimal external dependencies, **no orchestration framework** (the pipeline is linear; scripts + a small Python package are enough at this scale).

### 9.1 Environment & packaging

- **Python 3.12**, managed with **uv**: `uv venv .venv`, `uv add ...`, `uv lock`, `uv run ...`. `uv.lock` committed; all pins managed by uv.
- **Everything installed MUST live inside the project virtual environment.** No global pip installs, no system packages. Model downloads (`uv run python -m spacy download en_core_web_sm`) target the venv site-packages, never the system.
- The project is a local `byline` package (hatchling backend) driven by a small CLI: `uv run byline ...`.

### 9.2 LLM boundary (model-agnostic rule)

Byline is **local-LLM-agnostic**: the only way code talks to a model is the **OpenAI-compatible HTTP API** served by **`llama-server`** (llama.cpp assumed prebuilt elsewhere on the machine). No model-specific code, no Ollama, no in-venv inference libraries. Swapping models = changing env config only.

```bash
# chat server
llama-server -m /path/to/chat-model.gguf --port 8080 --jinja --ctx-size 16384
# embeddings server (second instance — llama-server serves one model at a time)
llama-server -m /path/to/nomic-embed.gguf --port 8081
```

Config via env / `.env`: `LLAMA_BASE_URL=http://127.0.0.1:8080/v1`, `LLAMA_MODEL=<served-name>`, `EMBED_BASE_URL=http://127.0.0.1:8081/v1`, `EMBED_MODEL`, `EMBED_DIM`.

Prompts live in versioned files under `prompts/`. Suggested serving guidance (not a code dependency): 14B–32B instruct for thought-chain extraction & generation; articles are ~1k words so a 16–32k context is ample; 8B acceptable for latency-sensitive reranks.

### 9.3 Embeddings (approved)

- **Primary: no torch.** Serve a small embedding GGUF (e.g., nomic-embed-text-v1.5) from a second `llama-server` and call `/v1/embeddings` through the same `openai` client. Uniform tooling, zero heavy deps; the corpus is small (a few thousand passages) so embedding is a one-time batch job, re-run only on corpus change.
- **Fallback (only if the llama.cpp embeddings path proves inconvenient):** `sentence-transformers` in the venv — deliberately excluded initially because it pulls torch (~2–8 GB).
- **Deterministic structural vectors (no model):** hashed n-gram bags over POS sequences (syntactic channel) and signature n-grams (lexical channel). Model-free, fast, and what makes vocabulary-independent retrieval testable without any extra model.

### 9.4 NLP

- **spaCy** (`en_core_web_sm`) — tokenization, POS, dependency, sentence segmentation.
- **Stanza** — optional later upgrade only if dependency quality proves insufficient for RQ1 (decided at the end of Phase 1). Also pip-installable in the venv; nothing global.

### 9.5 Storage & vectors

- **SQLite** (stdlib) — structured data, provenance edges, span IDs.
- **JSONL** (stdlib) — intermediates.
- **Vectors: numpy only.** ~58 pairs → a few thousand vectors → brute-force in-process cosine against `.npy` files (+ embedding cache) is completely fine. No FAISS, no Qdrant. Add FAISS only if the corpus grows by 10–100×.

### 9.6 Scaffolding (all pip, all in-venv)

- `pydantic` v2 + `pydantic-settings` — manifest rows, thought-chain schema, provenance-tier validation, JSONL round-trips.
- `typer` + `rich` — CLI and readable output.
- `httpx` — comes transitively with `openai`; no separate HTTP stack.

### 9.7 Runtime dependency list (complete)

`openai`, `pydantic`, `pydantic-settings`, `spacy`, `numpy`, `typer`, `rich` — dev-only: `pytest`, `ruff`.

Every byte lands in `.venv/`; model weights stay on disk under the existing llama.cpp setup, never in the repo or the venv.

### 9.8 Explicitly NOT in the stack (yet)

torch / sentence-transformers (fallback only, §9.3) · FAISS / Qdrant / PostgreSQL / Ollama / Docker · orchestration frameworks · Stanza (until Phase 1 evidence, §9.4).

---

## 10. File / repo layout

```
byline/                     # repo root
  SPEC.md
  pyproject.toml            # uv-managed; hatchling backend; python 3.12
  uv.lock
  .env.example              # LLAMA_BASE_URL, LLAMA_MODEL, EMBED_*, ports
  corpus/
    arts-and-culture-feature-pairs/   # RAW, READ-ONLY (do not mutate)
  data/
    raw/            # normalized copies (read-only): cleaned interviews/articles + headers
    derived/        # segments, profiles, chains, alignments, narratives (JSONL/SQLite)
    indices/        # .npy vector files + embedding caches
  src/
    byline/
      common/       # config, provenance types, IDs, io
      ingest/       # normalize, format classify, header extraction
      segment/      # format-adaptive segmentation (notes / Q&A / answers-only)
      nlp/          # spaCy wrapper (Stanza later if RQ1 requires)
      style/        # lexical + syntactic profile (Layers 1–2)
      align/        # passage aligner (excerpt ↔ passage)
      editorial/    # editorial analysis + thought-chain extraction
      narrative/    # structure + template mapping
      store/        # sqlite + jsonl + numpy vectors + provenance invariants
      retrieval/    # 5 channels + hybrid scoring + rerank
      generate/     # context assembly + generation (openai client → llama-server)
      eval/         # metrics + human rubric harness
  prompts/              # versioned LLM prompts (extraction, generation, eval)
  configs/            # per-experiment config (weights, models, budgets)
  experiments/        # A/B/C/D run definitions + logs
  evals/              # rubrics, human-eval sheets, results
  notebooks/          # exploration (read-only outputs → copy into derived)
  outputs/            # generated articles + explanations (separate from corpus)
```

---

## 11. Phase plan (with deliverables & acceptance criteria)

### Phase 0 — Corpus audit & data foundation
1. Pair inventory → `data/derived/manifest.jsonl` (pair_id, section, author, interviewee, date, venue, `interview_format`, word counts, `article_complete` flag).
2. Data-quality pass: verify article completeness (byline/ending), classify every interview format, extract header metadata, normalize encoding.
3. Segment with stable span IDs (excerctions for interviews, passages for articles) into SQLite + JSONL.
4. Permissions check (spec §11.6): confirm the right to process this corpus for the stated purpose before anything distributable.

**Accept:** 100% of pairs in `manifest.jsonl`; every pair has a format class and an `article_complete` verdict; `corpus/` untouched.

### Phase 1 — Lexical + syntactic profile (Layers 1–2, largely deterministic)
5. Lexical profile (corpus + per-article): frequencies, signature n-grams, TTR, title-pattern structure, characteristic phrases.
6. Syntactic profile: POS sequences, dependency features, sentence-length distributions, punctuation, paragraph structure, sentence-openers; isolate the **quote-integration idiom**.
7. **RQ1 test:** index the abstractions and verify topic-independent retrieval (POS-seq / dependency similarity) works without vocabulary match.

**Accept:** reproducible profiles; a demonstrable example of retrieving a structurally-similar, topically-different sentence.

### Phase 2 — Cognitive layer (spec Priority 1)
8. Fix the editorial-operation taxonomy (trim/merge §3 to what appears in the corpus).
9. **Passage alignment** per pair (string + semantic) — prerequisite for "how was this evidence transformed" *and* the source-fidelity metric.
10. **Thought-chain extraction** per pair via LLM: input = (excerpt, aligned passage, **author notes if present**). Output = schema §4.2 with provenance tier + confidence on every element.
11. **Human calibration:** manually review ~10 pairs, measure extraction agreement, iterate prompts. This is the direct test of **RQ2** and the gate for library trust.

**Accept:** a thought-chain library covering the non-holdout pairs; a measured agreement rate between model-extracted and human-reviewed chains; `author_documented` vs `model_inferred` clearly separated.

### Phase 3 — Narrative layer
12. Article structure analysis: opening strategy, central-theme introduction point, quote density per section, evidence placement, transitions, conclusion type, pacing curve.
13. Map each article to a §3 template **or `no_template`**. Template distribution answers **RQ4** *and* risk 11.3 (if one template dominates, that's a warning).

**Accept:** per-article narrative records + a template-distribution report.

### Phase 4 — Hybrid retrieval
14. Build all five channels + numpy vector store; hybrid scoring with configurable weights (RQ5).
15. Vocabulary-independent test: locate a pair where an editorial move transfers across topics (e.g., reliquaries ↔ dance company).

**Accept:** each channel independently returns sensible results; the cross-topic retrieval demo succeeds; weights are config-driven.

### Phase 5 — Generation PoC (Experiments A–D)
16. **Hold out 8–10 pairs** (interview unseen, article = reference); build the library from the rest. **Never extract from test pairs.**
17. Implement the ablation ladder (below); each produces an article from a held-out interview.
18. Evaluate (Section 12).

**Accept:** comparable outputs per condition on the same held-out interview; ablation attribution (which layer earns its context budget).

### Phase 6 — Decision gate
Fine-tune **only** if B–D reveal a systematic, retrieval-unfixable gap (spec's explicit rule; RQ6).

---

## 12. Evaluation plan

**Protocol:** holdout set (8–10 pairs). For each held-out interview, generate under conditions A–D. **Human evaluation is primary; automated metrics are secondary** (spec caveat).

**Ablation ladder (cumulative, for clean attribution):**
- **A — Baseline:** interview + basic prompt + conventional semantic RAG.
- **B — + Style:** A + lexical refs + syntactic refs + author style profile.
- **C — + Cognitive:** B + thought-chain library + retrieved reasoning patterns.
- **D — Full hybrid:** C + narrative structures + hybrid multi-channel retrieval.

Each step adds exactly one thing, so gain is attributable.

| Metric | Type | What it measures |
|---|---|---|
| Source fidelity | auto (alignment) + LLM-judge | Article claims/quotes supported by the interview |
| Quote accuracy | auto | Direct quotes verbatim vs. source (define paraphrase policy) |
| Theme discovery | human | Meaningful underlying themes identified |
| Relationship discovery | human | Unrelated observations connected |
| Editorial depth | human | Implications beyond basic summarization |
| Narrative coherence | human + auto cohesion | Cohesive central idea |
| Structural similarity | auto | Sentence/paragraph pattern similarity (POS n-gram overlap; sentence-length distribution distance) |
| Lexical consistency | auto | TTR distance, signature n-gram overlap, cosine to author profile |
| Retrieval relevance | human | Were retrieved chains/refs actually used & useful |
| Provenance integrity | auto | No output element exceeds the tier of its supporting evidence |
| Efficiency | auto | Context tokens + latency per article |

---

## 13. Risks & mitigations

Spec §11 risks, plus corpus-specific ones, with the corpus-specific mitigations made concrete:

| # | Risk | Mitigation (concrete) |
|---|---|---|
| 1 | **Reverse-engineering editorial decisions** (private intent unrecoverable) | **Provenance tiering (§3.5).** Notes give a direct `author_documented` channel; everything else is explicitly `model_inferred`/`hypothesis`. The boundary is enforced mechanically. |
| 2 | **Hallucinated interpretations** | Evidence refs + confidence + competing interpretations on every element; `provenance integrity` metric forbids output above supporting tier. |
| 3 | **Narrative-template overfitting** | Keep multiple templates **and** a mandatory `no_template` bucket; report template distribution in Phase 3; retrieve diverse examples. |
| 4 | **Syntactic-abstraction limits** (POS alone is weak) | Combine POS seqs + dependency structure + clause relationships + statistical features (spec §11.4). |
| 5 | **Retrieval noise** | Query-specific retrieval, reranking, context budgets, diversity, retrieval-relevance eval. |
| 6 | **Copyright / usage rights** | Permissions check (Phase 0.4) before building/distributing a style-imitating corpus. |
| 7 | **Interview format heterogeneity** *(corpus-specific)* | Format-adaptive segmentation; source-fidelity metric weights evidence by format class (note ≠ verbatim quote). |
| 8 | **Truncated articles corrupt narrative analysis** *(corpus-specific)* | Completeness verification (Phase 0.2); repair/truncate/exclude per pair before Phase 3. |
| 9 | **Genre homogeneity confounds the author model** *(corpus-specific)* | Report as a limitation; use the 3 `actx` pieces (if same author) as counterexamples; don't claim generalization beyond arts features. |
| 10 | **Small holdout → evaluation noise** *(corpus-specific)* | Human eval primary; paired comparisons (same interview across A–D) to cancel per-interview variance. |

---

## 14. Open research questions (kept open for experimentation)

1. LLM vs. deterministic NLP vs. hybrid for thought-chain extraction?
2. Thought-chain granularity: sentence, paragraph, article, or full transformation?
3. Can syntactic structures be embedded into vector space effectively?
4. Does a graph DB beat relational storage here (Phase 5 decision)?
5. Is the editorial-operation taxonomy stable across the corpus?
6. Should chains represent the author's *reasoning style* or the *source→output transformation* (or both)?
7. How to represent competing interpretations of the same interview?
8. How to separate the author's recurring tendencies from article-specific patterns?
9. How should retrieval weights shift by writing type?
10. Can the system learn which narrative structures fit which source types?
11. Can a separate evaluation model score interpretations *before* generation?
12. Can the architecture generalize across authors without mixing their characteristics?

---

## 15. Out of scope (for now)

- Fine-tuning (gated by Phase 6 / RQ6).
- torch / sentence-transformers (fallback only, §9.3), FAISS / Qdrant / PostgreSQL, graph database, orchestration frameworks.
- Multi-author support (single-author corpus; question 12 is future work).
- Distribution of a style-imitating product (copyright, §13 #6).

---

## 16. Earliest high-value experiment (do this before building the pipeline)

Take **pair 01 (Kimbell / "A Prayer in Gold")**, where the notes literally contain the title and the key framing. Perform Phase 2 extraction **by hand**:
- classify the interview format (notes),
- align excerpts → passages,
- build one thought chain with provenance tiers,
- confirm `title_link` (note phrase → article title).

This validates the thought-chain schema, the provenance-tier idea, and the notes-as-input strategy in an afternoon — before any pipeline code exists.

---

## Appendix A — Manifest row example

```json
{
  "pair_id": "01",
  "section": "a+c",
  "author": "Lindsey Wilson",
  "author_confirmed": true,
  "interviewee": "George Shackelford (Kimbell deputy director)",
  "interview_file": "01-interview-kimbell holy sepulcher notes.txt",
  "article_file": "01-article-a+c_kimbell holy sepulcher.txt",
  "interview_format": "notes",
  "date": "1-6-26",
  "venue": "Kimbell Art Museum, Fort Worth",
  "exhibition": "The Holy Sepulcher: Treasures from the Terra Sancta Museum",
  "article_words": 812,
  "article_complete": "verify",
  "title_convention": "metaphor:literal",
  "held_out": false
}
```

## Appendix B — Provenance-tier quick reference

```
author_documented  ->  stated in the author's notes / an explicit editorial decision
model_inferred     ->  implied by source->output alignment; not author-stated
hypothesis         ->  speculative, weakly supported
rule: output may not assert a tier higher than its supporting evidence
```
