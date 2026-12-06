# Byline: Modeling an Author's Editorial Reasoning with Structured Multi-Channel Retrieval

**A research brief — the definitive in-repo record of the Byline project**

*Status: complete draft (all 15 sections; 2026-12-06). This document synthesizes SPEC.md, docs/DECISIONS.md, docs/PROGRESS.md, docs/LESSONS.md, docs/ANTI_PATTERNS.md, docs/ARCHITECTURE.md, and the Phase 5 evaluation artifacts. It is a retrospective narrative; SPEC.md remains the design source of truth.*

> **Corpus caution:** this document quotes at most short fragments of corpus text (names, single phrases), per the copyright/usage caution in SPEC §13 #6. If this brief is ever published outside the project, every fragment gets a second look.

---

## 1. Abstract

Byline is a local-first LLM/RAG research system built to answer a narrow question: **can a system learn how one specific writer — Dallas–Fort Worth arts & culture feature writer Lindsey Wilson — turns interview material into published features, and reproduce that editorial reasoning via structured retrieval rather than fine-tuning?**

The corpus is 57 interview→article pairs (114 files). Crucially, for most pairs the "interview" is not a transcript but the author's own **shorthand field notes** — a partial, direct window into editorial decision-making, including at least one case where a note phrase became the article's title verbatim.

The system represents the author in four layers (lexical, syntactic, cognitive/editorial, narrative), builds five independent retrieval channels over them, and tests the value of each layer through a cumulative generation ablation (A→D) on 8 held-out pairs. All LLM access is behind an OpenAI-compatible HTTP boundary to local `llama-server` instances; the stack is deliberately minimal (Python 3.12, uv, numpy, spaCy, pydantic — no torch, no vector database, no orchestration framework).

The headline result is a **negative finding**: across the A–D ladder, no retrieval layer reliably improved editorial quality, and the dominant failure mode — the model inventing plausible content to "repair" garbled source lines — was **constant across context depth**, i.e., baked into the base model rather than fixable by retrieval. Human evaluation put condition C highest on rubric score but split from that on "most Lindsey-like" rankings; the Phase 6 fine-tuning gate closed as **no fine-tune** because the systematic failure was context-invariant.

---

## 2. Origin & goals

### 2.1 The idea

The project began from a single-author corpus of interview/article pairs and a hypothesis stated at the top of the spec:

> An author's distinctive writing is not just vocabulary + grammar, but **recurring patterns in how information is interpreted, relationships are discovered, ideas are prioritized, and narratives are constructed.** A system that explicitly represents and retrieves these patterns should outperform conventional semantic RAG.

The guiding principle, written into the spec header, is: **model the *transformation* of information into writing, not merely the appearance of the resulting text.** That one sentence is what separates Byline from a style-transfer project: the unit of study is the source→article move, not the finished article.

### 2.2 What made the corpus special

For a large fraction of pairs, the "interview" file is the author's **own shorthand field notes**, not a transcript. These notes contain her intermediate editorial thinking — juxtapositions, reactions, emerging angles. The validating anecdote (SPEC §0, pair 01): the notes literally contain the phrase *"a prayer in gold,"* which becomes the published article's title ("A Prayer in Gold" — the Kimbell Art Museum reliquaries exhibition piece). That is a direct, `author_documented` window into an editorial decision that the finished article alone never reveals.

This downgraded the project's biggest stated risk (reverse-engineering private reasoning) and drove two design commitments:

1. **Notes are a first-class, higher-trust input** — not just a noisy proxy transcript.
2. **Provenance tiering** (SPEC §3.5): every derived editorial claim carries a tier — `author_documented` (stated in her notes), `model_inferred` (implied by source→output alignment), or `hypothesis` — with a hard rule that nothing downstream may silently merge tiers or assert a tier higher than its supporting evidence. This kept the honesty boundary ("we can model observable editorial patterns; we cannot establish the author's private thoughts") mechanically enforced rather than rhetorically asserted.

### 2.3 What "success" meant up front

Six research questions were fixed in the spec (SPEC §2) and served as the project's scoreboard:

| ID | Question |
|---|---|
| RQ1 | Syntactic abstraction — can grammatical/syntactic patterns be extracted and retrieved *independently of vocabulary*? |
| RQ2 | Editorial reasoning — can an LLM identify *repeatable* editorial patterns from source→output comparison? |
| RQ3 | Thought-chain retrieval — can observed editorial reasoning be retrieved and applied to new source material? |
| RQ4 | Narrative construction — can the system identify how individual observations become a cohesive argument? |
| RQ5 | Hybrid retrieval — does semantic + syntactic + lexical + cognitive + narrative beat conventional RAG? |
| RQ6 | Fine-tuning necessity — can these capabilities be achieved with structured retrieval + prompting, without fine-tuning? |

with an explicit priority order — thought-chain extraction (RQ2) first, then syntactic abstraction (RQ1), then hybrid retrieval (RQ5) — and a standing instruction: **do not begin fine-tuning.** RQ6 was a *gate* (Phase 6), not a starting point.

Twelve open research questions were also recorded (SPEC §14) and deliberately kept open — e.g., thought-chain granularity, whether syntactic structures embed effectively, whether a graph beats flat storage, whether chains should represent reasoning style or the source→output transformation.

### 2.4 What was explicitly out of scope from day one

- **Fine-tuning** — gated behind Phase 6/RQ6, never a default.
- **Heavy infrastructure** — torch/sentence-transformers (fallback only), FAISS/Qdrant/PostgreSQL, graph databases, orchestration frameworks.
- **Multi-author support** — the corpus is single-author; cross-author generalization was named as future work (SPEC §14 Q12).
- **Distribution of a style-imitating product** — copyright caution (SPEC §13 #6), which later became the Phase 0.4 permissions check.

### 2.5 The hand experiment before any code

SPEC §16 mandated one thing before pipeline code: a **hand experiment on pair 01** — classify the interview format, align excerpts to passages, build one thought chain with provenance tiers, and confirm the title link. It was run first (2026-12-05) and did its job: it validated the schema and the notes-as-input strategy, and surfaced five schema gaps (evidence offsets, note sub-types, speaker field, narrative tier, alignment tier) that were folded into schema v1.2 *on paper* before any code consumed the old shape. The experiment artifacts still live in `experiments/pair01-hand-experiment/`, and the alignment there became the acceptance test for the eventual string aligner.

---

## 3. The corpus as ground truth

### 3.1 Inventory

All facts verified against the directory, with the final post-cleanup numbers:

| Property | Value |
|---|---|
| Location | `corpus/arts-and-culture-feature-pairs/` (read-only; git-ignored) |
| Pairs | **57** (114 files) — started at 58; pair 60 removed as mispaired bad data (see 3.4) |
| Numbering | `01`–`85` with gaps; each pair shares a 2-digit prefix |
| Outlets | `a+c` = 54 (Arts & Culture section), `actx` = 3 |
| Author | **Lindsey Wilson, confirmed 57/57** — byline text on most; the remainder verified by web search against published bylines or by user judgment |
| Article length | 619–1,248 words each; ~47,100 words total |
| Genre | DFW arts & culture features — a single author in a single dominant genre |

The authorship confirmation deserves a note because it was real work, not an assumption: the initial manifest found 51/58 confirmed by byline text. The seven gaps were split — two resolved via `_wilson` filename evidence plus user confirmation (pairs 84/85), and five (13/26/47/68/83) resolved by web-searching published bylines on the outlet's site, with titles and dates matching corpus files. The rule throughout: interviewee/venue/exhibition fields were left as `"verify"` because regex-extracting them was unsafe — a deliberate refusal to fabricate metadata.

### 3.2 Format heterogeneity — the primary architecture driver

The 58 original interviews were not one document type. Final classification after human review: **39 notes / 18 Q&A** (originally 35 notes / 19 qa / 4 unclassified; the four format-flagged pairs — 30, 50, 55, 58 — were each read and confirmed as notes variants).

The notes files are **hybrid documents**: the pair-01 hand experiment found a header block, pasted press boilerplate, question prompts, and the author's shorthand — often all in one file, with no clean boundaries. This produced the `source_section` taxonomy (header / press_boilerplate / question_prompt / author_shorthand / qa_answer / article) and the rule that only `author_shorthand` and `qa_answer` count as first-class author/editorial input. A "note" and a "verbatim transcript quote" are not the same kind of source, and the segmentation, the evidence schema, and the fidelity metrics all had to weight them accordingly.

Segmentation (Phase 0 step 3) was format-adaptive with stable span IDs: **3,459 spans across 57 pairs**, verified so that every span's text reconstructs exactly from source lines.

### 3.3 Data quality: what the audit found

Phase 0 was not a formality. The audit and human review surfaced:

- **Truncation scare, resolved clean.** 21 articles were flagged as possibly truncated — but the flag conflated byline *position* with *truncation*. Reading every flagged ending: none was truncated. The schema was corrected (user-approved) into two fields: `byline_position` (at_end 36 / in_body 14 / missing 7) and `truncation` (not_truncated 57/57). The lesson recorded: don't let one flag stand in for two different questions.
- **Byline detection is messy** — case variants, `—`/`--`/`-` prefixes, bylines in body text or absent entirely. Treated as a detection task, never an assumption.
- **Encoding normalization** ran first (byte-level BOM/CRLF/UTF-8 cleanup into `data/raw/`); the corpus turned out to be already clean, so normalized copies are byte-identical — verified by `diff -r`.
- **No dates in 25 of 58 interview headers** — recorded as informational, not blocking.

### 3.4 Pair 60: the data-integrity lesson

The one removal in the project's history happened in Phase 2, not Phase 0. Thought-chain extraction for pair 60 failed reproducibly with empty evidence — and the model was *right* to refuse. The pair is a **mispairing**: the interview file holds Circle Theatre co-production notes; the article is a Teatro Dallas / Latinx theater piece. Zero subject overlap, grep-verified. There was no editorial transformation to extract because there were no two halves of one transformation.

The user ruled it bad data, and both files were deliberately deleted from the corpus *and* the normalized copy (the one user-approved exception to corpus immutability), with all derived artifacts regenerated (manifest 57 rows; segments 3,459 spans; alignments unchanged at 6,696 because pair 60 had zero string overlaps anyway; vectors and style profiles rebuilt). Extraction coverage afterward: **49/49 non-holdout pairs, zero unexplained failures.**

The deeper lesson generalized: thin or garbled source text is a *property of this corpus*, and several QA pairs (05, 41, 51, 69, plus held-out 81) had zero string overlap between interview and article. Systems built on this corpus had to treat source-damage tolerance as a first-class concern — a theme that returns in the headline finding (§11) that fabrication tracks garbled input.

### 3.5 The corpus's honest limitations (stated up front, kept in every finding)

- **Genre homogeneity.** Nearly everything is a DFW arts feature; the "author model" may be confounded with "arts-feature template." The three `actx` pieces are the only counterexamples. No claim of generalization beyond this genre was ever made.
- **Limited type diversity.** The spec's multi-article-type ambition is not supported by 57 same-genre pieces.
- **Small holdout budget.** With 57 pairs, a clean test set is 8 pairs → high evaluation noise. The spec's own caveat stood: **human evaluation is primary; automated metrics are secondary.**
- **The telegraphic-shorthand problem.** Field notes are fragmentary, typo-laden, and entangle the author's framing with near-verbatim interviewee phrasing. Every downstream reader — aligner, extractor, generator — had to handle text that was never meant to be read.

---

## 4. The four-layer author representation

The representation is the project's central design commitment: four layers of
increasing abstraction, each an artifact with its own build command, schema,
and provenance. All four are built; all four are queried.

### Layer 1 — lexical profile (`byline analyze`)

Per side (article, interview), per pair: signature content n-grams (function
words removed, so what survives is the author's *choice* of content
vocabulary), function-word frequencies, punctuation rhythm (em dash, semicolon,
comma densities), sentence-length distribution, and contraction/fragment rates.
Deterministic, computed with spaCy `en_core_web_sm` 3.8.0. Output: 228 JSON
profiles (114 sides) under `data/derived/style/`. These same n-gram bags become
the lexical retrieval channel (§6), so the profile is not decoration — it is
the channel's source of truth.

### Layer 2 — syntactic profile

The same pass extracts POS bigrams/trigrams, subordination and clause-depth
statistics, active/passive proportions, opening-strategy patterns, and the
author's quotation-integration idioms — the grammar of her voice rather than
its vocabulary. Also deterministic; stored in the same profiles.

### Layer 3 — cognitive profile: the thought-chain taxonomy

This layer answers the SPEC's founding question — *what decisions does the
author make, and in what order?* — and its history is the project's most
instructive design sequence.

**The taxonomy was not designed; it was excavated.** Phase 2's first step ran
an open-label pilot: the local model read 5 interviews and, for each, labeled
every transformation step between the interview text and the published article,
naming operations in its own words. Twenty-plus free-text labels emerged. The
researchers then reviewed the pilot and consolidated it into a **closed
taxonomy of eight editorial operations** (`configs/editorial_taxonomy.json`,
v1.0): `theme_extraction`, `selective_compression`, `narrative_synthesis`,
`tension_identification`, `pattern_recognition`, `contextual_framing`, plus
`attribution_handling` and `other`. Each operation carries a definition,
typical cues, and verbatim pilot examples — the pilot output is preserved
inside the config so any future label dispute can be settled against the
original evidence.

**Extraction is two-tiered with a hard provenance rule** (schema v1.2). Every
chain records, in order: `observations` (what the author did with interview
material), `interpretations` (inferences about why), an `operation` label,
`rationale`, the `narrative_structure.template` the article ended up using,
and any detected `contradictions` between notes and published piece. Elements
are tiered `author_documented` (the interview itself says it) or
`model_inferred`; the tier never upgrades downstream, and every element carries
`EXTRACTED_FROM` span IDs back into the segments (§5).

**The distribution is itself a finding.** Across the 49 non-holdout chains:
`narrative_synthesis` 26, `theme_extraction` 14, `selective_compression` 6,
`tension_identification` 1, `contextual_framing` 1, `pattern_recognition` 1 —
the author's reasoning is dominated by two operations, and the "interesting"
rare operations are genuinely rare. Element tiers: 103 of 355 elements are
`author_documented` (98 observations + 5 interpretations); 252 are
`model_inferred`.

**Calibration was measured, not assumed.** A second model run checked every
element of every chain against its cited spans: 106 agree / 10 partial /
0 disagree / 0 unsupported (96% agreement on the strictest check, at ~$0
compute). That gate cleared extraction to run corpus-wide.

### Layer 4 — narrative profile (`byline narrative`)

The same open-then-close discipline applied to story shape: the model
free-labeled each article's macro structure, the labels consolidated into four
templates (`configs/narrative_templates.json`): *observation → evidence →
interpretation → conclusion* (24 articles), *anecdote → underlying_theme →
broader_implication* (18), *question → exploration → competing_perspectives →
conclusion* (5), *problem → complication → discovery → resolution* (2). Each
record additionally captures opening strategy, conclusion type, resolution,
and a paragraph-role histogram (the schema field that later matters for the
"by" quirk, §14). 49 records; extraction audited on pair 01 first
(observations 0.67 / interpretations 0.80 against the article), then run
corpus-wide. A quarantine file (`data/derived/narrative_failures.jsonl`)
catches any pair whose output won't validate — never silently dropped; the
final 57-pair run finished with **0 failures** (the file is empty), after two
early failures from the pre-removal 58-pair run were cleared by the
regeneration (§3.4).

### The glue: passage alignment

Layers 2–4 are claims about *specific text*; `alignments.jsonl` (6,696 rows)
is the evidence linking them. A deterministic, coverage-laddered string aligner
matches interview excerpts to article passages at four confidence levels —
verbatim / near / paraphrase / thematic — each row carrying `pair_id`, side
span IDs, coverage ratio, and a provenance tier. Alignment is what makes
"this observation describes *this* exchange" checkable rather than asserted,
and it later powers the auto fidelity metric that became finding (4) (§10).
## 5. The knowledge store — and the graph question

### What it is

`data/derived/byline.db` (SQLite) plus JSONL artifacts plus `.npy` matrices:
the manifest (114 rows), segments (3,459 spans across 619–1,248-word
documents), 228 style profiles, 6,696 alignments, 49 thought chains, 49
narrative records, the parse cache, and the normalize manifest. Every object
carries pair ID, side, span IDs, and provenance tier; nothing references the
raw corpus directly (all pointers resolve through `data/raw/`).

### Why not a database with a graph in it

SPEC §9.7 closed the stack: **no FAISS, no vector server, no graph DB, no
Postgres.** The bet was that at 57 pairs — thousands of vectors, hundreds of
chains — brute-force cosine in numpy over `.npy` files is indistinguishable
from an index, and JSONL keeps every artifact diffable and hand-checkable.
RQ4 asked the research version of the same question: *does a graph
representation (excerpt ↔ passage ↔ thought-chain ↔ template nodes) buy
anything over the flat store?*

**RQ4 result: no.** The graph's edges *are* the ID references already embedded
in every JSONL row; a graph DB would add a query layer over information the
flat store already answers structurally, at the cost of a second source of
truth. The flat store stands (DECISIONS.md, 2026-12-06). This is recorded as a
*decision backed by an observation*, not by a benchmark — an honest limitation
carried into §13.

### The provenance invariant

The store's one real rule: **derived objects never mutate corpus text, and
provenance never merges or upgrades.** A `model_inferred` interpretation stays
`model_inferred` even when it aligns verbatim with an author-documented
observation. `EXTRACTED_FROM` chains every element back to specific span IDs;
§10's fidelity analysis is only meaningful because of this.
## 6. Retrieval, explained from the code

### The five channels

| Channel | Source artifact | Vector | Rows | Build command |
|---|---|---|---|---|
| semantic | EmbeddingGemma-2 embeddings of 3,142 paragraph spans, mean-pooled per side, L2-normalized | 768-d float32 | 114 (side-level) | `byline embed` |
| lexical | signature content n-grams (Layer 1), blake2b signed hashing trick | 1024-d | 114 | `byline build-vectors` |
| syntactic | POS bigrams+trigrams (Layer 2), same hashing | 1024-d | 114 | `byline build-vectors` |
| cognitive | thought-chain operation labels + template steps, hashed bag | 1024-d | 49 (pair-level) | `byline channels` |
| narrative | template name, opening/conclusion/resolution, paragraph-role histogram, hashed bag | 1024-d | 49 (pair-level) | `byline channels` |

Two implementation details the code makes load-bearing:

- **Two row kinds, one store.** Side channels have 114 rows (article and
  interview per pair); pair channels have 49 (one per non-holdout pair,
  because a thought chain describes the whole interview→article *move* and has
  no side). The store reconciles them with a pair→rows join rather than
  duplicating pair vectors (`retrieval/store.py`).
- **Deterministic hashing everywhere except semantic.** The four non-embedding
  channels use a blake2b signed hashing trick — no Python `hash()`, no model,
  byte-identical across machines. The semantic channel is the only learned
  component, and it is symmetric (no query/passage prefixes — a deliberate
  step-1 decision recorded in the sidecar).

### Hybrid scoring

`FinalScore = Σ w_c · cos_c / Σ w_c` over the channels that can score a row —
a weighted mean, so scores stay comparable when a row lacks a channel (holdout
pairs have no cognitive/narrative rows). The default profile
(`configs/retrieval_weights.json`) is semantic-heavy: 0.4 / 0.2 / 0.2 / 0.1 /
0.1, explicitly marked **untuned**, with a reserved `writing_types` override
slot (RQ5; never used — DECISIONS.md). Free-text queries build vectors for the
three side channels (semantic via the embedding server; lexical/syntactic via
the *same* hashed feature functions as indexing, so buckets and signs align
exactly).

### Holdout integrity in the substrate

`configs/holdout.json` pairs (06 28 33 53 59 63 75 81) are excluded from every
search by default; the extractor and channel builders *raise* on holdout pairs
rather than skipping them; the context assembler audits its own output. The
holdout was never touched by thought-chain extraction — a SPEC hard rule
enforced in code, not convention.

### The cross-topic demo (the mechanism made visible)

`byline retrieve --seed-pair 01 --include-holdout` with the default weights
returns **pair 02 at score 0.936** — driven by narrative channel 1.000 and
cognitive 0.761, lexical 0.000. A food-critic profile querying a museum profile
matches because the *editorial move* is the same: "a particular instance opens
toward a broader claim." This is the hand experiment (§2.5) surviving contact
with code, and it is the mechanism the A–D ladder tests at scale: A = semantic
neighbors; B = + lexical/syntactic channels + style profile; C = + neighbor
thought chains; D = hybrid-ranked neighbor narrative structures.
## 7. The tech stack, and why

### The approved stack (SPEC §9.7 — closed list, dependency gate enforced)

- **Python 3.12 via uv** (system Python was 3.14; uv pins and manages).
- **spaCy `en_core_web_sm` 3.8.0** — deterministic NLP for Layers 1–2.
- **numpy** — vectors, cosine, hashing tricks. The entire "retrieval engine."
- **SQLite + JSONL** — the store (§5). **pydantic v2** — schema validation for
  every artifact. **typer + rich** — the CLI. **pytest** — 399 tests at Phase
  5 closeout (6 skipped = live-LLM tests gated behind `BYLINE_LIVE=1`).
- **Model access only via OpenAI-compatible HTTP** to local `llama-server`
  binaries. No inference library ever entered the venv.

### Explicitly rejected, with reasons

- **torch / sentence-transformers** — a model-loading path inside the venv was
  an architecture violation (§9.8), not a convenience.
- **Ollama** — second HTTP server, rejected for stack simplicity when
  `llama-server` was already running.
- **FAISS / Qdrant / Postgres / graph DB** — 57 pairs don't need indexes (§5,
  RQ4).
- **LangChain / orchestration frameworks** — the pipeline is six explicit CLI
  commands in a fixed order; a framework would add indirection without removing
  work. (Stanza was deferred in SPEC as an optional upgrade; it never became
  necessary.)

### The runtime reality (operational knowledge that cost real debugging)

- Chat runs on a **shared harness `llama-server` at 127.0.0.1:1234**
  (Qwen4-35B-A3B); the project's own :8080 instance stayed dormant.
- Embeddings run on a **second server at :8081** (EmbeddingGemma-2,
  `UD-Q4_K_XL`, 768-d, symmetric).
- Two hard-won gotchas, both in `docs/LESSONS.md`: thinking-off requires
  **both** `enable_thinking:false` and `reasoning_effort:"off"` per request
  (either alone → HTTP 500); and the embedding server needs
  `--ctx-size/--batch-size/--ubatch-size 4096` because corpus paragraphs exceed
  512 tokens (the default ubatch crashes the server).
- **Prompts are versioned files** (`prompts/base.md`, `condition_b/c/d.md`),
  never inline strings — so every generated article in §10 is reproducible
  against a known prompt version.

### Why this stack is the argument

Every choice serves the project's actual constraint: one researcher, one GPU
box, a corpus that must stay private and read-only, and findings that must be
auditable by hand. The stack is boring on purpose — the research risk was
buried in the representation and the eval design, not in infrastructure, and no
dependency was allowed to pull research attention away from those.

---

## 8. How it was built

Seven phases in a little over a day of concentrated work (2026-12-05 →
2026-12-06), each closed by an explicit acceptance gate — most gates *user*
gates, by design. `docs/PLAN.md` and the append-only `docs/PROGRESS.md` are
the running record; the narrative below compresses them.

### The order of operations was the argument

The build order itself encoded the thesis: **hand-first, corpus-second,
generation-last.** Before any pipeline code, SPEC §16 required a manual
experiment: hand-build one thought chain and the excerpt→passage alignments
for pair 01. That exercise produced the `title_link` confirmation ("a prayer
in gold", notes line 19 → the published title), the 13 alignments the string
aligner later had to reproduce, and proof that the representation was
constructible from the data. Every subsequent phase then reproduced a human
result before scaling: segmentation round-tripped the hand experiment
verbatim; extraction matched the gold chain's operation and caught its title
link exactly; the aligner recovered all 13 hand alignments (stricter than the
generous hand labels — the hand "near-verbatim" was really 0.54 coverage).

### Phase-by-phase, with the friction that mattered

- **Phase 0 (ingest & audit).** Manifest over 116 files → 58 pairs; format
  classification (author notes / Q&A / actx); a review-flag pass resolved by
  LLM best-guess plus user verdicts: 30 notes-style, 50 boilerplate+narrative,
  58 plan-block; 84/85 likely-Wilson; **no article truncated** — and the
  audit discovered the manifest's `article_complete` flag conflated
  byline-position with truncation, fixed by a schema split (`byline_position`
  vs `truncation`).
- **Pair 60 removal (data integrity).** Mid-Phase-2, pair 60 was ruled bad
  data (mispaired files). Both files removed from corpus and `data/raw/` by
  user decision; every derived artifact regenerated; 58 → **57 pairs**,
  3,479 → 3,459 spans. The lesson recorded at the time: regeneration must be
  mechanical, and derived data is never hand-patched (§3.4).
- **Phase 1 (representation, deterministic).** Segments with stable span IDs,
  style profiles (Layers 1–2), the string aligner. Zero model calls; every
  claim checkable by re-running code.
- **Phase 2 (reasoning, first model phase).** A spike settled the serving
  question first: the GPU had no headroom for a second chat server, so
  Byline called the harness's existing `llama-server` (:1234) — zero extra
  VRAM, verified with a 5-call batch. Then: holdout selection (seed
  20261206, user-approved), the open-label taxonomy pilot (§4), schema v1.2,
  pair-01 gold comparison (operation MATCH; recall 1.0 but precision 0.32 —
  the model over-cites evidence, a finding the calibration sheet then judged),
  corpus extraction (49 chains, mean 23.6s, 7 repair rounds, 0 JSON failures),
  and the calibration gate: the *user* scored the review sheet; 106 agree /
  10 partial / 0 disagree closed RQ2.
- **Phase 3 (narrative).** Template pilot → 4 templates; corpus run 48 + 1,
  0 failures, mean 3.8s (article-only prompts are much smaller than
  extraction's).
- **Phase 4 (store & retrieval).** Embedding server stood up (:8081,
  EmbeddingGemma-2); all five channels built; hybrid scoring; the
  cross-topic demo (§6) hit its anchor: 01→02, narrative 0.936, lexical
  0.000.
- **Phase 5 (generation & eval).** Chat client, cumulative context
  assembler, versioned prompts, manifest-carrying runner — then a
  user-reviewed pilot *before* the batch (§9).

### The prompt-hardening history: soft rules fail, examples work

The pilot (pair 06 × A–D) went through **four user-review rounds**, and each
round produced the same lesson in a different costume. Round 1 (style,
length, figure-conflict precedence): the conflict rule written softly still
failed on C/D — the regenerated draft still said "24 years"; only the
strengthened rule *with the concrete 24-vs-25 example* fixed it. Round 2
(found a computed "18 years in Deep Ellum" invented from nothing, a
period-merge error, reporter shorthand quoted as speech, a source misspelling
copied through): round 3 fixed most with explicit bans — but "Trammel Crow"
(the notes' misspelling) slipped through again; round 4, with the Trammell
Crow example spelled out, fixed everything. Final `prompts/base.md` rules:
plain reportorial voice, 650–950 words (corpus p25–p75), verbatim quotes only
from the interview, answers beat press boilerplate on conflicts, no computed
durations, no unstated interpretations, silent name-spelling fixes. The
residual round-4 fabrications ("eighth-grade teacher") were *accepted, not
regenerated* — they became eval material, and one of them (the invented
teacher) is exactly what the auto fidelity metric later red-flagged
independently. Convergent validity for free.

### User gates, test culture

Five explicit user gates: holdout approval, calibration scoring, the pilot
go/no-go (four rounds), the 160-cell human eval, and the RQ6 decision. The
test culture matched: mocked by default, live-LLM tests gated behind
`BYLINE_LIVE=1`, and a "full check" ritual (ruff check + ruff format + pytest)
required before any phase was called done — closing at **399 passed / 6
skipped**, up from 24 tests after segmentation day one.
## 9. The experiment

### Question

Can a local LLM, given a single author's retrieved *editorial reasoning*
(thought chains, narrative templates, style profiles) from a 49-pair library,
write a feature from an interview it has never seen — and does each layer of
editorial context earn its place?

### Holdout and the zero-leakage guarantee

8 pairs held out (06, 28, 33, 53, 59, 63, 75, 81), seeded selection
(`configs/holdout.json`, seed 20261206). The library — chains, narratives,
style aggregates, vectors, retrieval store — was built without them, enforced
in code at three independent layers: the store filters holdout rows by
default; the context assembler excludes the target pair's own rows; and a
post-assembly audit raises if *any* retrieved provenance names a holdout pair.
Verified after the fact: **zero holdout leakage across all 32 generated
units** (provenance manifests, 32/32 OK).

### The cumulative ladder

Each condition adds exactly one layer, so differences attribute cleanly (SPEC
§12):

| Cond | Adds to the previous |
|---|---|
| A | interview + base prompt + semantic-RAG neighbor articles |
| B | + lexical/syntactic references + author style profile |
| C | + retrieved thought chains (cognitive layer) |
| D | + narrative structures via hybrid multi-channel retrieval |

The ladder has a *prefix property* enforced in code: the base prompt is
byte-identical across conditions, addenda are cumulative (`A: base; B: +b;
C: +b+c; D: +b+c+d`), and the context sections nest — so B is literally A plus
one section, and any behavioral difference is attributable to the added layer.
One documented deviation: pair-level channels (chains, narratives) have no
text-query form, so D ranks the three side channels and attaches the retrieved
pairs' chain/narrative artifacts.

### Model, prompts, provenance

Qwen4-35B-A3B IQ4_XS on the shared local server, thinking off, temp 0.7, max
4096 tokens. Every unit carried a manifest: prompt sha256, per-section token
estimates and drop counts, retrieved pair IDs, server usage, latency, model
parameters. All 32 units: 29,706 completion tokens, mean latency 11.9s, 0
runner failures. Retrieval queries were offline and deterministic (each
condition queries the target's own stored rows), so generation is reproducible
without the embedding server.

### Measurement: human primary, auto secondary (SPEC §12)

The **human pass** (the user, all 8 pairs × 4 conditions): 5 criteria scored
on an A/P/D rubric (1 / 0.5 / 0) — Lindsey-like voice, structure, factual
fidelity, use of retrieved context, publishability — plus a fabrication flag,
"earned its budget" verdicts per layer, and overall rankings. 160 criterion
cells. The **auto metrics** were pre-registered as secondary: quote-accuracy
ladder (verbatim / near ≥0.85 / paraphrase ≥0.55 / unsupported via the string
aligner), sentence-level fidelity trace, structural similarity (POS n-gram
Jaccard), lexical consistency (signature n-gram overlap + author-profile
cosine), efficiency, provenance integrity. One design call worth recording:
quote matching uses `filtered_coverage` (4-char minimum match blocks) because
random prose scores 0.67 coverage against a 200-word haystack from 1–3-char
coincidences — measured, not guessed.

The pilot-before-batch rule mattered: the four hardening rounds (§8) ran on
pair 06 alone, so the 32-unit batch never double-paid for prompt bugs.

---

## 10. Results

The evaluation produced two layers of measurement, by design. The human
evaluation (the user, single evaluator, 160 criterion cells: 8 pairs × 4
conditions × 5 criteria, plus overall rankings and layer verdicts) is primary.
The automated table (quote classification, fidelity trace, POS-Jaccard, length
gap, provenance) is secondary — and, as §10.3 explains, earned exactly that
demotion.

### 10.1 Human evaluation: C leads the rubric, D wins the rankings

Mean criterion score (A = 1.0, P = 0.5, D = 0.0; `?` excluded):

| Condition | Mean | A-codes | P-codes | D-codes | ? |
|---|---|---|---|---|---|
| A (interview only) | 0.513 | 4 | 32 | 3 | 1 |
| B (+ style profile) | 0.588 | 7 | 33 | 0 | 0 |
| C (+ cognitive chains) | **0.700** | 16 | 24 | 0 | 0 |
| D (+ narrative skeletons) | 0.613 | 9 | 31 | 0 | 0 |

The distributional signature matters more than the means: **every layer above A
eliminates the failing codes.** A's three D-codes are all in pair 28 (the wholly
fabricated article); B, C, and D have none anywhere. The floor rose immediately,
and then plateaued — no layer reliably improved over its predecessor.

The ranking question complicates the picture in a way the criterion rubric
alone would miss. First-place wins: **B took 3** (06, 33, 81), **D took 3**
(28, 59, 63), C took 2 (53, 75), A took 0. On cumulative rank points: **D 24 >
C 21 > B 20 > A 15.** So C produced the best *editorial quality* — most
A-codes (16 of 40), winning mostly on theme and depth — but D produced the most
consistently Lindsey-like *articles overall*. The user's own reconciliation: C
produced the best theses (pairs 53, 33) and also the most invented specifics.
Best article of the run: **06/B**, "Forty Years of Flying by the Seat of Her
Pants." Worst: **28/A** — reads like a real article, almost entirely invented.

### 10.2 Per-layer verdicts: each layer earned its budget, differently

- **B (style)** earned its budget on 06 and 81 — best voice of the four — but
  overwrote proper nouns from the source (pair 59's interviewee became
  "Quickly-Smith"). Voice transfer can damage grounding.
- **C (cognitive)** earned its budget on 53, 75 (thesis), and 33 — best central
  ideas — and committed the most fabrications. The layer that teaches the model
  *how Lindsey thinks* also emboldens it to say things the sources don't say.
- **D (narrative)** earned its budget on 28, 59, 63, and 75 — best arcs and
  openings — and never once suppressed a fabrication. Structure is orthogonal
  to truthfulness.
- The aggregate answer to "did the layer earn its budget in sequence?":
  **no single layer reliably improves over its predecessor.** Each helped on
  some pairs, none compounded.

Two systematic weaknesses appeared across all or most conditions: speaker-
attribution drift when notes don't label speakers (pairs 63, 75), and the total
absence of hedging — no condition ever flagged missing or ambiguous information;
every condition committed to specifics.

### 10.3 Automated metrics: a table that measured the wrong thing — and proved it

The automated layer (quote classification against source text, token-overlap
fidelity trace, POS-profile Jaccard, length-gap, provenance check) ran cleanly
on all 32 generations; provenance manifests verified 8/8 for every condition.
Per-condition aggregates:

| Condition | Words | Quotes v/near/para/UNSUP | Mean fidelity | Mean POS-J |
|---|---|---|---|---|
| A | 6,595 | 19/49/1/12 | 0.788 | 0.456 |
| B | 6,282 | 16/36/6/4 | 0.893 | 0.443 |
| C | 6,762 | 15/23/0/0 | 0.921 | 0.441 |
| D | 6,681 | 25/58/1/1 | 0.896 | 0.445 |

Read naively, this table says "C is the best condition, by a wide margin" —
cleanest quoting, highest fidelity, zero unsupported quotes. The human eval said
something more interesting: C is good at *thesis quality* but had the most
fabrications. The reconciliation is the metric inversion: **the fidelity trace
measures quoting behavior, not factual accuracy.** Pair 75/D has the highest
fidelity trace in the set (0.966) and zero unsupported quotes — and the worst
fabrication content. A model that quotes source sentences verbatim while
weaving invented claims around them scores perfectly. Fabricated *content*
that doesn't quote anything scores fine on fidelity precisely because it
doesn't quote. The unsupported-quote classifier caught fragments of the problem
(A: 12 UNSUP, dominated by pair 28/A's 11/11 unsupported quotes and its 0.045
fidelity — the one case where machine and human agreed completely), but
plausible, non-quoting invention is invisible to it.

This is the run's clearest methodological lesson, and it matches the literature:
evaluating whether generated claims are supported by sources is an open problem
(Yue et al. 2023, EMNLP Findings), and surface-form consistency metrics are
known to diverge from factual consistency (Laban et al., TACL, on NLI-based
inconsistency detection). Byline's small, human-primary protocol avoided
trusting a number that would have crowned the wrong condition.

One grading hazard surfaced late: in pairs 28 and 63 the reference article
covered a *different project* than the interview — the "wrong target" problem
the corpus design anticipated, showing up in the eval packets themselves.

## 11. The headline finding: garble-repair

If Byline produced one result worth writing up, it is this: **when the source
interview is damaged, the model invents a plausible repair — and no amount of
retrieved context reduces the tendency.**

### The phenomenon

The corpus contains transcripts with genuine damage: garbled proper nouns,
truncated phrases, unclear speaker labels. Across the evaluation, every garbled
pair produced invented repairs at every context depth:

- Garbled names became invented entities: pair 53's damaged name came back as
  "Misty Copeland," repeated across all four of that pair's conditions; pair
  33 produced a "Terea Stern"; and pair 75 — notes about choreographer Chris
  Ramirez — grew an invented "Jeff Hurst" protagonist.
- Damaged phrases became invented facts: pair 06's notes say only "DISD
  teacher" and the article said "eighth-grade teacher"; garbled venue mentions
  resolved to a fabricated Amon Carter detail.
- The repairs were *plausible* — that is what made them dangerous. They read as
  faithful concretizations of the interview, not as guesses.

### The invariance

The decisive observation is not that the model hallucinates — that is expected
(Ji et al.'s survey catalogs exactly this failure class in NLG generally). It
is the invariance profile:

1. **Every garbled pair**, not a random subset.
2. **Every context depth** — A, B, C, and D alike. The model with the full
   four-layer representation garbled-repaired exactly as often as the model
   with nothing but the raw interview.
3. **Never decreasing as context grew.** The intuitive hypothesis — that better
   retrieval would eventually ground the model out of its inventions — was
   tested by the ladder itself and failed. More context changed theses, voices,
   and arcs; it never changed the repairs.
4. **No hedging anywhere.** No condition ever flagged missing or ambiguous
   information. The model committed to specifics under all four conditions.

Points 1–4 together mean garble-repair is the one failure mode in Byline that
is *context-invariant*. Every other observed weakness — wrong voice, weak arc,
missing thesis — was partially responsive to a context layer. This one was not.

### Why retrieval cannot fix it

The mechanism is the cleanest explanation available: the damage is *in the
source*. There is nothing to retrieve that would repair it — the garbled string
is what the store contains, so retrieval faithfully returns the damaged text,
and the language model resolves the resulting ambiguity the way language models
resolve ambiguity: by generating the most plausible completion. The invented
"Misty Copeland" is not a retrieval failure; it is the model doing exactly what
next-token prediction does when faced with noise. No amount of additional
author-context makes a garbled name ungarbled.

### Consequences

This finding drove the project's final decision gate. The Phase 6 question was
whether to fine-tune. The user's verdict, recorded in the eval summary: the
failure is "partly retrieval-fixable" — missing entity names (pairs 75, 81) and
speaker-attribution drift (63) plausibly *are* retrieval-fixable with better
grounding — but "garble-repair looks baked into the model." The SPEC's
fine-tuning trigger was not met, so RQ6 closed as **no fine-tune**, with the
recorded contingency that if fine-tuning ever happens in this system's future,
it should target *hedging on garbled source text* — teaching the model to say
"the notes here are damaged" instead of inventing. That contingency remains
open (§15).

For a local-first system, the finding has a second edge: it bounds what
"knowing everything about one author" can buy. Byline's four layers genuinely
moved voice, thesis, and structure. They did not, and cannot, supply facts the
source never contained.

## 12. Verified science context

Everything in this section was verified against the literature databases during
drafting (arXiv API and Crossref, 2026-12-06); each citation below resolved to
a real paper with the identifiers shown. Byline did not use any of these works
as tools — SummaC needs NLI models and FRANK is a benchmark suite, neither in
the approved stack — they are context: the places where Byline's findings land
in the map.

### RAG: the frame Byline occupies

The term "retrieval-augmented generation" comes from Lewis et al., *Retrieval-
Augmented Generation for Knowledge-Intensive NLP Tasks* (NeurIPS 2020,
arXiv:2005.11401), which combined a parametric seq2seq model with a dense
non-parametric index over Wikipedia and showed RAG models generate "more
specific, diverse and factual language" than parametric-only baselines. Gao et
al.'s survey (arXiv:2312.10997) traces the field from Naive through Advanced to
Modular RAG, scrutinizing the retrieval/generation/augmentation triad.

Byline is a RAG system in exactly this sense, with three deliberate
distortions of the template: the corpus is one author's 57 interview→article
pairs rather than the world's knowledge; the index is five heterogeneous
similarity channels over that corpus rather than one dense Wikipedia index; and
there is no fine-tuning of the generator at all — everything is in-context. In
Gao's taxonomy Byline sits closest to Modular RAG (multiple specialized
retrieval channels feeding one generator), arrived at independently. Lewis et
al.'s headline property — retrieval buys specificity and factuality — is what
the A→D ladder tested, and §11 records where it held (missing entities,
speaker attribution) and where it broke (garble-repair).

### Hallucination: the failure class Byline isolated

Ji et al., *Survey of Hallucination in Natural Language Generation* (ACM
Computing Surveys 2023, arXiv:2202.03629, DOI 10.1145/3571730), is the standard
map of the field: what hallucination is, how it's measured, and how it's
mitigated, across summarization, dialogue, QA, and data-to-text. Byline's
garble-repair finding is a small, clean contribution to this literature: a
hallucination instance that is (a) triggered by noisy *input* rather than noisy
training data, (b) *invariant to retrieval augmentation* — the mitigation the
survey treats as primary — and (c) unflagged by the system under every context
condition tested. The survey's mitigation menu (decoding constraints,
post-hoc verification, retrieval grounding) all fail against it for the reason
§11 gives: the damage is in the retrieved source itself.

### Evaluation: why the inversion finding is expected

Three papers bracket the measurement problem Byline hit. Laban et al., *SummaC*
(TACL, arXiv:2111.09525), showed that detecting inconsistency between a
generated text and its source requires careful granularity handling — naive
sentence-level NLI underperforms badly. Pagnoni et al., the FRANK benchmark
(NAACL 2021, DOI 10.18653/v1/2021.naacl-main.383), benchmarked automatic
factuality metrics themselves and found they disagree substantially with human
judgments. And Yue et al., *Automatic Evaluation of Attribution by Large
Language Models* (EMNLP 2023 Findings, arXiv:2305.06311), report that verifying
whether generated claims are supported by their sources "remains an open
problem" even a few years ago, with prompting-LLM evaluators showing
"promising signals and challenges."

Byline's metric inversion — a fidelity metric crowning the pair with the worst
fabrications (§10.3) — is this literature in miniature: surface-form consistency
metrics measure quoting, not truth. The project's response was the only one the
literature supports at this scale: human-primary evaluation, automated metrics
demoted to flags, and the disagreement reported rather than smoothed over.

### What is *not* in the literature

Honesty requires the negative space too. No verified source addresses
single-author editorial-reasoning modeling with structured multi-channel
retrieval; the nearest neighbors (personalization, style-transfer, authorship
stylistics) were not part of the verified anchor set and are not cited here.
Byline's niche — n=1, corpus-scale, human-in-the-loop — is small enough that
the closest science is the general RAG and hallucination literature above, not
a personalization subfield.

## 13. The research questions, answered

SPEC §2 posed six research questions. Here is each one's verdict, with the
evidence that closed it — including the two that stayed honestly open.

| RQ | Question (SPEC §2) | Verdict | Evidence |
|---|---|---|---|
| **RQ1** Syntactic abstraction | Can the author's grammatical patterns be extracted and retrieved independently of vocabulary? | **Yes, with a caveat** | POS-bigram/trigram and signature-ngram channels built over 114 texts; syntactic NN retrieval surfaced same-genre neighbors across different topics (pair 01 Kimbell ↔ 51 Kimbell Maya / 63 Amon Carter at 0.91 POS similarity — different subjects, similar grammar). Caveat: the channel was validated by spot-check plausibility, not a controlled topic-independence experiment. |
| **RQ2** Editorial reasoning | Can an LLM identify *repeatable* editorial patterns from source → finished writing? | **Yes** | The corpus-wide pilot converged on an 8-operation taxonomy; 49 thought chains extracted over the 49 non-holdout pairs; user-scored calibration gate: **106 agree / 10 partial / 0 disagree = 96% agreement** on 116 elements, with operations 10/10. The strongest positive result in the project. |
| **RQ3** Thought-chain retrieval | Can previously observed reasoning be retrieved and applied to new source material? | **Partially** | Chains retrieve (the 01→02 anchor at 0.936; C-condition context assembled from hybrid-ranked neighbors) and application measurably changed output — C led the human rubric (0.700, most A-codes) and produced the run's best theses. But application carried a fabrication cost, and no layer compounded reliably (§10). |
| **RQ4** Narrative construction | Can the system identify how observations become a cohesive argument? | **Yes (templates), no (graphs)** | Four recurring narrative templates account for all 49 extracted chains (24/18/5/2 — no chain fell outside the taxonomy); D-condition arcs and openings were rated best on 3–4 pairs. The graph-database sub-question closed by observation: retrieval relevance scored uniformly P, no evidence required graph traversal — the flat store stands (DECISIONS). |
| **RQ5** Hybrid retrieval | Does five-channel hybrid beat conventional RAG? | **Not established** | The ladder shows retrieval context improved fidelity *mechanics* (unsupported quotes 12→0, trace 0.788→0.921 from A→C), but weights were prior-based and never tuned, and no single-channel baseline RAG was run as a control. `writing_types` stays reserved. Honest answer: untested as posed. |
| **RQ6** Fine-tuning necessity | Can this be achieved with retrieval + prompting alone? | **Yes — closed, no fine-tune** | The SPEC trigger ("B–D reveal a systematic, retrieval-unfixable gap in the modeled behavior") was not met: no editorial gap B–D failed to address. The one unfixable failure (garble-repair, §11) is model-invariant, so fine-tuning was the *only* remaining lever and the user ruled it out of scope, with the hedging contingency recorded. |

Scoreboard: three yeses (RQ1, RQ2, RQ4-core), one partial (RQ3), one
untested-as-posed (RQ5), one closed-by-decision (RQ6). The two soft spots are
both about *measurement*, not capability: RQ1's channel works but wasn't put
under a controlled test, and RQ5's comparison was never run. §14 lists what
that costs the claims.

## 14. Limitations

Stated plainly, in descending order of how much they dent the claims:

1. **n = 8 holdout, one evaluator.** The human evaluation is the primary
   measurement and it rests on eight pairs scored by one person (the author of
   this system — not a blind rater). The paired A–D design per interview
   controls for interview quality but not for evaluator bias. The C-vs-D
   ranking tension (§10.1) is exactly the kind of result a second evaluator
   might resolve differently.
2. **One model, one server.** Everything characterizes Qwen4-35B-A3B IQ4_XS at
   one quantization on one machine. The garble-repair finding is presented as
   a property of *this* model under *this* prompt architecture; other models
   may garble-repair less, and the invariance result would need re-testing.
3. **Telegraphic source notes.** The corpus is shorthand, not prose. Several
   counted "fabrications" are unrecoverable ambiguities rather than pure
   inventions — pair 63's unlabeled speakers, pair 75's unnamed protagonist.
   The garble-repair phenomenon survives this discount (it is about *damaged*
   text, which is real), but per-pair fabrication counts are upper bounds.
4. **No tuned retrieval, no baseline control.** Weights are priors; there is
   no single-channel RAG baseline and no per-writing-type tuning. RQ5's
   question, as the SPEC posed it, simply was not run (§13).
5. **Reference-article mismatches.** In pairs 28 and 63 the paired reference
   article covered a different project than the interview — a grading hazard
   in the eval packets themselves, flagged late and not fixable retroactively.
6. **Weak secondary metrics.** `author_cos` was near zero everywhere (hashed
   sparse bags over ~single-article vocabularies) and was treated as noise;
   POS-Jaccard hovered around 0.44–0.46 across all conditions without
   discriminating. The automated layer's only load-bearing numbers are the
   quote classifier and the fidelity trace — and the trace inverts (§10.3).
7. **Single-author, single-publication scope.** Byline models one writer's
   DFW arts-and-culture editorial reasoning. Nothing here transfers as a
   claim about journalism, authorship, or RAG in general; the transferable
   pieces are the method (ladder ablation, human-primary eval) and the
   garble-repair phenomenon.
8. **Prompt-hardening confound.** The four prompt rounds (§8) improved quote
   discipline and register; the A–D comparison holds prompts fixed across
   conditions, but every condition benefits from the hardened base prompt.
   Absolute quality numbers are prompt-era-specific.

## 15. Verdict

**Did Byline work?** As a proof-of-concept, yes, decisively: an interview goes
in, five-channel retrieval assembles the author's accumulated editorial
reasoning, a local model writes an article with a complete provenance
manifest, and the whole pipeline runs offline on consumer hardware with 399
passing tests behind it. The system demonstrated — with a 96% human-agreement
gate — that a single author's editorial reasoning is extractable, structurable,
retrievable, and applicable.

**Was it worth building?** The research answer is more interesting than a
yes. The build produced one positive result (reasoning extraction and
application measurably improve theses, voices, and arcs) and one negative
result that is the more durable contribution: **fabrication of damaged source
text is context-invariant.** No retrieval depth, no amount of author knowledge,
no prompt rule eliminated it. For a field that treats retrieval augmentation as
the default hallucination remedy, a cleanly isolated failure class that
retrieval *cannot* reach is a useful negative result.

**What would change the verdict?** In rough cost order: a second evaluator on
the existing packets (resolves the C-vs-D tension); a controlled RQ5 baseline
(single-channel RAG, tuned weights); a hedge-prompt experiment on the worst
pairs (28, 75) to test whether the baked-in failure can be nudged before being
written off; a deterministic garble-detection gate at ingestion — the one
engineering control the evidence actually demands from any real publish path;
and, only if all of those leave residue on the table, the fine-tuning question
the user has currently ruled out, aimed narrowly at hedging on garbled input.

The corpus stays read-only, the code stays local, and the decision log stays
open. That is the state of the system as of 2026-12-06.

---

*End of brief. Sources for every quantitative claim: `SPEC.md`,
`docs/DECISIONS.md`, `docs/PROGRESS.md`, `docs/LESSONS.md`,
`docs/ANTI_PATTERNS.md`, `outputs/phase5-final-report.md`,
`outputs/eval/metrics_table.md`, `outputs/eval/HUMAN_EVAL_SUMMARY.md`, and the
live artifacts under `data/derived/`, `data/indices/`, and `configs/`.
Citations verified via arXiv API and Crossref on 2026-12-06.*
