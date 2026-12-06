# Progress log (append-only, newest at bottom)

## 2026-12-05
- Done: Ran bootstrap-project. Kit filled in (AGENTS.md CONFIGURED; docs/ARCHITECTURE, CONVENTIONS, TESTING, SECURITY, DECISIONS). Verified: 116 corpus files = 58 pairs (each prefix exactly twice); uv 0.10.9 and a local llama-server build exist; no code/pyproject/git/CI exist yet.
- State: Spec-only repo (SPEC.md v1.1, build-ready). No scaffold, no dependencies installed, not a git repo.
- Next: Decide on `git init` + scaffold (pyproject/uv, SPEC §9–10), or run the SPEC §16 hand experiment on pair 01 first.
- Open questions: git init? Python 3.12 pin via uv (system python is 3.14)? Confirm actx authorship; locate/start llama-server models.

## 2026-12-05 (2)
- Done: Scaffolded project. uv sync on Python 3.12.16; SPEC §9.7 deps installed (openai, pydantic, pydantic-settings, spacy, numpy, typer, rich; dev: pytest, ruff). Created SPEC §10 layout; `byline.common.config` (pydantic-settings) + `byline config` CLI; 3 smoke tests passing; ruff check+format clean. Moved corpus to `corpus/arts-and-culture-feature-pairs/` per SPEC §10 (116 files intact, git-ignored). Standing rule: agent never commits/pushes (see DECISIONS).
- State: Scaffold complete and verified (`uv run pytest` → 3 passed; `uv run ruff check` → clean). Uncommitted — awaiting user commit.
- Next: SPEC §16 pair-01 hand experiment, then Phase 0 (corpus audit → manifest.jsonl).
- Open questions: spaCy model `en_core_web_sm` not yet downloaded (needed Phase 1; ~12 MB, ask first).

## 2026-12-05 (3)
- Done: SPEC §16 pair-01 hand experiment. Artifacts in `experiments/pair01-hand-experiment/` (FINDINGS.md, thought_chain_001.json, alignment_001.jsonl — all JSON-validated). Format classified: hybrid notes (header / press boilerplate L5-9 / question prompts / shorthand). 13 excerpt→passage alignments recorded, 7+ verbatim or near-verbatim. One `theme_extraction` thought chain built per §4.2 with per-element provenance tiers. `title_link` CONFIRMED: "A prayer in gold" verbatim at notes L19 → article title + L10 quote. Byline "LINDSEY WILSON" present (pair 01 author_confirmed).
- State: §16 validates schema + provenance tiering + notes-as-input. 5 schema gaps documented in FINDINGS.md §6 (evidence offsets, notes sub-types, speaker field, narrative tier, alignment tier).
- Next: user decision on folding gaps into §4.2 (schema change = ask first), then Phase 0 corpus audit → manifest.jsonl.
- Open questions: scaffold still uncommitted; llama-server model not located/started (not needed for hand work, needed for Phase 2+); spaCy model pending.

## 2026-12-05 (4)
- Done: (a) SPEC §4.2 schema revised to v1.2 — additive fields from pair-01 findings: evidence offsets/source_section/speaker, top-level alignments[], narrative_structure as tiered object; recorded in DECISIONS.md. (b) Phase 0 steps 1-2 complete: `src/byline/ingest/manifest.py` + `byline manifest` CLI; `data/derived/manifest.jsonl` = 58 rows. Audit: formats notes 35 / qa 19 / verify 4 (pairs 30, 50, 55, 58 need human look); article_complete 37 complete / 21 verify; author_confirmed 51/58 (missing: pairs 13, 26, 47, 68, 83, 84, 85); dates in 11/58 headers; sections a+c 55 / actx 3. Corpus untouched (116 files). 14 tests pass; ruff clean.
- State: manifest is the Phase 0 data foundation; interviewee/venue/exhibition deliberately `"verify"` (regex-unsafe; Phase 2 human/LLM pass). Phase 0 step 3 (segmentation w/ span IDs) and step 4 (permissions check) NOT done.
- Next: Phase 0 step 3 segmentation, or Phase 1 (needs spaCy en_core_web_sm — ask first). Permissions question (step 4) needs user answer.
- Open questions: actx articles for pairs 84/85 have "_wilson" in filename but no byline text — feeds the actx-authorship question; 21 articles need completeness verification.

## 2026-12-05 (5)
- Done: Phase 0 step 3 — format-adaptive segmentation with stable span IDs. `src/byline/segment/segments.py` (per-format rules driven by manifest `interview_format`) + `src/byline/segment/store.py` (idempotent JSONL/SQLite writers) + `byline segment` CLI (`--dry-run`). Outputs: `data/derived/segments.jsonl` + `data/derived/byline.db`, 3479 spans / 58 pairs (interview 2625, article 854; sections: header 74, author_shorthand 2098, question_prompt 130, qa_answer 84, title 58, paragraph 743, byline 53, unlabeled 239). Corpus untouched.
- Verified: ex_015 (pair 01) round-trips the §16 hand experiment verbatim (lines 15–15); unique (pair_id, span_id); no empty spans; every span's text reconstructs exactly from source lines (0 mismatches, all 3479); both sides present for all 58 pairs. 24 tests pass (`tests/test_segments.py` new). ruff clean.
- QA prompt classification audited over all 19 qa files: dash/numbered/interrogative-inversion + short-fragment rules; residual mislabels are conservative (answer text never lost, only prompt-exclusion may be wrong).
- Next: Phase 0 step 4 (permissions answer needed from user), then Phase 1 (spaCy en_core_web_sm — ask first).
- Open questions: scaffold+manifest+segmentation all still uncommitted (user commits); 4 verify-format interviews (30, 50, 55, 58) segmented line-based with `format_uncertain` flag — needs human look.

## 2026-12-05 (6)
- Done: Generated `outputs/review-phase0-flags.md` — human-review sheet for all Phase 0 flagged pairs, with verbatim excerpts inline: A) 4 verify-format interviews (30/50/55/58, first 15 lines each), B) 7 author-unconfirmed pairs (13/26/47/68/83/84/85, byline area each), C) 21 article-completeness `verify` pairs (last 5 lines each, repair/truncate/exclude options per SPEC §13 risk #8), D) 25 no_date_in_header flags (informational). 32 pair entries, checkbox verdict fields throughout.
- State: File is git-ignored (outputs/, contains corpus excerpts — same policy as evals sheets). Corpus untouched (116 files). No code changes; no tests affected.
- Next: user fills in verdicts → update manifest (interview_format, author_confirmed, article_complete) → Phase 0 done → Phase 1 (spaCy en_core_web_sm download — ask first). Phase 0 step 4 permissions answer still outstanding.
- Open questions: same as (5) plus: does no_date_in_header (25 pairs) matter for the plan, or can it stay informational?

## 2026-12-05 (7)
- Done: LLM best-guess pass on the review file (user asked agent to fill verdicts instead of blanks). Read all 4 verify-format interviews + checked endings/bylines of the 21 completeness-flagged + 7 author-flagged articles. Verdicts written into `outputs/review-phase0-flags.md` with confidence levels: A) all 4 format-verify pairs = `notes` (30/55 question-prompted shorthand, 50 boilerplate+narrative, 58 plan-block+notes; no answers-only class needed → no segmentation code change); B) 84/85 LIKELY yes-Wilson (actx `_wilson` filenames), 13/26/47/68/83 UNRESOLVED (no byline text or filename hint); C) all 21 NOT truncated — every article ends in a clean closing sentence; discovered `article_complete` flag conflates byline-position with truncation (manifest.py `byline_verdict`), real truncation check passes.
- State: Review file rewritten with guesses + confirm checkboxes; manifest NOT yet updated (awaits user confirm). Corpus untouched.
- Next: user confirms/corrects guesses → update manifest → Phase 0 done. Remaining genuinely-human items: authorship of 13/26/47/68/83 (could web-search published bylines if user wants), Phase 0.4 permissions.
- Open questions: fix `byline_verdict` semantics (separate `truncation` from `byline_position` fields) when folding verdicts? — schema question, ask user.

## 2026-12-05 (8) — PHASE 0 COMPLETE (except step 4 permissions)
- Done: User confirmed review-file guesses; asked for web-search byline verification. All 5 unresolved authorships (13/26/47/68/83) verified as Lindsey Wilson on artsandculturetx.com (titles+dates match corpus files); 84/85 user-confirmed via actx `_wilson` filename. **author_confirmed 58/58.** Schema change (user-approved): `article_complete` split into `byline_position` (at_end 37 / in_body 14 / missing 7) + `truncation` (not_truncated 58/58); `byline_verdict` → `byline_position` + `truncation_verdict` (trailing byline line excluded from truncation check). Human verdicts live in `manifest.HUMAN_FORMAT_VERDICTS` / `HUMAN_AUTHOR_CONFIRMED` (provenance in code comment); `build_segments` now applies them too.
- Regenerated: manifest.jsonl (formats: notes 39 / qa 19 — no more verify; zero format_uncertain) and segments.jsonl + byline.db (3479 spans, flags now empty; the 239 previously-unlabeled spans classified by notes rules).
- Verified: 24 tests pass (2 new: truncation verdict, human-verdict override), ruff check+format clean, corpus untouched (116 files).
- State: **Phase 0 acceptance met** — 58/58 pairs, every pair has a format class and a truncation verdict, corpus untouched. Review file marked RESOLVED with resolution log.
- Next: Phase 0 step 4 (permissions — user answer only), then Phase 1 (spaCy en_core_web_sm — ask first).
- Open questions: permissions (step 4); spaCy download OK? Everything still uncommitted — user commits.

## 2026-12-05 (9)
- Done: spaCy `en_core_web_sm` 3.8.0 installed (user-approved; venv-only rule confirmed: global python3 cannot import it). Pinned in pyproject.toml as direct-URL dep so `uv sync` keeps it (added `allow-direct-references` for hatchling); `uv sync` + smoke test (`spacy.load` + POS/dep parse on corpus-style sentence) verified. Lesson recorded in LESSONS.md. Explained Phase 0.4 permissions to user (local research vs distributable products, SPEC §13 #6).
- State: Phase 1 dependency ready. 24 tests pass, ruff clean.
- Next: user answers permissions question (step 4); then plan Phase 1 (plan-then-implement: lexical + syntactic profile, SPEC §11 steps 5-7).
- Open questions: permissions verdict pending; everything uncommitted — user commits.

## 2026-12-05 (10)
- Done: Phase 0 fully closed — permissions sign-off recorded in DECISIONS.md (author's spouse granted explicit permission; local processing cleared). Phase 1 plan written to docs/PLAN.md and approved by user. Committed + pushed at user's explicit request (d918959) — first push at user direction, overriding the standing agent-no-commit default.
- State: clean tree except this entry; ruff clean, 24 tests pass.
- Next: Phase 1 step 1 — `normalize` command (corpus → data/raw/).

## 2026-12-05 (11)
- Done: Phase 1 step 1 — `byline normalize` command. `src/byline/ingest/normalize.py` (byte-level: BOM strip, CRLF/CR→LF, UTF-8 validation; corpus read-only) + `tests/test_normalize.py` (9 tests: cleaning, no-rename, corpus untouched, idempotence, error paths). Ran on real corpus: 116 files → `data/raw/` (filenames preserved), manifest → `data/derived/normalize_manifest.jsonl` (116 rows).
- Verified: corpus has **zero** BOM/CRLF/CR files, so normalized copies are byte-identical (`diff -r corpus/... data/raw` clean); `git status` on corpus empty; 33 tests pass (9 new); ruff check+format clean. `data/raw/.gitkeep` accidentally deleted mid-session, restored (tracked placeholder).
- State: step 1 ticked in PLAN.md. Uncommitted for user review.
- Next: Phase 1 step 2 — `parse` command (spaCy en_core_web_sm → `data/derived/parse/`, one JSONL per doc).
- Open questions: none new; pre-existing uncommitted PROGRESS entry (10) also in tree.

## 2026-12-05 (12)
- Done: Phase 1 step 2 — `byline parse` command. `src/byline/parse/spacy_parse.py` (en_core_web_sm over `data/raw/`; per-doc JSONL: sentence text + tokens with index/lemma/tag/pos/dep) + `src/byline/parse/__init__.py` + `tests/test_spacy_parse.py` (7 tests, real model, module-scoped fixture) + CLI `parse` (`--dry-run` parses first doc only). Ran on real corpus: 116 JSONL → `data/derived/parse/`.
- Fixed during work: spaCy emits a whitespace-only pseudo-sentence for blank input — module now skips sentences with no non-space tokens (test caught it first).
- Verified: 116 JSONL files; 3823 sentences / 144314 tokens total; zero-sentence docs: none; every token has POS+dep (0 missing); pair-01 article spot check shows correct DT/NNP/IN tags + det/nsubj/prep deps; corpus untouched; 40 tests pass; ruff check+format clean.
- State: step 2 ticked. Uncommitted for user review.
- Next: Phase 1 step 3 — `style/lexical.py` (Layer 1 profile: TTR, freq/distribution, verbs/adj, signature n-grams, formality markers, "Metaphor: literal" title detection) + tests on pair 01.
- Open questions: none new.

## 2026-12-05 (13)
- Done: Phase 1 step 3 — Layer 1 lexical profile. `src/byline/style/lexical.py` (TTR, hapaxes ratio, mean token length, top content words, top verb/adj lemmas, signature content n-grams count>=2, formality markers, "Metaphor: literal" title-pattern split; spaCy static stopword list, no model load) + `src/byline/style/store.py` (layer-specific `data/derived/style/{pair}-{side}-{layer}.json`) + CLI `style-profile` (`--pair`, `--dry-run`) + `tests/test_lexical.py` (9 tests incl. real pair-01 acceptance test, skipped if parse data absent).
- Ran `style-profile --pair 01`: article TTR 0.731, gold/silver/holy lexicon on top, title convention `metaphor_colon_literal` ("A Prayer in Gold" | literal part); interview profile also written (no title by design).
- Test-side corrections caught by running: rounding tolerance (module rounds to 4 dp) and "it" is third person, not first (module was right, test wrong).
- Verified: 48 tests pass (9 new); ruff check+format clean; corpus untouched. Figurative-language detection beyond title convention deliberately NOT implemented (needs model; PLAN keeps step deterministic).
- State: step 3 ticked. Uncommitted for user review.
- Next: Phase 1 step 4 — `style/syntactic.py` (Layer 2: POS sequences, sentence length, subordination, active/passive, openings, quote-integration idioms) + tests on pair 01.
- Open questions: none new.

## 2026-12-05 (14)
- Done: Phase 1 step 4 — Layer 2 syntactic profile. `src/byline/style/syntactic.py` (POS bigrams/trigrams, sentence-length dist + buckets, subordination deps relcl/advcl/ccomp/acl/xcomp/csubj, active/passive via auxpass, sentence openings + question share, punctuation counts, quote-integration idiom: quote spans via smart/straight quotes, attribution verbs detected only OUTSIDE quotes with before/after/around pattern labels and subject guess incl. forward-look for inverted "says Shackelford") + `tests/test_syntactic.py` (6 tests incl. real pair-01 acceptance) + CLI `style-profile --layer lexical|syntactic|all` (default all).
- Ran `style-profile --pair 01 --layer syntactic`: article mean 30.2 tokens/sentence, passive_ratio 0.375 (12/32), 8 quoted sentences, patterns {quote_first_attribution: 5, unattributed: 3}, top attribution verb "say" x5, subjects {he, Shackelford} — matches manual reading of the article. Interview profile also written.
- Fixed during work: post-quote segment misclassified as pre when sentence opens with a quote (offset-aware segments); `_find_token` missed "says." (trailing period) — now matches on word forms.
- Verified: 54 tests pass (6 new); ruff check+format clean; corpus untouched (git status clean).
- State: step 4 ticked. Uncommitted for user review (plus earlier steps 1–3 uncommitted).
- Next: Phase 1 step 5 — corpus-wide run (all 58 pairs, both layers; verify 58 article profiles + spot-check 3 pairs).
- Open questions: none new.

## 2026-12-05 (15)
- Done: Phase 1 step 5 — corpus-wide style profiles. `byline style-profile` (all pairs) → 232 profiles in `data/derived/style/` (116 article + 116 interview, both layers). Spot-checked pairs 01/42/85 against manual reading: 01 matched step-4 findings; 85 (casting piece) passive 0.30 confirmed by "is discussed / was directed / was inspired / was based"; 42 (Teatro Dallas) passive 0.025 confirmed (only "was distorted"). Corpus-wide medians: TTR 0.731, passive 0.148, 8 quoted sentences, mean 28.7 tokens/sentence.
- Bug found by spot-check + fixed: pairs 30/84/85 article files have NO title line (lede is first line); segments labeled the lede a title span, so pair 84 got a bogus `metaphor_colon_literal` from a 431-char lede. Fix in `style/lexical.py`: `_title_pattern` rejects >200-char candidates → `no_title` + `suspected_lede: true` (real headlines ≤117 chars here; clean gap). +1 regression test. Segmenter itself untouched (schema change would need regeneration — flagged for later if titles ever matter there).
- Verified: 55 tests pass (1 new); ruff check+format clean; corpus untouched; profiles regenerated corpus-wide with the guard.
- State: step 5 ticked. Uncommitted for user review.
- Next: Phase 1 step 6 — `build-vectors` (hashed POS-ngram + signature-gram bags → numpy matrices + id maps in `data/indices/`).
- Open questions: should segments.jsonl also mark these 3 lede-as-title spans (schema change → regenerate segments + db)? Ask user before doing it.
- Addendum (15): user requested commit+push; committed 2ee29be and pushed to master at their explicit direction (step-5 work + lede guard).

## 2026-12-05 (16)
- Done: Phase 1 step 6 — `build-vectors`. `src/byline/style/vectors.py` (blake2b signed-hashing bags over POS bigrams+trigrams and signature content n-grams; L2-normalized float32; deterministic) + CLI `build-vectors` (`--dry-run`, `--dim`) + `tests/test_vectors.py` (10 tests: synth unit + real-corpus acceptance). Outputs: `data/indices/{pos_ngrams,signature_ngrams}.npy` (116×1024) + JSON row maps (pair_id/side per row).
- Fixed during work: (a) `cosine_nn` initially returned the query's own interview as nearest neighbor — added same-pair exclusion (leakage guard for Phase 5); (b) test wrongly assumed all rows nonzero — pair 30's article has zero signature n-grams, all-zero row is correct cosine behavior (sim 0 with everything).
- Verified: all 58 articles self-similarity = 1 (both channels); NN plausibility: 01 Kimbell gold ↔ 51 Kimbell Maya / 63 Amon Carter (POS 0.91), 42 Teatro Dallas 40 ↔ 60 Latinx theater 0.732 / 28 Teatro Dallas 0.559 (lexical), 34 ↔ 84 0.512 — same-genre neighbors look right. 65 tests pass (10 new); ruff clean; corpus untouched.
- Note: plan's "quote-integration channel" verify wording — the two persisted stores are the SPEC §9.3 pair (POS-ngram + signature-gram); quote-integration vectors not persisted (can add in Phase 4 if needed). Flagged for user.
- State: step 6 ticked. Uncommitted for user review. Also in tree: `.gitignore` addition for models/ + launch/ (user-placed, future phases; uncommitted).
- Next: Phase 1 step 7 — full check + closeout.
- Open questions: none new.
- Addendum (16): user requested commit+push; step-6 work + .gitignore (models/, launch/) committed 08cb86b, pushed to master.

## 2026-12-05 (17) — PHASE 1 COMPLETE
- Done: Phase 1 step 7 closeout. Full check: `uv run ruff check .` clean, `uv run ruff format --check .` clean (63 files), `uv run pytest -q` → 65 passed. PLAN.md step 7 ticked.
- Acceptance verified: all 7 plan steps done; `data/derived/style/` has 232 profiles (116 article-side covering all 58 pairs + 116 interview); `data/indices/` has `pos_ngrams.npy` + `signature_ngrams.npy` (116×1024) + JSON row maps; `data/raw/` 116 normalized files; `git status corpus/` clean (corpus untouched).
- State: working tree clean at closeout (everything committed by user through 3423f1a). No code changes this entry — docs only.
- Next: Phase 2 (per SPEC §11) — LLM-assisted metadata/thought-chain work; will need llama-server model located/started and a plan (plan-then-implement).
- Open questions: none new. Phase 0.4 permissions resolved (DECISIONS.md); quote-integration vector channel deferred to Phase 4 decision point.

## 2026-12-06 (1)
- Done: Spike — shared llama-server for Phase 2. GPU has no headroom for a second server, so Byline will call the harness's own llama-server (127.0.0.1:1234, Qwen4-35B-A3B, parallel 1). `spikes/2026-12-06-shared-llm-server/smoke.py`: ping 0.8s ✅, pair-01 extraction prompt → clean JSON (3 editorial ops, 10.1s) ✅, 5-call batch 3.9s ✅. No collisions/freezes; zero extra VRAM.
- Gotchas: server thinks by default — small max_tokens → empty replies. Thinking-off requires BOTH `enable_thinking:false` + `reasoning_effort:off` per request (one alone → 500). Model name = full GGUF path. One unexplained 15.7s slow call (template-kwargs change → slot cache churn?).
- State: FINDINGS.md + DECISIONS.md entry written (provisional). Spike code is throwaway. Nothing else touched; tests unaffected (65 pass before spike, spike adds no src changes). Uncommitted.
- Next: Phase 2 plan (plan-then-implement): taxonomy trim (step 8) → alignment (step 9) → thought-chain extraction (step 10) using the shared server; decide thinking-on-vs-off on extraction quality.
- Open questions: does per-request thinking-off churn the slot cache in long batches? (test during Phase 2 build)

## 2026-12-06 (2)
- Done: Phase 2 steps 1–3. (1) LLM client `common/llm.py` + `.env` pointing at shared 1234 server, `byline llm-ping` (PONG 0.8s), 12 tests incl. BYLINE_LIVE-gated live test. (2) Holdout selected + approved: pairs 06 28 33 53 59 63 75 81 (seed 20261206, configs/holdout.json, DECISIONS entry). (3) String alignment `align/string_align.py` (5-gram index + SequenceMatcher coverage ladder verbatim≥substring / near≥0.85 / paraphrase≥0.55 / thematic≥0.30; tiers author_documented vs model_inferred); `byline align` wrote 6,696 alignments to data/derived/alignments.jsonl; pair-01 acceptance test reproduces all 13 hand alignments (string method stricter than generous hand labels — ex_015 hand near_verbatim is really 0.54 coverage).
- State: ruff clean, 87 pass + 1 live-skip; corpus untouched.
- Next: step 4 taxonomy pilot (open-label 5 pairs via LLM), then step 5 schema + pair-01 extraction.
- Open questions: 6 QA pairs have zero string overlap — extraction will yield thin chains for them (failures file will catch); ex_019 title-span quirk: pass_002 "By" as paragraph (segmentation nit, harmless).

## 2026-12-06 (3) — HANDOFF / session end
- Done: Steps 1–3 committed and pushed as 39f64cd (11 files, +717/−63) at user request. Docs updated after commit: PLAN steps 2–3 ticked with results, DECISIONS shared-server status → accepted, LESSONS +4 entries (source_section vs side; hand labels generous; zero-overlap QA pairs; pre-existing tracked files).
- State: ruff clean; 87 tests pass + 1 live-skip (`BYLINE_LIVE=1` to run the live one); corpus untouched. Uncommitted: this batch of doc edits. Untracked, intentionally not committed: `spikes/` (throwaway per user), `.env` (git-ignored, points at 127.0.0.1:1234).
- Next (new session): **Phase 2 step 4 — taxonomy pilot**. Read docs/PLAN.md (full Phase 2 plan + risks) then execute step 4: open-label editorial operations on 5 diverse pairs (museum/casting/theater/actx/qa) using `common/llm.py` + `configs/` taxonomy trim → `configs/editorial_taxonomy.json`. Then step 5 (pydantic §4.2 v1.2 schema + `byline extract-chain --pair 01` vs gold hand chain; decide thinking-off vs on), step 6 (corpus run w/ holdout exclusion assert), 7 (calibration sheet), 8 (closeout).
- Environment for new session: shared llama-server must be running at 127.0.0.1:1234 (it serves the harness itself, so it should already be up); verify with `uv run byline llm-ping`. Generated artifacts that must exist for tests: data/derived/{segments.jsonl, manifest.jsonl, alignments.jsonl} (regenerate: `uv run byline segment && uv run byline manifest && uv run byline align`).
- Open questions: (1) thinking-off vs on for extraction quality (step 5 decides); (2) the 6 zero-overlap QA pairs' thin chains; (3) whether to gitignore or delete `spikes/` (user decision, parked); (4) 15.7s latency outlier from spike — watch in step 6 batch.

## 2026-12-06 (4)
- Done: Phase 2 step 4 — taxonomy pilot. Open-labeled editorial operations on 5 diverse pairs (01 museum, 42 theater, 84 actx, 85 actx-casting, 05 qa — all non-holdout) via shared server (thinking off, temp 0.3): 30 labels, ~10s/pair, zero invalid span ids. Merged into `configs/editorial_taxonomy.json` v1.0: 6 SPEC ops kept (theme_extraction widened for metaphor adoption; generalization absorbs detail-elevation; tension_identification extended) + 2 NEW (selective_compression, contextual_framing) + 4 dropped (contradiction_discovery, causal_reconstruction, implication_discovery, counterargument — 0/30 labels; revival rule via step-6 'other' bucket). One-line rationale per change in the config; pilot-label→op mapping covers all 30.
- Verified: 30/30 pilot labels mapped exactly once (no dupes/extras); every op ≥1 exemplar span, all exemplars exist pair-matched in segments.jsonl; exemplar spot-check caught one weak citation (42 fire metaphor: notes say only "That passion spreads" — exemplar note corrected to ex_076 with honest "authored imagery, not verbatim" caveat). ruff check+format clean, 87 pass + 1 live-skip, corpus untouched.
- State: step 4 ticked in PLAN.md; DECISIONS entry added. Pilot code is throwaway in `spikes/2026-12-06-taxonomy-pilot/` (untracked, per standing spikes policy). Uncommitted for user review.
- Next: Phase 2 step 5 — pydantic §4.2 v1.2 schema (`src/byline/editorial/schema.py`) + `byline extract-chain --pair 01` vs the gold hand chain; decide thinking-off vs on.
- Open questions: taxonomy drop list is 5/58-pair evidence — watch step-6 "other" bucket for revival candidates; extraction prompt must use the trimmed taxonomy + allow "other_operation".

## 2026-12-06 (5) — Phase 2 step 5: schema + extract-chain + pair-01 gold comparison
- Done: `src/byline/editorial/schema.py` (pydantic §4.2 v1.2: evidence offsets/source_section/speaker, first-class alignments[], tiered narrative_structure, `other_operation_label` escape; `validate_chain_semantics()` cross-checks taxonomy ops, span ids, §3.5 tiers) + `src/byline/editorial/extract.py` (prompt over first-class spans + full article; model cites span ids only — text/offsets/tiers backfilled deterministically from segments.jsonl; alignments[] auto-populated from alignments.jsonl, thematic excluded; one repair round feeds validation problems back to the model; holdout guard raises HoldoutPairError) + `byline extract-chain` CLI (--pair, --dry-run, --show-prompt, --thinking, --few-shot, upserts data/derived/thought_chains.jsonl).
- Live run: `byline extract-chain --pair 01` zero-shot, thinking-off, 18.9s, no repair round. vs gold hand chain: operation MATCH (theme_extraction); all 6 gold evidence spans ⊆ model's 19 (recall 1.0, precision 0.32 — model over-cites); central_theme semantically equivalent ("materialized acts of faith / prayer in gold"); title_link exact incl. note_source ex_019; narrative structure same skeleton, finer-grained; confidence 0.91 vs 0.95.
- DECISION: **thinking-off** for step 6 corpus extraction. Justification: zero-shot agreement is high without thinking, 19s/pair → ~17min for 50 pairs on the shared server; thinking-on costs ≥2× latency for no measured gain. Fallback stays open per PLAN line 41 if step-6 quality looks pathological.
- Tests: +36 (test_editorial_schema 20, test_extract 16 + live) → 123 pass + 2 skips; ruff check+format clean; BYLINE_LIVE=1 pair-01 live test passes.
- Watch items for step 6/7: (1) over-citation (19 vs 6 gold spans) — calibration sheet should judge evidence parsimony, or tighten prompt if user wants; (2) model labeled all 19 evidence spans speaker=interviewee (plausible for quoted notes, unverified); (3) interpretation tier model_inferred vs gold's author_documented — rubric question for calibration.
- Corpus untouched; nothing committed (user rule). data/derived/thought_chains.jsonl now holds 1 chain (pair 01).
- Postscript: step 5 committed and pushed as d2cec38 at user request (8 files, +1323/−1; spikes/ excluded per spikes policy). PROGRESS/LESSONS edits after the commit remain uncommitted for the next batch.

## 2026-12-06 (6) — Phase 2 step 6: corpus extraction + pair-60 removal
- Done: `run_corpus_extract` resumable batch (`byline extract-chain --all/--force/--failures`: skips holdout/done, per-pair error isolation, summary stats, exit 1 on failures) + 8 mocked tests. Corpus run (thinking off, few-shot exemplar = pair-01 gold chain): 49 chains → `data/derived/thought_chains.jsonl` (+ pair 01 zero-shot kept = 49 total). Ops: narrative_synthesis 26, theme_extraction 13, selective_compression 6, tension_identification/contextual_framing/pattern_recognition 1. obs/interp tiers: 100 author_documented / 247 model_inferred. Mean latency 23.6s, max 63.7s, 7 repair rounds, 0 non_json failures.
- Audit: 49/49 chains re-validate (ThoughtChain + validate_chain_semantics); 0 holdout ids; all 49 non-holdout pairs covered; 984/984 evidence texts match segments.jsonl exactly (an initial "938 mismatches" scare was my audit keying on span_id alone — span ids repeat across pairs). Spot-checks: 42 (Teatro Dallas artist-first survival), 85 (gender-blind casting), 05 (SMU musical-theater arc from fragmented QA) all match manual reading.
- Pair 60: model reproducibly returned `evidence: []` (validation correctly rejects) — root cause is corpus mispairing: `60-interview-circle theatre notes.txt` (Circle Theatre co-production) vs `60-article-a+c_latinx theater.txt` (Teatro Dallas/Cara Mia), zero overlap. User ruled it bad data: both files removed from corpus AND `data/raw/` (no other copy remains); regenerated segments/manifest/align/vectors/style profiles for 57 pairs (alignments unchanged at 6,696 — pair 60 had zero overlaps); deleted stale `extraction_failures.jsonl`; updated 58→57 / 116→114 count assertions in tests/test_{smoke,segments,vectors}.py.
- Verify: ruff check+format clean; 131 pass + 2 skips; `--all --dry-run` shows 57 manifest / 8 holdout / 49 done / 0 pending. Nothing committed (user rule).
- Postscript: step 6 committed and pushed as 2822c1e at user request (10 files, +443/−7; spikes/ excluded per spikes policy).

## 2026-12-06 (7) — Phase 2 steps 7 + 8: calibration sheet + closeout
- Done: `src/byline/editorial/calibration.py` + `byline calibration-sheet` CLI. Selection is deterministic: force pair 01 (gold), then walk (operation × interview_format) strata by ascending size (ties by name), one smallest unselected pair per stratum per pass → 01 02 04 05 09 46 54 64 82 85 (all 6 ops, 4 qa / 6 notes). Sheet renders 116 scored elements (op, theme, evidence-as-one-set-verdict, each obs-N/interp-N, narrative, title) + unscored context (relationships, alignments) + rubric + verdict-tally table. Headers use article titles from segments.jsonl because manifest `interviewee` is a "verify" placeholder on flagged pairs.
- Scoring: `byline calibration-sheet --score <sheet>` parses checked boxes; agreement = (agree + 0.5·partial)/verdicts; per-category breakdown (obs/interp grouped); unchecked = unanswered (reported, exit 0 — fresh sheet scores cleanly); 2+ boxes on one element = gap → stderr + exit 1.
- Findings surfaced in the sheet (data NOT mutated — calibration is the judge): pair 05 cites only 2 unique spans (ex_007 ×7, ex_041 ×17) across 24 citations — renderer collapses duplicates with ×N. Over-citation (pair 01: 19 cited vs 6 gold), speaker=interviewee on all evidence spans, and model_inferred vs author_documented interpretation tiers remain the three rubric questions from step 5, now embedded in the sheet's verdict prompts.
- Verify: ruff check + format clean; **149 pass + 2 skips** (18 new in tests/test_calibration.py); generated sheet renders (spot-checked pairs 01/05/85 incl. lede-as-title case); fresh sheet scores 0 verdicts / 116 unanswered, exit 0; corpus untouched; nothing committed (user rule).
- State: PLAN steps 7–8 ticked. Phase 2 code-complete. Only remaining gate: **user checks boxes in outputs/review-phase2-calibration.md, then `uv run byline calibration-sheet --score outputs/review-phase2-calibration.md`** → measured agreement rate closes the SPEC Phase 2 acceptance / RQ2 gate.
- Next: user review; then Phase 3 per SPEC §11 (after agreement rate lands). Watch: if evidence over-citation scores poorly, tighten the extraction prompt (parsimony instruction) and re-run affected chains rather than hand-editing.

## 2026-12-06 (8) — PHASE 2 COMPLETE (user calibration)
- Done: User scored outputs/review-phase2-calibration.md — all 116 elements answered: 106 agree / 10 partial / 0 disagree → **agreement 96%**. Per-category: op 10/10, theme 10/10, obs 51a/1p, interp 17a/3p, evidence 8a/2p, narrative 8a/2p, title 2a/2p. `byline calibration-sheet --score` exit 0, no gaps.
- State: **Phase 2 acceptance met** (RQ2 gate closed). 49 thought chains stand as-is; partials (evidence parsimony, interp tiers, narrative granularity, 2 titles) are calibration feedback, not defects.
- Next: Phase 3 (narrative templates, SPEC §11) — plan-then-implement required; draft plan citing SPEC §11 steps 12+.
- Open questions: Phase 2 steps 7-8 code still uncommitted (calibration.py, test_calibration.py, cli.py, docs) — user commits. Embedding-based semantic alignment (Phase 4) needs a second llama-server / VRAM decision.

## 2026-12-06 (9) — PHASE 3 STEPS 1-2: schema + deterministic metrics (committed on user request)
- Done: `narrative/schema.py` (NarrativeRecord + validate_record; 11 tests) and `narrative/metrics.py` (deterministic pacing/quote-density/opening/conclusion from segments+parse; 10 tests incl. pair-01 acceptance: 32 sents / 8 paired-quote / mean 30.2 tok; lede-as-title 30/84/85 → no title, lede sentences counted as unmatched not dropped). Full check green (ruff + 170 passed).
- Deviation: user explicitly asked to commit+push (standing rule is user-commits; this was a direct instruction, scoped to steps 1-2 only). Commit 04b738e pushed to master. `spikes/` still untracked — decision pending.
- Next: step 3 — template config via open-label pilot (5 diverse pairs, thinking-off, shared llama-server); needs server up.

## 2026-12-06 (10) — PHASE 3 STEP 3: template config via open-label pilot
- Done: pilot on 5 diverse pairs (01 museum, 42 theater, 84 actx, 05 qa, 46 kimbell-myth) via shared llama-server (thinking off, temp 0.3, ~4-9s/pair; one pair-05 JSON retry). Model offered the 5 SPEC candidates + `no_template` + free snake_case label; **it used no free label**. Result → `configs/narrative_templates.json` v1.0: all 5 SPEC templates + `no_template` (schema auto-adds `other_proposed`), with steps, definition, per-template exemplars (pair-matched span ids), and `pilot_pairs` provenance.
- Pilot mapping: 01/42/84/05 → observation → evidence → interpretation → conclusion (exemplars in all 4); 46 → initial_belief → contradiction → realization → broader_insight. **80% concentration on one template at n=5 — early risk-11.3 signal**, recorded in config `pilot_findings`; the corpus run decides, report must state it.
- Notable: pair-01 pilot label differs from the gold chain's skeleton (anecdote→…→climax→closing is closer to the anecdote candidate) — both stay in play for step 4; noted in config. QA-format pair 05's *article* is a profile, not a question-structure — question-template still has 0 pilot pairs.
- Verified (scripted): every pilot label maps exactly once; config `pilot_pairs` matches actual output; all exemplars exist pair-matched (keyed on (pair_id, span_id)) and pass human read; steps ↔ name consistency; `load_template_names()` returns all 7 valid names; `no_template` present. ruff check+format clean, 170 pass + 2 skips, corpus untouched.
- State: PLAN step 3 ticked; pilot code throwaway in `spikes/2026-12-06-narrative-template-pilot/` (untracked, spikes policy). Nothing committed (user rule).
- Next: step 4 — `narrative/analyze.py` + `byline narrative --pair 01` (roles + template + qualitative attrs; normalize arrow forms per LESSONS). Watch: over-long evidence blocks aren't a concern here (roles are per-paragraph), but step 4 prompt must present config template names verbatim to avoid the arrow-drift lesson again.

## 2026-12-06 (11) — PHASE 3 STEP 4: narrative/analyze.py + byline narrative --pair 01
- Done: `src/byline/narrative/analyze.py` (build_prompt / postprocess / analyze_narrative / upsert_record) + `byline narrative --pair` CLI (--dry-run, --show-prompt, --thinking, --max-tokens; --all deferred to step 5). Model gets article paragraphs (pass ids) + deterministic metrics block (tokens/quote/sentence counts per paragraph, opening/conclusion classifications) + template names verbatim from configs/narrative_templates.json; returns template + one role per paragraph + theme_intro_span/resolution/emphasis. Pipeline attaches deterministic metrics (never model stats), backfills title/lede flag, normalizes arrow drift, validates via schema.validate_record; one repair round; HoldoutPairError guard reused from editorial.extract.
- Live pair 01: template=observation → evidence → interpretation → conclusion (== gold chain's `narrative_structure.template`), resolution=resolved, 15 paragraphs, theme_intro=pass_008, opening=statement/conclusion=statement_close, 4.3s, no repair. Roles track the gold mapping (observation pass_003; evidence pass_006/007/011-013; interpretation pass_008/010/014-015; conclusion pass_017). NOTE: PLAN's "anecdote/title → … → climax → closing" sketch described the gold's free-text mapping, not its template name — plan text corrected.
- Tests: `tests/test_narrative_analyze.py` (19 mocked + 1 live-gated): prompt lists templates verbatim & excludes title/byline; arrow-drift folded; unknown template/span rejected; every paragraph must get exactly one role; opening+conclusion required; repair round; holdout refusal; upsert replaces per pair; roundtrip validates.
- Verified: ruff check+format clean; **189 passed + 3 skipped** (live test excluded from default run); BYLINE_LIVE=1 live test passed; pair-01 record written to data/derived/narrative/narrative.jsonl (derived, regenerable); corpus untouched; nothing committed.
- Next: step 5 — `byline narrative --all` resumable corpus run over 49 non-holdout pairs + failures file; watch the risk-11.3 distribution question the pilot flagged (80% obs-template at n=5).

## 2026-12-06 (12) — PHASE 3 STEP 5: corpus narrative run
- Done: `run_corpus_narrative` in `narrative/analyze.py` (resumable via `load_done_pairs`, per-pair error isolation with failures file, final holdout audit raising on contamination — same shape as `run_corpus_extract`) + `byline narrative --all/--force/--dry-run` (`--dry-run` prints manifest/holdout/done/pending) + 8 mocked tests in `tests/test_narrative_analyze.py` (stubbed analyze_narrative: coverage, resume, force, failure kinds, unexpected-exception survival, holdout contamination raises).
- Run (thinking off, shared server): preflight `manifest=57 holdout=8 done=1 pending=48` → **48 analyzed, 0 failures, 0 repair rounds**, mean latency 3.8s / max 5.6s (much faster than Phase 2 extraction's 23.6s — article-only prompts are smaller).
- Audit: 49/49 records re-validate (`NarrativeRecord` + `validate_record`), 0 holdout ids, 49/49 non-holdout pairs covered, 0 paragraph roles citing non-article-side spans, theme_intro spans exist. GOTCHA hit once: my first audit passed ALL article-side spans (incl. title/byline) as the required-role set → 48 false failures; the pipeline's contract is `article_paragraph_spans` (paragraphs only) — always audit with the same span-set function the validator uses.
- Distributions (input to step 6 report): templates observation 24 / anecdote 18 / question 5 / problem 2 → **dominant 49%, under the 60% risk-11.3 threshold**; `no_template` and `other_proposed` never chosen; the config's `initial_belief → contradiction → realization → broader_insight` template got 0 corpus picks and pair 46 drifted from its pilot label (initial_belief → anecdote) — the pilot's 5-pair labels are noisy, step-6 report should say so. Openings: statement 46 / question 3; conclusions: statement_close 37 / quoted_close 12; resolution: resolved 43 / ambiguous 3 / mixed 2; tiers: 633 roles + 49 templates all model_inferred (by design).
- Spot-checks vs manual reading: 43 ("Acting in Texas" interview-profile → question template ✓), 45 (TITAS flexibility piece → problem template ✓; its quote-final close scored statement_close — borderline, feedback for report), 41 (Denise Lee play → anecdote arc ✓). Also noticed: the "By" byline-attribution span is segmented as a paragraph and gets a role (harmless; same family as the ex_019 "By" nit).
- Verified: ruff check+format clean; **197 passed + 2 skipped** (8 new); corpus + data/raw untouched (git clean, 114 files).
- State: PLAN step 5 ticked. Nothing committed (user rule). `data/derived/narrative/narrative.jsonl` = 49 records; `data/derived/narrative_failures.jsonl` empty (this run).
- Next: step 6 — `byline narrative-report` → `outputs/narrative-template-report.md` (distribution, opening/conclusion breakdown, pacing medians, 11.3 verdict, RQ4 notes, holdout absence stated).
- Open questions: none new. For the report: decide how to present the 0-pick initial_belief template (keep in config, report as unobserved?) and whether the "By" paragraph-span quirk warrants a segments schema change (would need regeneration — ask user first).

## 2026-12-06 (13) — PHASE 3 STEP 6: narrative-report
- Done: `src/byline/narrative/report.py` (strict `load_records` — any bad/dup/schema-invalid row raises, no partial renders; `audit_records` — holdout contamination and missing coverage raise; `render_report` deterministic, no LLM) + `byline narrative-report` CLI (--threshold, default 0.6) + `tests/test_narrative_report.py` (12 tests: audits, threshold both sides, drift, unused templates, loader failures, percent-format regression).
- Report generated → `outputs/narrative-template-report.md`: 49/49 non-holdout pairs accounted for (appendix has 49 rows); holdout exclusion stated with ids (06/28/33/53/59/63/75/81); template distribution observation 24 (49.0%) / anecdote 18 (36.7%) / question 5 / problem 2 → **risk 11.3 NOT triggered** (< 60% threshold, verdict stated explicitly + caveat that the plurality still warrants Phase 4 diverse retrieval); initial_belief/no_template/other_proposed never chosen; openings statement 46 / question 3; conclusions statement_close 37 / quoted_close 12; resolution resolved 44 / ambiguous 3 / mixed 2; pacing medians 12 ¶s, 27.5 tok/sentence, 0.23 quote ratio, 69 tok/¶; lede-as-title 30/84/85 flagged; RQ4 notes with model_inferred-only provenance caveat.
- NEW finding vs step-5 notes: pilot drift affects **pairs 42 AND 46** (42: observation→anecdote; 46: initial_belief→anecdote) — the report computes drift from config `pilot_pairs` provenance, not memory; PROGRESS (12) had only recorded 46.
- Bug caught: dominant-template verdict rendered "0.5%" instead of "49.0%" (percent-of vs fraction formatting) — fixed + two regression assertions.
- Verified: ruff check + format clean; **209 passed + 2 skipped** (12 new); report re-rendered after fix; corpus untouched (git status: only cli.py modified; report.py/tests/docs new-or-edited); nothing committed (user rule).
- State: PLAN step 6 ticked. Only step 7 (full check + closeout) remains — full check already run green as part of this step.
- Next: step 7 closeout — re-run full check, tick PLAN, confirm "Done when" criteria; then user reviews `outputs/narrative-template-report.md` and commits.
- Open questions: none new. Carried: whether the "By" paragraph-role quirk warrants a segments change (needs regeneration — ask user first); untracked `spikes/` decision.

## 2026-12-06 (14) — PHASE 3 COMPLETE (step 7 closeout)
- Full check: ruff check + `ruff format --check` clean; **209 passed + 2 skipped** (live-LLM tests excluded by default).
- Fresh closeout audit (from-scratch script, not step-6 memory): 49 records = exactly the 49 non-holdout manifest pairs; 0 holdout ids; all 49 re-validate via `validate_record` against paragraph-only span sets + template config; failures file 0 entries; report (13.9 KB) states the risk-11.3 verdict (not triggered, 49.0% < 60%); corpus untouched (114 files, git clean).
- Note: the audit's own summary line printed "verdict stated: False" — it tested for uppercase "TRIGGERED" which only appears in the warning branch; the actual verdict "**Not triggered.**" IS present (the problems list was empty). Cosmetic bug in the throwaway audit script, not in the report.
- State: PLAN Phase 3 fully ticked (steps 1–7). SPEC §11 Phase 3 acceptance met: per-article narrative records + template-distribution report with the 11.3 verdict.
- Committed + pushed at user instruction: step 6 (22dd2d9) + this closeout. `spikes/` still untracked (policy pending).
- Next: Phase 4 — hybrid retrieval (SPEC §11 steps 14–15). Watch: needs the second llama-server / embedding decision (VRAM) flagged since Phase 2; vector-independent test (reliquaries ↔ dance company) is the acceptance anchor.
- Open questions carried: "By" paragraph-role quirk → segments change needs regeneration (ask user first); untracked `spikes/`.

## 2026-12-06 (15) — PHASE 4 STEP 1: embedding client (EmbeddingGemma-2 on 8081)
- Done: `src/byline/common/embed.py` (batched `embed_texts` over the user's second llama-server — `launch/embedding.sh`, EmbeddingGemma-2 UD-Q4_K_XL, 768-d; `EmbedConfigError` when EMBED_MODEL unset; `EmbedServerError` mapping connection-refused → "start launch/embedding.sh" and HTTP 501 → "start with --embeddings"; re-sorts reply by index, raises on count mismatch instead of mis-ordering) + `byline embed-ping` CLI (dim 768 in 0.2s) + 9 tests (`tests/test_embed.py`, 8 mocked + 1 BYLINE_LIVE-gated).
- `.env` now sets EMBED_BASE_URL/EMBED_MODEL/EMBED_DIM (local, git-ignored; `.env.example` already had the Phase-4 block).
- Live verification: same-topic (01 article↔01 interview) cosine 0.833 vs unrelated (01↔42) 0.647 — semantic channel premise holds. `query: ` prefix moved cosines ≤0.008 (noise) → decision: **no task prefixes, symmetric embedding**; sidecar in step 2 must record this. Chat server 1234 answered PONG after 8081 traffic (no VRAM contention issue at 176 MB).
- Verified: ruff check + format clean; **217 passed + 3 skipped**; BYLINE_LIVE=1 live embed test passes. Corpus untouched.
- State: PLAN step 1 ticked. Nothing committed (user rule); user to decide commit/push after step review.
- Next: step 2 — paragraph-level embed job with disk cache → `semantic_embeddings.npy` (114 side vectors) + JSON row map.
- Postscript: step 1 committed and pushed as 5ea918a at user request (5 files; spikes/ excluded per spikes policy). This PROGRESS postscript stays uncommitted for the next batch.

## 2026-12-06 (16) — PHASE 4 STEP 2: semantic vectors (paragraph embeddings → 114 side vectors)
- Done: `src/byline/store/vectors.py` (`load_side_paragraphs` — article `paragraph` + interview `FIRST_CLASS_SECTIONS` = 3142 spans; per-span disk cache in `data/indices/embed_cache/`; `collect_vectors` (cache-aware, `only_sides` support, client=None = dry-run path); `aggregate_sides` — mean of paragraph vectors then L2-normalize; `save_semantic_store`) + `byline embed` CLI (--side article|interview|all, --dry-run, --batch-size; cross-checks row order against the pos_ngrams sidecar). 15 tests (14 mocked + 1 BYLINE_LIVE-gated).
- Cache-key deviation (deliberate): plan said "keyed by span-id hash"; implementation hashes (pair_id, span_id, **text**) so a regenerated segment with edited text re-embeds automatically instead of silently serving stale vectors. Orphan cache entries are harmless.
- Server blocker + fix: first run died with HTTP 500 "input (539 tokens) too large ... physical batch size (current batch size: 512)" — 18 paragraphs exceed 512 tokens, longest (pair 51 ex_030) ~2400 tok. Fixed `launch/embedding.sh` (git-ignored, owner-managed): `--ctx-size 4096 --batch-size 4096 --ubatch-size 4096`; the decisive flag was **ubatch-size** — "physical batch" = micro-batch, and a single over-length sequence can't be chunked for embeddings. User restarted the server twice.
- Run: 3142 paragraphs embedded in 30s (197 batched requests) → `data/indices/semantic_embeddings.npy` (114×768 float32) + `semantic_embeddings.json` (row map with n_paragraphs, model, "task_prefixes: none — symmetric" per step-1 decision, section scope, cache dir).
- Verified: re-run is a cache no-op (dry-run 0 misses; real re-run 0.7s, no server calls); L2 norms min=max=1.000000; row order + pairs match pos_ngrams sidecar (114 rows, 57 pairs × 2); pair-01 spot-check art↔int 0.950 > unrelated 01↔42-int 0.877 / 01↔02-int 0.815 (floors higher than step-1 single-text values — paragraph averaging denoises); top neighbor of 01 article = 01 interview, then 46 int (0.929), 13 article (0.910); **01 art↔51 art 0.893** — the Kimbell cross-topic transfer anchor ranks high, good sign for step 6. Chat server 1234 healthy after (PONG, 0.7s).
- ruff check + format clean; **231 passed + 4 skipped**; BYLINE_LIVE=1 semantic test passes; corpus untouched (114 files); nothing committed (user rule).
- State: PLAN step 2 ticked. Nothing committed.
- Next: step 3 — cognitive + narrative channel vectors from thought_chains.jsonl + narrative.jsonl (hashed bags, 49 rows each).
- Open questions: none new. Carried: "By" paragraph-role quirk (segments change needs regeneration — ask first); untracked `spikes/`.
