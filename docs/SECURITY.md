# Security notes

<!-- Filled in by the bootstrap-project skill from repo evidence; refined by evolve-kit. -->

- **Secrets:** none exist yet. Planned: `.env` (git-ignored) holding `LLAMA_BASE_URL`, `LLAMA_MODEL`, `EMBED_BASE_URL`, `EMBED_MODEL`, `EMBED_DIM`; commit only `.env.example`. Never log env values or request bodies containing corpus text beyond what's needed.
- **Corpus is third-party copyrighted material** (published articles + interviews, SPEC §13 risk #6). Boundaries:
  - Never publish, commit to a remote, or distribute corpus text or generated style-imitation products without the Phase 0.4 permissions check.
  - Local-only processing; do not upload corpus content to external/hosted APIs.
- **Trust boundaries:** corpus files are untrusted input for parsing (encoding quirks, stray characters, heavy typos) — normalize defensively, never `eval`/execute content from them. LLM-extracted claims are `model_inferred`/`hypothesis` until tiered; never present them as author-stated fact.
- **Files never to modify:** `arts-and-culture-feature-pairs/**` (raw corpus). Treat `data/raw/` and `data/derived/`/`data/indices/` as generated (do not hand-edit).