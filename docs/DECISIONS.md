# Decision log (newest first)
<!-- Format: ADR-lite. Agents: check here before proposing an alternative to an existing choice. -->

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
