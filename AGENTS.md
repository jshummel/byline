# AGENTS.md

<!-- Loaded by Pi on every turn. Target: under ~100 lines once configured.
     Procedures live in .pi/skills, facts in docs/. This file is maintained by the agent. -->

Kit status: CONFIGURED; Phases 0–6 complete (2026-12-06); docs refreshed to match built system

## Project
Byline: local-first LLM/RAG research system that models a single author's
(Lindsey Wilson, DFW arts & culture) editorial reasoning from 57 interview→article
pairs in `arts-and-culture-feature-pairs/`. Python 3.12 + uv; local LLM via
OpenAI-compatible `llama-server`. The authoritative design is `SPEC.md` (v1.1,
stack approved 2026-12-05) — read the relevant section before building.
The system is built: ~50 modules under `src/byline/`, 20 CLI commands, 399 tests. Map:
`docs/ARCHITECTURE.md`; full retrospective: `docs/RESEARCH_BRIEF.md`.

## Commands (verified by running them; mark unverified ones)
- Install:     `uv sync` (needs network for the pinned en_core_web_sm wheel)
- Run:         `.venv/bin/byline ...` — Typer CLI; `byline --help` lists 20 commands
- Test all:    `.venv/bin/pytest` → 399 passed / 6 skipped (live tests gated by `BYLINE_LIVE=1`)
- Test one:    `.venv/bin/pytest tests/<file>.py::<name>`
- Lint/format: `.venv/bin/ruff check .` / `.venv/bin/ruff format .` (both clean at Phase 6)
- Typecheck:   n/a (none in approved stack; ask before adding mypy)
- Full check:  ruff check + pytest (must pass before "done")
- Corpus facts: 57 pairs / 114 files (pair 60 removed as bad data, 2026-12-06); holdout 06 28 33 53 59 63 75 81
- Services:    chat llama-server (:8080 default, or shared harness :1234 via `.env`); embeddings :8081 (`launch/embedding.sh`)

## Layout
- `corpus/arts-and-culture-feature-pairs/` — RAW corpus, **read-only, never mutate**, git-ignored (57 pairs; `NN-interview-*` ↔ `NN-article-*`)
- `SPEC.md` — the design doc: phases (§11), stack (§9), schema (§4.2), risks (§13)
- `src/byline/` — the code (see `docs/ARCHITECTURE.md` for module map); `tests/` — pytest
- `data/{raw,derived,indices}/`, `outputs/` — pipeline artifacts, git-ignored, regenerate don't edit
- `configs/` (taxonomy, templates, retrieval weights, holdout) and `prompts/` (base + A–D conditions) — versioned
- `docs/` — ARCHITECTURE (map), CONVENTIONS, TESTING, SECURITY, PLAN/PROGRESS/DECISIONS/LESSONS/ANTI_PATTERNS/RESEARCH_BRIEF

## Working rules
1. Read before writing. `SPEC.md` is the source of truth; check docs/DECISIONS.md before proposing alternatives to approved choices.
2. Non-trivial change (>2 files or behavior change) -> `plan-then-implement`; plans should cite the SPEC phase they serve.
3. Bug -> `investigate-bug`: reproduce first (name the pair id, e.g. pair 01), then fix.
4. Smallest change that solves the problem. No drive-by refactors or formatting churn.
5. Run the full check before claiming completion. Report real output, never a guess.
6. Never claim something works unless you ran it. If you could not run it, say so.
7. If requirements are ambiguous, ask one concise question rather than guess.
8. Do not add dependencies without asking — the stack list (SPEC §9.7) is approved and closed; torch/FAISS/Ollama are explicitly excluded (§9.8).
9. **Never commit or push.** The user is the final authority: they review completed, tested work and commit/push themselves (rule set 2026-12-05).

## Boundaries
- **Never modify `arts-and-culture-feature-pairs/`** (raw corpus). Normalization goes to `data/raw/`, derivation to `data/derived/` (SPEC §8 load-bearing principle).
- Never extract thought-chains from held-out eval pairs (SPEC §11 Phase 5 rule).
- Keep model access behind the OpenAI-compatible HTTP API (`llama-server`); no in-venv inference libraries, no Ollama (§9.2).
- Ask first: new dependencies, schema changes to the thought-chain format (§4.2), deleting corpus-derived data, anything that publishes corpus text (copyright, SPEC §13 #6).
- Never commit or push — the user does it (see working rule 9).
- Do not edit: generated files under `data/derived/` and `data/indices/` (regenerate them).

## Memory protocol
- `docs/PLAN.md` current plan | `docs/PROGRESS.md` append-only log | `docs/DECISIONS.md` why we chose X | `docs/LESSONS.md` gotchas | `docs/ANTI_PATTERNS.md` things not to do here
- Session start: read PROGRESS.md and LESSONS.md. After a milestone or at session end: append to PROGRESS.md (`/handoff`).
- When corrected by the user, or when something surprises you, add a one-line lesson to LESSONS.md.

## Skills (`/skill:<name>`; also auto-loaded by description)
bootstrap-project, evolve-kit, new-skill, plan-then-implement, investigate-bug, write-tests, refactor-safely, code-review, spike