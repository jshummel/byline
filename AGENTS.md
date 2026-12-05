# AGENTS.md

<!-- Loaded by Pi on every turn. Target: under ~100 lines once configured.
     Procedures live in .pi/skills, facts in docs/. This file is maintained by the agent. -->

Kit status: CONFIGURED (2026-12-05, via bootstrap-project; no code exists yet)

## Project
Byline: local-first LLM/RAG research system that models a single author's
(Lindsey Wilson, DFW arts & culture) editorial reasoning from 58 interview→article
pairs in `arts-and-culture-feature-pairs/`. Python 3.12 + uv; local LLM via
OpenAI-compatible `llama-server`. The authoritative design is `SPEC.md` (v1.1,
stack approved 2026-12-05) — read the relevant section before building.
**The repo currently contains only the spec and the corpus; no code exists yet.**

## Commands (verified by running them; mark unverified ones)
- Install:     not yet — repo has no `pyproject.toml`; when scaffolded: `uv venv .venv && uv add -r SPEC.md §9.7 deps`
- Run/dev:     `uv run byline ...` (CLI defined in SPEC §9.1; does not exist yet)
- Test all:    `uv run pytest` (unverified — pytest not installed)
- Test one:    `uv run pytest tests/<file>.py::<name>` (unverified)
- Lint/format: `uv run ruff check .` / `uv run ruff format .` (unverified)
- Typecheck:   n/a for now (none in approved stack; ask before adding mypy)
- Full check:  ruff check + pytest (must pass before "done"; both currently N/A)
- Corpus facts: `ls arts-and-culture-feature-pairs | wc -l` → 116 files = 58 pairs (verified 2026-12-05)

## Layout
- `corpus/arts-and-culture-feature-pairs/` — RAW corpus, **read-only, never mutate**, git-ignored (58 interview/article pairs; `NN-interview-*` ↔ `NN-article-*`)
- `SPEC.md` — the design doc: phases (§11), stack (§9), schema (§4.2), risks (§13)
- `corpus/`, `data/{raw,derived,indices}/`, `src/byline/`, `prompts/`, `configs/`,
  `experiments/`, `evals/`, `outputs/` — planned layout (SPEC §10); **not created yet**
- `docs/` — ARCHITECTURE (map), CONVENTIONS, TESTING, SECURITY, PLAN/PROGRESS/DECISIONS/LESSONS/ANTI_PATTERNS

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