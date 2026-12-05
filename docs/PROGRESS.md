# Progress log (append-only, newest at bottom)

## 2026-12-05
- Done: Ran bootstrap-project. Kit filled in (AGENTS.md CONFIGURED; docs/ARCHITECTURE, CONVENTIONS, TESTING, SECURITY, DECISIONS). Verified: 116 corpus files = 58 pairs (each prefix exactly twice); uv 0.10.9 and a local llama-server build exist; no code/pyproject/git/CI exist yet.
- State: Spec-only repo (SPEC.md v1.1, build-ready). No scaffold, no dependencies installed, not a git repo.
- Next: Decide on `git init` + scaffold (pyproject/uv, SPEC §9–10), or run the SPEC §16 hand experiment on pair 01 first.
- Open questions: git init? Python 3.12 pin via uv (system python is 3.14)? Confirm actx authorship; locate/start llama-server models.
