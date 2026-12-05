# Lessons (project gotchas)
<!-- Short, specific, actionable. Each line should prevent a repeat mistake. -->

- System Python is 3.14 but SPEC pins 3.12 — always let uv manage the interpreter (`uv python pin 3.12`); never assume `python3` is the project interpreter.
- Byline detection in corpus articles is messy (case variants, `—`/`--` prefixes, some missing; only ~37/58 article files contain "LINDSEY WILSON" verbatim) — treat byline/authorship as a detection task, not a grep.
- `llama-server` is a local build at `~/Applications/projects/llama.cpp/build/bin/`, not on PATH — models must be started manually before any LLM-backed run.