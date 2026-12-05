# Anti-patterns (things not to do in this repo)
<!-- One line each, with the reason. Added when the agent repeats a mistake. Pruned by evolve-kit. -->

- Never edit files in `arts-and-culture-feature-pairs/` — it's the raw, read-only corpus; fixes go through normalization into `data/raw/` (SPEC §8).
- Never hand-edit anything under `data/derived/` or `data/indices/` — they are regenerated artifacts; fix the pipeline that produces them.
- Never extract thought-chains from held-out eval pairs — it invalidates the Phase 5 ablation results (SPEC §11 Phase 5).
- Never add a dependency outside the approved SPEC §9.7 list without asking — the stack decision is closed (torch/FAISS/Ollama explicitly excluded, §9.8).