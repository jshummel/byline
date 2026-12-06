"""Phase 1 — style profile store: data/derived/style/*.json (SPEC §8/§10).

Layer-specific files: ``{pair_id}-{side}-{layer}.json`` so layers can be
regenerated independently (lexical now, syntactic next). Derived data —
regenerate, never hand-edit.
"""

from __future__ import annotations

import json
from pathlib import Path


def profile_path(style_dir: Path, profile: dict) -> Path:
    return style_dir / f"{profile['pair_id']}-{profile['side']}-{profile['layer']}.json"


def write_profile(profile: dict, style_dir: Path) -> Path:
    path = profile_path(style_dir, profile)
    style_dir.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return path
