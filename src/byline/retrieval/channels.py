"""Phase 4 — deterministic cognitive + narrative channel vectors (SPEC §9.3, §6.2).

Model-free retrieval substrate over the Phase 2/3 artifacts, same hashing
idiom as ``style/vectors.py`` (blake2b signed hashing trick, L2-normalized
float32 ``.npy`` + JSON row-map sidecar):

- **cognitive** — hashed bag over each thought chain's editorial operation
  label (plus ``other_operation_label`` when present) and the arrow-separated
  steps of its ``narrative_structure.template`` free text (normalized per
  LESSONS: split on "->" / "→", strip, lowercase).
- **narrative** — hashed bag over each narrative record's template name,
  opening strategy, conclusion type, resolution, plus a paragraph-role
  histogram (role counts — a superset of the plan's "template name +
  opening/conclusion/resolution", added for discrimination at n=49).

Rows are 49 (one per non-holdout pair) and pair-level: a chain/record
describes the interview→article move, so there is no side dimension. The
sidecar records ``row_kind: "pair"`` so ``retrieval/store.py`` (step 4) can
join these 49-row pair channels against the 114-row side channels.

Holdout guard: builds raise on any pair listed in ``configs/holdout.json``
(same hard rule as Phase 2 extraction).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from byline.editorial.extract import HoldoutPairError, load_holdout_pairs
from byline.style.vectors import DEFAULT_DIM, _bag

COGNITIVE_CHANNEL = "cognitive_features"
NARRATIVE_CHANNEL = "narrative_features"

_WS = re.compile(r"\s+")


def normalize_steps(template: str | None) -> list[str]:
    """Arrow-separated template text -> normalized step list.

    Handles both arrow drifts observed in the corpus ("->" 36 chains, "→" 13);
    steps are stripped, lowercased, whitespace-collapsed; empties dropped.
    """
    if not template:
        return []
    parts = template.replace("→", "->").split("->")
    out = []
    for p in parts:
        s = _WS.sub(" ", p.strip()).lower()
        if s:
            out.append(s)
    return out


def cognitive_features(chain: dict) -> list[tuple[str, float]]:
    """Hashed-bag features for one thought chain: operation + template steps."""
    feats: list[tuple[str, float]] = [("op:" + chain["operation"], 1.0)]
    other = chain.get("other_operation_label")
    if chain.get("operation") == "other_operation" and other:
        feats.append(("op_label:" + _WS.sub(" ", other.strip()).lower(), 1.0))
    steps = normalize_steps((chain.get("narrative_structure") or {}).get("template"))
    for step, count in Counter(steps).items():
        feats.append((f"step:{step}", float(count)))
    return feats


def narrative_features(record: dict) -> list[tuple[str, float]]:
    """Hashed-bag features for one narrative record.

    Template name (arrow-normalized), opening strategy, conclusion type,
    resolution, plus one weighted feature per paragraph role.
    """
    feats: list[tuple[str, float]] = [
        ("tpl:" + " -> ".join(normalize_steps(record["template"]["name"])), 1.0),
        ("opening:" + record["opening_strategy"], 1.0),
        ("conclusion:" + record["conclusion_type"], 1.0),
        ("resolution:" + record["resolution"], 1.0),
    ]
    roles = Counter(pr["role"] for pr in record.get("paragraph_roles") or [])
    for role, count in roles.items():
        feats.append((f"role:{role}", float(count)))
    return feats


def load_jsonl(path: Path) -> list[dict]:
    """JSONL rows as dicts, in file order."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _guard_holdout(pair_ids: list[str], holdout: set[str], source: str) -> None:
    leaked = sorted(set(pair_ids) & holdout)
    if leaked:
        raise HoldoutPairError(
            f"{source} contains holdout pairs {leaked} — cognitive/narrative "
            "vectors must not consume holdout data before Phase 5"
        )


def save_channel(
    matrix: np.ndarray,
    pair_ids: list[str],
    channel: str,
    indices_dir: Path,
    dim: int,
    source: str,
) -> tuple[Path, Path]:
    """Write {channel}.npy + .json with a pair-level row map."""
    indices_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"pair_id": pid} for pid in pair_ids]
    npy = indices_dir / f"{channel}.npy"
    np.save(npy, matrix)
    meta = indices_dir / f"{channel}.json"
    with meta.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "channel": channel,
                "dim": dim,
                "dtype": "float32",
                "normalized": "l2",
                "hash": "blake2b signed hashing trick, deterministic",
                "row_kind": "pair",
                "source": source,
                "rows": rows,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
        f.write("\n")
    return npy, meta


def build_channel(
    source_rows: list[dict],
    feature_fn: Callable[[dict], list[tuple[str, float]]],
    channel: str,
    pair_of: Callable[[dict], str],
    indices_dir: Path,
    dim: int = DEFAULT_DIM,
    holdout_path: Path | None = Path("configs/holdout.json"),
    source_label: str = "",
) -> dict:
    """Build one pair-level channel; sorted by pair id, holdout-guarded."""
    holdout = load_holdout_pairs(holdout_path) if holdout_path is not None else set()
    rows = sorted(source_rows, key=pair_of)
    pair_ids = [pair_of(r) for r in rows]
    _guard_holdout(pair_ids, holdout, source_label or channel)
    matrix = np.vstack([_bag(feature_fn(r), dim) for r in rows]).astype(np.float32)
    npy, meta = save_channel(matrix, pair_ids, channel, indices_dir, dim, source_label)
    return {
        "channel": channel,
        "npy": str(npy),
        "meta": str(meta),
        "n_rows": matrix.shape[0],
        "dim": dim,
        "pair_ids": pair_ids,
    }


def build_cognitive(
    chains_path: Path,
    indices_dir: Path,
    dim: int = DEFAULT_DIM,
    holdout_path: Path | None = Path("configs/holdout.json"),
) -> dict:
    chains = load_jsonl(chains_path)
    return build_channel(
        chains,
        cognitive_features,
        COGNITIVE_CHANNEL,
        lambda c: c["pair_id"],
        indices_dir,
        dim,
        holdout_path,
        str(chains_path),
    )


def build_narrative(
    records_path: Path,
    indices_dir: Path,
    dim: int = DEFAULT_DIM,
    holdout_path: Path | None = Path("configs/holdout.json"),
) -> dict:
    records = load_jsonl(records_path)
    return build_channel(
        records,
        narrative_features,
        NARRATIVE_CHANNEL,
        lambda r: r["pair_id"],
        indices_dir,
        dim,
        holdout_path,
        str(records_path),
    )


def build_all(
    chains_path: Path,
    records_path: Path,
    indices_dir: Path,
    dim: int = DEFAULT_DIM,
    holdout_path: Path | None = Path("configs/holdout.json"),
) -> dict:
    """Both channels; raises if the two pair sets differ (same source phase)."""
    cog = build_cognitive(chains_path, indices_dir, dim, holdout_path)
    nar = build_narrative(records_path, indices_dir, dim, holdout_path)
    if cog["pair_ids"] != nar["pair_ids"]:
        raise ValueError(
            "cognitive/narrative pair sets differ — chains and narrative records "
            "must cover the same non-holdout pairs"
        )
    return {cog["channel"]: cog, nar["channel"]: nar}
