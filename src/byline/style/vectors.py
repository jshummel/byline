"""Phase 1 — deterministic structural vectors (SPEC §9.3/§9.5, §6.3).

Model-free retrieval substrate: hashed n-gram bags over
- POS sequences (syntactic channel): pos_bigrams + pos_trigrams from the
  syntactic profile, hashed into a fixed-width signed bag;
- signature content n-grams (lexical channel): signature_ngrams from the
  lexical profile.

Outputs are cosine-ready: rows L2-normalized, float32, saved as ``.npy``
with a JSON sidecar holding the row order (pair_id, side), dim, and channel
metadata. Brute-force cosine in-process is the approved retrieval path for
this corpus size (SPEC §9.5 — no FAISS).

Hashing is deterministic across runs/processes (blake2b, never ``hash()``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

DEFAULT_DIM = 1024


def _bucket(text: str, dim: int) -> tuple[int, float]:
    """Deterministic signed hash of a feature string -> (bucket, sign)."""
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    bucket = value % dim
    sign = 1.0 if (value >> 63) & 1 == 0 else -1.0
    return bucket, sign


def _bag(features: list[tuple[str, float]], dim: int) -> np.ndarray:
    """Signed hashed count bag over (feature, weight) pairs, L2-normalized."""
    vec = np.zeros(dim, dtype=np.float32)
    for text, weight in features:
        bucket, sign = _bucket(text, dim)
        vec[bucket] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def syntactic_features(profile: dict) -> list[tuple[str, float]]:
    """POS n-gram features from a syntactic profile: channel-prefixed texts."""
    feats = [("2g:" + bg["text"], float(bg["count"])) for bg in profile["pos_bigrams"]]
    feats += [("3g:" + tg["text"], float(tg["count"])) for tg in profile["pos_trigrams"]]
    return feats


def lexical_features(profile: dict) -> list[tuple[str, float]]:
    """Signature n-gram features from a lexical profile."""
    return [(f"sig{n['n']}:{n['text']}", float(n["count"])) for n in profile["signature_ngrams"]]


def load_profiles(style_dir: Path) -> list[dict]:
    """All style profiles as (profile dict), sorted by pair id then side."""
    profiles = []
    for path in sorted(style_dir.glob("*-*.json")):
        parts = path.stem.split("-", 2)
        if len(parts) < 3 or not parts[0].isdigit():
            continue  # not a {pair}-{side}-{layer}.json profile
        with path.open(encoding="utf-8") as f:
            profiles.append(json.load(f))
    profiles.sort(key=lambda p: (p["pair_id"], p["side"], p["layer"]))
    return profiles


CHANNELS = {
    "pos_ngrams": ("syntactic", syntactic_features),
    "signature_ngrams": ("lexical", lexical_features),
}


def build_matrix(profiles: list[dict], layer: str, feature_fn, dim: int) -> np.ndarray:
    """Rows in `profiles` order; one hashed bag per profile."""
    rows = [p for p in profiles if p["layer"] == layer]
    return np.vstack([_bag(feature_fn(p), dim) for p in rows])


def save_store(
    matrix: np.ndarray, rows: list[dict], dim: int, channel: str, indices_dir: Path
) -> tuple[Path, Path]:
    """Write {channel}.npy + {channel}.json (row order + metadata)."""
    indices_dir.mkdir(parents=True, exist_ok=True)
    npy = indices_dir / f"{channel}.npy"
    meta = indices_dir / f"{channel}.json"
    np.save(npy, matrix)
    with meta.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "channel": channel,
                "dim": dim,
                "dtype": "float32",
                "normalized": "l2",
                "hash": "blake2b signed hashing trick, deterministic",
                "rows": [{"pair_id": p["pair_id"], "side": p["side"]} for p in rows],
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
        f.write("\n")
    return npy, meta


def build_all(style_dir: Path, indices_dir: Path, dim: int = DEFAULT_DIM) -> dict:
    """Build every channel; returns {channel: {"npy": Path, "n_rows": int}}."""
    profiles = load_profiles(style_dir)
    result = {}
    for channel, (layer, feature_fn) in CHANNELS.items():
        rows = [p for p in profiles if p["layer"] == layer]
        if not rows:
            continue
        matrix = build_matrix(profiles, layer, feature_fn, dim)
        npy, _ = save_store(matrix, rows, dim, channel, indices_dir)
        result[channel] = {"npy": str(npy), "n_rows": matrix.shape[0], "dim": dim}
    return result


def cosine_nn(
    matrix: np.ndarray,
    row: int,
    k: int = 3,
    pair_ids: list[str] | None = None,
) -> list[tuple[int, float]]:
    """Top-k rows by cosine (matrix is L2-normalized).

    Excludes the row itself; when ``pair_ids`` is given, also excludes every
    row from the same pair (retrieving an article's own interview as evidence
    would be leakage).
    """
    sims = matrix @ matrix[row]
    same_pair = pair_ids[row] if pair_ids else None
    order = np.argsort(-sims)
    out = []
    for idx in order:
        idx = int(idx)
        if idx == row:
            continue
        if same_pair is not None and pair_ids[idx] == same_pair:
            continue
        out.append((idx, round(float(sims[idx]), 4)))
        if len(out) == k:
            break
    return out
