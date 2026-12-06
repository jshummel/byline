"""Phase 4 — retrieval store: five channels, brute-force cosine, holdout filter
(SPEC §6, §9.5, docs/PLAN.md step 4).

Loads the per-channel ``.npy`` + JSON row-map sidecars from ``data/indices/``
and scores queries by brute-force cosine — the approved in-process retrieval
path at this corpus size (SPEC §9.5: numpy only, no FAISS/vector server).
All channels are stored L2-normalized (sidecar ``normalized: l2``), so cosine
is a plain dot product; zero rows (pair 30's signature, LESSONS 2026-12-05)
score 0 against everything and are valid.

Two row kinds are reconciled here (PROGRESS entry 17):

- **side channels** (``pos_ngrams``, ``signature_ngrams``,
  ``semantic_embeddings``): 114 rows = 57 pairs × {article, interview};
- **pair channels** (``cognitive_features``, ``narrative_features``): 49
  rows = the non-holdout pairs; a chain/record describes the whole
  interview→article move, so it has no side.

The store keeps each channel's native rows. ``pair_row_indices`` is the join
helper for hybrid scoring (step 5): a pair-level channel contributes the same
score to both sides of its pair, so consumers map one pair row onto the
pair's side rows rather than the store duplicating pair vectors.

Holdout policy: rows whose pair id is in ``configs/holdout.json`` are excluded
from every search by default (Phase 5 cleanliness, PLAN); construct with
``include_holdout=True`` to override. The CLI's ``--include-holdout`` maps to
that flag. Self / same-pair exclusion is *not* store policy — callers pass
``exclude_indices`` (the Phase-1 leakage rule belongs to retrieval demos and
hybrid callers, not to the substrate).

Missing channels raise ``ChannelMissingError`` naming the command that builds
them; malformed sidecars/matrices raise ``ChannelCorruptError``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from byline.editorial.extract import load_holdout_pairs

SEMANTIC = "semantic"
LEXICAL = "lexical"
SYNTACTIC = "syntactic"
COGNITIVE = "cognitive"
NARRATIVE = "narrative"

#: Registry order mirrors SPEC §6.1's weight list; also the load order.
ALL_CHANNELS: tuple[str, ...] = (SEMANTIC, LEXICAL, SYNTACTIC, COGNITIVE, NARRATIVE)

#: short name -> (file stem under data/indices, command that builds it).
CHANNEL_FILES: dict[str, tuple[str, str]] = {
    SEMANTIC: ("semantic_embeddings", "byline embed"),
    LEXICAL: ("signature_ngrams", "byline build-vectors"),
    SYNTACTIC: ("pos_ngrams", "byline build-vectors"),
    COGNITIVE: ("cognitive_features", "byline channels"),
    NARRATIVE: ("narrative_features", "byline channels"),
}

SIDES = ("article", "interview")


class ChannelMissingError(RuntimeError):
    """A channel's .npy/sidecar has not been built yet (message names the fix)."""


class ChannelCorruptError(RuntimeError):
    """A channel's matrix and sidecar disagree, or rows are malformed/duplicated."""


@dataclass(frozen=True)
class Row:
    """One channel row: pair-level (``side is None``) or side-level."""

    index: int
    pair_id: str
    side: str | None


@dataclass(frozen=True)
class ScoredRow:
    """A search hit: channel, row position, identity, cosine score."""

    channel: str
    index: int
    pair_id: str
    side: str | None
    score: float


@dataclass(frozen=True)
class Channel:
    """Loaded channel: L2-normalized float32 matrix + validated row map."""

    name: str
    stem: str
    kind: str  # "side" | "pair"
    dim: int
    matrix: np.ndarray
    rows: tuple[Row, ...]


class RetrievalStore:
    """Lazy-loading view over the five channel stores in ``indices_dir``."""

    def __init__(
        self,
        indices_dir: Path = Path("data/indices"),
        holdout_path: Path | None = Path("configs/holdout.json"),
        include_holdout: bool = False,
    ) -> None:
        self.indices_dir = Path(indices_dir)
        self.holdout: frozenset[str] = (
            frozenset() if holdout_path is None else frozenset(load_holdout_pairs(holdout_path))
        )
        self.include_holdout = include_holdout
        self._cache: dict[str, Channel] = {}

    # ---- discovery / loading ----

    def available(self) -> list[str]:
        """Registry-order short names whose .npy *and* sidecar exist."""
        out = []
        for name in ALL_CHANNELS:
            stem = CHANNEL_FILES[name][0]
            if (self.indices_dir / f"{stem}.npy").exists() and (
                self.indices_dir / f"{stem}.json"
            ).exists():
                out.append(name)
        return out

    def channel(self, name: str) -> Channel:
        """Load (once) and validate one channel; raises on missing/corrupt."""
        if name not in CHANNEL_FILES:
            valid = ", ".join(ALL_CHANNELS)
            raise ValueError(f"unknown channel {name!r} — valid: {valid}")
        if name not in self._cache:
            self._cache[name] = self._load(name)
        return self._cache[name]

    def _load(self, name: str) -> Channel:
        stem, hint = CHANNEL_FILES[name]
        npy_path = self.indices_dir / f"{stem}.npy"
        meta_path = self.indices_dir / f"{stem}.json"
        if not npy_path.exists() or not meta_path.exists():
            missing = [str(p) for p in (npy_path, meta_path) if not p.exists()]
            raise ChannelMissingError(
                f"channel {name!r} is incomplete (missing {', '.join(missing)}) — "
                f"run `{hint}` first"
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ChannelCorruptError(f"{meta_path}: invalid JSON — {e}") from e
        if meta.get("channel") != stem:
            raise ChannelCorruptError(
                f"{meta_path}: sidecar channel {meta.get('channel')!r} != expected {stem!r}"
            )
        matrix = np.load(npy_path)
        if matrix.ndim != 2:
            raise ChannelCorruptError(
                f"{npy_path}: expected a 2-D matrix, got shape {matrix.shape}"
            )
        if not np.isfinite(matrix).all():
            raise ChannelCorruptError(f"{npy_path}: matrix contains NaN/inf — rebuild the channel")
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        if meta.get("dim", matrix.shape[1]) != matrix.shape[1]:
            raise ChannelCorruptError(
                f"{meta_path}: dim {meta.get('dim')} != matrix width {matrix.shape[1]}"
            )
        kind, rows = self._validate_rows(stem, meta, matrix)
        return Channel(
            name=name, stem=stem, kind=kind, dim=matrix.shape[1], matrix=matrix, rows=tuple(rows)
        )

    def _validate_rows(self, stem: str, meta: dict, matrix: np.ndarray) -> tuple[str, list[Row]]:
        rows = meta.get("rows")
        if not isinstance(rows, list) or len(rows) != matrix.shape[0]:
            raise ChannelCorruptError(
                f"{stem}.json: row map has {len(rows) if isinstance(rows, list) else 'no'} rows, "
                f"matrix has {matrix.shape[0]}"
            )
        has_side = [isinstance(r, dict) and "side" in r for r in rows]
        if all(has_side):
            kind = "side"
        elif not any(has_side):
            kind = "pair"
        else:
            raise ChannelCorruptError(
                f"{stem}.json: rows mix side-level and pair-level shapes — rebuild the channel"
            )
        declared = meta.get("row_kind")
        if declared is not None and declared != kind:
            raise ChannelCorruptError(
                f"{stem}.json: row_kind {declared!r} conflicts with row shapes ({kind!r})"
            )
        out: list[Row] = []
        seen: set[tuple] = set()
        for i, r in enumerate(rows):
            pair_id = r.get("pair_id") if isinstance(r, dict) else None
            if not isinstance(pair_id, str) or not pair_id:
                raise ChannelCorruptError(f"{stem}.json: row {i} has no usable pair_id")
            side = r.get("side")
            if kind == "side":
                if side not in SIDES:
                    raise ChannelCorruptError(
                        f"{stem}.json: row {i} side {side!r} not one of {SIDES}"
                    )
                key: tuple = (pair_id, side)
            else:
                key = (pair_id,)
            if key in seen:
                raise ChannelCorruptError(f"{stem}.json: duplicate row {key}")
            seen.add(key)
            out.append(Row(index=i, pair_id=pair_id, side=side))
        return kind, out

    # ---- row-map lookups ----

    def row_index(self, channel: str, pair_id: str, side: str | None = None) -> int:
        """Row index for a pair (pair channels) or a (pair, side) (side channels)."""
        ch = self.channel(channel)
        if ch.kind == "side" and side is None:
            raise ValueError(f"channel {channel!r} is side-level — pass side={'|'.join(SIDES)}")
        for row in ch.rows:
            if row.pair_id == pair_id and (ch.kind == "pair" or row.side == side):
                return row.index
        where = f"pair {pair_id!r} side {side!r}" if side else f"pair {pair_id!r}"
        raise ValueError(f"{where} not found in channel {channel!r}")

    def pair_row_indices(self, channel: str, pair_id: str) -> list[int]:
        """Every row index belonging to ``pair_id``.

        Join helper for hybrid scoring: pair channels return one index (their
        score applies to both sides); side channels return both sides.
        """
        ch = self.channel(channel)
        idx = [row.index for row in ch.rows if row.pair_id == pair_id]
        if not idx:
            raise ValueError(f"pair {pair_id!r} not found in channel {channel!r}")
        return idx

    def pair_ids(self) -> list[str]:
        """Sorted union of pair ids across *available* channels, holdout-filtered
        (unless ``include_holdout``)."""
        pairs: set[str] = set()
        for name in self.available():
            for row in self.channel(name).rows:
                pairs.add(row.pair_id)
        if not self.include_holdout:
            pairs -= self.holdout
        return sorted(pairs)

    # ---- scoring ----

    def candidate_indices(self, channel: str) -> list[int]:
        """Row indices eligible for search (holdout rows removed by default)."""
        ch = self.channel(channel)
        if self.include_holdout:
            return [row.index for row in ch.rows]
        return [row.index for row in ch.rows if row.pair_id not in self.holdout]

    def search(
        self,
        channel: str,
        query: np.ndarray,
        k: int | None = None,
        *,
        exclude_indices: set[int] | None = None,
    ) -> list[ScoredRow]:
        """Brute-force cosine of ``query`` against one channel's rows, best first.

        ``query`` is normalized here (callers may pass a raw embedding); matrix
        rows are L2-normalized per their sidecars. ``k=None`` returns every
        candidate. Ties keep row-index order (deterministic). Holdout rows are
        excluded unless the store was built with ``include_holdout=True``;
        ``exclude_indices`` is the caller's own exclusion policy (e.g. the
        Phase-1 same-pair leakage rule).
        """
        ch = self.channel(channel)
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.shape[0] != ch.dim:
            raise ValueError(f"query has dim {q.shape[0]} but channel {channel!r} has dim {ch.dim}")
        norm = float(np.linalg.norm(q))
        if norm == 0:
            raise ValueError(f"query for channel {channel!r} has zero norm — nothing to score")
        sims = ch.matrix @ (q / norm)
        excluded = exclude_indices or set()
        out: list[ScoredRow] = []
        for idx in np.argsort(-sims, kind="stable"):
            idx = int(idx)
            if idx in excluded:
                continue
            row = ch.rows[idx]
            if not self.include_holdout and row.pair_id in self.holdout:
                continue
            out.append(ScoredRow(channel, idx, row.pair_id, row.side, float(sims[idx])))
            if k is not None and len(out) == k:
                break
        return out
