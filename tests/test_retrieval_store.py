"""Tests for retrieval/store.py — synthetic unit tests + real-data acceptance.

Acceptance (docs/PLAN.md Phase 4 step 4): every channel returns its own
top-1 for an exact-match query vector; missing-channel errors are clear;
holdout rows are excluded by default.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from byline.retrieval.store import (
    ALL_CHANNELS,
    CHANNEL_FILES,
    Channel,
    ChannelCorruptError,
    ChannelMissingError,
    RetrievalStore,
    ScoredRow,
)

PAIRS = ("01", "02", "09")  # 09 is the holdout pair in the synthetic fixtures
HOLDOUT_PAIR = "09"


# ---- synthetic index fixtures ----


def _write_channel(
    tmp_path: Path,
    stem: str,
    matrix: np.ndarray,
    rows: list[dict],
    *,
    dim: int | None = None,
    row_kind: str | None = None,
    channel_name: str | None = None,
) -> None:
    """Write a .npy + sidecar in the on-disk format the store reads."""
    np.save(tmp_path / f"{stem}.npy", matrix.astype(np.float32))
    meta: dict = {
        "channel": channel_name or stem,
        "dim": dim if dim is not None else matrix.shape[1],
        "dtype": "float32",
        "normalized": "l2",
        "rows": rows,
    }
    if row_kind is not None:
        meta["row_kind"] = row_kind
    (tmp_path / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")


def _unit(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    m = rng.standard_normal((n, dim)).astype(np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def _side_rows(pairs: tuple[str, ...] = PAIRS) -> list[dict]:
    return [{"pair_id": p, "side": s} for p in pairs for s in ("article", "interview")]


def _pair_rows(pairs: tuple[str, ...] = ("01", "02")) -> list[dict]:
    return [{"pair_id": p} for p in pairs]


@pytest.fixture
def indices(tmp_path: Path) -> Path:
    """All five channels, 3 synthetic pairs (09 = holdout), dim 16, near-orthogonal."""
    rng = np.random.default_rng(7)
    d = 16
    side_matrix = _unit(rng, 6, d)
    for stem in ("pos_ngrams", "signature_ngrams", "semantic_embeddings"):
        _write_channel(tmp_path, stem, side_matrix, _side_rows())
    pair_matrix = _unit(rng, 2, d)
    for stem in ("cognitive_features", "narrative_features"):
        _write_channel(tmp_path, stem, pair_matrix, _pair_rows(), row_kind="pair")
    return tmp_path


@pytest.fixture
def holdout_cfg(tmp_path: Path) -> Path:
    p = tmp_path / "holdout.json"
    p.write_text(json.dumps({"pairs": [HOLDOUT_PAIR]}), encoding="utf-8")
    return p


@pytest.fixture
def store(indices: Path, holdout_cfg: Path) -> RetrievalStore:
    return RetrievalStore(indices, holdout_path=holdout_cfg)


# ---- loading & validation ----


def test_available_lists_all_five_in_registry_order(store: RetrievalStore):
    assert store.available() == list(ALL_CHANNELS)


def test_channel_kinds_dims_and_rows(store: RetrievalStore):
    for name in ("semantic", "lexical", "syntactic"):
        ch = store.channel(name)
        assert isinstance(ch, Channel)
        assert ch.kind == "side"
        assert ch.matrix.shape == (6, 16)
        assert [r.pair_id for r in ch.rows] == ["01", "01", "02", "02", "09", "09"]
    for name in ("cognitive", "narrative"):
        ch = store.channel(name)
        assert ch.kind == "pair"
        assert ch.matrix.shape == (2, 16)
        assert [r.pair_id for r in ch.rows] == ["01", "02"]
        assert all(r.side is None for r in ch.rows)


def test_channel_loading_is_cached(store: RetrievalStore):
    assert store.channel("semantic") is store.channel("semantic")


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda m: {"dim": 99}, "dim"),
        (lambda m: {"rows": m["rows"][:1]}, "row map"),
        (lambda m: {"channel": "something_else"}, "channel"),
        (lambda m: {"rows": [m["rows"][0], m["rows"][0]] + m["rows"][2:]}, "duplicate"),
        (lambda m: {"rows": [{**m["rows"][0], "side": "sidebar"}] + m["rows"][1:]}, "side"),
    ],
)
def test_corrupt_sidecar_raises(tmp_path: Path, mutate, match: str):
    stem = "pos_ngrams"
    rows = _side_rows(("01",))
    matrix = _unit(np.random.default_rng(1), 2, 8)
    _write_channel(tmp_path, stem, matrix, rows)
    meta = json.loads((tmp_path / f"{stem}.json").read_text(encoding="utf-8"))
    meta.update(mutate(meta))
    (tmp_path / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")
    s = RetrievalStore(tmp_path, holdout_path=None)
    with pytest.raises(ChannelCorruptError, match=match):
        s.channel("syntactic")


def test_mixed_row_shapes_rejected(tmp_path: Path):
    rows = [{"pair_id": "01", "side": "article"}, {"pair_id": "02"}]
    _write_channel(tmp_path, "pos_ngrams", _unit(np.random.default_rng(1), 2, 8), rows)
    s = RetrievalStore(tmp_path, holdout_path=None)
    with pytest.raises(ChannelCorruptError, match="mix"):
        s.channel("syntactic")


def test_declared_pair_kind_conflicting_side_rows_rejected(tmp_path: Path):
    # rows carry sides (=> inferred "side") but sidecar declares row_kind "pair"
    rows = [{"pair_id": "01", "side": "article"}]
    _write_channel(
        tmp_path,
        "cognitive_features",
        _unit(np.random.default_rng(1), 1, 8),
        rows,
        row_kind="pair",
    )
    s = RetrievalStore(tmp_path, holdout_path=None)
    with pytest.raises(ChannelCorruptError, match="conflicts"):
        s.channel("cognitive")


def test_nonfinite_matrix_rejected(tmp_path: Path):
    matrix = _unit(np.random.default_rng(1), 2, 8)
    matrix[0, 0] = np.nan
    _write_channel(tmp_path, "pos_ngrams", matrix, _side_rows(("01",)))
    s = RetrievalStore(tmp_path, holdout_path=None)
    with pytest.raises(ChannelCorruptError, match="NaN"):
        s.channel("syntactic")


# ---- missing channels ----


def test_missing_channels_error_names_the_build_command(tmp_path: Path):
    s = RetrievalStore(tmp_path, holdout_path=None)
    assert s.available() == []
    hints = {
        "semantic": "byline embed",
        "lexical": "byline build-vectors",
        "syntactic": "byline build-vectors",
        "cognitive": "byline channels",
        "narrative": "byline channels",
    }
    for name, hint in hints.items():
        with pytest.raises(ChannelMissingError, match=hint):
            s.channel(name)


def test_npy_without_sidecar_counts_as_missing(tmp_path: Path):
    np.save(tmp_path / "semantic_embeddings.npy", _unit(np.random.default_rng(1), 2, 8))
    s = RetrievalStore(tmp_path, holdout_path=None)
    assert "semantic" not in s.available()
    with pytest.raises(ChannelMissingError, match="incomplete"):
        s.channel("semantic")


def test_unknown_channel_name(tmp_path: Path):
    s = RetrievalStore(tmp_path, holdout_path=None)
    with pytest.raises(ValueError, match="unknown channel"):
        s.channel("phonetic")


# ---- exact-match top-1 (the plan's step-4 verification) ----


def test_every_channel_returns_its_own_top1_for_exact_match(store: RetrievalStore):
    for name in ALL_CHANNELS:
        ch = store.channel(name)
        for row in ch.rows:
            if row.pair_id in store.holdout:
                continue  # holdout rows are filtered from search by design
            hits = store.search(name, ch.matrix[row.index], k=5)
            top = hits[0]
            assert (top.channel, top.index, top.pair_id, top.side) == (
                name,
                row.index,
                row.pair_id,
                row.side,
            ), f"{name} row {row.index}: exact-match query did not return itself first: {hits[:2]}"
            assert top.score == pytest.approx(1.0)


def test_search_orders_by_score_and_respects_k(store: RetrievalStore):
    ch = store.channel("semantic")
    hits = store.search("semantic", ch.matrix[0], k=3)
    assert len(hits) == 3
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    full = store.search("semantic", ch.matrix[0])
    # holdout pair 09 removed -> 4 candidates (6 rows - 2 holdout), k=None returns all
    assert len(full) == 4
    assert all(h.pair_id != HOLDOUT_PAIR for h in full)


def test_ties_break_by_row_index(store: RetrievalStore):
    ch = store.channel("lexical")
    ch.matrix[3] = ch.matrix[1]  # rows 1 (pair 01 interview) and 3 (pair 02 interview) identical
    hits = store.search("lexical", ch.matrix[1], k=None)
    tied = [h.index for h in hits if h.score == pytest.approx(1.0)]
    assert tied == [1, 3]  # deterministic: ascending row index among equal scores


def test_zero_query_and_zero_rows(store: RetrievalStore):
    ch = store.channel("syntactic")
    with pytest.raises(ValueError, match="zero norm"):
        store.search("syntactic", np.zeros(ch.dim, dtype=np.float32))
    # a zero row (pair-30 lesson) is valid and scores 0 against everything
    ch.matrix[2] = 0  # pair 01 interview, non-holdout
    hits = store.search("syntactic", ch.matrix[0], k=None)
    zero = next(h for h in hits if h.index == 2)
    assert zero.score == pytest.approx(0.0)
    assert hits[0].index != 2  # a zero row never leads


def test_query_dim_mismatch(store: RetrievalStore):
    with pytest.raises(ValueError, match="dim"):
        store.search("semantic", np.ones(7, dtype=np.float32))


def test_query_is_normalized_by_the_store(store: RetrievalStore):
    ch = store.channel("semantic")
    unit = ch.matrix[0]
    scaled = unit * 3.7
    assert store.search("semantic", unit, k=1)[0].score == pytest.approx(
        store.search("semantic", scaled, k=1)[0].score
    )


def test_exclude_indices_is_caller_policy(store: RetrievalStore):
    ch = store.channel("semantic")
    hits = store.search("semantic", ch.matrix[0], k=2, exclude_indices={0})
    assert len(hits) == 2
    assert all(h.index != 0 for h in hits)


# ---- row-map lookups ----


def test_row_index_side_and_pair_channels(store: RetrievalStore):
    assert store.row_index("semantic", "01", "article") == 0
    assert store.row_index("semantic", "02", "interview") == 3
    assert store.row_index("cognitive", "02") == 1
    with pytest.raises(ValueError, match="side-level"):
        store.row_index("semantic", "01")  # side required for side channels
    with pytest.raises(ValueError, match="not found"):
        store.row_index("cognitive", "09")
    with pytest.raises(ValueError, match="not found"):
        store.row_index("semantic", "01", "sidebar")


def test_pair_row_indices_join_helper(store: RetrievalStore):
    # pair channels: one row, whose score applies to both sides
    assert store.pair_row_indices("cognitive", "01") == [0]
    # side channels: both sides of the pair
    assert store.pair_row_indices("semantic", "01") == [0, 1]
    with pytest.raises(ValueError, match="not found"):
        store.pair_row_indices("narrative", "09")


def test_pair_ids_union_is_holdout_filtered(indices: Path, holdout_cfg: Path):
    s = RetrievalStore(indices, holdout_path=holdout_cfg)
    assert s.pair_ids() == ["01", "02"]
    s2 = RetrievalStore(indices, holdout_path=holdout_cfg, include_holdout=True)
    assert s2.pair_ids() == ["01", "02", "09"]


# ---- holdout filtering ----


def test_holdout_rows_never_surface_in_search(store: RetrievalStore):
    for name in ALL_CHANNELS:
        ch = store.channel(name)
        for row in ch.rows:
            for hit in store.search(name, ch.matrix[row.index], k=None):
                assert hit.pair_id != HOLDOUT_PAIR, f"{name} leaked holdout pair"


def test_include_holdout_restores_all_rows(indices: Path, holdout_cfg: Path):
    s = RetrievalStore(indices, holdout_path=holdout_cfg, include_holdout=True)
    assert len(s.candidate_indices("semantic")) == 6
    assert len(s.candidate_indices("cognitive")) == 2
    s2 = RetrievalStore(indices, holdout_path=holdout_cfg)
    assert len(s2.candidate_indices("semantic")) == 4  # 6 - 2 holdout rows
    assert len(s2.candidate_indices("cognitive")) == 2  # never contained holdout


def test_holdout_path_none_disables_filtering(indices: Path):
    s = RetrievalStore(indices, holdout_path=None)
    assert s.holdout == frozenset()
    assert len(s.candidate_indices("semantic")) == 6


# ---- real-data acceptance (skipped if indices absent) ----

INDICES = Path("data/indices")


def _real_indices_present() -> bool:
    return all(
        (INDICES / f"{stem}.{ext}").exists()
        for stem, _ in CHANNEL_FILES.values()
        for ext in ("npy", "json")
    )


needs_real = pytest.mark.skipif(not _real_indices_present(), reason="channel indices not built")


@needs_real
def test_real_store_loads_all_five_channels():
    s = RetrievalStore()
    assert s.available() == list(ALL_CHANNELS)
    for name in ("semantic", "lexical", "syntactic"):
        ch = s.channel(name)
        assert ch.kind == "side" and ch.matrix.shape[0] == 114
    for name in ("cognitive", "narrative"):
        ch = s.channel(name)
        assert ch.kind == "pair" and ch.matrix.shape[0] == 49


@needs_real
def test_real_holdout_filtering_counts():
    s = RetrievalStore()
    holdout = json.loads(Path("configs/holdout.json").read_text(encoding="utf-8"))["pairs"]
    assert len(holdout) == 8
    for name in ("semantic", "lexical", "syntactic"):
        assert len(s.candidate_indices(name)) == 114 - 2 * len(holdout)  # 98
        assert len(s.channel(name).rows) == 114
    for name in ("cognitive", "narrative"):
        assert len(s.candidate_indices(name)) == 49  # pair channels never held holdout rows
    # pair_ids = the pair channels' 49 non-holdout pairs (their pair sets match)
    cog_pairs = [r.pair_id for r in s.channel("cognitive").rows]
    assert s.pair_ids() == sorted(cog_pairs)
    assert not set(s.pair_ids()) & set(holdout)


@needs_real
def test_real_exact_match_top1_every_channel():
    s = RetrievalStore()
    for name in ALL_CHANNELS:
        ch = s.channel(name)
        probes = [0, ch.matrix.shape[0] // 2, ch.matrix.shape[0] - 1]
        for i in probes:
            row = ch.rows[i]
            if not s.include_holdout and row.pair_id in s.holdout:
                continue  # holdout rows are filtered from search by design
            if float(np.linalg.norm(ch.matrix[i])) == 0.0:
                continue  # zero rows (pair-30 lesson) have no exact-match identity
            hits = s.search(name, ch.matrix[i], k=1)
            assert hits[0].index == i and hits[0].score == pytest.approx(1.0, abs=1e-4), (
                f"{name} row {i} ({row.pair_id}): {hits}"
            )


@needs_real
def test_real_pair01_semantic_exact_and_lookup():
    s = RetrievalStore()
    i = s.row_index("semantic", "01", "article")
    hits = s.search("semantic", s.channel("semantic").matrix[i], k=1)
    assert hits[0] == ScoredRow("semantic", i, "01", "article", pytest.approx(1.0, abs=1e-4))
    assert s.pair_row_indices("cognitive", "01") == [s.row_index("cognitive", "01")]
