"""Tests for retrieval/hybrid.py — mocked ranking tests + live-gated acceptance.

Acceptance (docs/PLAN.md Phase 4 step 5): weights actually change ranking;
a semantic-only "gold artifacts" query returns Kimbell-type neighbors
(gated on BYLINE_LIVE=1); the weights config is validated on load.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from byline.retrieval.hybrid import (
    QueryFeatureError,
    RetrievalWeights,
    WeightsConfigError,
    hybrid_rank,
    lexical_query_vector,
    load_weights,
    syntactic_query_vector,
)
from byline.retrieval.store import RetrievalStore

HOLDOUT_PAIR = "09"
SIDES = ("article", "interview")


# ---- synthetic fixtures (engineered unit vectors along coordinate axes) ----


def _write_channel(
    tmp_path: Path, stem: str, matrix: np.ndarray, rows: list[dict], *, pair: bool = False
) -> None:
    np.save(tmp_path / f"{stem}.npy", matrix.astype(np.float32))
    meta: dict = {
        "channel": stem,
        "dim": matrix.shape[1],
        "dtype": "float32",
        "normalized": "l2",
        "rows": rows,
    }
    if pair:
        meta["row_kind"] = "pair"
    (tmp_path / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")


DIM = 6  # axes: 0=pair01 side, 1=pair02 side, 2=pair09 side, 3/4=pair01/02 pair channels


def _side_matrix() -> np.ndarray:
    """Rows [01a, 01i, 02a, 02i, 09a, 09i] along coordinate axes (already L2)."""
    m = np.array([0, 0, 1, 1, 2, 2])  # pair 01 / 02 / 09 (holdout) axes
    return np.eye(DIM, dtype=np.float32)[m]


def _pair_matrix() -> np.ndarray:
    """Pair rows [01, 02] on axes 3 and 4."""
    return np.eye(DIM, dtype=np.float32)[[3, 4]]


def _side_rows() -> list[dict]:
    return [{"pair_id": p, "side": s} for p in ("01", "02", HOLDOUT_PAIR) for s in SIDES]


def _pair_rows() -> list[dict]:
    return [{"pair_id": p} for p in ("01", "02")]


@pytest.fixture
def indices(tmp_path: Path) -> Path:
    side = _side_matrix()
    lex = side[:, [1, 0, 2, 3, 4, 5]].copy()  # lexical swaps 01<->02 vs semantic
    _write_channel(tmp_path, "semantic_embeddings", side, _side_rows())
    _write_channel(tmp_path, "signature_ngrams", lex, _side_rows())
    _write_channel(tmp_path, "pos_ngrams", side, _side_rows())
    pm = _pair_matrix()
    _write_channel(tmp_path, "cognitive_features", pm, _pair_rows(), pair=True)
    _write_channel(tmp_path, "narrative_features", pm, _pair_rows(), pair=True)
    return tmp_path


@pytest.fixture
def holdout_cfg(tmp_path: Path) -> Path:
    p = tmp_path / "holdout.json"
    p.write_text(json.dumps({"pairs": [HOLDOUT_PAIR]}), encoding="utf-8")
    return p


@pytest.fixture
def store(indices: Path, holdout_cfg: Path) -> RetrievalStore:
    return RetrievalStore(indices, holdout_path=holdout_cfg)


def _weights(**kw: float) -> RetrievalWeights:
    return RetrievalWeights(profile="test", weights=dict(kw))


def _q(*axes: tuple[int, float]) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for ax, w in axes:
        v[ax] = w
    return v


# ---- weights config validation ----


def _cfg(profiles: dict, **extra) -> str:
    return json.dumps({"version": 1, "profiles": profiles, **extra})


def test_load_weights_default_profile(tmp_path: Path):
    p = tmp_path / "w.json"
    p.write_text(_cfg({"default": {"semantic": 0.5, "lexical": 0.5}}), encoding="utf-8")
    w = load_weights(p)
    assert w.profile == "default"
    assert w.weights == {"semantic": 0.5, "lexical": 0.5}


def test_load_weights_profile_selection(tmp_path: Path):
    p = tmp_path / "w.json"
    p.write_text(
        _cfg({"default": {"semantic": 1.0}, "tuned": {"semantic": 0.2, "cognitive": 0.8}}),
        encoding="utf-8",
    )
    w = load_weights(p, "tuned")
    assert w.weights == {"semantic": 0.2, "cognitive": 0.8}


@pytest.mark.parametrize(
    "content",
    [
        "not json",  # decode error
        "[]",  # not an object
        "{}",  # no profiles
        json.dumps({"version": 1, "profiles": {}}),  # empty profiles
        _cfg({"tuned": {"semantic": 1.0}}),  # no 'default'
        _cfg({"default": {}}),  # empty profile
        _cfg({"default": {"semanticish": 1.0}}),  # unknown channel
        _cfg({"default": {"semantic": -0.5}}),  # negative
        _cfg({"default": {"semantic": "0.5"}}),  # non-numeric
        _cfg({"default": {"semantic": True}}),  # bool is not a number
        _cfg({"default": {"semantic": 0.0}}),  # zero sum
    ],
)
def test_load_weights_rejects_bad_configs(tmp_path: Path, content: str):
    p = tmp_path / "w.json"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(WeightsConfigError):
        load_weights(p)


def test_load_weights_rejects_nan(tmp_path: Path):
    p = tmp_path / "w.json"
    p.write_text('{"version": 1, "profiles": {"default": {"semantic": NaN}}}', encoding="utf-8")
    with pytest.raises(WeightsConfigError):
        load_weights(p)


def test_load_weights_missing_file(tmp_path: Path):
    with pytest.raises(WeightsConfigError):
        load_weights(tmp_path / "nope.json")


def test_load_weights_unknown_profile(tmp_path: Path):
    p = tmp_path / "w.json"
    p.write_text(_cfg({"default": {"semantic": 1.0}}), encoding="utf-8")
    with pytest.raises(WeightsConfigError):
        load_weights(p, "review")


def test_real_repo_weights_config_is_valid():
    w = load_weights(Path("configs/retrieval_weights.json"))
    assert set(w.weights) == {"semantic", "lexical", "syntactic", "cognitive", "narrative"}
    assert sum(w.weights.values()) == pytest.approx(1.0)


# ---- hybrid ranking (mocked, engineered vectors) ----


def test_equal_weights_tie_and_deterministic_order(store: RetrievalStore):
    # q=[3,1,0,0]: cos 01 rows = (3,1)/sqrt(10) on (semantic, lexical); 02 rows mirrored -> tie
    q = _q((0, 3.0), (1, 1.0))
    w = _weights(semantic=1.0, lexical=1.0)
    hits = hybrid_rank(store, {"semantic": q, "lexical": q}, w)
    assert hits[0].pair_id == "01"  # 01/02 tie on score; tie broken by pair_id
    scores = {h.pair_id: h.score for h in hits}
    assert scores["01"] == pytest.approx(scores["02"])


def test_weights_change_ranking(store: RetrievalStore):
    q = _q((0, 3.0), (1, 1.0))
    sem_heavy = hybrid_rank(
        store, {"semantic": q, "lexical": q}, _weights(semantic=3.0, lexical=1.0)
    )
    lex_heavy = hybrid_rank(
        store, {"semantic": q, "lexical": q}, _weights(semantic=1.0, lexical=3.0)
    )
    assert sem_heavy[0].pair_id == "01"
    assert lex_heavy[0].pair_id == "02"


def test_score_is_weighted_mean(store: RetrievalStore):
    q = _q((0, 3.0), (1, 1.0))
    hits = hybrid_rank(store, {"semantic": q, "lexical": q}, _weights(semantic=1.0, lexical=3.0))
    top = hits[0]
    expected = (1.0 * top.per_channel["semantic"] + 3.0 * top.per_channel["lexical"]) / 4.0
    assert top.score == pytest.approx(expected)


def test_pair_only_query_returns_pair_level_hits(store: RetrievalStore):
    # Pair-channel-only query: results are pairs (side=None), pair 02 on top.
    q = _q((4, 1.0))
    hits = hybrid_rank(
        store, {"cognitive": q, "narrative": q}, _weights(cognitive=0.5, narrative=0.5), k=4
    )
    assert [(h.pair_id, h.side) for h in hits] == [("02", None), ("01", None)]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].per_channel == {"cognitive": 1.0, "narrative": 1.0}


def test_pair_channel_score_joins_both_sides(store: RetrievalStore):
    # With a side channel present, the pair score applies to both sides of the pair.
    q = _q((4, 1.0))
    hits = hybrid_rank(
        store, {"semantic": q, "narrative": q}, _weights(semantic=1.0, narrative=1.0)
    )
    by_key = {(h.pair_id, h.side): h for h in hits}
    for side in SIDES:
        h = by_key[("02", side)]
        assert h.per_channel["narrative"] == pytest.approx(1.0)
        assert h.per_channel["semantic"] == pytest.approx(0.0)


def test_pair_channel_weighted_with_side_channel(store: RetrievalStore):
    q = _q((0, 2.0), (1, 1.0))  # semantic cos: 01 rows 2/sqrt5, 02 rows 1/sqrt5
    hits = hybrid_rank(
        store, {"semantic": q, "cognitive": q}, _weights(semantic=1.0, cognitive=1.0)
    )
    # pair 01: semantic 2/sqrt5, cognitive cos(q, e3)=0 -> mean 0.4472
    # pair 02: semantic 1/sqrt5, cognitive cos(q, e4)=0 -> mean 0.2236
    assert hits[0].pair_id == "01"
    assert hits[0].score == pytest.approx((2 / np.sqrt(5) + 0.0) / 2)


def test_holdout_excluded_by_default_and_included_on_flag(indices: Path, holdout_cfg: Path):
    q = _q((2, 1.0))  # points at pair 09's axis
    w = _weights(semantic=1.0)
    default = hybrid_rank(RetrievalStore(indices, holdout_path=holdout_cfg), {"semantic": q}, w)
    assert all(h.pair_id != HOLDOUT_PAIR for h in default)
    incl = hybrid_rank(
        RetrievalStore(indices, holdout_path=holdout_cfg, include_holdout=True),
        {"semantic": q},
        w,
    )
    assert incl[0].pair_id == HOLDOUT_PAIR


def test_missing_pair_channel_score_renormalizes_over_active_weights(
    indices: Path, holdout_cfg: Path
):
    # 09 has no cognitive row: its rows are scored on semantic alone.
    q = _q((2, 1.0))
    w = _weights(semantic=0.5, cognitive=0.5)
    store = RetrievalStore(indices, holdout_path=holdout_cfg, include_holdout=True)
    hits = hybrid_rank(store, {"semantic": q, "cognitive": q}, w)
    top = hits[0]
    assert (top.pair_id, top.side) == (HOLDOUT_PAIR, "article")
    assert top.per_channel == {"semantic": 1.0}
    assert top.score == pytest.approx(1.0)  # normalized over the semantic weight only


def test_exclude_rows_is_caller_policy(store: RetrievalStore):
    q = _q((0, 3.0), (1, 1.0))
    w = _weights(semantic=1.0, lexical=1.0)
    hits = hybrid_rank(store, {"semantic": q, "lexical": q}, w, exclude_rows={("01", "article")})
    assert ("01", "article") not in [(h.pair_id, h.side) for h in hits]
    assert any(h.pair_id == "01" for h in hits)  # the other side survives


def test_zero_norm_query_vector_raises(store: RetrievalStore):
    with pytest.raises(ValueError, match="zero norm"):
        hybrid_rank(store, {"semantic": _q()}, _weights(semantic=1.0))


def test_unknown_channel_in_query_vectors_raises(store: RetrievalStore):
    with pytest.raises(ValueError, match="unknown channel"):
        hybrid_rank(store, {"bogus": _q((0, 1.0))}, _weights(semantic=1.0))


def test_empty_query_vectors_raises(store: RetrievalStore):
    with pytest.raises(ValueError, match="empty"):
        hybrid_rank(store, {}, _weights(semantic=1.0))


def test_k_slices_top_hits(store: RetrievalStore):
    q = _q((0, 1.0))
    hits = hybrid_rank(store, {"semantic": q}, _weights(semantic=1.0), k=2)
    assert len(hits) == 2


# ---- deterministic query-vector builders (real spaCy) ----


QUERY = "The critics praised the gold artifacts and the delicate reliquary display."


def test_lexical_query_vector_shape_and_determinism():
    v1 = lexical_query_vector(QUERY)
    v2 = lexical_query_vector(QUERY)
    assert v1.shape == (1024,)
    assert np.linalg.norm(v1) == pytest.approx(1.0)
    assert np.array_equal(v1, v2)


def test_syntactic_query_vector_shape_and_determinism():
    v1 = syntactic_query_vector(QUERY)
    v2 = syntactic_query_vector(QUERY)
    assert v1.shape == (1024,)
    assert np.linalg.norm(v1) == pytest.approx(1.0)
    assert np.array_equal(v1, v2)


def test_lexical_query_too_short_raises():
    with pytest.raises(QueryFeatureError):
        lexical_query_vector("the and of")


def test_syntactic_query_too_short_raises():
    with pytest.raises(QueryFeatureError):
        syntactic_query_vector("a")


# ---- live acceptance (BYLINE_LIVE=1; needs the 8081 embedding server) ----


@pytest.mark.skipif(
    os.environ.get("BYLINE_LIVE") != "1", reason="needs live embed server (BYLINE_LIVE=1)"
)
def test_gold_artifacts_semantic_query_returns_kimbell_neighbors():
    """PLAN step 5: semantic-only 'gold artifacts' -> Kimbell-type neighbors.

    Verified live 2026-12-06: #1 pair 01 article ('A Prayer in Gold' — the
    Kimbell gold exhibition, pair 51's twin at cos 0.893), #2 pair 46
    (Kimbell Murillo), pair 51 article at #7.
    """
    from byline.common.config import Settings
    from byline.common.embed import embed_texts, get_embed_client

    if not Path("data/indices/semantic_embeddings.npy").exists():
        pytest.skip("run `byline embed` first")
    s = Settings()
    vectors = embed_texts(get_embed_client(s), s.embed_model, ["gold artifacts"])
    q = np.asarray(vectors[0], dtype=np.float32)
    store = RetrievalStore(Path("data/indices"), holdout_path=Path("configs/holdout.json"))
    hits = hybrid_rank(store, {"semantic": q}, RetrievalWeights("default", {"semantic": 1.0}), k=20)
    kimbell_family = {"01", "46", "51"}  # Kimbell gold / Murillo / Maya pairs
    assert hits[0].pair_id in kimbell_family
    assert hits[0].side == "article"
    top_pairs = [h.pair_id for h in hits[:10]]
    assert "51" in top_pairs  # the Maya-at-the-Kimbell article surfaces
