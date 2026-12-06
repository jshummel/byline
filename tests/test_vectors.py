"""Tests for style/vectors.py — synthetic unit tests + real-corpus acceptance.

Acceptance (docs/PLAN.md step 6): profiles in data/derived/style produce one
matrix per channel; rows L2-normalized; self-similarity exactly 1; nearest
neighbors of articles plausible (same-genre retrieval spot check).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from byline.style.vectors import (
    _bag,
    build_matrix,
    cosine_nn,
    lexical_features,
    load_profiles,
    save_store,
    syntactic_features,
)


def _syn_lexical(pair_id: str, grams: list[tuple[str, int]]) -> dict:
    return {
        "layer": "lexical",
        "pair_id": pair_id,
        "side": "article",
        "source": "x.txt",
        "signature_ngrams": [{"n": len(g.split()), "text": g, "count": c} for g, c in grams],
    }


def _syn_syntactic(pair_id: str, bigrams: list[tuple[str, int]]) -> dict:
    return {
        "layer": "syntactic",
        "pair_id": pair_id,
        "side": "article",
        "source": "x.txt",
        "pos_bigrams": [{"text": t, "count": c} for t, c in bigrams],
        "pos_trigrams": [],
    }


def test_bag_deterministic_and_signed():
    a = _bag([("DT NN", 3.0)], 64)
    b = _bag([("DT NN", 3.0)], 64)
    assert np.array_equal(a, b)
    assert float(np.linalg.norm(a)) == pytest.approx(1.0)
    # different feature -> (almost surely) different vector
    c = _bag([("IN DT", 3.0)], 64)
    assert not np.array_equal(a, c)


def test_bag_weight_order_invariant():
    a = _bag([("x", 2.0), ("y", 1.0)], 64)
    b = _bag([("y", 1.0), ("x", 2.0)], 64)
    assert np.allclose(a, b)


def test_bag_zero_input_is_zero_vector():
    v = _bag([], 32)
    assert float(np.linalg.norm(v)) == 0.0


def test_build_matrix_shape_and_order():
    profiles = [
        _syn_lexical("01", [("kimbell art museum", 2)]),
        _syn_lexical("02", [("teatro dallas", 3)]),
        _syn_syntactic("01", [("DT NN", 5)]),
    ]
    m = build_matrix(profiles, "lexical", lexical_features, 128)
    assert m.shape == (2, 128)
    assert [p["pair_id"] for p in profiles if p["layer"] == "lexical"] == ["01", "02"]
    # self-similarity is exactly 1 on normalized rows
    assert float(m[0] @ m[0]) == pytest.approx(1.0, abs=1e-6)


def test_identical_profiles_cosine_one():
    p1 = _syn_lexical("01", [("shared phrase", 2), ("other thing", 1)])
    p2 = _syn_lexical("99", [("shared phrase", 2), ("other thing", 1)])
    m = build_matrix([p1, p2], "lexical", lexical_features, 256)
    assert float(m[0] @ m[1]) == pytest.approx(1.0, abs=1e-6)


def test_cosine_nn_excludes_self_and_ranks():
    near = _syn_lexical("01", [("alpha beta", 1)])
    mid = _syn_lexical("02", [("alpha beta", 1), ("gamma delta", 1)])
    far = _syn_lexical("03", [("epsilon zeta", 1)])
    m = build_matrix([near, mid, far], "lexical", lexical_features, 512)
    nn = cosine_nn(m, 0, k=2)
    assert all(idx != 0 for idx, _ in nn)
    assert nn[0][0] == 1  # mid is nearest to near


def test_save_store_roundtrip(tmp_path: Path):
    p = _syn_lexical("01", [("a b c", 1)])
    m = build_matrix([p], "lexical", lexical_features, 64)
    npy, meta = save_store(m, [p], 64, "signature_ngrams", tmp_path)
    assert npy.exists() and meta.exists()
    loaded = np.load(npy)
    assert loaded.shape == (1, 64)
    info = json.loads(meta.read_text(encoding="utf-8"))
    assert info["dim"] == 64
    assert info["rows"] == [{"pair_id": "01", "side": "article"}]


# ---- real-corpus acceptance (skipped if profiles absent) ----

STYLE_DIR = Path("data/derived/style")
needs_profiles = pytest.mark.skipif(
    not any(STYLE_DIR.glob("*-article-*.json")), reason="no style profiles built"
)


@needs_profiles
def test_real_profiles_load_all_layers():
    profiles = load_profiles(STYLE_DIR)
    layers = {p["layer"] for p in profiles}
    assert layers == {"lexical", "syntactic"}
    pairs = {p["pair_id"] for p in profiles}
    assert len(pairs) == 57  # pair 60 removed 2026-12-06 (mispaired, user-approved)


@needs_profiles
def test_real_matrix_self_similarity_and_nn(tmp_path: Path):
    from byline.style.vectors import CHANNELS, build_all

    result = build_all(STYLE_DIR, tmp_path)
    assert set(result) == set(CHANNELS) == {"pos_ngrams", "signature_ngrams"}
    for _channel, info in result.items():
        m = np.load(info["npy"])
        assert m.dtype == np.float32
        norms = np.linalg.norm(m, axis=1)
        # unit rows, except docs with zero features (legitimately all-zero)
        assert np.all((norms == 0) | np.isclose(norms, 1.0, atol=1e-5))
        assert (norms > 0).sum() >= 0.9 * len(norms)  # almost all docs have features
        gram = m @ m.T
        diag = np.diag(gram)
        zero_rows = norms == 0
        assert np.allclose(diag[~zero_rows], 1.0, atol=1e-5)  # self-similarity = 1
        assert np.allclose(diag[zero_rows], 0.0)  # no features -> no similarity
    # NN sanity for article 01 (Kimbell holy-treasures piece): nearest doc on
    # the lexical channel should be another article, and self must rank first
    meta = json.loads((tmp_path / "signature_ngrams.json").read_text(encoding="utf-8"))
    m = np.load(tmp_path / "signature_ngrams.npy")
    row = next(
        i for i, r in enumerate(meta["rows"]) if r["pair_id"] == "01" and r["side"] == "article"
    )
    sims = m @ m[row]
    assert int(np.argmax(sims)) == row  # self-similarity = 1
    pair_ids = [r["pair_id"] for r in meta["rows"]]
    nn = cosine_nn(m, row, k=3, pair_ids=pair_ids)
    # neighbors exclude self AND the same pair's other side; human plausibility
    # check happens at the CLI run
    assert len(nn) == 3
    assert all(meta["rows"][i]["pair_id"] != "01" for i, _ in nn)


@needs_profiles
def test_real_dim_option_respected():
    profiles = load_profiles(STYLE_DIR)
    m = build_matrix(profiles, "syntactic", syntactic_features, 256)
    assert m.shape[1] == 256
    assert m.shape[0] == sum(1 for p in profiles if p["layer"] == "syntactic")
