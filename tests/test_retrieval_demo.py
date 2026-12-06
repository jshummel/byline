"""Tests for retrieval/demo.py — synthetic unit tests + real-data acceptance.

Acceptance (docs/PLAN.md Phase 4 step 6): the demo runs offline from the
built indices, excludes the source pair and holdout rows, and the real-data
run flags a vocabulary-independent cross-topic transfer candidate (the pair
01 → pair 02 anchor: narrative-channel top hit with ~zero lexical overlap).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from byline.retrieval.demo import (
    DemoError,
    load_move_labels,
    render_demo,
    run_demo,
)
from byline.retrieval.hybrid import RetrievalWeights
from byline.retrieval.store import RetrievalStore

PAIRS = ("01", "02", "03", "09")  # 09 = holdout in the synthetic fixture
SOURCE = "01"


def _write_channel(tmp_path: Path, stem: str, matrix: np.ndarray, rows: list[dict]) -> None:
    np.save(tmp_path / f"{stem}.npy", matrix.astype(np.float32))
    meta = {"channel": stem, "dim": matrix.shape[1], "rows": rows}
    if all("side" in r for r in rows):
        meta["row_kind"] = "side"
    else:
        meta["row_kind"] = "pair"
    (tmp_path / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")


def _unit(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    m = rng.standard_normal((n, dim)).astype(np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


@pytest.fixture
def indices(tmp_path: Path) -> Path:
    """Synthetic indices with engineered vocabulary overlap:

    - pair 02 article signature row is anti-aligned to pair 01's (zero
      overlap) while sharing pair 01's move vector exactly -> transfer;
    - pair 03 article signature row is identical to pair 01's (max overlap),
      with a different move vector -> must never be flagged.
    """
    rng = np.random.default_rng(11)
    d = 16
    side = _unit(rng, 8, d)
    rows_side = [{"pair_id": p, "side": s} for p in PAIRS for s in ("article", "interview")]
    # signature channel rows: 0=01art 1=01int 2=02art 3=02int 4=03art ...
    sig = side.copy()
    sig[2] = -sig[0]  # pair 02 article: no vocabulary overlap with source
    sig[4] = sig[0]  # pair 03 article: identical vocabulary to source
    _write_channel(tmp_path, "pos_ngrams", side, rows_side)
    _write_channel(tmp_path, "signature_ngrams", sig, rows_side)
    _write_channel(tmp_path, "semantic_embeddings", side, rows_side)
    # move channels: pair 02 == pair 01's move vector; pair 03 orthogonal-ish
    mv01 = np.zeros(d, dtype=np.float32)
    mv01[0] = 1.0
    mv03 = np.zeros(d, dtype=np.float32)
    mv03[8] = 1.0
    mv = np.vstack([mv01, mv01, mv03])
    rows_pair = [{"pair_id": p} for p in ("01", "02", "03")]
    _write_channel(tmp_path, "cognitive_features", mv, rows_pair)
    _write_channel(tmp_path, "narrative_features", mv.copy(), rows_pair)
    return tmp_path


@pytest.fixture
def holdout_cfg(tmp_path: Path) -> Path:
    p = tmp_path / "holdout.json"
    p.write_text(json.dumps({"pairs": ["09"]}), encoding="utf-8")
    return p


@pytest.fixture
def store(indices: Path, holdout_cfg: Path) -> RetrievalStore:
    return RetrievalStore(indices, holdout_path=holdout_cfg)


@pytest.fixture
def weights() -> RetrievalWeights:
    return RetrievalWeights(
        profile="default",
        weights={
            "semantic": 0.4,
            "lexical": 0.2,
            "syntactic": 0.2,
            "cognitive": 0.1,
            "narrative": 0.1,
        },
    )


TITLES = {
    "01": "Gold reliquaries at the Kimbell",
    "02": "Georgiou dance theater",
    "03": "Stage West thriving",
    "09": "holdout pair",
}
MOVES = {
    "01": {"operation": "theme_extraction", "template": "observation → evidence"},
    "02": {"operation": "selective_compression", "template": "observation → evidence"},
    "03": {"operation": "tension_identification", "template": "anecdote → theme"},
}


def test_run_demo_excludes_source_and_holdout(store, weights):
    result = run_demo(store, weights, SOURCE, titles=TITLES, moves=MOVES)
    for hits in result.per_channel.values():
        assert all(h.pair_id != SOURCE for h in hits)
        assert all(h.pair_id != "09" for h in hits)
    assert all(h.pair_id != SOURCE for h in result.hybrid)


def test_run_demo_flags_vocabulary_independent_transfer(store, weights):
    result = run_demo(store, weights, SOURCE, titles=TITLES, moves=MOVES)
    flagged_pairs = {c.pair_id for c in result.flagged}
    # pair 02: exact move-vector match in pair channels, anti-aligned signature
    # row (cosine -1 < threshold) -> flagged.
    assert "02" in flagged_pairs
    cand = next(c for c in result.transfer_candidates if c.pair_id == "02")
    assert cand.lexical_cosine == pytest.approx(-1.0)
    assert cand.move_channel_scores["narrative"] == pytest.approx(1.0)


def test_high_lexical_overlap_is_not_flagged(store, weights):
    # pair 03 is also a move-channel candidate (both non-source pairs rank),
    # but its signature row is identical to the source's -> high overlap ->
    # never flagged despite being a move-channel neighbour.
    result = run_demo(store, weights, SOURCE, titles=TITLES, moves=MOVES)
    cand = next(c for c in result.transfer_candidates if c.pair_id == "03")
    assert cand.lexical_cosine == pytest.approx(1.0)
    assert "03" not in {c.pair_id for c in result.flagged}


def test_holdout_source_rejected(store, weights):
    with pytest.raises(DemoError, match="holdout"):
        run_demo(store, weights, "09", titles={**TITLES, "09": "holdout"}, moves=MOVES)


def test_missing_title_rejected(store, weights):
    with pytest.raises(DemoError, match="no title"):
        run_demo(store, weights, SOURCE, titles={}, moves=MOVES)


def test_render_contains_all_sections(store, weights):
    result = run_demo(store, weights, SOURCE, titles=TITLES, moves=MOVES)
    text = render_demo(result)
    for section in (
        "Per-channel independent",
        "Hybrid ranking",
        "Hybrid vs single channels",
        "Cross-topic transfer assessment",
    ):
        assert section in text
    assert "Gold reliquaries" in text
    assert "flagged" in text.lower() or "⚑" in text


def test_demo_is_deterministic(store, weights):
    a = render_demo(run_demo(store, weights, SOURCE, titles=TITLES, moves=MOVES))
    b = render_demo(run_demo(store, weights, SOURCE, titles=TITLES, moves=MOVES))
    assert a == b


def test_load_move_labels(tmp_path: Path):
    chains = tmp_path / "chains.jsonl"
    chains.write_text(
        json.dumps(
            {
                "pair_id": "01",
                "operation": "theme_extraction",
                "narrative_structure": {"template": "a -> b"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    records = tmp_path / "records.jsonl"
    records.write_text(
        json.dumps(
            {"pair_id": "01", "template": {"name": "observation"}},
        )
        + "\n"
        + json.dumps({"pair_id": "02", "template": {"name": "anecdote"}})
        + "\n",
        encoding="utf-8",
    )
    moves = load_move_labels(chains, records)
    # record template name wins over the chain's free-text arrow string
    assert moves["01"] == {"operation": "theme_extraction", "template": "observation"}
    assert moves["02"] == {"operation": None, "template": "anecdote"}
    # missing files degrade, not fail
    assert load_move_labels(tmp_path / "nope.jsonl", tmp_path / "nope2.jsonl") == {}


# ---- real-data acceptance (offline; needs the built indices) ----

INDICES = Path("data/indices")


@pytest.mark.skipif(not (INDICES / "semantic_embeddings.npy").exists(), reason="indices not built")
def test_real_data_transfer_anchor_pair01_to_pair02():
    """SPEC §11 step 15 anchor: pair 01 (Kimbell reliquaries) → pair 02
    (dance theater) must be flagged as a vocabulary-independent transfer."""
    from byline.retrieval.demo import DEFAULT_LEXICAL_THRESHOLD
    from byline.retrieval.hybrid import load_weights
    from byline.style.lexical import load_titles

    store = RetrievalStore(INDICES, holdout_path=Path("configs/holdout.json"))
    weights = load_weights(Path("configs/retrieval_weights.json"))
    titles = load_titles(Path("data/derived/segments.jsonl"))
    moves = load_move_labels(
        Path("data/derived/thought_chains.jsonl"),
        Path("data/derived/narrative/narrative.jsonl"),
    )
    result = run_demo(store, weights, "01", titles=titles, moves=moves)
    assert result.source_pair == "01"
    cand = {c.pair_id: c for c in result.transfer_candidates}
    assert "02" in cand, "pair 02 must be a move-channel neighbour of pair 01"
    assert cand["02"].lexical_cosine < DEFAULT_LEXICAL_THRESHOLD
    assert "02" in {c.pair_id for c in result.flagged}
    text = render_demo(result)
    assert "Finding" in text
