"""Tests for retrieval/channels.py — synthetic unit tests + real-data acceptance.

Acceptance (docs/PLAN.md Phase 4 step 3): 49 rows each; pair-01 neighbors
plausible — observation-template chains cluster in the narrative channel and
same-operation chains lead the cognitive channel; deterministic; holdout-guarded.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from byline.editorial.extract import HoldoutPairError
from byline.retrieval.channels import (
    COGNITIVE_CHANNEL,
    NARRATIVE_CHANNEL,
    build_all,
    build_channel,
    build_cognitive,
    cognitive_features,
    load_jsonl,
    narrative_features,
    normalize_steps,
)


def _syn_chain(pair_id: str, operation: str, template: str, **kw) -> dict:
    return {
        "pair_id": pair_id,
        "operation": operation,
        "narrative_structure": {"template": template},
        **kw,
    }


def _syn_record(pair_id: str, tpl: str, **kw) -> dict:
    return {
        "pair_id": pair_id,
        "template": {"name": tpl, "tier": "model_inferred"},
        "opening_strategy": "statement",
        "conclusion_type": "statement_close",
        "resolution": "resolved",
        "paragraph_roles": [{"span_id": "pass_001", "role": "evidence"}],
        **kw,
    }


# ---- feature builders ----


def test_normalize_steps_handles_both_arrow_forms():
    assert normalize_steps("a -> b -> c") == ["a", "b", "c"]
    assert normalize_steps("a → B →  c ") == ["a", "b", "c"]
    assert normalize_steps("") == []
    assert normalize_steps(None) == []
    assert normalize_steps("solo") == ["solo"]
    # empty steps dropped
    assert normalize_steps("a -> -> b") == ["a", "b"]


def test_cognitive_features_op_steps_and_other_label():
    feats = cognitive_features(_syn_chain("01", "theme_extraction", "obs -> evidence -> evidence"))
    names = [f for f, _ in feats]
    assert ("op:theme_extraction", 1.0) in feats
    assert ("step:obs", 1.0) in feats
    assert ("step:evidence", 2.0) in feats  # repeated step counts
    assert not any(n.startswith("op_label:") for n in names)

    other = cognitive_features(
        _syn_chain("02", "other_operation", "x -> y", other_operation_label="Joke Reframing")
    )
    assert ("op:other_operation", 1.0) in other
    assert ("op_label:joke reframing", 1.0) in other
    # label absent for non-other ops is ignored even if present
    plain = cognitive_features(
        _syn_chain("03", "theme_extraction", "x", other_operation_label="stale")
    )
    assert not any(f.startswith("op_label:") for f, _ in plain)


def test_narrative_features_template_and_attrs_and_roles():
    rec = _syn_record(
        "01",
        "observation → evidence → interpretation → conclusion",
        paragraph_roles=[
            {"span_id": "pass_001", "role": "evidence"},
            {"span_id": "pass_002", "role": "evidence"},
            {"span_id": "pass_003", "role": "conclusion"},
        ],
    )
    feats = dict(narrative_features(rec))
    assert feats["tpl:observation -> evidence -> interpretation -> conclusion"] == 1.0
    assert feats["opening:statement"] == 1.0
    assert feats["conclusion:statement_close"] == 1.0
    assert feats["resolution:resolved"] == 1.0
    assert feats["role:evidence"] == 2.0
    assert feats["role:conclusion"] == 1.0


# ---- build_channel mechanics (synthetic, tmp_path) ----

HOLDOUT_CFG = {"pairs": ["09"]}


def _write_holdout(tmp_path: Path) -> Path:
    p = tmp_path / "holdout.json"
    p.write_text(json.dumps(HOLDOUT_CFG), encoding="utf-8")
    return p


def test_build_channel_sorted_normalized_deterministic(tmp_path: Path):
    rows = [_syn_chain("02", "narrative_synthesis", "a -> b"), _syn_chain("01", "x", "c")]
    out = tmp_path / "idx"
    info = build_channel(
        rows, cognitive_features, COGNITIVE_CHANNEL, lambda c: c["pair_id"], out, 64
    )
    m = np.load(info["npy"])
    assert m.shape == (2, 64)
    assert m.dtype == np.float32
    assert info["pair_ids"] == ["01", "02"]  # sorted
    norms = np.linalg.norm(m, axis=1)
    assert np.allclose(norms, 1.0)
    # determinism: rebuild -> identical matrix
    info2 = build_channel(
        rows, cognitive_features, COGNITIVE_CHANNEL, lambda c: c["pair_id"], out, 64
    )
    assert np.array_equal(m, np.load(info2["npy"]))


def test_build_channel_sidecar_is_pair_level(tmp_path: Path):
    info = build_channel(
        [_syn_record("01", "t")],
        narrative_features,
        NARRATIVE_CHANNEL,
        lambda r: r["pair_id"],
        tmp_path,
        32,
    )
    meta = json.loads(Path(info["meta"]).read_text(encoding="utf-8"))
    assert meta["row_kind"] == "pair"
    assert meta["rows"] == [{"pair_id": "01"}]
    assert meta["dim"] == 32 and meta["normalized"] == "l2"


def test_build_channel_holdout_guard(tmp_path: Path):
    rows = [_syn_chain("01", "x", "a"), _syn_chain("09", "y", "b")]
    with pytest.raises(HoldoutPairError, match="holdout"):
        build_channel(
            rows,
            cognitive_features,
            COGNITIVE_CHANNEL,
            lambda c: c["pair_id"],
            tmp_path,
            64,
            holdout_path=_write_holdout(tmp_path),
        )


def test_build_all_rejects_mismatched_pair_sets(tmp_path: Path):
    chains = tmp_path / "chains.jsonl"
    records = tmp_path / "records.jsonl"
    chains.write_text(json.dumps(_syn_chain("01", "x", "a")) + "\n", encoding="utf-8")
    records.write_text(
        json.dumps(_syn_record("01", "t")) + "\n" + json.dumps(_syn_record("02", "t")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pair sets differ"):
        build_all(chains, records, tmp_path, 32, holdout_path=None)


def _load_by_pair(path: Path) -> dict[str, dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {row["pair_id"]: row for row in (json.loads(line) for line in lines if line.strip())}


# ---- real-data acceptance (skipped if Phase 2/3 artifacts absent) ----

CHAINS = Path("data/derived/thought_chains.jsonl")
RECORDS = Path("data/derived/narrative/narrative.jsonl")
HOLDOUT = Path("configs/holdout.json")
needs_real = pytest.mark.skipif(
    not (CHAINS.exists() and RECORDS.exists() and HOLDOUT.exists()),
    reason="no thought_chains.jsonl / narrative.jsonl",
)


@needs_real
def test_real_channels_49_rows_pair_level(tmp_path: Path):
    result = build_all(CHAINS, RECORDS, tmp_path)
    assert set(result) == {COGNITIVE_CHANNEL, NARRATIVE_CHANNEL}
    chain_pairs = sorted(_load_by_pair(CHAINS))
    assert len(chain_pairs) == 49  # 57 pairs - 8 holdout
    holdout = set(json.loads(HOLDOUT.read_text(encoding="utf-8"))["pairs"])
    for info in result.values():
        assert info["n_rows"] == 49
        assert info["pair_ids"] == chain_pairs
        m = np.load(info["npy"])
        norms = np.linalg.norm(m, axis=1)
        assert np.all((norms == 0) | np.isclose(norms, 1.0, atol=1e-5))
        assert not set(info["pair_ids"]) & holdout


@needs_real
def test_real_pair01_neighbors_plausible(tmp_path: Path):
    from byline.style.vectors import cosine_nn

    result = build_all(CHAINS, RECORDS, tmp_path)
    recs = _load_by_pair(RECORDS)
    chains = _load_by_pair(CHAINS)

    # narrative: observation-template chains cluster around pair 01
    nar = np.load(result[NARRATIVE_CHANNEL]["npy"])
    nar_ids = result[NARRATIVE_CHANNEL]["pair_ids"]
    tpl01 = recs["01"]["template"]["name"]
    top = cosine_nn(nar, nar_ids.index("01"), k=3)
    assert all(recs[nar_ids[idx]]["template"]["name"] == tpl01 for idx, _ in top), (
        f"pair-01 narrative top-3 not all observation-template: {top}"
    )

    # cognitive: pair 01's own operation (theme_extraction) leads the top hits
    cog = np.load(result[COGNITIVE_CHANNEL]["npy"])
    cog_ids = result[COGNITIVE_CHANNEL]["pair_ids"]
    op01 = chains["01"]["operation"]
    top = cosine_nn(cog, cog_ids.index("01"), k=3)
    assert all(chains[cog_ids[idx]]["operation"] == op01 for idx, _ in top), (
        f"pair-01 cognitive top-3 not all {op01}: {top}"
    )


@needs_real
def test_real_sidecars_roundtrip(tmp_path: Path):
    info = build_cognitive(CHAINS, tmp_path)
    meta = json.loads(Path(info["meta"]).read_text(encoding="utf-8"))
    assert meta["row_kind"] == "pair"
    assert meta["source"] == str(CHAINS)
    loaded = load_jsonl(CHAINS)
    assert sorted(r["pair_id"] for r in loaded) == info["pair_ids"]
