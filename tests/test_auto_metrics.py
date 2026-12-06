"""Tests for byline.eval.auto_metrics — synthetic fixtures, no server, no spaCy
(PLAN step 6). Structural/lexical metrics take parse records directly; the
spaCy path (_parse_default) is exercised only via the pilot run, not here.
"""

import json

import numpy as np
import pytest

from byline.eval import auto_metrics as am
from byline.eval.auto_metrics import (
    efficiency,
    extract_quotes,
    lexical_consistency,
    load_author_signature_profile,
    provenance_integrity,
    quote_accuracy,
    source_fidelity,
    split_sentences,
    structural_similarity,
)

INTERVIEW = (
    "She said the new show felt like flying by the seat of her pants.\n"
    "The venue in Deep Ellum was cramped but loved by the crew.\n"
    "It was an appropriate way to celebrate the anniversary.\n"
)


def tok(i, text, lemma, pos):
    return {"i": i, "text": text, "lemma": lemma, "tag": "NN", "pos": pos, "dep": "dep"}


def rec(sent, tokens):
    return {"sent": sent, "text": " ".join(t["text"] for t in tokens), "tokens": tokens}


def simple_rec(sent, words, pos="NOUN"):
    return rec(sent, [tok(i, w, w.lower(), pos) for i, w in enumerate(words)])


# ------------------------------------------------------------------ quotes


def test_extract_quotes_curly_wins_over_straight():
    text = 'She said \u201cflying by the seat\u201d and "plain words" too.'
    assert extract_quotes(text) == ["flying by the seat"]


def test_extract_quotes_falls_back_to_straight():
    assert extract_quotes('he said "cramped but loved" tonight') == ["cramped but loved"]


def test_quote_accuracy_ladder():
    quotes = [
        "flying by the seat of her pants",  # verbatim substring
        "Flying by the seat of her pants?",  # near-verbatim (case + punct)
        "an appropriate way to celebrate",  # verbatim
        "the light was golden over the trinity river",  # fabricated
    ]
    result = quote_accuracy(quotes, INTERVIEW)
    labels = [q["label"] for q in result["per_quote"]]
    assert labels == ["verbatim", "near_verbatim", "verbatim", "unsupported"]
    assert result["counts"]["unsupported"] == 1
    assert result["verbatim_rate"] == 0.75


def test_quote_accuracy_no_quotes_is_none_rate():
    result = quote_accuracy([], INTERVIEW)
    assert result["n_quotes"] == 0 and result["verbatim_rate"] is None


# ---------------------------------------------------------------- fidelity


def test_source_fidelity_tracks_copied_sentences():
    article = (
        "The venue in Deep Ellum was cramped but loved by the crew. "
        "A wizard hosted a banquet on the moon last Tuesday."
    )
    fid = source_fidelity(article, INTERVIEW)
    assert fid["n_sentences"] == 2
    assert fid["traceable_rate_0.55"] == 0.5
    assert fid["thematic_rate_0.30"] >= 0.5


def test_split_sentences_handles_paragraph_joins():
    assert split_sentences("One. Two!\n\nThree?\nFour.") == ["One.", "Two!", "Three?", "Four."]


# ------------------------------------------------------------- structural


def test_structural_similarity_identical_records():
    recs = [simple_rec(0, ["The", "show", "opens", "friday"])]
    result = structural_similarity(recs, recs)
    assert result["pos_ngram_jaccard"] == 1.0
    assert result["mean_len_gap"] == 0.0
    assert result["length_hist_l1"] == 0.0


def test_structural_similarity_different_shapes():
    gen = [simple_rec(0, ["A", "b", "c", "d"], "NOUN"), simple_rec(1, ["e", "f", "g"], "VERB")]
    ref = [simple_rec(0, ["x"], "ADP")]
    result = structural_similarity(gen, ref)
    assert result["pos_ngram_containment"] == 0.0
    assert result["mean_len_gap"] == pytest.approx(abs((4 + 3) / 2 - 1), abs=0.1)


# ---------------------------------------------------------------- lexical


def _profile_records(with_shared: bool):
    # one sentence repeating a content bigram -> one signature n-gram
    # ("show" is a spaCy stopword — pick verified content words).
    words = (
        ["the", "odd", "gallery", "opens", "the", "odd", "gallery"]
        if with_shared
        else ["quiet", "frames", "hold", "strange", "tiny", "ink", "sketches"]
    )
    return [simple_rec(0, words)]


def test_lexical_consistency_signature_overlap_and_ttr():
    result = lexical_consistency(_profile_records(True), _profile_records(True))
    assert result["signature_containment"] == 1.0
    assert result["signature_jaccard"] == 1.0
    assert result["ttr_gap"] == 0.0
    assert "author_profile_cosine" not in result  # no profile -> key absent


def test_lexical_consistency_disjoint_signatures():
    result = lexical_consistency(_profile_records(True), _profile_records(False))
    assert result["signature_containment"] == 0.0
    assert result["signature_jaccard"] == 0.0


# ---------------------------------------------------------- author profile


def test_author_profile_excludes_holdout_and_normalizes(tmp_path):
    indices = tmp_path / "indices"
    indices.mkdir()
    rows = [
        {"pair_id": "01", "side": "article"},
        {"pair_id": "01", "side": "interview"},  # side excluded
        {"pair_id": "06", "side": "article"},  # holdout excluded
        {"pair_id": "02", "side": "article"},
    ]
    matrix = np.array([[3.0, 0.0], [1.0, 1.0], [9.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    (indices / "signature_ngrams.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    np.save(indices / "signature_ngrams.npy", matrix)
    profile = load_author_signature_profile(indices, {"06"})
    expected = np.array([3.0, 0.0]) + np.array([0.0, 2.0])
    expected = expected / np.linalg.norm(expected)
    assert np.allclose(profile, expected)


def test_author_profile_empty_after_filter_is_none(tmp_path):
    indices = tmp_path / "indices"
    indices.mkdir()
    (indices / "signature_ngrams.json").write_text(
        json.dumps({"rows": [{"pair_id": "06", "side": "article"}]}), encoding="utf-8"
    )
    np.save(indices / "signature_ngrams.npy", np.zeros((1, 4), dtype=np.float32))
    assert load_author_signature_profile(indices, {"06"}) is None


# ------------------------------------------------- efficiency / provenance


GOOD_MANIFEST = {
    "pair_id": "06",
    "condition": "D",
    "generated_at": "2026-12-06T14:52:45+00:00",
    "prompt_sha256": "a" * 64,
    "prompt_tokens": 9475,
    "prompt_token_estimate": 10281,
    "completion_tokens": 1044,
    "latency_s": 13.2,
    "article_file": "article.md",
    "retrieved_pair_ids": ["09", "12"],
    "sections": [
        {"name": "target_interview", "retrieved_pair_ids": []},
        {"name": "neighbor_examples", "retrieved_pair_ids": ["09", "12"]},
    ],
}


def _unit(tmp_path, condition="D", manifest=None, article="Word " * 50):
    unit = tmp_path / "06" / condition
    unit.mkdir(parents=True)
    (unit / "article.md").write_text(article, encoding="utf-8")
    (unit / "manifest.json").write_text(
        json.dumps(manifest if manifest is not None else GOOD_MANIFEST), encoding="utf-8"
    )
    return unit


def test_efficiency_passes_manifest_fields_through():
    result = efficiency(GOOD_MANIFEST, "one two three")
    assert result == {
        "word_count": 3,
        "prompt_tokens": 9475,
        "prompt_token_estimate": 10281,
        "completion_tokens": 1044,
        "latency_s": 13.2,
    }


def test_provenance_integrity_all_ok(tmp_path):
    unit = _unit(tmp_path)
    result = provenance_integrity(unit, "06", "D", {"06", "28"})
    assert result["all_ok"], result["checks"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(retrieved_pair_ids=["09", "28"]),  # holdout leak
        lambda m: m.update(retrieved_pair_ids=["06", "09"]),  # target pair retrieved
        lambda m: m.update(prompt_sha256="short"),
        lambda m: m.update(prompt_tokens=0),
        lambda m: m.update(condition="B"),  # wrong condition
        lambda m: m["sections"][0].update(retrieved_pair_ids=["12"]),
    ],
)
def test_provenance_integrity_catches_failures(tmp_path, mutate):
    manifest = json.loads(json.dumps(GOOD_MANIFEST))
    mutate(manifest)
    unit = _unit(tmp_path, manifest=manifest)
    result = provenance_integrity(unit, "06", "D", {"06", "28"})
    assert not result["all_ok"]
    assert any(not c["ok"] for c in result["checks"])


def test_provenance_integrity_missing_article(tmp_path):
    unit = tmp_path / "06" / "D"
    unit.mkdir(parents=True)
    result = provenance_integrity(unit, "06", "D", set())
    assert not result["all_ok"]
    checks = {c["check"]: c["ok"] for c in result["checks"]}
    assert checks["article_exists"] is False and checks["manifest_exists"] is False


# ------------------------------------------------------------ orchestration


SEGMENTS = [
    {
        "pair_id": "06",
        "span_id": "s0",
        "side": "interview",
        "source_section": "author_shorthand",
        "start_line": 1,
        "text": "She said the new show felt like flying by the seat of her pants.",
    },
    {
        "pair_id": "06",
        "span_id": "s1",
        "side": "article",
        "source_section": "paragraph",
        "start_line": 1,
        "text": "The new show opens Friday at the gallery.",
    },
    {
        "pair_id": "06",
        "span_id": "s2",
        "side": "interview",
        "source_section": "press_header",  # not first-class -> excluded
        "start_line": 2,
        "text": "PRESS: a Conduit Gallery exhibition.",
    },
]

FAKE_PARSE_TEXT = "flying by the seat of her pants new show opens"


def fake_parse(text: str) -> list[dict]:
    words = text.split()
    return [simple_rec(0, words)]


def test_metrics_for_unit_end_to_end(tmp_path):
    _unit(tmp_path, article="She said \u201cflying by the seat of her pants\u201d last night.")
    result = am.metrics_for_unit(
        "06",
        "D",
        gen_dir=tmp_path,
        spans=SEGMENTS,
        holdout={"06"},
        parse_fn=fake_parse,
    )
    assert result["quote_accuracy"]["counts"]["verbatim"] == 1
    assert result["source_fidelity"]["n_sentences"] == 1
    assert result["provenance_integrity"]["all_ok"]
    assert "efficiency" in result and "structural_similarity" in result


def test_run_pair_writes_report(tmp_path):
    gen_dir = tmp_path / "gen"
    _unit(gen_dir, article="Word " * 30)
    segments = tmp_path / "segments.jsonl"
    segments.write_text("\n".join(json.dumps(row) for row in SEGMENTS), encoding="utf-8")
    holdout = tmp_path / "holdout.json"
    holdout.write_text(json.dumps({"pairs": ["06"]}), encoding="utf-8")
    out = tmp_path / "eval" / "06" / "metrics.json"
    report = am.run_pair(
        "06",
        conditions=("D",),
        gen_dir=gen_dir,
        segments_path=segments,
        indices_dir=tmp_path / "missing-indices",  # absent -> author cosine skipped
        holdout_path=holdout,
        out_path=out,
        parse_fn=fake_parse,
    )
    assert out.is_file()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["pair_id"] == "06" and set(saved["units"]) == {"D"}
    assert report["reference_available"] is True
