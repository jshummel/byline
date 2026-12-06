"""Tests for narrative/metrics.py — synthetic fixtures + real pair-01 acceptance."""

import json
from pathlib import Path

import pytest

from byline.narrative.metrics import (
    article_paragraph_spans,
    article_title,
    assign_sentences_to_paragraphs,
    classify_conclusion,
    classify_opening,
    compute_metrics,
    has_quote,
)

SEGS = Path("data/derived/segments.jsonl")
PARSE = Path("data/derived/parse")


def _seg(span_id, side, section, text, line, pair="99", src="99-article-x.txt"):
    return {
        "span_id": span_id,
        "pair_id": pair,
        "side": side,
        "source_file": src,
        "start_line": line,
        "end_line": line,
        "source_section": section,
        "text": text,
        "flags": [],
    }


def _sent(text, n_tokens):
    return {"sent": 0, "text": text, "tokens": [{"i": i} for i in range(n_tokens)]}


# --- pure helpers ---------------------------------------------------------------


def test_has_quote_smart_and_straight():
    assert has_quote("He said \u201chello\u201d.")
    assert has_quote('He said "hello".')
    assert not has_quote("No quotes here.")


def test_classify_opening():
    assert classify_opening("\u201cHello,\u201d he says.") == "quoted_speech"
    assert classify_opening("Ever wonder why?") == "question"
    assert classify_opening("The Sun King loved opulence.") == "statement"


def test_classify_conclusion():
    assert classify_conclusion("\u201cWorth it,\u201d she says.") == "quoted_close"
    assert classify_conclusion("Is that not the point?") == "question_close"
    assert classify_conclusion("The show goes on.") == "statement_close"


def test_title_guard_lede_as_title():
    segs = [_seg("pass_001", "article", "title", "L" * 250, 1)]
    assert article_title(segs) == (None, True)
    segs = [_seg("pass_001", "article", "title", "A Prayer in Gold: ...", 1)]
    assert article_title(segs) == ("A Prayer in Gold: ...", False)
    assert article_title([_seg("pass_003", "article", "paragraph", "x", 3)]) == (None, False)


def test_paragraph_spans_exclude_title_byline_sorted():
    segs = [
        _seg("pass_019", "article", "byline", "LINDSEY WILSON", 19),
        _seg("pass_004", "article", "paragraph", "b", 4),
        _seg("pass_003", "article", "paragraph", "a", 3),
        _seg("pass_001", "article", "title", "T", 1),
        _seg("ex_001", "interview", "header", "h", 1, src="99-interview-x.txt"),
    ]
    assert [s["span_id"] for s in article_paragraph_spans(segs)] == ["pass_003", "pass_004"]


def test_assign_sentences_ordered_and_unmatched_counted():
    paras = [{"text": "First para says alpha beta."}, {"text": "Second para gamma delta."}]
    sents = [
        _sent("First para says alpha beta.", 5),
        _sent("Second para gamma delta.", 4),
        _sent("Orphan sentence nowhere.", 4),
    ]
    result, unmatched = assign_sentences_to_paragraphs(paras, sents)
    assert [len(r) for r in result] == [1, 1]
    assert unmatched == 1


# --- synthetic end-to-end via compute_metrics ----------------------------------


def _write_fixture(tmp_path, pair="99"):
    seg_rows = [
        _seg("pass_001", "article", "title", "A Title: A Subtitle", 1, pair),
        _seg(
            "pass_003",
            "article",
            "paragraph",
            "If there\u2019s one thing she knew, it was gold.",
            3,
            pair,
        ),
        _seg(
            "pass_004",
            "article",
            "paragraph",
            "\u201cIt is prayer,\u201d he says. Gold is faith.",
            4,
            pair,
        ),
        _seg("pass_005", "article", "paragraph", "Still worth the pilgrimage.", 5, pair),
        _seg("pass_019", "article", "byline", "LINDSEY WILSON", 19, pair),
        _seg(
            "ex_001",
            "interview",
            "author_shorthand",
            "gold, faith",
            5,
            pair,
            src=f"{pair}-interview-x notes.txt",
        ),
    ]
    seg_path = tmp_path / "segments.jsonl"
    seg_path.write_text("\n".join(json.dumps(r) for r in seg_rows) + "\n")
    parse_dir = tmp_path / "parse"
    parse_dir.mkdir()
    sents = [
        _sent("A Title: A Subtitle", 5),
        _sent("If there\u2019s one thing she knew, it was gold.", 10),
        _sent("\u201cIt is prayer,\u201d he says.", 5),
        _sent("Gold is faith.", 3),
        _sent("Still worth the pilgrimage.", 4),
        _sent("LINDSEY WILSON", 2),
    ]
    (parse_dir / f"{pair}-article-x.jsonl").write_text(
        "\n".join(json.dumps(s) for s in sents) + "\n"
    )
    return seg_path, parse_dir


def test_compute_metrics_synthetic(tmp_path):
    seg_path, parse_dir = _write_fixture(tmp_path)
    out = compute_metrics("99", segments_path=seg_path, parse_dir=parse_dir)
    m = out["metrics"]
    assert out["title"] == "A Title: A Subtitle"
    assert not out["suspected_lede"]
    assert m.n_paragraphs == 3
    assert m.paragraph_token_counts == [10, 8, 4]
    assert m.paragraph_quote_counts == [0, 1, 0]
    assert m.quote_sentence_ratio == pytest.approx(1 / 4, abs=0.001)  # 4 prose sents, 1 quoted
    assert m.opening_sentence.startswith("If there") and "one thing" in m.opening_sentence
    assert m.final_sentence == "Still worth the pilgrimage."
    assert out["opening_strategy"] == "statement"
    assert out["conclusion_type"] == "statement_close"
    assert m.n_unmatched_sentences == 0


def test_compute_metrics_pair_missing(tmp_path):
    seg_path, parse_dir = _write_fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        compute_metrics("404", segments_path=seg_path, parse_dir=parse_dir)


# --- real-corpus acceptance (pair 01, skip if derived data absent) -------------


@pytest.mark.skipif(not SEGS.exists() or not PARSE.exists(), reason="derived data not generated")
def test_pair01_matches_syntactic_layer_findings():
    out = compute_metrics("01")
    m = out["metrics"]
    # Phase 1 step 4 findings for pair 01's article: 32 sentences, 8 quoted,
    # mean 30.2 tokens/sentence; lede opens "If there's one thing Louis XIV…"
    assert m.n_unmatched_sentences == 0
    assert m.paragraph_sentence_counts and sum(m.paragraph_sentence_counts) == 32
    assert sum(m.paragraph_quote_counts) == 8
    assert m.sentence_token_mean == pytest.approx(30.2, abs=0.5)
    assert "Louis XIV" in (m.opening_sentence or "")
    assert (out["title"] or "").startswith("A Prayer in Gold")


@pytest.mark.skipif(not SEGS.exists() or not PARSE.exists(), reason="derived data not generated")
def test_lede_as_title_pairs_have_no_title():
    # Their lede lines are stored as title spans (>200 chars → suspected_lede);
    # the lede sentences match no paragraph span, so they surface as unmatched
    # instead of being silently dropped into a paragraph.
    for pair in ("30", "84", "85"):
        out = compute_metrics(pair)
        assert out["title"] is None and out["suspected_lede"]
        m = out["metrics"]
        assert m.n_paragraphs > 0
        assert sum(m.paragraph_token_counts) > 0  # paragraphs did get sentences
        assert 0 < m.n_unmatched_sentences <= 4  # just the lede region
