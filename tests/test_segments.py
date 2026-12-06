"""Phase 0 step 3 segmentation (SPEC §11 Phase 0). Behavior-level, corpus-fixture-based."""

from pathlib import Path

from byline.segment.segments import (
    Span,
    build_segments,
    segment_article,
    segment_notes,
    segment_qa,
    segment_verify_interview,
)
from byline.segment.store import query_span, write_jsonl, write_sqlite

CORPUS = Path("corpus/arts-and-culture-feature-pairs")


def _by_id(spans: list[Span], span_id: str) -> Span:
    return next(s for s in spans if s.span_id == span_id)


# --- pair 01 notes (real corpus fixture): ex_015 must match the hand experiment ---


def test_pair01_notes_ex015_matches_hand_experiment():
    text = (CORPUS / "01-interview-kimbell holy sepulcher notes.txt").read_text(encoding="utf-8")
    spans = segment_notes(text, "01", "01-interview-kimbell holy sepulcher notes.txt")
    ex = _by_id(spans, "ex_015")
    assert ex.text.startswith("Sending this stuff as an act of faith")
    assert ex.start_line == 15 and ex.end_line == 15
    assert ex.source_section == "author_shorthand"


def test_pair01_notes_header_and_question_prompt():
    text = (CORPUS / "01-interview-kimbell holy sepulcher notes.txt").read_text(encoding="utf-8")
    spans = segment_notes(text, "01", "f.txt")
    # leading block before first blank line (line 10) is header: lines 1-9
    assert all(s.source_section == "header" for s in spans if s.start_line <= 9)
    # line 12 is an embedded question prompt
    assert _by_id(spans, "ex_012").source_section == "question_prompt"


# --- pair 02 qa (real corpus fixture) ---


def test_pair02_qa_question_and_answer_spans():
    text = (CORPUS / "02-interview-danielle georgiou answers.txt").read_text(encoding="utf-8")
    spans = segment_qa(text, "02", "02-interview-danielle georgiou answers.txt")
    q1 = _by_id(spans, "ex_001")
    assert q1.source_section == "question_prompt"
    assert "unique approach to dance" in q1.text
    a1 = _by_id(spans, "ex_003")  # first answer block starts at line 3
    assert a1.source_section == "qa_answer"
    assert "avant-garde" in a1.text
    # answer block runs to the next question (line 9, a multi-sentence prompt)
    assert a1.start_line == 3 and a1.end_line == 7


def test_qa_plain_questions_without_emdash_segment():
    text = "Where did the idea come from?\nA cool origin story here.\nWhat about next?\nDetails.\n"
    spans = segment_qa(text, "30", "f.txt")
    assert [s.source_section for s in spans] == [
        "question_prompt",
        "qa_answer",
        "question_prompt",
        "qa_answer",
    ]


# --- verify-format fallback ---


def test_verify_fallback_is_line_based_and_flagged():
    text = "Some material.\nMore material.\n"
    spans = segment_verify_interview(text, "30", "f.txt")
    assert len(spans) == 2
    assert all(s.source_section == "unlabeled" for s in spans)
    assert all(s.flags == ["format_uncertain"] for s in spans)


# --- articles (real corpus fixtures) ---


def test_pair01_article_pass008_is_act_of_faith_passage():
    text = (CORPUS / "01-article-a+c_kimbell holy sepulcher.txt").read_text(encoding="utf-8")
    spans = segment_article(text, "01", "01-article-a+c_kimbell holy sepulcher.txt")
    p8 = _by_id(spans, "pass_008")
    assert "act of faith" in p8.text
    assert p8.source_section == "paragraph"
    assert _by_id(spans, "pass_001").source_section == "title"


def test_article_wrapped_paragraph_joins_lines():
    text = (
        "Title line\n\nFirst para ends cleanly.\nSecond para wraps\n"
        "onto a second line.\n\nLast para.\n"
    )
    spans = segment_article(text, "99", "f.txt")
    wrapped = _by_id(spans, "pass_004")
    assert wrapped.text == "Second para wraps onto a second line."
    assert wrapped.start_line == 4 and wrapped.end_line == 5


def test_article_byline_paragraph_labeled():
    text = "Title\n\nBody text.\n\n—LINDSEY WILSON\n"
    spans = segment_article(text, "98", "f.txt")
    assert _by_id(spans, "pass_005").source_section == "byline"
    # "By" + name on separate lines joins and is labeled byline
    text2 = "Title\nBy\nLindsey Wilson\n\nBody.\n"
    spans2 = segment_article(text2, "97", "f.txt")
    assert any(s.source_section == "byline" for s in spans2)


# --- whole-corpus invariants ---


def test_all_pairs_have_both_sides_and_unique_span_ids():
    spans = build_segments(CORPUS)
    by_pair: dict[str, set[str]] = {}
    for s in spans:
        by_pair.setdefault(s.pair_id, set()).add(s.span_id)
        assert s.span_id in f"ex_{s.start_line:03d}" or s.span_id in f"pass_{s.start_line:03d}"
    assert len(by_pair) == 57  # pair 60 removed 2026-12-06 (mispaired, user-approved)
    for pid, ss in by_pair.items():
        pair_spans = [s for s in spans if s.pair_id == pid]
        assert any(s.side == "interview" for s in pair_spans), pid
        assert any(s.side == "article" for s in pair_spans), pid
        assert len(ss) == len([s for s in pair_spans]), f"span_id collision in pair {pid}"


def test_store_roundtrip(tmp_path: Path):
    text = "Title\n\nBody.\n"
    spans = segment_article(text, "96", "f.txt")
    jsonl = tmp_path / "segments.jsonl"
    db = tmp_path / "byline.db"
    assert write_jsonl(spans, jsonl) == 2
    assert write_sqlite(spans, db) == 2
    row = query_span(db, "96", "pass_003")
    assert row is not None and row["text"] == "Body."
    # idempotent rewrite
    write_sqlite(spans, db)
    assert query_span(db, "96", "pass_001")["source_section"] == "title"
