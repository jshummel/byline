"""Phase 0 manifest heuristics (SPEC §11 Phase 0). Behavior-level, fixture-based."""

from byline.ingest.manifest import (
    Pair,
    build_row,
    byline_position,
    classify_format,
    extract_date,
    scan_pairs,
    title_convention,
    truncation_verdict,
)

NOTES_TEXT = """George Shackelford, Kimbell deputy director
1-6-26
The Holy Sepulcher exhibition notes
Myth and this: very rare, amazing to see them anywhere
Sending this stuff as an act of faith
A prayer in gold
"""

QA_TEXT = """—You have such a unique approach to dance. How would you describe your style?
I enjoy making dance works which combine avant-garde staging ideas with pedestrian movement.
—What was the inspiration for the piece? How did it come about?
The company has a history of presenting original works focusing on issues that matter.
—What can visitors expect from this showing?
They will see landscapes as well as migratory birds in a new body of work.
"""


def test_classify_notes_by_filename():
    assert classify_format(NOTES_TEXT, "01-interview-kimbell notes.txt") == "notes"


def test_classify_qa_by_question_density():
    assert classify_format(QA_TEXT, "02-interview-danielle georgiou answers.txt") == "qa"


def test_zero_question_interview_file_is_notes():
    text = (
        "TITAS Charles interview 6/25/21\n\nMomix, alice is US premiere\n\nShorthand note line.\n"
    )
    assert classify_format(text, "74-interview-titas charles interview 6.txt") == "notes"


def test_classify_verify_when_ambiguous():
    # 1 question line: too few for qa, too many for the zero-question notes rule
    text = "Some unstructured material.\nDo you have a question?\nMore text here.\nA third line.\n"
    assert classify_format(text, "07-interview-mystery.txt") == "verify"


def test_byline_position_classes():
    assert byline_position("Body.\n\nMore body.\n\n— LINDSEY WILSON\n") == "at_end"
    assert byline_position("— LINDSEY WILSON\n\nBody one.\nBody two.\nBody three.\n") == "in_body"
    assert byline_position("Body of the article.\n") == "missing"


def test_truncation_verdict_checks_final_line():
    assert truncation_verdict("Body.\n\nA clean closing quote.”\n") == "not_truncated"
    assert truncation_verdict("Body.\n\nand then the text just stops") == "verify"
    assert truncation_verdict("") == "verify"


def test_extract_date_from_header():
    assert extract_date(NOTES_TEXT) == "1-6-26"
    assert extract_date("No dates here\nat all\n") is None


def test_title_convention():
    assert title_convention("A Prayer in Gold: Holy treasures arrive\n") == "subtitle"
    assert title_convention("Flat Title Without Colon\n") == "flat"


def test_scan_pairs_groups_by_prefix_and_raises_on_unpaired(tmp_path):
    (tmp_path / "01-interview-a notes.txt").write_text("x")
    (tmp_path / "01-article-a.txt").write_text("y")
    (tmp_path / "03-interview-b.txt").write_text("z")  # no article
    pairs = None
    try:
        scan_pairs(tmp_path)
    except ValueError as e:
        assert "03" in str(e)
    else:
        raise AssertionError("expected ValueError for unpaired prefix")
    (tmp_path / "03-article-b.txt").write_text("w")
    pairs = scan_pairs(tmp_path)
    assert [p.pair_id for p in pairs] == ["01", "03"]
    assert pairs[0].section == "a+c"


def test_build_row_end_to_end(tmp_path):
    (tmp_path / "01-interview-k notes.txt").write_text(NOTES_TEXT)
    article = "Headline: subtitle here\n\nBody.\n\n— LINDSEY WILSON\n"
    (tmp_path / "01-article-k.txt").write_text(article)
    row = build_row(tmp_path, Pair("01", "01-interview-k notes.txt", "01-article-k.txt"))
    assert row.pair_id == "01"
    assert row.interview_format == "notes"
    assert row.byline_position == "at_end"
    assert row.truncation == "not_truncated"
    assert row.author_confirmed is True
    assert row.date == "1-6-26"
    assert row.held_out is False
    assert row.audit_flags == []


def test_human_verdicts_override_heuristics(tmp_path):
    """Pairs in HUMAN_FORMAT_VERDICTS get the confirmed class, not the heuristic."""
    from byline.ingest.manifest import HUMAN_FORMAT_VERDICTS

    pid = next(iter(HUMAN_FORMAT_VERDICTS))
    # A 1-question file would classify as ``verify`` heuristically
    (tmp_path / f"{pid}-interview-mystery.txt").write_text(
        "Some material.\nDo you have a question?\nMore text.\nA fourth line.\n"
    )
    (tmp_path / f"{pid}-article-x.txt").write_text("Head.\n\nBody ends clean.\n")
    row = build_row(tmp_path, Pair(pid, f"{pid}-interview-mystery.txt", f"{pid}-article-x.txt"))
    assert row.interview_format == HUMAN_FORMAT_VERDICTS[pid]
