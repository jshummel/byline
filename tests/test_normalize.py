"""Phase 1 normalize (SPEC §8): BOM strip + LF endings + manifest. Fixture-based."""

import pytest

from byline.ingest.normalize import (
    normalize_bytes,
    normalize_corpus,
    write_normalized,
)


def test_normalize_bytes_strips_bom():
    cleaned, had_bom, had_crlf = normalize_bytes(b"\xef\xbb\xbfhello\n")
    assert cleaned == b"hello\n"
    assert had_bom is True
    assert had_crlf is False


def test_normalize_bytes_converts_crlf_and_lone_cr():
    cleaned, _, had_crlf = normalize_bytes(b"a\r\nb\rc\n")
    assert cleaned == b"a\nb\nc\n"
    assert had_crlf is True


def test_normalize_bytes_leaves_clean_utf8_untouched():
    raw = "em—dash “smart” quote\nsecond line\n".encode()
    cleaned, had_bom, had_crlf = normalize_bytes(raw)
    assert cleaned == raw
    assert (had_bom, had_crlf) == (False, False)


def test_normalize_bytes_rejects_invalid_utf8():
    with pytest.raises(ValueError, match="not valid UTF-8"):
        normalize_bytes(b"\xff\xfe bad bytes")


def test_normalize_corpus_preserves_names_and_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "01-interview-x.txt").write_bytes(b"\xef\xbb\xbfnotes\r\nline two\r\n")
    (corpus / "01-article-x.txt").write_text("clean text\n")
    out = tmp_path / "raw"

    rows = normalize_corpus(corpus, out)
    assert [r.source_path for r in rows] == ["01-article-x.txt", "01-interview-x.txt"]
    assert [r.dest_path for r in rows] == [r.source_path for r in rows]  # no renames
    assert rows[1].had_bom and rows[1].had_crlf
    assert not rows[0].had_bom and not rows[0].had_crlf
    assert not out.exists()  # normalize_corpus does not write


def test_write_normalized_end_to_end(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    original = b"\xef\xbb\xbfpair 01 notes\r\nsmart \u201cquotes\u201d survive\r\n"
    src = corpus / "01-interview-x.txt"
    src.write_bytes(original)
    out = tmp_path / "raw"

    rows, n = write_normalized(corpus, out)
    assert n == 1
    assert (
        out / "01-interview-x.txt"
    ).read_bytes() == b"pair 01 notes\nsmart \u201cquotes\u201d survive\n"
    # corpus untouched
    assert src.read_bytes() == original
    # manifest row round-trips
    assert rows[0].dest_path == "01-interview-x.txt"
    assert rows[0].had_bom and rows[0].had_crlf


def test_write_normalized_is_idempotent(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "02-article-y.txt").write_bytes(b"body\r\n")
    out = tmp_path / "raw"
    write_normalized(corpus, out)
    first = (out / "02-article-y.txt").read_bytes()
    rows, n = write_normalized(corpus, out)  # second run must succeed
    assert n == 1
    assert (out / "02-article-y.txt").read_bytes() == first


def test_normalize_corpus_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        normalize_corpus(tmp_path / "nope", tmp_path / "raw")


def test_normalize_corpus_empty_dir_raises(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no files"):
        normalize_corpus(empty, tmp_path / "raw")
