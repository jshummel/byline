"""Phase 1 spaCy parse (SPEC §11): sentence/token JSONL stores. Uses the real model."""

import json

import pytest

from byline.parse.spacy_parse import (
    _parse_meta,
    parse_corpus,
    parse_document,
)


@pytest.fixture(scope="module")
def nlp():
    from byline.parse.spacy_parse import load_model

    return load_model()


SENTENCE = "The Kimbell mounts a show of gilded altarpieces. Critics call it devotional."


def test_parse_document_has_pos_and_deps(nlp):
    records = parse_document(SENTENCE, nlp)
    assert len(records) == 2
    first = records[0]
    assert first["sent"] == 0
    assert first["text"].startswith("The Kimbell")
    toks = first["tokens"]
    assert [t["i"] for t in toks] == list(range(len(toks)))
    # every token carries the fields downstream layers need
    for t in toks:
        assert t["pos"] and t["tag"] and t["dep"] and t["lemma"]
    # a determiner/noun/verb shape shows up somewhere in the sentence pair
    pos_tags = {t["pos"] for r in records for t in r["tokens"]}
    assert {"DET", "NOUN", "VERB"} <= pos_tags
    # every token carries a sentence-relative head index (step 4 addition)
    for r in records:
        for t in r["tokens"]:
            assert 0 <= t["head"] < len(r["tokens"])


def test_parse_document_empty_text(nlp):
    assert parse_document("", nlp) == []
    assert parse_document("   \n\n  ", nlp) == []


def test_parse_corpus_writes_one_jsonl_per_doc(tmp_path, nlp):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "01-interview-notes.txt").write_text("Shorthand line here.\nAnother line.\n")
    (raw / "01-article-a+c_x.txt").write_text(SENTENCE)
    out = tmp_path / "parse"

    summaries = parse_corpus(raw, out)
    assert {s.dest for s in summaries} == {"01-interview-notes.jsonl", "01-article-a+c_x.jsonl"}
    art = [s for s in summaries if s.side == "article"][0]
    assert art.pair_id == "01" and art.n_sentences == 2
    lines = [
        json.loads(x)
        for x in (out / "01-article-a+c_x.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 2
    assert lines[0]["tokens"][0]["text"] == "The"


def test_parse_corpus_is_idempotent(tmp_path, nlp):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "02-article-y.txt").write_text(SENTENCE)
    out = tmp_path / "parse"
    first = parse_corpus(raw, out)
    content = (out / "02-article-y.jsonl").read_bytes()
    again = parse_corpus(raw, out)
    assert [s.n_sentences for s in again] == [s.n_sentences for s in first]
    assert (out / "02-article-y.jsonl").read_bytes() == content


def test_parse_corpus_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_corpus(tmp_path / "nope", tmp_path / "parse")


def test_parse_corpus_empty_dir_raises(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with pytest.raises(ValueError, match="no .txt files"):
        parse_corpus(raw, tmp_path / "parse")


def test_parse_meta_rejects_bad_filenames():
    assert _parse_meta("07-interview-x.txt") == ("07", "interview")
    assert _parse_meta("07-article-x.txt") == ("07", "article")
    with pytest.raises(ValueError):
        _parse_meta("no-prefix.txt")
    with pytest.raises(ValueError):
        _parse_meta("07-mystery-x.txt")
