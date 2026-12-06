"""Phase 1 Layer 1 lexical profile (SPEC §3): TTR, verbs/adj, signature n-grams,
formality markers, 'Metaphor: literal' title detection. Synthetic records for
unit behavior + real pair-01 parse data when present."""

import json
from pathlib import Path

import pytest

from byline.style.lexical import build_lexical_profile, load_titles
from byline.style.store import profile_path, write_profile

TOL = 5e-5  # module rounds ratios to 4 decimals

PAIR01_PARSE = Path("data/derived/parse/01-article-a+c_kimbell holy sepulcher.jsonl")


def tok(text, lemma, pos, tag="NN", dep="dep"):
    return {"i": 0, "text": text, "lemma": lemma, "tag": tag, "pos": pos, "dep": dep}


def rec(sent, tokens):
    return {"sent": sent, "text": " ".join(t["text"] for t in tokens), "tokens": tokens}


def test_ttr_and_hapaxes_ratio():
    # "gold gold silver" + "church": types {gold, silver, church}, tokens 4, hapaxes 2
    recs = [
        rec(
            0,
            [
                tok("Gold", "gold", "NOUN"),
                tok("gold", "gold", "NOUN"),
                tok("silver", "silver", "NOUN"),
            ],
        ),
        rec(1, [tok("The", "the", "DET"), tok("church", "church", "NOUN")]),
    ]
    p = build_lexical_profile(recs, pair_id="01", side="article", source="x.txt")
    assert p["n_content_tokens"] == 4
    assert p["n_content_types"] == 3
    assert p["ttr"] == pytest.approx(3 / 4, abs=TOL)
    assert p["hapaxes_ratio"] == pytest.approx(2 / 3, abs=TOL)
    assert ["the", "det"] not in p["top_words"]  # stopwords excluded


def test_top_verbs_and_adjectives_use_lemmas():
    recs = [
        rec(
            0, [tok("transforms", "transform", "VERB", "VBZ"), tok("golden", "golden", "ADJ", "JJ")]
        ),
        rec(1, [tok("transformed", "transform", "VERB", "VBD"), tok("gold", "gold", "NOUN", "NN")]),
    ]
    p = build_lexical_profile(recs, pair_id="01", side="article", source="x.txt")
    assert p["top_verbs"][0] == ["transform", 2] or p["top_verbs"][0] == ("transform", 2)
    assert dict(p["top_adjectives"]) == {"golden": 1}


def test_signature_ngrams_need_repetition():
    recs = [
        rec(
            0,
            [
                tok("Holy", "holy", "PROPN"),
                tok("Sepulcher", "sepulcher", "PROPN"),
                tok("gold", "gold", "NOUN"),
            ],
        ),
        rec(
            1,
            [
                tok("Holy", "holy", "PROPN"),
                tok("Sepulcher", "sepulcher", "PROPN"),
                tok("gold", "gold", "NOUN"),
            ],
        ),
    ]
    p = build_lexical_profile(recs, pair_id="01", side="article", source="x.txt")
    grams = {g["text"]: g for g in p["signature_ngrams"]}
    assert grams["holy sepulcher"]["count"] == 2
    assert grams["holy sepulcher gold"]["count"] == 2  # trigram of same stream
    assert "rare silks" not in grams  # never repeated


def test_formality_markers():
    recs = [
        rec(
            0,
            [
                tok("It's", "it", "PRON", "PRP"),
                tok("we", "we", "PRON", "PRP"),
                tok("don't", "do", "VERB", "VBP"),
                tok("you", "you", "PRON", "PRP"),
                tok("Therefore", "therefore", "ADV", "RB"),
            ],
        )
    ]
    p = build_lexical_profile(recs, pair_id="01", side="article", source="x.txt")
    f = p["formality"]
    assert f["contractions"] == 2  # It's, don't
    assert f["first_person"] == 1  # we ("it" is third person)
    assert f["second_person"] == 1
    assert f["formal_connectives"] == 1


def test_title_pattern_metaphor_colon_literal():
    recs = [rec(0, [tok("Title", "title", "NOUN")])]
    p = build_lexical_profile(
        recs,
        pair_id="01",
        side="article",
        source="x.txt",
        title="A Prayer in Gold: Holy treasures make the pilgrimage",
    )
    tp = p["title_pattern"]
    assert tp["convention"] == "metaphor_colon_literal"
    assert tp["metaphor_part"] == "A Prayer in Gold"
    assert tp["literal_part"] == "Holy treasures make the pilgrimage"


def test_title_pattern_lede_guard():
    """A 'title' that is really a lede paragraph (no title line in the file) is rejected."""
    recs = [rec(0, [tok("Title", "title", "NOUN")])]
    lede = "The hot-button issue of casting has recently received a lot of ink. " * 8
    assert len(lede) > 200
    p = build_lexical_profile(recs, pair_id="85", side="article", source="x.txt", title=lede)
    tp = p["title_pattern"]
    assert tp["convention"] == "no_title"
    assert tp["title"] is None
    assert tp["suspected_lede"] is True


def test_title_pattern_flat_and_missing():
    recs = [rec(0, [tok("Title", "title", "NOUN")])]
    p = build_lexical_profile(
        recs, pair_id="01", side="article", source="x.txt", title="Flat Title"
    )
    assert p["title_pattern"]["convention"] == "flat"
    p2 = build_lexical_profile(recs, pair_id="01", side="interview", source="x.txt")
    assert p2["title_pattern"]["convention"] == "no_title"


def test_write_profile_path_convention(tmp_path):
    p = {"layer": "lexical", "pair_id": "01", "side": "article"}
    assert profile_path(tmp_path, p).name == "01-article-lexical.json"
    out = write_profile({**p, "ttr": 0.5}, tmp_path)
    assert json.loads(out.read_text())["ttr"] == 0.5


@pytest.mark.skipif(not PAIR01_PARSE.exists(), reason="run `byline parse` first")
def test_pair01_real_profile():
    """Plan step 3 acceptance: pair-01 profile has TTR, top verbs/adj, signature
    n-grams, and the 'Metaphor: literal' title detected."""
    records = [json.loads(line) for line in PAIR01_PARSE.read_text().splitlines()]
    titles = load_titles(Path("data/derived/segments.jsonl"))
    p = build_lexical_profile(
        records,
        pair_id="01",
        side="article",
        source=PAIR01_PARSE.stem + ".txt",
        title=titles.get("01"),
    )
    assert p["n_sentences"] == 33
    assert 0.0 < p["ttr"] < 1.0
    assert p["top_verbs"] and p["top_adjectives"]
    # title convention detected
    assert p["title_pattern"]["convention"] == "metaphor_colon_literal"
    assert "prayer in gold" in p["title_pattern"]["metaphor_part"].lower()
    # gold-domain vocabulary surfaces (the article's signature lexicon)
    top = dict(p["top_words"])
    assert top.get("gold", 0) >= 5
    # signature n-grams include a repeated content phrase
    assert any(g["count"] >= 2 for g in p["signature_ngrams"])
