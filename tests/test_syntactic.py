"""Phase 1 Layer 2 syntactic profile (SPEC §3): sentence length, POS sequences,
subordination, active/passive, openings, punctuation, quote-integration idioms.
Synthetic records for unit behavior + real pair-01 parse data when present."""

import json
from pathlib import Path

import pytest

from byline.style.syntactic import build_syntactic_profile

PAIR01_PARSE = Path("data/derived/parse/01-article-a+c_kimbell holy sepulcher.jsonl")


def tok(i, text, lemma, pos, tag="NN", dep="dep"):
    return {"i": i, "text": text, "lemma": lemma, "tag": tag, "pos": pos, "dep": dep}


def rec(sent, text, tokens):
    return {"sent": sent, "text": text, "tokens": tokens}


def test_sentence_length_stats():
    recs = [
        rec(
            0,
            "Gold shines.",
            [tok(0, "Gold", "gold", "NOUN"), tok(1, "shines.", "shine", "VERB", "VBZ", "ROOT")],
        ),
        rec(
            1,
            "Holy treasures make the pilgrimage.",
            [
                tok(0, "Holy", "holy", "PROPN"),
                tok(1, "treasures", "treasure", "NOUN"),
                tok(2, "make", "make", "VERB", "VBP", "ROOT"),
                tok(3, "the", "the", "DET"),
                tok(4, "pilgrimage.", "pilgrimage", "NOUN"),
            ],
        ),
    ]
    p = build_syntactic_profile(recs, pair_id="01", side="article", source="x.txt")
    sl = p["sentence_length"]
    assert sl["mean"] == 3.5  # 2-token + 5-token sentence
    assert sl["min"] == 2 and sl["max"] == 5
    assert sl["buckets"]["1-9"] == 2  # both sentences under 10 tokens


def test_pos_ngrams_and_openers():
    recs = [
        rec(
            0,
            "The gold shines.",
            [
                tok(0, "The", "the", "DET", "DT", "det"),
                tok(1, "gold", "gold", "NOUN", "NN", "nsubj"),
                tok(2, "shines.", "shine", "VERB", "VBZ", "ROOT"),
            ],
        ),
    ]
    p = build_syntactic_profile(recs, pair_id="01", side="article", source="x.txt")
    assert {"text": "DT NN", "count": 1} in p["pos_bigrams"]
    assert p["openings"]["top_words"][0] == ("the", 1)
    assert p["openings"]["top_pos"][0] == ("DET", 1)


def test_subordination_and_passive():
    recs = [
        # "that they made" — relcl (relative clause) + active
        rec(
            0,
            "The objects that they made gleamed.",
            [
                tok(0, "The", "the", "DET", "DT", "det"),
                tok(1, "objects", "object", "NOUN", "NNS", "nsubj"),
                tok(2, "that", "that", "PRON", "WDT", "nommod"),
                tok(3, "they", "they", "PRON", "PRP", "nsubj"),
                tok(4, "made", "make", "VERB", "VBD", "relcl"),
                tok(5, "gleamed.", "gleam", "VERB", "VBD", "acl"),
            ],
        ),
        # passive: "were melted down" (auxpass)
        rec(
            1,
            "The silver was melted down.",
            [
                tok(0, "The", "the", "DET", "DT", "det"),
                tok(1, "silver", "silver", "NOUN", "NN", "nsubjpass"),
                tok(2, "was", "be", "AUX", "VBD", "auxpass"),
                tok(3, "melted", "melt", "VERB", "VBN", "ROOT"),
                tok(4, "down.", "down", "PART", "RP", "prep"),
            ],
        ),
    ]
    p = build_syntactic_profile(recs, pair_id="01", side="article", source="x.txt")
    assert p["subordination"]["subordinate_deps_total"] == 2  # relcl + acl
    assert p["subordination"]["complex_sentences"] == 1
    assert p["voice"]["passive_sentences"] == 1
    assert p["voice"]["sentences_with_verb"] == 2
    assert p["voice"]["passive_ratio"] == 0.5


def test_quote_integration_attribution_before_and_after():
    recs = [
        # attribution before the quote
        rec(
            0,
            "\u201cGold is opulence,\u201d he says.",
            [
                tok(0, "\u201c", "\u201c", "PUNCT", "``", "punct"),
                tok(1, "Gold", "gold", "NOUN", "NNP", "compound"),
                tok(2, "is", "be", "AUX", "VBZ", "ROOT"),
                tok(3, "opulence,", "opulence", "NOUN", "NN", "attr"),
                tok(4, "\u201d", "\u201d", "PUNCT", "''", "punct"),
                tok(5, "he", "he", "PRON", "PRP", "nsubj"),
                tok(6, "says.", "say", "VERB", "VBZ", "ROOT"),
            ],
        ),
        # quote first, inverted attribution after ("says Shackelford" style)
        rec(
            1,
            "\u201cMany items survived,\u201d says Shackelford. \u201cSome were lost.\u201d",
            [
                tok(0, "\u201c", "\u201c", "PUNCT", "``", "punct"),
                tok(1, "Many", "many", "ADJ", "JJ", "amod"),
                tok(2, "items", "item", "NOUN", "NNS", "nsubj"),
                tok(3, "survived,", "survive", "VERB", "VBD", "ROOT"),
                tok(4, "\u201d", "\u201d", "PUNCT", "''", "punct"),
                tok(5, "says.", "say", "VERB", "VBZ", "ROOT"),
                tok(6, "Shackelford", "Shackelford", "PROPN", "NNP", "nsubj"),
                tok(7, "\u201c", "\u201c", "PUNCT", "``", "punct"),
                tok(8, "Some", "some", "PRON", "DT", "nsubj"),
                tok(9, "were", "be", "AUX", "VBD", "auxpass"),
                tok(10, "lost.", "lose", "VERB", "VBN", "ROOT"),
                tok(11, "\u201d", "\u201d", "PUNCT", "''", "punct"),
            ],
        ),
        # attribution word INSIDE the quote must not count as attribution
        rec(
            2,
            "\u201cI say nothing,\u201d she murmured.",
            [
                tok(0, "\u201c", "\u201c", "PUNCT", "``", "punct"),
                tok(1, "I", "I", "PRON", "PRP", "nsubj"),
                tok(2, "say", "say", "VERB", "VBP", "ROOT"),
                tok(3, "nothing,", "nothing", "NOUN", "NN", "dobj"),
                tok(4, "\u201d", "\u201d", "PUNCT", "''", "punct"),
                tok(5, "she", "she", "PRON", "PRP", "nsubj"),
                tok(6, "murmured.", "murmur", "VERB", "VBD", "ROOT"),
            ],
        ),
    ]
    p = build_syntactic_profile(recs, pair_id="01", side="article", source="x.txt")
    qi = p["quote_integration"]
    assert qi["n_sentences_with_quotes"] == 3
    # sentences 0 and 1 both open with the quote, then "he says"
    assert qi["pattern_counts"]["quote_first_attribution"] == 2
    # "say" inside the quote in sentence 2 is ignored (unattributed there)
    assert qi["pattern_counts"]["unattributed"] == 1
    # sentence 0/2 attributions: "says" counted; "say" inside quote in sent 2 ignored
    assert dict(qi["top_attribution_verbs"]).get("say") == 2
    ex = {e["sent"]: e for e in qi["examples"]}
    assert ex[1]["pattern"] == "quote_first_attribution"
    assert ex[1]["n_quotes"] == 2
    assert ex[1]["attributions"][0]["lemma"] == "say"
    assert ex[1]["attributions"][0]["subject"] == "Shackelford"  # lookahead fallback
    assert ex[1]["attributions"][0]["position"] == "after_quote"


def test_quote_integration_unattributed_and_examples_excerpts():
    recs = [
        rec(
            0,
            "\u201cPure gold,\u201d the plaque read.",
            [
                tok(0, "\u201c", "\u201c", "PUNCT", "``", "punct"),
                tok(1, "Pure", "pure", "ADJ", "JJ", "amod"),
                tok(2, "gold,", "gold", "NOUN", "NN", "attr"),
                tok(3, "\u201d", "\u201d", "PUNCT", "''", "punct"),
                tok(4, "the", "the", "DET", "DT", "det"),
                tok(5, "plaque", "plaque", "NOUN", "NN", "nsubj"),
                tok(6, "read.", "read", "VERB", "VBD", "ROOT"),
            ],
        ),
    ]
    p = build_syntactic_profile(recs, pair_id="01", side="article", source="x.txt")
    qi = p["quote_integration"]
    assert qi["pattern_counts"]["unattributed"] == 1
    assert qi["examples"][0]["excerpt"].startswith("\u201cPure gold")


@pytest.mark.skipif(not PAIR01_PARSE.exists(), reason="run `byline parse` first")
def test_pair01_real_profile():
    """Plan step 4 acceptance: quote-integration idioms surface actual
    attributions from pair 01's article; sentence-length stats plausible."""
    records = [json.loads(line) for line in PAIR01_PARSE.read_text().splitlines()]
    p = build_syntactic_profile(
        records, pair_id="01", side="article", source=PAIR01_PARSE.stem + ".txt"
    )
    assert p["n_sentences"] == 33
    # sentence-length stats plausible for feature articles
    sl = p["sentence_length"]
    assert 5 < sl["mean"] < 60
    assert sl["max"] > sl["mean"]  # some long sentences
    # quote-integration: the article is quote-heavy; "he says"/"says Shackelford"
    qi = p["quote_integration"]
    assert qi["n_sentences_with_quotes"] >= 6
    top = dict(qi["top_attribution_verbs"])
    assert top.get("say", 0) >= 4  # "he says" x3, "says Shackelford" x2
    examples = {a["lemma"]: a for e in qi["examples"] for a in e["attributions"]}
    assert examples.get("say", {}).get("subject") in {"he", "Shackelford"}
    # inverted attribution "says Shackelford": subject falls back to lookahead
    subjects = {a["subject"] for e in qi["examples"] for a in e["attributions"]}
    assert "Shackelford" in subjects
    # passives are common in this article ("were melted down", "were safeguarded", ...)
    assert p["voice"]["passive_sentences"] >= 5
    # POS sequences present
    assert p["pos_bigrams"] and p["pos_trigrams"]
