"""Phase 1 — Layer 1 lexical style profile (SPEC §3 Layer 1, §11 Phase 1 step 5).

Deterministic, model-free: consumes ONLY spaCy parse records (the JSONL written
by ``byline parse``) plus the document title from segments. No LLM, no raw-byte
heuristics (docs/PLAN.md Phase 1 approach).

Attributes extracted (SPEC §3 Layer 1):
- vocabulary complexity / lexical diversity: TTR, hapaxes ratio, mean token length
- word frequency & distribution: top content words
- preferred verbs/adjectives: lemma frequency by coarse POS
- characteristic expressions: repeated content n-grams (signature n-grams, count>=2)
- formality/conversational markers: contractions, person pronouns, formal connectives
- title-pattern structure: the "Metaphor: literal" convention (colon split)

Figurative-language/metaphor detection beyond the title convention is NOT here
(doesn't survive a deterministic-only constraint; revisit in Phase 3+ if needed).
"""

from __future__ import annotations

import re
from pathlib import Path

from spacy.lang.en import English

# Static data from spaCy's English defaults — no model load, fully deterministic.
STOPWORDS = frozenset(w.lower() for w in English.Defaults.stop_words)

_FORMAL_CONNECTIVES = frozenset(
    {"therefore", "furthermore", "moreover", "however", "thus", "additionally", "nevertheless"}
)

_APOSTROPHES = ("'", "\u2019")

_WORD_RE = re.compile(r"^[a-z][a-z'-]*$")


def _is_content(word: str) -> bool:
    """Content word for frequency/n-gram purposes: alphabetic, not a stopword."""
    w = word.lower()
    return bool(_WORD_RE.match(w)) and w not in STOPWORDS


# Real actx headlines run up to ~117 chars; a "title" this long is a lede
# paragraph from a file with no title line (pairs 30/84/85). Guard against it.
_MAX_TITLE_LEN = 200


def _title_pattern(title: str | None) -> dict:
    """The a+c 'Metaphor: literal' convention: colon splits figurative | literal."""
    if not title:
        return {"title": None, "convention": "no_title"}
    if len(title) > _MAX_TITLE_LEN:
        return {"title": None, "convention": "no_title", "suspected_lede": True}
    if ":" in title:
        metaphor, literal = title.split(":", 1)
        return {
            "title": title,
            "convention": "metaphor_colon_literal",
            "metaphor_part": metaphor.strip(),
            "literal_part": literal.strip(),
        }
    return {"title": title, "convention": "flat"}


def build_lexical_profile(
    records: list[dict],
    *,
    pair_id: str,
    side: str,
    source: str,
    title: str | None = None,
) -> dict:
    """Lexical profile from parse records (one dict per sentence, see spacy_parse).

    ``records`` come from ``data/derived/parse/<doc>.jsonl``; token dicts must
    carry text/lemma/pos (POS+dep validated by ``byline parse``).
    """
    tokens = [t for rec in records for t in rec["tokens"]]
    words = [t["text"] for t in tokens]
    content = [w for w in words if _is_content(w)]

    lowered = [w.lower() for w in words]
    type_counts: dict[str, int] = {}
    for w in lowered:
        if _is_content(w):
            type_counts[w] = type_counts.get(w, 0) + 1
    n_content_types = len(type_counts)
    n_content = len(content)

    # preferred verbs / adjectives (lemmas, coarse POS)
    verbs: dict[str, int] = {}
    adjectives: dict[str, int] = {}
    for t in tokens:
        lemma = t["lemma"].lower()
        if t["pos"] == "VERB" and _is_content(lemma):
            verbs[lemma] = verbs.get(lemma, 0) + 1
        elif t["pos"] == "ADJ" and _is_content(lemma):
            adjectives[lemma] = adjectives.get(lemma, 0) + 1

    # signature n-grams: repeated content-token sequences (n=2,3) within the doc
    ngram_counts: dict[tuple, int] = {}
    for rec in records:
        stream = [t["lemma"].lower() for t in rec["tokens"] if _is_content(t["text"])]
        for n in (2, 3):
            for i in range(len(stream) - n + 1):
                gram = tuple(stream[i : i + n])
                ngram_counts[gram] = ngram_counts.get(gram, 0) + 1
    signature = [
        {"n": len(gram), "text": " ".join(gram), "count": c}
        for gram, c in ngram_counts.items()
        if c >= 2
    ]
    signature.sort(key=lambda g: (-g["count"], -g["n"], g["text"]))

    # formality / conversational markers
    contractions = sum(
        1 for w in words if any(a in w for a in _APOSTROPHES) and _WORD_RE.match(w.lower())
    )
    first_person = second_person = formal_connectives = 0
    for t in tokens:
        lemma = t["lemma"].lower()
        if t["pos"] == "PRON":
            if lemma in {"i", "we"}:
                first_person += 1
            elif lemma == "you":
                second_person += 1
        if lemma in _FORMAL_CONNECTIVES:
            formal_connectives += 1

    alpha_lengths = [len(w) for w in words if w.isalpha()]
    hapaxes = sum(1 for c in type_counts.values() if c == 1)

    return {
        "layer": "lexical",
        "pair_id": pair_id,
        "side": side,
        "source": source,
        "n_sentences": len(records),
        "n_tokens": len(tokens),
        "n_content_tokens": n_content,
        "n_content_types": n_content_types,
        "ttr": round(n_content_types / n_content, 4) if n_content else 0.0,
        "hapaxes_ratio": round(hapaxes / n_content_types, 4) if n_content_types else 0.0,
        "mean_token_length": round(sum(alpha_lengths) / len(alpha_lengths), 2)
        if alpha_lengths
        else 0.0,
        "top_words": sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:40],
        "top_verbs": sorted(verbs.items(), key=lambda kv: (-kv[1], kv[0]))[:20],
        "top_adjectives": sorted(adjectives.items(), key=lambda kv: (-kv[1], kv[0]))[:20],
        "signature_ngrams": signature[:40],
        "formality": {
            "contractions": contractions,
            "first_person": first_person,
            "second_person": second_person,
            "formal_connectives": formal_connectives,
        },
        "title_pattern": _title_pattern(title),
    }


def load_titles(segments_path: Path) -> dict[str, str]:
    """pair_id → title text, from segments.jsonl spans with source_section == 'title'."""
    import json

    titles: dict[str, str] = {}
    with segments_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("source_section") == "title":
                titles[r["pair_id"]] = r["text"]
    return titles
