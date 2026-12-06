"""Phase 1 — Layer 2 syntactic style profile (SPEC §3 Layer 2, §11 step 6).

Deterministic, model-free: consumes ONLY the spaCy parse records (JSONL written
by ``byline parse``). No LLM, no transformer features (docs/PLAN.md Phase 1).

Attributes extracted (SPEC §3 Layer 2):
- POS sequences: top POS-tag bigrams/trigrams over sentence token streams
- sentence-length distribution: mean/median/min/max/stdev + coarse buckets (rhythm proxy)
- subordination: frequency of subordinate-clause deps (relcl/advcl/ccomp/acl/xcomp/csubj),
  complex-sentence share
- active/passive: passive detection via the ``auxpass`` dependency (approximate —
  PLAN risk); ratio against sentences that contain a finite-ish verb
- sentence-opening patterns: top opening words + opening POS, question share
- punctuation patterns: commas/semicolons/colons/dashes/parens per sentence
- **quote-integration idiom** (the corpus priority pattern): direct quotes located
  via smart/straight double quotes; attribution verbs ("says," "points out,"
  "insists," ...) detected ONLY outside quote spans; each quoted sentence gets a
  pattern label (attribution before/after/around the quote) and the attribution
  lemma+subject is recorded. Subject is a nearest-preceding PRON/PROPN guess
  (parse records carry dep but no head pointers).
"""

from __future__ import annotations

import re
import statistics
from collections import Counter

# Direct quotes: smart (“ … ”) or straight (" … ") double quotes, non-greedy.
_QUOTE_RE = re.compile(r'[\u201c"]([^\u201d"]*)[\u201d"]')

_WORD_RE = re.compile(r"[a-z']+")

_SUB_DEPS = frozenset({"relcl", "advcl", "ccomp", "acl", "xcomp", "csubj"})

# Attribution verb lemmas (the "quote-integration idiom" vocabulary) and the
# surface forms we accept for them. Detection is lemma-normalized by form map.
_ATTR_FORMS: dict[str, set[str]] = {
    "say": {"say", "says", "said", "saying"},
    "point": {"point", "points", "pointed"},
    "note": {"note", "notes", "noted"},
    "add": {"add", "adds", "added"},
    "state": {"state", "states", "stated"},
    "explain": {"explain", "explains", "explained"},
    "stress": {"stress", "stresses", "stressed"},
    "insist": {"insist", "insists", "insisted"},
    "reveal": {"reveal", "reveals", "revealed"},
    "argue": {"argue", "argues", "argued"},
    "claim": {"claim", "claims", "claimed"},
    "observe": {"observe", "observes", "observed"},
    "report": {"report", "reports", "reported"},
    "acknowledge": {"acknowledge", "acknowledges", "acknowledged"},
    "concede": {"concede", "concedes", "conceded"},
    "recall": {"recall", "recalls", "recalled"},
    "remark": {"remark", "remarks", "remarked"},
    "describe": {"describe", "describes", "described"},
    "tell": {"tell", "tells", "told"},
    "write": {"write", "writes", "wrote"},
    "continue": {"continue", "continues", "continued"},
    "confirm": {"confirm", "confirms", "confirmed"},
    "admit": {"admit", "admits", "admitted"},
    "counter": {"counter", "counters", "countered"},
}
_FORM_TO_LEMMA: dict[str, str] = {
    form: lemma for lemma, forms in _ATTR_FORMS.items() for form in forms
}

_LENGTH_BUCKETS = ((1, 9), (10, 19), (20, 29), (30, None))


def _quote_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _QUOTE_RE.finditer(text)]


def _segments(text: str, spans: list[tuple[int, int]]) -> list[tuple[bool, str, int]]:
    """Split sentence text into (is_quote, segment_text, start_offset) pieces."""
    out: list[tuple[bool, str, int]] = []
    pos = 0
    for start, end in spans:
        if start > pos:
            out.append((False, text[pos:start], pos))
        out.append((True, text[start:end], start))
        pos = end
    if pos < len(text):
        out.append((False, text[pos:], pos))
    return out


def _lemmas_in(segment: str) -> list[tuple[str, str]]:
    """(lemma, surface form) for attribution verbs appearing in a text segment."""
    hits = []
    for m in _WORD_RE.finditer(segment.lower()):
        lemma = _FORM_TO_LEMMA.get(m.group(0))
        if lemma:
            hits.append((lemma, m.group(0)))
    return hits


def _subject_guess(tokens: list[dict], upto: int) -> str | None:
    """Nearest preceding PRON/PROPN within 4 tokens; falls back to the next
    PRON/PROPN within 3 tokens (inverted attribution, 'says Shackelford')."""
    for j in range(upto - 1, max(upto - 5, -1), -1):
        if tokens[j]["pos"] in {"PRON", "PROPN"}:
            return tokens[j]["text"]
    for j in range(upto + 1, min(upto + 4, len(tokens))):
        if tokens[j]["pos"] in {"PRON", "PROPN"}:
            return tokens[j]["text"]
    return None


def _find_token(tokens: list[dict], form: str) -> int | None:
    """Position (list index, not the global 'i') of the first token matching a form."""
    form_l = form.lower()
    for pos, t in enumerate(tokens):
        if form_l in (w.lower() for w in _WORD_RE.findall(t["text"])):
            return pos
    return None


def _quote_analysis(records: list[dict]) -> dict:
    """Quote-integration idiom: attributions around direct quotes (SPEC §3 L2)."""
    quoted: list[dict] = []
    pattern_counts: Counter[str] = Counter()
    attr_lemmas: Counter[str] = Counter()

    for rec in records:
        text = rec.get("text") or ""
        spans = _quote_spans(text)
        if not spans:
            continue
        # before/after the first quote span; dedup by lemma within the sentence
        pre_attrs: dict[str, str] = dict(_lemmas_in(text[: spans[0][0]]))
        post_attrs: dict[str, str] = {}
        first_start = spans[0][0]
        for is_quote, seg, start in _segments(text, spans):
            if is_quote or start < first_start:
                continue  # quote text and the pre segment are handled separately
            for lemma, form in _lemmas_in(seg):
                post_attrs.setdefault(lemma, form)
        for lemma in pre_attrs:
            attr_lemmas[lemma] += 1
        for lemma in post_attrs:
            if lemma not in pre_attrs:
                attr_lemmas[lemma] += 1

        if pre_attrs:
            pattern = "attribution_around" if post_attrs else "attribution_before"
        elif post_attrs:
            opens_with_quote = text.lstrip().startswith(("\u201c", '"'))
            pattern = "quote_first_attribution" if opens_with_quote else "attribution_after"
        else:
            pattern = "unattributed"
        pattern_counts[pattern] += 1

        merged = {**post_attrs, **pre_attrs}  # pre wins on duplicates
        attributions = []
        for lemma, form in merged.items():
            pos = _find_token(rec["tokens"], form)
            position = "before_quote" if lemma in pre_attrs else "after_quote"
            anchor = pos if pos is not None else len(rec["tokens"])
            attributions.append(
                {
                    "lemma": lemma,
                    "form": form,
                    "position": position,
                    "subject": _subject_guess(rec["tokens"], anchor),
                }
            )
        quoted.append(
            {
                "sent": rec["sent"],
                "pattern": pattern,
                "n_quotes": len(spans),
                "attributions": attributions,
                "excerpt": text[:80],
            }
        )

    return {
        "n_sentences_with_quotes": len(quoted),
        "pattern_counts": dict(pattern_counts),
        "top_attribution_verbs": attr_lemmas.most_common(10),
        "examples": quoted[:25],
    }


def build_syntactic_profile(
    records: list[dict],
    *,
    pair_id: str,
    side: str,
    source: str,
    title: str | None = None,
) -> dict:
    """Syntactic (Layer 2) profile from parse records (see spacy_parse JSONL)."""
    n_sentences = len(records)
    lengths = [len(rec["tokens"]) for rec in records]

    # POS sequences (Level A): tag bigrams/trigrams across sentence streams
    bigrams: Counter[tuple] = Counter()
    trigrams: Counter[tuple] = Counter()
    for rec in records:
        tags = [t["tag"] for t in rec["tokens"]]
        bigrams.update(zip(tags, tags[1:], strict=False))
        trigrams.update(tuple(tags[i : i + 3]) for i in range(len(tags) - 2))

    # subordination
    sub_total = 0
    complex_sentences = 0
    max_clauses = 0
    for rec in records:
        n_sub = sum(1 for t in rec["tokens"] if t["dep"] in _SUB_DEPS)
        sub_total += n_sub
        if n_sub:
            complex_sentences += 1
        max_clauses = max(max_clauses, n_sub)

    # active / passive (auxpass dep — approximate; PLAN risk)
    passive = 0
    with_verb = 0
    for rec in records:
        toks = rec["tokens"]
        if not any(t["pos"] == "VERB" for t in toks):
            continue
        with_verb += 1
        if any(t["dep"] == "auxpass" for t in toks):
            passive += 1

    # sentence openings
    opener_words: Counter[str] = Counter()
    opener_pos: Counter[str] = Counter()
    questions = 0
    for rec in records:
        toks = rec["tokens"]
        if toks:
            opener_words[toks[0]["text"].lower()] += 1
            opener_pos[toks[0]["pos"]] += 1
        if (rec.get("text") or "").rstrip().endswith("?"):
            questions += 1

    # punctuation patterns
    punct = Counter()
    for rec in records:
        text = rec.get("text") or ""
        punct["comma"] += text.count(",")
        punct["semicolon"] += text.count(";")
        punct["colon"] += text.count(":")
        punct["em_dash"] += text.count("\u2014")
        punct["en_dash"] += text.count("\u2013")
        punct["parens"] += text.count("(") + text.count(")")
        punct["quote"] += len(_quote_spans(text)) * 2

    buckets = {}
    for lo, hi in _LENGTH_BUCKETS:
        label = f"{lo}-{hi}" if hi else f"{lo}+"
        buckets[label] = sum(1 for n in lengths if n >= lo and (hi is None or n <= hi))

    return {
        "layer": "syntactic",
        "pair_id": pair_id,
        "side": side,
        "source": source,
        "n_sentences": n_sentences,
        "n_tokens": sum(lengths),
        "sentence_length": {
            "mean": round(statistics.fmean(lengths), 2) if lengths else 0.0,
            "median": statistics.median(lengths) if lengths else 0,
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "stdev": round(statistics.stdev(lengths), 2) if len(lengths) > 1 else 0.0,
            "buckets": buckets,
        },
        "pos_bigrams": [{"text": " ".join(g), "count": c} for g, c in bigrams.most_common(20)],
        "pos_trigrams": [{"text": " ".join(g), "count": c} for g, c in trigrams.most_common(20)],
        "subordination": {
            "subordinate_deps_total": sub_total,
            "complex_sentences": complex_sentences,
            "complex_ratio": round(complex_sentences / n_sentences, 4) if n_sentences else 0.0,
            "max_clauses_in_sentence": max_clauses,
        },
        "voice": {
            "passive_sentences": passive,
            "sentences_with_verb": with_verb,
            "passive_ratio": round(passive / with_verb, 4) if with_verb else 0.0,
        },
        "openings": {
            "top_words": opener_words.most_common(10),
            "top_pos": opener_pos.most_common(),
            "questions": questions,
            "question_ratio": round(questions / n_sentences, 4) if n_sentences else 0.0,
        },
        "punctuation_per_doc": dict(punct),
        "quote_integration": _quote_analysis(records),
    }
