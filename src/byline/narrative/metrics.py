"""Phase 3 — deterministic narrative metrics (SPEC §11 step 12, docs/PLAN.md step 2).

Computes measured quantities for one article — pacing curve (tokens per paragraph),
quote density, sentence counts, opening/final sentence — from segments.jsonl +
the parse JSONL in data/derived/parse/. No LLM, no statistics invented: sentence→
paragraph assignment is ordered greedy matching (both sides are in document order),
and unmatched sentences are counted, never silently dropped.

Title/byline spans are excluded from paragraph metrics (title also guards
lede-as-title: a "title" span over 200 chars is a lede, LESSONS 2026-12-05).
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from byline.narrative.schema import NarrativeMetrics

TITLE_CHAR_LIMIT = 200  # same guard as style/lexical.py (real headlines here are ≤117)
QUOTE_MARKS = ("“", "”", '"')
# Paired quote spans, same definition as style/syntactic.py (SPEC §3 L2 quote idiom):
# a sentence "has a quote" when it contains a complete “ … ” or " … " pair —
# not a lone stray quote character (pair 01: 8 paired-quote sentences, not 14).
QUOTE_PAIR_RE = re.compile('“[^”]*”|"[^"]*"')


def _norm(text: str) -> str:
    """Whitespace-collapsed, quote-folded comparison form."""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2018", "'").replace("\u2019", "'")
    return re.sub(r"\s+", " ", t).strip()


def has_quote(sentence: str) -> bool:
    return bool(QUOTE_PAIR_RE.search(sentence))


def article_paragraph_spans(segments: list[dict]) -> list[dict]:
    """Article paragraph spans in document order (title/byline excluded)."""
    return sorted(
        (s for s in segments if s["side"] == "article" and s["source_section"] == "paragraph"),
        key=lambda s: s["start_line"],
    )


def article_title(segments: list[dict]) -> tuple[str | None, bool]:
    """(title, suspected_lede). Title spans over TITLE_CHAR_LIMIT are ledes (30/84/85)."""
    spans = [s for s in segments if s["side"] == "article" and s["source_section"] == "title"]
    if not spans:
        return None, False
    text = spans[0]["text"].strip()
    if len(text) > TITLE_CHAR_LIMIT:
        return None, True
    return text, False


def load_parse_sentences(parse_dir: Path, source_file: str) -> list[dict]:
    """Parse records for a corpus file (segments `source_file` → <stem>.jsonl)."""
    stem = Path(source_file).stem
    path = Path(parse_dir) / f"{stem}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"parse file not found: {path}")
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def norm_core(text: str, excluded: set[str]) -> str:
    """Normalized sentence text with trailing title/byline blocks removed.

    spaCy glues the byline onto the final sentence (pair 01: '…else in the
    world."\\n\\nLINDSEY WILSON'); for matching, strip excluded suffixes in
    normalized space — the result is only ever used for containment tests.
    """
    n = _norm(text)
    changed = True
    while changed:
        changed = False
        for ex in excluded:
            if ex and n != ex and n.endswith(ex):
                n = n[: len(n) - len(ex)].strip()
                changed = True
    return n


def assign_sentences_to_paragraphs(
    paragraphs: list[dict],
    sentences: list[dict],
    excluded: set[str] | None = None,
) -> tuple[list[list[dict]], int]:
    """Containment assignment in document order. Returns (per-paragraph lists, unmatched).

    A sentence belongs to a paragraph when its normalized core text is a substring
    of the paragraph's normalized text. Paragraphs are filled in order; within each
    paragraph, sentences are consumed in order. Sentences no paragraph contains
    (e.g. a lede stored as the title span, pairs 30/84/85) count as unmatched.
    """
    excluded = excluded or set()
    result: list[list[dict]] = [[] for _ in paragraphs]
    norm_paras = [_norm(p["text"]) for p in paragraphs]
    remaining = list(range(len(sentences)))
    for i, norm_para in enumerate(norm_paras):
        still = []
        for k in remaining:
            if norm_core(sentences[k].get("text", ""), excluded) in norm_para:
                result[i].append(sentences[k])
            else:
                still.append(k)
        remaining = still
    return result, len(remaining)


def classify_opening(sentence: str) -> str:
    """Deterministic opening-strategy heuristic (quote/question/statement)."""
    s = sentence.strip()
    if s.startswith(QUOTE_MARKS):
        return "quoted_speech"
    if s.endswith("?"):
        return "question"
    return "statement"


def classify_conclusion(sentence: str) -> str:
    """Deterministic conclusion-type heuristic (quote/question/statement close)."""
    s = sentence.strip()
    if has_quote(s):
        return "quoted_close"
    if s.endswith("?"):
        return "question_close"
    return "statement_close"


def compute_metrics(
    pair: str,
    *,
    segments_path: Path = Path("data/derived/segments.jsonl"),
    parse_dir: Path = Path("data/derived/parse"),
) -> dict:
    """All deterministic narrative quantities for one article.

    Returns {paragraph_spans, title, suspected_lede, metrics, opening_strategy,
    conclusion_type}. Raises FileNotFoundError when segments/parse data are missing.
    """
    rows = [
        json.loads(line)
        for line in Path(segments_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    segments = [r for r in rows if r["pair_id"] == pair]
    if not segments:
        raise FileNotFoundError(f"pair {pair} not in {segments_path}")

    paragraphs = article_paragraph_spans(segments)
    if not paragraphs:
        raise ValueError(f"pair {pair}: no article paragraph spans")
    title, suspected_lede = article_title(segments)

    article_rows = [s for s in segments if s["side"] == "article"]
    source_file = article_rows[0]["source_file"]
    sentences = load_parse_sentences(parse_dir, source_file)

    # Title/byline text is excluded from paragraph matching (spaCy glues the
    # byline onto the final sentence; real titles are not paragraphs). A lede
    # stored as the title span (30/84/85) is likewise not a paragraph span.
    excluded = {
        _norm(s["text"]) for s in article_rows if s["source_section"] in {"title", "byline"}
    }
    prose = [s for s in sentences if norm_core(s.get("text", ""), excluded) not in excluded]
    para_sents, unmatched = assign_sentences_to_paragraphs(paragraphs, prose, excluded)

    token_counts, quote_counts, sent_counts = [], [], []
    for sents in para_sents:
        token_counts.append(sum(len(s["tokens"]) for s in sents))
        quote_counts.append(sum(1 for s in sents if has_quote(s.get("text", ""))))
        sent_counts.append(len(sents))

    total_sents = sum(sent_counts)
    total_tokens = sum(token_counts)
    total_quotes = sum(quote_counts)

    def _display(text: str) -> str:
        """Raw text with trailing title/byline blocks removed (byline display)."""
        t = text.rstrip()
        changed = True
        while changed:
            changed = False
            for s in article_rows:
                if s["source_section"] in {"title", "byline"}:
                    ex = s["text"].strip()
                    if ex and t != ex and t.endswith(ex):
                        t = t[: len(t) - len(ex)].rstrip()
                        changed = True
        return t.strip()

    opening_sentence = _display(prose[0].get("text", "")) if prose else None
    final_sentence = _display(prose[-1].get("text", "")) if prose else None

    metrics = NarrativeMetrics(
        n_paragraphs=len(paragraphs),
        paragraph_token_counts=token_counts,
        paragraph_quote_counts=quote_counts,
        paragraph_sentence_counts=sent_counts,
        sentence_token_mean=round(total_tokens / total_sents, 1) if total_sents else 0.0,
        quote_sentence_ratio=round(total_quotes / total_sents, 3) if total_sents else 0.0,
        n_unmatched_sentences=unmatched,
        opening_sentence=opening_sentence,
        final_sentence=final_sentence,
    )
    return {
        "paragraph_spans": [p["span_id"] for p in paragraphs],
        "title": title,
        "suspected_lede": suspected_lede,
        "metrics": metrics,
        "opening_strategy": classify_opening(opening_sentence or ""),
        "conclusion_type": classify_conclusion(final_sentence or ""),
    }
