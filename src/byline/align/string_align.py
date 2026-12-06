"""String alignment: interview field-note lines ↔ article passages (SPEC §4.2).

Method: character 5-gram inverted index for candidate retrieval, then
SequenceMatcher coverage (matched chars / excerpt chars) for quality.
Deterministic, no LLM. Validated against pair-01 hand alignments
(experiments/pair01-hand-experiment/alignment_001.jsonl).

Quality ladder (coverage = fraction of the excerpt's characters that
appear in matched blocks):
  verbatim       normalized excerpt is a substring of the passage
  near_verbatim  coverage >= 0.85
  paraphrase     coverage >= 0.55
  thematic       coverage >= 0.30 (candidate only; LLM confirms or rejects)

Tiers (SPEC §4.2): verbatim/near_verbatim are string-verified evidence
-> author_documented; paraphrase/thematic are heuristic claims
-> model_inferred until a human or stronger check confirms.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

MIN_NGRAM = 5
COVERAGE_THRESHOLDS = [("near_verbatim", 0.85), ("paraphrase", 0.55), ("thematic", 0.30)]
MAX_PER_EXCERPT = 3

# First-class interview spans (LESSONS 2026-12-05): shorthand + QA answers;
# press boilerplate (header) / question prompts are not editorial acts.
# side is interview|article; source_section carries the fine-grained role.
FIRST_CLASS_SECTIONS = {"author_shorthand", "qa_answer"}
ARTICLE_SECTIONS = {"paragraph", "title"}


def normalize_for_match(text: str) -> str:
    """Casefold, unify unicode quotes/dashes, collapse whitespace."""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\u2019", "'").replace("\u2018", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2013", "-").replace("\u2014", "-")
    t = re.sub(r"\s+", " ", t)
    return t.casefold().strip()


def char_ngrams(text: str, n: int = MIN_NGRAM) -> set[str]:
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


@dataclass
class Alignment:
    pair_id: str
    excerpt_id: str
    excerpt: str
    source_section: str
    passage_id: str
    match: str  # verbatim | near_verbatim | paraphrase | thematic
    tier: str  # author_documented | model_inferred
    confidence: float  # coverage ratio, 0-1


def load_spans(jsonl: Path) -> list[dict]:
    return [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]


def classify(coverage: float, is_substring: bool) -> str | None:
    if is_substring:
        return "verbatim"
    for label, floor in COVERAGE_THRESHOLDS:
        if coverage >= floor:
            return label
    return None


def coverage_of(excerpt: str, passage: str) -> tuple[float, bool]:
    """(coverage, substring) of excerpt in passage, both normalized."""
    a, b = normalize_for_match(excerpt), normalize_for_match(passage)
    if not a or not b:
        return 0.0, False
    sm = SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(blk.size for blk in sm.get_matching_blocks())
    return matched / len(a), a in b


def align_pair(spans: list[dict]) -> list[Alignment]:
    """Best alignments for one pair. Candidate retrieval via 5-gram index."""
    excerpts = [s for s in spans if s["source_section"] in FIRST_CLASS_SECTIONS]
    passages = [s for s in spans if s["source_section"] in ARTICLE_SECTIONS]

    # inverted index: 5-gram -> passage indices
    index: dict[str, list[int]] = {}
    norm_passages = []
    for i, p in enumerate(passages):
        np = normalize_for_match(p["text"])
        norm_passages.append(np)
        for g in char_ngrams(np):
            index.setdefault(g, []).append(i)

    alignments: list[Alignment] = []
    for ex in excerpts:
        ne = normalize_for_match(ex["text"])
        candidates: set[int] = set()
        for g in char_ngrams(ne):
            candidates.update(index.get(g, []))
        scored: list[tuple[str, float, bool]] = []
        for i in candidates:
            cov, sub = coverage_of(ne, norm_passages[i])
            label = classify(cov, sub)
            if label:
                scored.append((label, cov, sub, i))
        # sort: quality ladder first, then coverage
        order = {"verbatim": 0, "near_verbatim": 1, "paraphrase": 2, "thematic": 3}
        scored.sort(key=lambda t: (order[t[0]], -t[1]))
        seen_passages: set[str] = set()
        n = 0
        for label, cov, _sub, i in scored:
            if passages[i]["span_id"] in seen_passages:
                continue
            seen_passages.add(passages[i]["span_id"])
            alignments.append(
                Alignment(
                    pair_id=ex["pair_id"],
                    excerpt_id=ex["span_id"],
                    excerpt=ex["text"],
                    source_section=ex.get("source_section", ""),
                    passage_id=passages[i]["span_id"],
                    match=label,
                    tier=(
                        "author_documented"
                        if label in ("verbatim", "near_verbatim")
                        else "model_inferred"
                    ),
                    confidence=round(cov, 3),
                )
            )
            n += 1
            if n >= MAX_PER_EXCERPT:
                break
    return alignments


def align_corpus(segments_jsonl: Path) -> dict[str, list[Alignment]]:
    """All pairs keyed by pair_id (holdout pairs included: alignment != extraction)."""
    by_pair: dict[str, list[dict]] = {}
    for s in load_spans(segments_jsonl):
        by_pair.setdefault(s["pair_id"], []).append(s)
    return {pid: align_pair(spans) for pid, spans in sorted(by_pair.items())}


def write_alignments(alignments: dict[str, list[Alignment]], out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for pid in sorted(alignments):
            for a in alignments[pid]:
                f.write(json.dumps(asdict(a), ensure_ascii=False) + "\n")
                n += 1
    return n
