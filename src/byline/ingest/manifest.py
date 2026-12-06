"""Phase 0 — pair inventory and data-quality pass (SPEC §11 Phase 0, steps 1-2).

Deterministic only: no LLM, no spaCy. Fields that cannot be extracted with
high confidence get the literal value ``"verify"`` plus an audit flag, rather
than a guess (honesty rule: the manifest must not assert what it did not check).

Corpus contract: ``corpus/arts-and-culture-feature-pairs`` is READ-ONLY (SPEC §8).
This module never writes there; the manifest goes to ``data/derived/``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

AUTHOR = "Lindsey Wilson"

# Date shapes seen in notes headers: "1-6-26", "9-17-25", "3-10-25", "8-7-25"
_DATE_RE = re.compile(r"\b\d{1,2}-\d{1,2}-\d{2,4}\b")
_MONTH_DAY_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b"
)
# Byline, tolerant of case and the "— LINDSEY WILSON" decoration (docs/LESSONS.md)
_BYLINE_RE = re.compile(r"lindsey\s+wilson", re.IGNORECASE)
# "Name notes", "Name interview" style header lines
_NOTES_HEADER_RE = re.compile(r"(?i)\bnotes\b")
_QUESTION_RE = re.compile(r"\?\s*$")
# Sentence/quote-ending punctuation; a final line lacking these may be truncated
_TERMINAL_RE = re.compile(r"[.!?…'\"”’)\u2019]")

# Human-confirmed verdicts (review: outputs/review-phase0-flags.md, user-confirmed
# 2026-12-05). Format: the 4 ``verify`` interviews are question-prompted/narrative
# shorthand notes (read in full; no answers-only file). Authorship: pairs 13/26/47/
# 68/83 bylines verified on artsandculturetx.com (web search 2026-12-05); pairs
# 84/85 confirmed by user from the actx ``_wilson`` filename convention.
HUMAN_FORMAT_VERDICTS = {"30": "notes", "50": "notes", "55": "notes", "58": "notes"}
HUMAN_AUTHOR_CONFIRMED = {"13", "26", "47", "68", "83", "84", "85"}


@dataclass
class Pair:
    """One interview→article pair, located by its shared NN- filename prefix."""

    pair_id: str
    interview_file: str
    article_file: str

    @property
    def section(self) -> str:
        return "actx" if "actx" in self.article_file else "a+c"


@dataclass
class ManifestRow:
    pair_id: str
    section: str
    author: str
    author_confirmed: bool
    interviewee: str | None
    interview_file: str
    article_file: str
    interview_format: str
    date: str | None
    venue: str | None
    exhibition: str | None
    article_words: int
    byline_position: str  # at_end | in_body | missing
    truncation: str  # not_truncated | verify (heuristic can't confirm)
    title_convention: str
    held_out: bool
    audit_flags: list[str] = field(default_factory=list)


def scan_pairs(corpus_dir: Path) -> list[Pair]:
    """Group corpus files into pairs by NN- prefix. Raises if a prefix lacks either side."""
    interviews: dict[str, str] = {}
    articles: dict[str, str] = {}
    for p in sorted(corpus_dir.iterdir()):
        m = re.match(r"^(\d+)-(interview|article)-", p.name)
        if not m:
            continue
        prefix, kind = m.groups()
        (interviews if kind == "interview" else articles)[prefix] = p.name
    missing = set(interviews) ^ set(articles)
    if missing:
        raise ValueError(f"unpaired prefixes: {sorted(missing)}")
    return [
        Pair(pair_id=k, interview_file=interviews[k], article_file=articles[k])
        for k in sorted(interviews)
    ]


def classify_format(interview_text: str, filename: str) -> str:
    """Heuristic interview-format class: ``qa`` | ``notes`` | ``verify``.

    Q&A detection: >=3 question lines AND >=8% of non-empty lines are questions.
    Notes detection: filename or a header line says "notes"; also zero-question
    files whose name says "interview" (transcripts essentially always contain '?',
    so a question-free 'interview' file is interview-shaped notes).
    Anything else is ``verify`` (flagged for human review, not guessed).
    """
    lines = [ln for ln in interview_text.splitlines() if ln.strip()]
    questions = sum(1 for ln in lines if _QUESTION_RE.search(ln))
    if lines and questions >= 3 and questions / len(lines) >= 0.08:
        return "qa"
    lower = filename.lower()
    if "notes" in lower or (lines and _NOTES_HEADER_RE.search(lines[0])):
        return "notes"
    if questions == 0 and "interview" in lower:
        return "notes"
    return "verify"


def byline_position(article_text: str) -> str:
    """Where the author byline sits: ``at_end`` (last 3 lines), ``in_body``, ``missing``."""
    lines = [ln for ln in article_text.splitlines() if ln.strip()]
    tail = lines[-3:] if lines else []
    if any(_BYLINE_RE.search(ln) for ln in tail):
        return "at_end"
    if _BYLINE_RE.search(article_text):
        return "in_body"
    return "missing"


def truncation_verdict(article_text: str) -> str:
    """Heuristic truncation check: does the last non-empty line end cleanly?

    ``not_truncated`` requires terminal punctuation on the final line; otherwise
    ``verify`` (flagged for human review — the manifest must not assert truncation
    it did not confirm). 2026-12-05 review: all previously flagged pairs pass.
    """
    lines = [ln for ln in article_text.splitlines() if ln.strip()]
    # a trailing byline line says nothing about truncation; judge the prose before it
    while lines and _BYLINE_RE.search(lines[-1]):
        lines.pop()
    if not lines:
        return "verify"
    return "not_truncated" if _TERMINAL_RE.search(lines[-1]) else "verify"


def extract_date(interview_text: str) -> str | None:
    """First date-like token in the first 6 lines (notes headers carry them early)."""
    head = "\n".join(interview_text.splitlines()[:6])
    m = _DATE_RE.search(head) or _MONTH_DAY_RE.search(head)
    return m.group(0) if m else None


def title_convention(article_text: str) -> str:
    """Structural title classes only: ``subtitle`` (colon) vs ``flat``.

    Semantic convention labeling (e.g. metaphor:literal) is a later editorial pass.
    """
    first = next((ln for ln in article_text.splitlines() if ln.strip()), "")
    return "subtitle" if ":" in first else "flat"


def build_row(corpus_dir: Path, pair: Pair) -> ManifestRow:
    interview_text = (corpus_dir / pair.interview_file).read_text(encoding="utf-8")
    article_text = (corpus_dir / pair.article_file).read_text(encoding="utf-8")

    fmt = HUMAN_FORMAT_VERDICTS.get(
        pair.pair_id, classify_format(interview_text, pair.interview_file)
    )
    position = byline_position(article_text)
    truncation = truncation_verdict(article_text)
    author_confirmed = position != "missing" or pair.pair_id in HUMAN_AUTHOR_CONFIRMED
    date = extract_date(interview_text)

    row = ManifestRow(
        pair_id=pair.pair_id,
        section=pair.section,
        author=AUTHOR,
        author_confirmed=author_confirmed,
        # name/role patterns vary too much to extract safely (LESSONS: name variants)
        interviewee="verify",
        interview_file=pair.interview_file,
        article_file=pair.article_file,
        interview_format=fmt,
        date=date,
        # venue/exhibition need reading, not regexing; Phase 2 human/LLM pass
        venue="verify",
        exhibition="verify",
        article_words=len(article_text.split()),
        byline_position=position,
        truncation=truncation,
        title_convention=title_convention(article_text),
        held_out=False,
    )

    if fmt == "verify":
        row.audit_flags.append("format_uncertain")
    if position == "missing":
        row.audit_flags.append("byline_missing")
    elif position == "in_body":
        row.audit_flags.append("byline_not_at_end")
    if truncation == "verify":
        row.audit_flags.append("truncation_uncertain")
    if date is None:
        row.audit_flags.append("no_date_in_header")
    return row


def build_manifest(corpus_dir: Path) -> list[ManifestRow]:
    return [build_row(corpus_dir, p) for p in scan_pairs(corpus_dir)]


def summarize(rows: list[ManifestRow]) -> str:
    """Human-readable audit summary for the CLI."""
    from collections import Counter

    fmt = Counter(r.interview_format for r in rows)
    trunc = Counter(r.truncation for r in rows)
    pos = Counter(r.byline_position for r in rows)
    flags = Counter(f for r in rows for f in r.audit_flags)
    lines = [
        f"pairs: {len(rows)}",
        f"formats: {dict(fmt)}",
        f"byline_position: {dict(pos)}",
        f"truncation: {dict(trunc)}",
        f"author_confirmed: {sum(r.author_confirmed for r in rows)}/{len(rows)}",
        f"dates extracted: {sum(r.date is not None for r in rows)}/{len(rows)}",
        f"audit flags: {dict(flags)}",
    ]
    return "\n".join(lines)
