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
    article_complete: str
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


def byline_verdict(article_text: str) -> tuple[bool, str]:
    """Return (author_confirmed, article_complete verdict).

    ``complete`` requires the byline within the last 3 non-empty lines;
    a byline elsewhere (or missing) yields ``verify``.
    """
    lines = [ln for ln in article_text.splitlines() if ln.strip()]
    found_anywhere = bool(_BYLINE_RE.search(article_text))
    tail = lines[-3:] if lines else []
    found_at_end = any(_BYLINE_RE.search(ln) for ln in tail)
    if found_at_end:
        return True, "complete"
    return found_anywhere, "verify"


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

    fmt = classify_format(interview_text, pair.interview_file)
    author_confirmed, complete = byline_verdict(article_text)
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
        article_complete=complete,
        title_convention=title_convention(article_text),
        held_out=False,
    )

    if fmt == "verify":
        row.audit_flags.append("format_uncertain")
    if not author_confirmed:
        row.audit_flags.append("byline_missing")
    elif complete != "complete":
        row.audit_flags.append("byline_not_at_end")
    if date is None:
        row.audit_flags.append("no_date_in_header")
    return row


def build_manifest(corpus_dir: Path) -> list[ManifestRow]:
    return [build_row(corpus_dir, p) for p in scan_pairs(corpus_dir)]


def summarize(rows: list[ManifestRow]) -> str:
    """Human-readable audit summary for the CLI."""
    from collections import Counter

    fmt = Counter(r.interview_format for r in rows)
    comp = Counter(r.article_complete for r in rows)
    flags = Counter(f for r in rows for f in r.audit_flags)
    lines = [
        f"pairs: {len(rows)}",
        f"formats: {dict(fmt)}",
        f"article_complete: {dict(comp)}",
        f"author_confirmed: {sum(r.author_confirmed for r in rows)}/{len(rows)}",
        f"dates extracted: {sum(r.date is not None for r in rows)}/{len(rows)}",
        f"audit flags: {dict(flags)}",
    ]
    return "\n".join(lines)
