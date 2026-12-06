"""Phase 0 step 3 — format-adaptive segmentation with stable span IDs (SPEC §11).

Deterministic, stdlib-only. Span IDs follow the pair-01 hand-experiment
convention: ``ex_NNN`` / ``pass_NNN`` where NNN is the source **start line**
(``ex_015`` ↔ interview line 15, ``pass_008`` ↔ article line 8). IDs are unique
per pair only — query with (pair_id, span_id), never span_id alone.

Segmentation rules (docs/PLAN.md, Phase 0 step 3):
- qa interviews: question-prompt lines (see ``_is_question_line`` for the
  conservative rule) are ``question_prompt`` excerpts; the following non-empty
  block up to the next question is one ``qa_answer`` excerpt. Lines before the
  first question are ``header``. Misclassifications are possible in both
  directions; an answer mistaken for a prompt only loses prompt exclusion, it
  never loses content (the text still lives in a span).
- notes interviews: each non-empty line is one excerpt. The leading block
  before the first blank line is ``header`` (this can over-include pasted
  press copy — press_boilerplate detection is a Phase 2 semantic pass, and
  mislabels here are structural only). Lines ending in "?" are
  ``question_prompt``; everything else is ``author_shorthand``.
- verify-format interviews: line-based fallback, ``unlabeled`` sections,
  ``format_uncertain`` flag (pairs 30/50/55/58) — flagged, not skipped.
- articles: first non-empty line is ``title`` (when more lines follow);
  wrapped lines join the paragraph they continue (a line ends a paragraph
  when it ends with sentence punctuation); a paragraph whose text matches the
  byline pattern (incl. a bare "By" + name join) is labeled ``byline``.
  Everything else is ``paragraph``.

The corpus is READ-ONLY (SPEC §8); this module only reads from it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from byline.ingest.manifest import HUMAN_FORMAT_VERDICTS, classify_format, scan_pairs

# Line ends a paragraph when it ends with sentence punctuation (incl. quotes).
_PARA_END_RE = re.compile(r'[.!?…\u201d"\u2019\')\]]\s*$')
_QUESTION_RE = re.compile(r"\?\s*$")
_BYLINE_RE = re.compile(r"lindsey\s+wilson", re.IGNORECASE)
_BARE_BY_RE = re.compile(r"(?i)^by$")
# Question lines can run past the "?" ("—Can I get a bio? Feel free to use
# bullet points."), so also match interrogative-first lines. have/has/had are
# excluded: "I have been threatening..." is an answer, not a question.
_INTERROGATIVE_FIRST_RE = re.compile(
    r"(?i)^(what|when|where|why|how|who|whom|whose|which|is|are|was|were|"
    r"do|does|did|can|could|shall|should|will|would|may|might|must)\b"
)
# After the interrogative word, a real question inverts subject and auxiliary
# ("When did...", "How has..."). "When I created..." / "How cool would it be..."
# are answers that happen to start with an interrogative word.
_AUX_AFTER_QWORD_RE = re.compile(
    r"(?i)^(?:what|when|where|why|how|who|whom|whose|which)\s+"
    r"(?:did|does|do|is|are|was|were|has|have|had|can|could|shall|should|"
    r"will|would|may|might|must|sort|kind|type)\b"
)
_NUMBERED_Q_RE = re.compile(r"^\d+\.\s")


@dataclass
class Span:
    """One segment: an interview excerpt or an article passage."""

    span_id: str
    pair_id: str
    side: str  # "interview" | "article"
    source_file: str
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive (== start_line for single-line spans)
    source_section: str
    text: str
    flags: list[str] = field(default_factory=list)


def _join_block(lines: list[tuple[int, str]]) -> str:
    return " ".join(text for _, text in lines)


def segment_qa(text: str, pair_id: str, source_file: str) -> list[Span]:
    """Q&A interview: question lines + answer blocks (see module docstring)."""
    spans: list[Span] = []
    pending: list[tuple[int, str]] = []  # non-empty lines awaiting an answer span

    def flush() -> None:
        nonlocal pending
        if pending:
            start, end = pending[0][0], pending[-1][0]
            section = "header" if not spans else "qa_answer"
            spans.append(
                Span(
                    span_id=f"ex_{start:03d}",
                    pair_id=pair_id,
                    side="interview",
                    source_file=source_file,
                    start_line=start,
                    end_line=end,
                    source_section=section,
                    text=_join_block(pending),
                )
            )
            pending = []

    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if _is_question_line(stripped):
            flush()
            spans.append(
                Span(
                    span_id=f"ex_{lineno:03d}",
                    pair_id=pair_id,
                    side="interview",
                    source_file=source_file,
                    start_line=lineno,
                    end_line=lineno,
                    source_section="question_prompt",
                    text=stripped,
                )
            )
        else:
            pending.append((lineno, stripped))
    flush()
    return spans


def _is_question_line(stripped: str) -> bool:
    """Q&A question-prompt line (stricter than notes: answer lines sometimes end
    in a rhetorical '?', so a trailing '?' alone is not enough).

    A line is a question prompt when it is:
    1. dash-prefixed ("—", "--", "~~—") and contains a '?';
    2. a numbered list prompt ("4. What was ...");
    3. interrogative-first-word AND the first '?' precedes any sentence end
       ("When did join SMU?" is a prompt; "When I created the work, ... died.
       Was it hard?" is an answer);
    4. a short fragment (<= 10 words) ending in '?' ("First time at carter?").
    """
    if stripped.lstrip("~").startswith(("\u2014", "-")) and "?" in stripped:
        return True
    if _NUMBERED_Q_RE.match(stripped) and "?" in stripped:
        return True
    has_q = "?" in stripped
    if has_q and _AUX_AFTER_QWORD_RE.match(stripped):
        q = stripped.find("?")
        dot = stripped.find(". ")
        if dot == -1 or q < dot:
            return True
    return has_q and _QUESTION_RE.search(stripped) and len(stripped.split()) <= 10


def segment_notes(text: str, pair_id: str, source_file: str) -> list[Span]:
    """Notes interview: one excerpt per non-empty line, structural labels."""
    spans: list[Span] = []
    lines = text.splitlines()
    # Header = leading block before the first blank line (may over-include
    # pasted press copy; see module docstring).
    header_end = len(lines)
    for i, line in enumerate(lines):
        if not line.strip():
            header_end = i  # lines[:header_end] are the leading block
            break
    for lineno, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped:
            continue
        if lineno <= header_end:
            section = "header"
        elif _QUESTION_RE.search(stripped):
            section = "question_prompt"
        else:
            section = "author_shorthand"
        spans.append(
            Span(
                span_id=f"ex_{lineno:03d}",
                pair_id=pair_id,
                side="interview",
                source_file=source_file,
                start_line=lineno,
                end_line=lineno,
                source_section=section,
                text=stripped,
            )
        )
    return spans


def segment_verify_interview(text: str, pair_id: str, source_file: str) -> list[Span]:
    """Fallback for interview_format == 'verify': line-based, flagged."""
    spans: list[Span] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        spans.append(
            Span(
                span_id=f"ex_{lineno:03d}",
                pair_id=pair_id,
                side="interview",
                source_file=source_file,
                start_line=lineno,
                end_line=lineno,
                source_section="unlabeled",
                text=stripped,
                flags=["format_uncertain"],
            )
        )
    return spans


def segment_interview(text: str, fmt: str, pair_id: str, source_file: str) -> list[Span]:
    if fmt == "qa":
        return segment_qa(text, pair_id, source_file)
    if fmt == "notes":
        return segment_notes(text, pair_id, source_file)
    return segment_verify_interview(text, pair_id, source_file)


def segment_article(text: str, pair_id: str, source_file: str) -> list[Span]:
    """Article: title line, then paragraphs (wrapped lines joined by punctuation rule)."""
    nonempty = [(i, ln.strip()) for i, ln in enumerate(text.splitlines(), 1) if ln.strip()]
    if not nonempty:
        return []
    spans: list[Span] = []
    first = True
    cur: list[tuple[int, str]] | None = None

    def flush() -> None:
        nonlocal cur
        if cur is None:
            return
        start, end = cur[0][0], cur[-1][0]
        body = _join_block(cur)
        section = "byline" if _is_byline_body(body) else "paragraph"
        spans.append(
            Span(
                span_id=f"pass_{start:03d}",
                pair_id=pair_id,
                side="article",
                source_file=source_file,
                start_line=start,
                end_line=end,
                source_section=section,
                text=body,
            )
        )
        cur = None

    for lineno, stripped in nonempty:
        if first:
            # First non-empty line is the title when the article has more lines.
            first = False
            if len(nonempty) > 1:
                spans.append(
                    Span(
                        span_id=f"pass_{lineno:03d}",
                        pair_id=pair_id,
                        side="article",
                        source_file=source_file,
                        start_line=lineno,
                        end_line=lineno,
                        source_section="title",
                        text=stripped,
                    )
                )
                cur = None  # the title never joins the body
            else:
                cur = [(lineno, stripped)]
            continue
        if _BARE_BY_RE.match(stripped) or _is_byline_body(stripped):
            # Byline lines never merge with body text.
            flush()
            cur = [(lineno, stripped)]
            flush()
            continue
        if cur is not None and not _PARA_END_RE.search(cur[-1][1]):
            cur.append((lineno, stripped))  # wrapped continuation
        else:
            flush()
            cur = [(lineno, stripped)]
    flush()
    return spans


def _is_byline_body(body: str) -> bool:
    body_norm = re.sub(r"\s+", " ", body.strip())
    return bool(_BYLINE_RE.search(body_norm))


def build_segments(corpus_dir: Path) -> list[Span]:
    """Segment every pair in the corpus. Raises if a pair is unpaired."""
    spans: list[Span] = []
    for pair in scan_pairs(corpus_dir):
        interview_text = (corpus_dir / pair.interview_file).read_text(encoding="utf-8")
        article_text = (corpus_dir / pair.article_file).read_text(encoding="utf-8")
        fmt = HUMAN_FORMAT_VERDICTS.get(
            pair.pair_id, classify_format(interview_text, pair.interview_file)
        )
        spans += segment_interview(interview_text, fmt, pair.pair_id, pair.interview_file)
        spans += segment_article(article_text, pair.pair_id, pair.article_file)
    return spans


def summarize(spans: list[Span]) -> str:
    """Human-readable per-format segmentation summary for the CLI."""
    from collections import Counter

    by_pair: dict[str, list[Span]] = {}
    for s in spans:
        by_pair.setdefault(s.pair_id, []).append(s)
    sections = Counter(s.source_section for s in spans)
    flagged = Counter(f for s in spans for f in s.flags)
    thin = [
        pid
        for pid, ss in by_pair.items()
        if not any(s.side == "interview" for s in ss) or not any(s.side == "article" for s in ss)
    ]
    lines = [
        f"pairs: {len(by_pair)}",
        f"spans: {len(spans)} (interview {sum(s.side == 'interview' for s in spans)},"
        f" article {sum(s.side == 'article' for s in spans)})",
        f"source_section: {dict(sections)}",
        f"flags: {dict(flagged)}",
        f"pairs missing a side: {thin or 'none'}",
    ]
    return "\n".join(lines)
