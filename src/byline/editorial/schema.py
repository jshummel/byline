"""Pydantic model of the SPEC §4.2 thought-chain schema (v1.2) + semantic validation.

v1.2 additive fields (DECISIONS 2026-12-05, from FINDINGS.md §6): evidence offsets,
source_section, speaker; first-class alignments[]; narrative_structure as a tiered object.

Two layers of validation:
- pydantic types (this module) — structure only.
- `validate_chain_semantics()` — cross-references against the corpus: operation must be
  in the taxonomy, every cited span id must exist, evidence tiers must follow SPEC §3.5
  (first-class interview spans are author_documented), etc. extract.py runs both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Tier = Literal["author_documented", "model_inferred"]
MatchQuality = Literal["verbatim", "near_verbatim", "paraphrase", "thematic"]
Speaker = Literal["author", "interviewee", "unknown"]
SourceSection = Literal[
    "header", "press_boilerplate", "question_prompt", "author_shorthand", "qa_answer", "article"
]
# First-class author/editorial input (SPEC §3.5, align/string_align.py): these count
# as author_documented evidence; header/press boilerplate does not.
FIRST_CLASS_SECTIONS = frozenset({"author_shorthand", "qa_answer"})

OTHER_OPERATION = "other_operation"


class Offset(BaseModel):
    """Line/char span in the source file (FINDINGS gap #1: excerpt ids alone are not
    reproducible; line numbers are the natural unit for notes format)."""

    line: int = Field(ge=1)
    char_start: int | None = None
    char_end: int | None = None


class Evidence(BaseModel):
    source_id: str
    excerpt_id: str
    text: str
    format: str  # notes | qa (interview_format of the pair)
    tier: Tier
    source_section: SourceSection
    speaker: Speaker = "unknown"
    offset: Offset | None = None


class Observation(BaseModel):
    text: str
    tier: Tier
    evidence_ids: list[str] = Field(default_factory=list)
    speaker_note: str | None = None  # kept from the hand experiment (gold chain)


class Relationship(BaseModel):
    source: str
    target: str
    relationship: str
    tier: Tier


class Interpretation(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    tier: Tier
    evidence_ids: list[str] = Field(default_factory=list)


class AlignmentLink(BaseModel):
    """excerpt→passage link with its own quality/tier (FINDINGS gap #5). Populated
    deterministically from data/derived/alignments.jsonl, not from model output."""

    excerpt_id: str
    passage_id: str
    match: MatchQuality
    confidence: float = Field(ge=0.0, le=1.0)
    tier: Tier


class NarrativeStructure(BaseModel):
    template: str
    mapping: list[str] = Field(default_factory=list)
    tier: Tier = "model_inferred"
    note: str | None = None


class TitleLink(BaseModel):
    article_title: str
    note_source: str
    verified: bool | None = None
    verification: str | None = None


class OutputReference(BaseModel):
    document_id: str
    passage_id: str
    role: str | None = None


class ThoughtChain(BaseModel):
    """One chain = one transformation instance (SPEC §4.1)."""

    id: str
    pair_id: str
    source_document: str
    output_document: str
    interview_format: str
    operation: str
    # Escape hatch for taxonomy misses (configs/editorial_taxonomy.json notes):
    # required when operation == "other_operation"; logged for a taxonomy patch.
    other_operation_label: str | None = None
    evidence: list[Evidence] = Field(min_length=1)
    observations: list[Observation] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    interpretations: list[Interpretation] = Field(default_factory=list)
    alignments: list[AlignmentLink] = Field(default_factory=list)
    central_theme: str
    narrative_structure: NarrativeStructure
    title_link: TitleLink | None = None
    output_references: list[OutputReference] = Field(default_factory=list)
    confidence_overall: float = Field(ge=0.0, le=1.0)


class ChainValidationError(Exception):
    """Semantic validation failed; `problems` lists every issue found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("chain validation failed:\n- " + "\n- ".join(problems))


def load_taxonomy_operations(path: Path) -> list[str]:
    """Valid `operation` values: taxonomy op names + the 'other_operation' escape."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return [op["name"] for op in cfg["operations"]] + [OTHER_OPERATION]


def validate_chain_semantics(
    chain: ThoughtChain,
    *,
    valid_operations: list[str],
    interview_span_ids: set[str],
    article_span_ids: set[str],
) -> None:
    """Cross-reference a chain against corpus + taxonomy. Raises ChainValidationError."""
    problems: list[str] = []

    if chain.operation not in valid_operations:
        problems.append(f"operation {chain.operation!r} not in taxonomy {valid_operations}")
    if chain.operation == OTHER_OPERATION and not chain.other_operation_label:
        problems.append("operation is 'other_operation' but other_operation_label is empty")

    for ev in chain.evidence:
        if ev.excerpt_id not in interview_span_ids:
            problems.append(f"evidence {ev.excerpt_id} is not a first-class interview span")
        elif ev.tier != "author_documented":
            # SPEC §3.5: notes/QA-answer material written down by the author is
            # author_documented, whatever the model claimed.
            problems.append(
                f"evidence {ev.excerpt_id} is a first-class interview span "
                f"but tier is {ev.tier!r} (must be 'author_documented')"
            )
        if ev.source_section not in FIRST_CLASS_SECTIONS:
            problems.append(
                f"evidence {ev.excerpt_id} source_section {ev.source_section!r} is not "
                f"first-class ({sorted(FIRST_CLASS_SECTIONS)})"
            )

    evidence_ids = {ev.excerpt_id for ev in chain.evidence}
    for i, obs in enumerate(chain.observations):
        unknown = set(obs.evidence_ids) - evidence_ids
        if unknown:
            problems.append(f"observations[{i}] cites evidence not in chain: {sorted(unknown)}")
    for i, interp in enumerate(chain.interpretations):
        unknown = set(interp.evidence_ids) - evidence_ids
        if unknown:
            problems.append(f"interpretations[{i}] cites evidence not in chain: {sorted(unknown)}")

    for al in chain.alignments:
        if al.excerpt_id not in evidence_ids:
            problems.append(f"alignment cites {al.excerpt_id} which is not chain evidence")
    for ref in chain.output_references:
        if ref.passage_id not in article_span_ids:
            problems.append(f"output_references cites unknown passage {ref.passage_id}")

    if problems:
        raise ChainValidationError(problems)
