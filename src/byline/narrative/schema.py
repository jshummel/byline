"""Pydantic model of the Phase 3 per-article narrative record (SPEC §3 Layer 4, §11 step 12).

One record per non-holdout article: deterministic measured metrics (metrics.py, never
model-computed) plus LLM-inferred structure — paragraph roles, template assignment,
theme-introduction point, resolution-vs-ambiguity — with SPEC §3.5 provenance tiers
on every inferred element.

Two validation layers, same split as editorial/schema.py:
- pydantic types (below) — structure only.
- `validate_record()` — cross-checks span ids against the article's paragraph spans,
  requires exactly one role per paragraph, and checks the template against
  configs/narrative_templates.json. analyze.py runs both.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from byline.editorial.schema import Tier

# Risk 11.3: one template must never dominate silently — `no_template` is a
# mandatory bucket (SPEC §3 Layer 4), and `other_proposed` is the pilot escape hatch.
NO_TEMPLATE = "no_template"
OTHER_PROPOSED = "other_proposed"

Resolution = Literal["resolved", "ambiguous", "mixed", "unknown"]


class ParagraphRole(BaseModel):
    """One structural role for one article paragraph span (pass_xxx)."""

    span_id: str
    role: str
    tier: Tier = "model_inferred"


class TemplateAssignment(BaseModel):
    """Template pick with its own provenance tier (§4.2 v1.2: template assignment
    is an inference, so it carries its own tier — default model_inferred)."""

    name: str
    rationale: str | None = None
    tier: Tier = "model_inferred"


class NarrativeMetrics(BaseModel):
    """Deterministic measured quantities (narrative/metrics.py) — pacing curve,
    quote density per paragraph, opening/final sentence. Lists are parallel and
    aligned with the article's paragraph spans in document order (byline excluded)."""

    n_paragraphs: int = Field(ge=1)
    paragraph_token_counts: list[int]
    paragraph_quote_counts: list[int]
    paragraph_sentence_counts: list[int]
    sentence_token_mean: float = Field(ge=0.0)
    quote_sentence_ratio: float = Field(ge=0.0, le=1.0)
    n_unmatched_sentences: int = Field(ge=0, default=0)
    opening_sentence: str | None = None
    final_sentence: str | None = None


class NarrativeRecord(BaseModel):
    """Phase 3 per-article narrative record (SPEC §11 step 12 acceptance artifact)."""

    pair_id: str
    article_title: str | None = None  # None when the article has no title span (30/84/85)
    suspected_lede: bool = False  # lede-as-title guard (LESSONS 2026-12-05)
    metrics: NarrativeMetrics
    # Qualitative attributes (SPEC §3 Layer 4):
    opening_strategy: str
    theme_intro_span: str | None = None
    theme_intro_tier: Tier = "model_inferred"
    conclusion_type: str
    resolution: Resolution = "unknown"
    emphasis: str | None = None  # emphasis/repetition notes
    template: TemplateAssignment
    paragraph_roles: list[ParagraphRole] = Field(min_length=1)
    confidence_overall: float = Field(ge=0.0, le=1.0)


class NarrativeValidationError(Exception):
    """Semantic validation failed; `problems` lists every issue found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("narrative record validation failed:\n- " + "\n- ".join(problems))


def load_template_names(path: Path) -> list[str]:
    """Valid template names: config names + the mandatory escape buckets."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    names = [t["name"] for t in cfg["templates"]]
    for extra in (NO_TEMPLATE, OTHER_PROPOSED):
        if extra not in names:
            names.append(extra)
    return names


def validate_record(
    record: NarrativeRecord,
    *,
    article_paragraph_ids: set[str],
    valid_templates: list[str],
) -> None:
    """Cross-reference a record against the article's paragraph spans + template config."""
    problems: list[str] = []

    role_ids = [r.span_id for r in record.paragraph_roles]
    unknown = set(role_ids) - article_paragraph_ids
    if unknown:
        problems.append(f"paragraph roles cite unknown article spans: {sorted(unknown)}")
    dupes = {sid for sid in role_ids if role_ids.count(sid) > 1}
    if dupes:
        problems.append(f"paragraphs have multiple roles: {sorted(dupes)}")
    missing = article_paragraph_ids - set(role_ids)
    if missing:
        problems.append(f"paragraphs without a role: {sorted(missing)}")
    if not any(r.role == "opening" for r in record.paragraph_roles):
        problems.append("no paragraph has role 'opening'")
    if not any(r.role == "conclusion" for r in record.paragraph_roles):
        problems.append("no paragraph has role 'conclusion'")

    if record.theme_intro_span is not None and record.theme_intro_span not in article_paragraph_ids:
        problems.append(f"theme_intro_span {record.theme_intro_span!r} is not an article paragraph")

    if record.template.name not in valid_templates:
        problems.append(f"template {record.template.name!r} not in {valid_templates}")
    if record.template.name == OTHER_PROPOSED and not record.template.rationale:
        problems.append("template is 'other_proposed' but rationale is empty")

    m = record.metrics
    if not (
        len(m.paragraph_token_counts)
        == len(m.paragraph_quote_counts)
        == len(m.paragraph_sentence_counts)
        == m.n_paragraphs
    ):
        problems.append("metrics lists are not parallel / n_paragraphs mismatch")

    if problems:
        raise NarrativeValidationError(problems)
