"""Unit tests for narrative/schema.py — no corpus, no server."""

import pytest

from byline.narrative.schema import (
    NarrativeMetrics,
    NarrativeRecord,
    NarrativeValidationError,
    ParagraphRole,
    TemplateAssignment,
    validate_record,
)

PARA_IDS = {"pass_003", "pass_004", "pass_005"}
TMPL = ["observation_evidence_conclusion"]


def make_record(**overrides) -> NarrativeRecord:
    base = dict(
        pair_id="99",
        article_title="A Title: subtitle",
        metrics=NarrativeMetrics(
            n_paragraphs=3,
            paragraph_token_counts=[40, 55, 30],
            paragraph_quote_counts=[1, 0, 2],
            paragraph_sentence_counts=[2, 3, 2],
            sentence_token_mean=28.5,
            quote_sentence_ratio=0.1,
            opening_sentence="If there's one thing…",
            final_sentence="…still worth the pilgrimage.",
        ),
        opening_strategy="statement",
        theme_intro_span="pass_003",
        conclusion_type="thematic_close",
        resolution="resolved",
        template=TemplateAssignment(name="observation_evidence_conclusion"),
        paragraph_roles=[
            ParagraphRole(span_id="pass_003", role="opening"),
            ParagraphRole(span_id="pass_004", role="development"),
            ParagraphRole(span_id="pass_005", role="conclusion"),
        ],
        confidence_overall=0.85,
    )
    base.update(overrides)
    return NarrativeRecord.model_validate(base)


def test_valid_record_passes():
    validate_record(make_record(), article_paragraph_ids=PARA_IDS, valid_templates=TMPL)


def test_unknown_span_cited():
    rec = make_record(
        paragraph_roles=[
            ParagraphRole(span_id="pass_003", role="opening"),
            ParagraphRole(span_id="pass_004", role="development"),
            ParagraphRole(span_id="pass_999", role="conclusion"),
        ]
    )
    with pytest.raises(NarrativeValidationError, match="unknown article spans"):
        validate_record(rec, article_paragraph_ids=PARA_IDS, valid_templates=TMPL)


def test_missing_role_paragraph():
    rec = make_record(paragraph_roles=[ParagraphRole(span_id="pass_003", role="opening")])
    with pytest.raises(NarrativeValidationError) as ei:
        validate_record(rec, article_paragraph_ids=PARA_IDS, valid_templates=TMPL)
    assert any("without a role" in p for p in ei.value.problems)


def test_no_opening_or_conclusion_role():
    rec = make_record(
        paragraph_roles=[
            ParagraphRole(span_id="pass_003", role="opening"),
            ParagraphRole(span_id="pass_004", role="development"),
            ParagraphRole(span_id="pass_005", role="development"),
        ]
    )
    with pytest.raises(NarrativeValidationError) as ei:
        validate_record(rec, article_paragraph_ids=PARA_IDS, valid_templates=TMPL)
    assert any("conclusion" in p for p in ei.value.problems)


def test_duplicate_role_span():
    rec = make_record(
        paragraph_roles=[
            ParagraphRole(span_id="pass_003", role="opening"),
            ParagraphRole(span_id="pass_004", role="development"),
            ParagraphRole(span_id="pass_004", role="conclusion"),
        ]
    )
    with pytest.raises(NarrativeValidationError, match="multiple roles"):
        validate_record(rec, article_paragraph_ids=PARA_IDS, valid_templates=TMPL)


def test_theme_intro_span_must_exist():
    rec = make_record(theme_intro_span="pass_777")
    with pytest.raises(NarrativeValidationError, match="theme_intro_span"):
        validate_record(rec, article_paragraph_ids=PARA_IDS, valid_templates=TMPL)


def test_unknown_template_rejected():
    rec = make_record(template=TemplateAssignment(name="hallucinated_template"))
    with pytest.raises(NarrativeValidationError, match="not in"):
        validate_record(rec, article_paragraph_ids=PARA_IDS, valid_templates=TMPL)


def test_other_proposed_requires_rationale():
    rec = make_record(template=TemplateAssignment(name="other_proposed", rationale=None))
    with pytest.raises(NarrativeValidationError, match="rationale"):
        validate_record(rec, article_paragraph_ids=PARA_IDS, valid_templates=TMPL)


def test_metrics_lists_must_be_parallel():
    rec = make_record()
    rec.metrics.paragraph_quote_counts = [0, 0]  # breaks parallelism
    with pytest.raises(NarrativeValidationError, match="parallel"):
        validate_record(rec, article_paragraph_ids=PARA_IDS, valid_templates=TMPL)


def test_no_template_bucket_allowed():
    rec = make_record(template=TemplateAssignment(name="no_template"))
    validate_record(
        rec, article_paragraph_ids=PARA_IDS, valid_templates=["no_template", "other_proposed"]
    )


def test_roundtrip_json():
    rec = make_record()
    dumped = NarrativeRecord.model_validate_json(rec.model_dump_json())
    assert dumped == rec
