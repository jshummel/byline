"""Tests for byline.editorial.schema — §4.2 v1.2 model + semantic validation."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from byline.editorial.schema import (
    ChainValidationError,
    ThoughtChain,
    load_taxonomy_operations,
    validate_chain_semantics,
)

ROOT = Path(__file__).resolve().parents[1]

MINIMAL_CHAIN = {
    "id": "thought_01",
    "pair_id": "01",
    "source_document": "interview_01",
    "output_document": "article_01",
    "interview_format": "notes",
    "operation": "theme_extraction",
    "evidence": [
        {
            "source_id": "interview_01",
            "excerpt_id": "ex_019",
            "text": "A prayer in gold",
            "format": "notes",
            "tier": "author_documented",
            "source_section": "author_shorthand",
            "speaker": "interviewee",
            "offset": {"line": 19},
        }
    ],
    "observations": [
        {
            "text": "opulence reframed as devotion",
            "tier": "author_documented",
            "evidence_ids": ["ex_019"],
        }
    ],
    "relationships": [],
    "interpretations": [
        {
            "text": "dazzling objects are a prayer in gold",
            "confidence": 0.9,
            "tier": "author_documented",
            "evidence_ids": ["ex_019"],
        }
    ],
    "alignments": [
        {
            "excerpt_id": "ex_019",
            "passage_id": "pass_001",
            "match": "verbatim",
            "confidence": 1.0,
            "tier": "author_documented",
        }
    ],
    "central_theme": "Faith made material",
    "narrative_structure": {
        "template": "observation -> evidence -> interpretation -> conclusion",
        "mapping": ["observation: pass_002"],
        "tier": "model_inferred",
    },
    "title_link": {"article_title": "A Prayer in Gold: ...", "note_source": "ex_019"},
    "output_references": [{"document_id": "article_01", "passage_id": "pass_008"}],
    "confidence_overall": 0.88,
}

OPS = ["theme_extraction", "selective_compression", "other_operation"]


def _validate(chain_dict, **overrides):
    kwargs = dict(
        valid_operations=OPS,
        interview_span_ids={"ex_019"},
        article_span_ids={"pass_001", "pass_008"},
    )
    kwargs.update(overrides)
    validate_chain_semantics(ThoughtChain.model_validate(chain_dict), **kwargs)


class TestThoughtChainModel:
    def test_minimal_chain_validates(self):
        chain = ThoughtChain.model_validate(MINIMAL_CHAIN)
        assert chain.operation == "theme_extraction"
        assert chain.evidence[0].offset.line == 19

    def test_missing_evidence_rejected(self):
        bad = {k: v for k, v in MINIMAL_CHAIN.items() if k != "evidence"}
        with pytest.raises(ValidationError):
            ThoughtChain.model_validate(bad)

    def test_empty_evidence_rejected(self):
        bad = {**MINIMAL_CHAIN, "evidence": []}
        with pytest.raises(ValidationError):
            ThoughtChain.model_validate(bad)

    def test_confidence_out_of_range_rejected(self):
        bad = {**MINIMAL_CHAIN, "confidence_overall": 1.5}
        with pytest.raises(ValidationError):
            ThoughtChain.model_validate(bad)

    def test_bad_tier_rejected(self):
        bad = json.loads(json.dumps(MINIMAL_CHAIN))
        bad["evidence"][0]["tier"] = "probably_true"
        with pytest.raises(ValidationError):
            ThoughtChain.model_validate(bad)

    def test_json_roundtrip(self):
        chain = ThoughtChain.model_validate(MINIMAL_CHAIN)
        again = ThoughtChain.model_validate(json.loads(chain.model_dump_json()))
        assert again == chain


class TestSemanticValidation:
    def test_valid_chain_passes(self):
        _validate(MINIMAL_CHAIN)

    def test_unknown_operation_rejected(self):
        bad = {**MINIMAL_CHAIN, "operation": "vibes_extraction"}
        with pytest.raises(ChainValidationError, match="not in taxonomy"):
            _validate(bad)

    def test_other_operation_requires_label(self):
        bad = {**MINIMAL_CHAIN, "operation": "other_operation"}
        with pytest.raises(ChainValidationError, match="other_operation_label"):
            _validate(bad)
        ok = {**bad, "other_operation_label": "sacralization_by_juxtaposition"}
        _validate(ok)

    def test_non_first_class_evidence_rejected(self):
        bad = json.loads(json.dumps(MINIMAL_CHAIN))
        bad["evidence"][0]["source_section"] = "header"
        with pytest.raises(ChainValidationError, match="not first-class"):
            _validate(bad)

    def test_notes_evidence_must_be_author_documented(self):
        bad = json.loads(json.dumps(MINIMAL_CHAIN))
        bad["evidence"][0]["tier"] = "model_inferred"
        with pytest.raises(ChainValidationError, match="author_documented"):
            _validate(bad)

    def test_evidence_outside_interview_spans_rejected(self):
        bad = json.loads(json.dumps(MINIMAL_CHAIN))
        bad["evidence"][0]["excerpt_id"] = "ex_999"
        with pytest.raises(ChainValidationError, match="not a first-class interview span"):
            _validate(bad)

    def test_dangling_evidence_ids_rejected(self):
        bad = json.loads(json.dumps(MINIMAL_CHAIN))
        bad["observations"][0]["evidence_ids"] = ["ex_404"]
        with pytest.raises(ChainValidationError, match="not in chain"):
            _validate(bad)

    def test_alignment_must_cite_chain_evidence(self):
        bad = json.loads(json.dumps(MINIMAL_CHAIN))
        bad["alignments"][0]["excerpt_id"] = "ex_013"
        with pytest.raises(ChainValidationError, match="not chain evidence"):
            _validate(bad)

    def test_unknown_output_passage_rejected(self):
        bad = json.loads(json.dumps(MINIMAL_CHAIN))
        bad["output_references"][0]["passage_id"] = "pass_777"
        with pytest.raises(ChainValidationError, match="unknown passage"):
            _validate(bad)

    def test_problems_accumulate(self):
        bad = json.loads(json.dumps(MINIMAL_CHAIN))
        bad["operation"] = "nope"
        bad["evidence"][0]["tier"] = "model_inferred"
        with pytest.raises(ChainValidationError) as exc:
            _validate(bad)
        assert len(exc.value.problems) == 2


class TestTaxonomy:
    def test_load_taxonomy_operations_includes_escape(self):
        ops = load_taxonomy_operations(ROOT / "configs/editorial_taxonomy.json")
        assert "theme_extraction" in ops
        assert "selective_compression" in ops
        assert "other_operation" in ops
        # the four dropped SPEC ops must NOT be offered
        assert "contradiction_discovery" not in ops
