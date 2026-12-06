"""Tests for narrative/report.py — pure deterministic rendering + hard-rule audits."""

import json
from pathlib import Path

import pytest

from byline.narrative.report import (
    NarrativeReportError,
    audit_records,
    load_records,
    render_report,
)
from byline.narrative.schema import NarrativeRecord

TMPL_A = "observation → evidence → interpretation → conclusion"
TMPL_B = "anecdote → underlying_theme → broader_implication"
TMPL_C = "question → exploration → competing_perspectives → conclusion"

CONFIG = {
    "pilot_findings": "Pilot concentrated at 80% (n=5).",
    "templates": [
        {"name": TMPL_A, "pilot_pairs": ["01", "42"]},
        {"name": TMPL_B, "pilot_pairs": []},
        {
            "name": "initial_belief → contradiction → realization → broader_insight",
            "pilot_pairs": ["46"],
            "pilot_note": "Never picked in the pilot's spirit; kept as SPEC candidate.",
        },
    ],
}


def make_record(
    pair: str,
    template: str = TMPL_A,
    *,
    resolution: str = "resolved",
    opening: str = "statement",
    conclusion: str = "statement_close",
    title: str | None = "Test title",
) -> NarrativeRecord:
    return NarrativeRecord.model_validate(
        {
            "pair_id": pair,
            "article_title": title,
            "metrics": {
                "n_paragraphs": 3,
                "paragraph_token_counts": [30, 40, 50],
                "paragraph_quote_counts": [0, 1, 0],
                "paragraph_sentence_counts": [2, 2, 2],
                "sentence_token_mean": 20.0,
                "quote_sentence_ratio": 0.2,
            },
            "opening_strategy": opening,
            "conclusion_type": conclusion,
            "resolution": resolution,
            "template": {"name": template},
            "paragraph_roles": [
                {"span_id": "pass_001", "role": "opening"},
                {"span_id": "pass_002", "role": "context"},
                {"span_id": "pass_003", "role": "conclusion"},
            ],
            "confidence_overall": 0.8,
        }
    )


def _store(records: dict[str, NarrativeRecord], manifest_ids, holdout_ids):
    text = render_report(
        records,
        config=CONFIG,
        manifest_pair_ids=manifest_ids,
        holdout_pair_ids=holdout_ids,
    )
    return text


# --- audit -------------------------------------------------------------------


def test_holdout_contamination_raises():
    recs = {"01": make_record("01"), "81": make_record("81")}
    with pytest.raises(NarrativeReportError, match="holdout"):
        audit_records(recs, manifest_pair_ids=["01", "81"], holdout_pair_ids={"81"})


def test_missing_coverage_raises():
    recs = {"01": make_record("01")}
    with pytest.raises(NarrativeReportError, match="missing"):
        audit_records(recs, manifest_pair_ids=["01", "02", "03"], holdout_pair_ids=set())


def test_extra_records_flagged_not_fatal():
    expected, extra = audit_records(
        {"01": make_record("01")},
        manifest_pair_ids=["01"],
        holdout_pair_ids=set(),
    )
    assert expected == {"01"}
    assert extra == []
    _, extra2 = audit_records(
        {"01": make_record("01"), "99": make_record("99")},
        manifest_pair_ids=["01"],
        holdout_pair_ids=set(),
    )
    assert extra2 == ["99"]


# --- rendering ---------------------------------------------------------------


def test_report_covers_all_records_and_states_holdout():
    recs = {
        "01": make_record("01", TMPL_A),
        "02": make_record("02", TMPL_B),
        "03": make_record("03", TMPL_A),
    }
    text = _store(recs, ["01", "02", "03"], {"81"})
    assert "81" in text  # holdout exclusion stated with the id
    assert "3/3" in text
    for pair in recs:
        assert f"| {pair} |" in text  # appendix accounts for every record


def test_distribution_counts_and_shares():
    recs = {
        "01": make_record("01", TMPL_A),
        "02": make_record("02", TMPL_A),
        "03": make_record("03", TMPL_A),
        "04": make_record("04", TMPL_B),
        "05": make_record("05", TMPL_C),
    }
    text = _store(recs, list(recs), set())
    assert f"| `{TMPL_A}` | 3 | 60.0% |" in text


def test_dominance_warning_at_threshold():
    recs = {f"{i:02d}": make_record(f"{i:02d}", TMPL_A) for i in range(1, 4)}
    recs["04"] = make_record("04", TMPL_B)
    recs["05"] = make_record("05", TMPL_C)
    text = _store(recs, list(recs), set())
    assert "TRIGGERED" in text  # 3/5 = 60% >= threshold
    assert "covers 60% of" in text  # percent formatting regression (was 0.6% / 0%)


def test_dominance_below_threshold_says_not_triggered():
    # 3/7 ≈ 42.9% — comfortably below the 60% threshold.
    recs = {f"{i:02d}": make_record(f"{i:02d}", TMPL_A) for i in range(1, 4)}
    recs.update({f"{i:02d}": make_record(f"{i:02d}", TMPL_B) for i in range(4, 6)})
    recs.update({f"{i:02d}": make_record(f"{i:02d}", TMPL_C) for i in range(6, 8)})
    text = _store(recs, list(recs), set())
    assert "Not triggered" in text
    assert "⚠ **TRIGGERED" not in text
    assert "covers 42.9%" in text  # percent formatting regression guard


def test_unused_templates_and_pilot_drift_listed():
    recs = {
        "01": make_record("01", TMPL_B),  # pilot said TMPL_A -> drift
        "42": make_record("42", TMPL_A),
        "46": make_record("46", TMPL_B),
    }
    text = _store(recs, ["01", "42", "46"], set())
    assert "Pair 01 drifted" in text
    assert f"`{TMPL_A}` → `{TMPL_B}`" in text
    assert "initial_belief → contradiction → realization → broader_insight" in text
    assert "Never picked in the pilot's spirit" in text  # pilot_note surfaced


# --- loading -----------------------------------------------------------------


def _write_jsonl(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "narrative.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_load_records_ok(tmp_path):
    recs = load_records(_write_jsonl(tmp_path, [make_record("01").model_dump()]))
    assert set(recs) == {"01"}


def test_load_records_rejects_bad_rows(tmp_path):
    path = tmp_path / "narrative.jsonl"
    good = json.dumps(make_record("01").model_dump())
    path.write_text(good + "\n" + "{not json}\n" + good + "\n", encoding="utf-8")
    with pytest.raises(NarrativeReportError, match="duplicate"):
        load_records(path)


def test_load_records_rejects_schema_errors(tmp_path):
    bad = make_record("01").model_dump()
    del bad["metrics"]
    with pytest.raises(NarrativeReportError, match="schema error"):
        load_records(_write_jsonl(tmp_path, [bad]))


def test_load_records_empty_raises(tmp_path):
    with pytest.raises(NarrativeReportError, match="no records"):
        load_records(_write_jsonl(tmp_path, []))
