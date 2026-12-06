"""Tests for the Phase 2 calibration sheet (docs/PLAN.md step 7).

All offline: synthetic chains/manifests, no LLM, no corpus reads.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from byline.editorial.calibration import (
    ELEMENT_LINE,
    load_chains,
    load_manifest_rows,
    render_sheet,
    score_sheet,
    select_calibration_pairs,
    stratum_rationale,
)

# (operation, interview_format) strata designed so selection is fully determined:
#   singleton strata first, then comp/qa (5), narr/qa (3), theme/notes (2).
_STRATA = {
    "theme_extraction": [("01", "notes"), ("04", "notes"), ("82", "qa")],
    "selective_compression": [("02", "qa"), ("03", "qa"), ("54", "notes")],
    "narrative_synthesis": [("05", "qa"), ("06", "qa"), ("07", "qa"), ("09", "notes")],
    "tension_identification": [("46", "notes")],
    "contextual_framing": [("64", "qa")],
    "pattern_recognition": [("85", "notes")],
}


def _chain(pid: str, op: str, fmt: str, *, n_obs: int = 2, n_interp: int = 1) -> dict[str, Any]:
    return {
        "id": f"thought_{pid}",
        "pair_id": pid,
        "source_document": f"interview_{pid}",
        "output_document": f"article_{pid}",
        "interview_format": fmt,
        "operation": op,
        "other_operation_label": None,
        "evidence": [
            {
                "source_id": f"interview_{pid}",
                "excerpt_id": "ex_001",
                "text": "author note line about the subject",
                "format": fmt,
                "tier": "author_documented",
                "source_section": "author_shorthand",
                "speaker": "interviewee",
                "offset": {"line": 3, "char_start": None, "char_end": None},
            }
        ],
        "observations": [
            {
                "text": f"observation {i} for {pid}",
                "tier": "model_inferred",
                "evidence_ids": [],
                "speaker_note": None,
            }
            for i in range(n_obs)
        ],
        "relationships": [
            {
                "source": "ex_001",
                "target": "pass_002",
                "relationship": "supports",
                "tier": "model_inferred",
            }
        ],
        "interpretations": [
            {
                "text": f"interpretation {i} for {pid}",
                "confidence": 0.8,
                "tier": "model_inferred",
                "evidence_ids": [],
            }
            for i in range(n_interp)
        ],
        "alignments": [
            {
                "excerpt_id": "ex_001",
                "passage_id": "pass_002",
                "match": "paraphrase",
                "confidence": 0.6,
                "tier": "model_inferred",
            }
        ],
        "central_theme": f"theme of pair {pid}",
        "narrative_structure": {
            "template": "lede -> evidence -> theme",
            "mapping": ["lede: pass_001", "evidence: pass_002"],
            "tier": "model_inferred",
            "note": None,
        },
        "title_link": {
            "article_title": f"Title {pid}",
            "note_source": "ex_001",
            "verified": None,
            "verification": None,
        },
        "output_references": [
            {"document_id": f"article_{pid}", "passage_id": "pass_002", "role": "theme"}
        ],
        "confidence_overall": 0.9,
    }


def _chains() -> dict[str, dict[str, Any]]:
    return {pid: _chain(pid, op, fmt) for op, pairs in _STRATA.items() for pid, fmt in pairs}


def _manifest() -> dict[str, dict[str, Any]]:
    return {
        pid: {"pair_id": pid, "interviewee": f"Person {pid}", "section": "arts"}
        for pairs in _STRATA.values()
        for pid, _ in pairs
    }


class TestSelection:
    def test_forced_pair_included_and_target_reached(self):
        chosen = select_calibration_pairs(_chains(), target=10)
        assert "01" in chosen  # gold-chain anchor always included
        assert len(chosen) == 10
        assert chosen == sorted(chosen)

    def test_deterministic(self):
        a = select_calibration_pairs(_chains(), target=10)
        b = select_calibration_pairs(dict(reversed(list(_chains().items()))), target=10)
        assert a == b

    def test_smallest_strata_covered_first(self):
        chosen = set(select_calibration_pairs(_chains(), target=8))
        # every singleton stratum must be in before any larger stratum contributes
        assert {"46", "64", "85", "54", "82"} <= chosen

    def test_covers_all_operations_when_target_allows(self):
        n = sum(len(pairs) for pairs in _STRATA.values())
        chosen = set(select_calibration_pairs(_chains(), target=n))
        ops = {op for op, pairs in _STRATA.items() for pid, _ in pairs if pid in chosen}
        assert ops == set(_STRATA)
        assert len(chosen) == n  # target beyond corpus size just takes everything

    def test_missing_forced_pair_is_skipped_not_fatal(self):
        chains = _chains()
        del chains["01"]
        chosen = select_calibration_pairs(chains, target=3)
        assert "01" not in chosen
        assert len(chosen) == 3


class TestRender:
    def _rendered(self) -> tuple[str, list[str]]:
        chains = _chains()
        pair_ids = select_calibration_pairs(chains, target=10)
        text = render_sheet(chains, pair_ids, _manifest(), stratum_rationale(chains, pair_ids))
        return text, pair_ids

    def test_every_element_has_a_verdict_line(self):
        text, pair_ids = self._rendered()
        verdict_lines = [
            line for line in text.splitlines() if line.startswith("- `") and "agree" in line
        ]
        # per pair: op + theme + evidence + 2 obs + 1 interp + narrative + title = 8
        assert len(verdict_lines) == 10 * 8
        for pid in pair_ids:
            assert f"## Pair {pid}" in text

    def test_verdict_lines_are_scoreable(self):
        text, _ = self._rendered()
        # every verdict line must round-trip through the scorer's regex
        verdict_lines = [
            line for line in text.splitlines() if line.startswith("- `") and "agree" in line
        ]
        assert all(ELEMENT_LINE.match(line) for line in verdict_lines)

    def test_corpus_text_is_included_and_clipped(self):
        chains = _chains()
        chains["01"]["evidence"][0]["text"] = "x" * 500
        pair_ids = select_calibration_pairs(chains, target=3)
        text = render_sheet(chains, pair_ids, _manifest(), stratum_rationale(chains, pair_ids))
        assert "x" * 239 in text and "x" * 240 not in text  # clipped at 240 w/ ellipsis

    def test_titles_label_headers_and_fall_back_to_manifest(self):
        chains = _chains()
        pair_ids = select_calibration_pairs(chains, target=1)
        manifest = _manifest()
        rationale = stratum_rationale(chains, pair_ids)
        text = render_sheet(chains, pair_ids, manifest, rationale)
        assert f"## Pair {pair_ids[0]} — Person {pair_ids[0]}" in text  # fallback
        text = render_sheet(
            chains, pair_ids, manifest, rationale, titles={pair_ids[0]: "A Real Article Title"}
        )
        assert f"## Pair {pair_ids[0]} — A Real Article Title" in text

    def test_duplicate_citations_collapse_with_count(self):
        chains = _chains()
        dup = dict(chains["01"])
        dup["evidence"] = chains["01"]["evidence"] * 3
        chains["01"] = dup
        pair_ids = select_calibration_pairs(chains, target=1)
        text = render_sheet(chains, pair_ids, _manifest(), stratum_rationale(chains, pair_ids))
        assert "### Evidence (3 citations, 1 unique spans)" in text
        assert text.count("- `ex_001`") == 1
        assert "×3" in text

    def test_context_sections_not_scored(self):
        text, _ = self._rendered()
        # relationships/alignments appear as context but carry no checkbox triple
        assert "- relationships (" in text
        assert "- alignments (" in text
        for line in text.splitlines():
            if "relationships" in line or "alignments (" in line:
                assert "agree" not in line


class TestScore:
    def _sheet_with(self, marks: dict[str, str]) -> str:
        """Render a sheet, then check the given verdicts: eid -> a|p|d|x."""
        chains = _chains()
        pair_ids = select_calibration_pairs(chains, target=1)
        text = render_sheet(chains, pair_ids, _manifest(), stratum_rationale(chains, pair_ids))
        for eid, mark in marks.items():
            text = text.replace(
                f"- `{eid}` — [ ] agree  [ ] partial  [ ] disagree",
                f"- `{eid}` — [{'x' if mark == 'a' else ' '}] agree  "
                f"[{'x' if mark == 'p' else ' '}] partial  "
                f"[{'x' if mark == 'd' else ' '}] disagree",
            )
        return text

    def _score(self, tmp_path: Path, text: str) -> dict[str, Any]:
        path = tmp_path / "sheet.md"
        path.write_text(text, encoding="utf-8")
        return score_sheet(path)

    def test_all_agree(self, tmp_path):
        result = self._score(tmp_path, self._sheet_with({"op": "a", "theme": "a", "evidence": "a"}))
        assert result["agreement"] == 1.0
        assert result["counts"] == {"agree": 3, "partial": 0, "disagree": 0}

    def test_partial_counts_half(self, tmp_path):
        result = self._score(tmp_path, self._sheet_with({"op": "a", "theme": "p", "evidence": "d"}))
        assert result["agreement"] == 0.5  # (1 + 0.5) / 3
        assert result["by_category"]["op"] == {"a": 1}
        assert result["by_category"]["theme"] == {"p": 1}

    def test_obs_interp_grouped_by_category(self, tmp_path):
        result = self._score(
            tmp_path, self._sheet_with({"obs-1": "a", "obs-2": "d", "interp-1": "a"})
        )
        assert result["by_category"]["obs"] == {"a": 1, "d": 1}
        assert result["by_category"]["interp"] == {"a": 1}
        assert result["agreement"] == 2 / 3

    def test_no_verdicts_is_none_not_crash(self, tmp_path):
        result = self._score(tmp_path, "# empty sheet\n\nno elements here\n")
        assert result["agreement"] is None
        assert result["n_verdicts"] == 0

    def test_unchecked_elements_are_unanswered_not_gaps(self, tmp_path):
        chains = _chains()
        pair_ids = select_calibration_pairs(chains, target=1)
        text = render_sheet(chains, pair_ids, _manifest(), stratum_rationale(chains, pair_ids))
        result = self._score(tmp_path, text)  # fresh sheet, nothing checked
        assert result["unanswered"] == 8
        assert result["gaps"] == []
        assert result["agreement"] is None

    def test_ambiguous_element_is_a_gap_not_guessed(self, tmp_path):
        result = self._score(
            tmp_path,
            self._sheet_with({}).replace(
                "- `op` — [ ] agree  [ ] partial  [ ] disagree",
                "- `op` — [x] agree  [x] partial  [ ] disagree",
            ),
        )
        assert result["n_verdicts"] == 0
        assert any("`op` has 2 checked boxes" in g for g in result["gaps"])


class TestLoaders:
    def test_roundtrip_jsonl(self, tmp_path):
        chains = _chains()
        path = tmp_path / "thought_chains.jsonl"
        path.write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in chains.values()),
            encoding="utf-8",
        )
        assert set(load_chains(path)) == set(chains)

        man = tmp_path / "manifest.jsonl"
        rows = [{"pair_id": pid, "interviewee": "x", "section": "arts"} for pid in chains]
        man.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        assert set(load_manifest_rows(man)) == set(chains)
