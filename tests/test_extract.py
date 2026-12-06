"""Tests for byline.editorial.extract — mocked LLM, no server needed.

One live test (pair 01 end-to-end) is gated by BYLINE_LIVE=1.
"""

import json
import os
from pathlib import Path

import pytest

from byline.editorial.extract import (
    ExtractionError,
    HoldoutPairError,
    build_prompt,
    extract_chain,
    load_holdout_pairs,
    postprocess,
    upsert_chain,
)
from byline.editorial.schema import ChainValidationError, ThoughtChain

ROOT = Path(__file__).resolve().parents[1]

SPANS = [
    {
        "span_id": "ex_001",
        "pair_id": "01",
        "side": "interview",
        "source_file": "01-interview-x.txt",
        "start_line": 5,
        "end_line": 5,
        "source_section": "header",
        "text": "Some Interviewee, Museum",
        "flags": [],
    },
    {
        "span_id": "ex_013",
        "pair_id": "01",
        "side": "interview",
        "source_file": "01-interview-x.txt",
        "start_line": 13,
        "end_line": 13,
        "source_section": "author_shorthand",
        "text": "It's really about acts of faith",
        "flags": [],
    },
    {
        "span_id": "pass_001",
        "pair_id": "01",
        "side": "article",
        "source_file": "01-article-x.txt",
        "start_line": 1,
        "end_line": 1,
        "source_section": "title",
        "text": "A Prayer in Gold",
        "flags": [],
    },
    {
        "span_id": "pass_008",
        "pair_id": "01",
        "side": "article",
        "source_file": "01-article-x.txt",
        "start_line": 8,
        "end_line": 8,
        "source_section": "paragraph",
        "text": "acts of faith on display",
        "flags": [],
    },
]

ALIGNMENTS = [
    {
        "pair_id": "01",
        "excerpt_id": "ex_013",
        "excerpt": "It's really about acts of faith",
        "source_section": "author_shorthand",
        "passage_id": "pass_008",
        "match": "near_verbatim",
        "tier": "author_documented",
        "confidence": 0.91,
    },
    {
        "pair_id": "01",
        "excerpt_id": "ex_013",
        "excerpt": "It's really about acts of faith",
        "source_section": "author_shorthand",
        "passage_id": "pass_002",
        "match": "thematic",
        "tier": "model_inferred",
        "confidence": 0.4,
    },
]

PAIR_ROW = {
    "pair_id": "01",
    "interview_format": "notes",
    "interview_file": "01-interview-x.txt",
    "article_file": "01-article-x.txt",
}

VALID_RAW = {
    "operation": "theme_extraction",
    "other_operation_label": None,
    "evidence": [{"excerpt_id": "ex_013", "speaker": "interviewee"}],
    "observations": [
        {
            "text": "faith drives the opulence",
            "tier": "author_documented",
            "evidence_ids": ["ex_013"],
        }
    ],
    "relationships": [
        {
            "source": "opulence",
            "target": "faith",
            "relationship": "equivalence",
            "tier": "model_inferred",
        }
    ],
    "interpretations": [
        {
            "text": "gold as prayer",
            "confidence": 0.9,
            "tier": "author_documented",
            "evidence_ids": ["ex_013"],
        }
    ],
    "central_theme": "Faith made material",
    "narrative_structure": {"template": "observation -> theme", "mapping": ["theme: pass_008"]},
    "title_link": None,
    "output_references": [{"passage_id": "pass_008", "role": "climax"}],
    "confidence_overall": 0.85,
}

OPS = ["theme_extraction", "other_operation"]


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Path]:
    seg = tmp_path / "segments.jsonl"
    seg.write_text("\n".join(json.dumps(s) for s in SPANS) + "\n")
    ali = tmp_path / "alignments.jsonl"
    ali.write_text("\n".join(json.dumps(a) for a in ALIGNMENTS) + "\n")
    man = tmp_path / "manifest.jsonl"
    man.write_text(json.dumps(PAIR_ROW) + "\n")
    tax = tmp_path / "taxonomy.json"
    tax.write_text(
        json.dumps(
            {
                "operations": [
                    {"name": "theme_extraction", "definition": "Find the theme."},
                    {"name": "other_operation", "definition": "escape hatch"},
                ]
            }
        )
    )
    hold = tmp_path / "holdout.json"
    hold.write_text(json.dumps({"pairs": ["06", "81"]}))
    return {"segments": seg, "alignments": ali, "manifest": man, "taxonomy": tax, "holdout": hold}


def _postprocess(raw, **kw):
    kwargs = dict(
        pair="01",
        pair_row=PAIR_ROW,
        spans=SPANS,
        alignments=ALIGNMENTS,
        valid_operations=OPS,
    )
    kwargs.update(kw)
    return postprocess(raw, **kwargs)


class TestPrompt:
    def test_contains_taxonomy_ops_and_spans(self, corpus):
        prompt = build_prompt(
            pair="01",
            spans=SPANS,
            alignments=ALIGNMENTS,
            taxonomy_path=corpus["taxonomy"],
        )
        assert "theme_extraction" in prompt
        assert "[ex_013 | author_shorthand]" in prompt
        assert "[pass_008 | paragraph]" in prompt
        # non-first-class spans and other pairs' data must not leak in
        assert "Some Interviewee" not in prompt
        # alignment context present; thematic excluded
        assert "ex_013 → pass_008 (near_verbatim)" in prompt
        assert "pass_002" not in prompt

    def test_no_overlap_pairs_get_explicit_note(self, corpus):
        interview = [s for s in SPANS if s["side"] == "interview"]
        prompt = build_prompt(
            pair="41", spans=interview, alignments=[], taxonomy_path=corpus["taxonomy"]
        )
        assert "no string alignments" in prompt

    def test_few_shot_embeds_gold_and_can_be_disabled(self, corpus):
        gold = ROOT / "experiments/pair01-hand-experiment/thought_chain_001.json"
        with_fs = build_prompt(
            pair="42",
            spans=SPANS,
            alignments=ALIGNMENTS,
            taxonomy_path=corpus["taxonomy"],
            gold_exemplar_path=gold,
        )
        without = build_prompt(
            pair="42", spans=SPANS, alignments=ALIGNMENTS, taxonomy_path=corpus["taxonomy"]
        )
        assert "GOLD EXAMPLE" in with_fs and "prayer in gold" in with_fs.lower()
        assert "GOLD EXAMPLE" not in without


class TestPostprocess:
    def test_valid_reply_becomes_chain(self):
        chain = _postprocess(VALID_RAW)
        assert isinstance(chain, ThoughtChain)
        assert chain.evidence[0].text == "It's really about acts of faith"
        assert chain.evidence[0].offset.line == 13
        assert chain.evidence[0].tier == "author_documented"
        assert chain.evidence[0].source_section == "author_shorthand"
        assert chain.evidence[0].speaker == "interviewee"

    def test_alignments_backfilled_from_store_not_model(self):
        chain = _postprocess(VALID_RAW)
        # only the near_verbatim link; thematic (candidate-only) excluded
        assert [(a.excerpt_id, a.passage_id, a.match) for a in chain.alignments] == [
            ("ex_013", "pass_008", "near_verbatim")
        ]

    def test_unknown_excerpt_id_raises(self):
        raw = {**VALID_RAW, "evidence": [{"excerpt_id": "ex_999"}]}
        with pytest.raises(ChainValidationError, match="ex_999"):
            _postprocess(raw)

    def test_unknown_passage_raises(self):
        raw = {**VALID_RAW, "output_references": [{"passage_id": "pass_777"}]}
        with pytest.raises(ChainValidationError, match="pass_777"):
            _postprocess(raw)

    def test_header_span_cited_raises(self):
        raw = {**VALID_RAW, "evidence": [{"excerpt_id": "ex_001"}]}
        with pytest.raises(ChainValidationError):
            _postprocess(raw)

    def test_title_link_bare_span_id_normalized(self):
        raw = {**VALID_RAW, "title_link": "ex_013"}
        chain = _postprocess(raw)
        assert chain.title_link.note_source == "ex_013"
        # article_title backfilled from the pair's title span
        assert chain.title_link.article_title == "A Prayer in Gold"

    def test_other_operation_needs_label(self):
        raw = {**VALID_RAW, "operation": "other_operation"}
        with pytest.raises(ChainValidationError, match="other_operation_label"):
            _postprocess(raw)


class TestExtractChain:
    def _run(self, corpus, replies, **kw):
        calls = []

        def fake_chat_json(client, model, messages, **kwargs):
            calls.append(messages)
            reply = replies[len(calls) - 1]
            if isinstance(reply, Exception):
                raise reply
            return reply

        from byline.common.config import Settings

        monkeypatch_settings = kw.pop("settings", None) or Settings(
            _env_file=None, llama_model="test-model"
        )
        import byline.editorial.extract as mod

        orig_get_client, orig_chat = mod.get_client, mod.chat_json
        mod.get_client = lambda s=None: None
        mod.chat_json = fake_chat_json
        try:
            return extract_chain(
                "01",
                segments=corpus["segments"],
                alignments_path=corpus["alignments"],
                manifest_path=corpus["manifest"],
                taxonomy_path=corpus["taxonomy"],
                holdout_path=corpus["holdout"],
                gold_exemplar_path=None,
                settings=monkeypatch_settings,
                **kw,
            ), calls
        finally:
            mod.get_client, mod.chat_json = orig_get_client, orig_chat

    def test_happy_path(self, corpus):
        (chain, meta), calls = self._run(corpus, [VALID_RAW])
        assert chain.operation == "theme_extraction"
        assert meta["few_shot"] is False  # pair 01 never gets the gold exemplar
        assert meta["repair_attempts"] is False
        assert len(calls) == 1

    def test_few_shot_skipped_for_pair_01(self, corpus):
        (_, meta), _ = self._run(corpus, [VALID_RAW], few_shot=True)
        assert meta["few_shot"] is False

    def test_holdout_pair_refused(self, corpus):
        with pytest.raises(HoldoutPairError, match="holdout"):
            extract_chain(
                "06",
                segments=corpus["segments"],
                alignments_path=corpus["alignments"],
                manifest_path=corpus["manifest"],
                taxonomy_path=corpus["taxonomy"],
                holdout_path=corpus["holdout"],
            )

    def test_repair_round_fixes_validation(self, corpus):
        bad = {**VALID_RAW, "output_references": [{"passage_id": "pass_777"}]}
        (chain, meta), calls = self._run(corpus, [bad, VALID_RAW])
        assert chain.pair_id == "01"
        assert meta["repair_attempts"] is True
        assert len(calls) == 2
        assert "pass_777" in calls[1][-1]["content"]  # problems fed back to the model

    def test_exhausted_repairs_raise_extraction_error(self, corpus):
        bad = {**VALID_RAW, "operation": "not_an_op"}
        with pytest.raises(ExtractionError, match="validation failed"):
            self._run(corpus, [bad, bad], repair_retries=1)

    def test_bad_json_raises_extraction_error(self, corpus):
        from byline.common.llm import LLMResponseError

        with pytest.raises(ExtractionError, match="not JSON"):
            self._run(corpus, [LLMResponseError("nope", "raw text")])


class TestUpsert:
    def test_writes_and_replaces_by_pair(self, tmp_path):
        out = tmp_path / "thought_chains.jsonl"
        other = {
            "pair_id": "42",
            "id": "thought_42",
        }
        out.write_text(json.dumps(other) + "\n")
        chain = _postprocess(VALID_RAW)
        n = upsert_chain(chain, out)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert n == 2
        assert {r["pair_id"] for r in rows} == {"01", "42"}
        # upsert again: no duplicate
        upsert_chain(chain, out)
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert sum(r["pair_id"] == "01" for r in rows) == 1

    def test_roundtrip_validates(self, tmp_path):
        out = tmp_path / "thought_chains.jsonl"
        chain = _postprocess(VALID_RAW)
        upsert_chain(chain, out)
        assert out.exists()
        row = json.loads(out.read_text().splitlines()[0])
        ThoughtChain.model_validate(row)  # persisted form must re-validate


def test_load_holdout_pairs():
    assert load_holdout_pairs(ROOT / "configs/holdout.json") == {
        "06",
        "28",
        "33",
        "53",
        "59",
        "63",
        "75",
        "81",
    }


@pytest.mark.skipif(
    os.environ.get("BYLINE_LIVE") != "1", reason="needs live llama-server (BYLINE_LIVE=1)"
)
def test_live_pair01_matches_gold():
    chain, meta = extract_chain("01")
    gold = json.loads(
        (ROOT / "experiments/pair01-hand-experiment/thought_chain_001.json").read_text()
    )
    assert chain.operation == gold["operation"]  # theme_extraction
    assert "faith" in chain.central_theme.lower()
    assert meta["latency_s"] < 120


def _stub_chain(pair: str) -> ThoughtChain:
    chain = postprocess(
        VALID_RAW,
        pair="01",
        pair_row=PAIR_ROW,
        spans=SPANS,
        alignments=ALIGNMENTS,
        valid_operations=OPS,
    )
    chain.pair_id = pair
    return chain


def _stub_meta(pair: str) -> dict:
    return {
        "pair_id": pair,
        "latency_s": 1.0,
        "first_call_latency_s": 0.5,
        "n_evidence": 1,
        "n_alignments_in_chain": 1,
        "repair_attempts": False,
    }


def _corpus_manifest(tmp_path: Path, pair_ids: list[str]) -> Path:
    man = tmp_path / "manifest_all.jsonl"
    man.write_text("".join(json.dumps({"pair_id": p}) + "\n" for p in pair_ids))
    return man


class TestRunCorpus:
    """Batch runner (Phase 2 step 6) — extract_chain is stubbed; no LLM needed."""

    def _paths(self, tmp_path: Path) -> dict[str, Path]:
        return {
            "out": tmp_path / "chains.jsonl",
            "failures": tmp_path / "failures.jsonl",
        }

    def test_extracts_all_non_holdout_pairs(self, corpus, tmp_path, monkeypatch):
        import byline.editorial.extract as mod

        man = _corpus_manifest(tmp_path, ["01", "42", "06"])
        seen: list[str] = []

        def stub(pair, **kw):
            seen.append(pair)
            return _stub_chain(pair), _stub_meta(pair)

        monkeypatch.setattr(mod, "extract_chain", stub)
        paths = self._paths(tmp_path)
        summary = mod.run_corpus_extract(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
        )
        assert seen == ["01", "42"]  # holdout 06 never extracted
        assert summary["extracted"] == ["01", "42"]
        assert summary["skipped_holdout"] == ["06"]
        assert summary["failures"] == []
        assert summary["operations"] == {"theme_extraction": 2}
        done = mod.load_done_pairs(paths["out"])
        assert done == {"01", "42"} and "06" not in done

    def test_resume_skips_already_extracted(self, corpus, tmp_path, monkeypatch):
        import byline.editorial.extract as mod

        paths = self._paths(tmp_path)
        upsert_chain(_stub_chain("01"), paths["out"])
        man = _corpus_manifest(tmp_path, ["01", "42"])

        def stub(pair, **kw):
            return _stub_chain(pair), _stub_meta(pair)

        monkeypatch.setattr(mod, "extract_chain", stub)
        summary = mod.run_corpus_extract(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
        )
        assert summary["skipped_done"] == ["01"]
        assert summary["extracted"] == ["42"]

    def test_force_reextracts_existing(self, corpus, tmp_path, monkeypatch):
        import byline.editorial.extract as mod

        paths = self._paths(tmp_path)
        upsert_chain(_stub_chain("01"), paths["out"])
        man = _corpus_manifest(tmp_path, ["01"])
        monkeypatch.setattr(
            mod, "extract_chain", lambda pair, **kw: (_stub_chain(pair), _stub_meta(pair))
        )
        summary = mod.run_corpus_extract(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
            force=True,
        )
        assert summary["skipped_done"] == []
        assert summary["extracted"] == ["01"]

    @pytest.mark.parametrize(
        ("message", "kind"),
        [
            ("pair 42: validation failed after 2 attempt(s): ...", "validation_failed"),
            ("pair 42: model reply was not JSON", "non_json_reply"),
            ("pair 42: repair reply was not JSON", "non_json_reply"),
        ],
    )
    def test_failures_recorded_with_kind_and_run_continues(
        self, corpus, tmp_path, monkeypatch, message, kind
    ):
        import byline.editorial.extract as mod

        man = _corpus_manifest(tmp_path, ["01", "42"])
        paths = self._paths(tmp_path)

        def stub(pair, **kw):
            if pair == "42":
                raise mod.ExtractionError(message, raw='{"broken": ')
            return _stub_chain(pair), _stub_meta(pair)

        monkeypatch.setattr(mod, "extract_chain", stub)
        summary = mod.run_corpus_extract(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
        )
        assert summary["extracted"] == ["01"]  # run survived the failure
        assert len(summary["failures"]) == 1
        entry = summary["failures"][0]
        assert entry["pair_id"] == "42" and entry["kind"] == kind
        on_disk = [json.loads(line) for line in paths["failures"].read_text().splitlines()]
        assert on_disk == summary["failures"]

    def test_unexpected_exception_is_recorded_not_raised(self, corpus, tmp_path, monkeypatch):
        import byline.editorial.extract as mod

        man = _corpus_manifest(tmp_path, ["42"])
        paths = self._paths(tmp_path)

        def stub(pair, **kw):
            raise ValueError("boom")

        monkeypatch.setattr(mod, "extract_chain", stub)
        summary = mod.run_corpus_extract(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
        )
        assert summary["failures"][0]["kind"] == "unexpected:ValueError"

    def test_holdout_contamination_in_output_raises(self, corpus, tmp_path, monkeypatch):
        import byline.editorial.extract as mod

        paths = self._paths(tmp_path)
        upsert_chain(_stub_chain("06"), paths["out"])  # planted violation
        man = _corpus_manifest(tmp_path, ["42"])
        monkeypatch.setattr(
            mod, "extract_chain", lambda pair, **kw: (_stub_chain(pair), _stub_meta(pair))
        )
        with pytest.raises(RuntimeError, match="holdout"):
            mod.run_corpus_extract(
                manifest_path=man,
                holdout_path=corpus["holdout"],
                out_path=paths["out"],
                failures_path=paths["failures"],
            )
