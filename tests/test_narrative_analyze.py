"""Tests for byline.narrative.analyze — mocked LLM, no server needed.

One live test (pair 01 end-to-end) is gated by BYLINE_LIVE=1.
"""

import json
import os
from pathlib import Path

import pytest

from byline.narrative.analyze import (
    NarrativeAnalysisError,
    build_prompt,
    load_done_pairs,
    load_paragraph_span_rows,
    normalize_template_name,
    postprocess,
    upsert_record,
)
from byline.narrative.schema import NarrativeRecord, NarrativeValidationError

ROOT = Path(__file__).resolve().parents[1]
OBS_TEMPLATE = "observation → evidence → interpretation → conclusion"

TITLE_SPAN = {
    "span_id": "pass_001",
    "pair_id": "01",
    "side": "article",
    "source_file": "01-article-x.txt",
    "start_line": 1,
    "end_line": 1,
    "source_section": "title",
    "text": "A Prayer in Gold",
    "flags": [],
}
PARA_SPANS = [
    {
        "span_id": f"pass_{i:03d}",
        "pair_id": "01",
        "side": "article",
        "source_file": "01-article-x.txt",
        "start_line": i,
        "end_line": i,
        "source_section": "paragraph",
        "text": text,
        "flags": [],
    }
    for i, text in [
        (3, "Louis XIV was known for opulence and sacred treasure."),
        (5, "More than 60 objects are on display, “prayer in gold.”"),
        (7, "The exhibition must be seen in person to be believed."),
    ]
]
BYLINE_SPAN = {
    "span_id": "pass_009",
    "pair_id": "01",
    "side": "article",
    "source_file": "01-article-x.txt",
    "start_line": 9,
    "end_line": 9,
    "source_section": "byline",
    "text": "LINDSEY WILSON",
    "flags": [],
}
SPANS = [TITLE_SPAN, *PARA_SPANS, BYLINE_SPAN]


def _sent(i: int, text: str, words: list[str]) -> dict:
    return {"sent": i, "text": text, "tokens": [{"text": w} for w in words]}


SENTENCES = [
    _sent(0, TITLE_SPAN["text"], ["A", "Prayer", "in", "Gold"]),
    _sent(
        1,
        PARA_SPANS[0]["text"],
        ["Louis", "XIV", "was", "known", "for", "opulence", "and", "sacred", "treasure"],
    ),
    _sent(
        2,
        PARA_SPANS[1]["text"],
        ["More", "than", "60", "objects", "are", "on", "display", "prayer", "in", "gold"],
    ),
    _sent(
        3,
        PARA_SPANS[2]["text"],
        ["The", "exhibition", "must", "be", "seen", "in", "person", "to", "be", "believed"],
    ),
]

PAIR_ROW = {
    "pair_id": "01",
    "interview_format": "notes",
    "interview_file": "01-interview-x.txt",
    "article_file": "01-article-x.txt",
}

VALID_RAW = {
    "template": OBS_TEMPLATE,
    "template_rationale": None,
    "paragraph_roles": [
        {"span_id": "pass_003", "role": "opening"},
        {"span_id": "pass_005", "role": "evidence"},
        {"span_id": "pass_007", "role": "conclusion"},
    ],
    "theme_intro_span": "pass_005",
    "resolution": "resolved",
    "emphasis": None,
    "confidence_overall": 0.85,
}


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Path]:
    seg = tmp_path / "segments.jsonl"
    seg.write_text("\n".join(json.dumps(s) for s in SPANS) + "\n")
    man = tmp_path / "manifest.jsonl"
    man.write_text(json.dumps(PAIR_ROW) + "\n")
    parse = tmp_path / "parse"
    parse.mkdir()
    (parse / "01-article-x.jsonl").write_text("\n".join(json.dumps(s) for s in SENTENCES) + "\n")
    tpl = tmp_path / "templates.json"
    tpl.write_text(
        json.dumps(
            {
                "templates": [
                    {
                        "name": OBS_TEMPLATE,
                        "steps": ["observation", "evidence", "interpretation", "conclusion"],
                        "exemplars": [],
                        "pilot_pairs": [],
                    },
                ]
            }
        )
    )
    hold = tmp_path / "holdout.json"
    hold.write_text(json.dumps({"pairs": ["06", "81"]}))
    return {"segments": seg, "manifest": man, "parse": parse, "templates": tpl, "holdout": hold}


def _computed(corpus):
    from byline.narrative.metrics import compute_metrics

    return compute_metrics("01", segments_path=corpus["segments"], parse_dir=corpus["parse"])


def _computed_in(tmp: Path):
    from byline.narrative.metrics import compute_metrics

    return compute_metrics("01", segments_path=tmp / "segments.jsonl", parse_dir=tmp / "parse")


def _postprocess(raw, corpus):
    from byline.narrative.schema import load_template_names

    return postprocess(
        raw,
        pair="01",
        computed=_computed(corpus),
        paragraph_rows=load_paragraph_span_rows(corpus["segments"], "01"),
        valid_templates=load_template_names(corpus["templates"]),
    )


class TestNormalize:
    def test_arrow_variants_fold(self):
        assert normalize_template_name("a -> b -> c") == "a → b → c"
        assert normalize_template_name("a ->b->c") == "a → b → c"
        assert normalize_template_name("a → b → c") == "a → b → c"
        assert normalize_template_name(OBS_TEMPLATE) == OBS_TEMPLATE


class TestPrompt:
    def test_lists_templates_verbatim_and_every_paragraph(self, corpus):
        from byline.narrative.schema import load_template_names

        prompt = build_prompt(
            computed=_computed(corpus),
            paragraph_rows=load_paragraph_span_rows(corpus["segments"], "01"),
            valid_templates=load_template_names(corpus["templates"]),
            article_name="01-article-x.txt",
        )
        assert f'"{OBS_TEMPLATE}"' in prompt  # verbatim name incl. arrows
        for span in PARA_SPANS:
            assert f"[{span['span_id']}]" in prompt
        assert "[pass_001]" not in prompt and "[pass_009]" not in prompt  # no title/byline
        assert "tokens per paragraph:" in prompt  # deterministic context, not model math

    def test_lede_as_title_disables_title_line(self, tmp_path):
        computed = self._lede_corpus(tmp_path)
        assert computed["suspected_lede"] is True and computed["title"] is None

    def _lede_corpus(self, tmp_path):
        """Minimal corpus where the title span is a 250-char lede (pairs 30/84/85 case)."""
        lede_span = dict(TITLE_SPAN, text="L" * 250)
        (tmp_path / "segments.jsonl").write_text(
            json.dumps(lede_span) + "\n" + "\n".join(json.dumps(s) for s in PARA_SPANS) + "\n"
        )
        parse = tmp_path / "parse"
        parse.mkdir()
        (parse / "01-article-x.jsonl").write_text(
            "\n".join(json.dumps(s) for s in SENTENCES) + "\n"
        )
        return _computed_in(tmp_path)


class TestPostprocess:
    def test_valid_reply_becomes_record(self, corpus):
        rec = _postprocess(VALID_RAW, corpus)
        assert rec.template.name == OBS_TEMPLATE
        assert rec.resolution == "resolved"
        assert rec.theme_intro_span == "pass_005"
        assert rec.theme_intro_tier == "model_inferred"

    def test_deterministic_fields_come_from_pipeline(self, corpus):
        rec = _postprocess(VALID_RAW, corpus)
        assert rec.article_title == "A Prayer in Gold"
        assert rec.suspected_lede is False
        assert rec.metrics.n_paragraphs == 3
        assert rec.opening_strategy is not None  # deterministic, not model-asserted
        assert rec.conclusion_type is not None

    def test_arrow_drift_template_accepted(self, corpus):
        raw = dict(VALID_RAW, template="observation -> evidence -> interpretation -> conclusion")
        assert _postprocess(raw, corpus).template.name == OBS_TEMPLATE

    def test_unknown_template_rejected(self, corpus):
        raw = dict(VALID_RAW, template="hero's journey (proposed)")
        with pytest.raises(NarrativeValidationError):
            _postprocess(raw, corpus)

    def test_unknown_span_rejected(self, corpus):
        raw = dict(
            VALID_RAW,
            paragraph_roles=[
                {"span_id": "ex_013", "role": "opening"},
                *VALID_RAW["paragraph_roles"][1:],
            ],
        )
        with pytest.raises(NarrativeValidationError):
            _postprocess(raw, corpus)

    def test_missing_paragraph_role_rejected(self, corpus):
        raw = dict(VALID_RAW, paragraph_roles=VALID_RAW["paragraph_roles"][:2])
        with pytest.raises(NarrativeValidationError):
            _postprocess(raw, corpus)

    def test_no_conclusion_role_rejected(self, corpus):
        raw = dict(
            VALID_RAW,
            paragraph_roles=[
                {"span_id": "pass_003", "role": "opening"},
                {"span_id": "pass_005", "role": "evidence"},
                {"span_id": "pass_007", "role": "climax"},
            ],
        )
        with pytest.raises(NarrativeValidationError):
            _postprocess(raw, corpus)

    def test_theme_intro_span_must_be_paragraph(self, corpus):
        raw = dict(VALID_RAW, theme_intro_span="pass_001")  # the title span
        with pytest.raises(NarrativeValidationError):
            _postprocess(raw, corpus)


class TestAnalyzeNarrative:
    def _run(self, corpus, replies, **kw):
        calls = []

        def fake_chat_json(client, model, messages, **kwargs):
            calls.append(messages)
            reply = replies[len(calls) - 1]
            if isinstance(reply, Exception):
                raise reply
            return reply

        import byline.narrative.analyze as mod
        from byline.common.config import Settings

        orig_get_client, orig_chat = mod.get_client, mod.chat_json
        mod.get_client = lambda s=None: None
        mod.chat_json = fake_chat_json
        try:
            return mod.analyze_narrative(
                "01",
                segments=corpus["segments"],
                parse_dir=corpus["parse"],
                manifest_path=corpus["manifest"],
                templates_path=corpus["templates"],
                holdout_path=corpus["holdout"],
                settings=kw.pop("settings", None)
                or Settings(_env_file=None, llama_model="test-model"),
                **kw,
            ), calls
        finally:
            mod.get_client, mod.chat_json = orig_get_client, orig_chat

    def test_happy_path(self, corpus):
        (rec, meta), calls = self._run(corpus, [VALID_RAW])
        assert rec.template.name == OBS_TEMPLATE
        assert meta["n_paragraphs"] == 3
        assert meta["repair_attempts"] is False
        assert len(calls) == 1

    def test_repair_round_fixes_validation(self, corpus):
        bad = dict(VALID_RAW, paragraph_roles=VALID_RAW["paragraph_roles"][:2])
        (rec, meta), calls = self._run(corpus, [bad, VALID_RAW])
        assert rec.template.name == OBS_TEMPLATE
        assert meta["repair_attempts"] is True
        assert len(calls) == 2

    def test_exhausted_repairs_raise(self, corpus):
        bad = dict(VALID_RAW, template="not a template")
        with pytest.raises(NarrativeAnalysisError):
            self._run(corpus, [bad, bad])

    def test_bad_json_raises(self, corpus):
        from byline.common.llm import LLMResponseError

        err = LLMResponseError("not json", raw="oops")
        with pytest.raises(NarrativeAnalysisError):
            self._run(corpus, [err])

    def test_holdout_pair_refused(self, corpus):
        import byline.narrative.analyze as mod
        from byline.editorial.extract import HoldoutPairError

        with pytest.raises(HoldoutPairError):
            mod.analyze_narrative(
                "06",
                segments=corpus["segments"],
                parse_dir=corpus["parse"],
                manifest_path=corpus["manifest"],
                templates_path=corpus["templates"],
                holdout_path=corpus["holdout"],
            )

    def test_missing_parse_file_raises(self, corpus, tmp_path):
        # a pair whose article has no parse file should surface as a loud error,
        # not a silent empty record
        import byline.narrative.analyze as mod

        with pytest.raises(FileNotFoundError):
            mod.analyze_narrative(
                "01",
                segments=corpus["segments"],
                parse_dir=tmp_path / "nope",
                manifest_path=corpus["manifest"],
                templates_path=corpus["templates"],
                holdout_path=corpus["holdout"],
            )


class TestUpsert:
    def test_writes_and_replaces_by_pair(self, tmp_path):
        out = tmp_path / "narrative.jsonl"
        rec = _postprocess(VALID_RAW, _lede_free_corpus())
        rec2 = rec.model_copy(update={"pair_id": "02"})
        rec3 = rec.model_copy(update={"resolution": "ambiguous"})
        assert upsert_record(rec, out) == 1
        upsert_record(rec2, out)
        assert upsert_record(rec3, out) == 2
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert {r["pair_id"] for r in rows} == {"01", "02"}
        assert [r for r in rows if r["pair_id"] == "01"][0]["resolution"] == "ambiguous"

    def test_roundtrip_validates(self, tmp_path):
        out = tmp_path / "narrative.jsonl"
        rec = _postprocess(VALID_RAW, _lede_free_corpus())
        upsert_record(rec, out)
        row = json.loads(out.read_text().splitlines()[0])
        NarrativeRecord.model_validate(row)


def _lede_free_corpus():
    """The standard fixture corpus, without pytest plumbing (for upsert tests)."""
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    (tmp / "segments.jsonl").write_text("\n".join(json.dumps(s) for s in SPANS) + "\n")
    parse = tmp / "parse"
    parse.mkdir()
    (parse / "01-article-x.jsonl").write_text("\n".join(json.dumps(s) for s in SENTENCES) + "\n")
    (tmp / "templates.json").write_text(
        json.dumps({"templates": [{"name": OBS_TEMPLATE, "steps": [], "exemplars": []}]})
    )
    return {
        "segments": tmp / "segments.jsonl",
        "parse": tmp / "parse",
        "templates": tmp / "templates.json",
    }


@pytest.mark.skipif(
    os.environ.get("BYLINE_LIVE") != "1", reason="needs live llama-server (BYLINE_LIVE=1)"
)
def _stub_record(pair: str, template: str = OBS_TEMPLATE) -> NarrativeRecord:
    from byline.narrative.schema import NarrativeMetrics, ParagraphRole, TemplateAssignment

    return NarrativeRecord(
        pair_id=pair,
        metrics=NarrativeMetrics(
            n_paragraphs=3,
            paragraph_token_counts=[10, 12, 8],
            paragraph_quote_counts=[0, 1, 0],
            paragraph_sentence_counts=[1, 1, 1],
            sentence_token_mean=10.0,
            quote_sentence_ratio=1 / 3,
        ),
        opening_strategy="statement",
        conclusion_type="statement_close",
        resolution="resolved",
        template=TemplateAssignment(name=template),
        paragraph_roles=[
            ParagraphRole(span_id="pass_003", role="opening"),
            ParagraphRole(span_id="pass_005", role="evidence"),
            ParagraphRole(span_id="pass_007", role="conclusion"),
        ],
        confidence_overall=0.8,
    )


def _stub_meta(pair: str) -> dict:
    return {
        "pair_id": pair,
        "latency_s": 1.0,
        "first_call_latency_s": 0.5,
        "thinking": False,
        "max_tokens": 4096,
        "temperature": 0.3,
        "n_paragraphs": 3,
        "repair_attempts": False,
    }


class TestRunCorpusNarrative:
    """Batch runner (Phase 3 step 5) — analyze_narrative is stubbed; no LLM needed."""

    def _paths(self, tmp_path: Path) -> dict[str, Path]:
        return {
            "out": tmp_path / "narrative.jsonl",
            "failures": tmp_path / "failures.jsonl",
        }

    def _manifest(self, tmp_path: Path, pair_ids: list[str]) -> Path:
        man = tmp_path / "manifest_all.jsonl"
        man.write_text("".join(json.dumps({"pair_id": p}) + "\n" for p in pair_ids))
        return man

    def test_analyzes_all_non_holdout_pairs(self, corpus, tmp_path, monkeypatch):
        import byline.narrative.analyze as mod

        man = self._manifest(tmp_path, ["01", "42", "06"])
        seen: list[str] = []

        def stub(pair, **kw):
            seen.append(pair)
            return _stub_record(pair), _stub_meta(pair)

        monkeypatch.setattr(mod, "analyze_narrative", stub)
        paths = self._paths(tmp_path)
        summary = mod.run_corpus_narrative(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
        )
        assert seen == ["01", "42"]  # holdout 06 never analyzed
        assert summary["analyzed"] == ["01", "42"]
        assert summary["skipped_holdout"] == ["06"]
        assert summary["failures"] == []
        assert summary["templates"] == {OBS_TEMPLATE: 2}
        assert summary["resolutions"] == {"resolved": 2}
        done = load_done_pairs(paths["out"])
        assert done == {"01", "42"} and "06" not in done

    def test_resume_skips_already_analyzed(self, corpus, tmp_path, monkeypatch):
        import byline.narrative.analyze as mod

        paths = self._paths(tmp_path)
        upsert_record(_stub_record("01"), paths["out"])
        man = self._manifest(tmp_path, ["01", "42"])
        monkeypatch.setattr(
            mod, "analyze_narrative", lambda pair, **kw: (_stub_record(pair), _stub_meta(pair))
        )
        summary = mod.run_corpus_narrative(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
        )
        assert summary["skipped_done"] == ["01"]
        assert summary["analyzed"] == ["42"]

    def test_force_reanalyzes_existing(self, corpus, tmp_path, monkeypatch):
        import byline.narrative.analyze as mod

        paths = self._paths(tmp_path)
        upsert_record(_stub_record("01"), paths["out"])
        man = self._manifest(tmp_path, ["01"])
        monkeypatch.setattr(
            mod, "analyze_narrative", lambda pair, **kw: (_stub_record(pair), _stub_meta(pair))
        )
        summary = mod.run_corpus_narrative(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
            force=True,
        )
        assert summary["skipped_done"] == []
        assert summary["analyzed"] == ["01"]

    @pytest.mark.parametrize(
        ("message", "kind"),
        [
            ("pair 42: validation failed after 2 attempt(s): ...", "validation_failed"),
            ("pair 42: model reply was not JSON", "non_json_reply"),
        ],
    )
    def test_failures_recorded_with_kind_and_run_continues(
        self, corpus, tmp_path, monkeypatch, message, kind
    ):
        import byline.narrative.analyze as mod

        man = self._manifest(tmp_path, ["01", "42"])
        paths = self._paths(tmp_path)

        def stub(pair, **kw):
            if pair == "42":
                raise mod.NarrativeAnalysisError(message, raw='{"broken": ')
            return _stub_record(pair), _stub_meta(pair)

        monkeypatch.setattr(mod, "analyze_narrative", stub)
        summary = mod.run_corpus_narrative(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
        )
        assert summary["analyzed"] == ["01"]  # run survived the failure
        assert len(summary["failures"]) == 1
        entry = summary["failures"][0]
        assert entry["pair_id"] == "42" and entry["kind"] == kind
        on_disk = [json.loads(line) for line in paths["failures"].read_text().splitlines()]
        assert on_disk == summary["failures"]

    def test_unexpected_exception_is_recorded_not_raised(self, corpus, tmp_path, monkeypatch):
        import byline.narrative.analyze as mod

        man = self._manifest(tmp_path, ["42"])
        paths = self._paths(tmp_path)

        def stub(pair, **kw):
            raise ValueError("boom")

        monkeypatch.setattr(mod, "analyze_narrative", stub)
        summary = mod.run_corpus_narrative(
            manifest_path=man,
            holdout_path=corpus["holdout"],
            out_path=paths["out"],
            failures_path=paths["failures"],
        )
        assert summary["failures"][0]["kind"] == "unexpected:ValueError"

    def test_holdout_contamination_in_output_raises(self, corpus, tmp_path, monkeypatch):
        import byline.narrative.analyze as mod

        paths = self._paths(tmp_path)
        upsert_record(_stub_record("06"), paths["out"])  # planted violation
        man = self._manifest(tmp_path, ["42"])
        monkeypatch.setattr(
            mod, "analyze_narrative", lambda pair, **kw: (_stub_record(pair), _stub_meta(pair))
        )
        with pytest.raises(RuntimeError, match="holdout"):
            mod.run_corpus_narrative(
                manifest_path=man,
                holdout_path=corpus["holdout"],
                out_path=paths["out"],
                failures_path=paths["failures"],
            )


def test_live_pair01_matches_gold_skeleton():
    """Step-4 acceptance: pair 01 record validates and its template plausibly
    matches the gold chain skeleton (gold thought_chain_001.json names the same
    template, modulo arrow style)."""
    from byline.narrative.analyze import analyze_narrative

    gold = json.loads(
        (ROOT / "experiments/pair01-hand-experiment/thought_chain_001.json").read_text()
    )
    gold_template = normalize_template_name(gold["narrative_structure"]["template"])

    record, meta = analyze_narrative("01")
    from byline.narrative.schema import load_template_names

    valid = load_template_names(ROOT / "configs/narrative_templates.json")
    assert record.template.name in valid
    assert record.metrics.n_paragraphs > 0
    assert record.template.name == gold_template  # pilot 01 + gold agree on this one
