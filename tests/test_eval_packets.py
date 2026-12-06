"""Tests for byline.eval.packets — synthetic world, no server, no spaCy (PLAN step 7).

The packet is a pure render: spans + generation outputs (+ optional metrics
JSON) in, markdown out. Tests cover the §12 rubric presence, the source /
reference / per-condition sections, the metrics table (present and absent),
missing-unit errors, and run_packet's file layout.
"""

import json

import pytest

from byline.eval.packets import (
    HUMAN_CRITERIA,
    PacketError,
    has_full_generation,
    load_units,
    reference_title,
    render_packet,
    run_packet,
)


def span(pair, span_id, side, section, text, line):
    return {
        "pair_id": pair,
        "span_id": span_id,
        "side": side,
        "source_section": section,
        "text": text,
        "start_line": line,
    }


SPANS = [
    span("06", "ex_001", "interview", "author_shorthand", "notes line one", 1),
    span("06", "ex_002", "interview", "qa_answer", "and the second one", 2),
    span("06", "pass_001", "article", "title", "A Prayer in Gold", 1),
    span("06", "pass_002", "article", "paragraph", "The published lede.", 3),
]

TITLELESS_SPANS = [
    span("30", "ex_001", "interview", "author_shorthand", "note", 1),
    span("30", "pass_001", "article", "paragraph", "Lede opens the article.", 1),
]


def write_unit(gen_dir, pair, cond, article="Generated article text.", manifest=None):
    unit = gen_dir / pair / cond
    unit.mkdir(parents=True, exist_ok=True)
    (unit / "article.md").write_text(article + "\n", encoding="utf-8")
    m = {
        "pair_id": pair,
        "condition": cond,
        "generated_at": "2026-12-06T00:00:00+00:00",
        "prompt_sha256": "a" * 64,
        "prompt_token_estimate": 5000,
        "prompt_tokens": 4900,
        "completion_tokens": 1200,
        "latency_s": 15.0,
        "retrieved_pair_ids": ["01", "42"],
    }
    m.update(manifest or {})
    (unit / "manifest.json").write_text(json.dumps(m), encoding="utf-8")


@pytest.fixture
def world(tmp_path):
    gen = tmp_path / "generation"
    for cond in "ABCD":
        write_unit(gen, "06", cond)
    seg = tmp_path / "segments.jsonl"
    seg.write_text("".join(json.dumps(s) + "\n" for s in SPANS), encoding="utf-8")
    return {"gen": gen, "seg": seg, "eval": tmp_path / "eval"}


# ------------------------------------------------------------------ render


def test_render_contains_all_required_sections(world):
    text = render_packet("06", spans=SPANS, gen_dir=world["gen"])
    # sources + reference
    assert "## Source interview" in text
    assert "notes line one" in text
    assert "## Reference article" in text
    assert "The published lede." in text
    assert "A Prayer in Gold" in text
    # all four conditions, in ladder order, with articles
    positions = [text.index(f"## Condition {c} —") for c in "ABCD"]
    assert positions == sorted(positions)
    for _cond in "ABCD":
        assert "Generated article text." in text
    # manifest snapshot per unit
    assert text.count("Retrieved pair ids: 01, 42") == 4


def test_render_rubric_covers_every_human_criterion_per_condition(world):
    text = render_packet("06", spans=SPANS, gen_dir=world["gen"])
    for cond in "ABCD":
        block = text.split(f"## Condition {cond} —")[1]
        # bound the block at the next top-level heading (Overall, or next cond)
        block = block.split("\n## ")[0]
        for name, _desc in HUMAN_CRITERIA:
            assert f"**{name}**" in block, f"missing {name} in condition {cond}"
        assert "Fidelity flag" in block
        assert block.count("- [ ]") == len(HUMAN_CRITERIA) + 1
    # overall ranking questions
    assert "Rank the four conditions" in text


def test_render_metrics_table_when_available(world):
    metrics = {
        "units": {
            c: {
                "quote_accuracy": {
                    "counts": {
                        "verbatim": 1,
                        "near_verbatim": 2,
                        "paraphrase": 0,
                        "unsupported": 1,
                    }
                },
                "source_fidelity": {"traceable_rate_0.55": 0.9},
                "structural_similarity": {"pos_ngram_jaccard": 0.1, "mean_len_gap": 5.0},
                "lexical_consistency": {"ttr_gap": 0.05},
                "efficiency": {"word_count": 800},
                "provenance_integrity": {"all_ok": True},
            }
            for c in "ABCD"
        }
    }
    text = render_packet("06", spans=SPANS, gen_dir=world["gen"], metrics=metrics)
    assert "Auto-metrics summary" in text
    assert text.count("| A | 800 ") == 1
    assert "1/2/0/1" in text
    assert "**FAIL**" not in text


def test_render_without_metrics_says_so(world):
    text = render_packet("06", spans=SPANS, gen_dir=world["gen"])
    assert "No auto metrics yet" in text


# ------------------------------------------------------------------ loading


def test_load_units_missing_article_raises_with_hint(tmp_path):
    write_unit(tmp_path, "06", "A")
    with pytest.raises(PacketError, match="byline generate"):
        load_units(tmp_path, "06")


def test_load_units_corrupt_manifest_raises(tmp_path):
    write_unit(tmp_path, "06", "A")
    (tmp_path / "06" / "A" / "manifest.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(PacketError, match="corrupt manifest"):
        load_units(tmp_path, "06")


def test_has_full_generation(tmp_path):
    write_unit(tmp_path, "06", "A")
    assert not has_full_generation(tmp_path, "06", ("A", "B"))
    write_unit(tmp_path, "06", "B")
    assert has_full_generation(tmp_path, "06", ("A", "B"))


def test_reference_title_and_titleless(world):
    assert reference_title(SPANS) == "A Prayer in Gold"
    assert "no title line" in reference_title(TITLELESS_SPANS)


def test_render_without_interview_raises(world):
    with pytest.raises(PacketError, match="no first-class interview"):
        render_packet("06", spans=[], gen_dir=world["gen"])


# ------------------------------------------------------------------ run_packet


def test_run_packet_writes_expected_path(world):
    path = run_packet(
        "06",
        gen_dir=world["gen"],
        segments_path=world["seg"],
        eval_dir=world["eval"],
    )
    assert path == world["eval"] / "06.md"
    text = path.read_text(encoding="utf-8")
    assert "# Human Eval Packet — Pair 06" in text
    # metrics.json next to the packet is picked up automatically
    metrics_dir = world["eval"] / "06"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "metrics.json").write_text(json.dumps({"units": {}}), encoding="utf-8")
    path2 = run_packet(
        "06",
        gen_dir=world["gen"],
        segments_path=world["seg"],
        eval_dir=world["eval"],
    )
    assert "Auto-metrics summary" in path2.read_text(encoding="utf-8")


def test_run_packet_missing_pair_raises(world):
    with pytest.raises((PacketError, FileNotFoundError)):
        run_packet(
            "99",
            gen_dir=world["gen"],
            segments_path=world["seg"],
            eval_dir=world["eval"],
        )
