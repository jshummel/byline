"""Tests for byline.store.vectors — mocked HTTP (live test gated by BYLINE_LIVE)."""

import json
import os
from pathlib import Path

import httpx
import numpy as np
import pytest
from openai import OpenAI

from byline.store.vectors import (
    CHANNEL,
    SemanticCoverageError,
    aggregate_sides,
    build_semantic,
    cache_key,
    collect_vectors,
    load_side_paragraphs,
    side_sections,
)

MODEL = "test-embed"


def _span(pair: str, side: str, span_id: str, text: str, line: int, section: str) -> dict:
    return {
        "pair_id": pair,
        "side": side,
        "span_id": span_id,
        "text": text,
        "start_line": line,
        "source_section": section,
    }


def _segments_file(path: Path) -> Path:
    rows = [
        # pair 01 article: paragraphs + noise (title/byline excluded)
        _span("01", "article", "pass_001", "Alpha paragraph.", 1, "paragraph"),
        _span("01", "article", "pass_002", "Beta paragraph.", 2, "paragraph"),
        _span("01", "article", "ttl_001", "A title:", 3, "title"),
        _span("01", "article", "by_001", "By Jane Doe", 4, "byline"),
        # pair 01 interview: first-class + noise (header/question_prompt excluded)
        _span("01", "interview", "ex_001", "Header line", 1, "header"),
        _span("01", "interview", "ex_002", "Question: why?", 2, "question_prompt"),
        _span("01", "interview", "ex_003", "I said yes.", 3, "author_shorthand"),
        _span("01", "interview", "ex_004", "She said sure.", 4, "qa_answer"),
        # pair 02 article only
        _span("02", "article", "pass_001", "Gamma paragraph.", 1, "paragraph"),
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _mock_client(counter: list | None = None, dim: int = 4) -> OpenAI:
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        texts = body["input"]
        if counter is not None:
            counter.extend(texts)
        # deterministic pseudo-vector per text so cache identity is checkable
        data = [
            {
                "index": i,
                "object": "embedding",
                "embedding": [float(ord(t[0]) + i)] + [0.0] * (dim - 1) if t else [0.0] * dim,
            }
            for i, t in enumerate(texts)
        ]
        return httpx.Response(200, json={"object": "list", "model": MODEL, "data": data})

    return OpenAI(
        base_url="http://mock-embed/v1",
        api_key="x",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


class TestScope:
    def test_side_sections(self):
        assert side_sections("article") == {"paragraph"}
        assert side_sections("interview") == {"author_shorthand", "qa_answer"}
        with pytest.raises(ValueError):
            side_sections("bogus")

    def test_paragraph_filtering_and_order(self, tmp_path):
        seg = _segments_file(tmp_path / "segments.jsonl")
        spans = load_side_paragraphs(seg)
        got = [(s["pair_id"], s["side"], s["span_id"]) for s in spans]
        assert got == [
            ("01", "article", "pass_001"),
            ("01", "article", "pass_002"),
            ("01", "interview", "ex_003"),
            ("01", "interview", "ex_004"),
            ("02", "article", "pass_001"),
        ]

    def test_cache_key_includes_text(self):
        s = _span("01", "article", "pass_001", "same", 1, "paragraph")
        s2 = _span("01", "article", "pass_001", "different", 1, "paragraph")
        assert cache_key("01", s) != cache_key("01", s2)
        assert cache_key("01", s) == cache_key(
            "01", _span("01", "article", "pass_001", "same", 9, "paragraph")
        )


class TestCollectVectors:
    def test_first_run_embeds_all(self, tmp_path):
        seg = _segments_file(tmp_path / "segments.jsonl")
        spans = load_side_paragraphs(seg)
        seen: list[str] = []
        vectors, missing = collect_vectors(
            spans, tmp_path / "cache", client=_mock_client(seen), model=MODEL
        )
        assert missing == []
        assert sorted(seen) == sorted(s["text"] for s in spans)
        assert {k: len(v) for k, v in vectors.items()} == {
            ("01", "article"): 2,
            ("01", "interview"): 2,
            ("02", "article"): 1,
        }
        assert list((tmp_path / "cache").glob("*.npy"))

    def test_second_run_is_cache_noop(self, tmp_path):
        seg = _segments_file(tmp_path / "segments.jsonl")
        spans = load_side_paragraphs(seg)
        cache = tmp_path / "cache"
        first, _ = collect_vectors(spans, cache, client=_mock_client(), model=MODEL)
        seen: list[str] = []
        second, missing = collect_vectors(spans, cache, client=_mock_client(seen), model=MODEL)
        assert missing == [] and seen == []  # no server calls
        assert set(second) == set(first)
        for key in first:
            assert np.array_equal(np.vstack(second[key]), np.vstack(first[key]))

    def test_changed_text_reembeds_only_that_span(self, tmp_path):
        seg = _segments_file(tmp_path / "segments.jsonl")
        spans = load_side_paragraphs(seg)
        cache = tmp_path / "cache"
        collect_vectors(spans, cache, client=_mock_client(), model=MODEL)
        spans[0]["text"] = "Alpha paragraph, edited."
        seen: list[str] = []
        _, missing = collect_vectors(spans, cache, client=_mock_client(seen), model=MODEL)
        assert missing == []
        assert seen == ["Alpha paragraph, edited."]

    def test_dry_run_without_client_lists_missing(self, tmp_path):
        seg = _segments_file(tmp_path / "segments.jsonl")
        spans = load_side_paragraphs(seg)
        _, missing = collect_vectors(spans, tmp_path / "cache")
        assert len(missing) == len(spans)

    def test_only_sides_leaves_other_side_missing(self, tmp_path):
        seg = _segments_file(tmp_path / "segments.jsonl")
        spans = load_side_paragraphs(seg)
        seen: list[str] = []
        vectors, missing = collect_vectors(
            spans,
            tmp_path / "cache",
            client=_mock_client(seen),
            model=MODEL,
            only_sides=("article",),
        )
        assert set(vectors) == {("01", "article"), ("02", "article")}
        assert {s["side"] for s in missing} == {"interview"}
        assert sorted(seen) == ["Alpha paragraph.", "Beta paragraph.", "Gamma paragraph."]

    def test_only_sides_still_reads_its_cache(self, tmp_path):
        seg = _segments_file(tmp_path / "segments.jsonl")
        spans = load_side_paragraphs(seg)
        cache = tmp_path / "cache"
        collect_vectors(spans, cache, client=_mock_client(), model=MODEL)
        seen: list[str] = []
        vectors, missing = collect_vectors(
            spans, cache, client=_mock_client(seen), model=MODEL, only_sides=("interview",)
        )
        assert missing == [] and seen == []
        assert set(vectors) == {("01", "article"), ("01", "interview"), ("02", "article")}


class TestAggregateAndBuild:
    def test_aggregate_l2_norm_and_rows(self):
        vectors = {
            ("01", "article"): [np.array([3.0, 4.0]), np.array([0.0, 2.0])],
            ("01", "interview"): [np.array([1.0, 0.0])],
        }
        rows, matrix = aggregate_sides(vectors)
        assert [(r["pair_id"], r["side"], r["n_paragraphs"]) for r in rows] == [
            ("01", "article", 2),
            ("01", "interview", 1),
        ]
        norms = np.linalg.norm(matrix, axis=1)
        assert np.allclose(norms, 1.0)
        assert matrix.dtype == np.float32

    def test_aggregate_zero_vector_raises(self):
        with pytest.raises(SemanticCoverageError):
            aggregate_sides({("01", "article"): [np.zeros(2)]})

    def test_build_writes_store_and_metadata(self, tmp_path):
        seg = _segments_file(tmp_path / "segments.jsonl")
        indices = tmp_path / "indices"
        info = build_semantic(
            seg, indices, cache_dir=tmp_path / "cache", client=_mock_client(), model=MODEL
        )
        assert info["n_rows"] == 3 and info["dim"] == 4 and info["n_paragraphs"] == 5
        matrix = np.load(indices / f"{CHANNEL}.npy")
        assert matrix.shape == (3, 4)
        sidecar = json.loads((indices / f"{CHANNEL}.json").read_text(encoding="utf-8"))
        assert sidecar["normalized"] == "l2"
        assert "symmetric" in sidecar["task_prefixes"]
        assert sidecar["model"] == MODEL
        assert [(r["pair_id"], r["side"]) for r in sidecar["rows"]] == [
            ("01", "article"),
            ("01", "interview"),
            ("02", "article"),
        ]

    def test_build_raises_when_cache_incomplete(self, tmp_path):
        seg = _segments_file(tmp_path / "segments.jsonl")
        with pytest.raises(SemanticCoverageError, match="no cached vector"):
            build_semantic(
                seg,
                tmp_path / "indices",
                cache_dir=tmp_path / "cache",
                client=None,
                model=MODEL,
            )

    def test_build_empty_segments_raises(self, tmp_path):
        seg = tmp_path / "empty.jsonl"
        seg.write_text("", encoding="utf-8")
        with pytest.raises(SemanticCoverageError, match="no paragraph spans"):
            build_semantic(
                seg,
                tmp_path / "indices",
                cache_dir=tmp_path / "cache",
                client=_mock_client(),
                model=MODEL,
            )


@pytest.mark.skipif(
    os.environ.get("BYLINE_LIVE") != "1", reason="needs live embed server (BYLINE_LIVE=1)"
)
def test_live_pair01_sensible(tmp_path):
    """Live: pair-01 side vectors — same-pair article↔interview cosine beats unrelated."""
    from byline.common.config import Settings
    from byline.common.embed import get_embed_client
    from byline.store.vectors import collect_vectors

    s = Settings()
    client = get_embed_client(s)
    seg = Path("data/derived/segments.jsonl")
    spans = [
        r
        for r in (json.loads(line) for line in seg.open(encoding="utf-8"))
        if r["pair_id"] in ("01", "42") and r["source_section"] in side_sections(r["side"])
    ]
    vectors, missing = collect_vectors(
        spans, tmp_path / "cache", client=client, model=s.embed_model
    )
    assert missing == []

    def side_vec(pair: str, side: str) -> np.ndarray:
        v = np.vstack(vectors[(pair, side)]).mean(axis=0)
        return v / np.linalg.norm(v)

    art01 = side_vec("01", "article")
    int01 = side_vec("01", "interview")
    int42 = side_vec("42", "interview")
    same = float(art01 @ int01)
    cross = float(art01 @ int42)
    assert same > cross, f"same-pair {same:.3f} should beat unrelated {cross:.3f}"
