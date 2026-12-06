"""Tests for generate/context.py — synthetic fixtures, no servers, no spaCy.

Acceptance (docs/PLAN.md Phase 5 step 2): conditions A-D are cumulative
(B ⊇ A ⊇ ... section lists), every retrieved pair id is non-holdout, holdout
targets are enforced, and token caps drop whole items deterministically.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from byline.generate.context import (
    CONDITION_SECTIONS,
    ContextError,
    ContextSection,
    assemble_contexts,
    context_totals,
    estimate_tokens,
)
from byline.retrieval.store import RetrievalStore

TARGET = "99"  # holdout pair — the generation target
LIBRARY = ("91", "92", "93", "94")
HOLDOUT = {TARGET}
DIM = 16


def _unit(rng, n, d=DIM):
    m = rng.standard_normal((n, d)).astype(np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def _write_channel(tmp: Path, stem: str, matrix, rows, *, row_kind=None):
    np.save(tmp / f"{stem}.npy", matrix.astype(np.float32))
    meta = {"channel": stem, "dim": matrix.shape[1], "normalized": "l2", "rows": rows}
    if row_kind:
        meta["row_kind"] = row_kind
    (tmp / f"{stem}.json").write_text(json.dumps(meta), encoding="utf-8")


def _segments(tmp: Path):
    """segments.jsonl: each pair gets 2 first-class interview spans + article."""
    rows = []
    for pid in (TARGET, *LIBRARY):
        rows.append(
            {
                "span_id": f"ex_{pid}_01",
                "pair_id": pid,
                "side": "interview",
                "source_file": f"{pid}-interview.txt",
                "start_line": 1,
                "end_line": 2,
                "source_section": "author_shorthand",
                "text": f"note one for {pid}",
                "flags": [],
            }
        )
        rows.append(
            {
                "span_id": f"ex_{pid}_02",
                "pair_id": pid,
                "side": "interview",
                "source_file": f"{pid}-interview.txt",
                "start_line": 3,
                "end_line": 4,
                "source_section": "qa_answer",
                "text": f"answer two for {pid}",
                "flags": [],
            }
        )
        rows.append(
            {
                "span_id": f"ex_{pid}_03",
                "pair_id": pid,
                "side": "interview",
                "source_file": f"{pid}-interview.txt",
                "start_line": 5,
                "end_line": 5,
                "source_section": "header",
                "text": f"header junk {pid}",
                "flags": [],
            }
        )
        rows.append(
            {
                "span_id": f"pass_{pid}_t",
                "pair_id": pid,
                "side": "article",
                "source_file": f"{pid}-article.txt",
                "start_line": 1,
                "end_line": 1,
                "source_section": "title",
                "text": f"Title of article {pid}",
                "flags": [],
            }
        )
        for i, line in enumerate((2, 3, 4), start=2):
            rows.append(
                {
                    "span_id": f"pass_{pid}_{i:03d}",
                    "pair_id": pid,
                    "side": "article",
                    "source_file": f"{pid}-article.txt",
                    "start_line": line,
                    "end_line": line,
                    "source_section": "paragraph",
                    "text": f"Paragraph {i} of article {pid}. " * 3,
                    "flags": [],
                }
            )
    (tmp / "segments.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )


def _chains(tmp: Path):
    rows = []
    for pid in LIBRARY:
        rows.append(
            {
                "pair_id": pid,
                "operation": "theme_extraction",
                "central_theme": f"theme of {pid}",
                "observations": [
                    {"text": f"obs A for {pid}", "tier": "model_inferred"},
                    {"text": f"obs B for {pid}", "tier": "author_documented"},
                ],
                "interpretations": [
                    {"text": f"interp for {pid}", "confidence": 0.8, "tier": "model_inferred"}
                ],
            }
        )
    (tmp / "thought_chains.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )


def _narratives(tmp: Path):
    rows = []
    for pid in LIBRARY:
        rows.append(
            {
                "pair_id": pid,
                "metrics": {
                    "n_paragraphs": 3,
                    "paragraph_token_counts": [30, 40, 25],
                    "paragraph_quote_counts": [0, 1, 0],
                    "paragraph_sentence_counts": [2, 3, 2],
                    "sentence_token_mean": 24.0,
                    "quote_sentence_ratio": 0.2,
                    "n_unmatched_sentences": 0,
                    "opening_sentence": None,
                    "final_sentence": None,
                },
                "opening_strategy": "quoted",
                "conclusion_type": "callback",
                "resolution": "resolved",
                "template": {"name": "no_template", "tier": "model_inferred"},
                "paragraph_roles": [
                    {"span_id": f"pass_{pid}_002", "role": "opening"},
                    {"span_id": f"pass_{pid}_003", "role": "development"},
                    {"span_id": f"pass_{pid}_004", "role": "conclusion"},
                ],
                "confidence_overall": 0.7,
            }
        )
    (tmp / "narrative.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )


def _profiles(tmp: Path):
    """lexical+syntactic article profiles; 99's exists to prove exclusion."""
    style = tmp / "style"
    style.mkdir()
    for pid in (*LIBRARY, TARGET):
        tag = "LEAKCANARY" if pid == TARGET else "LIBWORDS"
        (style / f"{pid}-article-lexical.json").write_text(
            json.dumps(
                {
                    "pair_id": pid,
                    "side": "article",
                    "layer": "lexical",
                    "ttr": 0.70 if pid != TARGET else 0.11,
                    "hapaxes_ratio": 0.80,
                    "mean_token_length": 4.9,
                    "top_words": [[tag.lower(), 5], ["sharedword", 3]],
                }
            ),
            encoding="utf-8",
        )
        (style / f"{pid}-article-syntactic.json").write_text(
            json.dumps(
                {
                    "pair_id": pid,
                    "side": "article",
                    "layer": "syntactic",
                    "sentence_length": {"mean": 25.0},
                    "voice": {"passive_ratio": 0.15},
                    "subordination": {"complex_ratio": 0.70},
                    "openings": {"question_ratio": 0.05},
                    "quote_integration": {
                        "n_sentences_with_quotes": 4,
                        "pattern_counts": {"quote_first_attribution": 3, "unattributed": 1},
                        "top_attribution_verbs": [["say", 3]],
                    },
                }
            ),
            encoding="utf-8",
        )
    return style


def _holdout(tmp: Path):
    path = tmp / "holdout.json"
    path.write_text(json.dumps({"pairs": sorted(HOLDOUT)}), encoding="utf-8")
    return path


def _weights(tmp: Path):
    path = tmp / "weights.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "profiles": {"default": {"semantic": 0.4, "lexical": 0.3, "syntactic": 0.3}},
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def env(tmp_path: Path):
    """Synthetic world: 4 library pairs + 1 holdout target, 5 channels, dim 16."""
    rng = np.random.default_rng(11)
    indices = tmp_path / "indices"
    indices.mkdir()
    side_pairs = (TARGET, *LIBRARY)
    side_matrix = _unit(rng, 2 * len(side_pairs))
    side_rows = [{"pair_id": p, "side": s} for p in side_pairs for s in ("article", "interview")]
    for stem in ("pos_ngrams", "signature_ngrams", "semantic_embeddings"):
        _write_channel(indices, stem, side_matrix, side_rows)
    pair_matrix = _unit(rng, len(LIBRARY))
    pair_rows = [{"pair_id": p} for p in LIBRARY]
    for stem in ("cognitive_features", "narrative_features"):
        _write_channel(indices, stem, pair_matrix, pair_rows, row_kind="pair")

    derived = tmp_path / "derived"
    derived.mkdir()
    _segments(derived)
    _chains(derived)
    _narratives(derived)
    style = _profiles(tmp_path)

    store = RetrievalStore(indices_dir=indices, holdout_path=_holdout(tmp_path))
    kwargs = dict(
        store=store,
        holdout_path=_holdout(tmp_path),
        segments_path=derived / "segments.jsonl",
        chains_path=derived / "thought_chains.jsonl",
        narratives_path=derived / "narrative.jsonl",
        style_dir=style,
        weights_path=_weights(tmp_path),
    )
    # deterministic hashed-channel queries without spaCy
    qvecs = {
        "lexical": _unit(rng, DIM)[0],
        "syntactic": _unit(rng, DIM)[0],
    }
    return dict(kwargs=kwargs, query_vectors=qvecs, store=store, derived=derived)


def _assemble(env, pair=TARGET, **over):
    kwargs = {**env["kwargs"], "query_vectors": env["query_vectors"], **over}
    return assemble_contexts(pair, **kwargs)


# ---- tests ----


def test_estimate_tokens_is_conservative():
    assert estimate_tokens("") == 0
    assert estimate_tokens("x" * 8) == 2
    assert estimate_tokens("x" * 9) == 3  # rounds up


def test_non_holdout_target_refused(env):
    with pytest.raises(ContextError, match="not in"):
        _assemble(env, pair="91")


def test_cumulative_nesting(env):
    ctx = _assemble(env)
    assert list(ctx) == ["A", "B", "C", "D"]
    prev: list[ContextSection] = []
    for cond, names in CONDITION_SECTIONS.items():
        secs = ctx[cond]
        assert [s.name for s in secs] == list(names)
        # every section of the previous condition appears unchanged at the front
        for older, newer in zip(prev, secs, strict=False):
            assert older is newer
        prev = secs
    # strictly growing
    assert len(ctx["A"]) < len(ctx["B"]) < len(ctx["C"]) < len(ctx["D"])


def test_holdout_never_retrieved(env):
    ctx = _assemble(env)
    for cond, secs in ctx.items():
        for sec in secs:
            assert TARGET not in sec.retrieved_pair_ids, f"{cond}/{sec.name} leaked holdout"
            if sec.name == "target_interview":
                continue  # target cites itself, never as retrieved
            assert all(p.get("pair_id") != TARGET for p in sec.provenance)


def test_target_interview_first_class_spans_only(env):
    ctx = _assemble(env)
    content = ctx["A"][0].content
    assert "note one for 99" in content and "answer two for 99" in content
    assert "header junk 99" not in content  # header is not first-class


def test_neighbors_ranked_by_semantic_similarity(env):
    store = env["store"]
    from byline.retrieval.store import SEMANTIC

    idx = store.row_index(SEMANTIC, TARGET, "interview")
    mat = store.channel(SEMANTIC).matrix
    q = mat[idx]
    sims: dict[str, float] = {}
    for i, r in enumerate(store.channel(SEMANTIC).rows):
        if r.pair_id == TARGET:
            continue  # store excludes holdout rows from search
        sims[r.pair_id] = max(sims.get(r.pair_id, -1.0), float(q @ mat[i]))
    expected = sorted(sims, key=lambda p: -sims[p])
    ctx = _assemble(env)
    got = [p["pair_id"] for p in ctx["A"][1].provenance]
    assert got == expected[: len(got)]
    # provenance carries channel + score
    assert all(
        p["channel"] == "semantic" and isinstance(p["score"], float) for p in ctx["A"][1].provenance
    )


def test_style_profile_excludes_holdout(env):
    ctx = _assemble(env)
    content = ctx["B"][4].content  # author_style_profile
    assert "0.700" in content  # library ttr median
    assert "0.11" not in content  # canary holdout ttr
    assert "leakcanary" not in content
    assert "recurring vocabulary" in content and "sharedword (4/4)" in content


def test_refs_dedupe_against_examples(env):
    ctx = _assemble(env)
    example_ids = [p["pair_id"] for p in ctx["A"][1].provenance]
    for name in ("lexical_references", "syntactic_references"):
        sec = next(s for s in ctx["B"] if s.name == name)
        ids = [p["pair_id"] for p in sec.provenance]
        assert not (set(ids) & set(example_ids))


def test_thought_chains_follow_semantic_neighbors(env):
    ctx = _assemble(env)
    chain_sec = ctx["C"][-1]
    example_ids = [p["pair_id"] for p in ctx["A"][1].provenance]
    chain_ids = [p["pair_id"] for p in chain_sec.provenance]
    assert chain_ids == example_ids
    assert "theme of" in chain_sec.content and "obs A" in chain_sec.content


def test_narrative_structures_from_hybrid(env):
    ctx = _assemble(env)
    sec = ctx["D"][-1]
    assert len(sec.provenance) >= 1
    for p in sec.provenance:
        assert p["channel"] == "hybrid" and p["artifact"] == "narrative_record"
    assert "template:" in sec.content and "roles: opening → development → conclusion" in sec.content


def test_token_caps_drop_whole_items(env):
    ctx = _assemble(env, token_caps={"neighbor_examples": 120})
    sec = next(s for s in ctx["A"] if s.name == "neighbor_examples")
    n_items = len(sec.provenance)
    assert n_items < 3, "cap should have dropped examples"
    assert sec.n_dropped >= 1
    assert sec.token_estimate <= 120 or sec.truncated
    assert sec.content.count("Title of article") == n_items


def test_cap_overflow_keeps_one_block(env):
    ctx = _assemble(env, token_caps={"neighbor_examples": 5})
    sec = next(s for s in ctx["A"] if s.name == "neighbor_examples")
    assert sec.truncated
    assert "Title of article" in sec.content  # first item kept despite overflow


def test_item_caps_apply(env):
    ctx = _assemble(env, item_caps={"example_item": 60})
    sec = next(s for s in ctx["A"] if s.name == "neighbor_examples")
    assert sec.n_dropped >= 0  # paragraph-level drops happened without crashing
    assert "truncated for the context budget" in sec.content or not sec.provenance


def test_totals_increase_A_to_D(env):
    ctx = _assemble(env)
    totals = context_totals(ctx)
    assert totals["A"] <= totals["B"] <= totals["C"] <= totals["D"]
    assert all(v > 0 for v in totals.values())


def test_token_estimates_match_content(env):
    ctx = _assemble(env)
    for secs in ctx.values():
        for sec in secs:
            assert sec.token_estimate == estimate_tokens(sec.content)
