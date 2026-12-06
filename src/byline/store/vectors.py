"""Phase 4 — semantic channel vectors (SPEC §6.2/§9.3, docs/PLAN.md step 2).

Paragraph-level EmbeddingGemma-2 vectors from the user-managed embedding
llama-server on 8081 (`byline.common.embed`), disk-cached per span under
``data/indices/embed_cache/``, aggregated to one L2-normalized side vector per
(pair_id, side) — ``data/indices/semantic_embeddings.npy`` + JSON row map in
the Phase 1 sidecar shape (`style/vectors.save_store`).

Cache keys hash (pair_id, span_id, text): a regenerated segment with changed
text gets a new key automatically, while stable spans make re-runs a no-op
(no server calls, nothing rewritten). Orphan cache entries are harmless.

Scope of "paragraph" (first-class editorial acts only, LESSONS 2026-12-05):
article → ``paragraph`` spans (title/byline excluded); interview → spans in
``align.string_align.FIRST_CLASS_SECTIONS`` (shorthand + QA answers; headers
and question prompts are not editorial acts).

Task prefixes: none — symmetric embedding, decided 2026-12-06 (step 1 measured
≤0.008 cosine change; recorded in the sidecar metadata).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from openai import OpenAI

from byline.align.string_align import FIRST_CLASS_SECTIONS
from byline.common.embed import EMBED_BATCH_SIZE, embed_texts

CHANNEL = "semantic_embeddings"
SIDES = ("article", "interview")


class SemanticCoverageError(RuntimeError):
    """Not every first-class paragraph has a cached vector (server or cache gap)."""


def side_sections(side: str) -> set[str]:
    """Source sections that count as editorial paragraphs for a side."""
    if side == "article":
        return {"paragraph"}
    if side == "interview":
        return set(FIRST_CLASS_SECTIONS)
    raise ValueError(f"unknown side: {side!r}")


def load_side_paragraphs(segments_path: Path) -> list[dict]:
    """First-class paragraph spans, sorted by (pair_id, side, start_line)."""
    spans: list[dict] = []
    with segments_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source_section"] in side_sections(r["side"]):
                spans.append(r)
    spans.sort(key=lambda s: (s["pair_id"], s["side"], s["start_line"], s["span_id"]))
    return spans


def cache_key(pair_id: str, span: dict) -> str:
    """Stable cache filename stem: hashes pair, span id, and text.

    Text is part of the key so regenerated segments with edited text
    re-embed automatically; span-id-only keys would silently serve stale
    vectors (deviation from the plan's 'span-id hash', noted in PROGRESS).
    """
    payload = f"{pair_id}\x00{span['span_id']}\x00{span['text']}"
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def _cache_path(cache_dir: Path, key: str) -> Path:
    return cache_dir / f"{key}.npy"


def _read_cache(cache_dir: Path, key: str) -> np.ndarray | None:
    path = _cache_path(cache_dir, key)
    if not path.exists():
        return None
    return np.load(path)


def collect_vectors(
    spans: list[dict],
    cache_dir: Path,
    *,
    client: OpenAI | None = None,
    model: str = "",
    only_sides: tuple[str, ...] | None = None,
    batch_size: int = EMBED_BATCH_SIZE,
    on_progress=None,
) -> tuple[dict[tuple[str, str], list[np.ndarray]], list[dict]]:
    """Cache-aware per-span vectors.

    Returns ({(pair_id, side): [vec, ...] in input order}, missing_spans).
    ``only_sides`` restricts which sides may be embedded (cache reads still
    apply to every side); spans that would need embedding outside ``only_sides``
    are reported as missing instead. With ``client=None`` nothing is embedded —
    this is the dry-run path (missing = everything uncached in scope).
    """
    vectors: dict[tuple[str, str], dict[int, np.ndarray]] = {}
    missing: list[dict] = []
    todo: list[tuple[int, dict]] = []
    for i, span in enumerate(spans):
        key = cache_key(span["pair_id"], span)
        vec = _read_cache(cache_dir, key)
        if vec is None:
            if only_sides is not None and span["side"] not in only_sides:
                missing.append(span)
            else:
                todo.append((i, span))
            continue
        vectors.setdefault((span["pair_id"], span["side"]), {})[i] = vec

    if todo and client is not None:
        texts = [s["text"] for _, s in todo]
        if on_progress:
            on_progress(len(texts))
        fresh = embed_texts(client, model, texts, batch_size=batch_size)
        cache_dir.mkdir(parents=True, exist_ok=True)
        for (i, span), vec in zip(todo, fresh, strict=True):
            vec = np.asarray(vec, dtype=np.float32)
            np.save(_cache_path(cache_dir, cache_key(span["pair_id"], span)), vec)
            vectors.setdefault((span["pair_id"], span["side"]), {})[i] = vec
    elif todo:
        missing.extend(span for _, span in todo)

    ordered = {
        pair_side: [positions[i] for i in sorted(positions)]
        for pair_side, positions in vectors.items()
    }
    return ordered, missing


def aggregate_sides(
    vectors: dict[tuple[str, str], list[np.ndarray]],
) -> tuple[list[dict], np.ndarray]:
    """Mean of each side's paragraph vectors, L2-normalized; rows by (pair, side)."""
    rows: list[dict] = []
    matrix_rows: list[np.ndarray] = []
    for pair_id, side in sorted(vectors):
        stack = np.vstack(vectors[(pair_id, side)])
        side_vec = stack.mean(axis=0)
        norm = float(np.linalg.norm(side_vec))
        if norm == 0:
            raise SemanticCoverageError(f"pair {pair_id} side {side} aggregated to a zero vector")
        side_vec /= norm
        rows.append(
            {"pair_id": pair_id, "side": side, "n_paragraphs": len(vectors[(pair_id, side)])}
        )
        matrix_rows.append(side_vec.astype(np.float32))
    return rows, np.vstack(matrix_rows)


def save_semantic_store(
    matrix: np.ndarray, rows: list[dict], indices_dir: Path, *, meta: dict
) -> tuple[Path, Path]:
    """Write ``semantic_embeddings.npy`` + `.json` sidecar (Phase 1 sidecar shape)."""
    indices_dir.mkdir(parents=True, exist_ok=True)
    npy = indices_dir / f"{CHANNEL}.npy"
    sidecar = indices_dir / f"{CHANNEL}.json"
    np.save(npy, matrix)
    payload = {
        "channel": CHANNEL,
        "dim": int(matrix.shape[1]),
        "dtype": "float32",
        "normalized": "l2",
        "aggregation": "mean of paragraph vectors, then L2-normalize",
        **meta,
        "rows": rows,
    }
    with sidecar.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return npy, sidecar


def build_semantic(
    segments_path: Path,
    indices_dir: Path,
    *,
    cache_dir: Path,
    client: OpenAI | None = None,
    model: str = "",
    only_sides: tuple[str, ...] | None = None,
    batch_size: int = EMBED_BATCH_SIZE,
    on_progress=None,
) -> dict:
    """Full build: paragraphs → cache → side vectors → .npy + row map."""
    spans = load_side_paragraphs(segments_path)
    if not spans:
        raise SemanticCoverageError(f"no paragraph spans in {segments_path}")
    vectors, missing = collect_vectors(
        spans,
        cache_dir,
        client=client,
        model=model,
        only_sides=only_sides,
        batch_size=batch_size,
        on_progress=on_progress,
    )
    if missing:
        by_side: dict[str, int] = {}
        for s in missing:
            by_side[s["side"]] = by_side.get(s["side"], 0) + 1
        detail = ", ".join(f"{side}: {n}" for side, n in sorted(by_side.items()))
        raise SemanticCoverageError(
            f"{len(missing)} paragraphs have no cached vector ({detail}) — "
            "run `byline embed` without --side to embed everything"
        )
    rows, matrix = aggregate_sides(vectors)
    sections = {side: sorted(side_sections(side)) for side in SIDES}
    npy, sidecar = save_semantic_store(
        matrix,
        rows,
        indices_dir,
        meta={
            "source": "EmbeddingGemma-2 via launch/embedding.sh (port 8081)",
            "model": model,
            "task_prefixes": "none — symmetric embedding (step-1 decision, 2026-12-06)",
            "paragraph_sections": sections,
            "n_paragraphs": sum(r["n_paragraphs"] for r in rows),
            "cache_dir": str(cache_dir),
        },
    )
    return {
        "npy": str(npy),
        "json": str(sidecar),
        "n_rows": matrix.shape[0],
        "dim": int(matrix.shape[1]),
        "n_paragraphs": sum(r["n_paragraphs"] for r in rows),
    }
