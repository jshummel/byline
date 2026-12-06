"""Phase 5 — context assembler for the generation ablation ladder (SPEC §12, PLAN step 2).

Builds the four cumulative context sets for one held-out interview, one section
per retrieval artifact, each with typed provenance and a token cap:

- **A — Baseline**: ``target_interview`` + ``neighbor_examples`` — articles of
  the k nearest pairs in the semantic channel (conventional semantic RAG).
- **B — + Style**: A + ``lexical_references`` / ``syntactic_references`` (articles
  of pairs nearest in the hashed lexical/syntactic channels, pairs not already
  shown in A) + ``author_style_profile`` (deterministic corpus aggregate over the
  non-holdout article-side style profiles).
- **C — + Cognitive**: B + ``thought_chains`` — the chains of A's semantic
  neighbor pairs (same retrieval, deeper artifact: operation, theme,
  observations, interpretations).
- **D — Full hybrid**: C + ``narrative_structures`` — narrative records of the
  pairs ranked by ``hybrid_rank`` over the three side-channel query vectors
  under the configured weights.

Retrieval notes (deviations, deliberate):
- The cognitive/narrative **pair channels are categorical label bags with no
  text-query shape** (hybrid.py docstring), so D's hybrid retrieval scores the
  three side channels; chains/narrative sections attach the artifacts of the
  pairs those channels rank.
- The semantic query vector is the target pair's own stored interview row —
  the aggregate embedding `byline embed` produced — so assembly is fully
  offline and deterministic (no embedding server needed).
- Holdout is enforced three ways: the store filters holdout rows from every
  search; neighbor dedupe skips the target pair; and every emitted section's
  provenance is re-audited against ``configs/holdout.json`` before return.

Token caps are estimates (``estimate_tokens`` = chars/4, conservative vs the
measured 4.6 chars/token on this corpus). Capping never cuts mid-paragraph:
whole items are dropped (``n_dropped``), except that if *nothing* fits a
section still emits its first block so the section is never silently empty.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from byline.align.string_align import FIRST_CLASS_SECTIONS
from byline.editorial.extract import load_holdout_pairs, load_spans
from byline.narrative.report import load_records
from byline.retrieval.hybrid import (
    QueryFeatureError,
    hybrid_rank,
    lexical_query_vector,
    load_weights,
    syntactic_query_vector,
)
from byline.retrieval.store import LEXICAL, SEMANTIC, SYNTACTIC, RetrievalStore

#: Cumulative section registry — the ablation ladder contract (SPEC §12).
#: Step 4 (prompts/generator) and the §12 evaluation read this to know what
#: each condition must contain; tests assert the assembler honors it exactly.
CONDITION_SECTIONS: dict[str, tuple[str, ...]] = {
    "A": ("target_interview", "neighbor_examples"),
    "B": (
        "target_interview",
        "neighbor_examples",
        "lexical_references",
        "syntactic_references",
        "author_style_profile",
    ),
    "C": (
        "target_interview",
        "neighbor_examples",
        "lexical_references",
        "syntactic_references",
        "author_style_profile",
        "thought_chains",
    ),
    "D": (
        "target_interview",
        "neighbor_examples",
        "lexical_references",
        "syntactic_references",
        "author_style_profile",
        "thought_chains",
        "narrative_structures",
    ),
}

#: Conservative token estimate: measured ratio is ~4.6 chars/token on this
#: corpus (docs/LESSONS.md); dividing by 4 over-counts, which is the safe
#: direction for context budgets.
EST_CHARS_PER_TOKEN = 4.0

DEFAULT_TOKEN_CAPS: dict[str, int] = {
    "target_interview": 2500,
    "neighbor_examples": 2700,
    "lexical_references": 1200,
    "syntactic_references": 1200,
    "author_style_profile": 700,
    "thought_chains": 2400,
    "narrative_structures": 1200,
}

#: Per-item sub-caps (one neighbor article / ref / chain / narrative record).
DEFAULT_ITEM_CAPS: dict[str, int] = {
    "example_item": 900,
    "ref_item": 400,
    "chain_item": 800,
    "narrative_item": 400,
}


class ContextError(RuntimeError):
    """Context assembly refused or failed (holdout rule, missing artifact, bad dims)."""


@dataclass(frozen=True)
class ContextSection:
    """One typed context block: rendered text + machine-auditable provenance.

    ``provenance`` entries are JSON-able dicts; ``pair_id`` entries name library
    pairs (the target interview's own section cites the target pair itself).
    ``token_estimate`` uses :func:`estimate_tokens` on ``content``.
    """

    name: str
    purpose: str
    content: str
    provenance: tuple[dict[str, Any], ...]
    token_estimate: int
    n_dropped: int = 0
    truncated: bool = False

    @property
    def retrieved_pair_ids(self) -> set[str]:
        """Library pair ids this section retrieved (provenance entries carrying a
        ``channel``); sections citing the target interview itself are excluded
        because their provenance has no retrieval channel."""
        return {
            p["pair_id"]
            for p in self.provenance
            if isinstance(p.get("pair_id"), str) and "channel" in p
        }


def estimate_tokens(text: str) -> int:
    """Conservative token estimate: chars / 4, rounded up."""
    return math.ceil(len(text) / EST_CHARS_PER_TOKEN)


# ---------------------------------------------------------------------------
# cap fitting
# ---------------------------------------------------------------------------


def _fit_blocks(blocks: list[str], cap: int) -> tuple[str, int, bool]:
    """Join whole blocks while under ``cap``; never split a block.

    Returns (content, n_dropped, truncated). If even one block exceeds the cap,
    the first block is emitted anyway (a half-empty section beats a silent
    empty one) and ``truncated`` is set.
    """
    if not blocks:
        return "", 0, False
    kept: list[str] = []
    used = 0
    for i, block in enumerate(blocks):
        cost = estimate_tokens(block) + (2 if kept else 0)  # "\n\n" joiners
        if used + cost <= cap or (not kept and i == 0):
            kept.append(block)
            used += cost
        else:
            break  # deterministic: no back-filling smaller later blocks
    content = "\n\n".join(kept)
    n_dropped = len(blocks) - len(kept)
    truncated = n_dropped > 0 or (len(kept) == 1 and estimate_tokens(blocks[0]) > cap)
    return content, n_dropped, truncated


def _section(
    name: str, purpose: str, content: str, provenance: list[dict], n_dropped: int, truncated: bool
) -> ContextSection:
    return ContextSection(
        name=name,
        purpose=purpose,
        content=content,
        provenance=tuple(provenance),
        token_estimate=estimate_tokens(content),
        n_dropped=n_dropped,
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# span/artifact loading
# ---------------------------------------------------------------------------


def _interview_blocks(spans: list[dict]) -> list[str]:
    return [
        f"[{s['span_id']} | {s['source_section']}]\n{s['text']}"
        for s in spans
        if s["side"] == "interview" and s["source_section"] in FIRST_CLASS_SECTIONS
    ]


def _article_blocks(spans: list[dict]) -> tuple[str | None, list[str]]:
    """(title or None, paragraph blocks in document order)."""
    title = next(
        (s["text"] for s in spans if s["side"] == "article" and s["source_section"] == "title"),
        None,
    )
    paras = sorted(
        (s for s in spans if s["side"] == "article" and s["source_section"] == "paragraph"),
        key=lambda s: s["start_line"],
    )
    return title, [p["text"] for p in paras]


def _load_chains(chains_path: Path) -> dict[str, dict]:
    if not chains_path.exists():
        raise ContextError(
            f"thought chains not found at {chains_path} — run `byline extract` first"
        )
    out: dict[str, dict] = {}
    for line in chains_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["pair_id"]] = row
    if not out:
        raise ContextError(f"{chains_path} contains no chains")
    return out


def _load_profiles(style_dir: Path, pairs: list[str]) -> dict[str, dict]:
    """Article-side lexical+syntactic profiles for ``pairs``; missing file -> skip pair layer."""
    out: dict[str, dict] = {}
    style_dir = Path(style_dir)
    for pair in pairs:
        for layer in ("lexical", "syntactic"):
            path = style_dir / f"{pair}-article-{layer}.json"
            if path.exists():
                out[f"{pair}:{layer}"] = json.loads(path.read_text(encoding="utf-8"))
    if not out:
        raise ContextError(
            f"no article-side style profiles under {style_dir} — run `byline style` first"
        )
    return out


# ---------------------------------------------------------------------------
# query vectors
# ---------------------------------------------------------------------------


def _interview_text(spans: list[dict]) -> str:
    return "\n\n".join(
        s["text"]
        for s in spans
        if s["side"] == "interview" and s["source_section"] in FIRST_CLASS_SECTIONS
    )


def build_query_vectors(
    pair: str,
    *,
    store: RetrievalStore,
    spans: list[dict],
    overrides: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Query vectors for the three side channels (semantic/lexical/syntactic).

    Semantic = the target's own stored interview row (offline, deterministic).
    Lexical/syntactic = hashed bags of the interview's first-class text (same
    feature texts as the corpus channels). ``overrides`` replaces a channel's
    vector (tests, or a caller-supplied embedding); dims must match channels.
    """
    overrides = overrides or {}
    out: dict[str, np.ndarray] = {}

    if SEMANTIC not in overrides:
        try:
            idx = store.row_index(SEMANTIC, pair, "interview")
        except (ValueError, RuntimeError) as e:  # row lookup / missing-or-corrupt channel
            raise ContextError(
                f"pair {pair} has no interview row in the semantic channel: {e}"
            ) from e
        out[SEMANTIC] = np.asarray(store.channel(SEMANTIC).matrix[idx], dtype=np.float32)
    else:
        out[SEMANTIC] = np.asarray(overrides[SEMANTIC], dtype=np.float32)

    text = _interview_text(spans)
    for channel, builder in ((LEXICAL, lexical_query_vector), (SYNTACTIC, syntactic_query_vector)):
        if channel in overrides:
            out[channel] = np.asarray(overrides[channel], dtype=np.float32)
            continue
        try:
            out[channel] = builder(text)
        except QueryFeatureError as e:
            raise ContextError(f"cannot build {channel} query vector for pair {pair}: {e}") from e

    for channel, vec in out.items():
        if vec.ndim != 1 or vec.shape[0] != store.channel(channel).dim:
            raise ContextError(
                f"{channel} query vector has dim {vec.shape if vec.ndim else '?'} but the "
                f"channel is {store.channel(channel).dim}-d"
            )
        if not np.isfinite(vec).all() or float(np.linalg.norm(vec)) == 0.0:
            raise ContextError(f"{channel} query vector for pair {pair} is zero or non-finite")
    return out


# ---------------------------------------------------------------------------
# retrieval helpers
# ---------------------------------------------------------------------------


def _top_pairs(
    store: RetrievalStore, channel: str, query: np.ndarray, k: int, exclude_pair: str
) -> list[tuple[str, float, str | None]]:
    """Top-k (pair_id, score, matched_side), deduped per pair, target excluded.

    The store already filters holdout rows; we additionally skip the target pair
    so its own rows can never surface as their own neighbors.
    """
    exclude = set()
    for side in ("interview", "article"):
        # a side row may be absent — nothing to exclude then
        with contextlib.suppress(ValueError):
            exclude.add(store.row_index(channel, exclude_pair, side))
    hits = store.search(channel, query, k=None, exclude_indices=exclude)
    seen: set[str] = set()
    out: list[tuple[str, float, str | None]] = []
    for h in hits:
        assert h.pair_id is not None
        if h.pair_id in seen:
            continue
        seen.add(h.pair_id)
        out.append((h.pair_id, h.score, h.side))
        if len(out) == k:
            break
    return out


def _article_excerpt(
    title: str | None, paras: list[str], cap: int, header: str
) -> tuple[str, int, bool]:
    """Header + title + leading paragraphs fitting ``cap`` (whole paragraphs only)."""
    blocks: list[str] = []
    if title:
        blocks.append(title)
    blocks.extend(paras)
    if not blocks:
        return "", 0, False
    # first block is guaranteed by _fit_blocks; drop title from the drop count if kept alone
    content, n_dropped, truncated = _fit_blocks(blocks, max(cap - estimate_tokens(header) - 2, 1))
    if n_dropped == len(blocks):  # only the first block was emitted
        n_dropped -= 1
    if n_dropped:
        content += "\n\n[… article truncated for the context budget]"
    return f"{header}\n\n{content}".strip(), n_dropped, truncated


# ---------------------------------------------------------------------------
# style profile aggregate
# ---------------------------------------------------------------------------


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return float(s[mid]) if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def render_style_profile(
    profiles: dict[str, dict], pairs: list[str]
) -> tuple[str, list[dict], str]:
    """Deterministic corpus aggregate over non-holdout article-side profiles.

    No model, no retrieval: medians of distributional features + document
    frequencies ("in n/49 articles") for vocabulary and quote habits.
    """
    lex = [profiles[f"{p}:lexical"] for p in pairs if f"{p}:lexical" in profiles]
    syn = [profiles[f"{p}:syntactic"] for p in pairs if f"{p}:syntactic" in profiles]

    lines: list[str] = []
    if lex:
        lines.append(
            "- lexical: type–token ratio median "
            f"{_median([p['ttr'] for p in lex]):.3f}; hapax ratio median "
            f"{_median([p['hapaxes_ratio'] for p in lex]):.3f}; mean token length "
            f"{_median([p['mean_token_length'] for p in lex]):.1f} chars"
        )
        doc_freq: Counter[str] = Counter()
        for p in lex:
            for word, _count in p.get("top_words", []):
                doc_freq[word] += 1
        frequent = [w for w, _ in doc_freq.most_common()]
        # keep words that appear in >=2 articles, top 10
        frequent = [w for w in frequent if doc_freq[w] >= 2][:10]
        if frequent:
            lines.append(
                "- recurring vocabulary: "
                + ", ".join(f"{w} ({doc_freq[w]}/{len(lex)})" for w in frequent)
            )
    if syn:
        lines.append(
            "- syntax: mean sentence length "
            f"{_median([p['sentence_length']['mean'] for p in syn]):.1f} tokens; "
            f"passive ratio median {_median([p['voice']['passive_ratio'] for p in syn]):.3f}; "
            f"complex-sentence ratio median "
            f"{_median([p['subordination']['complex_ratio'] for p in syn]):.3f}; "
            "opening-question rate median "
            f"{_median([p['openings']['question_ratio'] for p in syn]):.3f}"
        )
        pattern_totals: Counter[str] = Counter()
        attr_docs: Counter[str] = Counter()
        total_attributed = 0
        for p in syn:
            qi = p.get("quote_integration", {})
            for pat, count in qi.get("pattern_counts", {}).items():
                pattern_totals[pat] += count
            for verb, _count in qi.get("top_attribution_verbs", []):
                attr_docs[verb] += 1
            total_attributed += qi.get("n_sentences_with_quotes", 0)
        if pattern_totals:
            top_pats = ", ".join(f"{pat} ({n})" for pat, n in pattern_totals.most_common(3))
            lines.append(
                f"- quote habits: patterns across {total_attributed} quoted sentences: {top_pats}"
            )
        if attr_docs:
            top_verbs = ", ".join(f"{v} ({n}/{len(syn)})" for v, n in attr_docs.most_common(5))
            lines.append(f"- frequent attribution verbs: {top_verbs}")

    provenance = [
        {
            "kind": "style_profile_aggregate",
            "n_pairs": len(lex),
            "layers": ["lexical", "syntactic"],
            "holdout_excluded": True,
        }
    ]
    header = "Author style profile (deterministic aggregate over library articles):"
    return header, provenance, "\n".join(lines)


# ---------------------------------------------------------------------------
# main assembler
# ---------------------------------------------------------------------------


def assemble_contexts(
    pair: str,
    *,
    store: RetrievalStore | None = None,
    indices_dir: Path = Path("data/indices"),
    holdout_path: Path = Path("configs/holdout.json"),
    segments_path: Path = Path("data/derived/segments.jsonl"),
    chains_path: Path = Path("data/derived/thought_chains.jsonl"),
    narratives_path: Path = Path("data/derived/narrative/narrative.jsonl"),
    style_dir: Path = Path("data/derived/style"),
    weights_path: Path = Path("configs/retrieval_weights.json"),
    weights_profile: str = "default",
    token_caps: Mapping[str, int] | None = None,
    item_caps: Mapping[str, int] | None = None,
    k_examples: int = 3,
    k_references: int = 3,
    k_chains: int = 3,
    k_narratives: int = 3,
    query_vectors: Mapping[str, np.ndarray] | None = None,
) -> dict[str, list[ContextSection]]:
    """Assemble conditions A–D for held-out ``pair`` (cumulative; see module docstring).

    Returns ``{"A": [...], "B": [...], "C": [...], "D": [...]}`` — each value the
    full section list for that condition, in :data:`CONDITION_SECTIONS` order.
    Raises ``ContextError`` if ``pair`` is not holdout, an artifact is missing,
    or any emitted provenance would name a holdout pair (belt-and-braces: the
    store already filters holdout rows).
    """
    holdout = load_holdout_pairs(holdout_path)
    if pair not in holdout:
        raise ContextError(
            f"pair {pair} is not in {holdout_path} — generation contexts are built for "
            "held-out interviews only (SPEC §11 step 16)"
        )

    store = store or RetrievalStore(indices_dir=indices_dir, holdout_path=holdout_path)
    caps = {**DEFAULT_TOKEN_CAPS, **(token_caps or {})}
    icaps = {**DEFAULT_ITEM_CAPS, **(item_caps or {})}

    spans = load_spans(segments_path, pair)
    chains = _load_chains(chains_path)
    narratives = load_records(narratives_path)
    library_pairs = store.pair_ids()  # holdout-filtered unless include_holdout
    profiles = _load_profiles(style_dir, [p for p in library_pairs if p != pair])

    qvecs = build_query_vectors(pair, store=store, spans=spans, overrides=query_vectors)

    # ---- retrieval (one pass; sections below are renderings of these hits) ----
    semantic_hits = _top_pairs(store, SEMANTIC, qvecs[SEMANTIC], k_examples, pair)
    lexical_hits = _top_pairs(store, LEXICAL, qvecs[LEXICAL], k_references, pair)
    syntactic_hits = _top_pairs(store, SYNTACTIC, qvecs[SYNTACTIC], k_references, pair)

    weights = load_weights(weights_path, weights_profile)
    hybrid_hits = hybrid_rank(
        store,
        dict(qvecs),
        weights,
        k=None,
        exclude_rows={(pair, "interview"), (pair, "article"), (pair, None)},
    )
    narrative_pairs: list[tuple[str, float]] = []
    seen_pairs: set[str] = set()
    for h in hybrid_hits:
        if h.pair_id in seen_pairs or h.pair_id == pair or h.pair_id in holdout:
            continue
        seen_pairs.add(h.pair_id)
        narrative_pairs.append((h.pair_id, h.score))
        if len(narrative_pairs) == k_narratives:
            break

    article_cache: dict[str, tuple[str | None, list[str]]] = {}

    def article_of(pid: str) -> tuple[str | None, list[str]]:
        if pid not in article_cache:
            article_cache[pid] = _article_blocks(load_spans(segments_path, pid))
        return article_cache[pid]

    # ---- sections ----
    sections: dict[str, ContextSection] = {}

    # target_interview (base; all conditions)
    iv_blocks = _interview_blocks(spans)
    if not iv_blocks:
        raise ContextError(f"pair {pair} has no first-class interview spans in {segments_path}")
    content, dropped, trunc = _fit_blocks(iv_blocks, caps["target_interview"])
    sections["target_interview"] = _section(
        "target_interview",
        "the held-out interview itself (first-class spans, author's own words)",
        content,
        [{"kind": "interview", "pair_id": pair, "n_spans": len(iv_blocks)}],
        dropped,
        trunc,
    )

    # neighbor_examples (A) — semantic RAG over library articles
    blocks, prov = [], []
    for pid, score, side in semantic_hits:
        title, paras = article_of(pid)
        header = f"[article — pair {pid}, semantic match {score:.3f}]"
        excerpt, d, t = _article_excerpt(title, paras, icaps["example_item"], header)
        if not excerpt:
            continue
        blocks.append(excerpt)
        prov.append(
            {"pair_id": pid, "channel": "semantic", "score": round(score, 4), "matched_side": side}
        )
    content, dropped, trunc = _fit_blocks(blocks, caps["neighbor_examples"])
    prov = prov[: len(prov) - dropped]
    sections["neighbor_examples"] = _section(
        "neighbor_examples",
        "published articles of the semantically nearest library interviews",
        content,
        prov,
        dropped,
        trunc,
    )

    # lexical / syntactic references (B) — pairs not already shown in A
    shown = {pid for pid, *_ in semantic_hits}
    for name, channel, hits, label in (
        (
            "lexical_references",
            "lexical",
            lexical_hits,
            "lexically similar (shared vocabulary/n-grams)",
        ),
        (
            "syntactic_references",
            "syntactic",
            syntactic_hits,
            "syntactically similar (POS patterns)",
        ),
    ):
        blocks, prov = [], []
        for pid, score, side in hits:
            if pid in shown:
                continue
            shown.add(pid)
            title, paras = article_of(pid)
            header = f"[article — pair {pid}, {channel} match {score:.3f}]"
            excerpt, d, t = _article_excerpt(title, paras, icaps["ref_item"], header)
            if not excerpt:
                continue
            blocks.append(excerpt)
            prov.append(
                {"pair_id": pid, "channel": channel, "score": round(score, 4), "matched_side": side}
            )
        content, dropped, trunc = _fit_blocks(blocks, caps[name])
        prov = prov[: len(prov) - dropped]
        sections[name] = _section(
            name, f"article openings from the {label} channel", content, prov, dropped, trunc
        )

    # author_style_profile (B)
    header, prov, body = render_style_profile(profiles, library_pairs)
    content = f"{header}\n{body}".strip()
    over = estimate_tokens(content) > caps["author_style_profile"]
    sections["author_style_profile"] = _section(
        "author_style_profile",
        "deterministic author style aggregate (lexis + syntax + quote habits)",
        content,
        prov,
        0,
        over,
    )

    # thought_chains (C) — chains of A's semantic neighbor pairs
    blocks, prov = [], []
    for pid, score, _side in semantic_hits[:k_chains]:
        chain = chains.get(pid)
        if chain is None:
            continue
        lines = [f"[thought chain — pair {pid}, operation: {chain.get('operation')}]"]
        if chain.get("central_theme"):
            lines.append(f"central theme: {chain['central_theme']}")
        for obs in chain.get("observations", [])[:4]:
            lines.append(f"- observation [{obs.get('tier', '?')}]: {obs.get('text')}")
        for interp in chain.get("interpretations", [])[:2]:
            lines.append(
                f"- interpretation [{interp.get('tier', '?')}], "
                f"conf {interp.get('confidence', '?')}: {interp.get('text')}"
            )
        blocks.append("\n".join(lines))
        prov.append(
            {
                "pair_id": pid,
                "channel": "semantic",
                "score": round(score, 4),
                "artifact": "thought_chain",
                "operation": chain.get("operation"),
            }
        )
    content, dropped, trunc = _fit_blocks(blocks, caps["thought_chains"])
    prov = prov[: len(prov) - dropped]
    sections["thought_chains"] = _section(
        "thought_chains",
        "how the author reasoned on the neighbor interviews (operation → observations)",
        content,
        prov,
        dropped,
        trunc,
    )

    # narrative_structures (D) — records of the hybrid-ranked pairs
    blocks, prov = [], []
    for pid, score in narrative_pairs:
        record = narratives.get(pid)
        if record is None:
            continue
        roles = " → ".join(r.role for r in record.paragraph_roles)
        lines = [
            f"[narrative structure — pair {pid}, hybrid match {score:.3f}]",
            f"template: {record.template.name} ({record.template.tier}) | "
            f"opening: {record.opening_strategy} | conclusion: {record.conclusion_type} | "
            f"resolution: {record.resolution}",
            f"pacing: {record.metrics.n_paragraphs} paragraphs, mean sentence "
            f"{record.metrics.sentence_token_mean:.1f} tokens, quote-sentence ratio "
            f"{record.metrics.quote_sentence_ratio:.2f}",
            f"roles: {roles}",
        ]
        blocks.append("\n".join(lines))
        prov.append(
            {
                "pair_id": pid,
                "channel": "hybrid",
                "score": round(score, 4),
                "artifact": "narrative_record",
                "template": record.template.name,
            }
        )
    content, dropped, trunc = _fit_blocks(blocks, caps["narrative_structures"])
    prov = prov[: len(prov) - dropped]
    sections["narrative_structures"] = _section(
        "narrative_structures",
        "article shapes (template/roles/pacing) of the hybrid-ranked library pairs",
        content,
        prov,
        dropped,
        trunc,
    )

    # ---- assemble cumulatively + audit ----
    contexts: dict[str, list[ContextSection]] = {}
    for condition, names in CONDITION_SECTIONS.items():
        contexts[condition] = [sections[n] for n in names]

    for condition, secs in contexts.items():
        for sec in secs:
            for entry in sec.provenance:
                pid = entry.get("pair_id")
                if pid is None or pid == pair:
                    continue
                if pid in holdout:
                    raise ContextError(
                        f"holdout pair {pid} leaked into section {sec.name!r} of condition "
                        f"{condition} — refusing to emit (SPEC §11 step 16 hard rule)"
                    )
    return contexts


def context_totals(contexts: Mapping[str, list[ContextSection]]) -> dict[str, int]:
    """Estimated context tokens per condition (§12 efficiency metric input)."""
    return {c: sum(s.token_estimate for s in secs) for c, secs in contexts.items()}
