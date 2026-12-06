"""Phase 4 — cross-topic retrieval demo (SPEC §11 step 15, docs/PLAN.md step 6).

The vocabulary-independent test: take one pair's article as the query and show
where its *editorial move* lands when the topic changes. Everything here is
offline and deterministic — queries are the source pair's own stored row
vectors (no embedding server, no LLM), so the demo is reproducible from the
built indices alone.

Evidence the report assembles for each neighbour of the source:

- per-channel independent top-k (all five channels, source pair and holdout
  excluded);
- the hybrid ranking under the configured weights (all five channels);
- move labels for source and neighbours (thought-chain ``operation`` +
  narrative-record template name) — what the "move" actually is;
- **lexical cosine** (source article vs neighbour article) — the signature
  n-gram overlap. A neighbour with near-zero lexical cosine but a high
  cognitive/narrative score is a *vocabulary-independent* transfer: the move
  carries across topics without a single shared signature n-gram.

A neighbour is flagged as a transfer candidate when a pair-level channel
(cognitive/narrative) ranks it in its top-k AND its article-side lexical
cosine against the source article is below ``lexical_threshold``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from byline.retrieval.hybrid import RetrievalWeights, hybrid_rank
from byline.retrieval.store import (
    COGNITIVE,
    NARRATIVE,
    SEMANTIC,
    RetrievalStore,
    ScoredRow,
)

#: Pair channels whose hits are move-transfer candidates.
MOVE_CHANNELS = (COGNITIVE, NARRATIVE)
#: Default lexical (signature n-gram) cosine below which overlap counts as ~zero.
DEFAULT_LEXICAL_THRESHOLD = 0.05


class DemoError(RuntimeError):
    """The demo cannot run (bad source pair, missing move labels, ...)."""


@dataclass(frozen=True)
class Candidate:
    """One neighbour considered by the transfer assessment."""

    pair_id: str
    title: str
    move_channel_scores: dict[str, float]  # channel -> cosine (cognitive/narrative)
    lexical_cosine: float  # source article vs neighbour article
    operation: str | None = None
    template: str | None = None


@dataclass(frozen=True)
class DemoResult:
    """Structured demo output; ``render_demo`` turns this into markdown."""

    source_pair: str
    source_title: str
    titles: dict[str, str]
    source_operation: str | None
    source_template: str | None
    per_channel: dict[str, list[ScoredRow]]  # channel -> top-k hits
    hybrid: list  # list[HybridHit]
    weights_profile: str
    weights: dict[str, float]
    transfer_candidates: list[Candidate]  # pair-channel top-k, scored for overlap
    flagged: list[Candidate]  # vocabulary-independent transfer candidates
    lexical_threshold: float


def load_move_labels(chains_path: Path, records_path: Path) -> dict[str, dict[str, str | None]]:
    """pair_id -> {operation, template} from thought chains + narrative records.

    Missing files/chains/records yield ``None`` fields (the demo degrades to
    titles + scores rather than failing); a pair missing from only one source
    still gets whatever the other provides.
    """
    out: dict[str, dict[str, str | None]] = {}

    def _entry(pair_id: str) -> dict[str, str | None]:
        return out.setdefault(pair_id, {"operation": None, "template": None})

    chains_path = Path(chains_path)
    if chains_path.exists():
        for line in chains_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = rec.get("pair_id")
            if not pid:
                continue
            ns = rec.get("narrative_structure") or {}
            _entry(pid)["operation"] = rec.get("operation")
            # The chain's free-text template is a long arrow string; keep it
            # short for the report.
            tmpl = ns.get("template")
            _entry(pid)["template"] = tmpl
    records_path = Path(records_path)
    if records_path.exists():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            pid = rec.get("pair_id")
            if not pid:
                continue
            name = (rec.get("template") or {}).get("name")
            if name:
                _entry(pid)["template"] = name
    return out


def run_demo(
    store: RetrievalStore,
    weights: RetrievalWeights,
    source_pair: str,
    *,
    titles: dict[str, str] | None = None,
    moves: dict[str, dict[str, str | None]] | None = None,
    query_side: str = "article",
    top_k: int = 3,
    hybrid_k: int = 5,
    lexical_threshold: float = DEFAULT_LEXICAL_THRESHOLD,
) -> DemoResult:
    """Run the cross-topic demo for ``source_pair`` and assemble the evidence."""
    if top_k < 1 or hybrid_k < 1:
        raise DemoError("--top-k and --hybrid-k must be >= 1")
    titles = titles or {}
    moves = moves or {}

    source = moves.get(source_pair, {})
    source_title = titles.get(source_pair, "")
    if not source_title:
        raise DemoError(
            f"no title for source pair {source_pair!r} — pass a segments.jsonl with "
            "title spans, or pick a different --source"
        )
    if source_pair in store.holdout and not store.include_holdout:
        raise DemoError(
            f"source pair {source_pair!r} is a holdout pair — the demo library must "
            "never be queried from holdout material (SPEC §11 step 16)"
        )
    for name in (SEMANTIC, COGNITIVE):  # fail early on missing channels
        store.channel(name)

    exclude_rows: set[tuple[str, str | None]] = {
        (source_pair, "article"),
        (source_pair, "interview"),
        (source_pair, None),  # pair channels: the source pair's own row
    }

    # Per-channel independent top-k. Queries are the source's own stored rows.
    per_channel: dict[str, list[ScoredRow]] = {}
    query_vectors: dict[str, object] = {}
    for name in store.available():
        ch = store.channel(name)
        if ch.kind == "side":
            idx = store.row_index(name, source_pair, query_side)
            q = ch.matrix[idx]
            excl = {r.index for r in ch.rows if r.pair_id == source_pair}
        else:
            idx = store.row_index(name, source_pair)
            q = ch.matrix[idx]
            excl = {idx}
        per_channel[name] = store.search(name, q, k=top_k, exclude_indices=excl)
        query_vectors[name] = q.copy()

    hybrid = hybrid_rank(store, query_vectors, weights, k=hybrid_k, exclude_rows=exclude_rows)

    # Move-transfer assessment: every pair ranked by a pair-level channel gets
    # a lexical-overlap score against the source article.
    lexical_channel = "lexical"
    src_lex_idx = store.row_index(lexical_channel, source_pair, "article")
    lex_matrix = store.channel(lexical_channel).matrix
    seen: dict[str, dict[str, float]] = {}
    for name in MOVE_CHANNELS:
        for hit in per_channel.get(name, []):
            seen.setdefault(hit.pair_id, {})[name] = hit.score
    candidates = [
        Candidate(
            pair_id=pid,
            title=titles.get(pid, ""),
            move_channel_scores=scores,
            lexical_cosine=float(
                lex_matrix[src_lex_idx]
                @ lex_matrix[store.row_index(lexical_channel, pid, "article")]
            ),
            operation=moves.get(pid, {}).get("operation"),
            template=moves.get(pid, {}).get("template"),
        )
        for pid, scores in seen.items()
    ]
    candidates.sort(key=lambda c: (-max(c.move_channel_scores.values()), c.pair_id))
    flagged = [
        c for c in candidates if c.lexical_cosine < lexical_threshold and c.move_channel_scores
    ]

    return DemoResult(
        source_pair=source_pair,
        source_title=source_title,
        titles=titles,
        source_operation=source.get("operation"),
        source_template=source.get("template"),
        per_channel=per_channel,
        hybrid=hybrid,
        weights_profile=weights.profile,
        weights=dict(weights.weights),
        transfer_candidates=candidates,
        flagged=flagged,
        lexical_threshold=lexical_threshold,
    )


def _short(text: str | None, n: int = 70) -> str:
    if not text:
        return "—"
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def render_demo(result: DemoResult) -> str:
    """Render the demo ``DemoResult`` as the markdown report."""
    lines: list[str] = []
    add = lines.append
    w = result.weights
    add("# Cross-Topic Retrieval Demo (SPEC §11 step 15)")
    add("")
    add(
        "Vocabulary-independent test: query the store with one pair's own stored "
        "vectors and show where its editorial move lands when the topic changes. "
        "Offline and deterministic — no LLM or embedding server involved."
    )
    add("")
    add(f"- **Source pair:** {result.source_pair} — {_short(result.source_title, 90)}")
    add(
        f"- **Source move:** operation `{result.source_operation or '—'}`; "
        f"template `{_short(result.source_template, 80)}`"
    )
    prof = " ".join(f"{c}={v:g}" for c, v in w.items())
    add(f"- **Hybrid weights:** profile `{result.weights_profile}` ({prof})")
    add(
        "- **Exclusions:** source pair's rows (same-pair leakage) and holdout pairs, "
        "per store policy."
    )
    add("")

    add("## Per-channel independent top-3")
    add("")
    add(
        "Each channel scored alone against the source's own row vector; source pair "
        "and holdout excluded."
    )
    for name, hits in result.per_channel.items():
        add("")
        add(f"### {name}")
        add("")
        add("| # | pair | side | score | title |")
        add("|---|------|------|-------|-------|")
        for i, h in enumerate(hits, 1):
            add(
                f"| {i} | {h.pair_id} | {h.side or 'pair'} | {h.score:.3f} | "
                f"{_short(result.titles.get(h.pair_id, ''), 60)} |"
            )

    add("")
    add(f"## Hybrid ranking (all five channels, top {len(result.hybrid)})")
    add("")
    add("| # | pair | side | score | " + " | ".join(w) + " | title |")
    add("|---|------|------|-------|" + "|".join(["------"] * len(w)) + "|-------|")
    for i, h in enumerate(result.hybrid, 1):
        cells = " | ".join(f"{h.per_channel[c]:.3f}" if c in h.per_channel else "—" for c in w)
        add(
            f"| {i} | {h.pair_id} | {h.side or 'pair'} | {h.score:.3f} | {cells} | "
            f"{_short(result.titles.get(h.pair_id, ''), 55)} |"
        )

    add("")
    add("## Hybrid vs single channels")
    add("")
    add("Where each channel's top-1 lands under the hybrid ranking:")
    add("")
    add("| channel | its top-1 | hybrid rank | hybrid score |")
    add("|---------|-----------|-------------|--------------|")
    for name, hits in result.per_channel.items():
        if not hits:
            continue
        top = hits[0]
        rank = next(
            (
                i
                for i, h in enumerate(result.hybrid, 1)
                if h.pair_id == top.pair_id and h.side == top.side
            ),
            None,
        )
        hscore = next(
            (h.score for h in result.hybrid if h.pair_id == top.pair_id and h.side == top.side),
            None,
        )
        dash = top.side is None  # pair-level top-1: hybrid rows are side rows
        add(
            f"| {name} | {top.pair_id} {top.side or 'pair'} | "
            f"{'—' if dash else (rank if rank else '—')} | "
            f"{'—' if hscore is None else f'{hscore:.3f}'} |"
        )
    add("")
    add(
        "> Pair channels (cognitive/narrative) score pair-level move vectors, but "
        "the hybrid ranking lists article/interview rows — a pair channel's top-1 "
        "pair contributes its move score to *every* row of that pair instead."
    )

    add("")
    add("## Cross-topic transfer assessment")
    add("")
    add(
        f"Neighbours ranked by a pair-level (move) channel, scored for vocabulary "
        f"overlap: lexical cosine between the source article and the neighbour "
        f"article (signature n-gram channel). A candidate is **flagged** when its "
        f"lexical cosine < {result.lexical_threshold:.2f} — the move transfers "
        f"without shared vocabulary."
    )
    add("")
    add("| pair | title | cognitive | narrative | lexical | operation | template | flagged |")
    add("|------|-------|-----------|-----------|---------|-----------|----------|---------|")
    for c in result.transfer_candidates:
        cog = c.move_channel_scores.get(COGNITIVE)
        nar = c.move_channel_scores.get(NARRATIVE)
        flag = "⚑" if c in result.flagged else ""
        add(
            f"| {c.pair_id} | {_short(c.title, 40)} | "
            f"{f'{cog:.3f}' if cog is not None else '—'} | "
            f"{f'{nar:.3f}' if nar is not None else '—'} | "
            f"{c.lexical_cosine:.3f} | `{c.operation or '—'}` | "
            f"{_short(c.template, 45)} | {flag} |"
        )

    add("")
    if result.flagged:
        add(
            f"**Finding:** {len(result.flagged)} vocabulary-independent transfer "
            f"candidate(s): "
            + ", ".join(f"pair {c.pair_id} ({_short(c.title, 40)})" for c in result.flagged)
            + f". Source move: operation `{result.source_operation or '—'}`, "
            f"template `{_short(result.source_template, 60)}`. Each flagged "
            "neighbour ranks in a move channel's top-3 with lexical cosine < "
            f"{result.lexical_threshold:.2f} — the move lands on a different "
            "topic without shared signature vocabulary (compare the operation/"
            "template columns above)."
        )
    else:
        add(
            "**Finding:** no vocabulary-independent transfer candidate met the "
            "threshold this run — report honestly (finding, not bug)."
        )
    add("")
    return "\n".join(lines) + "\n"
