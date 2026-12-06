"""Phase 5 step 7 — human-eval packets (SPEC §12, PLAN step 7).

Renders one markdown packet per holdout pair to ``outputs/eval/<pair>.md``:
the source interview, the reference (published) article, the four generated
articles A–D with their manifest snapshots, a compact auto-metrics table (if
``outputs/eval/<pair>/metrics.json`` exists), and the §12 **human** rubric as
a checklist — the user is the primary judge (SPEC §12 caveat), so the packet
must carry everything needed to judge without opening any other file.

Deterministic, offline: reads ``data/derived/segments.jsonl`` (interview +
reference text), the generation outputs, and the optional metrics JSON. No
LLM, no server.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from byline.eval.auto_metrics import ALL_CONDITIONS, interview_text, reference_text
from byline.generate.run import article_path, manifest_path

#: SPEC §12 human-evaluated rows (the rubric the user fills in).
HUMAN_CRITERIA = (
    ("Theme discovery", "Meaningful underlying themes identified in the article"),
    (
        "Relationship discovery",
        "Unrelated observations from the interview connected to each other",
    ),
    (
        "Editorial depth",
        "Implications beyond basic summarization of the interview",
    ),
    (
        "Narrative coherence",
        "A cohesive central idea holds the article together",
    ),
    (
        "Retrieval relevance",
        "Retrieved neighbor articles / refs / chains / structures were actually useful "
        "(see the unit's retrieved pair ids; A–D use progressively richer retrieval)",
    ),
)

CONDITION_LABELS = {
    "A": "A — Baseline (interview + semantic RAG examples)",
    "B": "B — + Style (lexical/syntactic refs + author style profile)",
    "C": "C — + Cognitive (retrieved thought chains)",
    "D": "D — Full hybrid (+ narrative structures, hybrid retrieval)",
}


class PacketError(RuntimeError):
    """A packet could not be rendered (missing generation outputs, bad data)."""


# ------------------------------------------------------------------ loading


def reference_title(spans: list[dict]) -> str:
    """Article title span, or a note for title-less pairs (30/84/85 pattern)."""
    for s in sorted(spans, key=lambda s: s["start_line"]):
        if s["side"] == "article" and s["source_section"] == "title":
            return s["text"].strip()
    return "(no title line — the lede opens the article)"


def load_units(
    gen_dir: Path, pair: str, conditions: tuple[str, ...] = ALL_CONDITIONS
) -> dict[str, dict]:
    """article.md + manifest.json per condition; missing pieces raise PacketError."""
    units: dict[str, dict] = {}
    missing: list[str] = []
    for cond in conditions:
        a_path = article_path(gen_dir, pair, cond)
        m_path = manifest_path(gen_dir, pair, cond)
        if not a_path.is_file():
            missing.append(f"{pair}/{cond}: no article.md")
            continue
        if not m_path.is_file():
            missing.append(f"{pair}/{cond}: no manifest.json")
            continue
        try:
            manifest = json.loads(m_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            missing.append(f"{pair}/{cond}: corrupt manifest.json ({e})")
            continue
        units[cond] = {
            "article": a_path.read_text(encoding="utf-8"),
            "manifest": manifest,
        }
    if missing:
        raise PacketError(
            "incomplete generation — run `byline generate` first:\n  " + "\n  ".join(missing)
        )
    return units


def has_full_generation(gen_dir: Path, pair: str, conditions: tuple[str, ...]) -> bool:
    return all(
        article_path(gen_dir, pair, c).is_file() and manifest_path(gen_dir, pair, c).is_file()
        for c in conditions
    )


# ------------------------------------------------------------------ rendering


def _unit_header(cond: str, unit: dict) -> list[str]:
    m = unit["manifest"]
    words = len(unit["article"].split())
    return [
        f"- Words: **{words}** | prompt tokens: {m.get('prompt_tokens')} "
        f"(est. {m.get('prompt_token_estimate')}) "
        f"| completion tokens: {m.get('completion_tokens')} | latency: {m.get('latency_s')}s",
        f"- Prompt sha256: `{str(m.get('prompt_sha256'))[:16]}…` "
        f"| generated at: {m.get('generated_at')}",
        f"- Retrieved pair ids: {', '.join(m.get('retrieved_pair_ids') or []) or '(none)'}",
    ]


def _rubric(cond: str) -> list[str]:
    lines = ["### Rubric — check one verdict per criterion", ""]
    for name, desc in HUMAN_CRITERIA:
        lines.append(f"- [ ] **{name}** ({desc}): agree / partial / disagree — notes: ______")
    lines.append(
        "- [ ] **Fidelity flag** (anything NOT supported by the interview): none / list below"
    )
    lines.append("")
    return lines


def _metrics_table(metrics: dict | None, conditions: tuple[str, ...]) -> list[str]:
    if not metrics:
        return [
            "_No auto metrics yet — run `byline eval-metrics --pair <pair>` then re-render "
            "this packet._",
            "",
        ]
    lines = [
        "| Cond | Words | Quotes v/near/para/UNSUP | Fid | POS | Len gap | TTR | Prov |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cond in conditions:
        u = metrics.get("units", {}).get(cond)
        if u is None:
            continue
        qa, fid = u["quote_accuracy"], u["source_fidelity"]
        st, lx = u["structural_similarity"], u["lexical_consistency"]
        prov = "OK" if u["provenance_integrity"]["all_ok"] else "**FAIL**"
        counts = qa["counts"]
        lines.append(
            f"| {cond} | {u['efficiency']['word_count']} "
            f"| {counts['verbatim']}/{counts['near_verbatim']}/{counts['paraphrase']}"
            f"/{counts['unsupported']} "
            f"| {fid['traceable_rate_0.55']} | {st['pos_ngram_jaccard']} "
            f"| {st['mean_len_gap']} | {lx['ttr_gap']} | {prov} |"
        )
    lines.append("")
    return lines


def render_packet(
    pair: str,
    *,
    spans: list[dict],
    gen_dir: Path,
    metrics: dict | None = None,
    conditions: tuple[str, ...] = ALL_CONDITIONS,
) -> str:
    """Full markdown packet for one pair (see module docstring)."""
    units = load_units(gen_dir, pair, conditions)
    interview = interview_text(spans)
    reference = reference_text(spans)
    if not interview.strip():
        raise PacketError(f"pair {pair}: no first-class interview text in segments")

    out: list[str] = [
        f"# Human Eval Packet — Pair {pair}",
        "",
        f"Rendered: {datetime.now(UTC).isoformat(timespec='seconds')} | "
        f"Reference article: **{reference_title(spans)}**",
        "",
        "Human evaluation is the primary measure (SPEC §12); the auto-metrics table is "
        "secondary context. Judge every condition against the interview below. "
        "Conditions are cumulative (B⊃A, C⊃B, D⊃C) — attribute differences to the layer "
        "each condition adds.",
        "",
        "## Auto-metrics summary",
        "",
        *_metrics_table(metrics, conditions),
        "## Source interview (what every condition was given)",
        "",
        "```text",
        interview.rstrip(),
        "```",
        "",
        "## Reference article (Lindsey's published piece — the quality bar)",
        "",
        reference.rstrip() if reference.strip() else "(no article-side text found)",
        "",
        "---",
        "",
    ]
    for cond in conditions:
        unit = units[cond]
        out += [
            f"## Condition {CONDITION_LABELS[cond]}",
            "",
            *_unit_header(cond, unit),
            "",
            unit["article"].rstrip(),
            "",
            *_rubric(cond),
            "---",
            "",
        ]
    out += [
        "## Overall",
        "",
        "- Rank the four conditions from most to least Lindsey-like **for this pair**: ______",
        "- Strongest single improvement over A (which layer earned its context budget?): ______",
        "- Anything fabricated or misattributed anywhere in A–D: ______",
        "",
    ]
    return "\n".join(out)


# ------------------------------------------------------------------ orchestration


def run_packet(
    pair: str,
    *,
    gen_dir: Path = Path("outputs/generation"),
    segments_path: Path = Path("data/derived/segments.jsonl"),
    eval_dir: Path = Path("outputs/eval"),
    conditions: tuple[str, ...] = ALL_CONDITIONS,
) -> Path:
    """Render one pair's packet to ``outputs/eval/<pair>.md``; returns the path."""
    from byline.editorial.extract import load_spans

    spans = load_spans(segments_path, pair)
    metrics_path = Path(eval_dir) / pair / "metrics.json"
    metrics = None
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            metrics = None  # corrupt metrics -> render without the table
    text = render_packet(pair, spans=spans, gen_dir=gen_dir, metrics=metrics, conditions=conditions)
    out_path = Path(eval_dir) / f"{pair}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return out_path
