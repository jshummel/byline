"""Template-distribution report (SPEC §11 Phase 3 step 13; answers RQ4 + risk 11.3).

Pure deterministic pass over `data/derived/narrative/narrative.jsonl` — no LLM calls.
The report is a Phase 3 acceptance artifact, so the audit is strict: it raises rather
than rendering a report that misrepresents the store (holdout contamination, missing
coverage, unparseable rows).

Everything quantitative here is recomputed from the records (whose metrics block is
itself deterministic, metrics.py); the report never invents statistics.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import median

from pydantic import ValidationError

from byline.narrative.schema import NO_TEMPLATE, OTHER_PROPOSED, NarrativeRecord

# Risk 11.3 (SPEC §13 #3): one template must never dominate silently. PLAN Phase 3
# sets the explicit trigger at 60% of the corpus.
DEFAULT_DOMINANCE_THRESHOLD = 0.6


class NarrativeReportError(RuntimeError):
    """Audit failed — rendering anyway would misrepresent the record store."""


def load_records(path: Path) -> dict[str, NarrativeRecord]:
    """Parse + schema-validate the narrative store, keyed by pair id.

    Raises NarrativeReportError if any row is unparseable, fails pydantic validation,
    or duplicates a pair id — a partial store must never render silently.
    """
    records: dict[str, NarrativeRecord] = {}
    problems: list[str] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"line {lineno}: bad JSON ({e})")
            continue
        try:
            record = NarrativeRecord.model_validate(row)
        except ValidationError as e:
            pair = row.get("pair_id", "?") if isinstance(row, dict) else "?"
            problems.append(f"line {lineno} (pair {pair}): {e.error_count()} schema error(s)")
            continue
        if record.pair_id in records:
            problems.append(f"line {lineno}: duplicate pair_id {record.pair_id!r}")
            continue
        records[record.pair_id] = record
    if problems:
        raise NarrativeReportError("narrative store failed to load:\n- " + "\n- ".join(problems))
    if not records:
        raise NarrativeReportError(f"no records in {path} — run `byline narrative --all` first")
    return records


def audit_records(
    records: dict[str, NarrativeRecord],
    *,
    manifest_pair_ids: list[str],
    holdout_pair_ids: set[str],
) -> tuple[set[str], list[str]]:
    """Hard-rule audit. Returns (expected_non_holdout_ids, extra_ids_not_in_manifest).

    Raises on holdout contamination (Phase 5 hard rule) or missing coverage — the
    report must account for every non-holdout pair, or it is not a Phase 3 artifact.
    """
    contaminated = sorted(set(records) & holdout_pair_ids)
    if contaminated:
        raise NarrativeReportError(
            f"holdout pairs {contaminated} present in the narrative store — Phase 5 hard "
            "rule violated; remove their records before generating the report"
        )
    expected = set(manifest_pair_ids) - holdout_pair_ids
    missing = sorted(expected - set(records))
    if missing:
        raise NarrativeReportError(
            f"narrative store is missing {len(missing)} non-holdout pair(s): {missing} — "
            "run `byline narrative --all` to complete the corpus before reporting"
        )
    extra = sorted(set(records) - set(manifest_pair_ids))
    return expected, extra


def _pilot_labels(config: dict) -> dict[str, str]:
    """pair id → pilot template name, from each template's `pilot_pairs` provenance."""
    labels: dict[str, str] = {}
    for tmpl in config.get("templates", []):
        for pair in tmpl.get("pilot_pairs", []):
            labels[str(pair)] = tmpl["name"]
    return labels


def _pct(count: int, total: int) -> str:
    return f"{100.0 * count / total:.1f}%"


def _clip(text: str, width: int) -> str:
    text = " ".join(text.split()).replace("|", "/")
    return text if len(text) <= width else text[: width - 1] + "…"


def render_report(
    records: dict[str, NarrativeRecord],
    *,
    config: dict,
    manifest_pair_ids: list[str],
    holdout_pair_ids: set[str],
    threshold: float = DEFAULT_DOMINANCE_THRESHOLD,
) -> str:
    """Render the markdown report. Callers should `audit_records` first (this does too)."""
    _, extra = audit_records(
        records, manifest_pair_ids=manifest_pair_ids, holdout_pair_ids=holdout_pair_ids
    )

    n = len(records)
    n_expected = len(set(manifest_pair_ids) - holdout_pair_ids)
    ordered = sorted(records.values(), key=lambda r: r.pair_id)
    templates: Counter = Counter(r.template.name for r in ordered)
    openings: Counter = Counter(r.opening_strategy for r in ordered)
    conclusions: Counter = Counter(r.conclusion_type for r in ordered)
    resolutions: Counter = Counter(r.resolution for r in ordered)
    tiers: Counter = Counter(r.template.tier for r in ordered)

    valid_names = [t["name"] for t in config.get("templates", [])]
    for extra_name in (NO_TEMPLATE, OTHER_PROPOSED):
        if extra_name not in valid_names:
            valid_names.append(extra_name)
    unused = [name for name in valid_names if templates.get(name, 0) == 0]

    dominant_name, dominant_count = templates.most_common(1)[0]
    dominant_pct = dominant_count / n
    threshold_hit = dominant_pct >= threshold

    # Pacing / density (deterministic per-record metrics; medians across pairs).
    sent_means = [r.metrics.sentence_token_mean for r in ordered]
    quote_ratios = [r.metrics.quote_sentence_ratio for r in ordered]
    all_par_tokens = [tok for r in ordered for tok in r.metrics.paragraph_token_counts]
    n_paras = [r.metrics.n_paragraphs for r in ordered]
    lede_titles = [r.pair_id for r in ordered if r.article_title is None]

    lines: list[str] = [
        "# Phase 3 narrative template-distribution report",
        "",
        f"Generated by `uv run byline narrative-report` from "
        f"`data/derived/narrative/narrative.jsonl` ({n} records).",
        "Local only — contains article titles from the corpus (outputs/ is git-ignored).",
        "",
        "Answers **RQ4** (can the system identify how the author turns observations into a",
        "cohesive argument?) and **risk 11.3** (template overfitting, SPEC §13 #3).",
        "",
        "---",
        "",
        "## Coverage & holdout",
        "",
        f"- Non-holdout pairs in manifest: **{n_expected}**; records available: "
        f"**{n}/{n_expected}** — every non-holdout pair is accounted for.",
        f"- **Holdout pairs excluded by design**: {', '.join(sorted(holdout_pair_ids))} "
        "(configs/holdout.json). None of them have narrative records; no holdout article "
        "was analyzed for this report (SPEC §11 Phase 5 rule — narrative records are "
        "library artifacts).",
    ]
    if lede_titles:
        lines.append(
            f"- {len(lede_titles)} article(s) have no title span (lede-as-title): "
            f"{', '.join(lede_titles)} (LESSONS 2026-12-05)."
        )
    if extra:
        lines.append(f"- NOTE: {len(extra)} record(s) not in the manifest: {', '.join(extra)}.")
    lines += [
        "",
        "## Template distribution (RQ4)",
        "",
        f"Threshold for the risk-11.3 dominant-template warning: **{threshold:.0%}** on a "
        "single template (docs/PLAN.md Phase 3).",
        "",
        "| Template | Articles | Share |",
        "|---|---:|---:|",
    ]
    for name, count in templates.most_common():
        lines.append(f"| `{name}` | {count} | {_pct(count, n)} |")
    lines.append(f"| **Total** | **{n}** | 100.0% |")
    lines += [
        "",
        f"Provenance: template assignments are `{tiers.most_common(1)[0][0] if tiers else 'n/a'}`"
        + (
            f" ({tiers.most_common(1)[0][1]}/{n}) — model judgment, not author-documented"
            if set(tiers) == {"model_inferred"}
            else f" — tier mix: {dict(tiers)}"
        )
        + ".",
        "",
        "### Risk 11.3 verdict (dominant template)",
        "",
    ]
    if threshold_hit:
        lines += [
            f"> ⚠ **TRIGGERED — template `{dominant_name}` covers {dominant_pct * 100:.0f}% of "
            f"the corpus ({dominant_count}/{n} ≥ {threshold:.0%}).** This is a finding about the "
            "author's method (or a template-set artifact), not a bug to hide. Mitigations per "
            "SPEC §13 #3: keep multiple templates + the `no_template` bucket live, retrieve "
            "diverse examples in Phase 4, and do not collapse generation onto one skeleton.",
        ]
    else:
        lines += [
            f"**Not triggered.** The dominant template `{dominant_name}` covers "
            f"{dominant_pct * 100:.1f}% ({dominant_count}/{n}) — below the {threshold:.0%} "
            f"risk-11.3 threshold, with {len(templates)} distinct templates in use across "
            f"{n} articles.",
            "",
            f"Caveat: `{dominant_name}` is still the plurality at "
            f"{dominant_pct * 100:.1f}%, and the pilot concentrated even harder (80% at n=5). "
            "The 11.3 mitigations stay active: "
            "diverse-example retrieval in Phase 4 and the mandatory `no_template` bucket.",
        ]
    lines += [
        "",
        "### Templates never chosen",
        "",
    ]
    if unused:
        for name in unused:
            note = ""
            for tmpl in config.get("templates", []):
                if tmpl["name"] == name and tmpl.get("pilot_note"):
                    note = f" — {tmpl['pilot_note']}"
            lines.append(f"- `{name}`{note}")
    else:
        lines.append(
            "- None — every configured template (including the escape buckets) "
            "was chosen at least once."
        )
    lines += [
        "",
        "### Pilot vs corpus",
        "",
    ]
    pilot_findings = config.get("pilot_findings")
    if pilot_findings:
        lines += [f"Config `pilot_findings`: {pilot_findings}", ""]
    drift = [
        (pair, pilot_tmpl, records[pair].template.name)
        for pair, pilot_tmpl in sorted(_pilot_labels(config).items())
        if pair in records and records[pair].template.name != pilot_tmpl
    ]
    if drift:
        for pair, pilot_tmpl, corpus_tmpl in drift:
            lines.append(
                f"- Pair {pair} drifted from its open-label pilot pick: "
                f"`{pilot_tmpl}` → `{corpus_tmpl}` (corpus run is authoritative; the "
                "5-pair pilot labels are noisy)."
            )
    else:
        lines.append("- No pilot pair drifted between the open-label pilot and the corpus run.")
    lines += [
        "",
        "## Opening & conclusion strategies",
        "",
        "Deterministic classifiers over the article's first/final sentence (metrics.py); "
        "template choice is the model's structural judgment (section above).",
        "",
        "| Opening strategy | Articles |",
        "|---|---:|",
    ]
    for name, count in openings.most_common():
        lines.append(f"| `{name}` | {count} |")
    lines += [
        "",
        "| Conclusion type | Articles |",
        "|---|---:|",
    ]
    for name, count in conclusions.most_common():
        lines.append(f"| `{name}` | {count} |")
    lines += [
        "",
        "## Resolution & pacing",
        "",
        "| Resolution | Articles | Share |",
        "|---|---:|---:|",
    ]
    for name, count in resolutions.most_common():
        lines.append(f"| `{name}` | {count} | {_pct(count, n)} |")
    lines += [
        "",
        "Deterministic pacing/density across the corpus (medians over pairs):",
        "",
        f"- Paragraphs per article: median {median(n_paras):.0f} "
        f"(range {min(n_paras)}–{max(n_paras)}).",
        f"- Sentence length: median {median(sent_means):.1f} tokens "
        f"(range {min(sent_means):.1f}–{max(sent_means):.1f}).",
        f"- Quoted-sentence ratio: median {median(quote_ratios):.2f} "
        f"(range {min(quote_ratios):.2f}–{max(quote_ratios):.2f}).",
        f"- Paragraph length: median {median(all_par_tokens):.0f} tokens.",
        "",
        "## RQ4 notes",
        "",
        "- RQ4 asks whether the system can identify **how** the author turns observations into",
        "  a cohesive argument. The template distribution above is the first structural answer:",
        f"  {len(templates)} distinct skeletons cover {n} features, and per-paragraph roles +",
        "  theme-introduction points are recorded per article in `data/derived/narrative/`.",
        "- All template/role/theme-introduction assignments are `model_inferred` — a single",
        "  model's structural read, with no `author_documented` tier yet (the interview notes",
        "  side is Phase 3's interview analysis / Phase 5 territory). Treat these as evidence",
        "  of recurring *structure*, not author-verified intent (risk 1, SPEC §3.5).",
        "- Template concentration (section above) feeds Phase 4 retrieval diversity and Phase 5",
        "  generation: do not collapse onto the plurality template by default.",
        "",
        "## Per-article appendix",
        "",
        "| Pair | Title | Template | Opening | Conclusion | Resolution | ¶s | Quote | Sent mean |",
        "|---|---|---|---|---|---|---:|---:|---:|",
    ]
    for r in ordered:
        title = _clip(r.article_title, 60) if r.article_title else "*(no title — lede-as-title)*"
        lines.append(
            f"| {r.pair_id} | {title} | `{r.template.name}` | {r.opening_strategy} | "
            f"{r.conclusion_type} | {r.resolution} | {r.metrics.n_paragraphs} | "
            f"{r.metrics.quote_sentence_ratio:.2f} | {r.metrics.sentence_token_mean:.1f} |"
        )
    lines += [
        "",
        "---",
        "",
        "*Method: deterministic metrics from `narrative/metrics.py` (pacing, quote density, "
        "opening/conclusion classifiers — no model-computed statistics); paragraph roles, "
        "template assignment, theme-introduction point and resolution from the LLM pass "
        "(`byline narrative --all`, thinking off), validated against "
        "`configs/narrative_templates.json` + schema. Regenerate with "
        "`uv run byline narrative-report`.*",
        "",
    ]
    return "\n".join(lines)
