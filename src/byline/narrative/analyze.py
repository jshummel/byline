"""Per-pair narrative analysis (SPEC §11 step 12, docs/PLAN.md Phase 3 step 4).

Division of labor — same split as editorial/extract.py: the model does judgment,
the pipeline does bookkeeping.
- The LLM assigns a structural role to every article paragraph, picks a narrative
  template (from configs/narrative_templates.json + the escape buckets), and labels
  the qualitative attributes (theme-introduction point, resolution-vs-ambiguity,
  emphasis/repetition). It cites span ids only.
- This module attaches the deterministic metrics from metrics.py (pacing curve,
  quote density, opening/final sentence, opening/conclusion classifiers), backfills
  title + lede-as-title flag, normalizes arrow-drift in template names (LESSONS
  2026-12-06), and validates the result against schema.py. No model-computed
  statistics are trusted.

Holdout guard: refuses any pair in configs/holdout.json (same HoldoutPairError as
extraction — narrative records are library artifacts, Phase 5 rule).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from byline.common.config import Settings
from byline.common.llm import LLMResponseError, chat_json, get_client
from byline.editorial.extract import HoldoutPairError, load_holdout_pairs, load_manifest_row
from byline.narrative.metrics import article_paragraph_spans, compute_metrics
from byline.narrative.schema import (
    NarrativeRecord,
    NarrativeValidationError,
    load_template_names,
    validate_record,
)

DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.3

# Suggested vocabulary from PLAN Phase 3 (the plan's role list); the model may use
# others, but 'opening' and 'conclusion' must appear (validate_record enforces).
ROLE_HINTS = "opening, context, evidence, theme_introduction, transition, climax, conclusion"

PROMPT = """You are analyzing the STRUCTURE of one published newspaper arts & culture
feature article (no source material involved — the article alone).

Return ONE narrative record as JSON.

1. TEMPLATE: pick the narrative template the article follows. Valid names (choose one,
verbatim, including arrows and spacing):
{template_block}
- "no_template" is a valid and honest choice when the article resists all skeletons.
- "other_proposed" requires a one-sentence "template_rationale" describing the skeleton.

2. PARAGRAPH ROLES: assign exactly one structural role to EVERY paragraph. Suggested
vocabulary: {role_hints} — other structural roles are allowed if they fit. The first
paragraph-group must include role "opening"; the last must include role "conclusion".

3. QUALITATIVE ATTRIBUTES:
- "theme_intro_span": the pass id of the paragraph where the central theme is first
  clearly introduced (null if never explicitly introduced).
- "resolution": "resolved" | "ambiguous" | "mixed" | "unknown" — does the article
  close its central tension, leave it open, or partly both?
- "emphasis": one short note on notable emphasis/repetition patterns (null if none).

Deterministic measurements for this article (computed by the pipeline — do NOT
recompute or contradict them; use them to inform role/template judgment):
{metrics_block}

Rules:
- Cite ONLY the paragraph span ids listed above (pass_xxx). Titles/bylines are not
  paragraphs and must not be cited.
- Every listed paragraph must appear in exactly one role.
- "confidence_overall": 0-1 for your template + role assignment together.

Return JSON exactly in this shape:
{{"template": "<name from the list above>", "template_rationale": null,
 "paragraph_roles": [{{"span_id": "pass_003", "role": "opening"}}],
 "theme_intro_span": "pass_005", "resolution": "resolved",
 "emphasis": null, "confidence_overall": 0.85}}

=== ARTICLE: {article_name} ===
Title: {title_line}

{article_block}
"""

REPAIR_PROMPT = """Your previous reply failed validation:
{problems}

Fix exactly these issues and return the corrected JSON only, in the same shape as
before. Do not add commentary.
"""


class NarrativeAnalysisError(RuntimeError):
    """Analysis failed validation after all repair attempts; caller records it."""

    def __init__(self, message: str, raw: str | None = None) -> None:
        super().__init__(message)
        self.raw = raw


def normalize_template_name(name: str) -> str:
    """Fold arrow drift: 'a -> b->c' / 'a → b → c' → 'a → b → c' (LESSONS 2026-12-06)."""
    parts = [p.strip() for p in re.split(r"->|→", name)]
    return " → ".join(p for p in parts if p)


def _template_block(valid_templates: list[str]) -> str:
    return "\n".join(f'- "{t}"' for t in valid_templates)


def _metrics_block(computed: dict) -> str:
    m = computed["metrics"]
    lines = [
        f"- paragraphs (document order): {', '.join(computed['paragraph_spans'])}",
        f"- tokens per paragraph: {m.paragraph_token_counts}",
        f"- quoted sentences per paragraph: {m.paragraph_quote_counts}",
        f"- sentences per paragraph: {m.paragraph_sentence_counts}",
        f"- mean sentence length: {m.sentence_token_mean} tokens; "
        f"quote ratio: {m.quote_sentence_ratio}",
        f"- deterministic opening classification: {computed['opening_strategy']}",
        f"- deterministic conclusion classification: {computed['conclusion_type']}",
    ]
    return "\n".join(lines)


def build_prompt(
    *,
    computed: dict,
    paragraph_rows: list[dict],
    valid_templates: list[str],
    article_name: str,
) -> str:
    title = computed["title"]
    if computed["suspected_lede"]:
        title_line = "(none — the article has no title line; do not cite a title)"
    else:
        title_line = title or "(unknown)"
    article_block = "\n\n".join(f"[{p['span_id']}]\n{p['text']}" for p in paragraph_rows)
    return PROMPT.format(
        template_block=_template_block(valid_templates),
        role_hints=ROLE_HINTS,
        metrics_block=_metrics_block(computed),
        article_name=article_name,
        title_line=title_line,
        article_block=article_block,
    )


def load_paragraph_span_rows(segments_path: Path, pair: str) -> list[dict]:
    rows = [
        json.loads(line)
        for line in Path(segments_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return article_paragraph_spans([r for r in rows if r["pair_id"] == pair])


def postprocess(
    raw: dict,
    *,
    pair: str,
    computed: dict,
    paragraph_rows: list[dict],
    valid_templates: list[str],
) -> NarrativeRecord:
    """Attach deterministic metrics + validate a model reply into a NarrativeRecord."""
    paragraph_ids = [p["span_id"] for p in paragraph_rows]
    known = set(paragraph_ids)

    unknown = [
        r.get("span_id") for r in raw.get("paragraph_roles", []) if r.get("span_id") not in known
    ]
    if unknown:
        raise NarrativeValidationError([f"unknown paragraph span ids cited: {unknown}"])

    template_name = normalize_template_name(str(raw.get("template") or ""))
    if template_name not in valid_templates:
        raise NarrativeValidationError(
            [
                f"template {raw.get('template')!r} normalizes to {template_name!r}, not in "
                f"valid names: {valid_templates}"
            ]
        )

    record_dict = {
        "pair_id": pair,
        "article_title": computed["title"],
        "suspected_lede": computed["suspected_lede"],
        "metrics": computed["metrics"],
        "opening_strategy": computed["opening_strategy"],
        "theme_intro_span": raw.get("theme_intro_span"),
        "theme_intro_tier": "model_inferred",
        "conclusion_type": computed["conclusion_type"],
        "resolution": raw.get("resolution") or "unknown",
        "emphasis": raw.get("emphasis"),
        "template": {
            "name": template_name,
            "rationale": raw.get("template_rationale"),
            "tier": "model_inferred",
        },
        "paragraph_roles": raw.get("paragraph_roles", []),
        "confidence_overall": raw.get("confidence_overall", 0.5),
    }
    record = NarrativeRecord.model_validate(record_dict)
    validate_record(
        record,
        article_paragraph_ids=known,
        valid_templates=valid_templates,
    )
    return record


def analyze_narrative(
    pair: str,
    *,
    segments: Path = Path("data/derived/segments.jsonl"),
    parse_dir: Path = Path("data/derived/parse"),
    manifest_path: Path = Path("data/derived/manifest.jsonl"),
    templates_path: Path = Path("configs/narrative_templates.json"),
    holdout_path: Path = Path("configs/holdout.json"),
    thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    repair_retries: int = 1,
    settings: Settings | None = None,
) -> tuple[NarrativeRecord, dict[str, Any]]:
    """Analyze + validate one pair's article structure. Returns (record, meta).

    Raises HoldoutPairError for holdout pairs, NarrativeAnalysisError after failed
    validation.
    """
    if pair in load_holdout_pairs(holdout_path):
        raise HoldoutPairError(
            f"pair {pair} is holdout (configs/holdout.json) — no narrative analysis before Phase 5"
        )
    settings = settings or Settings()
    pair_row = load_manifest_row(manifest_path, pair)
    computed = compute_metrics(pair, segments_path=segments, parse_dir=parse_dir)
    paragraph_rows = load_paragraph_span_rows(segments, pair)
    valid_templates = load_template_names(templates_path)

    prompt = build_prompt(
        computed=computed,
        paragraph_rows=paragraph_rows,
        valid_templates=valid_templates,
        article_name=pair_row["article_file"],
    )
    client = get_client(settings)
    messages = [{"role": "user", "content": prompt}]

    t0 = time.time()
    try:
        raw = chat_json(
            client,
            settings.llama_model,
            messages,
            thinking=thinking,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except LLMResponseError as e:
        raise NarrativeAnalysisError(f"pair {pair}: model reply was not JSON", raw=e.raw) from e
    first_latency = time.time() - t0

    problems: list[str] = []
    for attempt in range(repair_retries + 1):
        try:
            record = postprocess(
                raw,
                pair=pair,
                computed=computed,
                paragraph_rows=paragraph_rows,
                valid_templates=valid_templates,
            )
            break
        except (NarrativeValidationError, ValidationError) as e:
            problems = (
                e.problems
                if isinstance(e, NarrativeValidationError)
                else [
                    f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
                    for err in e.errors()
                ]
            )
            if attempt == repair_retries:
                raise NarrativeAnalysisError(
                    f"pair {pair}: validation failed after {attempt + 1} attempt(s): "
                    + "; ".join(problems),
                    raw=json.dumps(raw, ensure_ascii=False),
                ) from e
            messages = messages + [
                {"role": "assistant", "content": json.dumps(raw, ensure_ascii=False)},
                {"role": "user", "content": REPAIR_PROMPT.format(problems="\n".join(problems))},
            ]
            try:
                raw = chat_json(
                    client,
                    settings.llama_model,
                    messages,
                    thinking=thinking,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except LLMResponseError as e2:
                raise NarrativeAnalysisError(
                    f"pair {pair}: repair reply was not JSON", raw=e2.raw
                ) from e2
    else:  # pragma: no cover — loop always breaks or raises
        raise NarrativeAnalysisError(f"pair {pair}: analysis loop ended without a record")

    meta = {
        "pair_id": pair,
        "latency_s": round(time.time() - t0, 1),
        "first_call_latency_s": round(first_latency, 1),
        "thinking": thinking,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "n_paragraphs": record.metrics.n_paragraphs,
        "repair_attempts": len(problems) > 0,
    }
    return record, meta


def upsert_record(record: NarrativeRecord, out_path: Path) -> int:
    """Write record into narrative.jsonl, replacing any existing row for the pair."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            row = json.loads(line)
            if row["pair_id"] != record.pair_id:
                rows.append(row)
    rows.append(record.model_dump(mode="json", exclude_none=False))
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
