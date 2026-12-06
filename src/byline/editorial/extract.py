"""Per-pair thought-chain extraction (SPEC §11 step 10, docs/PLAN.md Phase 2 step 5+).

Division of labor — the model does cognition, the pipeline does bookkeeping:
- The LLM picks the operation, writes observations/interpretations/relationships/theme/
  narrative structure, and cites span ids for evidence and output references.
- This module deterministically backfills evidence text/offsets/source_section from
  segments.jsonl, forces SPEC §3.5 tiers on first-class evidence, populates
  alignments[] from the string-alignment store (step 3 output), and validates the
  result against schema.py. Nothing the model asserts about corpus structure is
  trusted verbatim.

Holdout guard: extraction refuses any pair listed in configs/holdout.json (Phase 5 rule).
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from byline.align.string_align import FIRST_CLASS_SECTIONS
from byline.common.config import Settings
from byline.common.llm import LLMResponseError, chat_json, get_client
from byline.editorial.schema import (
    OTHER_OPERATION,
    ChainValidationError,
    ThoughtChain,
    load_taxonomy_operations,
    validate_chain_semantics,
)

ARTICLE_SECTIONS = {"paragraph", "title"}
# Alignments passed to the model as context; thematic (<0.30→0.55 bucket) links are
# candidate-only noise per string_align.py and are excluded from the prompt.
PROMPT_MATCH_QUALITIES = {"verbatim", "near_verbatim", "paraphrase"}
DEFAULT_MAX_TOKENS = 8192
DEFAULT_TEMPERATURE = 0.3

GOLD_EXEMPLAR_PATH = Path("experiments/pair01-hand-experiment/thought_chain_001.json")

PROMPT = """You are reconstructing the editorial thought chain behind one newspaper arts
& culture feature: how a journalist turned interview material into the published article.

Return ONE chain as JSON. Pick the single PRIMARY editorial operation — the dominant
cognitive move from source material to article. Allowed operations (taxonomy v1.0):
{taxonomy_block}
If nothing fits, use "{other}" and describe the move in "other_operation_label".

Rules:
- "evidence": cite interview span ids from section (A). You may set "speaker"
  (author|interviewee|unknown); leave out or use "unknown" when unsure. Cite the spans
  the article's argument actually rests on — not every span you were shown.
- "observations"/"interpretations": your synthesis. Every "evidence_ids" entry must be
  an excerpt id you cited in "evidence". Use tier "author_documented" only where the
  author's notes/answers state it, else "model_inferred".
- "relationships": short structural links between concepts, tier "model_inferred".
- "narrative_structure": template as "role -> role -> role", mapping entries naming the
  article passages (by pass id) that play each role.
- "title_link": only if a title phrase appears in the notes; give the note span id.
- "output_references": article passages (pass ids from section B) that carry the chain.

Return JSON exactly in this shape:
{{"operation": "...", "other_operation_label": null,
 "evidence": [{{"excerpt_id": "ex_013", "speaker": "interviewee"}}],
 "observations": [{{"text": "...", "tier": "author_documented", "evidence_ids": ["ex_013"]}}],
 "relationships": [{{"source": "...", "target": "...", "relationship": "...",
                     "tier": "model_inferred"}}],
 "interpretations": [{{"text": "...", "confidence": 0.9, "tier": "...",
                       "evidence_ids": ["ex_013"]}}],
 "central_theme": "...",
 "narrative_structure": {{"template": "...", "mapping": ["role: <pass ids that play this role>"]}},
 "title_link": null,
 "output_references": [{{"passage_id": "pass_008", "role": "climax quote"}}],
 "confidence_overall": 0.85}}

{few_shot_block}=== (A) AUTHOR'S FIRST-CLASS INTERVIEW MATERIAL ===
{interview_block}

String alignments already computed (interview span → article passage, by quality;
nothing listed = no string overlap for that span):
{alignment_block}

=== (B) PUBLISHED ARTICLE: {article_name} ===
{article_block}
"""

FEW_SHOT_TEMPLATE = """=== GOLD EXAMPLE (pair 01, hand-built; shows the expected abstraction level
and provenance honesty — do NOT copy its content, and note your output shape follows
the JSON spec above, not this example's field details) ===
{exemplar}

"""

REPAIR_PROMPT = """Your previous reply failed validation for this pair:
{problems}

Fix exactly these issues and return the corrected JSON only, in the same shape as
before. Do not add commentary.
"""


class HoldoutPairError(RuntimeError):
    """Raised when extraction is attempted on a holdout pair (Phase 5 hard rule)."""


class ExtractionError(RuntimeError):
    """Extraction failed validation after all repair attempts; caller records it."""

    def __init__(self, message: str, raw: str | None = None) -> None:
        super().__init__(message)
        self.raw = raw


def load_holdout_pairs(path: Path) -> set[str]:
    return set(json.loads(Path(path).read_text(encoding="utf-8"))["pairs"])


def load_manifest_pair_ids(manifest_path: Path) -> list[str]:
    """All pair ids in manifest order (manifest is written sorted)."""
    return [
        json.loads(line)["pair_id"]
        for line in Path(manifest_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_done_pairs(out_path: Path) -> set[str]:
    """Pair ids already extracted in a previous run (resume support, step 6)."""
    out_path = Path(out_path)
    if not out_path.exists():
        return set()
    return {
        json.loads(line)["pair_id"]
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _pair_rows(path: Path, pair: str) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["pair_id"] == pair]


def load_spans(segments_path: Path, pair: str) -> list[dict]:
    return _pair_rows(segments_path, pair)


def load_pair_alignments(alignments_path: Path, pair: str) -> list[dict]:
    return _pair_rows(alignments_path, pair)


def load_manifest_row(manifest_path: Path, pair: str) -> dict:
    rows = _pair_rows(manifest_path, pair)
    if not rows:
        raise FileNotFoundError(f"pair {pair} not in {manifest_path}")
    return rows[0]


def _format_taxonomy(taxonomy_path: Path) -> str:
    cfg = json.loads(Path(taxonomy_path).read_text(encoding="utf-8"))
    lines = []
    for op in cfg["operations"]:
        lines.append(f'- "{op["name"]}": {op["definition"]}')
    return "\n".join(lines)


def _interview_block(spans: list[dict]) -> str:
    return "\n\n".join(
        f"[{s['span_id']} | {s['source_section']}]\n{s['text']}"
        for s in spans
        if s["side"] == "interview" and s["source_section"] in FIRST_CLASS_SECTIONS
    )


def _article_block(spans: list[dict]) -> str:
    return "\n\n".join(
        f"[{s['span_id']} | {s['source_section']}]\n{s['text']}"
        for s in spans
        if s["side"] == "article" and s["source_section"] in ARTICLE_SECTIONS
    )


def _alignment_block(alignments: list[dict], span_ids: set[str]) -> str:
    by_excerpt: dict[str, list[str]] = {}
    for a in alignments:
        if a["excerpt_id"] in span_ids and a["match"] in PROMPT_MATCH_QUALITIES:
            by_excerpt.setdefault(a["excerpt_id"], []).append(f"{a['passage_id']} ({a['match']})")
    if not by_excerpt:
        return "(no string alignments above paraphrase threshold for this pair)"
    return "\n".join(f"{ex} → {', '.join(pgs)}" for ex, pgs in sorted(by_excerpt.items()))


def build_prompt(
    *,
    pair: str,
    spans: list[dict],
    alignments: list[dict],
    taxonomy_path: Path,
    gold_exemplar_path: Path | None = None,
) -> str:
    interview_spans = [
        s for s in spans if s["side"] == "interview" and s["source_section"] in FIRST_CLASS_SECTIONS
    ]
    article_spans = [
        s for s in spans if s["side"] == "article" and s["source_section"] in ARTICLE_SECTIONS
    ]
    few_shot_block = ""
    if gold_exemplar_path is not None:
        exemplar = json.loads(Path(gold_exemplar_path).read_text(encoding="utf-8"))
        few_shot_block = FEW_SHOT_TEMPLATE.format(
            exemplar=json.dumps(exemplar, indent=1, ensure_ascii=False)
        )
    return PROMPT.format(
        taxonomy_block=_format_taxonomy(taxonomy_path),
        other=OTHER_OPERATION,
        few_shot_block=few_shot_block,
        interview_block=_interview_block(interview_spans),
        alignment_block=_alignment_block(alignments, {s["span_id"] for s in interview_spans}),
        article_name=f"article_{pair}",
        article_block=_article_block(article_spans),
    )


def _backfill_evidence(
    raw_evidence: list[dict], spans_by_id: dict[str, dict], pair_row: dict
) -> list[dict]:
    """Fill text/offset/section/format/tier from segments; never trust model text."""
    out = []
    for item in raw_evidence:
        span = spans_by_id[item["excerpt_id"]]
        out.append(
            {
                "source_id": f"interview_{pair_row['pair_id']}",
                "excerpt_id": span["span_id"],
                "text": span["text"],
                "format": pair_row["interview_format"],
                "tier": "author_documented",  # SPEC §3.5: first-class spans only
                "source_section": span["source_section"],
                "speaker": item.get("speaker") or "unknown",
                "offset": {
                    "line": span["start_line"],
                    "char_start": None,
                    "char_end": None,
                },
            }
        )
    return out


def postprocess(
    raw: dict,
    *,
    pair: str,
    pair_row: dict,
    spans: list[dict],
    alignments: list[dict],
    valid_operations: list[str],
) -> ThoughtChain:
    """Backfill + validate a model reply into a §4.2 v1.2 ThoughtChain."""
    spans_by_id = {s["span_id"]: s for s in spans}
    interview_ids = {
        s["span_id"]
        for s in spans
        if s["side"] == "interview" and s["source_section"] in FIRST_CLASS_SECTIONS
    }
    article_ids = {
        s["span_id"]
        for s in spans
        if s["side"] == "article" and s["source_section"] in ARTICLE_SECTIONS
    }

    # Fail fast on unknown ids with a clear message (the repair loop feeds this back).
    unknown_evidence = [
        e.get("excerpt_id")
        for e in raw.get("evidence", [])
        if e.get("excerpt_id") not in spans_by_id
    ]
    if unknown_evidence:
        raise ChainValidationError([f"unknown excerpt ids cited: {unknown_evidence}"])
    unknown_passages = [
        r.get("passage_id")
        for r in raw.get("output_references", [])
        if r.get("passage_id") not in article_ids
    ]
    if unknown_passages:
        raise ChainValidationError([f"unknown passage ids cited: {unknown_passages}"])

    # title_link tolerance: the model may send just the note span id ("ex_019");
    # article_title is backfilled from the article's title span when omitted.
    title_link = raw.get("title_link")
    if isinstance(title_link, str):
        title_link = {"note_source": title_link}
    if isinstance(title_link, dict) and not title_link.get("article_title"):
        title_span = next(
            (s for s in spans if s["side"] == "article" and s["source_section"] == "title"),
            None,
        )
        if title_span is not None:
            title_link = {**title_link, "article_title": title_span["text"]}

    chain_dict = {
        "id": f"thought_{pair}",
        "pair_id": pair,
        "source_document": f"interview_{pair}",
        "output_document": f"article_{pair}",
        "interview_format": pair_row["interview_format"],
        "operation": raw.get("operation"),
        "other_operation_label": raw.get("other_operation_label"),
        "evidence": _backfill_evidence(raw.get("evidence", []), spans_by_id, pair_row),
        "observations": raw.get("observations", []),
        "relationships": raw.get("relationships", []),
        "interpretations": raw.get("interpretations", []),
        "alignments": [
            a
            for a in alignments
            if a["excerpt_id"] in {e["excerpt_id"] for e in raw.get("evidence", [])}
            and a["match"] in PROMPT_MATCH_QUALITIES
        ],
        "central_theme": raw.get("central_theme"),
        "narrative_structure": raw.get("narrative_structure", {}),
        "title_link": title_link,
        "output_references": [
            {**ref, "document_id": f"article_{pair}"} for ref in raw.get("output_references", [])
        ],
        "confidence_overall": raw.get("confidence_overall", 0.5),
    }
    chain = ThoughtChain.model_validate(chain_dict)
    validate_chain_semantics(
        chain,
        valid_operations=valid_operations,
        interview_span_ids=interview_ids,
        article_span_ids=article_ids,
    )
    return chain


def extract_chain(
    pair: str,
    *,
    segments: Path = Path("data/derived/segments.jsonl"),
    alignments_path: Path = Path("data/derived/alignments.jsonl"),
    manifest_path: Path = Path("data/derived/manifest.jsonl"),
    taxonomy_path: Path = Path("configs/editorial_taxonomy.json"),
    holdout_path: Path = Path("configs/holdout.json"),
    gold_exemplar_path: Path | None = GOLD_EXEMPLAR_PATH,
    thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    repair_retries: int = 1,
    few_shot: bool = True,
    settings: Settings | None = None,
) -> tuple[ThoughtChain, dict[str, Any]]:
    """Extract + validate one pair's chain. Returns (chain, meta) with latency + mode.

    Raises HoldoutPairError for holdout pairs, ExtractionError after failed validation.
    Few-shot gold exemplar is used for all pairs except the exemplar's own (01) —
    pair 01 is extracted zero-shot so its gold comparison stays an honest check.
    """
    if pair in load_holdout_pairs(holdout_path):
        raise HoldoutPairError(
            f"pair {pair} is holdout (configs/holdout.json) — no extraction before Phase 5"
        )
    settings = settings or Settings()
    pair_row = load_manifest_row(manifest_path, pair)
    spans = load_spans(segments, pair)
    alignments = load_pair_alignments(alignments_path, pair)
    exemplar = gold_exemplar_path if pair != "01" and few_shot else None
    prompt = build_prompt(
        pair=pair,
        spans=spans,
        alignments=alignments,
        taxonomy_path=taxonomy_path,
        gold_exemplar_path=exemplar,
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
        raise ExtractionError(f"pair {pair}: model reply was not JSON", raw=e.raw) from e
    first_latency = time.time() - t0

    problems: list[str] = []
    for attempt in range(repair_retries + 1):
        try:
            chain = postprocess(
                raw,
                pair=pair,
                pair_row=pair_row,
                spans=spans,
                alignments=alignments,
                valid_operations=load_taxonomy_operations(taxonomy_path),
            )
            break
        except (ChainValidationError, ValidationError) as e:
            problems = (
                e.problems
                if isinstance(e, ChainValidationError)
                else [
                    f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
                    for err in e.errors()
                ]
            )
            if attempt == repair_retries:
                raise ExtractionError(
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
                raise ExtractionError(f"pair {pair}: repair reply was not JSON", raw=e2.raw) from e2
    else:  # pragma: no cover — loop always breaks or raises
        raise ExtractionError(f"pair {pair}: extraction loop ended without a chain")

    meta = {
        "pair_id": pair,
        "latency_s": round(time.time() - t0, 1),
        "first_call_latency_s": round(first_latency, 1),
        "thinking": thinking,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "few_shot": exemplar is not None,
        "n_evidence": len(chain.evidence),
        "n_alignments_in_chain": len(chain.alignments),
        "repair_attempts": len(problems) > 0,
    }
    return chain, meta


def _failure_entry(pair: str, kind: str, message: str, raw: str | None) -> dict[str, Any]:
    return {
        "pair_id": pair,
        "kind": kind,  # non_json_reply | validation_failed | unexpected:<Type>
        "message": message,
        "raw_reply_excerpt": (raw or "")[:2000],
        "failed_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def run_corpus_extract(
    *,
    segments: Path = Path("data/derived/segments.jsonl"),
    alignments_path: Path = Path("data/derived/alignments.jsonl"),
    manifest_path: Path = Path("data/derived/manifest.jsonl"),
    taxonomy_path: Path = Path("configs/editorial_taxonomy.json"),
    holdout_path: Path = Path("configs/holdout.json"),
    out_path: Path = Path("data/derived/thought_chains.jsonl"),
    failures_path: Path = Path("data/derived/extraction_failures.jsonl"),
    thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    repair_retries: int = 1,
    few_shot: bool = True,
    force: bool = False,
    settings: Settings | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Extract every non-holdout pair in the manifest (docs/PLAN.md Phase 2 step 6).

    Resumable: pairs already in `out_path` are skipped unless `force`. Failures never
    stop the run — each is appended to `failures_path` (rewritten at run start, flushed
    after every failure) and retried on the next run. A final audit raises if any
    holdout pair appears in the output (Phase 5 hard rule).
    """
    note = progress or (lambda _line: None)
    pair_ids = load_manifest_pair_ids(manifest_path)
    holdout = load_holdout_pairs(holdout_path)
    done = set() if force else load_done_pairs(out_path)

    failures: list[dict[str, Any]] = []
    Path(failures_path).write_text("", encoding="utf-8")  # reflect THIS run's attempts

    extracted: list[str] = []
    skipped_done: list[str] = []
    skipped_holdout: list[str] = []
    metas: list[dict[str, Any]] = []
    ops: Counter = Counter()
    evidence_tiers: Counter = Counter()
    element_tiers: Counter = Counter()
    zero_alignment_pairs: list[str] = []

    for pair in pair_ids:
        if pair in holdout:
            skipped_holdout.append(pair)
            note(f"pair {pair}: SKIP holdout")
            continue
        if pair in done:
            skipped_done.append(pair)
            note(f"pair {pair}: SKIP already extracted")
            continue
        try:
            chain, meta = extract_chain(
                pair,
                segments=segments,
                alignments_path=alignments_path,
                manifest_path=manifest_path,
                taxonomy_path=taxonomy_path,
                holdout_path=holdout_path,
                thinking=thinking,
                max_tokens=max_tokens,
                temperature=temperature,
                repair_retries=repair_retries,
                few_shot=few_shot,
                settings=settings,
            )
        except ExtractionError as e:
            kind = "non_json_reply" if "not JSON" in str(e) else "validation_failed"
            failures.append(_failure_entry(pair, kind, str(e), e.raw))
            Path(failures_path).write_text(
                "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in failures),
                encoding="utf-8",
            )
            note(f"pair {pair}: FAILED ({kind})")
            continue
        except Exception as e:  # noqa: BLE001 — a run must survive any single-pair bug
            failures.append(_failure_entry(pair, f"unexpected:{type(e).__name__}", str(e), None))
            Path(failures_path).write_text(
                "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in failures),
                encoding="utf-8",
            )
            note(f"pair {pair}: FAILED (unexpected:{type(e).__name__})")
            continue
        upsert_chain(chain, out_path)
        extracted.append(pair)
        metas.append(meta)
        ops[chain.operation] += 1
        for ev in chain.evidence:
            evidence_tiers[ev.tier] += 1
        for obs in chain.observations:
            element_tiers[obs.tier] += 1
        for interp in chain.interpretations:
            element_tiers[interp.tier] += 1
        if meta["n_alignments_in_chain"] == 0:
            zero_alignment_pairs.append(pair)
        note(
            f"pair {pair}: {chain.operation} evidence={meta['n_evidence']} "
            f"latency={meta['latency_s']}s" + (" repair" if meta["repair_attempts"] else "")
        )

    # Final holdout audit — a holdout pair in the output is a hard-rule violation.
    contaminated = load_done_pairs(out_path) & holdout
    if contaminated:
        raise RuntimeError(
            f"holdout pairs {sorted(contaminated)} present in {out_path} — "
            "Phase 5 hard rule violated; remove them before proceeding"
        )

    latencies = [m["latency_s"] for m in metas]
    summary: dict[str, Any] = {
        "extracted": extracted,
        "n_extracted": len(extracted),
        "skipped_done": skipped_done,
        "skipped_holdout": skipped_holdout,
        "failures": failures,
        "operations": dict(ops.most_common()),
        "evidence_tiers": dict(evidence_tiers),
        "observation_interpretation_tiers": dict(element_tiers),
        "zero_alignment_pairs": zero_alignment_pairs,
        "repair_attempts": sum(1 for m in metas if m["repair_attempts"]),
        "latency_s": {
            "mean": round(statistics.fmean(latencies), 1) if latencies else None,
            "median": round(statistics.median(latencies), 1) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
    }
    return summary


def upsert_chain(chain: ThoughtChain, out_path: Path) -> int:
    """Write chain into thought_chains.jsonl, replacing any existing row for the pair."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if out_path.exists():
        for line in out_path.open(encoding="utf-8"):
            row = json.loads(line)
            if row["pair_id"] != chain.pair_id:
                rows.append(row)
    rows.append(chain.model_dump(mode="json", exclude_none=False))
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
