"""Phase 5 — generation runner + manifests (docs/PLAN.md step 4).

One generation unit is a (holdout pair, condition) pair. For each unit the
runner:

1. assembles the condition's contexts (:func:`assemble_contexts` — refuses
   non-holdout pairs, so generation can only ever run on the Phase-5 holdout),
2. builds the prompt (base + cumulative addenda, :mod:`byline.generate.prompts`),
3. calls ``chat_text`` (thinking off by default — the same policy as every
   other Phase-2+ LLM step, DECISIONS 2026-12-06),
4. writes ``outputs/generation/<pair>/<cond>/article.md`` and
   ``manifest.json`` **immediately after that unit completes** — a shared
   server freeze mid-run loses at most one unit, and ``--force``-less reruns
   skip finished ones (resumability, PLAN step 4/8 risk note).

The manifest is the audit artifact for SPEC §12: prompt sha256, per-section
token estimates, server-reported token usage, latency, and the retrieved
pair ids per section (provenance integrity is checked in step 6's metrics,
not here — the runner only records).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from byline.common.config import Settings
from byline.common.llm import LLMResponseError, chat_text, get_client
from byline.generate.context import ContextSection, assemble_contexts
from byline.generate.prompts import build_prompt

#: Ladder order (SPEC §12 ablation: B⊃A, C⊃B, D⊃C).
ALL_CONDITIONS: tuple[str, ...] = ("A", "B", "C", "D")

DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 4096


class GenerationError(RuntimeError):
    """A single generation unit failed (bad model reply, IO problem)."""


# ---------------------------------------------------------------------------
# output layout
# ---------------------------------------------------------------------------


def unit_dir(out_dir: Path, pair: str, condition: str) -> Path:
    return Path(out_dir) / pair / condition


def article_path(out_dir: Path, pair: str, condition: str) -> Path:
    return unit_dir(out_dir, pair, condition) / "article.md"


def manifest_path(out_dir: Path, pair: str, condition: str) -> Path:
    return unit_dir(out_dir, pair, condition) / "manifest.json"


def is_done(out_dir: Path, pair: str, condition: str) -> bool:
    """True when the unit has a parseable manifest — the resume check."""
    mp = manifest_path(out_dir, pair, condition)
    if not mp.exists():
        return False
    try:
        json.loads(mp.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return article_path(out_dir, pair, condition).exists()


# ---------------------------------------------------------------------------
# single unit
# ---------------------------------------------------------------------------


def _section_manifest(sec: ContextSection) -> dict[str, Any]:
    return {
        "name": sec.name,
        "token_estimate": sec.token_estimate,
        "n_dropped": sec.n_dropped,
        "truncated": sec.truncated,
        "retrieved_pair_ids": sorted(sec.retrieved_pair_ids),
    }


def generate_one(
    pair: str,
    condition: str,
    *,
    out_dir: Path = Path("outputs/generation"),
    prompts_dir: Path = Path("prompts"),
    thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    settings: Settings | None = None,
    contexts: dict[str, list[ContextSection]] | None = None,
) -> dict[str, Any]:
    """Generate one (pair, condition) unit and write article + manifest.

    Returns the manifest dict. ``contexts`` may carry pre-assembled contexts
    (tests, and dry-run reuse); otherwise :func:`assemble_contexts` builds all
    four conditions for ``pair`` — which raises ``ContextError`` for a
    non-holdout pair (the Phase-5 generation gate).
    """
    if condition not in ALL_CONDITIONS:
        raise GenerationError(
            f"unknown condition {condition!r} — expected one of {list(ALL_CONDITIONS)}"
        )
    settings = settings or Settings()
    contexts = contexts or assemble_contexts(pair)
    bundle = build_prompt(contexts[condition], condition, prompts_dir=prompts_dir)

    client = get_client(settings)
    t0 = time.time()
    try:
        result = chat_text(
            client,
            settings.llama_model,
            bundle.messages,
            thinking=thinking,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except LLMResponseError as e:
        raise GenerationError(f"pair {pair} condition {condition}: {e}") from e
    latency_s = round(time.time() - t0, 1)

    manifest: dict[str, Any] = {
        "pair_id": pair,
        "condition": condition,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": settings.llama_model,
        "thinking": thinking,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "prompt_sha256": bundle.prompt_sha256,
        "prompt_token_estimate": bundle.token_estimate,
        "sections": [_section_manifest(s) for s in contexts[condition]],
        "retrieved_pair_ids": sorted(
            {pid for s in contexts[condition] for pid in s.retrieved_pair_ids}
        ),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "latency_s": latency_s,
        "article_file": "article.md",
    }

    a_path = article_path(out_dir, pair, condition)
    m_path = manifest_path(out_dir, pair, condition)
    a_path.parent.mkdir(parents=True, exist_ok=True)
    a_path.write_text(result.text.rstrip() + "\n", encoding="utf-8")
    m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# batch runner (holdout pairs × conditions, resumable)
# ---------------------------------------------------------------------------


def run_holdout_generation(
    *,
    holdout_path: Path = Path("configs/holdout.json"),
    out_dir: Path = Path("outputs/generation"),
    prompts_dir: Path = Path("prompts"),
    conditions: tuple[str, ...] = ALL_CONDITIONS,
    skip_done: bool = True,
    thinking: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    failures_path: Path | None = Path("outputs/generation_failures.jsonl"),
    settings: Settings | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate every holdout pair × condition (PLAN steps 5/8).

    Resumable: units with a parseable manifest are skipped unless
    ``skip_done=False``. Failures never stop the run — each is appended to
    ``failures_path`` (rewritten at run start) and retried on the next run;
    failures are logged, not silently retried.
    """
    from byline.editorial.extract import load_holdout_pairs

    note = progress or (lambda _line: None)
    bad = [c for c in conditions if c not in ALL_CONDITIONS]
    if bad:
        raise GenerationError(f"unknown conditions {bad} — expected {list(ALL_CONDITIONS)}")
    holdout = sorted(load_holdout_pairs(holdout_path))
    if not holdout:
        raise GenerationError(f"no holdout pairs in {holdout_path}")

    failures: list[dict[str, Any]] = []

    def flush_failures() -> None:
        if failures_path is None:
            return
        Path(failures_path).write_text(
            "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in failures),
            encoding="utf-8",
        )

    if failures_path is not None:
        flush_failures()  # reflect THIS run's attempts

    generated: list[str] = []
    skipped: list[str] = []
    units: list[dict[str, Any]] = []

    for pair in holdout:
        for condition in conditions:
            tag = f"pair {pair} condition {condition}"
            if skip_done and is_done(out_dir, pair, condition):
                skipped.append(f"{pair}/{condition}")
                note(f"{tag}: SKIP already generated")
                continue
            try:
                manifest = generate_one(
                    pair,
                    condition,
                    out_dir=out_dir,
                    prompts_dir=prompts_dir,
                    thinking=thinking,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    settings=settings,
                )
            except Exception as e:  # noqa: BLE001 — a run must survive any single unit's bug
                failures.append(
                    {
                        "pair_id": pair,
                        "condition": condition,
                        "error": f"{type(e).__name__}: {e}",
                        "failed_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                )
                flush_failures()
                note(f"{tag}: FAILED ({type(e).__name__})")
                continue
            units.append(manifest)
            generated.append(f"{pair}/{condition}")
            note(
                f"{tag}: OK completion_tokens={manifest['completion_tokens']} "
                f"latency={manifest['latency_s']}s"
            )

    return {
        "generated": generated,
        "n_generated": len(generated),
        "skipped_done": skipped,
        "failures": failures,
        "units": units,
        "total_completion_tokens": sum(m["completion_tokens"] or 0 for m in units),
        "total_prompt_tokens": sum(m["prompt_tokens"] or 0 for m in units),
        "mean_latency_s": round(sum(m["latency_s"] for m in units) / len(units), 1)
        if units
        else 0.0,
    }
