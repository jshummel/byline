"""PLAN step 6 — automated evaluation metrics for generated articles (SPEC §12).

Secondary metrics only: **human evaluation is primary** (SPEC §12 caveat).
Everything here is deterministic — no LLM, no server. Covers the SPEC §12
auto rows:

- **Quote accuracy**: every "..." span in a generated article is string-aligned
  against the pair's first-class interview text (``string_align`` normalization
  + coverage with short coincidental blocks filtered)
  and labelled verbatim / near_verbatim (>=0.85) / paraphrase (>=0.55) /
  unsupported (<0.55). Paraphrase policy: a *direct quote* that is not
  verbatim/near_verbatim is reported as a fidelity risk, never silently
  accepted (round-4 pilot residue: quoted telegraphic note lines, spliced
  quotes — LESSONS 2026-12-06).
- **Source fidelity**: sentence-level best coverage against the interview text.
  Caveat: interview notes are telegraphic, so low coverage does NOT prove
  infidelity — this measures string traceability, not factual support (the
  LLM-judge + human rows of §12 carry the rest).
- **Structural similarity**: POS n-gram (2g/3g) Jaccard + generated-side
  containment vs the reference article, plus sentence-length distribution
  distance (mean gap + 5-word-bucket histogram L1).
- **Lexical consistency**: TTR gap vs reference, signature n-gram overlap
  (Jaccard + containment), and cosine of the generated signature vector to the
  author profile (mean of non-holdout article-side signature vectors from
  ``data/indices/signature_ngrams.npy`` — holdout rows excluded so the
  reference article never leaks into the profile).
- **Efficiency**: tokens + latency straight from the manifest, plus word count.
- **Provenance integrity**: mechanical manifest checks — article exists, hash +
  token usage recorded, condition/pair match, retrieved ids exclude the target
  pair and every holdout pair.

Interview/reference text comes from ``data/derived/segments.jsonl`` (same
first-class sections the generator saw), never from ``corpus/`` directly.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from byline.align.string_align import ARTICLE_SECTIONS, FIRST_CLASS_SECTIONS, normalize_for_match
from byline.style import vectors as vec
from byline.style.lexical import build_lexical_profile

ALL_CONDITIONS = ("A", "B", "C", "D")

# Quote-accuracy ladder: direct quotes below near_verbatim are risks.
VERBATIM = "verbatim"
NEAR_VERBATIM = "near_verbatim"
PARAPHRASE = "paraphrase"
UNSUPPORTED = "unsupported"

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CURLY_QUOTE_RE = re.compile(r"\u201c([^\u201d]{4,})\u201d")
_STRAIGHT_QUOTE_RE = re.compile(r'"([^"]{4,})"')

ParseFn = Callable[[str], list[dict]]

# string_align.coverage_of counts every matching block, which is right for
# multi-line note excerpts but inflates coverage for short texts: random
# prose scores 0.67 against a 200-word haystack on 1-3 char coincidences.
# Quote/sentence classification ignores blocks shorter than this.
MIN_MATCH_BLOCK = 4


# ---------------------------------------------------------------- text helpers


def _parse_default(text: str) -> list[dict]:
    from byline.parse.spacy_parse import load_model, parse_document

    return parse_document(text, load_model())


def extract_quotes(text: str) -> list[str]:
    """Direct-quote spans: curly first, straight as fallback (curly wins)."""
    quotes = [m.group(1).strip() for m in _CURLY_QUOTE_RE.finditer(text)]
    if quotes:
        return quotes
    return [m.group(1).strip() for m in _STRAIGHT_QUOTE_RE.finditer(text)]


def split_sentences(text: str) -> list[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SENT_SPLIT_RE.split(flat) if s.strip()]


def interview_text(spans: list[dict]) -> str:
    """First-class interview text in line order (what the generator was fed)."""
    rows = [
        s for s in spans if s["side"] == "interview" and s["source_section"] in FIRST_CLASS_SECTIONS
    ]
    return "\n".join(s["text"] for s in sorted(rows, key=lambda s: s["start_line"]))


def reference_text(spans: list[dict]) -> str:
    """The held-out pair's published article (title + paragraphs, line order)."""
    rows = [s for s in spans if s["side"] == "article" and s["source_section"] in ARTICLE_SECTIONS]
    return "\n".join(s["text"] for s in sorted(rows, key=lambda s: s["start_line"]))


# ------------------------------------------------------------- quote fidelity


def filtered_coverage(text: str, haystack: str) -> tuple[float, bool]:
    """(coverage, substring) with short coincidental blocks filtered (see above)."""
    a, b = normalize_for_match(text), normalize_for_match(haystack)
    if not a or not b:
        return 0.0, False
    sm = SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(blk.size for blk in sm.get_matching_blocks() if blk.size >= MIN_MATCH_BLOCK)
    return matched / len(a), a in b


def quote_accuracy(quotes: list[str], interview: str) -> dict:
    """Label each direct quote by string coverage against the interview."""
    per_quote = []
    for q in quotes:
        cov, sub = filtered_coverage(q, interview)
        if sub:
            label = VERBATIM
        elif cov >= 0.85:
            label = NEAR_VERBATIM
        elif cov >= 0.55:
            label = PARAPHRASE
        else:
            label = UNSUPPORTED
        per_quote.append({"quote": q, "coverage": round(cov, 3), "label": label})
    counts = {label: 0 for label in (VERBATIM, NEAR_VERBATIM, PARAPHRASE, UNSUPPORTED)}
    for item in per_quote:
        counts[item["label"]] += 1
    n = len(per_quote)
    return {
        "n_quotes": n,
        "counts": counts,
        "verbatim_rate": round((counts[VERBATIM] + counts[NEAR_VERBATIM]) / n, 3) if n else None,
        "per_quote": per_quote,
    }


def source_fidelity(article: str, interview: str) -> dict:
    """Sentence-level string traceability vs the interview (see module caveat)."""
    sentences = split_sentences(article)
    coverages = [filtered_coverage(s, interview)[0] for s in sentences]
    n = len(coverages)
    return {
        "n_sentences": n,
        "median_coverage": round(float(np.median(coverages)), 3) if n else None,
        "traceable_rate_0.55": round(sum(c >= 0.55 for c in coverages) / n, 3) if n else None,
        "thematic_rate_0.30": round(sum(c >= 0.30 for c in coverages) / n, 3) if n else None,
    }


# ------------------------------------------------------------ structural metrics


def pos_ngram_set(records: list[dict]) -> set[str]:
    grams: set[str] = set()
    for rec in records:
        seq = [t["pos"] for t in rec["tokens"]]
        for n in (2, 3):
            for i in range(len(seq) - n + 1):
                grams.add(f"{n}g:{' '.join(seq[i : i + n])}")
    return grams


def _length_hist(lengths: list[int], max_len: int, bucket: int = 5) -> np.ndarray:
    """Sentence-length distribution; shared bucket scale across compared docs."""
    hist = np.zeros(max(max_len // bucket + 1, 2), dtype=float)
    for ln in lengths:
        hist[min(ln // bucket, len(hist) - 1)] += 1
    return hist / hist.sum()


def structural_similarity(gen_records: list[dict], ref_records: list[dict]) -> dict:
    g, r = pos_ngram_set(gen_records), pos_ngram_set(ref_records)
    gen_lens = [len(rec["tokens"]) for rec in gen_records]
    ref_lens = [len(rec["tokens"]) for rec in ref_records]
    max_len = max(gen_lens + ref_lens, default=0)
    return {
        "pos_ngram_jaccard": round(len(g & r) / len(g | r), 3) if g | r else None,
        "pos_ngram_containment": round(len(g & r) / len(g), 3) if g else None,
        "mean_sentence_len_gen": round(float(np.mean(gen_lens)), 1) if gen_lens else None,
        "mean_sentence_len_ref": round(float(np.mean(ref_lens)), 1) if ref_lens else None,
        "mean_len_gap": (
            round(abs(float(np.mean(gen_lens)) - float(np.mean(ref_lens))), 1)
            if gen_lens and ref_lens
            else None
        ),
        "length_hist_l1": (
            round(
                float(
                    np.abs(_length_hist(gen_lens, max_len) - _length_hist(ref_lens, max_len)).sum()
                ),
                3,
            )
            if gen_lens and ref_lens
            else None
        ),
    }


# ------------------------------------------------------------- lexical metrics


def lexical_consistency(
    gen_records: list[dict],
    ref_records: list[dict],
    author_vec: np.ndarray | None = None,
) -> dict:
    gen_prof = build_lexical_profile(gen_records, pair_id="gen", side="article", source="generated")
    ref_prof = build_lexical_profile(ref_records, pair_id="ref", side="article", source="reference")
    sig_gen = {g["text"] for g in gen_prof["signature_ngrams"]}
    sig_ref = {g["text"] for g in ref_prof["signature_ngrams"]}
    out: dict[str, Any] = {
        "ttr_gen": gen_prof["ttr"],
        "ttr_ref": ref_prof["ttr"],
        "ttr_gap": round(abs(gen_prof["ttr"] - ref_prof["ttr"]), 3),
        "signature_jaccard": (
            round(len(sig_gen & sig_ref) / len(sig_gen | sig_ref), 3) if sig_gen | sig_ref else None
        ),
        "signature_containment": (
            round(len(sig_gen & sig_ref) / len(sig_gen), 3) if sig_gen else None
        ),
    }
    if author_vec is not None and sig_gen:
        gen_vec = vec._bag(vec.lexical_features(gen_prof), vec.DEFAULT_DIM)
        out["author_profile_cosine"] = round(float(np.dot(gen_vec, author_vec)), 3)
    return out


def load_author_signature_profile(indices_dir: Path, holdout_pairs: set[str]) -> np.ndarray | None:
    """Mean L2-normalized article-side signature vector over non-holdout pairs."""
    sidecar = json.loads((Path(indices_dir) / "signature_ngrams.json").read_text(encoding="utf-8"))
    matrix = np.load(Path(indices_dir) / "signature_ngrams.npy")
    rows = [
        i
        for i, row in enumerate(sidecar["rows"])
        if row["side"] == "article" and row["pair_id"] not in holdout_pairs
    ]
    if not rows:
        return None
    profile = matrix[rows].mean(axis=0)
    norm = float(np.linalg.norm(profile))
    return profile / norm if norm > 0 else None


# ------------------------------------------------------- efficiency / provenance


def efficiency(manifest: dict, article_text: str) -> dict:
    return {
        "word_count": len(article_text.split()),
        "prompt_tokens": manifest.get("prompt_tokens"),
        "prompt_token_estimate": manifest.get("prompt_token_estimate"),
        "completion_tokens": manifest.get("completion_tokens"),
        "latency_s": manifest.get("latency_s"),
    }


def provenance_integrity(unit_dir: Path, pair_id: str, condition: str, holdout: set[str]) -> dict:
    """Mechanical checks: the unit is complete and leaked nothing it shouldn't."""
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    unit_dir = Path(unit_dir)
    article_path = unit_dir / "article.md"
    add("article_exists", article_path.is_file() and article_path.stat().st_size > 0)
    manifest_path = unit_dir / "manifest.json"
    add("manifest_exists", manifest_path.is_file())
    if not manifest_path.is_file():
        return {"all_ok": False, "checks": checks}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    add("pair_matches", manifest.get("pair_id") == pair_id, str(manifest.get("pair_id")))
    add("condition_matches", manifest.get("condition") == condition, str(manifest.get("condition")))
    sha = manifest.get("prompt_sha256", "")
    add("prompt_sha256_recorded", isinstance(sha, str) and len(sha) == 64, sha[:16])
    add("token_usage_recorded", (manifest.get("prompt_tokens") or 0) > 0)
    add("latency_recorded", (manifest.get("latency_s") or 0) > 0)
    add("generated_at_recorded", bool(manifest.get("generated_at")))
    article_file = manifest.get("article_file")
    add(
        "article_file_matches",
        article_file == "article.md" and (unit_dir / (article_file or "")).is_file(),
        str(article_file),
    )

    retrieved = set(manifest.get("retrieved_pair_ids") or [])
    add("no_holdout_leak", not (retrieved & holdout), str(sorted(retrieved & holdout)))
    add("no_target_pair", pair_id not in retrieved)
    target_sections = [s for s in manifest.get("sections", []) if s["name"] == "target_interview"]
    add(
        "target_interview_not_retrieved",
        bool(target_sections) and not (target_sections[0].get("retrieved_pair_ids") or []),
    )
    return {"all_ok": all(c["ok"] for c in checks), "checks": checks}


# ------------------------------------------------------------------ orchestration


def metrics_for_unit(
    pair_id: str,
    condition: str,
    *,
    gen_dir: Path,
    spans: list[dict],
    holdout: set[str],
    author_vec: np.ndarray | None = None,
    parse_fn: ParseFn = _parse_default,
) -> dict:
    """All metrics for one pair×condition unit. ``spans`` = segments rows for the pair."""
    unit_dir = Path(gen_dir) / pair_id / condition
    article = (unit_dir / "article.md").read_text(encoding="utf-8")
    manifest = json.loads((unit_dir / "manifest.json").read_text(encoding="utf-8"))

    interview = interview_text(spans)
    reference = reference_text(spans)

    gen_records = parse_fn(article)
    ref_records = parse_fn(reference) if reference else []

    return {
        "quote_accuracy": quote_accuracy(extract_quotes(article), interview),
        "source_fidelity": source_fidelity(article, interview),
        "structural_similarity": structural_similarity(gen_records, ref_records),
        "lexical_consistency": lexical_consistency(gen_records, ref_records, author_vec),
        "efficiency": efficiency(manifest, article),
        "provenance_integrity": provenance_integrity(unit_dir, pair_id, condition, holdout),
    }


def run_pair(
    pair_id: str,
    *,
    conditions: tuple[str, ...] = ALL_CONDITIONS,
    gen_dir: Path = Path("outputs/generation"),
    segments_path: Path = Path("data/derived/segments.jsonl"),
    indices_dir: Path = Path("data/indices"),
    holdout_path: Path = Path("configs/holdout.json"),
    out_path: Path | None = None,
    parse_fn: ParseFn = _parse_default,
) -> dict:
    """Metrics for every condition of one pair; writes ``metrics.json``."""
    from byline.editorial.extract import load_holdout_pairs, load_spans

    holdout = load_holdout_pairs(holdout_path)
    spans = load_spans(segments_path, pair_id)
    try:
        author_vec = load_author_signature_profile(indices_dir, holdout)
    except FileNotFoundError:
        author_vec = None  # no signature store yet -> skip the profile cosine

    units = {
        cond: metrics_for_unit(
            pair_id,
            cond,
            gen_dir=gen_dir,
            spans=spans,
            holdout=holdout,
            author_vec=author_vec,
            parse_fn=parse_fn,
        )
        for cond in conditions
    }
    report = {
        "pair_id": pair_id,
        "computed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "reference_available": bool(reference_text(spans)),
        "units": units,
    }
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report
