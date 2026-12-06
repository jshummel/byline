"""Phase 1 — spaCy syntactic parse store (SPEC §11 Phase 1, docs/PLAN.md step 2).

Runs ``en_core_web_sm`` over every normalized document in ``data/raw/`` and
writes one JSONL per doc to ``data/derived/parse/``: one line per sentence with
its text and tokens (index, text, lemma, POS tag, coarse POS, dependency label).

Deterministic: no LLM. Reads only ``data/raw/`` (the normalized copy); never
writes to ``corpus/`` (SPEC §8). Downstream style layers consume these files
and reference ``pair_id`` + sentence/token indices, never raw bytes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MODEL = "en_core_web_sm"

_PAIR_RE = re.compile(r"^(\d+)-")


@dataclass
class ParseSummary:
    """One parsed document: counts + where it went."""

    source: str  # filename in data/raw/
    dest: str  # JSONL filename in data/derived/parse/
    pair_id: str
    side: str  # interview | article
    n_sentences: int
    n_tokens: int


@lru_cache(maxsize=1)
def load_model():
    """Load the spaCy model once per process (lazy: keeps tests importable fast)."""
    import spacy

    return spacy.load(MODEL)


def parse_document(text: str, nlp) -> list[dict]:
    """Sentence-level parse records: {sent, text, tokens: [{i, text, lemma, tag, pos, dep}]}.

    Token ``i`` is the position within the sentence (self-contained JSONL lines).
    Empty sentences are skipped (spaCy never yields them).
    """
    doc = nlp(text)
    records = []
    for sent in doc.sents:
        if not any(tok.text.strip() for tok in sent):
            continue  # spaCy yields whitespace-only pseudo-sentences; skip them
        records.append(
            {
                "sent": len(records),
                "text": sent.text,
                "tokens": [
                    {
                        "i": i,
                        "text": tok.text,
                        "lemma": tok.lemma_,
                        "tag": tok.tag_,
                        "pos": tok.pos_,
                        "dep": tok.dep_,
                        # sentence-relative head index (additive field, step 4):
                        # lets style layers resolve e.g. auxpass -> passive verb
                        "head": tok.head.i - sent.start,
                    }
                    for i, tok in enumerate(sent)
                ],
            }
        )
    return records


def _parse_meta(name: str) -> tuple[str, str]:
    """(pair_id, side) from a corpus filename; raises on unexpected shapes."""
    m = _PAIR_RE.match(name)
    if not m:
        raise ValueError(f"filename has no NN- pair prefix: {name}")
    side = "interview" if "-interview-" in name else "article" if "-article-" in name else ""
    if not side:
        raise ValueError(f"filename is neither interview nor article: {name}")
    return m.group(1), side


def parse_corpus(raw_dir: Path, out_dir: Path) -> list[ParseSummary]:
    """Parse every .txt in ``raw_dir`` and write ``<stem>.jsonl`` into ``out_dir``.

    Returns per-doc summaries. Existing outputs are overwritten (idempotent);
    outputs are derived data and regenerated, never hand-edited (SPEC §8).
    """
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"raw dir not found: {raw_dir}")
    nlp = load_model()
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[ParseSummary] = []
    for src in sorted(raw_dir.glob("*.txt")):
        pair_id, side = _parse_meta(src.name)
        records = parse_document(src.read_text(encoding="utf-8"), nlp)
        dest = out_dir / (src.stem + ".jsonl")
        with dest.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summaries.append(
            ParseSummary(
                source=src.name,
                dest=dest.name,
                pair_id=pair_id,
                side=side,
                n_sentences=len(records),
                n_tokens=sum(len(r["tokens"]) for r in records),
            )
        )
    if not summaries:
        raise ValueError(f"no .txt files found in {raw_dir}")
    return summaries


def summarize(summaries: list[ParseSummary]) -> str:
    n_sent = sum(s.n_sentences for s in summaries)
    n_tok = sum(s.n_tokens for s in summaries)
    return f"parse: {len(summaries)} docs, {n_sent} sentences, {n_tok} tokens"
