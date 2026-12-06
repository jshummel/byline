"""Phase 1 — corpus normalization (SPEC §8/§10, §11 Phase 0 step 2).

Writes a normalized copy of every corpus file to ``data/raw/`` with UTF-8 BOM
stripped and LF line endings. ``corpus/`` is never mutated (SPEC §8); ``data/
raw/`` is itself the read-only normalized copy, so downstream steps read from
here, never from the corpus.

Deterministic only: byte-level cleaning, no parsing, no LLM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

_UTF8_BOM = b"\xef\xbb\xbf"


@dataclass
class NormalizedFile:
    """One corpus file → its normalized copy, with what cleaning was applied."""

    source_path: str  # relative to corpus dir
    dest_path: str  # relative to data/raw dir
    had_bom: bool
    had_crlf: bool


def normalize_bytes(raw: bytes) -> tuple[bytes, bool, bool]:
    """Strip UTF-8 BOM and convert CRLF (and lone CR) to LF.

    Returns (cleaned_bytes, had_bom, had_crlf). Raises on invalid UTF-8.
    """
    had_bom = raw.startswith(_UTF8_BOM)
    if had_bom:
        raw = raw[len(_UTF8_BOM) :]
    had_crlf = b"\r" in raw  # CRLF or lone CR
    raw = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"corpus file is not valid UTF-8: {e}") from e
    return raw, had_bom, had_crlf


def normalize_corpus(corpus_dir: Path, out_dir: Path) -> list[NormalizedFile]:
    """Normalize every file in ``corpus_dir`` into ``out_dir`` (same filename).

    Does not write anything itself — call :func:`write_normalized` to persist.
    Raises FileNotFoundError/ValueError rather than skipping bad input.
    """
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"corpus dir not found: {corpus_dir}")
    results: list[NormalizedFile] = []
    for src in sorted(corpus_dir.iterdir()):
        if not src.is_file():
            continue
        _, had_bom, had_crlf = normalize_bytes(src.read_bytes())  # validate
        results.append(
            NormalizedFile(
                source_path=src.name,
                dest_path=src.name,
                had_bom=had_bom,
                had_crlf=had_crlf,
            )
        )
    if not results:
        raise ValueError(f"no files found in corpus dir: {corpus_dir}")
    return results


def write_normalized(corpus_dir: Path, out_dir: Path) -> tuple[list[NormalizedFile], int]:
    """Normalize + write all files; returns (rows, n_files_written).

    Filenames are preserved (docs/CONVENTIONS.md: reference via manifest,
    don't rename). Corpus is only ever read.
    """
    rows = normalize_corpus(corpus_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for row in rows:
        cleaned, _, _ = normalize_bytes((corpus_dir / row.source_path).read_bytes())
        (out_dir / row.dest_path).write_bytes(cleaned)
        n += 1
    return rows, n


def summarize(rows: list[NormalizedFile]) -> str:
    n_bom = sum(r.had_bom for r in rows)
    n_crlf = sum(r.had_crlf for r in rows)
    return (
        f"normalize: {len(rows)} files, {n_bom} with BOM stripped, {n_crlf} with CR endings fixed"
    )


def manifest_rows(rows: list[NormalizedFile]) -> list[dict]:
    return [asdict(r) for r in rows]
