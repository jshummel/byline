"""Phase 0 step 3 — persistence for segmented spans (SPEC §11, §9.6 SQLite).

Outputs are derived artifacts under ``data/derived/``: regenerate, never
hand-edit (CONVENTIONS). ``byline.db`` is rewritten wholesale on each run so
the DB always matches the corpus; schema changes need a note in DECISIONS.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from byline.segment.segments import Span

_SCHEMA = """
CREATE TABLE spans (
    pair_id        TEXT NOT NULL,
    span_id        TEXT NOT NULL,
    side           TEXT NOT NULL,
    source_file    TEXT NOT NULL,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    source_section TEXT NOT NULL,
    text           TEXT NOT NULL,
    flags          TEXT NOT NULL,  -- JSON list of audit flags
    PRIMARY KEY (pair_id, span_id)
);
CREATE INDEX idx_spans_pair ON spans (pair_id, side);
"""


def write_jsonl(spans: list[Span], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in spans:
            f.write(json.dumps(s.__dict__, ensure_ascii=False) + "\n")
    return len(spans)


def write_sqlite(spans: list[Span], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    try:
        con.execute("DROP TABLE IF EXISTS spans")
        con.executescript(_SCHEMA)
        con.executemany(
            "INSERT INTO spans VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    s.pair_id,
                    s.span_id,
                    s.side,
                    s.source_file,
                    s.start_line,
                    s.end_line,
                    s.source_section,
                    s.text,
                    json.dumps(s.flags, ensure_ascii=False),
                )
                for s in spans
            ],
        )
        con.commit()
    finally:
        con.close()
    return len(spans)


def query_span(db_path: Path, pair_id: str, span_id: str) -> sqlite3.Row | None:
    """Look up one span (sanity checks / downstream retrieval smoke tests)."""
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        return con.execute(
            "SELECT * FROM spans WHERE pair_id = ? AND span_id = ?", (pair_id, span_id)
        ).fetchone()
    finally:
        con.close()
