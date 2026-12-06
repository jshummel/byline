"""Smoke tests for the scaffold: config loads, CLI runs, corpus is found."""

from pathlib import Path

from typer.testing import CliRunner

from byline.cli import app
from byline.common.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS = REPO_ROOT / "corpus" / "arts-and-culture-feature-pairs"


def test_settings_defaults(monkeypatch):
    # Ignore any developer .env so defaults are deterministic.
    monkeypatch.chdir(REPO_ROOT)
    s = Settings(_env_file=None)
    assert s.llama_base_url == "http://127.0.0.1:8080/v1"
    assert s.embed_dim == 768
    assert not s.is_configured  # no models named without .env


def test_cli_help_exits_zero():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "authorial cognition" in result.output


def test_corpus_present_and_readonly_contract():
    # Phase 0 depends on the corpus; fail loudly if it moved.
    assert CORPUS.is_dir(), f"corpus missing at {CORPUS}"
    files = sorted(CORPUS.glob("*.txt"))
    # 57 pairs (114 files) since 2026-12-06: pair 60 removed as mispaired bad data
    # (Circle Theatre notes vs Latinx-theater article), user-approved.
    assert len(files) == 114, f"expected 114 corpus files, found {len(files)}"
