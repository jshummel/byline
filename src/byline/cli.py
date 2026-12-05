"""byline CLI (SPEC §9.1). Grows phase by phase; see docs/PLAN.md."""

import typer

from byline.common.config import Settings

app = typer.Typer(help="Byline — authorial cognition & writing system.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Byline — authorial cognition & writing system."""


@app.command()
def config() -> None:
    """Show resolved settings (no secrets are stored here)."""
    s = Settings()
    typer.echo(f"llama_base_url: {s.llama_base_url}")
    typer.echo(f"llama_model:    {s.llama_model or '(unset)'}")
    typer.echo(f"embed_base_url: {s.embed_base_url}")
    typer.echo(f"embed_model:    {s.embed_model or '(unset)'}")
    typer.echo(f"embed_dim:      {s.embed_dim}")
    typer.echo(f"corpus_dir:     {s.corpus_dir}")
    typer.echo(f"configured:     {s.is_configured}")


if __name__ == "__main__":
    app()
