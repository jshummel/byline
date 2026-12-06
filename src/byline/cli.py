"""byline CLI (SPEC §9.1). Grows phase by phase; see docs/PLAN.md."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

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


@app.command("llm-ping")
def llm_ping() -> None:
    """Phase 2: verify the configured llama-server answers a chat completion."""
    import time

    from byline.common.llm import LLMConfigError, get_client

    s = Settings()
    try:
        client = get_client(s)
    except LLMConfigError as e:
        raise typer.BadParameter(str(e)) from e
    t0 = time.time()
    resp = client.chat.completions.create(
        model=s.llama_model,
        messages=[{"role": "user", "content": "Reply with exactly: PONG"}],
        max_tokens=512,
        extra_body={"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}},
    )
    content = (resp.choices[0].message.content or "").strip()
    typer.echo(f"server: {s.llama_base_url}")
    typer.echo(f"model:  {s.llama_model}")
    typer.echo(f"reply:  {content!r} in {time.time() - t0:.1f}s")


@app.command("embed-ping")
def embed_ping() -> None:
    """Phase 4: verify the embedding llama-server (port 8081) answers /v1/embeddings."""
    import time

    from byline.common.embed import EmbedConfigError, embed_texts, get_embed_client

    s = Settings()
    try:
        client = get_embed_client(s)
    except EmbedConfigError as e:
        raise typer.BadParameter(str(e)) from e
    t0 = time.time()
    vectors = embed_texts(client, s.embed_model, ["Byline embedding ping"])
    typer.echo(f"server: {s.embed_base_url}")
    typer.echo(f"model:  {s.embed_model}")
    typer.echo(f"dim:    {len(vectors[0])} in {time.time() - t0:.1f}s")


@app.command("extract-chain")
def extract_chain_cmd(
    pair: Annotated[
        str | None, typer.Option("--pair", help="Pair id to extract (e.g. 01).")
    ] = None,
    segments: Annotated[Path, typer.Option(help="segments.jsonl.")] = Path(
        "data/derived/segments.jsonl"
    ),
    alignments: Annotated[
        Path, typer.Option(help="alignments.jsonl (from `byline align`).")
    ] = Path("data/derived/alignments.jsonl"),
    manifest: Annotated[Path, typer.Option(help="manifest.jsonl.")] = Path(
        "data/derived/manifest.jsonl"
    ),
    taxonomy: Annotated[Path, typer.Option(help="Taxonomy config.")] = Path(
        "configs/editorial_taxonomy.json"
    ),
    out: Annotated[Path, typer.Option(help="Thought-chains JSONL (upsert per pair).")] = Path(
        "data/derived/thought_chains.jsonl"
    ),
    thinking: Annotated[
        bool, typer.Option("--thinking", help="Keep model thinking on (default: off).")
    ] = False,
    max_tokens: Annotated[int, typer.Option(help="Completion token budget.")] = 8192,
    few_shot: Annotated[
        bool,
        typer.Option(
            "--few-shot/--no-few-shot",
            help="Include the pair-01 gold chain as exemplar (never for pair 01 itself).",
        ),
    ] = True,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Build the prompt; print stats; call nothing.")
    ] = False,
    show_prompt: Annotated[
        bool, typer.Option("--show-prompt", help="Print the full prompt (with dry-run).")
    ] = False,
    all_pairs: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Extract every non-holdout pair in the manifest (Phase 2 step 6; resumable).",
        ),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="With --all: re-extract pairs already in the output file."),
    ] = False,
    failures: Annotated[
        Path,
        typer.Option(help="With --all: JSONL of per-pair failures (never silently dropped)."),
    ] = Path("data/derived/extraction_failures.jsonl"),
) -> None:
    """Phase 2: extract thought chain(s) via the LLM (docs/PLAN.md step 5+6)."""
    from byline.editorial.extract import (
        ExtractionError,
        HoldoutPairError,
        build_prompt,
        extract_chain,
        load_pair_alignments,
        load_spans,
        run_corpus_extract,
        upsert_chain,
    )

    if all_pairs and pair is not None:
        raise typer.BadParameter("use either --pair or --all, not both")
    if pair is None and not all_pairs:
        raise typer.BadParameter("pass --pair <id> or --all")

    if all_pairs:
        if dry_run:
            from byline.editorial.extract import (
                load_done_pairs,
                load_holdout_pairs,
                load_manifest_pair_ids,
            )

            ids = load_manifest_pair_ids(manifest)
            holdout = load_holdout_pairs(Path("configs/holdout.json"))
            done = load_done_pairs(out)
            pending = [p for p in ids if p not in holdout and p not in done]
            typer.echo(
                f"--all dry-run: {len(ids)} pairs in manifest, {len(holdout)} holdout, "
                f"{len(done)} done, {len(pending)} pending: {pending}"
            )
            return
        summary = run_corpus_extract(
            segments=segments,
            alignments_path=alignments,
            manifest_path=manifest,
            taxonomy_path=taxonomy,
            out_path=out,
            failures_path=failures,
            thinking=thinking,
            max_tokens=max_tokens,
            few_shot=few_shot,
            force=force,
            progress=lambda line: typer.echo(line),
        )
        typer.echo(
            f"extracted={summary['n_extracted']} "
            f"skipped_done={len(summary['skipped_done'])} "
            f"skipped_holdout={len(summary['skipped_holdout'])} "
            f"failures={len(summary['failures'])}"
        )
        typer.echo(f"operations: {summary['operations']}")
        typer.echo(f"evidence tiers: {summary['evidence_tiers']}")
        typer.echo(
            f"observation/interpretation tiers: {summary['observation_interpretation_tiers']}"
        )
        typer.echo(f"latency_s: {summary['latency_s']}")
        typer.echo(f"repair rounds: {summary['repair_attempts']}")
        typer.echo(f"zero-alignment pairs: {summary['zero_alignment_pairs']}")
        if summary["failures"]:
            typer.echo(f"failures written -> {failures}", err=True)
            raise typer.Exit(code=1)
        return

    if dry_run:
        prompt = build_prompt(
            pair=pair,
            spans=load_spans(segments, pair),
            alignments=load_pair_alignments(alignments, pair),
            taxonomy_path=taxonomy,
            gold_exemplar_path=(
                None
                if pair == "01" or not few_shot
                else Path("experiments/pair01-hand-experiment/thought_chain_001.json")
            ),
        )
        if show_prompt:
            typer.echo(prompt)
        else:
            typer.echo(f"prompt for pair {pair}: {len(prompt)} chars")
        return

    try:
        chain, meta = extract_chain(
            pair,
            segments=segments,
            alignments_path=alignments,
            manifest_path=manifest,
            taxonomy_path=taxonomy,
            thinking=thinking,
            max_tokens=max_tokens,
            few_shot=few_shot,
        )
    except HoldoutPairError as e:
        raise typer.BadParameter(str(e)) from e
    except ExtractionError as e:
        typer.echo(f"FAILED: {e}", err=True)
        raise typer.Exit(code=1) from e

    n = upsert_chain(chain, out)
    typer.echo(f"pair {pair}: operation={chain.operation} theme={chain.central_theme!r}")
    typer.echo(
        f"evidence={meta['n_evidence']} alignments={meta['n_alignments_in_chain']} "
        f"latency={meta['latency_s']}s thinking={meta['thinking']} "
        f"few_shot={meta['few_shot']} repair={meta['repair_attempts']}"
    )
    typer.echo(f"upserted -> {out} ({n} chains)")


@app.command("calibration-sheet")
def calibration_sheet_cmd(
    chains: Annotated[
        Path, typer.Option(help="Thought-chains JSONL (from `byline extract-chain --all`).")
    ] = Path("data/derived/thought_chains.jsonl"),
    manifest: Annotated[Path, typer.Option(help="manifest.jsonl (for pair labels).")] = Path(
        "data/derived/manifest.jsonl"
    ),
    segments: Annotated[
        Path, typer.Option(help="segments.jsonl (for article titles in headers).")
    ] = Path("data/derived/segments.jsonl"),
    out: Annotated[Path, typer.Option(help="Markdown review sheet.")] = Path(
        "outputs/review-phase2-calibration.md"
    ),
    target: Annotated[
        int, typer.Option("--target", help="Number of stratified pairs to include.")
    ] = 10,
    score: Annotated[
        Path | None,
        typer.Option(
            "--score",
            help="Score a filled-in sheet instead of generating one.",
        ),
    ] = None,
) -> None:
    """Phase 2: generate (or score) the human calibration sheet (docs/PLAN.md step 7)."""
    from byline.editorial.calibration import (
        load_chains,
        load_manifest_rows,
        render_sheet,
        score_sheet,
        select_calibration_pairs,
        stratum_rationale,
    )
    from byline.style.lexical import load_titles

    if score is not None:
        if not score.exists():
            raise typer.BadParameter(f"no such sheet: {score}")
        result = score_sheet(score)
        typer.echo(
            f"verdicts: {result['n_verdicts']}  counts: {result['counts']}  "
            f"unanswered: {result['unanswered']}"
        )
        if result["agreement"] is None:
            typer.echo("agreement: (no verdicts yet — check boxes in the sheet first)")
        else:
            typer.echo(f"agreement: {result['agreement']:.0%}")
        for category, counts in result["by_category"].items():
            typer.echo(f"  {category}: {counts}")
        for gap in result["gaps"]:
            typer.echo(f"GAP: {gap}", err=True)
        if result["gaps"]:
            raise typer.Exit(code=1)
        return

    chains = load_chains(chains)
    if not chains:
        raise typer.BadParameter(f"no chains in {chains!s} — run `byline extract-chain --all`")
    pair_ids = select_calibration_pairs(chains, target=target)
    manifest_rows = load_manifest_rows(manifest)
    rationale = stratum_rationale(chains, pair_ids)
    titles = load_titles(segments) if segments.exists() else {}
    text = render_sheet(chains, pair_ids, manifest_rows, rationale, titles)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    typer.echo(f"selected pairs: {', '.join(pair_ids)}")
    n_elements = sum(1 for line in text.splitlines() if line.startswith("- `") and "agree" in line)
    typer.echo(f"scored elements: {n_elements}")
    typer.echo(f"wrote {out} — check exactly one box per element, then:")
    typer.echo(f"  uv run byline calibration-sheet --score {out}")


@app.command()
def align(
    segments: Annotated[Path, typer.Option(help="segments.jsonl (from `byline segment`).")] = Path(
        "data/derived/segments.jsonl"
    ),
    out: Annotated[Path, typer.Option(help="Output alignments JSONL.")] = Path(
        "data/derived/alignments.jsonl"
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Align in memory; print summary; write nothing.")
    ] = False,
) -> None:
    """Phase 2: string-align interview field notes to article passages (docs/PLAN.md step 3)."""
    from collections import Counter

    from byline.align.string_align import align_corpus, write_alignments

    alignments = align_corpus(segments)
    counts: Counter = Counter()
    per_pair: Counter = Counter()
    for pid, al in alignments.items():
        for a in al:
            counts[a.match] += 1
            per_pair[pid] += 1
        counts["pairs_with_none"] += 0 if al else 1
    typer.echo(", ".join(f"{k}: {v}" for k, v in sorted(counts.items()) if k != "pairs_with_none"))
    typer.echo(f"pairs: {len(alignments)}, pairs with no alignment: {counts['pairs_with_none']}")
    if dry_run:
        return
    n = write_alignments(alignments, out)
    typer.echo(f"wrote {n} alignments -> {out}")


@app.command()
def manifest(
    corpus: Annotated[
        Path | None, typer.Option(help="Corpus dir (default: settings.corpus_dir).")
    ] = None,
    out: Annotated[Path, typer.Option(help="Output JSONL path.")] = Path(
        "data/derived/manifest.jsonl"
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Audit summary only; write nothing.")
    ] = False,
) -> None:
    """Phase 0: audit the corpus and build data/derived/manifest.jsonl (SPEC §11)."""
    from byline.ingest.manifest import build_manifest, summarize

    corpus_dir = corpus or Settings().corpus_dir
    rows = build_manifest(corpus_dir)
    typer.echo(summarize(rows))
    if dry_run:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    typer.echo(f"wrote {len(rows)} rows -> {out}")


@app.command("style-profile")
def style_profile(
    parse_dir: Annotated[Path, typer.Option(help="Parse JSONL dir (from `byline parse`).")] = Path(
        "data/derived/parse"
    ),
    segments: Annotated[Path, typer.Option(help="segments.jsonl (for title spans).")] = Path(
        "data/derived/segments.jsonl"
    ),
    out: Annotated[Path, typer.Option(help="Profile output dir.")] = Path("data/derived/style"),
    pair: Annotated[
        list[str], typer.Option("--pair", help="Pair id(s) to profile; default: all.")
    ] = None,
    layer: Annotated[
        str,
        typer.Option("--layer", help="Which layer(s): lexical | syntactic | all."),
    ] = "all",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Compute profiles; write nothing.")
    ] = False,
) -> None:
    """Phase 1: Layer 1+2 style profiles (SPEC §11, docs/PLAN.md steps 3–5)."""
    import json as _json

    from byline.style.lexical import build_lexical_profile, load_titles
    from byline.style.store import write_profile

    if layer not in {"lexical", "syntactic", "all"}:
        raise typer.BadParameter("--layer must be lexical, syntactic, or all")

    wanted = set(pair) if pair else None
    titles = load_titles(segments)
    written = 0
    for jsonl in sorted(parse_dir.glob("*.jsonl")):
        stem = jsonl.stem  # NN-side-...
        parts = stem.split("-", 2)
        if len(parts) < 2 or not parts[0].isdigit():
            raise typer.BadParameter(f"unexpected parse filename: {jsonl.name}")
        pair_id, side = parts[0], parts[1]
        if wanted and pair_id not in wanted:
            continue
        records = [_json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
        kwargs = dict(
            pair_id=pair_id,
            side=side,
            source=stem + ".txt",
        )
        profiles = []
        if layer in {"lexical", "all"}:
            profiles.append(
                build_lexical_profile(
                    records, title=titles.get(pair_id) if side == "article" else None, **kwargs
                )
            )
        if layer in {"syntactic", "all"}:
            from byline.style.syntactic import build_syntactic_profile

            profiles.append(build_syntactic_profile(records, **kwargs))
        for profile in profiles:
            if not dry_run:
                path = write_profile(profile, out)
                typer.echo(f"wrote {path}")
            written += 1
    typer.echo(f"style-profile ({layer}): {written} profiles{' (dry-run)' if dry_run else ''}")


@app.command("build-vectors")
def build_vectors(
    style: Annotated[
        Path, typer.Option(help="Style profile dir (from `byline style-profile`).")
    ] = Path("data/derived/style"),
    out: Annotated[
        Path, typer.Option(help="Vector output dir (one .npy + .json per channel).")
    ] = Path("data/indices"),
    dim: Annotated[int, typer.Option(help="Hash-bucket width per channel.")] = 1024,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Compute matrices; write nothing.")
    ] = False,
) -> None:
    """Phase 1: deterministic structural vectors (SPEC §9.3, docs/PLAN.md step 6)."""
    from byline.style.vectors import build_all, load_profiles

    if dry_run:
        from byline.style.vectors import CHANNELS, build_matrix

        profiles = load_profiles(style)
        if not profiles:
            raise typer.BadParameter(f"no profiles in {style}")
        for channel, (layer, feature_fn) in CHANNELS.items():
            m = build_matrix(profiles, layer, feature_fn, dim)
            typer.echo(f"dry-run {channel}: {m.shape} (nothing written)")
        return
    result = build_all(style, out, dim)
    for channel, info in result.items():
        typer.echo(f"{channel}: {info['n_rows']} rows x {info['dim']} dims -> {info['npy']}")
    typer.echo(f"built {len(result)} vector stores -> {out}")


@app.command()
def parse(
    raw: Annotated[Path, typer.Option(help="Normalized-copy dir (input).")] = Path("data/raw"),
    out: Annotated[Path, typer.Option(help="Parse-output dir (one JSONL per doc).")] = Path(
        "data/derived/parse"
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Parse the first doc only; write nothing.")
    ] = False,
) -> None:
    """Phase 1: spaCy-parse data/raw/ into per-doc sentence JSONL (SPEC §11)."""
    from byline.parse.spacy_parse import parse_corpus, summarize

    if dry_run:
        from byline.parse.spacy_parse import load_model, parse_document

        first = next(iter(sorted(raw.glob("*.txt"))), None)
        if first is None:
            raise typer.BadParameter(f"no .txt files in {raw}")
        recs = parse_document(first.read_text(encoding="utf-8"), load_model())
        typer.echo(
            f"dry-run {first.name}: {len(recs)} sentences, "
            f"{sum(len(r['tokens']) for r in recs)} tokens (nothing written)"
        )
        return
    summaries = parse_corpus(raw, out)
    typer.echo(summarize(summaries))
    typer.echo(f"wrote {len(summaries)} JSONL files -> {out}")


@app.command()
def normalize(
    corpus: Annotated[
        Path | None, typer.Option(help="Corpus dir (default: settings.corpus_dir).")
    ] = None,
    out: Annotated[Path, typer.Option(help="Normalized-copy dir.")] = Path("data/raw"),
    manifest_out: Annotated[
        Path, typer.Option(help="Manifest JSONL (source → normalized paths).")
    ] = Path("data/derived/normalize_manifest.jsonl"),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Report BOM/CRLF counts; write nothing.")
    ] = False,
) -> None:
    """Phase 1: normalize corpus into data/raw/ (BOM stripped, LF endings)."""
    from byline.ingest.normalize import manifest_rows, summarize, write_normalized

    corpus_dir = corpus or Settings().corpus_dir
    if dry_run:
        from byline.ingest.normalize import normalize_corpus

        typer.echo(summarize(normalize_corpus(corpus_dir, out)))
        return
    rows, n = write_normalized(corpus_dir, out)
    typer.echo(summarize(rows))
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", encoding="utf-8") as f:
        for r in manifest_rows(rows):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    typer.echo(f"wrote {n} files -> {out}")
    typer.echo(f"wrote manifest -> {manifest_out}")


@app.command()
def segment(
    corpus: Annotated[
        Path | None, typer.Option(help="Corpus dir (default: settings.corpus_dir).")
    ] = None,
    jsonl_out: Annotated[Path, typer.Option(help="Output JSONL path.")] = Path(
        "data/derived/segments.jsonl"
    ),
    db_out: Annotated[Path, typer.Option(help="Output SQLite path.")] = Path(
        "data/derived/byline.db"
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print per-format stats; write nothing.")
    ] = False,
) -> None:
    """Phase 0: segment interviews/articles into stable span IDs (SPEC §11)."""
    from byline.segment.segments import build_segments, summarize
    from byline.segment.store import write_jsonl, write_sqlite

    corpus_dir = corpus or Settings().corpus_dir
    spans = build_segments(corpus_dir)
    typer.echo(summarize(spans))
    if dry_run:
        return
    n = write_jsonl(spans, jsonl_out)
    typer.echo(f"wrote {n} spans -> {jsonl_out}")
    n = write_sqlite(spans, db_out)
    typer.echo(f"wrote {n} spans -> {db_out}")


@app.command("narrative")
def narrative_cmd(
    pair: Annotated[
        str | None, typer.Option("--pair", help="Pair id to analyze (e.g. 01).")
    ] = None,
    segments: Annotated[Path, typer.Option(help="segments.jsonl.")] = Path(
        "data/derived/segments.jsonl"
    ),
    parse_dir: Annotated[Path, typer.Option(help="Parse JSONL dir (data/derived/parse).")] = Path(
        "data/derived/parse"
    ),
    manifest: Annotated[Path, typer.Option(help="manifest.jsonl.")] = Path(
        "data/derived/manifest.jsonl"
    ),
    templates: Annotated[Path, typer.Option(help="Template config.")] = Path(
        "configs/narrative_templates.json"
    ),
    out: Annotated[Path, typer.Option(help="Narrative records JSONL (upsert per pair).")] = Path(
        "data/derived/narrative/narrative.jsonl"
    ),
    thinking: Annotated[
        bool, typer.Option("--thinking", help="Keep model thinking on (default: off).")
    ] = False,
    max_tokens: Annotated[int, typer.Option(help="Completion token budget.")] = 4096,
    all_: Annotated[
        bool, typer.Option("--all", help="Run every non-holdout pair (resumable).")
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="With --all: re-analyze pairs already done.")
    ] = False,
    failures: Annotated[Path, typer.Option(help="Failures JSONL (written by --all runs).")] = Path(
        "data/derived/narrative_failures.jsonl"
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Build the prompt; print stats; call nothing.")
    ] = False,
    show_prompt: Annotated[
        bool, typer.Option("--show-prompt", help="Print the full prompt (with dry-run).")
    ] = False,
) -> None:
    """Phase 3: per-article narrative record via the LLM (docs/PLAN.md step 4+)."""
    from byline.editorial.extract import HoldoutPairError
    from byline.narrative.analyze import (
        NarrativeAnalysisError,
        analyze_narrative,
        build_prompt,
        load_paragraph_span_rows,
        run_corpus_narrative,
        upsert_record,
    )
    from byline.narrative.metrics import compute_metrics
    from byline.narrative.schema import load_template_names

    if all_:
        if pair is not None:
            raise typer.BadParameter("--all and --pair are mutually exclusive")
        if dry_run:
            from byline.editorial.extract import load_holdout_pairs, load_manifest_pair_ids
            from byline.narrative.analyze import load_done_pairs as load_done_narrative

            ids = load_manifest_pair_ids(manifest)
            holdout = load_holdout_pairs(Path("configs/holdout.json"))
            done = load_done_narrative(out)
            pending = [p for p in ids if p not in holdout and p not in done]
            typer.echo(
                f"manifest={len(ids)} holdout={len(holdout & set(ids))} "
                f"done={len(done & set(ids))} pending={len(pending)}"
            )
            return
        summary = run_corpus_narrative(
            segments=segments,
            parse_dir=parse_dir,
            manifest_path=manifest,
            templates_path=templates,
            out_path=out,
            failures_path=failures,
            thinking=thinking,
            max_tokens=max_tokens,
            force=force,
            progress=lambda line: typer.echo(line),
        )
        typer.echo(
            f"analyzed={summary['n_analyzed']} skipped_done={len(summary['skipped_done'])} "
            f"skipped_holdout={len(summary['skipped_holdout'])} "
            f"failures={len(summary['failures'])}"
        )
        typer.echo(f"templates: {summary['templates']}")
        typer.echo(f"resolutions: {summary['resolutions']}")
        typer.echo(
            f"latency_s: {summary['latency_s']} repair_attempts={summary['repair_attempts']}"
        )
        if summary["failures"]:
            typer.echo(f"see {failures}", err=True)
            raise typer.Exit(code=1)
        return

    if pair is None:
        raise typer.BadParameter("pass --pair <id> or --all")

    if dry_run:
        computed = compute_metrics(pair, segments_path=segments, parse_dir=parse_dir)
        prompt = build_prompt(
            computed=computed,
            paragraph_rows=load_paragraph_span_rows(segments, pair),
            valid_templates=load_template_names(templates),
            article_name=pair,
        )
        if show_prompt:
            typer.echo(prompt)
        else:
            typer.echo(f"prompt for pair {pair}: {len(prompt)} chars")
        return

    try:
        record, meta = analyze_narrative(
            pair,
            segments=segments,
            parse_dir=parse_dir,
            manifest_path=manifest,
            templates_path=templates,
            thinking=thinking,
            max_tokens=max_tokens,
        )
    except HoldoutPairError as e:
        raise typer.BadParameter(str(e)) from e
    except NarrativeAnalysisError as e:
        typer.echo(f"FAILED: {e}", err=True)
        raise typer.Exit(code=1) from e

    n = upsert_record(record, out)
    typer.echo(
        f"pair {pair}: template={record.template.name!r} resolution={record.resolution} "
        f"paragraphs={meta['n_paragraphs']} latency={meta['latency_s']}s "
        f"thinking={meta['thinking']} repair={meta['repair_attempts']}"
    )
    typer.echo(f"upserted -> {out} ({n} records)")


@app.command("embed")
def embed_cmd(
    segments: Annotated[Path, typer.Option(help="Segments JSONL (from `byline segment`).")] = Path(
        "data/derived/segments.jsonl"
    ),
    out: Annotated[
        Path, typer.Option(help="Vector output dir (semantic_embeddings.npy + .json).")
    ] = Path("data/indices"),
    cache: Annotated[
        Path, typer.Option(help="Per-span embedding cache dir (disk-cached, re-runs are no-ops).")
    ] = Path("data/indices/embed_cache"),
    side: Annotated[
        str, typer.Option("--side", help="Which side's paragraphs to embed: article|interview|all.")
    ] = "all",
    batch_size: Annotated[int, typer.Option(help="Texts per /v1/embeddings request.")] = 16,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Count cache misses; no server calls, nothing written."),
    ] = False,
) -> None:
    """Phase 4: semantic channel — paragraph embeddings → 114 side vectors (SPEC §6.2)."""
    from byline.store.vectors import (
        SIDES,
        SemanticCoverageError,
        build_semantic,
        collect_vectors,
        load_side_paragraphs,
    )

    if side not in (*SIDES, "all"):
        raise typer.BadParameter(f"--side must be one of {', '.join([*SIDES, 'all'])}")
    if not segments.exists():
        raise typer.BadParameter(f"no such file: {segments} — run `byline segment` first")

    spans = load_side_paragraphs(segments)
    n_pairs = len({s["pair_id"] for s in spans})
    typer.echo(f"paragraphs: {len(spans)} first-class spans across {n_pairs} pairs")

    if dry_run:
        _, missing = collect_vectors(spans, cache)
        by_side: dict[str, int] = {}
        for s in missing:
            by_side[s["side"]] = by_side.get(s["side"], 0) + 1
        detail = ", ".join(f"{k}: {v}" for k, v in sorted(by_side.items())) or "none"
        typer.echo(f"dry-run: {len(missing)} paragraphs uncached ({detail}) — nothing written")
        return

    from byline.common.config import Settings
    from byline.common.embed import EmbedConfigError, get_embed_client

    s = Settings()
    try:
        client = get_embed_client(s)
    except EmbedConfigError as e:
        raise typer.BadParameter(str(e)) from e

    only_sides = None if side == "all" else (side,)
    try:
        info = build_semantic(
            segments,
            out,
            cache_dir=cache,
            client=client,
            model=s.embed_model,
            only_sides=only_sides,
            batch_size=batch_size,
            on_progress=lambda n: typer.echo(f"embedding {n} paragraphs via {s.embed_base_url}"),
        )
    except SemanticCoverageError as e:
        raise typer.BadParameter(str(e)) from e

    typer.echo(
        f"{info['n_rows']} rows x {info['dim']} dims ({info['n_paragraphs']} paragraphs) "
        f"-> {info['npy']} + {info['json']}"
    )

    # Row-order cross-check against the Phase 1 sidecar (same pairs, same order).
    pos_sidecar = out / "pos_ngrams.json"
    if pos_sidecar.exists():
        pos_rows = json.loads(pos_sidecar.read_text(encoding="utf-8"))["rows"]
        semantic_rows = json.loads(Path(info["json"]).read_text(encoding="utf-8"))["rows"]
        sem_order = [(r["pair_id"], r["side"]) for r in semantic_rows]
        pos_order = [(r["pair_id"], r["side"]) for r in pos_rows]
        if sem_order == pos_order:
            typer.echo(f"row order matches pos_ngrams sidecar ({len(pos_order)} rows)")
        else:
            typer.echo(
                f"WARNING: row order/pairs differ from pos_ngrams sidecar ({len(pos_order)} rows)"
            )


@app.command()
def channels(
    chains: Annotated[
        Path, typer.Option(help="Thought chains JSONL (from `byline extract-chain --all`).")
    ] = Path("data/derived/thought_chains.jsonl"),
    records: Annotated[
        Path, typer.Option(help="Narrative records JSONL (from `byline narrative --all`).")
    ] = Path("data/derived/narrative/narrative.jsonl"),
    out: Annotated[
        Path, typer.Option(help="Vector output dir (one .npy + .json per channel).")
    ] = Path("data/indices"),
    dim: Annotated[int, typer.Option(help="Hash-bucket width per channel.")] = 1024,
    channel: Annotated[
        str, typer.Option("--channel", help="Which channel: cognitive|narrative|all.")
    ] = "all",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Build matrices in memory; write nothing.")
    ] = False,
) -> None:
    """Phase 4: cognitive + narrative channel vectors (SPEC §9.3 model-free, PLAN step 3)."""
    from byline.retrieval.channels import (
        COGNITIVE_CHANNEL,
        NARRATIVE_CHANNEL,
        build_cognitive,
        build_narrative,
    )

    if channel not in {"cognitive", "narrative", "all"}:
        raise typer.BadParameter("--channel must be cognitive|narrative|all")

    if dry_run:
        if channel in {"cognitive", "all"}:
            c = build_cognitive(chains, out, dim, holdout_path=None)  # type: ignore[arg-type]
            typer.echo(f"dry-run {c['channel']}: {c['n_rows']} x {c['dim']} (nothing written)")
        if channel in {"narrative", "all"}:
            n = build_narrative(records, out, dim, holdout_path=None)  # type: ignore[arg-type]
            typer.echo(f"dry-run {n['channel']}: {n['n_rows']} x {n['dim']} (nothing written)")
        return

    results = {}
    if channel in {"cognitive", "all"}:
        results[COGNITIVE_CHANNEL] = build_cognitive(chains, out, dim)
    if channel in {"narrative", "all"}:
        results[NARRATIVE_CHANNEL] = build_narrative(records, out, dim)
    if channel == "all" and len(results) == 2:
        pair_ids_c = results[COGNITIVE_CHANNEL]["pair_ids"]
        pair_ids_n = results[NARRATIVE_CHANNEL]["pair_ids"]
        if pair_ids_c != pair_ids_n:
            raise typer.BadParameter("cognitive/narrative pair sets differ — aborting")
    for name, info in results.items():
        typer.echo(f"{name}: {info['n_rows']} rows x {info['dim']} dims -> {info['npy']}")


@app.command()
def retrieve(
    query: Annotated[str, typer.Argument(help="Free-text query.")],
    channels: Annotated[
        str,
        typer.Option(
            "--channels",
            help="Comma-separated text-queryable channels: semantic,lexical,syntactic.",
        ),
    ] = "semantic,lexical,syntactic",
    weights_path: Annotated[
        Path, typer.Option("--weights", help="Retrieval weights config.")
    ] = Path("configs/retrieval_weights.json"),
    profile: Annotated[str, typer.Option("--profile", help="Weights profile name.")] = "default",
    top_k: Annotated[int, typer.Option("--top-k", help="How many results to show.")] = 5,
    include_holdout: Annotated[
        bool, typer.Option("--include-holdout", help="Include holdout pairs (audits only).")
    ] = False,
    indices: Annotated[Path, typer.Option("--indices", help="Index directory.")] = Path(
        "data/indices"
    ),
    holdout: Annotated[Path, typer.Option("--holdout", help="Holdout config.")] = Path(
        "configs/holdout.json"
    ),
) -> None:
    """Phase 4: hybrid text retrieval across channels (SPEC §6.1, PLAN step 5)."""
    import numpy as np

    from byline.retrieval.hybrid import (
        QueryFeatureError,
        WeightsConfigError,
        hybrid_rank,
        lexical_query_vector,
        load_weights,
        syntactic_query_vector,
    )
    from byline.retrieval.store import (
        ALL_CHANNELS,
        ChannelCorruptError,
        ChannelMissingError,
        RetrievalStore,
    )

    if top_k < 1:
        raise typer.BadParameter("--top-k must be >= 1")
    wanted = [c.strip() for c in channels.split(",") if c.strip()]
    if not wanted:
        raise typer.BadParameter("--channels is empty")
    unknown = [c for c in wanted if c not in ALL_CHANNELS]
    if unknown:
        raise typer.BadParameter(
            f"unknown channel(s): {unknown} — valid: {', '.join(ALL_CHANNELS)}"
        )
    pair_channels = [c for c in wanted if c in ("cognitive", "narrative")]
    if pair_channels:
        raise typer.BadParameter(
            f"{pair_channels} channels are categorical label bags — text queries are not "
            "supported; query them with vectors via RetrievalStore.search (code/demos)"
        )

    try:
        weights = load_weights(weights_path, profile)
    except WeightsConfigError as e:
        raise typer.BadParameter(str(e)) from e
    try:
        store = RetrievalStore(indices, holdout_path=holdout, include_holdout=include_holdout)
    except ChannelMissingError as e:
        raise typer.BadParameter(str(e)) from e
    if include_holdout:
        typer.echo("WARNING: --include-holdout — holdout pairs are in the candidate set", err=True)

    query_vectors: dict[str, np.ndarray] = {}
    for c in wanted:
        try:
            if c == "semantic":
                from byline.common.config import Settings
                from byline.common.embed import (
                    EmbedConfigError,
                    EmbedServerError,
                    embed_texts,
                    get_embed_client,
                )

                s = Settings()
                try:
                    client = get_embed_client(s)
                    vectors = embed_texts(client, s.embed_model, [query])
                except EmbedConfigError as e:
                    raise typer.BadParameter(str(e)) from e
                except EmbedServerError as e:
                    typer.echo(f"error: {e}", err=True)
                    raise typer.Exit(code=1) from e
                query_vectors[c] = np.asarray(vectors[0], dtype=np.float32)
            elif c == "lexical":
                query_vectors[c] = lexical_query_vector(query)
            else:  # syntactic
                query_vectors[c] = syntactic_query_vector(query)
        except QueryFeatureError as e:
            raise typer.BadParameter(f"channel {c!r}: {e}") from e

    try:
        hits = hybrid_rank(store, query_vectors, weights, k=top_k)
    except ChannelCorruptError as e:
        raise typer.BadParameter(str(e)) from e
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=1) from e

    active_weights = " ".join(f"{c}={weights.weights[c]:g}" for c in wanted if c in weights.weights)
    typer.echo(f"channels: {' '.join(wanted)}  weights: {active_weights}  (profile {profile!r})")
    if not hits:
        typer.echo("no candidates")
        return
    for rank, h in enumerate(hits, 1):
        per = " ".join(f"{c}={s:.3f}" for c, s in h.per_channel.items())
        typer.echo(f"{rank:2d}. pair {h.pair_id} {(h.side or '-'):9s} score={h.score:.3f}  {per}")


@app.command("retrieval-demo")
def retrieval_demo_cmd(
    source: Annotated[
        str, typer.Option("--source", help="Source pair id whose article queries the store.")
    ] = "01",
    query_side: Annotated[
        str, typer.Option("--side", help="Which side of the source pair is the query.")
    ] = "article",
    indices: Annotated[Path, typer.Option(help="Index directory.")] = Path("data/indices"),
    holdout: Annotated[Path, typer.Option(help="Holdout config.")] = Path("configs/holdout.json"),
    weights_path: Annotated[
        Path, typer.Option("--weights", help="Retrieval weights config.")
    ] = Path("configs/retrieval_weights.json"),
    profile: Annotated[str, typer.Option("--profile", help="Weights profile name.")] = "default",
    top_k: Annotated[int, typer.Option("--top-k", help="Per-channel top-k.")] = 3,
    hybrid_k: Annotated[int, typer.Option("--hybrid-k", help="Hybrid ranking depth.")] = 5,
    chains: Annotated[Path, typer.Option(help="Thought chains JSONL (move labels).")] = Path(
        "data/derived/thought_chains.jsonl"
    ),
    records: Annotated[Path, typer.Option(help="Narrative records JSONL (move labels).")] = Path(
        "data/derived/narrative/narrative.jsonl"
    ),
    segments: Annotated[Path, typer.Option(help="segments.jsonl (article titles).")] = Path(
        "data/derived/segments.jsonl"
    ),
    out: Annotated[Path, typer.Option(help="Markdown report output.")] = Path(
        "outputs/retrieval-demo.md"
    ),
) -> None:
    """Phase 4: cross-topic retrieval demo (SPEC §11 step 15, PLAN step 6)."""
    from byline.retrieval.demo import DemoError, load_move_labels, render_demo, run_demo
    from byline.retrieval.hybrid import WeightsConfigError, load_weights
    from byline.retrieval.store import ChannelMissingError, RetrievalStore
    from byline.style.lexical import load_titles

    if query_side not in ("article", "interview"):
        raise typer.BadParameter("--side must be article|interview")

    try:
        weights = load_weights(weights_path, profile)
    except WeightsConfigError as e:
        raise typer.BadParameter(str(e)) from e
    try:
        store = RetrievalStore(indices, holdout_path=holdout)
    except ChannelMissingError as e:
        raise typer.BadParameter(str(e)) from e

    titles = load_titles(segments) if segments.exists() else {}
    moves = load_move_labels(chains, records)

    try:
        result = run_demo(
            store,
            weights,
            source,
            titles=titles,
            moves=moves,
            query_side=query_side,
            top_k=top_k,
            hybrid_k=hybrid_k,
        )
    except DemoError as e:
        raise typer.BadParameter(str(e)) from e

    text = render_demo(result)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")

    flagged = ", ".join(c.pair_id for c in result.flagged) or "none"
    typer.echo(
        f"source: pair {result.source_pair} — {result.source_title[:60]}\n"
        f"channels queried: {', '.join(result.per_channel)}  "
        f"weights profile: {result.weights_profile}\n"
        f"transfer candidates: {len(result.transfer_candidates)}; "
        f"flagged (vocabulary-independent): {flagged}"
    )
    typer.echo(f"wrote {out}")


@app.command("narrative-report")
def narrative_report_cmd(
    records: Annotated[
        Path, typer.Option(help="Narrative records JSONL (from `byline narrative --all`).")
    ] = Path("data/derived/narrative/narrative.jsonl"),
    manifest: Annotated[Path, typer.Option(help="manifest.jsonl.")] = Path(
        "data/derived/manifest.jsonl"
    ),
    holdout: Annotated[Path, typer.Option(help="Holdout config (exclusion audit).")] = Path(
        "configs/holdout.json"
    ),
    templates: Annotated[Path, typer.Option(help="Template config (pilot provenance).")] = Path(
        "configs/narrative_templates.json"
    ),
    out: Annotated[Path, typer.Option(help="Markdown report output.")] = Path(
        "outputs/narrative-template-report.md"
    ),
    threshold: Annotated[
        float, typer.Option(help="Dominant-template warning threshold (risk 11.3).")
    ] = 0.6,
) -> None:
    """Phase 3: template-distribution report (SPEC §11 step 13; RQ4 + risk 11.3)."""
    import json as _json

    from byline.editorial.extract import load_holdout_pairs, load_manifest_pair_ids
    from byline.narrative.report import audit_records, load_records, render_report

    if not records.exists():
        raise typer.BadParameter(f"no such file: {records} — run `byline narrative --all` first")
    if not 0.0 < threshold <= 1.0:
        raise typer.BadParameter("--threshold must be in (0, 1]")

    recs = load_records(records)
    holdout_ids = load_holdout_pairs(holdout)
    manifest_ids = load_manifest_pair_ids(manifest)
    config = _json.loads(templates.read_text(encoding="utf-8"))
    expected, extra = audit_records(
        recs, manifest_pair_ids=manifest_ids, holdout_pair_ids=holdout_ids
    )
    text = render_report(
        recs,
        config=config,
        manifest_pair_ids=manifest_ids,
        holdout_pair_ids=holdout_ids,
        threshold=threshold,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")

    from collections import Counter

    tpls = Counter(r.template.name for r in recs.values())
    dominant_name, dominant_count = tpls.most_common(1)[0]
    pct = dominant_count / len(recs)
    typer.echo(
        f"records={len(recs)}/{len(expected)} non-holdout pairs covered; "
        f"holdout excluded: {', '.join(sorted(holdout_ids))}"
    )
    if extra:
        typer.echo(f"NOTE: {len(extra)} record(s) not in manifest: {extra}")
    typer.echo(f"templates: {dict(tpls.most_common())}")
    verdict = "TRIGGERED" if pct >= threshold else "not triggered"
    typer.echo(
        f"risk 11.3: {verdict} — dominant `{dominant_name}` at {pct:.1%} "
        f"(threshold {threshold:.0%})"
    )
    typer.echo(f"wrote {out}")


@app.command("generate")
def generate_cmd(
    pair: Annotated[
        str | None, typer.Option("--pair", help="Holdout pair id to generate (e.g. 06).")
    ] = None,
    conditions: Annotated[
        str, typer.Option("--conditions", help="Comma-separated conditions (A,B,C,D).")
    ] = "A,B,C,D",
    all_pairs: Annotated[
        bool,
        typer.Option(
            "--all",
            help="Every holdout pair × conditions (PLAN step 8; resumable, skips done).",
        ),
    ] = False,
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Generation output root.")] = Path(
        "outputs/generation"
    ),
    prompts: Annotated[Path, typer.Option(help="Prompt files dir (base + addenda).")] = Path(
        "prompts"
    ),
    holdout: Annotated[Path, typer.Option(help="Holdout config.")] = Path("configs/holdout.json"),
    force: Annotated[
        bool, typer.Option("--force", help="Regenerate units that already have a manifest.")
    ] = False,
    thinking: Annotated[
        bool, typer.Option("--thinking", help="Keep model thinking on (default: off).")
    ] = False,
    max_tokens: Annotated[int, typer.Option(help="Completion token budget.")] = 4096,
    temperature: Annotated[float, typer.Option(help="Sampling temperature.")] = 0.7,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Assemble contexts+prompts; print stats; no server.")
    ] = False,
    show_prompt: Annotated[
        bool, typer.Option("--show-prompt", help="Print the full prompt (with dry-run).")
    ] = False,
    failures: Annotated[Path, typer.Option(help="Failures JSONL (written by --all runs).")] = Path(
        "outputs/generation_failures.jsonl"
    ),
) -> None:
    """Phase 5: generate articles from held-out interviews under conditions A–D."""
    from byline.generate.context import ContextError, assemble_contexts
    from byline.generate.run import (
        ALL_CONDITIONS,
        GenerationError,
        generate_one,
        run_holdout_generation,
    )

    conds = tuple(c.strip().upper() for c in conditions.split(",") if c.strip())
    bad = [c for c in conds if c not in ALL_CONDITIONS]
    if not conds or bad:
        raise typer.BadParameter(
            f"--conditions must be a comma list of {list(ALL_CONDITIONS)} (got {conditions!r})"
        )

    if all_pairs:
        if pair is not None:
            raise typer.BadParameter("--all and --pair are mutually exclusive")
        if dry_run:
            from byline.editorial.extract import load_holdout_pairs
            from byline.generate.run import is_done

            ids = sorted(load_holdout_pairs(holdout))
            pending = [
                f"{p}/{c}" for p in ids for c in conds if not (force or is_done(out_dir, p, c))
            ]
            done = len(ids) * len(conds) - len(pending)
            typer.echo(
                f"holdout={len(ids)} conditions={len(conds)} "
                f"units={len(ids) * len(conds)} done={done} pending={len(pending)}"
            )
            if pending:
                typer.echo("pending: " + ", ".join(pending))
            return
        summary = run_holdout_generation(
            holdout_path=holdout,
            out_dir=out_dir,
            prompts_dir=prompts,
            conditions=conds,
            skip_done=not force,
            thinking=thinking,
            max_tokens=max_tokens,
            temperature=temperature,
            failures_path=failures,
            progress=lambda line: typer.echo(line),
        )
        typer.echo(
            f"generated={summary['n_generated']} skipped_done={len(summary['skipped_done'])} "
            f"failures={len(summary['failures'])} "
            f"completion_tokens={summary['total_completion_tokens']} "
            f"mean_latency={summary['mean_latency_s']}s"
        )
        if summary["failures"]:
            typer.echo(f"see {failures}", err=True)
            raise typer.Exit(code=1)
        return

    if pair is None:
        raise typer.BadParameter("pass --pair <id> or --all")

    if dry_run:
        from byline.generate.prompts import build_prompt

        try:
            contexts = assemble_contexts(pair)
        except ContextError as e:
            typer.echo(f"FAILED: {e}", err=True)
            raise typer.Exit(code=1) from e
        for cond in conds:
            bundle = build_prompt(contexts[cond], cond, prompts_dir=prompts)
            if show_prompt:
                typer.echo(f"===== condition {cond} =====")
                typer.echo("\n\n".join(m["content"] for m in bundle.messages))
            retrieved = sorted({pid for s in contexts[cond] for pid in s.retrieved_pair_ids})
            typer.echo(
                f"condition {cond}: sections={len(bundle.section_names)} "
                f"token_estimate={bundle.token_estimate} "
                f"retrieved={','.join(retrieved) or '(none)'}"
            )
        return

    settings = Settings()
    try:
        contexts = assemble_contexts(
            pair,
        )
    except ContextError as e:
        typer.echo(f"FAILED: {e}", err=True)
        raise typer.Exit(code=1) from e
    for cond in conds:
        try:
            manifest = generate_one(
                pair,
                cond,
                out_dir=out_dir,
                prompts_dir=prompts,
                thinking=thinking,
                max_tokens=max_tokens,
                temperature=temperature,
                settings=settings,
                contexts=contexts,
            )
        except GenerationError as e:
            typer.echo(f"FAILED: {e}", err=True)
            raise typer.Exit(code=1) from e
        typer.echo(
            f"pair {pair} condition {manifest['condition']}: "
            f"completion_tokens={manifest['completion_tokens']} "
            f"latency={manifest['latency_s']}s -> {out_dir}/{pair}/{manifest['condition']}/"
        )


@app.command("eval-metrics")
def eval_metrics_cmd(
    pair: Annotated[str, typer.Option("--pair", help="Holdout pair id (e.g. 06).")],
    conditions: Annotated[
        str, typer.Option("--conditions", help="Comma-separated conditions (A,B,C,D).")
    ] = "A,B,C,D",
    gen_dir: Annotated[Path, typer.Option("--gen-dir", help="Generation output root.")] = Path(
        "outputs/generation"
    ),
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Metrics JSON path (default outputs/eval/<pair>/metrics.json)."),
    ] = None,
) -> None:
    """Phase 5 step 6: automated metrics (SPEC §12 auto rows) for one pair's units."""
    from byline.eval.auto_metrics import ALL_CONDITIONS, run_pair

    conds = tuple(c.strip().upper() for c in conditions.split(",") if c.strip())
    bad = [c for c in conds if c not in ALL_CONDITIONS]
    if not conds or bad:
        raise typer.BadParameter(
            f"--conditions must be a comma list of {list(ALL_CONDITIONS)} (got {conditions!r})"
        )
    out_path = out or Path("outputs/eval") / pair / "metrics.json"

    report = run_pair(pair, conditions=conds, gen_dir=gen_dir, out_path=out_path)
    typer.echo(f"pair {pair}: reference_available={report['reference_available']} -> {out_path}")
    for cond, m in report["units"].items():
        qa, fid = m["quote_accuracy"], m["source_fidelity"]
        st, lx = m["structural_similarity"], m["lexical_consistency"]
        eff, prov = m["efficiency"], m["provenance_integrity"]
        counts = qa["counts"]
        typer.echo(
            f"  {cond}: words={eff['word_count']} "
            f"quotes={qa['n_quotes']} (verb={counts['verbatim']} near={counts['near_verbatim']} "
            f"para={counts['paraphrase']} UNSUP={counts['unsupported']}) "
            f"fidelity_trace={fid['traceable_rate_0.55']} "
            f"pos_jac={st['pos_ngram_jaccard']} len_gap={st['mean_len_gap']} "
            f"ttr_gap={lx['ttr_gap']} sig_cont={lx['signature_containment']} "
            f"author_cos={lx.get('author_profile_cosine')} "
            f"prov={'OK' if prov['all_ok'] else 'FAIL'}"
        )
        if not prov["all_ok"]:
            for c in prov["checks"]:
                if not c["ok"]:
                    typer.echo(f"    provenance: {c['check']} failed {c['detail']}", err=True)


@app.command("eval-packets")
def eval_packets_cmd(
    pair: Annotated[
        str | None, typer.Option("--pair", help="Holdout pair id to render (e.g. 06).")
    ] = None,
    all_pairs: Annotated[
        bool,
        typer.Option("--all", help="Every holdout pair with complete A–D generation outputs."),
    ] = False,
    conditions: Annotated[
        str, typer.Option("--conditions", help="Comma-separated conditions (A,B,C,D).")
    ] = "A,B,C,D",
    gen_dir: Annotated[Path, typer.Option("--gen-dir", help="Generation output root.")] = Path(
        "outputs/generation"
    ),
    eval_dir: Annotated[Path, typer.Option("--eval-dir", help="Packet output root.")] = Path(
        "outputs/eval"
    ),
) -> None:
    """Phase 5 step 7: human-eval packets (SPEC §12 rubric) per pair."""
    from byline.eval.packets import PacketError, has_full_generation, run_packet
    from byline.generate.run import ALL_CONDITIONS

    conds = tuple(c.strip().upper() for c in conditions.split(",") if c.strip())
    bad = [c for c in conds if c not in ALL_CONDITIONS]
    if not conds or bad:
        raise typer.BadParameter(
            f"--conditions must be a comma list of {list(ALL_CONDITIONS)} (got {conditions!r})"
        )

    if pair is not None and all_pairs:
        raise typer.BadParameter("--all and --pair are mutually exclusive")

    if all_pairs:
        from byline.editorial.extract import load_holdout_pairs

        ids = sorted(load_holdout_pairs(Path("configs/holdout.json")))
        rendered, skipped = [], []
        for pid in ids:
            if not has_full_generation(gen_dir, pid, conds):
                skipped.append(pid)
                continue
            path = run_packet(pid, gen_dir=gen_dir, eval_dir=eval_dir, conditions=conds)
            rendered.append(str(path))
        typer.echo(f"rendered={len(rendered)} skipped_incomplete={len(skipped)}")
        for line in rendered:
            typer.echo(f"  -> {line}")
        if skipped:
            typer.echo(f"skipped (incomplete generation): {', '.join(skipped)}")
        return

    if pair is None:
        raise typer.BadParameter("pass --pair NN or --all")
    try:
        path = run_packet(pair, gen_dir=gen_dir, eval_dir=eval_dir, conditions=conds)
    except PacketError as e:
        typer.echo(f"FAILED: {e}", err=True)
        raise typer.Exit(code=1) from e
    typer.echo(f"pair {pair}: packet -> {path}")


if __name__ == "__main__":
    app()
