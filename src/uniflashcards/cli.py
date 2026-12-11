"""Typer + Rich CLI interface for UniFlashcards."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from uniflashcards import __version__
from uniflashcards.config import (
    ConfigError,
    ResolvedRunConfig,
    generate_default_config_toml,
    get_app_paths,
    load_config,
    load_env_files,
    resolve_run_config,
)
from uniflashcards.launcher import launch_anki_and_obsidian
from uniflashcards.models import FileStatus, RunSummary
from uniflashcards.pipeline import PipelineEvent, render_from_cache, run_pipeline
from uniflashcards.prompts import (
    PromptNotFoundError,
    install_default_prompts,
    list_presets,
    load_prompt,
)


app = typer.Typer(
    name="uniflashcards",
    help="Turn university lecture slide PDFs into Obsidian_to_Anki flashcards.",
    no_args_is_help=False,
    rich_markup_mode="rich",
)
console = Console()
err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"uniflashcards {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Annotated[
        Optional[bool],
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show version and exit.",
        ),
    ] = None,
    config: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to config.toml."),
    ] = None,
) -> None:
    """UniFlashcards CLI."""
    ctx.obj = {"config": config}
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()


_STATUS_STYLE: dict[FileStatus, str] = {
    FileStatus.PROCESSED: "[green]processed[/green]",
    FileStatus.RENDERED: "[green]rendered[/green]",
    FileStatus.SKIPPED_CACHED: "[yellow]skipped (cached)[/yellow]",
    FileStatus.SKIPPED_EXISTS: "[yellow]skipped (exists)[/yellow]",
    FileStatus.SKIPPED_UNCACHED: "[yellow]skipped (uncached)[/yellow]",
    FileStatus.DRY_RUN: "[cyan]dry-run[/cyan]",
    FileStatus.FAILED: "[red]failed[/red]",
}


def _print_run_header(resolved: ResolvedRunConfig, *, title: str, is_render: bool = False) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan")
    grid.add_column()
    grid.add_row("Input Dir", str(resolved.input_dir))
    grid.add_row("Output Dir", str(resolved.output_dir))
    grid.add_row("Attachments", str(resolved.attachments_dir))
    grid.add_row("Deck", f"{resolved.deck} ({resolved.deck_mode})")
    if not is_render:
        model_display = " -> ".join([resolved.provider.model, *resolved.provider.fallback_models])
        mode_desc = (
            f"images @ {resolved.provider.image_dpi} DPI"
            if resolved.provider.input_mode == "images"
            else resolved.provider.input_mode
        )
        grid.add_row("Provider", f"{resolved.provider_name} / {model_display} ({mode_desc})")
        grid.add_row("Preset", resolved.preset)
        grid.add_row("Chunk Size", f"{resolved.provider.max_pages_per_chunk} pages")
        grid.add_row("Thinking", "enabled" if resolved.provider.thinking else "disabled")
        rpm_label = str(resolved.requests_per_minute) if resolved.requests_per_minute > 0 else "unlimited"
        grid.add_row("Concurrency", f"{resolved.concurrency} workers (RPM: {rpm_label})")
    flags: list[str] = []
    if resolved.dry_run:
        flags.append("dry-run")
    if resolved.force:
        flags.append("force")
    if not resolved.embed_visual_slides:
        flags.append("no-images")
    if not is_render and resolved.provider.fallback_on_transient and resolved.provider.fallback_models:
        flags.append("fallback-on-transient")
    if flags:
        grid.add_row("Flags", ", ".join(flags))
    console.print(Panel(grid, title=title, border_style="blue"))


def _truncate_detail(text: str, max_len: int = 120) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 1] + "…"


def _print_summary(summary: RunSummary) -> None:
    table = Table(title="Summary", show_lines=False)
    table.add_column("Lecture PDF", style="bold")
    table.add_column("Status")
    table.add_column("Cards", justify="right")
    table.add_column("Images", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("Details")

    for res in summary.results:
        detail = ""
        if res.error:
            detail = f"[red]{_truncate_detail(res.error)}[/red]"
        elif res.warning:
            detail = f"[yellow]{_truncate_detail(res.warning)}[/yellow]"
        elif res.output_md_path is not None and res.status in {
            FileStatus.PROCESSED,
            FileStatus.RENDERED,
        }:
            detail = res.output_md_path.name
        table.add_row(
            res.pdf_path.name,
            _STATUS_STYLE.get(res.status, res.status.value),
            str(res.card_count),
            str(res.images_rendered),
            str(res.chunks_processed),
            detail,
        )

    if summary.results:
        console.print(table)
    else:
        console.print("[yellow]No PDF files found in input directory.[/yellow]")

    console.print(
        f"[bold]Totals:[/bold] {summary.total_pdfs} PDF(s) | "
        f"processed={summary.processed}, rendered={summary.rendered}, "
        f"skipped={summary.skipped}, dry_run={summary.dry_run}, failed={summary.failed} | "
        f"cards={summary.total_cards}, images={summary.total_images} | "
        f"elapsed={summary.elapsed_seconds:.2f}s"
    )


def _execute_with_progress(
    resolved: ResolvedRunConfig,
    *,
    is_render: bool = False,
) -> RunSummary:
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    ) as progress:
        overall_task = progress.add_task("Scanning PDFs...", total=None)

        def _on_event(event: PipelineEvent) -> None:
            if event.kind == "run_started":
                progress.update(
                    overall_task,
                    total=max(event.total_pdfs, 1),
                    completed=0,
                    description="Rendering cached decks" if is_render else "Processing lectures",
                )
            elif event.kind == "file_started" and event.pdf_path is not None:
                progress.update(overall_task, description=f"Working: {event.pdf_path.name}")
            elif event.kind == "chunk_started" and event.pdf_path is not None:
                progress.update(
                    overall_task,
                    description=f"{event.pdf_path.name} (chunk {event.chunk_index}/{event.total_chunks})",
                )
            elif event.kind == "retry":
                progress.console.print(f"[yellow]Retry:[/yellow] {event.message}")
            elif event.kind == "model_fallback":
                progress.console.print(f"[yellow]Model fallback:[/yellow] {event.message}")
            elif event.kind == "file_finished" and event.pdf_path is not None:
                progress.advance(overall_task, 1)
                if event.result and event.result.warning:
                    progress.console.print(
                        f"[yellow]Warning ({event.pdf_path.name}):[/yellow] {event.result.warning}"
                    )
                if event.result and event.result.error:
                    progress.console.print(
                        f"[red]Error ({event.pdf_path.name}):[/red] {event.result.error}"
                    )
            elif event.kind == "run_finished":
                progress.update(overall_task, description="Done")

        if is_render:
            return render_from_cache(resolved, on_event=_on_event)
        return run_pipeline(resolved, on_event=_on_event)


def _launch_apps_once(resolved: ResolvedRunConfig, total_changed: int) -> None:
    if not resolved.auto_open_apps or resolved.dry_run or total_changed <= 0:
        return
    launched = launch_anki_and_obsidian(
        resolved.obsidian_vault,
        anki_cmd=resolved.anki_cmd,
        obsidian_cmd=resolved.obsidian_cmd,
    )
    console.print(
        f"[dim]Auto-launch: Anki={'started' if launched['anki'] else 'not found/skipped'}, "
        f"Obsidian={'opened' if launched['obsidian'] else 'not opened/skipped'}[/dim]"
    )


def _execute_course(
    *,
    config: Path | None = None,
    cache_dir: Path | None = None,
    input_dir: Path | None = None,
    profile: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    fallback_models: str | None = None,
    fallback_on_transient: bool | None = None,
    out_dir: Path | None = None,
    deck: str | None = None,
    flat_deck: bool | None = None,
    preset: str | None = None,
    chunk_size: int | None = None,
    image_dpi: int | None = None,
    thinking: bool | None = None,
    images: bool | None = None,
    concurrency: int | None = None,
    rpm: int | None = None,
    force: bool = False,
    dry_run: bool = False,
    open_apps: bool | None = None,
    is_render: bool = False,
) -> None:
    paths = get_app_paths(config_override=config, cache_dir_override=cache_dir)
    load_env_files(paths.config_dir)

    deck_mode_override: Literal["subdeck", "flat"] | None = None
    if flat_deck is True:
        deck_mode_override = "flat"
    elif flat_deck is False:
        deck_mode_override = "subdeck"

    fallback_list: list[str] | None = None
    if fallback_models is not None:
        fallback_list = [m.strip() for m in fallback_models.split(",") if m.strip()]

    try:
        app_cfg, _ = load_config(paths.config_file)
        resolved = resolve_run_config(
            app_cfg,
            paths,
            input_dir=input_dir,
            profile_name=profile,
            provider_name=provider,
            model=model,
            fallback_models=fallback_list,
            fallback_on_transient=fallback_on_transient,
            out_dir=out_dir,
            deck=deck,
            deck_mode=deck_mode_override,
            preset=preset,
            chunk_size=chunk_size,
            image_dpi=image_dpi,
            thinking=thinking,
            embed_visual_slides=images,
            concurrency=concurrency,
            requests_per_minute=rpm,
            force=force,
            dry_run=dry_run,
            auto_open_apps=open_apps,
            require_provider=not is_render,
        )
    except ConfigError as exc:
        err_console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    panel_title = (
        f"Render from Cache ({resolved.deck})"
        if is_render
        else f"UniFlashcards Run ({resolved.deck})"
    )
    _print_run_header(resolved, title=panel_title, is_render=is_render)

    try:
        summary = _execute_with_progress(resolved, is_render=is_render)
    except (FileNotFoundError, NotADirectoryError, PromptNotFoundError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_summary(summary)
    _launch_apps_once(resolved, summary.processed + summary.rendered)

    if summary.failed > 0:
        raise typer.Exit(code=1)


@app.command("init")
def init_cmd(
    ctx: typer.Context,
    config: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to config.toml."),
    ] = None,
    input_root: Annotated[
        Optional[str],
        typer.Option("--input-root", help="Root folder containing per-course PDF subfolders."),
    ] = None,
    output_root: Annotated[
        Optional[str],
        typer.Option("--output-root", help="Output base folder (relative to vault or absolute)."),
    ] = None,
    vault: Annotated[
        Optional[str],
        typer.Option("--vault", help="Path to your Obsidian vault."),
    ] = None,
    attachments_dir: Annotated[
        str,
        typer.Option("--attachments-dir", help="Attachments subfolder relative to Obsidian vault."),
    ] = "attachments/uniflashcards",
    provider: Annotated[
        str,
        typer.Option("--provider", help="Default AI provider name."),
    ] = "gemini",
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Default model for Gemini provider."),
    ] = "gemini-3.5-flash-lite",
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite existing config.toml and prompt files."),
    ] = False,
    non_interactive: Annotated[
        bool,
        typer.Option("--non-interactive", help="Skip interactive prompts and use flags/defaults."),
    ] = False,
) -> None:
    """Initialize config.toml, install editable prompt presets, and verify API keys."""
    effective_config = config or (ctx.obj or {}).get("config")
    paths = get_app_paths(config_override=effective_config)
    load_env_files(paths.config_dir)

    input_root_val = input_root or ""
    output_root_val = output_root or ""
    vault_path = vault or ""
    attachments_val = attachments_dir
    default_provider = provider
    default_model = model
    concurrency = 4
    rpm = 0
    auto_open = True

    if not non_interactive:
        console.print(
            Panel(
                f"Config file: [bold]{paths.config_file}[/bold]\n"
                f"Prompts dir: [bold]{paths.prompts_dir}[/bold]\n"
                f"Cache dir:   [bold]{paths.cache_dir}[/bold]",
                title="UniFlashcards Setup",
                border_style="cyan",
            )
        )
        input_root_val = typer.prompt(
            "Input root folder for course PDF subfolders (e.g. ~/Documents/Uni)",
            default=input_root_val,
        )
        vault_path = typer.prompt("Obsidian vault path (leave blank to configure later)", default=vault_path)
        output_root_val = typer.prompt(
            "Output root inside Obsidian vault (e.g. Flashcards/Active)",
            default=output_root_val,
        )
        attachments_val = typer.prompt(
            "Attachments subfolder inside Obsidian vault",
            default=attachments_val,
        )
        default_provider = typer.prompt("Default provider", default=default_provider)
        default_model = typer.prompt("Default Gemini model", default=default_model)
        concurrency = typer.prompt("Parallel PDF concurrency", default=concurrency, type=int)
        rpm = typer.prompt("Requests per minute limit (0 = unlimited)", default=rpm, type=int)
        auto_open = typer.confirm("Auto-open Anki & Obsidian after generating cards?", default=auto_open)

    wrote_config = False
    if paths.config_file.exists() and not force:
        if non_interactive or not typer.confirm(
            f"{paths.config_file} already exists. Overwrite?",
            default=False,
        ):
            console.print(f"[yellow]Kept existing config:[/yellow] {paths.config_file}")
        else:
            force = True

    if not paths.config_file.exists() or force:
        paths.config_dir.mkdir(parents=True, exist_ok=True)
        toml_content = generate_default_config_toml(
            input_root=input_root_val,
            output_root=output_root_val,
            obsidian_vault=vault_path,
            attachments_dir=attachments_val,
            default_provider=default_provider,
            model=default_model,
            concurrency=max(1, concurrency),
            requests_per_minute=max(0, rpm),
            auto_open_apps=auto_open,
        )
        paths.config_file.write_text(toml_content, encoding="utf-8", newline="\n")
        wrote_config = True
        console.print(f"[green]Wrote config:[/green] {paths.config_file}")

    written_prompts = install_default_prompts(paths.prompts_dir, overwrite=force)
    if written_prompts:
        console.print(
            f"[green]Installed {len(written_prompts)} prompt preset(s)[/green] into {paths.prompts_dir}"
        )
    else:
        console.print(f"[dim]Prompt presets already exist in {paths.prompts_dir}[/dim]")

    try:
        app_cfg, _ = load_config(paths.config_file)
    except ConfigError as exc:
        err_console.print(f"[red]Config error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    key_table = Table(title="Configured Provider API Keys")
    key_table.add_column("Provider", style="bold")
    key_table.add_column("Type")
    key_table.add_column("Model")
    key_table.add_column("Env Var")
    key_table.add_column("Status")

    for name, pcfg in app_cfg.providers.items():
        if not pcfg.api_key_env:
            status = "[green]not required[/green]"
        elif os.environ.get(pcfg.api_key_env, "").strip():
            status = "[green]SET[/green]"
        else:
            status = "[yellow]MISSING[/yellow]"
        key_table.add_row(name, pcfg.type, pcfg.model, pcfg.api_key_env or "(none)", status)

    console.print(key_table)
    if wrote_config:
        console.print(
            f"\n[dim]Tip: Set your API key in environment or {paths.config_dir / '.env'}[/dim]"
        )


@app.command("run")
def run_cmd(
    ctx: typer.Context,
    input_dir: Annotated[
        Optional[Path],
        typer.Argument(
            help="Course name under input_root (e.g. 'Stats') or folder path (required unless --profile is set)."
        ),
    ] = None,
    config: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to config.toml."),
    ] = None,
    profile: Annotated[
        Optional[str],
        typer.Option("--profile", "-p", help="Named course profile from config.toml."),
    ] = None,
    provider: Annotated[
        Optional[str],
        typer.Option("--provider", help="Provider name defined in config.toml."),
    ] = None,
    model: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Override AI model name."),
    ] = None,
    fallback_models: Annotated[
        Optional[str],
        typer.Option(
            "--fallback-models",
            help="Comma-separated fallback models if primary hits daily quota (e.g. 'gemini-3.8-flash,gemini-3.5-flash-lite').",
        ),
    ] = None,
    fallback_on_transient: Annotated[
        Optional[bool],
        typer.Option(
            "--fallback-on-transient/--no-fallback-on-transient",
            help="Also switch to fallback_models after retries fail on 503/rate-limit bursts.",
        ),
    ] = None,
    cache_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--cache-dir",
            help="Override cache directory (useful for testing models without touching the main cache).",
        ),
    ] = None,
    out_dir: Annotated[
        Optional[Path],
        typer.Option("--out-dir", "-o", help="Output folder for generated .md files."),
    ] = None,
    deck: Annotated[
        Optional[str],
        typer.Option("--deck", "-d", help="Base Anki deck name."),
    ] = None,
    flat_deck: Annotated[
        Optional[bool],
        typer.Option(
            "--flat-deck/--subdeck",
            help="Use flat Course deck + lesson tags, or Course::Lesson subdecks.",
        ),
    ] = None,
    preset: Annotated[
        Optional[str],
        typer.Option("--preset", help="Prompt preset name or path to prompt file."),
    ] = None,
    chunk_size: Annotated[
        Optional[int],
        typer.Option("--chunk-size", help="Maximum PDF pages per AI API request chunk."),
    ] = None,
    image_dpi: Annotated[
        Optional[int],
        typer.Option("--image-dpi", help="DPI for slide images in 'images' input mode (50-400)."),
    ] = None,
    thinking: Annotated[
        Optional[bool],
        typer.Option(
            "--thinking/--no-thinking",
            help="Enable or disable model reasoning/thinking (disabled by default).",
        ),
    ] = None,
    images: Annotated[
        Optional[bool],
        typer.Option(
            "--images/--no-images",
            help="Enable or disable PNG rendering for visual slides.",
        ),
    ] = None,
    concurrency: Annotated[
        Optional[int],
        typer.Option("--concurrency", help="Number of PDFs to process concurrently."),
    ] = None,
    rpm: Annotated[
        Optional[int],
        typer.Option("--rpm", help="API requests-per-minute throttle (0 = unlimited)."),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Regenerate even if cached or .md exists."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview PDFs and chunk counts without API/disk writes."),
    ] = False,
    open_apps: Annotated[
        Optional[bool],
        typer.Option(
            "--open/--no-open",
            help="Auto-launch Anki and Obsidian after generating flashcards.",
        ),
    ] = None,
) -> None:
    """Process lecture slide PDFs into Obsidian_to_Anki Markdown flashcards."""
    effective_config = config or (ctx.obj or {}).get("config")
    _execute_course(
        config=effective_config,
        cache_dir=cache_dir,
        input_dir=input_dir,
        profile=profile,
        provider=provider,
        model=model,
        fallback_models=fallback_models,
        fallback_on_transient=fallback_on_transient,
        out_dir=out_dir,
        deck=deck,
        flat_deck=flat_deck,
        preset=preset,
        chunk_size=chunk_size,
        image_dpi=image_dpi,
        thinking=thinking,
        images=images,
        concurrency=concurrency,
        rpm=rpm,
        force=force,
        dry_run=dry_run,
        open_apps=open_apps,
        is_render=False,
    )


@app.command("render")
def render_cmd(
    ctx: typer.Context,
    input_dir: Annotated[
        Optional[Path],
        typer.Argument(
            help="Course name under input_root (e.g. 'Stats') or folder path (required unless --profile is set)."
        ),
    ] = None,
    config: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to config.toml."),
    ] = None,
    cache_dir: Annotated[
        Optional[Path],
        typer.Option("--cache-dir", help="Override cache directory."),
    ] = None,
    profile: Annotated[
        Optional[str],
        typer.Option("--profile", "-p", help="Named course profile from config.toml."),
    ] = None,
    out_dir: Annotated[
        Optional[Path],
        typer.Option("--out-dir", "-o", help="Output folder for re-rendered .md files."),
    ] = None,
    deck: Annotated[
        Optional[str],
        typer.Option("--deck", "-d", help="Base Anki deck name."),
    ] = None,
    flat_deck: Annotated[
        Optional[bool],
        typer.Option(
            "--flat-deck/--subdeck",
            help="Use flat Course deck + lesson tags, or Course::Lesson subdecks.",
        ),
    ] = None,
    images: Annotated[
        Optional[bool],
        typer.Option(
            "--images/--no-images",
            help="Enable or disable PNG rendering for visual slides.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview cached re-renders without writing files."),
    ] = False,
    open_apps: Annotated[
        Optional[bool],
        typer.Option(
            "--open/--no-open",
            help="Auto-launch Anki and Obsidian after rendering.",
        ),
    ] = None,
) -> None:
    """Re-render Markdown files and slide PNGs from cached JSON without calling any AI API."""
    effective_config = config or (ctx.obj or {}).get("config")
    _execute_course(
        config=effective_config,
        cache_dir=cache_dir,
        input_dir=input_dir,
        profile=profile,
        out_dir=out_dir,
        deck=deck,
        flat_deck=flat_deck,
        images=images,
        dry_run=dry_run,
        open_apps=open_apps,
        is_render=True,
    )


@app.command("presets")
def presets_cmd(
    ctx: typer.Context,
    config: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to config.toml."),
    ] = None,
    show: Annotated[
        Optional[str],
        typer.Option("--show", help="Print the full prompt text for a preset."),
    ] = None,
) -> None:
    """List available subject prompt presets and the user prompts folder."""
    effective_config = config or (ctx.obj or {}).get("config")
    paths = get_app_paths(config_override=effective_config)

    if show:
        try:
            prompt_text = load_prompt(show, paths.prompts_dir)
        except PromptNotFoundError as exc:
            err_console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        console.print(Panel(prompt_text, title=f"Preset: {show}", border_style="green"))
        return

    console.print(f"[bold]Prompts directory:[/bold] {paths.prompts_dir}")
    table = Table(title="Prompt Presets")
    table.add_column("Name", style="bold cyan")
    table.add_column("Source")
    table.add_column("File Path")

    for info in list_presets(paths.prompts_dir):
        table.add_row(info.name, info.source, str(info.path) if info.path else "(built-in)")
    console.print(table)


@app.command("profiles")
def profiles_cmd(
    ctx: typer.Context,
    config: Annotated[
        Optional[Path],
        typer.Option("--config", "-c", help="Path to config.toml."),
    ] = None,
) -> None:
    """List configured course profiles and AI providers from config.toml."""
    effective_config = config or (ctx.obj or {}).get("config")
    paths = get_app_paths(config_override=effective_config)
    load_env_files(paths.config_dir)

    try:
        app_cfg, cfg_path = load_config(paths.config_file)
    except ConfigError as exc:
        err_console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    exists_label = "loaded" if cfg_path.exists() else "defaults (not yet created)"
    console.print(f"[bold]Config file:[/bold] {cfg_path} ({exists_label})")
    console.print(f"[bold]Input root:[/bold] {app_cfg.general.input_root or '(not set)'}")
    console.print(f"[bold]Obsidian vault:[/bold] {app_cfg.general.obsidian_vault or '(not set)'}")
    console.print(f"[bold]Output root:[/bold] {app_cfg.general.output_root or '(vault root)'}")

    prof_table = Table(title="Course Profiles")
    prof_table.add_column("Profile", style="bold cyan")
    prof_table.add_column("Input Dir")
    prof_table.add_column("Output Subdir")
    prof_table.add_column("Deck")
    prof_table.add_column("Preset")
    prof_table.add_column("Provider / Model")

    if app_cfg.profiles:
        for name, prof in sorted(app_cfg.profiles.items()):
            prov_label = prof.provider or app_cfg.general.default_provider
            if prof.model:
                prov_label = f"{prov_label} / {prof.model}"
            default_out = (
                f"({app_cfg.general.output_root}/<course>)"
                if app_cfg.general.output_root.strip()
                else "(vault/deck)"
            )
            prof_table.add_row(
                name,
                prof.input_dir or (f"(under {app_cfg.general.input_root})" if app_cfg.general.input_root else "(unset)"),
                prof.output_subdir or default_out,
                prof.deck or "(from folder)",
                prof.preset,
                prov_label,
            )
    console.print(prof_table)
    if not app_cfg.profiles:
        console.print("[dim]No course profiles configured yet.[/dim]")

    prov_table = Table(title="Configured Providers")
    prov_table.add_column("Name", style="bold cyan")
    prov_table.add_column("Type")
    prov_table.add_column("Model")
    prov_table.add_column("Mode")
    prov_table.add_column("API Key Env")
    prov_table.add_column("Key Status")

    for name, prov in app_cfg.providers.items():
        marker = " (default)" if name == app_cfg.general.default_provider else ""
        if not prov.api_key_env:
            key_status = "[green]not required[/green]"
        elif os.environ.get(prov.api_key_env, "").strip():
            key_status = "[green]SET[/green]"
        else:
            key_status = "[yellow]MISSING[/yellow]"
        model_chain = " -> ".join([prov.model, *prov.fallback_models])
        prov_table.add_row(
            f"{name}{marker}",
            prov.type,
            model_chain,
            prov.input_mode,
            prov.api_key_env or "(none)",
            key_status,
        )
    console.print(prov_table)
