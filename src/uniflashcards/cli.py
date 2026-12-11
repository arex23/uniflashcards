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
from uniflashcards.anki_connect import ANKICONNECT_ADDON_CODE, AnkiConnectError
from uniflashcards.config import (
    ConfigError,
    ResolvedRunConfig,
    ResolvedSyncConfig,
    generate_default_config_toml,
    get_app_paths,
    load_config,
    load_env_files,
    resolve_run_config,
    resolve_sync_config,
)
from uniflashcards.models import FileStatus, RunSummary, SyncFileStatus, SyncSummary
from uniflashcards.pipeline import PipelineEvent, render_from_cache, run_pipeline
from uniflashcards.prompts import (
    PromptNotFoundError,
    install_default_prompts,
    list_presets,
    load_prompt,
)
from uniflashcards.sync import SyncEvent, sync_markdown_files, sync_target


app = typer.Typer(
    name="uniflashcards",
    help="Turn university lecture slide PDFs into editable Markdown flashcards and sync them directly to Anki.",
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

_SYNC_STATUS_STYLE: dict[SyncFileStatus, str] = {
    SyncFileStatus.SYNCED: "[green]synced[/green]",
    SyncFileStatus.UNCHANGED: "[dim]unchanged[/dim]",
    SyncFileStatus.DRY_RUN: "[cyan]dry-run[/cyan]",
    SyncFileStatus.FAILED: "[red]failed[/red]",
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
        grid.add_row("Language", resolved.language)
        grid.add_row("Preset", resolved.preset)
        grid.add_row("Chunk Size", f"{resolved.provider.max_pages_per_chunk} pages")
        grid.add_row("Thinking", "enabled" if resolved.provider.thinking else "disabled")
        rpm_label = str(resolved.requests_per_minute) if resolved.requests_per_minute > 0 else "unlimited"
        grid.add_row("Concurrency", f"{resolved.concurrency} workers (RPM: {rpm_label})")
        grid.add_row(
            "Anki Auto-Sync",
            f"enabled ({resolved.anki_connect_url})" if resolved.auto_sync else "disabled",
        )
    flags: list[str] = []
    if resolved.dry_run:
        flags.append("dry-run")
    if resolved.force:
        flags.append("force")
    if not resolved.embed_visual_slides:
        flags.append("no-images")
    if not resolved.include_tags:
        flags.append("no-tags")
    if not is_render and resolved.provider.fallback_on_transient and resolved.provider.fallback_models:
        flags.append("fallback-on-transient")
    if flags:
        grid.add_row("Flags", ", ".join(flags))
    console.print(Panel(grid, title=title, border_style="blue"))


def _print_sync_header(sync_cfg: ResolvedSyncConfig, *, title: str = "UniFlashcards Sync") -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan")
    grid.add_column()
    grid.add_row("Target", str(sync_cfg.target_path))
    grid.add_row("Attachments", str(sync_cfg.attachments_dir))
    grid.add_row("AnkiConnect", sync_cfg.anki_connect_url)
    grid.add_row("Note Type", sync_cfg.anki_note_type)
    flags: list[str] = []
    if sync_cfg.dry_run:
        flags.append("dry-run")
    if not sync_cfg.delete_removed_cards:
        flags.append("no-delete")
    if not sync_cfg.auto_launch_anki:
        flags.append("no-launch-anki")
    if sync_cfg.ankiweb_sync:
        flags.append("ankiweb-sync")
    if flags:
        grid.add_row("Flags", ", ".join(flags))
    console.print(Panel(grid, title=title, border_style="cyan"))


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


def _print_sync_summary(summary: SyncSummary) -> None:
    table = Table(title="Anki Sync Summary", show_lines=False)
    table.add_column("Markdown File", style="bold")
    table.add_column("Deck")
    table.add_column("Status")
    table.add_column("Added", justify="right")
    table.add_column("Updated", justify="right")
    table.add_column("Unchanged", justify="right")
    table.add_column("Deleted", justify="right")
    table.add_column("Media", justify="right")
    table.add_column("Details")

    for res in summary.results:
        detail = ""
        if res.error:
            detail = f"[red]{_truncate_detail(res.error)}[/red]"
        elif res.warnings:
            detail = f"[yellow]{_truncate_detail('; '.join(res.warnings))}[/yellow]"
        table.add_row(
            res.md_path.name,
            res.deck or "-",
            _SYNC_STATUS_STYLE.get(res.status, res.status.value),
            str(res.added),
            str(res.updated),
            str(res.unchanged),
            str(res.deleted),
            str(res.media_uploaded),
            detail,
        )

    if summary.results:
        console.print(table)
    else:
        console.print("[yellow]No Markdown (.md) files found to sync.[/yellow]")

    extras: list[str] = []
    if summary.offline_dry_run:
        extras.append("offline preview (AnkiConnect not running)")
    if summary.anki_launched:
        extras.append("Anki auto-launched")
    if summary.ankiweb_synced:
        extras.append("AnkiWeb synced")
    extra_suffix = f" ({', '.join(extras)})" if extras else ""

    console.print(
        f"[bold]Sync Totals:[/bold] {summary.total_files} file(s) | "
        f"synced={summary.synced}, unchanged={summary.unchanged_files}, "
        f"dry_run={summary.dry_run}, failed={summary.failed} | "
        f"added={summary.total_added}, updated={summary.total_updated}, "
        f"deleted={summary.total_deleted}, media={summary.total_media_uploaded} | "
        f"elapsed={summary.elapsed_seconds:.2f}s{extra_suffix}"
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


def _execute_sync_with_progress(
    sync_cfg: ResolvedSyncConfig,
    *,
    md_files: list[Path] | None = None,
) -> SyncSummary:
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
        sync_task = progress.add_task("Preparing Anki sync...", total=None)

        def _on_event(event: SyncEvent) -> None:
            if event.kind == "sync_started":
                progress.update(
                    sync_task,
                    total=max(event.total_files, 1),
                    completed=0,
                    description="Connecting to AnkiConnect",
                )
            elif event.kind == "anki_launching":
                progress.update(sync_task, description="Launching Anki...")
                progress.console.print(f"[dim]{event.message}[/dim]")
            elif event.kind == "anki_connected":
                progress.update(sync_task, description="Syncing flashcards to Anki")
            elif event.kind == "file_started" and event.md_path is not None:
                progress.update(sync_task, description=f"Syncing: {event.md_path.name}")
            elif event.kind == "file_finished" and event.md_path is not None:
                progress.advance(sync_task, 1)
                if event.result:
                    for warning in event.result.warnings:
                        progress.console.print(
                            f"[yellow]Warning ({event.md_path.name}):[/yellow] {warning}"
                        )
                    if event.result.error:
                        progress.console.print(
                            f"[red]Error ({event.md_path.name}):[/red] {event.result.error}"
                        )
            elif event.kind == "sync_finished":
                progress.update(sync_task, description="Sync complete")

        if md_files is not None:
            return sync_markdown_files(md_files, sync_cfg, on_event=_on_event)
        return sync_target(sync_cfg, on_event=_on_event)


def _build_sync_config_from_run(resolved: ResolvedRunConfig) -> ResolvedSyncConfig:
    return ResolvedSyncConfig(
        target_path=resolved.output_dir,
        attachments_dir=resolved.attachments_dir,
        anki_connect_url=resolved.anki_connect_url,
        anki_connect_api_key=resolved.anki_connect_api_key,
        anki_note_type=resolved.anki_note_type,
        anki_front_field=resolved.anki_front_field,
        anki_back_field=resolved.anki_back_field,
        auto_launch_anki=resolved.auto_launch_anki,
        anki_cmd=resolved.anki_cmd,
        delete_removed_cards=resolved.delete_removed_cards,
        ankiweb_sync=resolved.ankiweb_sync,
        dry_run=resolved.dry_run,
        cache_dir=resolved.cache_dir,
    )


def _sync_after_pipeline(
    resolved: ResolvedRunConfig,
    summary: RunSummary,
    *,
    is_render: bool,
) -> None:
    target_status = FileStatus.RENDERED if is_render else FileStatus.PROCESSED
    changed_md = [
        res.output_md_path
        for res in summary.results
        if res.status == target_status and res.output_md_path is not None
    ]
    if not changed_md:
        if summary.total_pdfs > 0 and summary.failed == 0:
            console.print(
                f"[dim]No new/regenerated PDFs. To sync local .md edits to Anki, "
                f"run: uniflashcards sync {resolved.output_dir}[/dim]"
            )
        return

    sync_cfg = _build_sync_config_from_run(resolved)
    try:
        sync_summary = _execute_sync_with_progress(sync_cfg, md_files=changed_md)
    except (AnkiConnectError, FileNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Anki sync error:[/red] {exc}")
        err_console.print(
            f"[dim]Markdown files are saved in {resolved.output_dir}. "
            f"Sync later with: uniflashcards sync {resolved.output_dir}[/dim]"
        )
        raise typer.Exit(code=1) from exc

    _print_sync_summary(sync_summary)
    if sync_summary.failed > 0:
        err_console.print(
            f"[dim]Markdown files are saved in {resolved.output_dir}. "
            f"Fix errors and re-sync with: uniflashcards sync {resolved.output_dir}[/dim]"
        )
        raise typer.Exit(code=1)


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
    language: str | None = None,
    include_tags: bool | None = None,
    preset: str | None = None,
    chunk_size: int | None = None,
    image_dpi: int | None = None,
    thinking: bool | None = None,
    images: bool | None = None,
    concurrency: int | None = None,
    rpm: int | None = None,
    force: bool = False,
    dry_run: bool = False,
    sync: bool | None = None,
    launch_anki: bool | None = None,
    delete_removed: bool | None = None,
    anki_url: str | None = None,
    ankiweb_sync: bool | None = None,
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
            language=language,
            include_tags=include_tags,
            preset=preset,
            chunk_size=chunk_size,
            image_dpi=image_dpi,
            thinking=thinking,
            embed_visual_slides=images,
            concurrency=concurrency,
            requests_per_minute=rpm,
            force=force,
            dry_run=dry_run,
            auto_sync=sync,
            auto_launch_anki=launch_anki,
            delete_removed_cards=delete_removed,
            anki_connect_url=anki_url,
            ankiweb_sync=ankiweb_sync,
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

    should_sync = (sync is True) if is_render else resolved.auto_sync
    if should_sync and not resolved.dry_run:
        _sync_after_pipeline(resolved, summary, is_render=is_render)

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
        typer.Option(
            "--output-root",
            help="Root folder for generated course flashcard folders (e.g. ~/Documents/Flashcards).",
        ),
    ] = None,
    attachments_dir: Annotated[
        str,
        typer.Option("--attachments-dir", help="Per-course attachments subfolder name."),
    ] = "attachments",
    language: Annotated[
        str,
        typer.Option(
            "--language",
            "-l",
            help="Card language (e.g. 'English', 'Italian', 'Spanish', or 'auto' to match slides).",
        ),
    ] = "English",
    include_tags: Annotated[
        bool,
        typer.Option(
            "--tags/--no-tags",
            help="Include or omit tags on generated flashcards.",
        ),
    ] = True,
    anki_url: Annotated[
        str,
        typer.Option("--anki-url", help="AnkiConnect HTTP URL."),
    ] = "http://127.0.0.1:8765",
    note_type: Annotated[
        str,
        typer.Option("--note-type", help="Default Anki note type name."),
    ] = "Basic",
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
    attachments_val = attachments_dir
    language_val = language.strip() or "English"
    include_tags_val = include_tags
    anki_url_val = anki_url
    note_type_val = note_type
    default_provider = provider
    default_model = model
    concurrency = 4
    rpm = 0
    auto_sync = True
    auto_launch = True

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
        output_root_val = typer.prompt(
            "Output root folder for generated flashcard folders (e.g. ~/Documents/Flashcards)",
            default=output_root_val,
        )
        attachments_val = typer.prompt(
            "Per-course attachments subfolder name",
            default=attachments_val,
        )
        language_val = typer.prompt(
            "Card language (e.g. English, Italian, Spanish, or 'auto' to match slides)",
            default=language_val,
        )
        include_tags_val = typer.confirm(
            "Include tags on generated flashcards?",
            default=include_tags_val,
        )
        anki_url_val = typer.prompt("AnkiConnect URL", default=anki_url_val)
        note_type_val = typer.prompt("Default Anki note type", default=note_type_val)
        default_provider = typer.prompt("Default provider", default=default_provider)
        default_model = typer.prompt("Default Gemini model", default=default_model)
        concurrency = typer.prompt("Parallel PDF concurrency", default=concurrency, type=int)
        rpm = typer.prompt("Requests per minute limit (0 = unlimited)", default=rpm, type=int)
        auto_sync = typer.confirm(
            "Auto-sync newly generated flashcards to Anki after `run`?",
            default=auto_sync,
        )
        auto_launch = typer.confirm(
            "Auto-launch Anki if AnkiConnect is not running?",
            default=auto_launch,
        )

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
            attachments_dir=attachments_val,
            language=language_val,
            include_tags=include_tags_val,
            default_provider=default_provider,
            model=default_model,
            concurrency=max(1, concurrency),
            requests_per_minute=max(0, rpm),
            auto_sync=auto_sync,
            auto_launch_anki=auto_launch,
            anki_connect_url=anki_url_val,
            anki_note_type=note_type_val,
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
            f"\n[dim]Tip: Set your API key in environment or {paths.config_dir / '.env'}, "
            f"and ensure AnkiConnect (add-on {ANKICONNECT_ADDON_CODE}) is installed in Anki.[/dim]"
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
    language: Annotated[
        Optional[str],
        typer.Option(
            "--language",
            "-l",
            help="Language for generated flashcards (e.g. 'English', 'Italian', 'Spanish', or 'auto' to match slides).",
        ),
    ] = None,
    tags: Annotated[
        Optional[bool],
        typer.Option(
            "--tags/--no-tags",
            help="Include or omit tags on generated flashcards.",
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
    sync: Annotated[
        Optional[bool],
        typer.Option(
            "--sync/--no-sync",
            help="Sync newly generated .md flashcards directly to Anki after generation.",
        ),
    ] = None,
    launch_anki: Annotated[
        Optional[bool],
        typer.Option(
            "--launch-anki/--no-launch-anki",
            help="Auto-launch Anki if AnkiConnect is not reachable during sync.",
        ),
    ] = None,
    delete_removed: Annotated[
        Optional[bool],
        typer.Option(
            "--delete/--no-delete",
            help="Delete Anki notes removed from local .md files during sync.",
        ),
    ] = None,
    anki_url: Annotated[
        Optional[str],
        typer.Option("--anki-url", help="Override AnkiConnect URL (default http://127.0.0.1:8765)."),
    ] = None,
    ankiweb_sync: Annotated[
        Optional[bool],
        typer.Option(
            "--ankiweb-sync/--no-ankiweb-sync",
            help="Trigger AnkiWeb sync after local AnkiConnect sync.",
        ),
    ] = None,
) -> None:
    """Process lecture slide PDFs into editable Markdown flashcards and sync to Anki."""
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
        language=language,
        include_tags=tags,
        preset=preset,
        chunk_size=chunk_size,
        image_dpi=image_dpi,
        thinking=thinking,
        images=images,
        concurrency=concurrency,
        rpm=rpm,
        force=force,
        dry_run=dry_run,
        sync=sync,
        launch_anki=launch_anki,
        delete_removed=delete_removed,
        anki_url=anki_url,
        ankiweb_sync=ankiweb_sync,
        is_render=False,
    )


@app.command("sync")
def sync_cmd(
    ctx: typer.Context,
    target: Annotated[
        Optional[Path],
        typer.Argument(
            help="Course name under output_root (e.g. 'Stats'), folder path, or single .md file (required unless --profile is set)."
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
    anki_url: Annotated[
        Optional[str],
        typer.Option("--anki-url", help="Override AnkiConnect URL (default http://127.0.0.1:8765)."),
    ] = None,
    note_type: Annotated[
        Optional[str],
        typer.Option("--note-type", help="Override Anki note type name (default Basic)."),
    ] = None,
    delete_removed: Annotated[
        Optional[bool],
        typer.Option(
            "--delete/--no-delete",
            help="Delete Anki notes removed from local .md files (default enabled).",
        ),
    ] = None,
    launch_anki: Annotated[
        Optional[bool],
        typer.Option(
            "--launch-anki/--no-launch-anki",
            help="Auto-launch Anki if AnkiConnect is not reachable.",
        ),
    ] = None,
    ankiweb_sync: Annotated[
        Optional[bool],
        typer.Option(
            "--ankiweb-sync/--no-ankiweb-sync",
            help="Trigger AnkiWeb sync after local AnkiConnect sync.",
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview adds/updates/deletes without modifying Anki or .md files."),
    ] = False,
) -> None:
    """Sync local Markdown flashcard files (and edits) directly to Anki via AnkiConnect."""
    effective_config = config or (ctx.obj or {}).get("config")
    paths = get_app_paths(config_override=effective_config, cache_dir_override=cache_dir)
    load_env_files(paths.config_dir)

    try:
        app_cfg, _ = load_config(paths.config_file)
        sync_cfg = resolve_sync_config(
            app_cfg,
            paths,
            target=target,
            profile_name=profile,
            anki_connect_url=anki_url,
            anki_note_type=note_type,
            auto_launch_anki=launch_anki,
            delete_removed_cards=delete_removed,
            ankiweb_sync=ankiweb_sync,
            dry_run=dry_run,
        )
    except ConfigError as exc:
        err_console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_sync_header(sync_cfg)

    try:
        sync_summary = _execute_sync_with_progress(sync_cfg)
    except (FileNotFoundError, NotADirectoryError, ValueError, AnkiConnectError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_sync_summary(sync_summary)
    if sync_summary.failed > 0:
        raise typer.Exit(code=1)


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
    tags: Annotated[
        Optional[bool],
        typer.Option(
            "--tags/--no-tags",
            help="Include or omit tags when re-rendering .md files from cache.",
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
    sync: Annotated[
        bool,
        typer.Option(
            "--sync/--no-sync",
            help="Also sync re-rendered .md files to Anki (disabled by default).",
        ),
    ] = False,
    launch_anki: Annotated[
        Optional[bool],
        typer.Option(
            "--launch-anki/--no-launch-anki",
            help="Auto-launch Anki if AnkiConnect is not reachable when --sync is used.",
        ),
    ] = None,
    delete_removed: Annotated[
        Optional[bool],
        typer.Option(
            "--delete/--no-delete",
            help="Delete Anki notes removed from local .md files when --sync is used.",
        ),
    ] = None,
    anki_url: Annotated[
        Optional[str],
        typer.Option("--anki-url", help="Override AnkiConnect URL (default http://127.0.0.1:8765)."),
    ] = None,
    ankiweb_sync: Annotated[
        Optional[bool],
        typer.Option(
            "--ankiweb-sync/--no-ankiweb-sync",
            help="Trigger AnkiWeb sync after local AnkiConnect sync when --sync is used.",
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
        include_tags=tags,
        images=images,
        dry_run=dry_run,
        sync=sync,
        launch_anki=launch_anki,
        delete_removed=delete_removed,
        anki_url=anki_url,
        ankiweb_sync=ankiweb_sync,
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
    console.print(f"[bold]Output root:[/bold] {app_cfg.general.output_root or '(not set)'}")
    console.print(f"[bold]Attachments dir:[/bold] {app_cfg.general.attachments_dir}")
    console.print(f"[bold]Default language:[/bold] {app_cfg.general.language}")
    console.print(f"[bold]Tags:[/bold] {'enabled' if app_cfg.general.include_tags else 'disabled'}")
    console.print(f"[bold]AnkiConnect URL:[/bold] {app_cfg.general.anki_connect_url}")
    console.print(f"[bold]Auto-sync:[/bold] {'enabled' if app_cfg.general.auto_sync else 'disabled'}")

    prof_table = Table(title="Course Profiles")
    prof_table.add_column("Profile", style="bold cyan")
    prof_table.add_column("Input Dir")
    prof_table.add_column("Output Subdir")
    prof_table.add_column("Deck")
    prof_table.add_column("Language")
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
                else "(unset)"
            )
            lang_label = prof.language or "(default)"
            if prof.include_tags is False:
                lang_label = f"{lang_label} [no-tags]"
            elif prof.include_tags is True:
                lang_label = f"{lang_label} [tags]"
            prof_table.add_row(
                name,
                prof.input_dir or (f"(under {app_cfg.general.input_root})" if app_cfg.general.input_root else "(unset)"),
                prof.output_subdir or default_out,
                prof.deck or "(from folder)",
                lang_label,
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
