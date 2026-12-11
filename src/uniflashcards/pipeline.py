"""UI-agnostic parallel pipeline orchestrator for generating and rendering flashcards."""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from uniflashcards.cache import FlashcardCache, compute_file_sha256
from uniflashcards.config import ResolvedRunConfig
from uniflashcards.formatter import format_deck_markdown, write_markdown_safely
from uniflashcards.models import (
    FileResult,
    FileStatus,
    Flashcard,
    LectureDeck,
    RunSummary,
)
from uniflashcards.pdf_utils import (
    get_page_count,
    render_visual_slides,
    split_pdf_into_chunks,
)
from uniflashcards.prompts import apply_prompt_options, load_prompt
from uniflashcards.providers.base import (
    FlashcardProvider,
    RateLimiter,
    create_provider,
)


@dataclass(frozen=True)
class PipelineEvent:
    """Progress or status event emitted by the pipeline for CLI/UI consumers."""

    kind: str  # run_started | file_started | chunk_started | chunk_finished | retry | model_fallback | file_finished | run_finished
    pdf_path: Path | None = None
    message: str = ""
    chunk_index: int = 0
    total_chunks: int = 0
    total_pdfs: int = 0
    cards_in_chunk: int = 0
    result: FileResult | None = None
    summary: RunSummary | None = None


EventCallback = Callable[[PipelineEvent], None]


def discover_pdfs(input_dir: Path) -> list[Path]:
    """Return sorted PDF files directly inside `input_dir`."""
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")
    return sorted(
        (
            p
            for p in input_dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".pdf"
        ),
        key=lambda p: p.name.lower(),
    )


def _render_deck_to_disk(
    deck: LectureDeck,
    pdf_path: Path,
    output_md_path: Path,
    config: ResolvedRunConfig,
    *,
    allow_overwrite: bool,
) -> tuple[int, Path | None]:
    """Render visual slides (if enabled), format Markdown, and write safely to disk."""
    slide_image_links: dict[int, str] = {}
    if config.embed_visual_slides:
        visual_pages = sorted({card.slide_page for card in deck.cards if card.needs_slide_image})
        if visual_pages:
            image_prefix = f"{config.deck}_{pdf_path.stem}"
            rendered_filenames = render_visual_slides(
                pdf_path=pdf_path,
                page_numbers=visual_pages,
                attachments_dir=config.attachments_dir,
                image_prefix=image_prefix,
                dpi=config.slide_image_dpi,
            )
            for page_num, filename in rendered_filenames.items():
                img_abs = config.attachments_dir / filename
                try:
                    rel = Path(os.path.relpath(img_abs, output_md_path.parent)).as_posix()
                except ValueError:
                    rel = img_abs.as_posix()
                slide_image_links[page_num] = rel

    markdown = format_deck_markdown(
        deck=deck,
        deck_name=config.deck,
        deck_mode=config.deck_mode,
        slide_images=slide_image_links,
        include_tags=config.include_tags,
    )
    _, backup_path = write_markdown_safely(
        output_md_path,
        markdown,
        force=allow_overwrite,
    )
    return len(slide_image_links), backup_path


def run_pipeline(
    config: ResolvedRunConfig,
    *,
    provider: FlashcardProvider | None = None,
    on_event: EventCallback | None = None,
) -> RunSummary:
    """Process all PDFs in `config.input_dir`, calling AI providers for uncached/forced lectures."""
    run_start = time.perf_counter()
    pdfs = discover_pdfs(config.input_dir)
    emit_lock = threading.Lock()

    def _emit(event: PipelineEvent) -> None:
        if on_event is None:
            return
        with emit_lock:
            on_event(event)

    _emit(PipelineEvent(kind="run_started", total_pdfs=len(pdfs)))

    if not pdfs:
        summary = RunSummary.from_results([], elapsed_seconds=time.perf_counter() - run_start)
        _emit(PipelineEvent(kind="run_finished", summary=summary))
        return summary

    # Validate/load prompt early before starting any worker threads.
    system_prompt = apply_prompt_options(
        load_prompt(config.preset, config.prompts_dir),
        language=config.language,
        include_tags=config.include_tags,
    )
    manifest_exists = (config.cache_dir / "manifest.sqlite").is_file()
    cache: FlashcardCache | None = (
        FlashcardCache(config.cache_dir) if (not config.dry_run or manifest_exists) else None
    )

    provider_lock = threading.Lock()
    active_provider: FlashcardProvider | None = provider

    def _on_fallback(old_model: str, new_model: str, reason: str) -> None:
        _emit(
            PipelineEvent(
                kind="model_fallback",
                message=f"Model '{old_model}' unavailable ({reason}); switching to '{new_model}'.",
            )
        )

    def _on_retry(
        model_name: str,
        attempt: int,
        max_attempts: int,
        wait_seconds: float,
        reason: str,
    ) -> None:
        short_reason = " ".join(reason.split())[:140]
        _emit(
            PipelineEvent(
                kind="retry",
                message=(
                    f"Model '{model_name}' failed attempt {attempt}/{max_attempts}; "
                    f"retrying in {wait_seconds:.1f}s ({short_reason})"
                ),
            )
        )

    def _get_provider() -> FlashcardProvider:
        nonlocal active_provider
        if active_provider is not None:
            return active_provider
        with provider_lock:
            if active_provider is None:
                limiter = RateLimiter(config.requests_per_minute, window_seconds=62.0)
                active_provider = create_provider(
                    config.provider_name,
                    config.provider,
                    rate_limiter=limiter,
                    on_fallback=_on_fallback,
                    on_retry=_on_retry,
                    language=config.language,
                    include_tags=config.include_tags,
                )
            return active_provider

    def _process_single_pdf(pdf_path: Path) -> FileResult:
        file_start = time.perf_counter()
        output_md_path = config.output_dir / f"{pdf_path.stem}.md"
        _emit(PipelineEvent(kind="file_started", pdf_path=pdf_path))

        result: FileResult | None = None
        try:
            sha256 = compute_file_sha256(pdf_path)

            if not config.force:
                if cache is not None and cache.has_hash(sha256):
                    result = FileResult(
                        pdf_path=pdf_path,
                        status=FileStatus.SKIPPED_CACHED,
                        output_md_path=output_md_path,
                        elapsed_seconds=time.perf_counter() - file_start,
                    )
                    return result
                if output_md_path.exists():
                    result = FileResult(
                        pdf_path=pdf_path,
                        status=FileStatus.SKIPPED_EXISTS,
                        output_md_path=output_md_path,
                        elapsed_seconds=time.perf_counter() - file_start,
                    )
                    return result

            if config.dry_run:
                total_pages = get_page_count(pdf_path)
                total_chunks = math.ceil(total_pages / config.provider.max_pages_per_chunk)
                result = FileResult(
                    pdf_path=pdf_path,
                    status=FileStatus.DRY_RUN,
                    output_md_path=output_md_path,
                    chunks_processed=total_chunks,
                    elapsed_seconds=time.perf_counter() - file_start,
                )
                return result

            chunks = split_pdf_into_chunks(
                pdf_path,
                max_pages_per_chunk=config.provider.max_pages_per_chunk,
            )
            prov = _get_provider()

            all_cards: list[Flashcard] = []
            previous_questions: list[str] = []
            models_used: list[str] = []
            total_chunks = len(chunks)

            for chunk in chunks:
                _emit(
                    PipelineEvent(
                        kind="chunk_started",
                        pdf_path=pdf_path,
                        chunk_index=chunk.chunk_index,
                        total_chunks=total_chunks,
                    )
                )
                chunk_cards = prov.generate_cards_for_chunk(
                    pdf_path=pdf_path,
                    chunk=chunk,
                    system_prompt=system_prompt,
                    previous_questions=list(previous_questions),
                )
                used_model = prov.model_name
                if used_model and used_model not in models_used:
                    models_used.append(used_model)
                all_cards.extend(chunk_cards)
                previous_questions.extend(card.front for card in chunk_cards)
                _emit(
                    PipelineEvent(
                        kind="chunk_finished",
                        pdf_path=pdf_path,
                        chunk_index=chunk.chunk_index,
                        total_chunks=total_chunks,
                        cards_in_chunk=len(chunk_cards),
                    )
                )

            deck = LectureDeck(
                source_pdf=pdf_path.name,
                source_sha256=sha256,
                total_pages=chunks[0].total_pages,
                provider=prov.provider_name,
                model=" -> ".join(models_used) if models_used else prov.model_name,
                preset=config.preset,
                language=config.language,
                cards=all_cards,
            )
            assert cache is not None
            cache.save_deck(deck, pdf_path, output_md_path=output_md_path)

            images_rendered, backup_path = _render_deck_to_disk(
                deck,
                pdf_path,
                output_md_path,
                config,
                allow_overwrite=config.force,
            )
            warning = (
                f"Existing Anki IDs detected; created backup '{backup_path.name}'"
                if backup_path is not None
                else None
            )

            result = FileResult(
                pdf_path=pdf_path,
                status=FileStatus.PROCESSED,
                output_md_path=output_md_path,
                backup_path=backup_path,
                card_count=len(all_cards),
                images_rendered=images_rendered,
                chunks_processed=total_chunks,
                warning=warning,
                elapsed_seconds=time.perf_counter() - file_start,
            )
            return result
        except Exception as exc:
            result = FileResult(
                pdf_path=pdf_path,
                status=FileStatus.FAILED,
                output_md_path=output_md_path,
                error=str(exc),
                elapsed_seconds=time.perf_counter() - file_start,
            )
            return result
        finally:
            _emit(PipelineEvent(kind="file_finished", pdf_path=pdf_path, result=result))

    results_by_path: dict[Path, FileResult] = {}
    if config.concurrency <= 1 or len(pdfs) == 1:
        for pdf_path in pdfs:
            results_by_path[pdf_path] = _process_single_pdf(pdf_path)
    else:
        max_workers = min(config.concurrency, len(pdfs))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_path = {
                executor.submit(_process_single_pdf, pdf_path): pdf_path
                for pdf_path in pdfs
            }
            for future in as_completed(future_to_path):
                pdf_path = future_to_path[future]
                results_by_path[pdf_path] = future.result()

    ordered_results = [results_by_path[p] for p in pdfs]
    summary = RunSummary.from_results(
        ordered_results,
        elapsed_seconds=time.perf_counter() - run_start,
    )
    _emit(PipelineEvent(kind="run_finished", summary=summary))
    return summary


def render_from_cache(
    config: ResolvedRunConfig,
    *,
    on_event: EventCallback | None = None,
) -> RunSummary:
    """Re-render Markdown and visual slide PNGs from cached JSON without calling any AI API."""
    run_start = time.perf_counter()
    pdfs = discover_pdfs(config.input_dir)

    def _emit(event: PipelineEvent) -> None:
        if on_event is not None:
            on_event(event)

    _emit(PipelineEvent(kind="run_started", total_pdfs=len(pdfs)))
    if not pdfs:
        summary = RunSummary.from_results([], elapsed_seconds=time.perf_counter() - run_start)
        _emit(PipelineEvent(kind="run_finished", summary=summary))
        return summary

    manifest_exists = (config.cache_dir / "manifest.sqlite").is_file()
    cache: FlashcardCache | None = (
        FlashcardCache(config.cache_dir) if manifest_exists else None
    )
    results: list[FileResult] = []

    for pdf_path in pdfs:
        file_start = time.perf_counter()
        output_md_path = config.output_dir / f"{pdf_path.stem}.md"
        _emit(PipelineEvent(kind="file_started", pdf_path=pdf_path))

        result: FileResult | None = None
        try:
            sha256 = compute_file_sha256(pdf_path)
            deck = cache.load_deck(sha256) if cache is not None else None
            if deck is None:
                result = FileResult(
                    pdf_path=pdf_path,
                    status=FileStatus.SKIPPED_UNCACHED,
                    output_md_path=output_md_path,
                    elapsed_seconds=time.perf_counter() - file_start,
                )
            elif config.dry_run:
                planned_images = (
                    len({c.slide_page for c in deck.cards if c.needs_slide_image})
                    if config.embed_visual_slides
                    else 0
                )
                result = FileResult(
                    pdf_path=pdf_path,
                    status=FileStatus.DRY_RUN,
                    output_md_path=output_md_path,
                    card_count=len(deck.cards),
                    images_rendered=planned_images,
                    elapsed_seconds=time.perf_counter() - file_start,
                )
            else:
                images_rendered, backup_path = _render_deck_to_disk(
                    deck,
                    pdf_path,
                    output_md_path,
                    config,
                    allow_overwrite=True,
                )
                cache.update_output_path(sha256, output_md_path)
                warning = (
                    f"Existing Anki IDs detected; created backup '{backup_path.name}'"
                    if backup_path is not None
                    else None
                )
                result = FileResult(
                    pdf_path=pdf_path,
                    status=FileStatus.RENDERED,
                    output_md_path=output_md_path,
                    backup_path=backup_path,
                    card_count=len(deck.cards),
                    images_rendered=images_rendered,
                    warning=warning,
                    elapsed_seconds=time.perf_counter() - file_start,
                )
        except Exception as exc:
            result = FileResult(
                pdf_path=pdf_path,
                status=FileStatus.FAILED,
                output_md_path=output_md_path,
                error=str(exc),
                elapsed_seconds=time.perf_counter() - file_start,
            )
        finally:
            if result is not None:
                results.append(result)
            _emit(PipelineEvent(kind="file_finished", pdf_path=pdf_path, result=result))

    summary = RunSummary.from_results(
        results,
        elapsed_seconds=time.perf_counter() - run_start,
    )
    _emit(PipelineEvent(kind="run_finished", summary=summary))
    return summary
