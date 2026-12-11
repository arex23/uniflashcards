"""Core Pydantic data models and run summary schemas for UniFlashcards."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


_INVALID_TAG_CHARS_RE = re.compile(r"[^\w]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def _normalize_tag_value(raw: str) -> str:
    cleaned = unicodedata.normalize("NFC", raw).strip().lstrip("#").lower()
    cleaned = _INVALID_TAG_CHARS_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_")
    return cleaned


class Flashcard(BaseModel):
    """A single Basic Q&A flashcard extracted from lecture slides."""

    front: str = Field(..., description="Question or prompt on the front of the card.")
    back: str = Field(..., description="Concise, self-contained answer on the back of the card.")
    slide_page: int = Field(..., ge=1, description="1-based page number in the original PDF.")
    tags: list[str] = Field(
        default_factory=list,
        description="1 to 3 concise lowercase underscore-separated topic tags.",
    )
    needs_slide_image: bool = Field(
        default=False,
        description="True only when understanding the answer relies on a visual figure/diagram on the slide.",
    )

    @field_validator("front", "back")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Card front/back text cannot be empty.")
        return stripped

    @field_validator("tags", mode="before")
    @classmethod
    def _normalize_tags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw_items = re.split(r"[\s,]+", value)
        elif isinstance(value, (list, tuple)):
            raw_items = [str(item) for item in value]
        else:
            raise ValueError("tags must be a list of strings")

        normalized: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            tag = _normalize_tag_value(item)
            if tag and tag not in seen:
                seen.add(tag)
                normalized.append(tag)
        return normalized


class FlashcardBatch(BaseModel):
    """Structured-output root container returned by AI providers for a PDF chunk."""

    cards: list[Flashcard] = Field(default_factory=list)


class LectureDeck(BaseModel):
    """Complete cached flashcard deck generated for a single lecture PDF."""

    source_pdf: str
    source_sha256: str
    total_pages: int = Field(..., ge=1)
    provider: str
    model: str
    preset: str
    language: str = "English"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    cards: list[Flashcard] = Field(default_factory=list)


class CacheRecord(BaseModel):
    """Manifest metadata entry persisted alongside cached LectureDeck JSON."""

    sha256: str
    source_filename: str
    source_path: str
    total_pages: int
    provider: str
    model: str
    preset: str
    cache_file: str
    card_count: int
    created_at: datetime
    output_md_path: str | None = None


class FileStatus(str, Enum):
    """Outcome status for a single lecture PDF in a pipeline run."""

    PROCESSED = "processed"
    RENDERED = "rendered"
    SKIPPED_CACHED = "skipped_cached"
    SKIPPED_EXISTS = "skipped_exists"
    SKIPPED_UNCACHED = "skipped_uncached"
    DRY_RUN = "dry_run"
    FAILED = "failed"


class FileResult(BaseModel):
    """Per-PDF execution result produced by the pipeline."""

    pdf_path: Path
    status: FileStatus
    output_md_path: Path | None = None
    backup_path: Path | None = None
    card_count: int = 0
    images_rendered: int = 0
    chunks_processed: int = 0
    error: str | None = None
    warning: str | None = None
    elapsed_seconds: float = 0.0


class RunSummary(BaseModel):
    """Aggregated summary across all PDFs in a run or render invocation."""

    total_pdfs: int = 0
    processed: int = 0
    rendered: int = 0
    skipped: int = 0
    failed: int = 0
    dry_run: int = 0
    total_cards: int = 0
    total_images: int = 0
    elapsed_seconds: float = 0.0
    results: list[FileResult] = Field(default_factory=list)

    @classmethod
    def from_results(cls, results: list[FileResult], elapsed_seconds: float) -> RunSummary:
        processed = sum(1 for r in results if r.status == FileStatus.PROCESSED)
        rendered = sum(1 for r in results if r.status == FileStatus.RENDERED)
        skipped = sum(
            1
            for r in results
            if r.status
            in {
                FileStatus.SKIPPED_CACHED,
                FileStatus.SKIPPED_EXISTS,
                FileStatus.SKIPPED_UNCACHED,
            }
        )
        failed = sum(1 for r in results if r.status == FileStatus.FAILED)
        dry_run = sum(1 for r in results if r.status == FileStatus.DRY_RUN)
        total_cards = sum(r.card_count for r in results)
        total_images = sum(r.images_rendered for r in results)
        return cls(
            total_pdfs=len(results),
            processed=processed,
            rendered=rendered,
            skipped=skipped,
            failed=failed,
            dry_run=dry_run,
            total_cards=total_cards,
            total_images=total_images,
            elapsed_seconds=elapsed_seconds,
            results=results,
        )


class SyncFileStatus(str, Enum):
    """Outcome status for a single Markdown file during an Anki sync."""

    SYNCED = "synced"
    UNCHANGED = "unchanged"
    DRY_RUN = "dry_run"
    FAILED = "failed"


class SyncFileResult(BaseModel):
    """Per-Markdown-file execution result produced by the Anki sync orchestrator."""

    md_path: Path
    deck: str = ""
    status: SyncFileStatus
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    media_uploaded: int = 0
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    elapsed_seconds: float = 0.0


class SyncSummary(BaseModel):
    """Aggregated summary across all Markdown files in a sync invocation."""

    total_files: int = 0
    synced: int = 0
    unchanged_files: int = 0
    dry_run: int = 0
    failed: int = 0
    total_added: int = 0
    total_updated: int = 0
    total_unchanged: int = 0
    total_deleted: int = 0
    total_media_uploaded: int = 0
    anki_launched: bool = False
    ankiweb_synced: bool = False
    offline_dry_run: bool = False
    elapsed_seconds: float = 0.0
    results: list[SyncFileResult] = Field(default_factory=list)

    @classmethod
    def from_results(
        cls,
        results: list[SyncFileResult],
        elapsed_seconds: float,
        *,
        anki_launched: bool = False,
        ankiweb_synced: bool = False,
        offline_dry_run: bool = False,
    ) -> SyncSummary:
        synced = sum(1 for r in results if r.status == SyncFileStatus.SYNCED)
        unchanged_files = sum(1 for r in results if r.status == SyncFileStatus.UNCHANGED)
        dry_run = sum(1 for r in results if r.status == SyncFileStatus.DRY_RUN)
        failed = sum(1 for r in results if r.status == SyncFileStatus.FAILED)
        return cls(
            total_files=len(results),
            synced=synced,
            unchanged_files=unchanged_files,
            dry_run=dry_run,
            failed=failed,
            total_added=sum(r.added for r in results),
            total_updated=sum(r.updated for r in results),
            total_unchanged=sum(r.unchanged for r in results),
            total_deleted=sum(r.deleted for r in results),
            total_media_uploaded=sum(r.media_uploaded for r in results),
            anki_launched=anki_launched,
            ankiweb_synced=ankiweb_synced,
            offline_dry_run=offline_dry_run,
            elapsed_seconds=elapsed_seconds,
            results=results,
        )
