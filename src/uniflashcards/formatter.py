"""Deterministic Obsidian_to_Anki Markdown formatter and ID-backup safety."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Literal

from uniflashcards.models import LectureDeck


ANKI_ID_RE = re.compile(r"<!--\s*ID:\s*\d+\s*-->")

_TAG_INVALID_RE = re.compile(r"[^a-z0-9_]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_LESSON_STEM_RE = re.compile(
    r"^(?:lecture|lesson|week|ch|chapter)?[\s_-]*(\d{1,3})(?:[\s_-]+(.*))?$",
    re.IGNORECASE,
)
_FRONT_BACK_PREFIX_RE = re.compile(r"^(\s*)Back:(.*)$", re.IGNORECASE)


def sanitize_tag(value: str) -> str:
    """Convert a string into a safe Obsidian_to_Anki tag token."""
    cleaned = value.strip().lstrip("#").lower()
    cleaned = _TAG_INVALID_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_")
    return cleaned


def _clean_deck_part(value: str) -> str:
    cleaned = value.strip().replace("::", "_")
    return cleaned or "Flashcards"


def derive_target_deck(
    deck: str,
    pdf_stem: str,
    deck_mode: Literal["subdeck", "flat"],
) -> str:
    """Derive the `TARGET DECK` string for subdeck (`Course::Lesson`) or flat (`Course`) mode."""
    clean_deck = _clean_deck_part(deck)
    if deck_mode == "flat":
        return clean_deck
    clean_stem = _clean_deck_part(pdf_stem)
    return f"{clean_deck}::{clean_stem}"


def derive_file_tags(
    deck: str,
    pdf_stem: str,
    deck_mode: Literal["subdeck", "flat"],
) -> list[str]:
    """Derive `FILE TAGS` tokens from the course deck name and lecture filename stem."""
    tags: list[str] = []
    seen: set[str] = set()

    def _add(tag: str) -> None:
        if tag and tag not in seen:
            seen.add(tag)
            tags.append(tag)

    _add(sanitize_tag(deck))

    match = _LESSON_STEM_RE.match(pdf_stem.strip())
    if match:
        raw_num = match.group(1)
        num = raw_num.zfill(2) if len(raw_num) == 1 else raw_num
        rest = sanitize_tag(match.group(2) or "")
        if deck_mode == "flat" and rest:
            _add(f"lesson_{num}_{rest}")
        else:
            _add(f"lesson_{num}")
    else:
        _add(sanitize_tag(pdf_stem))

    return tags


def sanitize_card_text(text: str, *, is_front: bool = False) -> str:
    """Normalize line endings and prevent accidental Obsidian_to_Anki block boundary splitting.

    Preserves LaTeX math and multi-line content verbatim apart from neutralizing standalone
    `START` / `END` delimiter lines (and leading `Back:` lines inside card fronts).
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return ""

    out_lines: list[str] = []
    for line in normalized.split("\n"):
        stripped = line.strip()
        if stripped == "START":
            out_lines.append(line.replace("START", "[START]", 1))
        elif stripped == "END":
            out_lines.append(line.replace("END", "[END]", 1))
        elif is_front and _FRONT_BACK_PREFIX_RE.match(line):
            out_lines.append(_FRONT_BACK_PREFIX_RE.sub(r"\1Back\\:\2", line, count=1))
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def format_deck_markdown(
    *,
    deck: LectureDeck,
    deck_name: str,
    deck_mode: Literal["subdeck", "flat"] = "subdeck",
    slide_images: dict[int, str] | None = None,
) -> str:
    """Render a LectureDeck into minimal Obsidian_to_Anki START/END Markdown."""
    pdf_stem = Path(deck.source_pdf).stem
    target_deck = derive_target_deck(deck_name, pdf_stem, deck_mode)
    file_tags = derive_file_tags(deck_name, pdf_stem, deck_mode)
    images_map = slide_images or {}

    lines: list[str] = [f"TARGET DECK: {target_deck}"]
    if file_tags:
        lines.append(f"FILE TAGS: {' '.join(file_tags)}")

    for card in deck.cards:
        front = sanitize_card_text(card.front, is_front=True)
        back = sanitize_card_text(card.back, is_front=False)

        lines.append("")
        lines.append("START")
        lines.append("Basic")
        lines.append(front)
        lines.append(f"Back: {back}")

        if card.needs_slide_image and card.slide_page in images_map:
            lines.append("")
            lines.append(f"![[{images_map[card.slide_page]}]]")

        lines.append("")
        lines.append(f"*(Slide {card.slide_page})*")
        if card.tags:
            lines.append(f"Tags: {' '.join(card.tags)}")
        lines.append("END")

    return "\n".join(lines) + "\n"


def has_obsidian_to_anki_ids(path: Path) -> bool:
    """Return True if an existing Markdown file contains `<!--ID:...-->` sync tags."""
    if not path.is_file():
        return False
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return bool(ANKI_ID_RE.search(content))


def _create_backup(existing_path: Path) -> Path:
    """Create a non-clobbering `<name>.md.<timestamp>.bak` backup copy."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = existing_path.parent / f"{existing_path.name}.{timestamp}.bak"
    counter = 1
    while candidate.exists():
        candidate = existing_path.parent / f"{existing_path.name}.{timestamp}_{counter}.bak"
        counter += 1
    shutil.copy2(existing_path, candidate)
    return candidate


def write_markdown_safely(
    output_path: Path,
    content: str,
    *,
    force: bool = False,
) -> tuple[Path, Path | None]:
    """Atomically write Markdown to `output_path`, backing up Anki IDs before overwrite."""
    if output_path.exists() and not force:
        raise FileExistsError(f"Output Markdown file already exists: {output_path}")

    backup_path: Path | None = None
    if output_path.exists() and has_obsidian_to_anki_ids(output_path):
        backup_path = _create_backup(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.stem}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
        os.replace(tmp_path, output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return output_path, backup_path
