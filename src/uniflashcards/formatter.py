"""Standard Markdown flashcard formatter, parser, surgical ID patcher, and backup safety."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import unicodedata
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from uniflashcards.models import LectureDeck


ANKI_ID_RE = re.compile(r"<!--\s*ID:\s*(\d+)\s*-->")

_TAG_INVALID_RE = re.compile(r"[^\w]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")
_LESSON_STEM_RE = re.compile(
    r"^(?:lecture|lesson|week|ch|chapter)?[\s_-]*(\d{1,3})(?:[\s_-]+(.*))?$",
    re.IGNORECASE,
)
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_CARD_SEPARATOR_RE = re.compile(r"^\s*---\s*$")
_FRONT_HEADING_RE = re.compile(r"^\s*###\s+Front\s*$", re.IGNORECASE)
_BACK_HEADING_RE = re.compile(r"^\s*###\s+Back\s*$", re.IGNORECASE)
_DEMOTABLE_HEADING_RE = re.compile(r"^(\s*)###(\s+(?:Front|Back)\s*)$", re.IGNORECASE)
_BODY_TAGS_PREFIX_RE = re.compile(r"^(\s*Tags):(.*)$", re.IGNORECASE)
_CARD_TAGS_LINE_RE = re.compile(r"^\s*Tags:\s*(.*)$", re.IGNORECASE)


class MarkdownParseError(ValueError):
    """Raised when a local flashcard Markdown file cannot be parsed cleanly."""


@dataclass(frozen=True)
class ParsedCard:
    """A single flashcard block parsed from a local Markdown file."""

    index: int
    note_id: int | None
    front_md: str
    back_md: str
    tags: list[str]
    front_heading_line: int
    id_line: int | None = None


@dataclass(frozen=True)
class ParsedDeckFile:
    """Complete parsed representation of a local flashcard Markdown file."""

    path: Path | None
    deck: str
    file_tags: list[str]
    note_type: str | None
    cards: list[ParsedCard]


def sanitize_tag(value: str) -> str:
    """Convert a string into a safe lowercase underscore-separated Anki tag token."""
    cleaned = unicodedata.normalize("NFC", value).strip().lstrip("#").lower()
    cleaned = _TAG_INVALID_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_")
    return cleaned


def _normalize_tag_list(raw_tags: Any) -> list[str]:
    """Normalize a YAML list or whitespace/comma-separated string into unique tag tokens."""
    if raw_tags is None:
        return []
    if isinstance(raw_tags, str):
        raw_items = re.split(r"[\s,]+", raw_tags)
    elif isinstance(raw_tags, (list, tuple)):
        raw_items = [str(item) for item in raw_tags]
    else:
        raise MarkdownParseError("Tags must be a list of strings or a string.")

    tags: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        tag = sanitize_tag(item)
        if tag and tag not in seen:
            seen.add(tag)
            tags.append(tag)
    return tags


def _clean_deck_part(value: str) -> str:
    cleaned = value.strip().replace("::", "_")
    return cleaned or "Flashcards"


def derive_target_deck(
    deck: str,
    pdf_stem: str,
    deck_mode: Literal["subdeck", "flat"],
) -> str:
    """Derive the target Anki deck string for subdeck (`Course::Lesson`) or flat (`Course`) mode."""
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
    """Derive file-level tags from the course deck name and lecture filename stem."""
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


def _update_fence_state(
    line: str,
    active_fence: tuple[str, int] | None,
) -> tuple[str, int] | None:
    """Track CommonMark fenced code block state across lines."""
    if active_fence is None:
        match = _FENCE_OPEN_RE.match(line)
        if not match:
            return None
        marker = match.group(1)
        info = match.group(2)
        if marker[0] == "`" and "`" in info:
            return None
        return (marker[0], len(marker))

    fence_char, fence_len = active_fence
    if re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
        return None
    return active_fence


def sanitize_card_text(text: str, *, is_front: bool = False) -> str:
    """Normalize line endings and neutralize block delimiters outside fenced code blocks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return ""

    out_lines: list[str] = []
    active_fence: tuple[str, int] | None = None
    for line in normalized.split("\n"):
        if active_fence is None:
            next_fence = _update_fence_state(line, active_fence)
            if next_fence is not None:
                active_fence = next_fence
                out_lines.append(line)
                continue

            if line.strip() == "---":
                out_lines.append(line.replace("---", "***", 1))
            elif _DEMOTABLE_HEADING_RE.match(line):
                out_lines.append(_DEMOTABLE_HEADING_RE.sub(r"\1####\2", line, count=1))
            elif not is_front and _BODY_TAGS_PREFIX_RE.match(line):
                out_lines.append(_BODY_TAGS_PREFIX_RE.sub(r"\1\\:\2", line, count=1))
            else:
                out_lines.append(line)
        else:
            active_fence = _update_fence_state(line, active_fence)
            out_lines.append(line)

    return "\n".join(out_lines)


def format_deck_markdown(
    *,
    deck: LectureDeck,
    deck_name: str,
    deck_mode: Literal["subdeck", "flat"] = "subdeck",
    slide_images: dict[int, str] | None = None,
    include_tags: bool = True,
) -> str:
    """Render a LectureDeck into clean standard Markdown with YAML frontmatter."""
    pdf_stem = Path(deck.source_pdf).stem
    target_deck = derive_target_deck(deck_name, pdf_stem, deck_mode)
    file_tags = derive_file_tags(deck_name, pdf_stem, deck_mode) if include_tags else []
    images_map = slide_images or {}

    frontmatter: dict[str, Any] = {"deck": target_deck}
    if include_tags and file_tags:
        frontmatter["tags"] = file_tags
    yaml_text = yaml.safe_dump(frontmatter, sort_keys=False, allow_unicode=True).rstrip("\n")
    frontmatter_block = f"---\n{yaml_text}\n---"

    if not deck.cards:
        return frontmatter_block + "\n"

    card_blocks: list[str] = []
    for card in deck.cards:
        front = sanitize_card_text(card.front, is_front=True)
        back = sanitize_card_text(card.back, is_front=False)

        parts: list[str] = [
            "### Front",
            front,
            "### Back",
            back,
        ]
        if card.needs_slide_image and card.slide_page in images_map:
            encoded_ref = urllib.parse.quote(images_map[card.slide_page], safe="/._-:")
            parts.append(f"![Slide {card.slide_page}]({encoded_ref})")

        parts.append(f"*(Slide {card.slide_page})*")
        if include_tags and card.tags:
            parts.append(f"Tags: {' '.join(card.tags)}")
        card_blocks.append("\n\n".join(parts))

    return frontmatter_block + "\n\n" + "\n\n---\n\n".join(card_blocks) + "\n"


def _parse_frontmatter(lines: list[str], label: str) -> tuple[dict[str, Any], int]:
    """Parse YAML frontmatter starting on line 0 and return `(data, next_line_index)`."""
    if not lines or lines[0].strip() != "---":
        raise MarkdownParseError(
            f"{label}: Expected YAML frontmatter starting with '---' on line 1."
        )

    close_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            close_idx = idx
            break
    if close_idx is None:
        raise MarkdownParseError(f"{label}: Unterminated YAML frontmatter (missing closing '---').")

    yaml_text = "\n".join(lines[1:close_idx])
    try:
        loaded = yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise MarkdownParseError(f"{label}: Invalid YAML frontmatter: {exc}") from exc

    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise MarkdownParseError(f"{label}: YAML frontmatter must be a mapping.")

    return loaded, close_idx + 1


def _split_card_blocks(lines: list[str], start_idx: int) -> list[list[tuple[int, str]]]:
    """Split body lines into card blocks at top-level `---` lines outside fenced code blocks."""
    blocks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    active_fence: tuple[str, int] | None = None

    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        if active_fence is None and _CARD_SEPARATOR_RE.match(line):
            blocks.append(current)
            current = []
            continue
        current.append((idx, line))
        active_fence = _update_fence_state(line, active_fence)

    blocks.append(current)
    return [block for block in blocks if any(line.strip() for _, line in block)]


def _parse_single_card_block(
    block: list[tuple[int, str]],
    card_index: int,
    label: str,
) -> ParsedCard:
    """Parse a single `### Front` / `### Back` card block into a ParsedCard."""
    note_id: int | None = None
    id_line: int | None = None
    front_heading_line: int | None = None
    back_heading_line: int | None = None
    cleaned_entries: list[tuple[int, str]] = []
    active_fence: tuple[str, int] | None = None

    for line_no, line in block:
        in_fence = active_fence is not None
        next_fence = _update_fence_state(line, active_fence)

        cleaned_line = line
        if not in_fence:
            matches = list(ANKI_ID_RE.finditer(line))
            if matches:
                if len(matches) > 1 or note_id is not None:
                    raise MarkdownParseError(
                        f"{label}: Card #{card_index + 1} contains multiple <!--ID:...--> tags."
                    )
                note_id = int(matches[0].group(1))
                id_line = line_no
                cleaned_line = ANKI_ID_RE.sub("", line)
                if not cleaned_line.strip():
                    active_fence = next_fence
                    continue

            if _FRONT_HEADING_RE.match(cleaned_line):
                if front_heading_line is not None:
                    raise MarkdownParseError(
                        f"{label}: Card #{card_index + 1} has multiple '### Front' headings "
                        "(missing '---' separator?)."
                    )
                front_heading_line = line_no
            elif _BACK_HEADING_RE.match(cleaned_line):
                if back_heading_line is not None:
                    raise MarkdownParseError(
                        f"{label}: Card #{card_index + 1} has multiple '### Back' headings "
                        "(missing '---' separator?)."
                    )
                back_heading_line = line_no

        cleaned_entries.append((line_no, cleaned_line))
        active_fence = next_fence

    if front_heading_line is None or back_heading_line is None:
        raise MarkdownParseError(
            f"{label}: Card #{card_index + 1} must contain both '### Front' and '### Back' headings."
        )
    if back_heading_line < front_heading_line:
        raise MarkdownParseError(
            f"{label}: Card #{card_index + 1} has '### Back' before '### Front'."
        )

    stray_before_front = [
        line for ln, line in cleaned_entries if ln < front_heading_line and line.strip()
    ]
    if stray_before_front:
        raise MarkdownParseError(
            f"{label}: Card #{card_index + 1} has unexpected content before '### Front'."
        )

    front_lines = [
        line for ln, line in cleaned_entries if front_heading_line < ln < back_heading_line
    ]
    back_entries = [(ln, line) for ln, line in cleaned_entries if ln > back_heading_line]

    # Compute code-fence state across back_entries so trailing `Tags:` inside code is never stripped.
    back_fence_states: list[bool] = []
    back_fence: tuple[str, int] | None = None
    for _, line in back_entries:
        in_fence = back_fence is not None
        back_fence_states.append(in_fence)
        back_fence = _update_fence_state(line, back_fence)

    card_tags: list[str] = []
    for pos in range(len(back_entries) - 1, -1, -1):
        _, line = back_entries[pos]
        if not line.strip():
            continue
        if not back_fence_states[pos]:
            tag_match = _CARD_TAGS_LINE_RE.match(line)
            if tag_match:
                card_tags = _normalize_tag_list(tag_match.group(1))
                back_entries.pop(pos)
        break

    front_md = "\n".join(front_lines).strip()
    back_md = "\n".join(line for _, line in back_entries).strip()
    if not front_md:
        raise MarkdownParseError(f"{label}: Card #{card_index + 1} has an empty '### Front' section.")
    if not back_md:
        raise MarkdownParseError(f"{label}: Card #{card_index + 1} has an empty '### Back' section.")

    return ParsedCard(
        index=card_index,
        note_id=note_id,
        front_md=front_md,
        back_md=back_md,
        tags=card_tags,
        front_heading_line=front_heading_line,
        id_line=id_line,
    )


def parse_markdown_text(text: str, *, source_path: Path | None = None) -> ParsedDeckFile:
    """Parse standard flashcard Markdown text into structured frontmatter and cards."""
    label = str(source_path) if source_path is not None else "<markdown>"
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    fm, body_start = _parse_frontmatter(lines, label)
    raw_deck = fm.get("deck")
    if not isinstance(raw_deck, str) or not raw_deck.strip():
        raise MarkdownParseError(f"{label}: Frontmatter must define a non-empty 'deck' string.")
    deck = raw_deck.strip()

    try:
        file_tags = _normalize_tag_list(fm.get("tags"))
    except MarkdownParseError as exc:
        raise MarkdownParseError(f"{label}: Frontmatter {exc}") from exc

    raw_note_type = fm.get("note_type")
    if raw_note_type is None:
        note_type: str | None = None
    elif isinstance(raw_note_type, str) and raw_note_type.strip():
        note_type = raw_note_type.strip()
    else:
        raise MarkdownParseError(f"{label}: Frontmatter 'note_type' must be a non-empty string.")

    raw_blocks = _split_card_blocks(lines, body_start)
    cards: list[ParsedCard] = []
    seen_ids: dict[int, int] = {}

    for idx, block in enumerate(raw_blocks):
        card = _parse_single_card_block(block, idx, label)
        if card.note_id is not None:
            if card.note_id in seen_ids:
                raise MarkdownParseError(
                    f"{label}: Duplicate Anki note ID {card.note_id} in card "
                    f"#{seen_ids[card.note_id] + 1} and card #{idx + 1}."
                )
            seen_ids[card.note_id] = idx
        cards.append(card)

    return ParsedDeckFile(
        path=source_path,
        deck=deck,
        file_tags=file_tags,
        note_type=note_type,
        cards=cards,
    )


def parse_markdown_file(md_path: Path) -> ParsedDeckFile:
    """Read and parse a local flashcard Markdown file."""
    text = md_path.read_text(encoding="utf-8")
    return parse_markdown_text(text, source_path=md_path)


def _atomic_write_text(output_path: Path, content: str, *, newline: str = "\n") -> None:
    """Atomically write text content to `output_path` via temp file + os.replace."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.stem}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as handle:
            handle.write(content)
            handle.flush()
        os.replace(tmp_path, output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def patch_markdown_card_ids(
    md_path: Path,
    card_id_updates: dict[int, int],
    *,
    parsed: ParsedDeckFile | None = None,
) -> bool:
    """Surgically insert or update `<!--ID:...-->` comments without altering user formatting."""
    if not card_id_updates:
        return False

    with md_path.open("r", encoding="utf-8", newline="") as handle:
        raw_text = handle.read()

    parsed_doc = parsed if parsed is not None else parse_markdown_text(raw_text, source_path=md_path)
    line_ending = "\r\n" if "\r\n" in raw_text else "\n"
    had_trailing_newline = raw_text.endswith(("\n", "\r"))
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    if had_trailing_newline and lines and lines[-1] == "":
        lines.pop()

    cards_by_index = {card.index: card for card in parsed_doc.cards}
    operations: list[tuple[int, str, int]] = []
    for card_index, new_id in card_id_updates.items():
        if card_index not in cards_by_index:
            raise ValueError(f"Card index {card_index} out of range for {md_path}")
        card = cards_by_index[card_index]
        if card.id_line is not None:
            operations.append((card.id_line, "replace", new_id))
        else:
            operations.append((card.front_heading_line, "insert", new_id))

    # Apply in reverse line order so earlier line insertions never shift pending targets.
    operations.sort(key=lambda item: item[0], reverse=True)
    for target_line, mode, new_id in operations:
        id_comment = f"<!--ID:{new_id}-->"
        if mode == "replace":
            lines[target_line] = ANKI_ID_RE.sub(id_comment, lines[target_line], count=1)
        else:
            lines.insert(target_line, id_comment)

    new_content = line_ending.join(lines) + (line_ending if had_trailing_newline else "")
    _atomic_write_text(md_path, new_content, newline="")
    return True


def has_anki_ids(path: Path) -> bool:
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
    if output_path.exists() and has_anki_ids(output_path):
        backup_path = _create_backup(output_path)

    _atomic_write_text(output_path, content, newline="\n")
    return output_path, backup_path
