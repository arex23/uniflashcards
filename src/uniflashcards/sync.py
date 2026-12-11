"""Markdown-to-Anki HTML rendering and direct AnkiConnect synchronization."""

from __future__ import annotations

import html
import re
import threading
import time
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

from uniflashcards.anki_connect import (
    AnkiConnectClient,
    AnkiConnectError,
    AnkiConnectionError,
    ensure_anki_connected,
)
from uniflashcards.cache import FlashcardCache, compute_file_sha256
from uniflashcards.config import ResolvedSyncConfig
from uniflashcards.formatter import (
    ParsedDeckFile,
    parse_markdown_file,
    patch_markdown_card_ids,
)
from uniflashcards.models import SyncFileResult, SyncFileStatus, SyncSummary
from uniflashcards.pdf_utils import sanitize_filename_part


@dataclass(frozen=True)
class MediaAsset:
    """A local image asset referenced by a flashcard that needs uploading to Anki."""

    source_path: Path
    anki_filename: str


@dataclass(frozen=True)
class SyncEvent:
    """Progress or status event emitted during Anki synchronization."""

    kind: str  # sync_started | anki_launching | anki_connected | file_started | file_finished | sync_finished
    md_path: Path | None = None
    message: str = ""
    total_files: int = 0
    result: SyncFileResult | None = None
    summary: SyncSummary | None = None


SyncEventCallback = Callable[[SyncEvent], None]

_EXTERNAL_SRC_RE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)
_CODE_SPAN_RE = re.compile(
    r"(?:^|\n)[ \t]*(`{3,}|~{3,})[^\n]*\n(?:[\s\S]*?\n)?[ \t]*\1[ \t]*(?=\n|$)"
    r"|(`+)(?!`)(?:(?!\2)[\s\S])+?\2"
)
_MATH_SPAN_RE = re.compile(
    r"(?P<escaped_dollar>\\\$)"
    r"|(?P<anki_display>\\\[([\s\S]+?)\\\])"
    r"|(?P<anki_inline>\\\(([\s\S]+?)\\\))"
    r"|(?P<display_math>\$\$([\s\S]+?)\$\$)"
    r"|(?P<inline_math>(?<!\\)\$(?!\s)(?!\$)([^\n$]+?(?<!\s)(?<!\\))\$(?!\d))"
)

_MD_RENDERER = (
    MarkdownIt("commonmark", {"html": True, "breaks": True, "xhtmlOut": False})
    .enable("table")
    .enable("strikethrough")
)


def _walk_tokens(tokens: list[Token]) -> list[Token]:
    """Flatten a markdown-it token tree in depth-first order."""
    collected: list[Token] = []
    for tok in tokens:
        collected.append(tok)
        if tok.children:
            collected.extend(_walk_tokens(tok.children))
    return collected


def _protect_math_and_code(md_text: str) -> tuple[str, dict[str, str]]:
    """Protect LaTeX math spans from Markdown parsing while keeping code spans untouched."""
    code_placeholders: dict[str, str] = {}
    code_counter = 0

    def _replace_code(match: re.Match[str]) -> str:
        nonlocal code_counter
        token = f"UNIFLASHCODE{code_counter}END"
        code_counter += 1
        code_placeholders[token] = match.group(0)
        return token

    without_code = _CODE_SPAN_RE.sub(_replace_code, md_text)

    math_placeholders: dict[str, str] = {}
    math_counter = 0

    def _replace_math(match: re.Match[str]) -> str:
        nonlocal math_counter
        if match.group("escaped_dollar") is not None:
            return match.group(0)

        if match.group("anki_display") is not None:
            inner = match.group(3)
            rendered = f"\\[{html.escape(inner, quote=False)}\\]"
        elif match.group("anki_inline") is not None:
            inner = match.group(5)
            rendered = f"\\({html.escape(inner, quote=False)}\\)"
        elif match.group("display_math") is not None:
            inner = match.group(7)
            rendered = f"\\[{html.escape(inner, quote=False)}\\]"
        else:
            inner = match.group(9)
            rendered = f"\\({html.escape(inner, quote=False)}\\)"

        token = f"UNIFLASHMATH{math_counter}END"
        math_counter += 1
        math_placeholders[token] = rendered
        return token

    protected = _MATH_SPAN_RE.sub(_replace_math, without_code)
    for token_key, code_src in code_placeholders.items():
        protected = protected.replace(token_key, code_src)
    return protected, math_placeholders


def render_markdown_for_anki(
    md_text: str,
    *,
    md_dir: Path,
    attachments_dir: Path | None = None,
) -> tuple[str, list[MediaAsset], list[str]]:
    """Convert card Markdown (with LaTeX and local images) into Anki-ready HTML."""
    protected_text, placeholders = _protect_math_and_code(md_text)
    tokens = _MD_RENDERER.parse(protected_text)

    assets: list[MediaAsset] = []
    warnings: list[str] = []

    for token in _walk_tokens(tokens):
        if token.type != "image":
            continue
        src = token.attrGet("src") or ""
        if not src or _EXTERNAL_SRC_RE.match(src):
            continue

        unquoted = urllib.parse.unquote(src)
        raw_path = Path(unquoted)
        candidate = raw_path if raw_path.is_absolute() else (md_dir / raw_path)
        if not candidate.is_file() and attachments_dir is not None:
            fallback_candidate = attachments_dir / raw_path.name
            if fallback_candidate.is_file():
                candidate = fallback_candidate

        anki_filename = sanitize_filename_part(candidate.stem) + candidate.suffix
        token.attrSet("src", anki_filename)

        if candidate.is_file():
            assets.append(MediaAsset(source_path=candidate.resolve(), anki_filename=anki_filename))
        else:
            warnings.append(f"Missing local image: {src}")

    html_out = _MD_RENDERER.renderer.render(tokens, _MD_RENDERER.options, {})
    for token_key, math_html in placeholders.items():
        html_out = html_out.replace(token_key, math_html)

    html_out = html_out.strip()
    if (
        html_out.startswith("<p>")
        and html_out.endswith("</p>")
        and html_out.count("<p>") == 1
        and html_out.count("</p>") == 1
    ):
        html_out = html_out[3:-4]

    return html_out, assets, warnings


def discover_markdown_files(target_path: Path) -> list[Path]:
    """Discover a single `.md` file or all direct `.md` children inside a course folder."""
    if not target_path.exists():
        raise FileNotFoundError(f"Sync target does not exist: {target_path}")
    if target_path.is_file():
        if target_path.suffix.lower() != ".md":
            raise ValueError(f"Sync target must be a .md file or directory: {target_path}")
        return [target_path]
    if target_path.is_dir():
        return sorted(
            (
                p
                for p in target_path.iterdir()
                if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".md"
            ),
            key=lambda p: p.name.lower(),
        )
    raise FileNotFoundError(f"Sync target is neither a file nor directory: {target_path}")


def _merge_tags(file_tags: list[str], card_tags: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for tag in [*file_tags, *card_tags]:
        low = tag.lower()
        if tag and low not in seen:
            seen.add(low)
            merged.append(tag)
    return merged


@dataclass(frozen=True)
class _RenderedCard:
    index: int
    note_id: int | None
    front_html: str
    back_html: str
    tags: list[str]


@dataclass(frozen=True)
class _NoteDiff:
    fields_changed: bool
    tags_to_add: list[str]
    tags_to_remove: list[str]
    cards_to_move: list[int]

    @property
    def any_changed(self) -> bool:
        return self.fields_changed or bool(self.tags_to_add or self.tags_to_remove or self.cards_to_move)


def _compute_note_diff(
    card: _RenderedCard,
    info: dict[str, Any],
    *,
    deck: str,
    front_field: str,
    back_field: str,
    card_deck_map: dict[int, str],
) -> _NoteDiff:
    fields_dict = info.get("fields", {})
    current_front = str(fields_dict.get(front_field, {}).get("value", ""))
    current_back = str(fields_dict.get(back_field, {}).get("value", ""))
    fields_changed = current_front != card.front_html or current_back != card.back_html

    existing_tags = [str(tag) for tag in info.get("tags", [])]
    existing_lower = {tag.lower(): tag for tag in existing_tags}
    desired_lower = {tag.lower(): tag for tag in card.tags}
    tags_to_add = [orig for low, orig in desired_lower.items() if low not in existing_lower]
    tags_to_remove = [orig for low, orig in existing_lower.items() if low not in desired_lower]

    note_card_ids = [int(cid) for cid in info.get("cards", [])]
    cards_to_move = [cid for cid in note_card_ids if card_deck_map.get(cid) != deck]

    return _NoteDiff(
        fields_changed=fields_changed,
        tags_to_add=tags_to_add,
        tags_to_remove=tags_to_remove,
        cards_to_move=cards_to_move,
    )


def _render_file_cards(
    parsed: ParsedDeckFile,
    md_path: Path,
    attachments_dir: Path,
) -> tuple[list[_RenderedCard], dict[tuple[str, Path], MediaAsset], list[str]]:
    rendered_cards: list[_RenderedCard] = []
    unique_assets: dict[tuple[str, Path], MediaAsset] = {}
    warnings: list[str] = []

    for card in parsed.cards:
        front_html, f_assets, f_warn = render_markdown_for_anki(
            card.front_md,
            md_dir=md_path.parent,
            attachments_dir=attachments_dir,
        )
        back_html, b_assets, b_warn = render_markdown_for_anki(
            card.back_md,
            md_dir=md_path.parent,
            attachments_dir=attachments_dir,
        )
        warnings.extend(f_warn)
        warnings.extend(b_warn)
        for asset in [*f_assets, *b_assets]:
            unique_assets[(asset.anki_filename, asset.source_path)] = asset

        rendered_cards.append(
            _RenderedCard(
                index=card.index,
                note_id=card.note_id,
                front_html=front_html,
                back_html=back_html,
                tags=_merge_tags(parsed.file_tags, card.tags),
            )
        )

    return rendered_cards, unique_assets, warnings


def sync_markdown_files(
    md_files: list[Path],
    config: ResolvedSyncConfig,
    *,
    client: AnkiConnectClient | None = None,
    on_event: SyncEventCallback | None = None,
) -> SyncSummary:
    """Sync a list of local Markdown flashcard files directly to Anki via AnkiConnect."""
    run_start = time.perf_counter()
    emit_lock = threading.Lock()

    def _emit(event: SyncEvent) -> None:
        if on_event is None:
            return
        with emit_lock:
            on_event(event)

    _emit(SyncEvent(kind="sync_started", total_files=len(md_files)))
    if not md_files:
        summary = SyncSummary.from_results([], elapsed_seconds=time.perf_counter() - run_start)
        _emit(SyncEvent(kind="sync_finished", summary=summary))
        return summary

    anki_client = client or AnkiConnectClient(
        config.anki_connect_url,
        api_key=config.anki_connect_api_key,
    )

    offline_dry_run = False
    anki_launched = False
    if config.dry_run:
        if anki_client.ping():
            _emit(
                SyncEvent(
                    kind="anki_connected",
                    message=f"Connected to AnkiConnect at {anki_client.url}",
                )
            )
        else:
            offline_dry_run = True
    else:
        if not anki_client.ping() and config.auto_launch_anki:
            _emit(
                SyncEvent(
                    kind="anki_launching",
                    message=f"Launching Anki and waiting for AnkiConnect at {anki_client.url}...",
                )
            )
        anki_launched = ensure_anki_connected(
            anki_client,
            auto_launch=config.auto_launch_anki,
            anki_cmd=config.anki_cmd,
        )
        _emit(
            SyncEvent(
                kind="anki_connected",
                message=f"Connected to AnkiConnect at {anki_client.url}",
            )
        )

    manifest_exists = (config.cache_dir / "manifest.sqlite").is_file()
    cache: FlashcardCache | None = (
        FlashcardCache(config.cache_dir) if (not config.dry_run or manifest_exists) else None
    )

    available_models: list[str] | None = None
    validated_models: dict[str, list[str]] = {}

    def _ensure_note_type_valid(note_type: str) -> None:
        nonlocal available_models
        if note_type in validated_models:
            return
        if available_models is None:
            available_models = anki_client.model_names()
        if note_type not in available_models:
            avail_text = ", ".join(available_models) or "(none)"
            raise AnkiConnectError(
                f"Anki note type '{note_type}' not found. Available note types: {avail_text}"
            )
        fields = anki_client.model_field_names(note_type)
        missing = [
            f for f in (config.anki_front_field, config.anki_back_field) if f not in fields
        ]
        if missing:
            raise AnkiConnectError(
                f"Anki note type '{note_type}' is missing field(s) {', '.join(missing)}. "
                f"Available fields: {', '.join(fields) or '(none)'}"
            )
        validated_models[note_type] = fields

    created_decks: set[str] = set()
    uploaded_media: set[tuple[str, Path]] = set()
    results: list[SyncFileResult] = []
    any_mutated = False

    if not offline_dry_run:
        _ensure_note_type_valid(config.anki_note_type)

    def _pending_media_uploads(
        file_assets: dict[tuple[str, Path], MediaAsset],
    ) -> list[tuple[tuple[str, Path], MediaAsset, str]]:
        pending: list[tuple[tuple[str, Path], MediaAsset, str]] = []
        for key, asset in file_assets.items():
            if key in uploaded_media:
                continue
            uploaded_media.add(key)
            asset_sha = compute_file_sha256(asset.source_path)
            cached_sha = (
                cache.get_synced_media_sha256(asset.anki_filename)
                if cache is not None
                else None
            )
            if cached_sha != asset_sha:
                pending.append((key, asset, asset_sha))
        return pending

    for md_path in md_files:
        file_start = time.perf_counter()
        _emit(SyncEvent(kind="file_started", md_path=md_path))
        result: SyncFileResult | None = None
        try:
            parsed = parse_markdown_file(md_path)
            effective_note_type = parsed.note_type or config.anki_note_type
            if not offline_dry_run:
                _ensure_note_type_valid(effective_note_type)

            rendered_cards, file_assets, warnings = _render_file_cards(
                parsed,
                md_path,
                config.attachments_dir,
            )

            previously_synced_ids = (
                cache.get_synced_note_ids(md_path) if cache is not None else set()
            )
            current_ids = {card.note_id for card in rendered_cards if card.note_id is not None}
            removed_candidates = sorted(previously_synced_ids - current_ids)
            removed_ids = removed_candidates if config.delete_removed_cards else []

            pending_media = _pending_media_uploads(file_assets)

            if offline_dry_run:
                added_count = sum(1 for card in rendered_cards if card.note_id is None)
                updated_count = sum(1 for card in rendered_cards if card.note_id is not None)
                result = SyncFileResult(
                    md_path=md_path,
                    deck=parsed.deck,
                    status=SyncFileStatus.DRY_RUN,
                    added=added_count,
                    updated=updated_count,
                    unchanged=0,
                    deleted=len(removed_ids),
                    media_uploaded=len(pending_media),
                    warnings=warnings,
                    elapsed_seconds=time.perf_counter() - file_start,
                )
            else:
                query_ids = sorted(current_ids | set(removed_candidates))
                raw_notes = anki_client.notes_info(query_ids)
                existing_info_map: dict[int, dict[str, Any]] = {}
                for info in raw_notes:
                    if isinstance(info, dict) and info.get("noteId") is not None:
                        existing_info_map[int(info["noteId"])] = info

                anki_card_ids: list[int] = []
                for nid in current_ids:
                    info = existing_info_map.get(nid)
                    if info is not None:
                        anki_card_ids.extend(int(cid) for cid in info.get("cards", []))
                raw_cards = anki_client.cards_info(anki_card_ids)
                card_deck_map: dict[int, str] = {
                    int(card_info["cardId"]): str(card_info.get("deckName", ""))
                    for card_info in raw_cards
                    if isinstance(card_info, dict) and card_info.get("cardId") is not None
                }

                if config.dry_run:
                    added_count = 0
                    updated_count = 0
                    unchanged_count = 0

                    for card in rendered_cards:
                        if card.note_id is None or card.note_id not in existing_info_map:
                            if card.note_id is not None:
                                warnings.append(
                                    f"Note ID {card.note_id} not found in Anki; card #{card.index + 1} would be recreated."
                                )
                            added_count += 1
                        else:
                            diff = _compute_note_diff(
                                card,
                                existing_info_map[card.note_id],
                                deck=parsed.deck,
                                front_field=config.anki_front_field,
                                back_field=config.anki_back_field,
                                card_deck_map=card_deck_map,
                            )
                            if diff.any_changed:
                                updated_count += 1
                            else:
                                unchanged_count += 1

                    existing_removed_count = sum(
                        1 for nid in removed_ids if nid in existing_info_map
                    )
                    result = SyncFileResult(
                        md_path=md_path,
                        deck=parsed.deck,
                        status=SyncFileStatus.DRY_RUN,
                        added=added_count,
                        updated=updated_count,
                        unchanged=unchanged_count,
                        deleted=existing_removed_count,
                        media_uploaded=len(pending_media),
                        warnings=warnings,
                        elapsed_seconds=time.perf_counter() - file_start,
                    )
                else:
                    if parsed.deck not in created_decks:
                        anki_client.create_deck(parsed.deck)
                        created_decks.add(parsed.deck)

                    assert cache is not None
                    media_uploaded = 0
                    for _key, asset, asset_sha in pending_media:
                        anki_client.store_media_file(
                            asset.anki_filename,
                            asset.source_path.read_bytes(),
                        )
                        cache.record_synced_media(
                            asset.anki_filename,
                            asset_sha,
                            asset.source_path,
                        )
                        media_uploaded += 1

                    added_count = 0
                    updated_count = 0
                    unchanged_count = 0
                    id_updates: dict[int, int] = {}
                    final_note_ids: set[int] = set()

                    for card in rendered_cards:
                        fields_payload = {
                            config.anki_front_field: card.front_html,
                            config.anki_back_field: card.back_html,
                        }
                        if card.note_id is None or card.note_id not in existing_info_map:
                            if card.note_id is not None:
                                warnings.append(
                                    f"Note ID {card.note_id} not found in Anki; recreated card #{card.index + 1}."
                                )
                            new_id = anki_client.add_note(
                                deck_name=parsed.deck,
                                model_name=effective_note_type,
                                fields=fields_payload,
                                tags=card.tags,
                            )
                            id_updates[card.index] = new_id
                            final_note_ids.add(new_id)
                            added_count += 1
                        else:
                            final_note_ids.add(card.note_id)
                            diff = _compute_note_diff(
                                card,
                                existing_info_map[card.note_id],
                                deck=parsed.deck,
                                front_field=config.anki_front_field,
                                back_field=config.anki_back_field,
                                card_deck_map=card_deck_map,
                            )
                            if diff.fields_changed:
                                anki_client.update_note_fields(card.note_id, fields_payload)
                            if diff.tags_to_add:
                                anki_client.add_tags([card.note_id], diff.tags_to_add)
                            if diff.tags_to_remove:
                                anki_client.remove_tags([card.note_id], diff.tags_to_remove)
                            if diff.cards_to_move:
                                anki_client.change_deck(diff.cards_to_move, parsed.deck)
                            if diff.any_changed:
                                updated_count += 1
                            else:
                                unchanged_count += 1

                    existing_removed = [nid for nid in removed_ids if nid in existing_info_map]
                    if existing_removed:
                        anki_client.delete_notes(existing_removed)
                    deleted_count = len(existing_removed)

                    if id_updates:
                        patch_markdown_card_ids(md_path, id_updates, parsed=parsed)

                    assert cache is not None
                    if config.delete_removed_cards:
                        cache.replace_synced_note_ids(md_path, final_note_ids)
                    else:
                        retained = (previously_synced_ids & set(existing_info_map)) | final_note_ids
                        cache.replace_synced_note_ids(md_path, retained)

                    changed_ops = added_count + updated_count + deleted_count + media_uploaded
                    if changed_ops > 0:
                        any_mutated = True
                        status = SyncFileStatus.SYNCED
                    else:
                        status = SyncFileStatus.UNCHANGED

                    result = SyncFileResult(
                        md_path=md_path,
                        deck=parsed.deck,
                        status=status,
                        added=added_count,
                        updated=updated_count,
                        unchanged=unchanged_count,
                        deleted=deleted_count,
                        media_uploaded=media_uploaded,
                        warnings=warnings,
                        elapsed_seconds=time.perf_counter() - file_start,
                    )
        except AnkiConnectionError:
            raise
        except Exception as exc:
            result = SyncFileResult(
                md_path=md_path,
                status=SyncFileStatus.FAILED,
                error=str(exc),
                elapsed_seconds=time.perf_counter() - file_start,
            )
        finally:
            if result is not None:
                results.append(result)
            _emit(SyncEvent(kind="file_finished", md_path=md_path, result=result))

    ankiweb_synced = False
    if not config.dry_run and config.ankiweb_sync and any_mutated:
        anki_client.sync_ankiweb()
        ankiweb_synced = True

    summary = SyncSummary.from_results(
        results,
        elapsed_seconds=time.perf_counter() - run_start,
        anki_launched=anki_launched,
        ankiweb_synced=ankiweb_synced,
        offline_dry_run=offline_dry_run,
    )
    _emit(SyncEvent(kind="sync_finished", summary=summary))
    return summary


def sync_target(
    config: ResolvedSyncConfig,
    *,
    client: AnkiConnectClient | None = None,
    on_event: SyncEventCallback | None = None,
) -> SyncSummary:
    """Discover Markdown files at `config.target_path` and sync them to Anki."""
    md_files = discover_markdown_files(config.target_path)
    return sync_markdown_files(md_files, config, client=client, on_event=on_event)
