"""Tests for Markdown-to-Anki HTML rendering and end-to-end AnkiConnect synchronization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from uniflashcards.anki_connect import AnkiConnectError
from uniflashcards.cache import FlashcardCache
from uniflashcards.config import ResolvedSyncConfig
from uniflashcards.formatter import parse_markdown_file
from uniflashcards.models import SyncFileStatus
from uniflashcards.sync import render_markdown_for_anki, sync_markdown_files, sync_target


class FakeAnkiConnectClient:
    """In-memory AnkiConnect test double supporting full note/card/media/tag/deck state."""

    def __init__(self, *, reachable: bool = True) -> None:
        self.url = "http://127.0.0.1:8765"
        self.reachable = reachable
        self.decks: set[str] = {"Default"}
        self.models: dict[str, list[str]] = {"Basic": ["Front", "Back"]}
        self.notes: dict[int, dict[str, Any]] = {}
        self.cards: dict[int, dict[str, Any]] = {}
        self.media: dict[str, bytes] = {}
        self.calls: list[str] = []
        self.ankiweb_sync_calls = 0
        self._next_note_id = 1000
        self._next_card_id = 5000

    def ping(self, *, timeout: float = 2.0) -> bool:
        return self.reachable

    def model_names(self) -> list[str]:
        self.calls.append("modelNames")
        return list(self.models.keys())

    def model_field_names(self, model_name: str) -> list[str]:
        self.calls.append("modelFieldNames")
        return list(self.models[model_name])

    def create_deck(self, deck_name: str) -> int:
        self.calls.append(f"createDeck:{deck_name}")
        self.decks.add(deck_name)
        return len(self.decks)

    def store_media_file(self, filename: str, data: bytes) -> str:
        self.calls.append(f"storeMediaFile:{filename}")
        self.media[filename] = data
        return filename

    def notes_info(self, note_ids: list[int]) -> list[dict[str, Any]]:
        self.calls.append("notesInfo")
        out: list[dict[str, Any]] = []
        for nid in note_ids:
            note = self.notes.get(nid)
            if note is None:
                out.append({})
            else:
                out.append(
                    {
                        "noteId": nid,
                        "modelName": note["modelName"],
                        "tags": list(note["tags"]),
                        "fields": {
                            k: {"value": v, "order": idx}
                            for idx, (k, v) in enumerate(note["fields"].items())
                        },
                        "cards": list(note["cards"]),
                    }
                )
        return out

    def cards_info(self, card_ids: list[int]) -> list[dict[str, Any]]:
        if not card_ids:
            return []
        self.calls.append("cardsInfo")
        return [dict(self.cards[cid]) for cid in card_ids if cid in self.cards]

    def add_note(
        self,
        *,
        deck_name: str,
        model_name: str,
        fields: dict[str, str],
        tags: list[str],
    ) -> int:
        self.calls.append("addNote")
        self._next_note_id += 1
        self._next_card_id += 1
        nid = self._next_note_id
        cid = self._next_card_id
        self.notes[nid] = {
            "modelName": model_name,
            "fields": dict(fields),
            "tags": list(tags),
            "cards": [cid],
        }
        self.cards[cid] = {"cardId": cid, "deckName": deck_name}
        return nid

    def update_note_fields(self, note_id: int, fields: dict[str, str]) -> None:
        self.calls.append(f"updateNoteFields:{note_id}")
        self.notes[note_id]["fields"].update(fields)

    def add_tags(self, note_ids: list[int], tags: list[str]) -> None:
        self.calls.append(f"addTags:{note_ids}")
        for nid in note_ids:
            existing_low = {t.lower() for t in self.notes[nid]["tags"]}
            for tag in tags:
                if tag.lower() not in existing_low:
                    self.notes[nid]["tags"].append(tag)
                    existing_low.add(tag.lower())

    def remove_tags(self, note_ids: list[int], tags: list[str]) -> None:
        self.calls.append(f"removeTags:{note_ids}")
        remove_low = {t.lower() for t in tags}
        for nid in note_ids:
            self.notes[nid]["tags"] = [
                t for t in self.notes[nid]["tags"] if t.lower() not in remove_low
            ]

    def change_deck(self, card_ids: list[int], deck_name: str) -> None:
        self.calls.append(f"changeDeck:{deck_name}")
        self.decks.add(deck_name)
        for cid in card_ids:
            self.cards[cid]["deckName"] = deck_name

    def delete_notes(self, note_ids: list[int]) -> None:
        self.calls.append(f"deleteNotes:{note_ids}")
        for nid in note_ids:
            note = self.notes.pop(nid, None)
            if note:
                for cid in note["cards"]:
                    self.cards.pop(cid, None)

    def sync_ankiweb(self) -> None:
        self.calls.append("sync")
        self.ankiweb_sync_calls += 1


def _make_sync_config(
    tmp_path: Path,
    target_path: Path,
    *,
    attachments_dir: Path | None = None,
    delete_removed_cards: bool = True,
    ankiweb_sync: bool = False,
    dry_run: bool = False,
) -> ResolvedSyncConfig:
    return ResolvedSyncConfig(
        target_path=target_path,
        attachments_dir=attachments_dir or (target_path.parent if target_path.suffix == ".md" else target_path) / "attachments",
        anki_connect_url="http://127.0.0.1:8765",
        anki_connect_api_key="",
        anki_note_type="Basic",
        anki_front_field="Front",
        anki_back_field="Back",
        auto_launch_anki=False,
        anki_cmd="",
        delete_removed_cards=delete_removed_cards,
        ankiweb_sync=ankiweb_sync,
        dry_run=dry_run,
        cache_dir=tmp_path / "cache",
    )


def test_render_markdown_for_anki_math_code_images_and_blocks(tmp_path: Path) -> None:
    md_dir = tmp_path / "Stats"
    att_dir = md_dir / "attachments"
    att_dir.mkdir(parents=True)
    img_path = att_dir / "Stats Course_slide 04.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nimg")

    # 1. Single paragraph unwrapping + inline math HTML escaping without escaping apostrophe
    html_q, assets_q, warn_q = render_markdown_for_anki(
        "What is $f'(x) < y$ when $a & b$ hold?",
        md_dir=md_dir,
        attachments_dir=att_dir,
    )
    assert html_q == r"What is \(f'(x) &lt; y\) when \(a &amp; b\) hold?"
    assert "&#x27;" not in html_q
    assert not html_q.startswith("<p>")
    assert assets_q == []
    assert warn_q == []

    # 2. Display math matrix + currency untouched + code blocks untouched + existing \(...\)
    complex_md = (
        "Costs $5 to $10, while \\(z > 0\\) and `$raw$` stays code:\n\n"
        "$$\n\\begin{pmatrix} a & b \\\\ c & d \\end{pmatrix}\n$$\n\n"
        "```python\nprice = \"$x < y$\"\n```"
    )
    html_c, _, _ = render_markdown_for_anki(complex_md, md_dir=md_dir, attachments_dir=att_dir)
    assert "$5 to $10" in html_c
    assert r"\(z &gt; 0\)" in html_c
    assert "<code>$raw$</code>" in html_c
    assert "\\[\n\\begin{pmatrix} a &amp; b \\\\ c &amp; d \\end{pmatrix}\n\\]" in html_c
    assert 'price = &quot;$x &lt; y$&quot;' in html_c
    assert "<p>" in html_c  # multi-block keeps <p> tags

    # 3. Local image rewriting + missing image warning + external URL untouched
    img_md = (
        "![Slide 4](attachments/Stats%20Course_slide%2004.png)\n\n"
        "![Missing](attachments/does_not_exist.png)\n\n"
        "![Web](https://example.com/plot.png)"
    )
    html_img, assets_img, warn_img = render_markdown_for_anki(
        img_md, md_dir=md_dir, attachments_dir=att_dir
    )
    assert '<img src="Stats_Course_slide_04.png" alt="Slide 4">' in html_img
    assert '<img src="https://example.com/plot.png" alt="Web">' in html_img
    assert len(assets_img) == 1
    assert assets_img[0].source_path == img_path.resolve()
    assert assets_img[0].anki_filename == "Stats_Course_slide_04.png"
    assert len(warn_img) == 1 and "does_not_exist.png" in warn_img[0]

    # 4. Markdown table & list preserved cleanly
    table_md = "- point 1\n- point 2\n\n| A | B |\n| - | - |\n| 1 | 2 |"
    html_tbl, _, _ = render_markdown_for_anki(table_md, md_dir=md_dir)
    assert "<ul>" in html_tbl and "<table>" in html_tbl


def test_sync_full_lifecycle_edit_delete_recreate_and_idempotency(tmp_path: Path) -> None:
    course_dir = tmp_path / "Epigenomics"
    att_dir = course_dir / "attachments"
    att_dir.mkdir(parents=True)
    slide_png = att_dir / "Epi_01_slide_02.png"
    slide_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    md_path = course_dir / "01_Chromatin.md"
    # Also create a .bak file and a macOS AppleDouble ._ file that must be ignored
    (course_dir / "01_Chromatin.md.20260101_000000.bak").write_text("backup", encoding="utf-8")
    (course_dir / "._01_Chromatin.md").write_bytes(b"\x00\x05\x16\x07appledouble")

    md_path.write_text(
        """---
deck: Epigenomics::01_Chromatin
tags:
- epigenomics
- lesson_01
---

### Front

What neutralizes lysine charge?

### Back

Histone **acetylation** ($K < 1$).

![Slide 2](attachments/Epi_01_slide_02.png)

*(Slide 2)*

Tags: histones

---

### Front

What compacts DNA into heterochromatin?

### Back

H3K9me3 + HP1.

Tags: silencing
""",
        encoding="utf-8",
    )

    client = FakeAnkiConnectClient()
    cfg = _make_sync_config(tmp_path, course_dir, ankiweb_sync=True)

    # 1. Initial upload
    summary1 = sync_target(cfg, client=client)
    assert summary1.total_files == 1
    assert summary1.synced == 1
    assert summary1.total_added == 2
    assert summary1.total_media_uploaded == 1
    assert summary1.ankiweb_synced is True
    assert client.ankiweb_sync_calls == 1
    assert "Epigenomics::01_Chromatin" in client.decks
    assert "Epi_01_slide_02.png" in client.media

    parsed1 = parse_markdown_file(md_path)
    id1, id2 = parsed1.cards[0].note_id, parsed1.cards[1].note_id
    assert id1 is not None and id2 is not None and id1 != id2
    assert client.notes[id1]["tags"] == ["epigenomics", "lesson_01", "histones"]
    assert r"\(K &lt; 1\)" in client.notes[id1]["fields"]["Back"]
    assert '<img src="Epi_01_slide_02.png" alt="Slide 2">' in client.notes[id1]["fields"]["Back"]

    cache = FlashcardCache(cfg.cache_dir)
    assert cache.get_synced_note_ids(md_path) == {id1, id2}

    # 2. Immediate re-sync is idempotent (unchanged, no Anki mutations, no AnkiWeb sync)
    client.calls.clear()
    before_bytes = md_path.read_bytes()
    summary2 = sync_target(cfg, client=client)
    assert summary2.unchanged_files == 1
    assert summary2.total_unchanged == 2
    assert summary2.ankiweb_synced is False
    assert md_path.read_bytes() == before_bytes
    assert not any(c.startswith(("addNote", "updateNoteFields", "deleteNotes", "addTags", "removeTags", "changeDeck")) for c in client.calls)

    # 3. Edit card 1 answer & tags, move deck, delete card 2, add card 3
    md_path.write_text(
        f"""---
deck: Epigenomics::UpdatedDeck
tags:
- epigenomics
---

<!--ID:{id1}-->
### Front

What neutralizes lysine charge?

### Back

Histone **acetylation** by HATs.

Tags: hat

---

### Front

Brand new card 3?

### Back

Brand new answer 3.
""",
        encoding="utf-8",
    )
    summary3 = sync_target(cfg, client=client)
    assert summary3.synced == 1
    assert summary3.total_added == 1
    assert summary3.total_updated == 1
    assert summary3.total_deleted == 1
    assert id2 not in client.notes
    assert client.notes[id1]["fields"]["Back"] == "Histone <strong>acetylation</strong> by HATs."
    assert set(client.notes[id1]["tags"]) == {"epigenomics", "hat"}
    assert client.cards[client.notes[id1]["cards"][0]]["deckName"] == "Epigenomics::UpdatedDeck"

    parsed3 = parse_markdown_file(md_path)
    id3 = parsed3.cards[1].note_id
    assert id3 is not None and id3 != id1 and id3 != id2
    assert cache.get_synced_note_ids(md_path) == {id1, id3}

    # 4. --no-delete retains removed card in Anki & keeps tracked ID in SQLite
    md_path.write_text(
        f"""---
deck: Epigenomics::UpdatedDeck
tags:
- epigenomics
---

<!--ID:{id1}-->
### Front

What neutralizes lysine charge?

### Back

Histone **acetylation** by HATs.

Tags: hat
""",
        encoding="utf-8",
    )
    cfg_no_del = _make_sync_config(tmp_path, md_path, attachments_dir=att_dir, delete_removed_cards=False)
    summary4 = sync_target(cfg_no_del, client=client)
    assert summary4.total_deleted == 0
    assert id3 in client.notes  # untouched!
    assert cache.get_synced_note_ids(md_path) == {id1, id3}

    # 5. If a note was manually deleted inside Anki, re-syncing recreates it with a new ID + warning
    client.delete_notes([id1])
    summary5 = sync_target(cfg_no_del, client=client)
    assert summary5.synced == 1
    assert summary5.total_added == 1
    assert any("recreated" in w for w in summary5.results[0].warnings)
    parsed5 = parse_markdown_file(md_path)
    recreated_id = parsed5.cards[0].note_id
    assert recreated_id is not None and recreated_id != id1


def test_sync_dry_run_online_and_offline_and_validation_errors(tmp_path: Path) -> None:
    course_dir = tmp_path / "Stats"
    course_dir.mkdir()
    md_path = course_dir / "01_Bayes.md"
    md_path.write_text(
        """---
deck: Stats::01_Bayes
---

### Front

Q1?

### Back

A1.
""",
        encoding="utf-8",
    )

    # 1. Online dry-run previews exact diff without mutating Anki, .md, or SQLite
    client_online = FakeAnkiConnectClient(reachable=True)
    cfg_dry = _make_sync_config(tmp_path, course_dir, dry_run=True)
    dry_on = sync_target(cfg_dry, client=client_online)
    assert dry_on.dry_run == 1
    assert dry_on.offline_dry_run is False
    assert dry_on.total_added == 1
    assert client_online.notes == {}
    assert not (cfg_dry.cache_dir / "manifest.sqlite").exists()
    assert parse_markdown_file(md_path).cards[0].note_id is None

    # 2. Offline dry-run previews without failing or creating SQLite
    client_offline = FakeAnkiConnectClient(reachable=False)
    dry_off = sync_target(cfg_dry, client=client_offline)
    assert dry_off.dry_run == 1
    assert dry_off.offline_dry_run is True
    assert dry_off.total_added == 1
    assert not (cfg_dry.cache_dir / "manifest.sqlite").exists()

    # 3. Missing note type raises AnkiConnectError
    client_bad_model = FakeAnkiConnectClient(reachable=True)
    client_bad_model.models = {"Cloze": ["Text", "Extra"]}
    cfg_real = _make_sync_config(tmp_path, course_dir, dry_run=False)
    with pytest.raises(AnkiConnectError, match="not found"):
        sync_markdown_files([md_path], cfg_real, client=client_bad_model)

    # 4. Missing field on valid note type raises AnkiConnectError
    client_bad_model.models = {"Basic": ["Question", "Answer"]}
    with pytest.raises(AnkiConnectError, match="missing field"):
        sync_markdown_files([md_path], cfg_real, client=client_bad_model)
