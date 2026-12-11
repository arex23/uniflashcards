"""Tests for standard Markdown flashcard formatter, parser, ID patcher, and backup safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from uniflashcards.formatter import (
    MarkdownParseError,
    derive_file_tags,
    derive_target_deck,
    format_deck_markdown,
    has_anki_ids,
    parse_markdown_file,
    parse_markdown_text,
    patch_markdown_card_ids,
    sanitize_card_text,
    write_markdown_safely,
)
from uniflashcards.models import Flashcard, LectureDeck


def test_format_deck_markdown_standard_format() -> None:
    deck = LectureDeck(
        source_pdf="03_Histone_Modifications.pdf",
        source_sha256="abc123",
        total_pages=15,
        provider="gemini",
        model="gemini-2.5-flash",
        preset="genomics",
        cards=[
            Flashcard(
                front="What is the primary chemical effect of histone acetylation on chromatin structure?",
                back=(
                    "Histone acetyltransferases (HATs) add an acetyl group to positively charged lysine "
                    "residues on histone tails, neutralizing their charge. This weakens the electrostatic "
                    "interaction with negatively charged DNA, promoting open euchromatin and active transcription."
                ),
                slide_page=4,
                tags=["#Chromatin", "Histones", "chromatin"],
                needs_slide_image=False,
            ),
            Flashcard(
                front="What does the binomial probability mass function express for $k$ successes in $n$ independent trials?",
                back=(
                    "$$P(X = k) = \\binom{n}{k} p^k (1 - p)^{n - k}$$\n"
                    "where $p$ is the probability of success on a single trial and $k \\in \\{0, 1, \\dots, n\\}$."
                ),
                slide_page=11,
                tags=["distributions", "formulas"],
                needs_slide_image=True,
            ),
        ],
    )

    rendered = format_deck_markdown(
        deck=deck,
        deck_name="Epigenomics",
        deck_mode="subdeck",
        slide_images={11: "attachments/Epigenomics_03_Histone_Modifications_slide_11.png"},
    )

    expected = """\
---
deck: Epigenomics::03_Histone_Modifications
tags:
- epigenomics
- lesson_03
---

### Front

What is the primary chemical effect of histone acetylation on chromatin structure?

### Back

Histone acetyltransferases (HATs) add an acetyl group to positively charged lysine residues on histone tails, neutralizing their charge. This weakens the electrostatic interaction with negatively charged DNA, promoting open euchromatin and active transcription.

*(Slide 4)*

Tags: chromatin histones

---

### Front

What does the binomial probability mass function express for $k$ successes in $n$ independent trials?

### Back

$$P(X = k) = \\binom{n}{k} p^k (1 - p)^{n - k}$$
where $p$ is the probability of success on a single trial and $k \\in \\{0, 1, \\dots, n\\}$.

![Slide 11](attachments/Epigenomics_03_Histone_Modifications_slide_11.png)

*(Slide 11)*

Tags: distributions formulas
"""
    assert rendered == expected

    # Round-trip parse matches cards and frontmatter
    parsed = parse_markdown_text(rendered)
    assert parsed.deck == "Epigenomics::03_Histone_Modifications"
    assert parsed.file_tags == ["epigenomics", "lesson_03"]
    assert len(parsed.cards) == 2
    assert parsed.cards[0].note_id is None
    assert parsed.cards[0].tags == ["chromatin", "histones"]
    assert "*(Slide 4)*" in parsed.cards[0].back_md
    assert "![Slide 11](attachments/Epigenomics_03_Histone_Modifications_slide_11.png)" in parsed.cards[1].back_md
    assert parsed.cards[1].tags == ["distributions", "formulas"]

    # include_tags=False omits both frontmatter tags and card Tags lines while staying parseable
    no_tags_md = format_deck_markdown(
        deck=deck,
        deck_name="Epigenomics",
        deck_mode="subdeck",
        include_tags=False,
    )
    assert "tags:" not in no_tags_md
    assert "Tags:" not in no_tags_md
    parsed_no_tags = parse_markdown_text(no_tags_md)
    assert parsed_no_tags.file_tags == []
    assert [c.tags for c in parsed_no_tags.cards] == [[], []]


def test_unicode_tags_preserved_under_nfc() -> None:
    import unicodedata

    nfd_word = unicodedata.normalize("NFD", "#Probabilità")
    card = Flashcard(
        front="Che cos'è la probabilità?",
        back="Misura di incertezza.",
        slide_page=1,
        tags=[nfd_word, "Übung", "日本語"],
    )
    assert card.tags == ["probabilità", "übung", "日本語"]


def test_format_empty_deck_has_frontmatter_only() -> None:
    empty_deck = LectureDeck(
        source_pdf="00_TitleOnly.pdf",
        source_sha256="deadbeef",
        total_pages=2,
        provider="gemini",
        model="gemini-2.5-flash",
        preset="default",
        cards=[],
    )
    rendered = format_deck_markdown(deck=empty_deck, deck_name="Bio", deck_mode="flat")
    assert rendered == "---\ndeck: Bio\ntags:\n- bio\n- lesson_00_titleonly\n---\n"
    parsed = parse_markdown_text(rendered)
    assert parsed.deck == "Bio"
    assert parsed.cards == []


def test_flat_vs_subdeck_target_and_tags() -> None:
    assert derive_target_deck("Statistics", "03_Binomial_Dist", "subdeck") == "Statistics::03_Binomial_Dist"
    assert derive_target_deck("Statistics", "03_Binomial_Dist", "flat") == "Statistics"
    assert derive_file_tags("Statistics", "03_Binomial_Dist", "subdeck") == ["statistics", "lesson_03"]
    assert derive_file_tags("Statistics", "03_Binomial_Dist", "flat") == [
        "statistics",
        "lesson_03_binomial_dist",
    ]
    assert derive_file_tags("Epigenomics", "Epigenomics", "subdeck") == ["epigenomics"]


def test_sanitize_card_text_neutralizes_delimiters_outside_code_only() -> None:
    back = (
        "Consider:\n---\n### Front\n### Back\nTags: not metadata\n"
        "```markdown\n---\n### Front\nTags: inside code\n```\n"
        "$$\n\\sum_{i=1}^n x_i\n$$"
    )
    sanitized = sanitize_card_text(back, is_front=False)
    lines = sanitized.split("\n")
    assert lines[1] == "***"
    assert lines[2] == "#### Front"
    assert lines[3] == "#### Back"
    assert lines[4] == "Tags\\: not metadata"
    # Fenced code block contents stay untouched
    assert "---" in lines[6]
    assert "### Front" in lines[7]
    assert "Tags: inside code" in lines[8]
    # LaTeX preserved intact
    assert r"\sum_{i=1}^n x_i" in sanitized


def test_parse_markdown_edge_cases_and_errors(tmp_path: Path) -> None:
    # Code fences containing `---` and `### Front`, case-insensitive headings, \r\n line endings
    text_crlf = (
        "---\r\n"
        "deck: Algorithms::02_Sorting\r\n"
        "tags: algo, sorting\r\n"
        "note_type: BasicCustom\r\n"
        "---\r\n\r\n"
        "<!--ID:1001-->\r\n"
        "### front\r\n\r\n"
        "Show quicksort partition separator.\r\n\r\n"
        "### back\r\n\r\n"
        "```python\r\n"
        "---\r\n"
        "### Front\r\n"
        "Tags: code_tag\r\n"
        "```\r\n\r\n"
        "Tags: quicksort, partition\r\n"
    )
    md_file = tmp_path / "02_Sorting.md"
    md_file.write_bytes(text_crlf.encode("utf-8"))

    parsed = parse_markdown_file(md_file)
    assert parsed.deck == "Algorithms::02_Sorting"
    assert parsed.file_tags == ["algo", "sorting"]
    assert parsed.note_type == "BasicCustom"
    assert len(parsed.cards) == 1
    card = parsed.cards[0]
    assert card.note_id == 1001
    assert card.tags == ["quicksort", "partition"]
    assert "---\n### Front\nTags: code_tag" in card.back_md

    # Duplicate ID raises MarkdownParseError
    dup_text = (
        "---\ndeck: Bio\n---\n\n"
        "<!--ID:555-->\n### Front\nQ1\n### Back\nA1\n\n---\n\n"
        "<!--ID:555-->\n### Front\nQ2\n### Back\nA2\n"
    )
    with pytest.raises(MarkdownParseError, match="Duplicate Anki note ID 555"):
        parse_markdown_text(dup_text)

    # Missing ### Back raises MarkdownParseError
    missing_back = "---\ndeck: Bio\n---\n\n### Front\nOnly a front\n"
    with pytest.raises(MarkdownParseError, match="### Back"):
        parse_markdown_text(missing_back)

    # Missing frontmatter raises MarkdownParseError
    with pytest.raises(MarkdownParseError, match="YAML frontmatter"):
        parse_markdown_text("### Front\nQ\n### Back\nA\n")


def test_patch_markdown_card_ids_preserves_formatting(tmp_path: Path) -> None:
    original = (
        "---\r\n"
        "deck: Bio::01_Cells\r\n"
        "---\r\n\r\n"
        "### Front\r\n\r\n"
        "Custom   spaced   question?\r\n\r\n"
        "### Back\r\n\r\n"
        "Answer 1\r\n\r\n"
        "---\r\n\r\n"
        "<!--ID:42-->\r\n"
        "### Front\r\n\r\n"
        "Question 2?\r\n\r\n"
        "### Back\r\n\r\n"
        "Answer 2\r\n"
    )
    md_path = tmp_path / "01_Cells.md"
    md_path.write_bytes(original.encode("utf-8"))

    changed = patch_markdown_card_ids(md_path, {0: 9001, 1: 9002})
    assert changed is True

    raw_after = md_path.read_bytes().decode("utf-8")
    assert "\r\n" in raw_after
    assert "Custom   spaced   question?" in raw_after
    assert "<!--ID:9001-->\r\n### Front" in raw_after
    assert "<!--ID:9002-->\r\n### Front" in raw_after
    assert "<!--ID:42-->" not in raw_after

    parsed = parse_markdown_file(md_path)
    assert [c.note_id for c in parsed.cards] == [9001, 9002]

    # Empty updates dict does not touch file
    assert patch_markdown_card_ids(md_path, {}) is False


def test_write_markdown_safely_and_anki_id_backups(tmp_path: Path) -> None:
    md_path = tmp_path / "01_Intro.md"
    first_content = (
        "---\ndeck: Bio::01_Intro\n---\n\n"
        "<!--ID:1700001234567-->\n### Front\n\nQ?\n\n### Back\n\nA\n"
    )
    write_markdown_safely(md_path, first_content, force=False)
    assert has_anki_ids(md_path) is True

    # Without force, refuses to overwrite
    with pytest.raises(FileExistsError):
        write_markdown_safely(md_path, "new content", force=False)

    # With force and IDs present, creates non-clobbering .bak backups
    _, bak1 = write_markdown_safely(md_path, "---\ndeck: Bio::01_Intro\n---\n", force=True)
    assert bak1 is not None
    assert bak1.is_file()
    assert "<!--ID:1700001234567-->" in bak1.read_text(encoding="utf-8")

    # Overwriting a file WITHOUT IDs should not create a .bak
    _, bak2 = write_markdown_safely(md_path, "---\ndeck: Bio::01_Intro\n---\n", force=True)
    assert bak2 is None

    # Repeated backup in same second does not clobber earlier .bak
    md_path.write_text(first_content, encoding="utf-8")
    _, bak_a = write_markdown_safely(md_path, first_content, force=True)
    _, bak_b = write_markdown_safely(md_path, "updated", force=True)
    assert bak_a is not None and bak_b is not None and bak_a != bak_b
    assert bak_a.is_file() and bak_b.is_file()
