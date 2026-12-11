"""Tests for Obsidian_to_Anki Markdown formatter and ID-backup safety."""

from __future__ import annotations

from pathlib import Path

import pytest

from uniflashcards.formatter import (
    derive_file_tags,
    derive_target_deck,
    format_deck_markdown,
    has_obsidian_to_anki_ids,
    sanitize_card_text,
    write_markdown_safely,
)
from uniflashcards.models import Flashcard, LectureDeck


def test_format_deck_markdown_matches_plan_example() -> None:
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
        slide_images={11: "Epigenomics_03_Histone_Modifications_slide_11.png"},
    )

    expected = """\
TARGET DECK: Epigenomics::03_Histone_Modifications
FILE TAGS: epigenomics lesson_03

START
Basic
What is the primary chemical effect of histone acetylation on chromatin structure?
Back: Histone acetyltransferases (HATs) add an acetyl group to positively charged lysine residues on histone tails, neutralizing their charge. This weakens the electrostatic interaction with negatively charged DNA, promoting open euchromatin and active transcription.

*(Slide 4)*
Tags: chromatin histones
END

START
Basic
What does the binomial probability mass function express for $k$ successes in $n$ independent trials?
Back: $$P(X = k) = \\binom{n}{k} p^k (1 - p)^{n - k}$$
where $p$ is the probability of success on a single trial and $k \\in \\{0, 1, \\dots, n\\}$.

![[Epigenomics_03_Histone_Modifications_slide_11.png]]

*(Slide 11)*
Tags: distributions formulas
END
"""
    assert rendered == expected
    assert not rendered.startswith("---")


def test_flat_vs_subdeck_target_and_tags() -> None:
    assert derive_target_deck("Statistics", "03_Binomial_Dist", "subdeck") == "Statistics::03_Binomial_Dist"
    assert derive_target_deck("Statistics", "03_Binomial_Dist", "flat") == "Statistics"
    assert derive_file_tags("Statistics", "03_Binomial_Dist", "subdeck") == ["statistics", "lesson_03"]
    assert derive_file_tags("Statistics", "03_Binomial_Dist", "flat") == [
        "statistics",
        "lesson_03_binomial_dist",
    ]
    assert derive_file_tags("Epigenomics", "Epigenomics", "subdeck") == ["epigenomics"]


def test_sanitize_card_text_neutralizes_block_delimiters_only() -> None:
    front = "Consider:\nSTART\nBack: not a real back\nEND\nWhat happens at the START of transcription?"
    sanitized_front = sanitize_card_text(front, is_front=True)
    lines = sanitized_front.split("\n")
    assert lines[1] == "[START]"
    assert lines[2] == "Back\\: not a real back"
    assert lines[3] == "[END]"
    assert lines[4] == "What happens at the START of transcription?"

    # LaTeX preserved intact
    math = r"$$\sum_{i=1}^n x_i$$"
    assert sanitize_card_text(math, is_front=False) == math


def test_write_markdown_safely_and_anki_id_backups(tmp_path: Path) -> None:
    md_path = tmp_path / "01_Intro.md"
    first_content = "TARGET DECK: Bio::01_Intro\n\nSTART\nBasic\nQ?\nBack: A\n<!--ID:1700001234567-->\nEND\n"
    write_markdown_safely(md_path, first_content, force=False)
    assert has_obsidian_to_anki_ids(md_path) is True

    # Without force, refuses to overwrite
    with pytest.raises(FileExistsError):
        write_markdown_safely(md_path, "new content", force=False)

    # With force and IDs present, creates non-clobbering .bak backups
    _, bak1 = write_markdown_safely(md_path, "TARGET DECK: Bio::01_Intro\n", force=True)
    assert bak1 is not None
    assert bak1.is_file()
    assert "<!--ID:1700001234567-->" in bak1.read_text(encoding="utf-8")

    # Overwriting a file WITHOUT IDs should not create a .bak
    _, bak2 = write_markdown_safely(md_path, "TARGET DECK: Bio::01_Intro\n", force=True)
    assert bak2 is None

    # Repeated backup in same second does not clobber earlier .bak
    md_path.write_text(first_content, encoding="utf-8")
    _, bak_a = write_markdown_safely(md_path, first_content, force=True)
    _, bak_b = write_markdown_safely(md_path, "updated", force=True)
    assert bak_a is not None and bak_b is not None and bak_a != bak_b
    assert bak_a.is_file() and bak_b.is_file()
