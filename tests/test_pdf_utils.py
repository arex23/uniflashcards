"""Tests for PyMuPDF chunking, text extraction, and slide-to-PNG rendering."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from uniflashcards.pdf_utils import (
    PdfError,
    extract_chunk_text,
    get_page_count,
    render_chunk_pages_to_png_bytes,
    render_slide_to_png,
    render_visual_slides,
    sanitize_filename_part,
    split_pdf_into_chunks,
)


def _create_synthetic_pdf(path: Path, num_pages: int) -> Path:
    with pymupdf.open() as doc:
        for i in range(1, num_pages + 1):
            page = doc.new_page(width=400, height=300)
            page.insert_text((40, 60), f"Synthetic Lecture Slide {i}", fontsize=14)
            page.draw_rect(pymupdf.Rect(40, 90, 200, 180), color=(0, 0.4, 0.8), width=2)
        doc.save(str(path))
    return path


def test_split_pdf_single_exact_and_remainder(tmp_path: Path) -> None:
    pdf_5 = _create_synthetic_pdf(tmp_path / "five.pdf", 5)
    assert get_page_count(pdf_5) == 5
    chunks_5 = split_pdf_into_chunks(pdf_5, max_pages_per_chunk=20)
    assert len(chunks_5) == 1
    assert (chunks_5[0].start_page, chunks_5[0].end_page, chunks_5[0].total_pages) == (1, 5, 5)
    assert chunks_5[0].pdf_bytes == pdf_5.read_bytes()

    pdf_20 = _create_synthetic_pdf(tmp_path / "twenty.pdf", 20)
    chunks_20 = split_pdf_into_chunks(pdf_20, max_pages_per_chunk=10)
    assert [(c.chunk_index, c.start_page, c.end_page) for c in chunks_20] == [
        (1, 1, 10),
        (2, 11, 20),
    ]

    pdf_25 = _create_synthetic_pdf(tmp_path / "twentyfive.pdf", 25)
    chunks_25 = split_pdf_into_chunks(pdf_25, max_pages_per_chunk=10)
    assert [(c.chunk_index, c.start_page, c.end_page, c.total_pages) for c in chunks_25] == [
        (1, 1, 10, 25),
        (2, 11, 20, 25),
        (3, 21, 25, 25),
    ]

    # Verify slice 3 PDF bytes open cleanly and preserve slide 21..25 text
    with pymupdf.open(stream=chunks_25[2].pdf_bytes, filetype="pdf") as slice_doc:
        assert len(slice_doc) == 5
        assert "Synthetic Lecture Slide 21" in slice_doc[0].get_text()
        assert "Synthetic Lecture Slide 25" in slice_doc[4].get_text()


def test_extract_chunk_text_and_png_bytes(tmp_path: Path) -> None:
    pdf = _create_synthetic_pdf(tmp_path / "slides.pdf", 12)
    text = extract_chunk_text(pdf, 8, 10)
    assert "=== Slide 8 ===" in text
    assert "Synthetic Lecture Slide 8" in text
    assert "=== Slide 10 ===" in text
    assert "Synthetic Lecture Slide 10" in text

    png_pages = render_chunk_pages_to_png_bytes(pdf, 9, 11, dpi=72)
    assert [p for p, _ in png_pages] == [9, 10, 11]
    for _, data in png_pages:
        assert data.startswith(b"\x89PNG\r\n\x1a\n")


def test_render_visual_slides_and_sanitize(tmp_path: Path) -> None:
    pdf = _create_synthetic_pdf(tmp_path / "03_Histone_Modifications.pdf", 15)
    attachments = tmp_path / "attachments"

    mapping = render_visual_slides(
        pdf_path=pdf,
        page_numbers=[11, 4, 11, 99],  # duplicates + out-of-range clamp to 15
        attachments_dir=attachments,
        image_prefix="Epigenomics_03_Histone_Modifications",
        dpi=100,
    )
    assert mapping == {
        4: "Epigenomics_03_Histone_Modifications_slide_04.png",
        11: "Epigenomics_03_Histone_Modifications_slide_11.png",
        15: "Epigenomics_03_Histone_Modifications_slide_15.png",
    }
    for filename in mapping.values():
        png_file = attachments / filename
        assert png_file.is_file()
        assert png_file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    assert sanitize_filename_part('A: B/C * [1]?') == "A_B_C_1"

    single_png = tmp_path / "single" / "page_2.png"
    render_slide_to_png(pdf, 2, single_png, dpi=90)
    assert single_png.is_file()


def test_pdf_errors_on_corrupt_or_missing(tmp_path: Path) -> None:
    with pytest.raises(PdfError, match="not found"):
        get_page_count(tmp_path / "missing.pdf")

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not actually a pdf")
    with pytest.raises(PdfError, match="Failed to open PDF"):
        get_page_count(corrupt)
    with pytest.raises(PdfError, match="Failed to split PDF"):
        split_pdf_into_chunks(corrupt)
