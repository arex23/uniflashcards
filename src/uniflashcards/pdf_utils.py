"""PyMuPDF helpers for PDF validation, chunk splitting, text/image extraction, and visual slide rendering."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pymupdf

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)


class PdfError(RuntimeError):
    """Raised when reading, splitting, or rendering a PDF fails."""


@dataclass(frozen=True)
class PdfChunk:
    """A sequential page slice from a source PDF."""

    chunk_index: int
    start_page: int  # 1-based inclusive page in original PDF
    end_page: int    # 1-based inclusive page in original PDF
    total_pages: int
    pdf_bytes: bytes


_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*#^[\]\s]+')
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def sanitize_filename_part(value: str) -> str:
    """Sanitize a string for safe cross-platform filenames and Obsidian wikilinks."""
    cleaned = _UNSAFE_FILENAME_RE.sub("_", value.strip())
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_. ")
    return cleaned or "slide"


def get_page_count(pdf_path: Path) -> int:
    """Return the number of pages in `pdf_path`, raising PdfError if unreadable or empty."""
    if not pdf_path.is_file():
        raise PdfError(f"PDF file not found: {pdf_path}")
    try:
        with pymupdf.open(pdf_path) as doc:
            page_count = len(doc)
    except Exception as exc:
        raise PdfError(f"Failed to open PDF '{pdf_path.name}': {exc}") from exc

    if page_count <= 0:
        raise PdfError(f"PDF '{pdf_path.name}' has 0 pages.")
    return page_count


def split_pdf_into_chunks(pdf_path: Path, max_pages_per_chunk: int = 30) -> list[PdfChunk]:
    """Split a PDF into sequential `max_pages_per_chunk`-page PDF byte slices."""
    if max_pages_per_chunk < 1:
        raise ValueError("max_pages_per_chunk must be >= 1")
    if not pdf_path.is_file():
        raise PdfError(f"PDF file not found: {pdf_path}")

    try:
        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)
            if total_pages <= 0:
                raise PdfError(f"PDF '{pdf_path.name}' has 0 pages.")

            if total_pages <= max_pages_per_chunk:
                return [
                    PdfChunk(
                        chunk_index=1,
                        start_page=1,
                        end_page=total_pages,
                        total_pages=total_pages,
                        pdf_bytes=pdf_path.read_bytes(),
                    )
                ]

            chunks: list[PdfChunk] = []
            chunk_index = 1
            for start_0 in range(0, total_pages, max_pages_per_chunk):
                end_0 = min(start_0 + max_pages_per_chunk - 1, total_pages - 1)
                with pymupdf.open() as slice_doc:
                    slice_doc.insert_pdf(doc, from_page=start_0, to_page=end_0)
                    slice_bytes = slice_doc.tobytes(deflate=True)
                chunks.append(
                    PdfChunk(
                        chunk_index=chunk_index,
                        start_page=start_0 + 1,
                        end_page=end_0 + 1,
                        total_pages=total_pages,
                        pdf_bytes=slice_bytes,
                    )
                )
                chunk_index += 1
            return chunks
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError(f"Failed to split PDF '{pdf_path.name}': {exc}") from exc


def extract_chunk_text(pdf_path: Path, start_page: int, end_page: int) -> str:
    """Extract formatted slide text (`=== Slide N ===`) for 1-based `[start_page..end_page]`."""
    try:
        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)
            if total_pages <= 0:
                raise PdfError(f"PDF '{pdf_path.name}' has 0 pages.")
            if start_page < 1 or end_page > total_pages or start_page > end_page:
                raise PdfError(
                    f"Invalid page range {start_page}-{end_page} for '{pdf_path.name}' ({total_pages} pages)."
                )

            sections: list[str] = []
            for page_num in range(start_page, end_page + 1):
                page = doc[page_num - 1]
                text = page.get_text("text").strip()
                sections.append(f"=== Slide {page_num} ===\n{text if text else '(no extractable text)'}")
            return "\n\n".join(sections)
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError(f"Failed to extract text from '{pdf_path.name}': {exc}") from exc


def render_chunk_pages_to_png_bytes(
    pdf_path: Path,
    start_page: int,
    end_page: int,
    dpi: int = 120,
) -> list[tuple[int, bytes]]:
    """Render 1-based `[start_page..end_page]` of `pdf_path` to `(page_number, png_bytes)` pairs."""
    try:
        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)
            if total_pages <= 0:
                raise PdfError(f"PDF '{pdf_path.name}' has 0 pages.")
            if start_page < 1 or end_page > total_pages or start_page > end_page:
                raise PdfError(
                    f"Invalid page range {start_page}-{end_page} for '{pdf_path.name}' ({total_pages} pages)."
                )

            rendered: list[tuple[int, bytes]] = []
            for page_num in range(start_page, end_page + 1):
                page = doc[page_num - 1]
                pixmap = page.get_pixmap(dpi=dpi, alpha=False)
                rendered.append((page_num, pixmap.tobytes("png")))
            return rendered
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError(f"Failed to render chunk pages for '{pdf_path.name}': {exc}") from exc


def render_slide_to_png(
    pdf_path: Path,
    page_number: int,
    output_path: Path,
    dpi: int = 150,
) -> Path:
    """Render a single 1-based slide page to `output_path` as a PNG file."""
    try:
        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)
            if page_number < 1 or page_number > total_pages:
                raise PdfError(
                    f"Page {page_number} out of bounds for '{pdf_path.name}' (1..{total_pages})."
                )
            page = doc[page_number - 1]
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pixmap.save(str(output_path))
            return output_path
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError(
            f"Failed to render slide {page_number} of '{pdf_path.name}' to PNG: {exc}"
        ) from exc


def render_visual_slides(
    pdf_path: Path,
    page_numbers: Iterable[int],
    attachments_dir: Path,
    image_prefix: str,
    dpi: int = 150,
) -> dict[int, str]:
    """Render all requested slide numbers to PNGs in `attachments_dir` and return `{page: filename}`."""
    requested = list(page_numbers)
    if not requested:
        return {}

    safe_prefix = sanitize_filename_part(image_prefix)
    try:
        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)
            if total_pages <= 0:
                raise PdfError(f"PDF '{pdf_path.name}' has 0 pages.")

            clamped_pages = sorted({max(1, min(total_pages, int(p))) for p in requested})
            attachments_dir.mkdir(parents=True, exist_ok=True)
            mapping: dict[int, str] = {}
            for page_num in clamped_pages:
                filename = f"{safe_prefix}_slide_{page_num:02d}.png"
                target = attachments_dir / filename
                page = doc[page_num - 1]
                pixmap = page.get_pixmap(dpi=dpi, alpha=False)
                pixmap.save(str(target))
                mapping[page_num] = filename
            return mapping
    except PdfError:
        raise
    except Exception as exc:
        raise PdfError(f"Failed to render visual slides for '{pdf_path.name}': {exc}") from exc
