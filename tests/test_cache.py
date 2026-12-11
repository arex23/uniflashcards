"""Tests for SHA-256 caching, synced_notes tracking, skip/force semantics, and render_from_cache."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from uniflashcards.cache import FlashcardCache, compute_file_sha256
from uniflashcards.config import ProviderConfig, ResolvedRunConfig
from uniflashcards.models import FileStatus, Flashcard, LectureDeck
from uniflashcards.pdf_utils import PdfChunk
from uniflashcards.pipeline import render_from_cache, run_pipeline


def _make_pdf(path: Path, pages: int = 3) -> Path:
    with pymupdf.open() as doc:
        for idx in range(1, pages + 1):
            page = doc.new_page(width=300, height=200)
            page.insert_text((30, 50), f"Slide {idx} content")
        doc.save(str(path))
    return path


class _CountingProvider:
    provider_name = "mock"
    model_name = "mock-model"

    def __init__(self) -> None:
        self.calls = 0

    def generate_cards_for_chunk(
        self,
        *,
        pdf_path: Path,
        chunk: PdfChunk,
        system_prompt: str,
        previous_questions: list[str],
    ) -> list[Flashcard]:
        self.calls += 1
        return [
            Flashcard(
                front=f"Question from {pdf_path.stem}?",
                back="Concise answer.",
                slide_page=2,
                tags=["core"],
                needs_slide_image=True,
            )
        ]


def _make_run_config(
    tmp_path: Path,
    input_dir: Path,
    output_dir: Path,
    *,
    deck_mode: str = "subdeck",
    embed_visual_slides: bool = True,
    force: bool = False,
) -> ResolvedRunConfig:
    return ResolvedRunConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        attachments_dir=output_dir / "attachments",
        deck="Genetics",
        deck_mode=deck_mode,  # type: ignore[arg-type]
        language="English",
        include_tags=True,
        preset="default",
        provider_name="mock",
        provider=ProviderConfig(model="mock-model", max_pages_per_chunk=20),
        embed_visual_slides=embed_visual_slides,
        slide_image_dpi=96,
        concurrency=2,
        requests_per_minute=0,
        auto_sync=False,
        auto_launch_anki=False,
        delete_removed_cards=True,
        anki_cmd="",
        anki_connect_url="http://127.0.0.1:8765",
        anki_connect_api_key="",
        anki_note_type="Basic",
        anki_front_field="Front",
        anki_back_field="Back",
        ankiweb_sync=False,
        force=force,
        dry_run=False,
        cache_dir=tmp_path / "cache",
        prompts_dir=tmp_path / "prompts",
    )


def test_cache_roundtrip_and_missing_deck_file(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "01_DNA.pdf")
    sha = compute_file_sha256(pdf)
    assert len(sha) == 64

    cache = FlashcardCache(tmp_path / "cache")
    deck = LectureDeck(
        source_pdf=pdf.name,
        source_sha256=sha,
        total_pages=3,
        provider="gemini",
        model="gemini-2.5-flash",
        preset="default",
        cards=[Flashcard(front="Q?", back="A", slide_page=1, tags=["dna"])],
    )
    record = cache.save_deck(deck, pdf, output_md_path=tmp_path / "out" / "01_DNA.md")
    assert record.card_count == 1
    assert cache.has_hash(sha) is True
    loaded = cache.load_deck(sha)
    assert loaded is not None and loaded.cards[0].front == "Q?"
    assert len(cache.list_records()) == 1

    # Removing JSON invalidates has_hash
    (tmp_path / "cache" / record.cache_file).unlink()
    assert cache.has_hash(sha) is False
    assert cache.load_deck(sha) is None


def test_cache_synced_notes_tracking(tmp_path: Path) -> None:
    cache = FlashcardCache(tmp_path / "cache")
    md_a = tmp_path / "out" / "01_DNA.md"
    md_b = tmp_path / "out" / "02_RNA.md"

    assert cache.get_synced_note_ids(md_a) == set()

    cache.replace_synced_note_ids(md_a, [101, 102, 101])
    cache.replace_synced_note_ids(md_b, [201])
    assert cache.get_synced_note_ids(md_a) == {101, 102}
    assert cache.get_synced_note_ids(md_b) == {201}

    cache.replace_synced_note_ids(md_a, [102, 103])
    assert cache.get_synced_note_ids(md_a) == {102, 103}
    assert cache.get_synced_note_ids(md_b) == {201}

    cache.replace_synced_note_ids(md_a, [])
    assert cache.get_synced_note_ids(md_a) == set()


def test_skip_cached_skip_exists_force_and_render_from_cache(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    pdf1 = _make_pdf(in_dir / "01_Replication.pdf", pages=3)

    provider = _CountingProvider()
    cfg = _make_run_config(tmp_path, in_dir, out_dir)

    # First run calls provider once
    summary1 = run_pipeline(cfg, provider=provider)
    assert summary1.processed == 1
    assert summary1.total_cards == 1
    assert summary1.total_images == 1
    assert provider.calls == 1
    md_path = out_dir / "01_Replication.md"
    md_content = md_path.read_text(encoding="utf-8")
    assert "deck: Genetics::01_Replication" in md_content
    assert "![Slide 2](attachments/Genetics_01_Replication_slide_02.png)" in md_content
    assert (cfg.attachments_dir / "Genetics_01_Replication_slide_02.png").is_file()

    # Second run skips via SHA-256 cache without calling provider
    summary2 = run_pipeline(cfg, provider=provider)
    assert summary2.skipped == 1
    assert summary2.results[0].status == FileStatus.SKIPPED_CACHED
    assert provider.calls == 1

    # Existing .md for an uncached PDF also skips safely
    pdf2 = _make_pdf(in_dir / "02_Transcription.pdf", pages=2)
    (out_dir / "02_Transcription.md").write_text("existing manual notes", encoding="utf-8")
    summary3 = run_pipeline(cfg, provider=provider)
    statuses = {r.pdf_path.name: r.status for r in summary3.results}
    assert statuses[pdf1.name] == FileStatus.SKIPPED_CACHED
    assert statuses[pdf2.name] == FileStatus.SKIPPED_EXISTS
    assert provider.calls == 1

    # Inject Anki ID into md_path and run with --force -> regenerates and backs up ID file
    md_path.write_text(md_path.read_text(encoding="utf-8") + "\n<!--ID:123456789-->\n", encoding="utf-8")
    cfg_force = _make_run_config(tmp_path, in_dir, out_dir, force=True)
    summary4 = run_pipeline(cfg_force, provider=provider)
    assert summary4.processed == 2
    assert provider.calls == 3
    bak_files = list(out_dir.glob("01_Replication.md.*.bak"))
    assert len(bak_files) == 1
    assert "<!--ID:123456789-->" in bak_files[0].read_text(encoding="utf-8")

    # Zero-API render_from_cache switching to flat deck + no images
    pdf3 = _make_pdf(in_dir / "03_Uncached.pdf", pages=2)
    cfg_render = _make_run_config(
        tmp_path,
        in_dir,
        out_dir,
        deck_mode="flat",
        embed_visual_slides=False,
    )
    render_summary = render_from_cache(cfg_render)
    render_statuses = {r.pdf_path.name: r.status for r in render_summary.results}
    assert render_statuses[pdf1.name] == FileStatus.RENDERED
    assert render_statuses[pdf2.name] == FileStatus.RENDERED
    assert render_statuses[pdf3.name] == FileStatus.SKIPPED_UNCACHED
    assert provider.calls == 3  # untouched!

    rendered_md = md_path.read_text(encoding="utf-8")
    assert "deck: Genetics\n" in rendered_md
    assert "![Slide" not in rendered_md
