"""End-to-end pipeline tests with mocked providers: chunk offsets, deduplication, concurrency, error isolation, dry-run."""

from __future__ import annotations

import threading
from pathlib import Path

import pymupdf
import pytest

from uniflashcards.config import ProviderConfig, ResolvedRunConfig
from uniflashcards.models import FileStatus, Flashcard
from uniflashcards.pdf_utils import PdfChunk
from uniflashcards.pipeline import PipelineEvent, run_pipeline
from uniflashcards.prompts import PromptNotFoundError
from uniflashcards.providers.base import normalize_chunk_cards


def _make_pdf(path: Path, pages: int) -> Path:
    with pymupdf.open() as doc:
        for idx in range(1, pages + 1):
            page = doc.new_page(width=320, height=240)
            page.insert_text((30, 50), f"Slide {idx}")
        doc.save(str(path))
    return path


def _make_config(
    tmp_path: Path,
    input_dir: Path,
    output_dir: Path,
    *,
    chunk_size: int = 10,
    concurrency: int = 3,
    dry_run: bool = False,
    preset: str = "default",
    language: str = "English",
    include_tags: bool = True,
) -> ResolvedRunConfig:
    return ResolvedRunConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        attachments_dir=output_dir / "attachments",
        deck="BioChem",
        deck_mode="subdeck",
        language=language,
        include_tags=include_tags,
        preset=preset,
        provider_name="mock",
        provider=ProviderConfig(model="mock-v1", max_pages_per_chunk=chunk_size),
        embed_visual_slides=True,
        slide_image_dpi=72,
        concurrency=concurrency,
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
        force=False,
        dry_run=dry_run,
        cache_dir=tmp_path / "cache",
        prompts_dir=tmp_path / "prompts",
    )


def test_multichunk_page_offset_and_previous_questions_flow(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _make_pdf(in_dir / "01_LongLecture.pdf", pages=25)

    recorded_chunks: list[tuple[int, int, int, list[str]]] = []

    class ChunkAwareProvider:
        provider_name = "mock"
        model_name = "mock-v1"

        def generate_cards_for_chunk(
            self,
            *,
            pdf_path: Path,
            chunk: PdfChunk,
            system_prompt: str,
            previous_questions: list[str],
        ) -> list[Flashcard]:
            assert "English" in system_prompt
            recorded_chunks.append(
                (chunk.chunk_index, chunk.start_page, chunk.end_page, list(previous_questions))
            )
            # Simulate a model returning chunk-relative slide_page=2 on chunk 2!
            raw_cards = [
                Flashcard(
                    front=f"Question from chunk {chunk.chunk_index}?",
                    back=f"Answer covering pages {chunk.start_page}-{chunk.end_page}.",
                    slide_page=2 if chunk.chunk_index == 2 else chunk.start_page,
                    tags=["biochem"],
                    needs_slide_image=(chunk.chunk_index == 2),
                )
            ]
            return normalize_chunk_cards(raw_cards, chunk)

    events: list[PipelineEvent] = []
    cfg = _make_config(tmp_path, in_dir, out_dir, chunk_size=10, concurrency=1)
    summary = run_pipeline(cfg, provider=ChunkAwareProvider(), on_event=events.append)

    assert summary.processed == 1
    assert summary.total_cards == 3
    assert summary.total_images == 1
    assert recorded_chunks == [
        (1, 1, 10, []),
        (2, 11, 20, ["Question from chunk 1?"]),
        (3, 21, 25, ["Question from chunk 1?", "Question from chunk 2?"]),
    ]

    md_text = (out_dir / "01_LongLecture.md").read_text(encoding="utf-8")
    # Chunk 2 returned chunk-relative slide_page=2 -> normalized to Slide 12!
    assert "deck: BioChem::01_LongLecture" in md_text
    assert "*(Slide 1)*" in md_text
    assert "*(Slide 12)*" in md_text
    assert "*(Slide 21)*" in md_text
    assert "![Slide 12](attachments/BioChem_01_LongLecture_slide_12.png)" in md_text
    assert (cfg.attachments_dir / "BioChem_01_LongLecture_slide_12.png").is_file()
    assert events[0].kind == "run_started"
    assert events[-1].kind == "run_finished"


def test_parallel_execution_and_per_file_error_isolation(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _make_pdf(in_dir / "01_Valid.pdf", pages=2)
    (in_dir / "02_Corrupt.pdf").write_bytes(b"corrupted bytes")
    _make_pdf(in_dir / "03_Valid.pdf", pages=3)
    _make_pdf(in_dir / "04_Valid.pdf", pages=4)

    seen_threads: set[int] = set()
    lock = threading.Lock()

    class ParallelProvider:
        provider_name = "mock"
        model_name = "mock-v1"

        def generate_cards_for_chunk(
            self,
            *,
            pdf_path: Path,
            chunk: PdfChunk,
            system_prompt: str,
            previous_questions: list[str],
        ) -> list[Flashcard]:
            with lock:
                seen_threads.add(threading.get_ident())
            return [
                Flashcard(
                    front=f"Q for {pdf_path.stem}?",
                    back="A",
                    slide_page=1,
                    tags=["test"],
                )
            ]

    cfg = _make_config(tmp_path, in_dir, out_dir, chunk_size=20, concurrency=3)
    summary = run_pipeline(cfg, provider=ParallelProvider())

    assert summary.total_pdfs == 4
    assert summary.processed == 3
    assert summary.failed == 1
    assert [r.pdf_path.name for r in summary.results] == [
        "01_Valid.pdf",
        "02_Corrupt.pdf",
        "03_Valid.pdf",
        "04_Valid.pdf",
    ]
    assert summary.results[1].status == FileStatus.FAILED
    assert summary.results[1].error
    assert (out_dir / "01_Valid.md").is_file()
    assert (out_dir / "03_Valid.md").is_file()
    assert (out_dir / "04_Valid.md").is_file()


def test_dry_run_has_zero_side_effects_and_invalid_preset_fails_fast(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _make_pdf(in_dir / "01_Lecture.pdf", pages=23)

    class FailIfCalledProvider:
        provider_name = "mock"
        model_name = "mock-v1"

        def generate_cards_for_chunk(self, **kwargs):  # type: ignore[no-untyped-def]
            raise AssertionError("Provider must not be called in dry_run mode")

    cfg_dry = _make_config(tmp_path, in_dir, out_dir, chunk_size=10, dry_run=True)
    summary = run_pipeline(cfg_dry, provider=FailIfCalledProvider())
    assert summary.dry_run == 1
    assert summary.results[0].status == FileStatus.DRY_RUN
    assert summary.results[0].chunks_processed == 3
    assert not out_dir.exists()
    assert not (tmp_path / "cache" / "manifest.sqlite").exists()

    cfg_bad_preset = _make_config(tmp_path, in_dir, out_dir, preset="nonexistent_preset")
    with pytest.raises(PromptNotFoundError):
        run_pipeline(cfg_bad_preset, provider=FailIfCalledProvider())


def test_pipeline_emits_model_fallback_and_records_used_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    pdf = _make_pdf(in_dir / "01_Lec.pdf", pages=15)

    class SwitchingProvider:
        provider_name = "gemini"

        def __init__(self, on_fallback) -> None:  # type: ignore[no-untyped-def]
            self._model = "gemini-4-hydrogen"
            self._on_fallback = on_fallback

        @property
        def model_name(self) -> str:
            return self._model

        def generate_cards_for_chunk(self, *, pdf_path, chunk, system_prompt, previous_questions):  # type: ignore[no-untyped-def]
            if chunk.chunk_index == 2:
                old = self._model
                self._model = "gemini-3.8-flash"
                self._on_fallback(old, self._model, "Daily quota exhausted (429)")
            return [
                Flashcard(
                    front=f"Q chunk {chunk.chunk_index}?",
                    back="A",
                    slide_page=chunk.start_page,
                )
            ]

    monkeypatch.setattr(
        "uniflashcards.pipeline.create_provider",
        lambda name, cfg, rate_limiter=None, on_fallback=None, on_retry=None, **kw: SwitchingProvider(on_fallback),
    )

    events: list[PipelineEvent] = []
    cfg = _make_config(tmp_path, in_dir, out_dir, chunk_size=10, concurrency=1)
    summary = run_pipeline(cfg, on_event=events.append)

    assert summary.processed == 1
    fallback_events = [e for e in events if e.kind == "model_fallback"]
    assert len(fallback_events) == 1
    assert "gemini-4-hydrogen" in fallback_events[0].message
    assert "gemini-3.8-flash" in fallback_events[0].message

    from uniflashcards.cache import FlashcardCache, compute_file_sha256

    deck = FlashcardCache(cfg.cache_dir).load_deck(compute_file_sha256(pdf))
    assert deck is not None
    assert deck.model == "gemini-4-hydrogen -> gemini-3.8-flash"


def test_pipeline_emits_retry_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _make_pdf(in_dir / "01_Lec.pdf", pages=2)

    class RetryingProvider:
        provider_name = "gemini"
        model_name = "gemini-3.8-flash"

        def __init__(self, on_retry) -> None:  # type: ignore[no-untyped-def]
            self._on_retry = on_retry

        def generate_cards_for_chunk(self, *, pdf_path, chunk, system_prompt, previous_questions):  # type: ignore[no-untyped-def]
            self._on_retry("gemini-3.8-flash", 1, 5, 2.0, "Gemini transient server error (503): high demand")
            return [Flashcard(front="Q?", back="A", slide_page=1)]

    monkeypatch.setattr(
        "uniflashcards.pipeline.create_provider",
        lambda name, cfg, rate_limiter=None, on_fallback=None, on_retry=None, **kw: RetryingProvider(on_retry),
    )

    events: list[PipelineEvent] = []
    cfg = _make_config(tmp_path, in_dir, out_dir, chunk_size=10, concurrency=1)
    summary = run_pipeline(cfg, on_event=events.append)

    assert summary.processed == 1
    retry_events = [e for e in events if e.kind == "retry"]
    assert len(retry_events) == 1
    assert "gemini-3.8-flash" in retry_events[0].message
    assert "attempt 1/5" in retry_events[0].message
    assert "503" in retry_events[0].message


def test_pipeline_skips_macos_appledouble_and_applies_language_and_no_tags(
    tmp_path: Path,
) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _make_pdf(in_dir / "01_Cellula.pdf", pages=2)
    # macOS Finder / tar resource-fork AppleDouble file must be ignored
    (in_dir / "._01_Cellula.pdf").write_bytes(b"\x00\x05\x16\x07fakeappledouble")

    seen_prompts: list[str] = []

    class CaptureProvider:
        provider_name = "mock"
        model_name = "mock-v1"

        def generate_cards_for_chunk(self, *, pdf_path, chunk, system_prompt, previous_questions):  # type: ignore[no-untyped-def]
            seen_prompts.append(system_prompt)
            return [
                Flashcard(
                    front="Cos'è il nucleo?",
                    back="L'organello che contiene il DNA.",
                    slide_page=1,
                    tags=["cellula"],
                )
            ]

    # 1. Explicit language="Italian" and include_tags=False
    cfg_it = _make_config(
        tmp_path / "run_it",
        in_dir,
        out_dir,
        language="Italian",
        include_tags=False,
    )
    summary = run_pipeline(cfg_it, provider=CaptureProvider())
    assert summary.total_pdfs == 1
    assert summary.processed == 1
    assert "Italian" in seen_prompts[0]
    assert "DISABLED" in seen_prompts[0]

    md_text = (out_dir / "01_Cellula.md").read_text(encoding="utf-8")
    assert "tags:" not in md_text
    assert "Tags:" not in md_text

    # 2. language="auto" instructs matching slide language
    seen_prompts.clear()
    cfg_auto = _make_config(
        tmp_path / "run_auto",
        in_dir,
        tmp_path / "out_auto",
        language="auto",
        include_tags=True,
    )
    run_pipeline(cfg_auto, provider=CaptureProvider())
    assert "same language as the lecture slides" in seen_prompts[0]
