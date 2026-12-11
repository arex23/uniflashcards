"""Tests for Typer CLI commands (`init`, `run`, `sync`, `render`, `presets`, `profiles`) and launcher."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from typer.testing import CliRunner

from uniflashcards import __version__
from uniflashcards.anki_connect import AnkiConnectionError
from uniflashcards.cache import FlashcardCache, compute_file_sha256
from uniflashcards.cli import app
from uniflashcards.launcher import find_anki_command, launch_anki
from uniflashcards.models import (
    Flashcard,
    LectureDeck,
    SyncFileResult,
    SyncFileStatus,
    SyncSummary,
)


runner = CliRunner()


def _make_pdf(path: Path, pages: int = 3) -> Path:
    with pymupdf.open() as doc:
        for i in range(1, pages + 1):
            page = doc.new_page(width=300, height=200)
            page.insert_text((30, 50), f"Slide {i}")
        doc.save(str(path))
    return path


def test_cli_version_init_presets_and_profiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert __version__ in res_ver.output

    cfg_file = tmp_path / "cfg" / "config.toml"
    cache_dir = tmp_path / "cache"
    out_root = tmp_path / "Flashcards"
    out_root.mkdir()
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(cache_dir))

    res_init = runner.invoke(
        app,
        [
            "init",
            "--non-interactive",
            "--config",
            str(cfg_file),
            "--output-root",
            str(out_root),
        ],
    )
    assert res_init.exit_code == 0
    assert cfg_file.is_file()
    prompts_dir = cfg_file.parent / "prompts"
    assert (prompts_dir / "default.md").is_file()
    assert (prompts_dir / "statistics.md").is_file()
    assert (prompts_dir / "genomics.md").is_file()

    res_presets = runner.invoke(app, ["presets", "--config", str(cfg_file)])
    assert res_presets.exit_code == 0
    assert "statistics" in res_presets.output
    assert "genomics" in res_presets.output

    res_show = runner.invoke(app, ["presets", "--config", str(cfg_file), "--show", "genomics"])
    assert res_show.exit_code == 0
    assert "ChIP-seq" in res_show.output

    res_profiles = runner.invoke(app, ["profiles", "--config", str(cfg_file)])
    assert res_profiles.exit_code == 0
    assert "gemini" in res_profiles.output
    assert "AnkiConnect URL" in res_profiles.output


def test_cli_run_dry_run_and_render_from_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_file = tmp_path / "cfg" / "config.toml"
    cache_dir = tmp_path / "cache"
    in_dir = tmp_path / "slides"
    out_dir = tmp_path / "Flashcards" / "Stats"
    in_dir.mkdir()
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(cache_dir))

    pdf = _make_pdf(in_dir / "01_Probability.pdf", pages=12)

    runner.invoke(
        app,
        [
            "init",
            "--non-interactive",
            "--config",
            str(cfg_file),
            "--output-root",
            str(tmp_path / "Flashcards"),
        ],
    )

    res_dry = runner.invoke(
        app,
        [
            "run",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--out-dir",
            str(out_dir),
            "--deck",
            "Statistics",
            "--chunk-size",
            "5",
            "--dry-run",
            "--no-sync",
        ],
    )
    assert res_dry.exit_code == 0
    assert "dry-run" in res_dry.output
    assert not out_dir.exists()

    # Populate cache directly and verify `uniflashcards render` works with zero API calls
    sha = compute_file_sha256(pdf)
    cache = FlashcardCache(cache_dir)
    cache.save_deck(
        LectureDeck(
            source_pdf=pdf.name,
            source_sha256=sha,
            total_pages=12,
            provider="gemini",
            model="gemini-2.5-flash",
            preset="statistics",
            cards=[
                Flashcard(
                    front="What is Bayes' theorem?",
                    back=r"$$P(A \mid B) = \frac{P(B \mid A)P(A)}{P(B)}$$",
                    slide_page=3,
                    tags=["bayes"],
                    needs_slide_image=True,
                )
            ],
        ),
        pdf,
    )

    sync_calls: list[list[Path]] = []
    monkeypatch.setattr(
        "uniflashcards.cli.sync_markdown_files",
        lambda md_files, cfg, on_event=None: (
            sync_calls.append(list(md_files))
            or SyncSummary.from_results(
                [
                    SyncFileResult(
                        md_path=md_files[0],
                        deck="Statistics",
                        status=SyncFileStatus.SYNCED,
                        added=1,
                    )
                ],
                0.1,
            )
        ),
    )

    # Render without --sync does NOT sync to Anki
    res_render = runner.invoke(
        app,
        [
            "render",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--out-dir",
            str(out_dir),
            "--deck",
            "Statistics",
            "--flat-deck",
        ],
    )
    assert res_render.exit_code == 0
    assert "rendered" in res_render.output
    assert sync_calls == []
    md_path = out_dir / "01_Probability.md"
    assert md_path.is_file()
    content = md_path.read_text(encoding="utf-8")
    assert "deck: Statistics\n" in content
    assert "![Slide 3](attachments/Statistics_01_Probability_slide_03.png)" in content
    assert (out_dir / "attachments" / "Statistics_01_Probability_slide_03.png").is_file()

    # Render with --sync DOES sync rendered files
    res_render_sync = runner.invoke(
        app,
        [
            "render",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--out-dir",
            str(out_dir),
            "--deck",
            "Statistics",
            "--flat-deck",
            "--sync",
        ],
    )
    assert res_render_sync.exit_code == 0
    assert sync_calls == [[md_path.resolve()]]


def test_cli_run_exits_nonzero_on_failed_pdf(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_file = tmp_path / "cfg" / "config.toml"
    cache_dir = tmp_path / "cache"
    in_dir = tmp_path / "slides"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "broken.pdf").write_bytes(b"corrupt")
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(cache_dir))

    res = runner.invoke(
        app,
        [
            "run",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--out-dir",
            str(out_dir),
            "--no-sync",
        ],
    )
    assert res.exit_code == 1
    assert "failed" in res.output


def test_launcher_anki_detection_and_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "uniflashcards.launcher.shutil.which",
        lambda name: "/usr/bin/anki" if name == "anki" else None,
    )
    assert find_anki_command() == ["/usr/bin/anki"]
    assert find_anki_command("custom-anki --profile Study") == ["custom-anki", "--profile", "Study"]

    launched: list[list[str]] = []
    monkeypatch.setattr("uniflashcards.launcher.launch_detached", lambda cmd: launched.append(cmd) or True)

    assert launch_anki() is True
    assert launched == [["/usr/bin/anki"]]

    monkeypatch.setattr("uniflashcards.launcher.find_anki_command", lambda _="": None)
    assert launch_anki() is False


def test_launcher_macos_app_bundle_and_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uniflashcards.launcher as launcher_mod

    monkeypatch.setattr(launcher_mod, "_is_windows", lambda: False)
    monkeypatch.setattr(launcher_mod, "_is_macos", lambda: True)
    monkeypatch.setattr(launcher_mod.shutil, "which", lambda name: "/usr/bin/open" if name == "open" else None)

    home_apps = tmp_path / "home" / "Applications" / "Anki.app"
    home_apps.mkdir(parents=True)
    monkeypatch.setattr(launcher_mod.Path, "home", classmethod(lambda cls: tmp_path / "home"))

    # Mock Path.is_dir so /Applications/Anki.app isn't picked unless tested, and ~/Applications/Anki.app is detected
    real_is_dir = Path.is_dir

    def fake_is_dir(self: Path) -> bool:
        if str(self) == "/Applications/Anki.app":
            return False
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", fake_is_dir)
    assert find_anki_command() == ["open", "-a", str(home_apps)]

    # System /Applications/Anki.app takes precedence when present
    def fake_is_dir_sys(self: Path) -> bool:
        if str(self) == "/Applications/Anki.app":
            return True
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", fake_is_dir_sys)
    assert find_anki_command() == ["open", "-a", "/Applications/Anki.app"]

    # Explicit anki_cmd = "/Applications/Anki.app" wraps with `open -a` instead of failing to exec directory
    assert find_anki_command("/Applications/Anki.app") == ["open", "-a", "/Applications/Anki.app"]


def test_cli_requires_explicit_target_and_handles_auto_sync_and_no_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uni = tmp_path / "Documents" / "Uni"
    out_root = tmp_path / "Documents" / "Flashcards"
    (uni / "Stats").mkdir(parents=True)
    (uni / "PastExam").mkdir(parents=True)
    out_root.mkdir(parents=True)

    _make_pdf(uni / "Stats" / "01_Distributions.pdf", pages=2)
    _make_pdf(uni / "PastExam" / "old_exam.pdf", pages=2)

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(cache_dir))

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f"""[general]
input_root = "{uni.as_posix()}"
output_root = "{out_root.as_posix()}"
attachments_dir = "attachments"
auto_sync = true
default_provider = "gemini"

[providers.gemini]
type = "gemini"
model = "gemini-2.5-flash"

[profiles.stats]
preset = "statistics"
""",
        encoding="utf-8",
    )

    called_files: list[str] = []
    seen_prompts: list[str] = []

    class _FakeProvider:
        provider_name = "gemini"
        model_name = "gemini-2.5-flash"

        def generate_cards_for_chunk(self, *, pdf_path, chunk, system_prompt, previous_questions):  # type: ignore[no-untyped-def]
            called_files.append(pdf_path.name)
            seen_prompts.append(system_prompt)
            return [
                Flashcard(
                    front=f"Key concept in {pdf_path.stem}?",
                    back="Concise answer.",
                    slide_page=1,
                    tags=["core"],
                )
            ]

    synced_batches: list[list[Path]] = []

    def fake_sync_markdown_files(md_files, sync_cfg, on_event=None):  # type: ignore[no-untyped-def]
        synced_batches.append(list(md_files))
        return SyncSummary.from_results(
            [
                SyncFileResult(
                    md_path=md_files[0],
                    deck="Stats::01_Distributions",
                    status=SyncFileStatus.SYNCED,
                    added=1,
                )
            ],
            0.05,
        )

    monkeypatch.setattr("uniflashcards.pipeline.create_provider", lambda *a, **kw: _FakeProvider())
    monkeypatch.setattr("uniflashcards.cli.sync_markdown_files", fake_sync_markdown_files)

    # 1. Bare `uniflashcards` and `uniflashcards --config ...` print help, exit 0, touch nothing
    for args in ([], ["--config", str(cfg_file)]):
        res_bare = runner.invoke(app, args)
        assert res_bare.exit_code == 0
        assert "Usage: uniflashcards" in res_bare.output
    assert called_files == []
    assert not (out_root / "Stats").exists()

    # 2. `run`, `render`, and `sync` without course/--profile exit 1
    for sub in ("run", "render", "sync"):
        res_missing = runner.invoke(app, [sub, "--config", str(cfg_file)])
        assert res_missing.exit_code == 1
        assert "required" in res_missing.output.lower()
    assert called_files == []

    # 3. `uniflashcards run Stats` processes ONLY Stats/ and auto-syncs generated .md
    res_stats = runner.invoke(app, ["run", "Stats", "--config", str(cfg_file)])
    assert res_stats.exit_code == 0
    assert called_files == ["01_Distributions.pdf"]

    stats_md = out_root / "Stats" / "01_Distributions.md"
    assert stats_md.is_file()
    assert not (out_root / "PastExam").exists()
    assert "deck: Stats::01_Distributions" in stats_md.read_text(encoding="utf-8")
    assert any("Statistics" in p for p in seen_prompts)
    assert synced_batches == [[stats_md.resolve()]]

    # 4. `run Stats --force --no-sync` skips Anki sync
    synced_batches.clear()
    res_nosync = runner.invoke(app, ["run", "Stats", "--config", str(cfg_file), "--force", "--no-sync"])
    assert res_nosync.exit_code == 0
    assert synced_batches == []

    # 5. If AnkiConnect fails during `run` auto-sync, `.md` is still preserved and CLI exits 1 with sync tip
    def fail_sync(*a, **kw):  # type: ignore[no-untyped-def]
        raise AnkiConnectionError("AnkiConnect unreachable")

    monkeypatch.setattr("uniflashcards.cli.sync_markdown_files", fail_sync)
    res_conn_err = runner.invoke(app, ["run", "Stats", "--config", str(cfg_file), "--force"])
    assert res_conn_err.exit_code == 1
    assert stats_md.is_file()
    assert "uniflashcards sync" in res_conn_err.output


def test_cli_sync_command_targets_and_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_root = tmp_path / "Flashcards"
    stats_dir = out_root / "Stats"
    stats_dir.mkdir(parents=True)
    md_file = stats_dir / "01_Bayes.md"
    md_file.write_text("---\ndeck: Stats::01_Bayes\n---\n\n### Front\nQ\n\n### Back\nA\n", encoding="utf-8")

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f"""[general]
output_root = "{out_root.as_posix()}"

[profiles.stats]
output_subdir = "Stats"
""",
        encoding="utf-8",
    )

    seen_sync_cfgs: list[object] = []

    def fake_sync_target(sync_cfg, on_event=None):  # type: ignore[no-untyped-def]
        seen_sync_cfgs.append(sync_cfg)
        return SyncSummary.from_results(
            [
                SyncFileResult(
                    md_path=md_file,
                    deck="Stats::01_Bayes",
                    status=SyncFileStatus.DRY_RUN if sync_cfg.dry_run else SyncFileStatus.SYNCED,
                    added=1,
                )
            ],
            0.02,
        )

    monkeypatch.setattr("uniflashcards.cli.sync_target", fake_sync_target)

    # 1. Course shorthand + --no-delete + --dry-run
    res_course = runner.invoke(
        app,
        ["sync", "Stats", "--config", str(cfg_file), "--no-delete", "--dry-run"],
    )
    assert res_course.exit_code == 0
    assert seen_sync_cfgs[-1].target_path == stats_dir.resolve()  # type: ignore[attr-defined]
    assert seen_sync_cfgs[-1].delete_removed_cards is False  # type: ignore[attr-defined]
    assert seen_sync_cfgs[-1].dry_run is True  # type: ignore[attr-defined]

    # 2. Single .md file path
    res_file = runner.invoke(app, ["sync", str(md_file), "--config", str(cfg_file)])
    assert res_file.exit_code == 0
    assert seen_sync_cfgs[-1].target_path == md_file.resolve()  # type: ignore[attr-defined]

    # 3. --profile stats
    res_prof = runner.invoke(app, ["sync", "--profile", "stats", "--config", str(cfg_file)])
    assert res_prof.exit_code == 0
    assert seen_sync_cfgs[-1].target_path == stats_dir.resolve()  # type: ignore[attr-defined]


def test_cli_fallback_models_flag_and_truncated_error_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uniflashcards.cli import _truncate_detail

    long_err = "Line1\nLine2 " + ("x" * 300)
    truncated = _truncate_detail(long_err, max_len=120)
    assert len(truncated) == 120
    assert truncated.endswith("…")
    assert "\n" not in truncated

    in_dir = tmp_path / "slides"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _make_pdf(in_dir / "01_Test.pdf", pages=2)
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(tmp_path / "cache"))

    captured: list[tuple[list[str], bool]] = []

    def fake_create_provider(name, cfg, rate_limiter=None, on_fallback=None, on_retry=None, **kw):  # type: ignore[no-untyped-def]
        captured.append((list(cfg.fallback_models), cfg.fallback_on_transient))
        raise RuntimeError("Quota error: " + ("detail " * 40))

    monkeypatch.setattr("uniflashcards.pipeline.create_provider", fake_create_provider)

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[general]\nauto_sync = false\n", encoding="utf-8")

    custom_cache = tmp_path / "isolated_cache"
    res = runner.invoke(
        app,
        [
            "run",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--cache-dir",
            str(custom_cache),
            "--out-dir",
            str(out_dir),
            "--model",
            "gemini-4-hydrogen",
            "--fallback-models",
            "gemini-3.8-flash, gemini-3.5-flash-lite",
            "--fallback-on-transient",
            "--no-sync",
        ],
    )
    assert res.exit_code == 1
    assert captured == [(["gemini-3.8-flash", "gemini-3.5-flash-lite"], True)]
    for model_id in ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"):
        assert model_id in res.output
    assert "fallback-on-transient" in res.output
    assert "…" in res.output


def test_cli_thinking_and_image_dpi_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_dir = tmp_path / "slides"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _make_pdf(in_dir / "01_Test.pdf", pages=2)
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(tmp_path / "cache"))

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        """[general]
auto_sync = false
default_provider = "mimo"

[providers.mimo]
type = "openai_compat"
base_url = "https://api.xiaomimimo.com/v1"
model = "mimo-v2.6-flash"
api_key_env = ""
input_mode = "images"
image_dpi = 96
""",
        encoding="utf-8",
    )

    seen_cfgs: list[tuple[bool, int]] = []

    class _FakeProvider:
        provider_name = "mimo"
        model_name = "mimo-v2.6-flash"

        def generate_cards_for_chunk(self, *, pdf_path, chunk, system_prompt, previous_questions):  # type: ignore[no-untyped-def]
            return [Flashcard(front="Q?", back="A", slide_page=1)]

    def fake_create_provider(name, cfg, rate_limiter=None, on_fallback=None, on_retry=None, **kw):  # type: ignore[no-untyped-def]
        seen_cfgs.append((cfg.thinking, cfg.image_dpi))
        return _FakeProvider()

    monkeypatch.setattr("uniflashcards.pipeline.create_provider", fake_create_provider)

    # Default: thinking disabled, image_dpi=96
    res_off = runner.invoke(
        app,
        [
            "run",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--cache-dir",
            str(tmp_path / "cache_off"),
            "--out-dir",
            str(out_dir / "off"),
            "--no-sync",
        ],
    )
    assert res_off.exit_code == 0
    assert "96 DPI" in res_off.output
    assert "disabled" in res_off.output

    # Override via CLI: --thinking --image-dpi 120
    res_on = runner.invoke(
        app,
        [
            "run",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--cache-dir",
            str(tmp_path / "cache_on"),
            "--out-dir",
            str(out_dir / "on"),
            "--thinking",
            "--image-dpi",
            "120",
            "--no-sync",
        ],
    )
    assert res_on.exit_code == 0
    assert "120 DPI" in res_on.output
    assert "enabled" in res_on.output
    assert seen_cfgs == [(False, 96), (True, 120)]


def test_cli_init_run_and_render_language_and_no_tags_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from uniflashcards.config import load_config

    cfg_file = tmp_path / "cfg" / "config.toml"
    cache_dir = tmp_path / "cache"
    in_dir = tmp_path / "slides"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _make_pdf(in_dir / "01_Intro.pdf", pages=2)
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(cache_dir))

    res_init = runner.invoke(
        app,
        [
            "init",
            "--non-interactive",
            "--config",
            str(cfg_file),
            "--output-root",
            str(out_dir),
            "--language",
            "Italian",
            "--no-tags",
        ],
    )
    assert res_init.exit_code == 0
    loaded_cfg, _ = load_config(cfg_file)
    assert loaded_cfg.general.language == "Italian"
    assert loaded_cfg.general.include_tags is False

    seen_calls: list[tuple[str, bool, str]] = []

    class _FakeProvider:
        provider_name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        def generate_cards_for_chunk(self, *, pdf_path, chunk, system_prompt, previous_questions):  # type: ignore[no-untyped-def]
            seen_calls[-1] = (seen_calls[-1][0], seen_calls[-1][1], system_prompt)
            return [
                Flashcard(
                    front="Domanda?",
                    back="Risposta.",
                    slide_page=1,
                    tags=["corso"],
                )
            ]

    def fake_create_provider(name, cfg, rate_limiter=None, on_fallback=None, on_retry=None, **kw):  # type: ignore[no-untyped-def]
        seen_calls.append((str(kw.get("language", "")), bool(kw.get("include_tags", True)), ""))
        return _FakeProvider()

    monkeypatch.setattr("uniflashcards.pipeline.create_provider", fake_create_provider)

    res_run = runner.invoke(
        app,
        [
            "run",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--out-dir",
            str(out_dir),
            "--language",
            "Spanish",
            "--no-tags",
            "--no-sync",
        ],
    )
    assert res_run.exit_code == 0
    assert "Spanish" in res_run.output
    assert "no-tags" in res_run.output
    assert seen_calls[0][0] == "Spanish"
    assert seen_calls[0][1] is False
    assert "Spanish" in seen_calls[0][2]

    md_path = out_dir / "01_Intro.md"
    assert "tags:" not in md_path.read_text(encoding="utf-8")
    assert "Tags:" not in md_path.read_text(encoding="utf-8")

    # `render --tags` restores tags from cached LectureDeck without calling provider
    res_render_tags = runner.invoke(
        app,
        [
            "render",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--out-dir",
            str(out_dir),
            "--tags",
        ],
    )
    assert res_render_tags.exit_code == 0
    assert "Tags: corso" in md_path.read_text(encoding="utf-8")
    assert len(seen_calls) == 1

    # `render --no-tags` omits tags again
    res_render_no_tags = runner.invoke(
        app,
        [
            "render",
            str(in_dir),
            "--config",
            str(cfg_file),
            "--out-dir",
            str(out_dir),
            "--no-tags",
        ],
    )
    assert res_render_no_tags.exit_code == 0
    assert "Tags:" not in md_path.read_text(encoding="utf-8")
    assert "tags:" not in md_path.read_text(encoding="utf-8")

