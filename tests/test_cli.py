"""Tests for Typer CLI commands and cross-platform launcher."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from typer.testing import CliRunner

from uniflashcards import __version__
from uniflashcards.cache import FlashcardCache, compute_file_sha256
from uniflashcards.cli import app
from uniflashcards.launcher import (
    build_obsidian_uri,
    find_anki_command,
    launch_anki_and_obsidian,
)
from uniflashcards.models import Flashcard, LectureDeck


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
    vault_dir = tmp_path / "Vault"
    vault_dir.mkdir()
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(cache_dir))

    res_init = runner.invoke(
        app,
        [
            "init",
            "--non-interactive",
            "--config",
            str(cfg_file),
            "--vault",
            str(vault_dir),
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


def test_cli_run_dry_run_and_render_from_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_file = tmp_path / "cfg" / "config.toml"
    cache_dir = tmp_path / "cache"
    in_dir = tmp_path / "slides"
    out_dir = tmp_path / "vault" / "Stats"
    in_dir.mkdir()
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(cache_dir))

    pdf = _make_pdf(in_dir / "01_Probability.pdf", pages=12)

    runner.invoke(
        app,
        ["init", "--non-interactive", "--config", str(cfg_file), "--vault", str(tmp_path / "vault")],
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
            "--no-open",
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
            "--no-open",
        ],
    )
    assert res_render.exit_code == 0
    assert "rendered" in res_render.output
    md_path = out_dir / "01_Probability.md"
    assert md_path.is_file()
    content = md_path.read_text(encoding="utf-8")
    assert "TARGET DECK: Statistics\n" in content
    assert "![[Statistics_01_Probability_slide_03.png]]" in content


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
            "--no-open",
        ],
    )
    assert res.exit_code == 1
    assert "failed" in res.output


def test_launcher_uri_and_detached_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vault = tmp_path / "My Study Vault"
    vault.mkdir()
    note = vault / "Bio" / "01_Intro.md"
    note.parent.mkdir()
    note.write_text("hi", encoding="utf-8")

    uri = build_obsidian_uri(vault, note)
    assert uri == "obsidian://open?vault=My%20Study%20Vault&file=Bio%2F01_Intro.md"
    assert build_obsidian_uri(None) == ""

    monkeypatch.setattr("uniflashcards.launcher.shutil.which", lambda name: "/usr/bin/anki" if name == "anki" else None)
    assert find_anki_command() == ["/usr/bin/anki"]
    assert find_anki_command("custom-anki --profile Study") == ["custom-anki", "--profile", "Study"]

    launched: list[list[str]] = []
    monkeypatch.setattr("uniflashcards.launcher.launch_detached", lambda cmd: launched.append(cmd) or True)
    monkeypatch.setattr("uniflashcards.launcher.open_uri_detached", lambda u: launched.append([u]) or True)
    monkeypatch.setattr("uniflashcards.launcher.time.sleep", lambda _: None)

    status = launch_anki_and_obsidian(vault)
    assert status == {"anki": True, "obsidian": True}
    assert launched[0] == ["/usr/bin/anki"]
    assert launched[1] == ["obsidian://open?vault=My%20Study%20Vault"]


def test_cli_requires_explicit_target_and_never_autoruns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uni = tmp_path / "Documents" / "Uni"
    vault = tmp_path / "Documents" / "Vault1" / "UniVault"
    (uni / "Stats").mkdir(parents=True)
    (uni / "PastExam").mkdir(parents=True)
    vault.mkdir(parents=True)

    _make_pdf(uni / "Stats" / "01_Distributions.pdf", pages=2)
    _make_pdf(uni / "PastExam" / "old_exam.pdf", pages=2)

    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(cache_dir))

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f"""[general]
input_root = "{uni.as_posix()}"
output_root = "Flashcards/Active"
obsidian_vault = "{vault.as_posix()}"
attachments_dir = "Media/uniflashcards"
auto_open_apps = true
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

    launch_calls: list[Path | None] = []
    monkeypatch.setattr("uniflashcards.pipeline.create_provider", lambda *a, **kw: _FakeProvider())
    monkeypatch.setattr(
        "uniflashcards.cli.launch_anki_and_obsidian",
        lambda vault_path, **kw: launch_calls.append(vault_path) or {"anki": True, "obsidian": True},
    )

    # 1. Bare `uniflashcards` and `uniflashcards --config ...` print help, exit 0, and touch nothing
    for args in ([], ["--config", str(cfg_file)]):
        res_bare = runner.invoke(app, args)
        assert res_bare.exit_code == 0
        assert "Usage: uniflashcards" in res_bare.output
    assert called_files == []
    assert not (vault / "Flashcards").exists()

    # 2. `uniflashcards run` and `uniflashcards render` without course/--profile exit 1
    for sub in ("run", "render"):
        res_missing = runner.invoke(app, [sub, "--config", str(cfg_file)])
        assert res_missing.exit_code == 1
        assert "required" in res_missing.output.lower()
    assert called_files == []

    # 3. `uniflashcards run Stats --config ...` processes ONLY Stats/ and ignores PastExam/
    res_stats = runner.invoke(app, ["run", "Stats", "--config", str(cfg_file)])
    assert res_stats.exit_code == 0
    assert called_files == ["01_Distributions.pdf"]

    stats_md = vault / "Flashcards" / "Active" / "Stats" / "01_Distributions.md"
    assert stats_md.is_file()
    assert not (vault / "Flashcards" / "Active" / "PastExam").exists()
    assert "TARGET DECK: Stats::01_Distributions" in stats_md.read_text(encoding="utf-8")
    assert any("Statistics" in p for p in seen_prompts)
    assert launch_calls == [vault.resolve()]

    # 4. `uniflashcards render Stats --config ... --flat-deck --no-open` re-renders ONLY Stats/
    res_render = runner.invoke(
        app,
        ["render", "Stats", "--config", str(cfg_file), "--flat-deck", "--no-open"],
    )
    assert res_render.exit_code == 0
    assert "TARGET DECK: Stats\n" in stats_md.read_text(encoding="utf-8")
    assert not (vault / "Flashcards" / "Active" / "PastExam").exists()
    assert called_files == ["01_Distributions.pdf"]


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

    def fake_create_provider(name, cfg, rate_limiter=None, on_fallback=None, on_retry=None):  # type: ignore[no-untyped-def]
        captured.append((list(cfg.fallback_models), cfg.fallback_on_transient))
        raise RuntimeError("Quota error: " + ("detail " * 40))

    monkeypatch.setattr("uniflashcards.pipeline.create_provider", fake_create_provider)

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("[general]\nauto_open_apps = false\n", encoding="utf-8")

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
            "--no-open",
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
auto_open_apps = false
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

    def fake_create_provider(name, cfg, rate_limiter=None, on_fallback=None, on_retry=None):  # type: ignore[no-untyped-def]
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
            "--no-open",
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
            "--no-open",
        ],
    )
    assert res_on.exit_code == 0
    assert "120 DPI" in res_on.output
    assert "enabled" in res_on.output
    assert seen_cfgs == [(False, 96), (True, 120)]


