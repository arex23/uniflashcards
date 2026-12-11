"""Tests for configuration loading, saving, paths, and run-resolution precedence."""

from __future__ import annotations

from pathlib import Path

import pytest

from uniflashcards.config import (
    AppConfig,
    ConfigError,
    GeneralConfig,
    ProfileConfig,
    ProviderConfig,
    generate_default_config_toml,
    get_app_paths,
    load_config,
    load_env_files,
    resolve_run_config,
    save_config,
)


def test_config_toml_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "nested" / "config.toml"
    cfg = AppConfig(
        general=GeneralConfig(
            obsidian_vault=str(tmp_path / "Vault"),
            concurrency=4,
            requests_per_minute=10,
            auto_open_apps=False,
        ),
        providers={
            "gemini": ProviderConfig(model="gemini-2.5-pro", max_pages_per_chunk=15),
            "deepseek": ProviderConfig(
                type="openai_compat",
                base_url="https://api.deepseek.com/v1",
                model="deepseek-chat",
                api_key_env="DEEPSEEK_API_KEY",
                input_mode="text",
            ),
        },
        profiles={
            "epigenomics": ProfileConfig(
                input_dir=str(tmp_path / "slides"),
                output_subdir="University/Epigenomics",
                deck="Epigenomics",
                preset="genomics",
            )
        },
    )

    save_config(cfg, cfg_path)
    loaded, loaded_path = load_config(cfg_path)

    assert loaded_path == cfg_path.resolve()
    assert loaded.general.concurrency == 4
    assert loaded.general.requests_per_minute == 10
    assert loaded.general.auto_open_apps is False
    assert loaded.providers["gemini"].model == "gemini-2.5-pro"
    assert loaded.providers["deepseek"].input_mode == "text"
    assert loaded.profiles["epigenomics"].preset == "genomics"


def test_provider_config_validation() -> None:
    with pytest.raises(ValueError, match="base_url"):
        ProviderConfig(type="openai_compat", base_url="")

    prov = ProviderConfig(type="openai_compat", base_url="http://localhost:11434/v1")
    assert prov.input_mode == "images"

    prov_text = ProviderConfig(
        type="openai_compat",
        base_url="https://api.deepseek.com/v1",
        input_mode="text",
    )
    assert prov_text.input_mode == "text"


def test_get_app_paths_env_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_cfg = tmp_path / "env_cfg" / "my.toml"
    env_cache = tmp_path / "env_cache"
    monkeypatch.setenv("UNIFLASHCARDS_CONFIG", str(env_cfg))
    monkeypatch.setenv("UNIFLASHCARDS_CACHE_DIR", str(env_cache))

    paths_from_env = get_app_paths()
    assert paths_from_env.config_file == env_cfg.resolve()
    assert paths_from_env.prompts_dir == env_cfg.resolve().parent / "prompts"
    assert paths_from_env.cache_dir == env_cache.resolve()

    explicit_cfg = tmp_path / "explicit" / "config.toml"
    explicit_cache = tmp_path / "explicit_cache"
    paths_override = get_app_paths(config_override=explicit_cfg, cache_dir_override=explicit_cache)
    assert paths_override.config_file == explicit_cfg.resolve()
    assert paths_override.cache_dir == explicit_cache.resolve()


def test_load_env_files_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cwd_dir = tmp_path / "proj"
    cfg_dir = tmp_path / "global_cfg"
    cwd_dir.mkdir()
    cfg_dir.mkdir()

    (cwd_dir / ".env").write_text("KEY_A=from_cwd\nKEY_B=from_cwd\n", encoding="utf-8")
    (cfg_dir / ".env").write_text("KEY_B=from_global\nKEY_C=from_global\n", encoding="utf-8")

    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("KEY_A", "from_shell")
    monkeypatch.delenv("KEY_B", raising=False)
    monkeypatch.delenv("KEY_C", raising=False)

    load_env_files(cfg_dir)

    import os

    assert os.environ["KEY_A"] == "from_shell"
    assert os.environ["KEY_B"] == "from_cwd"
    assert os.environ["KEY_C"] == "from_global"


def test_resolve_run_config_precedence_and_errors(tmp_path: Path) -> None:
    vault = tmp_path / "ObsidianVault"
    slides = tmp_path / "Slides"
    slides.mkdir()
    vault.mkdir()

    cfg = AppConfig(
        general=GeneralConfig(
            obsidian_vault=str(vault),
            attachments_dir="attachments/uniflashcards",
            concurrency=3,
            default_provider="gemini",
        ),
        providers={
            "gemini": ProviderConfig(model="gemini-2.5-flash", max_pages_per_chunk=20),
            "deepseek": ProviderConfig(
                type="openai_compat",
                base_url="https://api.deepseek.com/v1",
                model="deepseek-chat",
                api_key_env="DEEPSEEK_API_KEY",
                input_mode="text",
                max_pages_per_chunk=15,
            ),
        },
        profiles={
            "epi": ProfileConfig(
                input_dir=str(slides),
                output_subdir="University/Epigenomics",
                deck="Epigenomics",
                preset="genomics",
                deck_mode="subdeck",
                provider="gemini",
                model="gemini-2.5-pro",
                chunk_size=12,
                embed_visual_slides=True,
            )
        },
    )
    paths = get_app_paths(
        config_override=tmp_path / "cfg" / "config.toml",
        cache_dir_override=tmp_path / "cache",
    )

    resolved = resolve_run_config(
        cfg,
        paths,
        profile_name="epi",
        provider_name="deepseek",
        model="deepseek-reasoner",
        deck_mode="flat",
        embed_visual_slides=False,
        concurrency=2,
        requests_per_minute=6,
    )

    assert resolved.input_dir == slides.resolve()
    assert resolved.output_dir == (vault / "University" / "Epigenomics").resolve()
    assert resolved.attachments_dir == (vault / "attachments" / "uniflashcards").resolve()
    assert resolved.deck == "Epigenomics"
    assert resolved.deck_mode == "flat"
    assert resolved.preset == "genomics"
    assert resolved.provider_name == "deepseek"
    assert resolved.provider.model == "deepseek-reasoner"
    assert resolved.provider.max_pages_per_chunk == 12
    assert resolved.embed_visual_slides is False
    assert resolved.concurrency == 2
    assert resolved.requests_per_minute == 6

    # Missing input_dir & profile
    with pytest.raises(ConfigError, match="input directory"):
        resolve_run_config(cfg, paths)

    # Unknown profile
    with pytest.raises(ConfigError, match="Unknown profile"):
        resolve_run_config(cfg, paths, profile_name="missing")

    # Unknown provider
    with pytest.raises(ConfigError, match="Unknown provider"):
        resolve_run_config(cfg, paths, input_dir=slides, provider_name="unknown")

    # Missing both obsidian_vault and --out-dir
    no_vault_cfg = AppConfig()
    with pytest.raises(ConfigError, match="No output directory"):
        resolve_run_config(no_vault_cfg, paths, input_dir=slides)

    # --out-dir works without obsidian_vault and puts attachments under out_dir
    out_only = resolve_run_config(no_vault_cfg, paths, input_dir=slides, out_dir=tmp_path / "out")
    assert out_only.output_dir == (tmp_path / "out").resolve()
    assert out_only.attachments_dir == (tmp_path / "out" / "attachments" / "uniflashcards").resolve()


def test_malformed_toml_raises_config_error(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("[general\nconcurrency = 'oops'", encoding="utf-8")
    with pytest.raises(ConfigError, match="Malformed TOML"):
        load_config(bad_cfg)


def test_generate_default_config_toml_parses_cleanly(tmp_path: Path) -> None:
    toml_str = generate_default_config_toml(
        input_root="/tmp/Uni",
        output_root="Flashcards/Active",
        obsidian_vault="/tmp/MyVault",
        attachments_dir="Media/uniflashcards",
    )
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(toml_str, encoding="utf-8")
    loaded, _ = load_config(cfg_path)
    assert loaded.general.input_root == "/tmp/Uni"
    assert loaded.general.output_root == "Flashcards/Active"
    assert loaded.general.obsidian_vault == "/tmp/MyVault"
    assert loaded.general.attachments_dir == "Media/uniflashcards"
    assert "gemini" in loaded.providers
    assert loaded.providers["gemini"].fallback_on_transient is False
    assert loaded.providers["gemini"].request_timeout_seconds == 120


def test_course_shorthand_and_explicit_target_required(tmp_path: Path) -> None:
    uni = tmp_path / "Uni"
    vault = tmp_path / "Vault1" / "UniVault"
    stats = uni / "Stats"
    past_exam = uni / "PastExam"
    stats.mkdir(parents=True)
    past_exam.mkdir(parents=True)
    vault.mkdir(parents=True)
    (stats / "01.pdf").write_bytes(b"%PDF-1.4")
    (past_exam / "old.pdf").write_bytes(b"%PDF-1.4")

    cfg = AppConfig(
        general=GeneralConfig(
            input_root=str(uni),
            output_root="Flashcards/Active",
            obsidian_vault=str(vault),
            attachments_dir="Media/uniflashcards",
        ),
        profiles={"stats": ProfileConfig(preset="statistics")},
    )
    paths = get_app_paths(
        config_override=tmp_path / "cfg" / "config.toml",
        cache_dir_override=tmp_path / "cache",
    )

    # Even with input_root configured, omitting input_dir and profile_name must raise ConfigError
    with pytest.raises(ConfigError, match="course name, input directory, or --profile is required"):
        resolve_run_config(cfg, paths)

    # Exact and case-insensitive shorthand resolve to Uni/Stats -> Flashcards/Active/Stats and attach [profiles.stats]
    for name in ("Stats", "stats"):
        resolved = resolve_run_config(cfg, paths, input_dir=Path(name))
        assert resolved.input_dir == stats.resolve()
        assert resolved.output_dir == (vault / "Flashcards" / "Active" / "Stats").resolve()
        assert resolved.attachments_dir == (vault / "Media" / "uniflashcards").resolve()
        assert resolved.preset == "statistics"

    # Another folder without a matching profile uses output_root/<Course> and default preset
    bio_dir = uni / "Bio"
    bio_dir.mkdir()
    resolved_bio = resolve_run_config(cfg, paths, input_dir=Path("Bio"))
    assert resolved_bio.input_dir == bio_dir.resolve()
    assert resolved_bio.output_dir == (vault / "Flashcards" / "Active" / "Bio").resolve()
    assert resolved_bio.preset == "default"


def test_fallback_models_toml_roundtrip_and_precedence(tmp_path: Path) -> None:
    slides = tmp_path / "Slides"
    slides.mkdir()
    cfg_path = tmp_path / "config.toml"

    cfg = AppConfig(
        general=GeneralConfig(obsidian_vault=str(tmp_path / "Vault")),
        providers={
            "gemini": ProviderConfig(
                model="gemini-4-hydrogen",
                fallback_models=[" gemini-3.8-flash ", "gemini-3.5-flash-lite", "gemini-3.8-flash"],
            )
        },
        profiles={
            "bio": ProfileConfig(
                input_dir=str(slides),
                fallback_models=["gemini-3.5-flash-lite"],
            )
        },
    )
    save_config(cfg, cfg_path)
    loaded, _ = load_config(cfg_path)
    assert loaded.providers["gemini"].fallback_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert loaded.profiles["bio"].fallback_models == ["gemini-3.5-flash-lite"]

    paths = get_app_paths(config_override=cfg_path, cache_dir_override=tmp_path / "cache")

    # Profile overrides provider
    resolved_prof = resolve_run_config(loaded, paths, profile_name="bio")
    assert resolved_prof.provider.fallback_models == ["gemini-3.5-flash-lite"]

    # CLI overrides profile
    resolved_cli = resolve_run_config(
        loaded,
        paths,
        profile_name="bio",
        fallback_models=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        fallback_on_transient=True,
    )
    assert resolved_cli.provider.fallback_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert resolved_cli.provider.fallback_on_transient is True


def test_fallback_on_transient_and_timeout_precedence(tmp_path: Path) -> None:
    slides = tmp_path / "Slides"
    slides.mkdir()
    cfg_path = tmp_path / "config.toml"

    cfg = AppConfig(
        general=GeneralConfig(obsidian_vault=str(tmp_path / "Vault")),
        providers={
            "gemini": ProviderConfig(
                model="gemini-3.8-flash",
                fallback_models=["gemini-3.5-flash-lite"],
                fallback_on_transient=True,
                request_timeout_seconds=90,
            )
        },
        profiles={
            "strict": ProfileConfig(
                input_dir=str(slides),
                fallback_on_transient=False,
            )
        },
    )
    save_config(cfg, cfg_path)
    loaded, _ = load_config(cfg_path)
    assert loaded.providers["gemini"].fallback_on_transient is True
    assert loaded.providers["gemini"].request_timeout_seconds == 90
    assert loaded.profiles["strict"].fallback_on_transient is False

    paths = get_app_paths(config_override=cfg_path, cache_dir_override=tmp_path / "cache")
    resolved_strict = resolve_run_config(loaded, paths, profile_name="strict")
    assert resolved_strict.provider.fallback_on_transient is False
    assert resolved_strict.provider.request_timeout_seconds == 90

    resolved_cli_on = resolve_run_config(
        loaded, paths, profile_name="strict", fallback_on_transient=True
    )
    assert resolved_cli_on.provider.fallback_on_transient is True


def test_thinking_image_dpi_and_provider_rpm_precedence(tmp_path: Path) -> None:
    slides = tmp_path / "Slides"
    slides.mkdir()
    cfg_path = tmp_path / "config.toml"

    cfg = AppConfig(
        general=GeneralConfig(
            obsidian_vault=str(tmp_path / "Vault"),
            concurrency=4,
            requests_per_minute=0,
            default_provider="mimo",
        ),
        providers={
            "gemini": ProviderConfig(
                model="gemini-3.5-flash-lite",
                requests_per_minute=5,
            ),
            "mimo": ProviderConfig(
                type="openai_compat",
                base_url="https://api.xiaomimimo.com/v1",
                model="mimo-v2.6-flash",
                api_key_env="MIMO_API_KEY",
                image_dpi=96,
                thinking=False,
            ),
        },
        profiles={
            "stats": ProfileConfig(
                input_dir=str(slides),
                thinking=True,
                image_dpi=120,
            )
        },
    )
    save_config(cfg, cfg_path)
    loaded, _ = load_config(cfg_path)
    paths = get_app_paths(config_override=cfg_path, cache_dir_override=tmp_path / "cache")

    # Defaults: mimo uses general RPM=0, thinking=False, image_dpi=96
    resolved_default = resolve_run_config(loaded, paths, input_dir=slides)
    assert resolved_default.concurrency == 4
    assert resolved_default.requests_per_minute == 0
    assert resolved_default.provider.thinking is False
    assert resolved_default.provider.image_dpi == 96

    # Provider RPM overrides general RPM
    resolved_gemini = resolve_run_config(loaded, paths, input_dir=slides, provider_name="gemini")
    assert resolved_gemini.requests_per_minute == 5

    # Profile overrides provider thinking and image_dpi
    resolved_profile = resolve_run_config(loaded, paths, profile_name="stats")
    assert resolved_profile.provider.thinking is True
    assert resolved_profile.provider.image_dpi == 120

    # CLI overrides profile
    resolved_cli = resolve_run_config(
        loaded,
        paths,
        profile_name="stats",
        thinking=False,
        image_dpi=80,
        requests_per_minute=30,
    )
    assert resolved_cli.provider.thinking is False
    assert resolved_cli.provider.image_dpi == 80
    assert resolved_cli.requests_per_minute == 30

    with pytest.raises(ConfigError, match="--image-dpi"):
        resolve_run_config(loaded, paths, input_dir=slides, image_dpi=10)


