"""Configuration models, TOML loading/saving, cross-platform paths, and profile resolution."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import tomli_w
from dotenv import load_dotenv
from platformdirs import PlatformDirs
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator


APP_NAME = "uniflashcards"


class ConfigError(ValueError):
    """Raised when configuration loading, validation, or run resolution fails."""


@dataclass(frozen=True)
class AppPaths:
    """Resolved OS-native configuration, prompt, and cache paths."""

    config_file: Path
    config_dir: Path
    prompts_dir: Path
    cache_dir: Path


def get_app_paths(
    config_override: Path | None = None,
    cache_dir_override: Path | None = None,
) -> AppPaths:
    """Resolve cross-platform config, prompts, and cache directories."""
    config_dirs = PlatformDirs(APP_NAME, appauthor=False, roaming=True)
    cache_dirs = PlatformDirs(APP_NAME, appauthor=False)

    env_config = os.environ.get("UNIFLASHCARDS_CONFIG", "").strip()
    env_cache = os.environ.get("UNIFLASHCARDS_CACHE_DIR", "").strip()

    if config_override is not None:
        config_file = Path(os.path.expanduser(str(config_override))).resolve()
    elif env_config:
        config_file = Path(os.path.expanduser(env_config)).resolve()
    else:
        config_file = Path(config_dirs.user_config_dir) / "config.toml"

    config_dir = config_file.parent
    prompts_dir = config_dir / "prompts"

    if cache_dir_override is not None:
        cache_dir = Path(os.path.expanduser(str(cache_dir_override))).resolve()
    elif env_cache:
        cache_dir = Path(os.path.expanduser(env_cache)).resolve()
    else:
        cache_dir = Path(cache_dirs.user_cache_dir)

    return AppPaths(
        config_file=config_file,
        config_dir=config_dir,
        prompts_dir=prompts_dir,
        cache_dir=cache_dir,
    )


def load_env_files(config_dir: Path) -> None:
    """Load environment variables from CWD .env first, then global config .env.

    Using override=False guarantees: shell environment > CWD .env > config_dir .env.
    """
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        load_dotenv(dotenv_path=cwd_env, override=False)

    global_env = config_dir / ".env"
    if global_env.is_file() and global_env.resolve() != cwd_env.resolve():
        load_dotenv(dotenv_path=global_env, override=False)


class GeneralConfig(BaseModel):
    """Top-level `[general]` settings."""

    input_root: str = ""
    output_root: str = ""
    obsidian_vault: str = ""
    attachments_dir: str = "attachments/uniflashcards"
    deck_mode: Literal["subdeck", "flat"] = "subdeck"
    embed_visual_slides: bool = True
    slide_image_dpi: int = Field(default=150, ge=50, le=600)
    concurrency: int = Field(default=4, ge=1, le=32)
    requests_per_minute: int = Field(default=0, ge=0)
    auto_open_apps: bool = True
    anki_cmd: str = ""
    obsidian_cmd: str = ""
    default_provider: str = "gemini"


def _clean_model_list(values: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in values:
        name = item.strip()
        if name and name not in seen:
            seen.add(name)
            cleaned.append(name)
    return cleaned


class ProviderConfig(BaseModel):
    """Named AI provider definition under `[providers.<name>]`."""

    type: Literal["gemini", "openai_compat"] = "gemini"
    model: str = "gemini-3.5-flash-lite"
    fallback_models: list[str] = Field(default_factory=list)
    fallback_on_transient: bool = False
    request_timeout_seconds: int = Field(default=120, ge=10, le=900)
    api_key_env: str = "GEMINI_API_KEY"
    base_url: str | None = None
    input_mode: Literal["pdf", "images", "text"] = "pdf"
    max_pages_per_chunk: int = Field(default=30, ge=1, le=200)
    media_resolution: Literal["low", "medium", "high"] = "medium"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    image_dpi: int = Field(default=96, ge=50, le=400)
    thinking: bool = False
    requests_per_minute: int | None = Field(default=None, ge=0)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("fallback_models")
    @classmethod
    def _clean_fallbacks(cls, value: list[str]) -> list[str]:
        return _clean_model_list(value)

    @model_validator(mode="after")
    def _validate_provider_fields(self) -> ProviderConfig:
        if self.type == "openai_compat":
            if not self.base_url or not self.base_url.strip():
                raise ValueError("openai_compat providers must define a non-empty base_url.")
            self.base_url = self.base_url.strip()
            if self.input_mode == "pdf":
                self.input_mode = "images"
        return self


class ProfileConfig(BaseModel):
    """Named course profile definition under `[profiles.<name>]`."""

    input_dir: str = ""
    output_subdir: str = ""
    deck: str = ""
    preset: str = "default"
    deck_mode: Literal["subdeck", "flat"] | None = None
    provider: str | None = None
    model: str | None = None
    fallback_models: list[str] | None = None
    fallback_on_transient: bool | None = None
    chunk_size: int | None = Field(default=None, ge=1, le=200)
    image_dpi: int | None = Field(default=None, ge=50, le=400)
    thinking: bool | None = None
    embed_visual_slides: bool | None = None

    @field_validator("fallback_models")
    @classmethod
    def _clean_profile_fallbacks(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return _clean_model_list(value)


class AppConfig(BaseModel):
    """Root application configuration loaded from `config.toml`."""

    general: GeneralConfig = Field(default_factory=GeneralConfig)
    providers: dict[str, ProviderConfig] = Field(
        default_factory=lambda: {"gemini": ProviderConfig()}
    )
    profiles: dict[str, ProfileConfig] = Field(default_factory=dict)


def _strip_none_recursive(obj: Any) -> Any:
    """Recursively remove keys with None values since TOML has no null type."""
    if isinstance(obj, dict):
        return {
            k: _strip_none_recursive(v)
            for k, v in obj.items()
            if v is not None
        }
    if isinstance(obj, list):
        return [_strip_none_recursive(item) for item in obj if item is not None]
    return obj


def load_config(config_path: Path | None = None) -> tuple[AppConfig, Path]:
    """Load `config.toml`, or return defaults if the config file does not exist yet."""
    paths = get_app_paths(config_override=config_path)
    target = paths.config_file
    if not target.exists():
        return AppConfig(), target

    try:
        raw_text = target.read_text(encoding="utf-8")
        data = tomllib.loads(raw_text)
    except OSError as exc:
        raise ConfigError(f"Failed to read config file {target}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Malformed TOML in {target}: {exc}") from exc

    try:
        config = AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {target}:\n{exc}") from exc

    return config, target


def save_config(config: AppConfig, config_path: Path) -> Path:
    """Serialize AppConfig to TOML (omitting None values) and write to disk."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    raw = _strip_none_recursive(config.model_dump(mode="python"))
    toml_text = tomli_w.dumps(raw)
    config_path.write_text(toml_text, encoding="utf-8", newline="\n")
    return config_path


def _toml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def generate_default_config_toml(
    *,
    input_root: str = "",
    output_root: str = "",
    obsidian_vault: str = "",
    attachments_dir: str = "attachments/uniflashcards",
    default_provider: str = "gemini",
    model: str = "gemini-3.5-flash-lite",
    fallback_models: list[str] | None = None,
    concurrency: int = 4,
    requests_per_minute: int = 0,
    auto_open_apps: bool = True,
) -> str:
    """Generate a clean, commented starter config.toml aligned with PLAN.md."""
    auto_open_str = "true" if auto_open_apps else "false"
    cleaned_fallbacks = _clean_model_list(fallback_models or [])
    fallback_items = ", ".join(_toml_quote(m) for m in cleaned_fallbacks)
    return f"""[general]
input_root = {_toml_quote(input_root)}                  # folder containing per-course PDF subfolders (e.g. ~/Documents/Uni)
output_root = {_toml_quote(output_root)}                # relative to obsidian_vault; courses go to <output_root>/<Course>
obsidian_vault = {_toml_quote(obsidian_vault)}
attachments_dir = {_toml_quote(attachments_dir)}   # relative to obsidian_vault
deck_mode = "subdeck"                           # "subdeck" (Course::Lesson) or "flat" (Course)
embed_visual_slides = true
slide_image_dpi = 150
concurrency = {concurrency}
requests_per_minute = {requests_per_minute}                         # 0 = unlimited; set e.g. 5-10 for Gemini Free Tier
auto_open_apps = {auto_open_str}                           # launch Anki first, then open Obsidian vault on finish
anki_cmd = ""                                   # optional override (auto-detected on Linux & Windows)
obsidian_cmd = ""                               # optional override (uses obsidian:// URI by default)
default_provider = {_toml_quote(default_provider)}

[providers.gemini]
type = "gemini"
model = {_toml_quote(model)}
fallback_models = [{fallback_items}]             # e.g. ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
fallback_on_transient = false                   # set true to also fall back after retries on 503/rate-limit bursts
request_timeout_seconds = 120                   # per-request HTTP timeout before retrying
api_key_env = "GEMINI_API_KEY"
max_pages_per_chunk = 30
media_resolution = "medium"                     # "low", "medium", or "high"
temperature = 0.2
thinking = false                                # disable reasoning by default; override with --thinking

# Example OpenAI-compatible providers (uncomment to enable):
# [providers.deepseek]
# type = "openai_compat"
# base_url = "https://api.deepseek.com/v1"
# model = "deepseek-chat"
# api_key_env = "DEEPSEEK_API_KEY"
# input_mode = "text"                           # "images" for vision models, "text" for text-only models
# max_pages_per_chunk = 30
#
# [providers.openrouter]
# type = "openai_compat"
# base_url = "https://openrouter.ai/api/v1"
# model = "qwen/qwen2.5-vl-72b-instruct"
# api_key_env = "OPENROUTER_API_KEY"
# input_mode = "images"
# max_pages_per_chunk = 15
#
# [providers.ollama]
# type = "openai_compat"
# base_url = "http://localhost:11434/v1"
# model = "qwen2.5vl:7b"
# api_key_env = ""                              # no key needed for local Ollama
# input_mode = "images"
# max_pages_per_chunk = 8

# Optional per-course prompt/settings override (matches folder name under input_root):
# [profiles.stats]
# preset = "statistics"
"""


@dataclass(frozen=True)
class ResolvedRunConfig:
    """Fully resolved, immutable run parameters ready for the pipeline."""

    input_dir: Path
    output_dir: Path
    obsidian_vault: Path | None
    attachments_dir: Path
    deck: str
    deck_mode: Literal["subdeck", "flat"]
    preset: str
    provider_name: str
    provider: ProviderConfig
    embed_visual_slides: bool
    slide_image_dpi: int
    concurrency: int
    requests_per_minute: int
    auto_open_apps: bool
    anki_cmd: str
    obsidian_cmd: str
    force: bool
    dry_run: bool
    cache_dir: Path
    prompts_dir: Path


def _expand_path(value: str | Path) -> Path:
    return Path(os.path.expanduser(str(value)))


def _find_course_child(root: Path, course_name: str) -> Path | None:
    """Find a direct subdirectory under `root` matching `course_name` (exact or case-insensitive)."""
    if not course_name or not root.is_dir():
        return None
    exact = root / course_name
    if exact.is_dir():
        return exact.resolve()
    target = course_name.lower()
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_dir() and entry.name.lower() == target:
            return entry.resolve()
    return None


def find_matching_profile(config: AppConfig, course_dir: Path) -> str | None:
    """Find a configured profile matching `course_dir` by name, deck, or input_dir."""
    course_name_lower = course_dir.name.lower()
    resolved_course = course_dir.resolve()
    for name, prof in config.profiles.items():
        if name.lower() == course_name_lower:
            return name
        if prof.deck.strip() and prof.deck.strip().lower() == course_name_lower:
            return name
        if prof.input_dir.strip():
            try:
                if _expand_path(prof.input_dir).resolve() == resolved_course:
                    return name
            except OSError:
                continue
    return None


def resolve_run_config(
    config: AppConfig,
    paths: AppPaths,
    *,
    input_dir: Path | None = None,
    profile_name: str | None = None,
    provider_name: str | None = None,
    model: str | None = None,
    fallback_models: list[str] | None = None,
    fallback_on_transient: bool | None = None,
    out_dir: Path | None = None,
    deck: str | None = None,
    deck_mode: Literal["subdeck", "flat"] | None = None,
    preset: str | None = None,
    chunk_size: int | None = None,
    image_dpi: int | None = None,
    thinking: bool | None = None,
    embed_visual_slides: bool | None = None,
    concurrency: int | None = None,
    requests_per_minute: int | None = None,
    force: bool = False,
    dry_run: bool = False,
    auto_open_apps: bool | None = None,
    require_provider: bool = True,
) -> ResolvedRunConfig:
    """Resolve effective settings with precedence: CLI > Profile > General/Provider > defaults."""
    profile: ProfileConfig | None = None
    if profile_name:
        if profile_name not in config.profiles:
            available = ", ".join(sorted(config.profiles)) or "(none)"
            raise ConfigError(
                f"Unknown profile '{profile_name}'. Available profiles: {available}"
            )
        profile = config.profiles[profile_name]

    input_root_path: Path | None = (
        _expand_path(config.general.input_root).resolve()
        if config.general.input_root.strip()
        else None
    )

    # Resolve input_dir (supports course-name shorthand against general.input_root)
    raw_input: Path | None = None
    if input_dir is not None:
        candidate = _expand_path(input_dir)
        if candidate.exists() or candidate.is_absolute():
            raw_input = candidate
        elif input_root_path is not None:
            matched = _find_course_child(input_root_path, str(input_dir))
            raw_input = matched if matched is not None else candidate
        else:
            raw_input = candidate
    elif profile is not None:
        if profile.input_dir.strip():
            raw_input = _expand_path(profile.input_dir)
        elif input_root_path is not None:
            course_hint = (profile.deck.strip() if profile.deck else "") or (profile_name or "")
            matched = _find_course_child(input_root_path, course_hint)
            raw_input = matched if matched is not None else (input_root_path / course_hint)

    if raw_input is None:
        raise ConfigError(
            "A course name, input directory, or --profile is required (e.g. 'uniflashcards run Stats')."
        )
    resolved_input_dir = raw_input.resolve()

    if profile is None and input_root_path is not None and resolved_input_dir.parent == input_root_path:
        matched_profile = find_matching_profile(config, resolved_input_dir)
        if matched_profile is not None:
            profile_name = matched_profile
            profile = config.profiles[matched_profile]

    # Resolve vault path
    obsidian_vault: Path | None = None
    if config.general.obsidian_vault.strip():
        obsidian_vault = _expand_path(config.general.obsidian_vault).resolve()

    # Resolve deck name (CLI > profile.deck > input_dir.name)
    resolved_deck = (
        (deck.strip() if deck else "")
        or (profile.deck.strip() if profile and profile.deck else "")
        or resolved_input_dir.name
        or "Flashcards"
    )

    # Resolve output_dir: CLI --out-dir > profile.output_subdir > output_root/<Course> > obsidian_vault/<Course>
    if out_dir is not None:
        resolved_output_dir = _expand_path(out_dir).resolve()
    elif profile is not None and profile.output_subdir.strip():
        subdir = _expand_path(profile.output_subdir.strip())
        if subdir.is_absolute():
            resolved_output_dir = subdir.resolve()
        elif obsidian_vault is not None:
            resolved_output_dir = (obsidian_vault / subdir).resolve()
        else:
            raise ConfigError(
                f"Profile '{profile_name}' uses relative output_subdir '{profile.output_subdir}', "
                "but general.obsidian_vault is not configured. Set obsidian_vault or pass --out-dir."
            )
    elif config.general.output_root.strip():
        raw_out_root = _expand_path(config.general.output_root.strip())
        if raw_out_root.is_absolute():
            base_out = raw_out_root.resolve()
        elif obsidian_vault is not None:
            base_out = (obsidian_vault / raw_out_root).resolve()
        else:
            raise ConfigError(
                f"general.output_root '{config.general.output_root}' is relative, "
                "but general.obsidian_vault is not configured. Set obsidian_vault or pass --out-dir."
            )
        resolved_output_dir = (base_out / resolved_deck).resolve()
    elif obsidian_vault is not None:
        resolved_output_dir = (obsidian_vault / resolved_deck).resolve()
    else:
        raise ConfigError(
            "No output directory configured. Pass --out-dir or set general.obsidian_vault in config.toml."
        )

    # Resolve attachments_dir
    raw_attachments = _expand_path(config.general.attachments_dir or "attachments/uniflashcards")
    if raw_attachments.is_absolute():
        resolved_attachments_dir = raw_attachments.resolve()
    elif obsidian_vault is not None:
        resolved_attachments_dir = (obsidian_vault / raw_attachments).resolve()
    else:
        resolved_attachments_dir = (resolved_output_dir / raw_attachments).resolve()

    # Resolve provider and model
    resolved_provider_name = (
        provider_name
        or (profile.provider if profile and profile.provider else None)
        or config.general.default_provider
    )
    if resolved_provider_name in config.providers:
        base_provider = config.providers[resolved_provider_name]
    elif not require_provider:
        base_provider = ProviderConfig(model=model or "cached")
    else:
        available_providers = ", ".join(sorted(config.providers)) or "(none)"
        raise ConfigError(
            f"Unknown provider '{resolved_provider_name}'. Configured providers: {available_providers}"
        )

    effective_model = (
        model
        or (profile.model if profile and profile.model else None)
        or base_provider.model
    )
    effective_fallbacks = _clean_model_list(
        fallback_models
        if fallback_models is not None
        else (
            profile.fallback_models
            if profile and profile.fallback_models is not None
            else base_provider.fallback_models
        )
    )
    effective_chunk_size = (
        chunk_size
        if chunk_size is not None
        else (profile.chunk_size if profile and profile.chunk_size is not None else base_provider.max_pages_per_chunk)
    )
    if effective_chunk_size < 1:
        raise ConfigError("--chunk-size must be >= 1.")

    effective_fallback_on_transient = (
        fallback_on_transient
        if fallback_on_transient is not None
        else (
            profile.fallback_on_transient
            if profile and profile.fallback_on_transient is not None
            else base_provider.fallback_on_transient
        )
    )
    effective_image_dpi = (
        image_dpi
        if image_dpi is not None
        else (profile.image_dpi if profile and profile.image_dpi is not None else base_provider.image_dpi)
    )
    if not (50 <= effective_image_dpi <= 400):
        raise ConfigError("--image-dpi must be between 50 and 400.")

    effective_thinking = (
        thinking
        if thinking is not None
        else (profile.thinking if profile and profile.thinking is not None else base_provider.thinking)
    )

    resolved_provider = base_provider.model_copy(
        update={
            "model": effective_model,
            "fallback_models": effective_fallbacks,
            "fallback_on_transient": effective_fallback_on_transient,
            "max_pages_per_chunk": effective_chunk_size,
            "image_dpi": effective_image_dpi,
            "thinking": effective_thinking,
        }
    )

    resolved_deck_mode: Literal["subdeck", "flat"] = (
        deck_mode
        or (profile.deck_mode if profile and profile.deck_mode else None)
        or config.general.deck_mode
    )
    resolved_preset = (
        preset
        or (profile.preset if profile and profile.preset else None)
        or "default"
    )
    resolved_embed = (
        embed_visual_slides
        if embed_visual_slides is not None
        else (
            profile.embed_visual_slides
            if profile and profile.embed_visual_slides is not None
            else config.general.embed_visual_slides
        )
    )
    resolved_concurrency = concurrency if concurrency is not None else config.general.concurrency
    if resolved_concurrency < 1:
        raise ConfigError("--concurrency must be >= 1.")

    resolved_rpm = (
        requests_per_minute
        if requests_per_minute is not None
        else (
            base_provider.requests_per_minute
            if base_provider.requests_per_minute is not None
            else config.general.requests_per_minute
        )
    )
    if resolved_rpm < 0:
        raise ConfigError("--rpm must be >= 0.")

    resolved_auto_open = (
        auto_open_apps
        if auto_open_apps is not None
        else config.general.auto_open_apps
    )

    return ResolvedRunConfig(
        input_dir=resolved_input_dir,
        output_dir=resolved_output_dir,
        obsidian_vault=obsidian_vault,
        attachments_dir=resolved_attachments_dir,
        deck=resolved_deck,
        deck_mode=resolved_deck_mode,
        preset=resolved_preset,
        provider_name=resolved_provider_name,
        provider=resolved_provider,
        embed_visual_slides=resolved_embed,
        slide_image_dpi=config.general.slide_image_dpi,
        concurrency=resolved_concurrency,
        requests_per_minute=resolved_rpm,
        auto_open_apps=resolved_auto_open,
        anki_cmd=config.general.anki_cmd,
        obsidian_cmd=config.general.obsidian_cmd,
        force=force,
        dry_run=dry_run,
        cache_dir=paths.cache_dir,
        prompts_dir=paths.prompts_dir,
    )
