"""Provider protocol, rate limiter, structured JSON parsing, page normalization, and factory."""

from __future__ import annotations

import json
import random
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import ValidationError

from uniflashcards.config import ProviderConfig
from uniflashcards.models import Flashcard, FlashcardBatch
from uniflashcards.pdf_utils import PdfChunk


class ProviderError(RuntimeError):
    """Base error raised by AI flashcard providers."""


class ProviderRateLimitError(ProviderError):
    """Raised when a transient API rate limit (HTTP 429) is encountered."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class ProviderQuotaExhaustedError(ProviderError):
    """Raised when a model hits a daily or account quota limit that retrying will not clear."""

    def __init__(
        self,
        message: str,
        *,
        model: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.model = model
        self.retry_after_seconds = retry_after_seconds


class ProviderTransientError(ProviderError):
    """Raised on transient HTTP 5xx, timeout, or connection errors."""


class ProviderAuthError(ProviderError):
    """Raised when an API key is missing or rejected (HTTP 401/403)."""


FallbackCallback = Callable[[str, str, str], None]
RetryCallback = Callable[[str, int, int, float, str], None]

MAX_RETRY_ATTEMPTS = 5
_T = TypeVar("_T")


def format_duration(seconds: float) -> str:
    """Format a duration in seconds into a compact human-readable string."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes}m"
    if minutes > 0:
        return f"{minutes}m{secs}s"
    return f"{secs}s"


def notify_tenacity_retry(retry_state: Any) -> None:
    """Forward tenacity before-sleep events to a provider's optional `_on_retry` hook."""
    if not retry_state.args:
        return
    provider_obj = retry_state.args[0]
    callback = getattr(provider_obj, "_on_retry", None)
    if callback is None:
        return
    model_name = (
        str(retry_state.args[1])
        if len(retry_state.args) > 1
        else str(getattr(provider_obj, "model_name", ""))
    )
    attempt = max(1, int(getattr(retry_state, "attempt_number", 1)))
    next_action = getattr(retry_state, "next_action", None)
    wait_seconds = float(getattr(next_action, "sleep", 0.0) or 0.0)
    outcome = getattr(retry_state, "outcome", None)
    exc = outcome.exception() if outcome is not None else None
    callback(model_name, attempt, MAX_RETRY_ATTEMPTS, wait_seconds, str(exc or "transient error"))


def wait_with_retry_after(retry_state: Any) -> float:
    """Tenacity wait strategy combining exponential jitter with short Retry-After hints."""
    attempt = max(1, int(getattr(retry_state, "attempt_number", 1)))
    base_wait = min(45.0, 1.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 2.0)
    outcome = getattr(retry_state, "outcome", None)
    exc = outcome.exception() if outcome is not None else None
    if (
        isinstance(exc, ProviderRateLimitError)
        and exc.retry_after_seconds is not None
        and 0.0 < exc.retry_after_seconds <= 90.0
    ):
        return max(base_wait, exc.retry_after_seconds + 1.0)
    return base_wait


class RateLimiter:
    """Thread-safe requests-per-minute spacing limiter."""

    def __init__(self, requests_per_minute: int = 0, window_seconds: float = 60.0) -> None:
        self.requests_per_minute = max(0, int(requests_per_minute))
        self.window_seconds = max(1.0, float(window_seconds))
        self._interval = (
            self.window_seconds / self.requests_per_minute
            if self.requests_per_minute > 0
            else 0.0
        )
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        """Reserve the next request slot and sleep outside the lock if needed."""
        if self._interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_allowed)
            self._next_allowed = slot + self._interval
            sleep_for = slot - now
        if sleep_for > 0.0:
            time.sleep(sleep_for)


class ModelChain:
    """Thread-safe ordered fallback chain across primary and backup model names."""

    def __init__(
        self,
        models: list[str],
        on_fallback: FallbackCallback | None = None,
    ) -> None:
        deduped: list[str] = []
        seen: set[str] = set()
        for item in models:
            name = item.strip()
            if name and name not in seen:
                seen.add(name)
                deduped.append(name)
        if not deduped:
            raise ValueError("ModelChain requires at least one non-empty model name.")
        self._models = deduped
        self._index = 0
        self._lock = threading.Lock()
        self._on_fallback = on_fallback

    @property
    def current_model(self) -> str:
        with self._lock:
            return self._models[self._index]

    @property
    def all_models(self) -> list[str]:
        return list(self._models)

    def advance_on_quota_exhausted(self, failed_model: str, reason: str) -> str | None:
        """Promote to the next fallback model if `failed_model` is still active."""
        notify_args: tuple[str, str, str] | None = None
        with self._lock:
            active = self._models[self._index]
            if failed_model != active:
                return active
            if self._index + 1 >= len(self._models):
                return None
            self._index += 1
            next_model = self._models[self._index]
            if self._on_fallback is not None:
                notify_args = (failed_model, next_model, reason)

        if notify_args is not None and self._on_fallback is not None:
            self._on_fallback(*notify_args)
            return notify_args[1]
        return next_model

    def execute(
        self,
        call: Callable[[str], _T],
        *,
        fallback_on_transient: bool = False,
    ) -> _T:
        """Run `call(model)` across the fallback chain on quota exhaustion (and optionally transient errors)."""
        retryable_fallbacks: tuple[type[ProviderError], ...] = (
            (ProviderQuotaExhaustedError, ProviderTransientError, ProviderRateLimitError)
            if fallback_on_transient
            else (ProviderQuotaExhaustedError,)
        )
        while True:
            active_model = self.current_model
            try:
                return call(active_model)
            except retryable_fallbacks as exc:
                next_model = self.advance_on_quota_exhausted(active_model, str(exc))
                if next_model is None:
                    raise


@runtime_checkable
class FlashcardProvider(Protocol):
    """Protocol implemented by all AI flashcard generation providers."""

    provider_name: str

    @property
    def model_name(self) -> str:
        """Currently active model name."""
        ...

    def generate_cards_for_chunk(
        self,
        *,
        pdf_path: Path,
        chunk: PdfChunk,
        system_prompt: str,
        previous_questions: list[str],
    ) -> list[Flashcard]:
        """Generate flashcards for a single PDF chunk."""
        ...


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_INVALID_ESCAPE_RE = re.compile(r'(\\\\)|\\(?!(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))')


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _repair_invalid_json_escapes(text: str) -> str:
    """Escape unescaped LaTeX backslashes (e.g. \\sigma, \\in) that break JSON decoding."""
    return _INVALID_ESCAPE_RE.sub(
        lambda m: m.group(1) if m.group(1) else r"\\\\",
        text,
    )


def _decode_json_candidate(candidate: str) -> object:
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        repaired = _repair_invalid_json_escapes(candidate)
        return json.loads(repaired)


def _extract_outer_json_block(text: str) -> str | None:
    obj_start = text.find("{")
    arr_start = text.find("[")
    candidates: list[tuple[int, str, str]] = []
    if obj_start != -1:
        obj_end = text.rfind("}")
        if obj_end > obj_start:
            candidates.append((obj_start, "{", text[obj_start : obj_end + 1]))
    if arr_start != -1:
        arr_end = text.rfind("]")
        if arr_end > arr_start:
            candidates.append((arr_start, "[", text[arr_start : arr_end + 1]))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][2]


def parse_flashcard_json(raw_text: str) -> list[Flashcard]:
    """Parse structured flashcard JSON from raw LLM output with LaTeX escape repair."""
    if not raw_text or not raw_text.strip():
        raise ProviderError("Provider returned an empty response.")

    cleaned = _strip_code_fences(raw_text)
    data: object | None = None
    last_error: Exception | None = None

    for candidate in (cleaned, _extract_outer_json_block(cleaned)):
        if not candidate:
            continue
        try:
            data = _decode_json_candidate(candidate)
            break
        except json.JSONDecodeError as exc:
            last_error = exc

    if data is None:
        raise ProviderError(f"Failed to parse JSON response from provider: {last_error}")

    try:
        if isinstance(data, list):
            return FlashcardBatch.model_validate({"cards": data}).cards
        if isinstance(data, dict):
            return FlashcardBatch.model_validate(data).cards
    except ValidationError as exc:
        raise ProviderError(f"Provider JSON failed schema validation: {exc}") from exc

    raise ProviderError(f"Unexpected JSON root type {type(data).__name__}; expected object or array.")


def normalize_chunk_cards(cards: list[Flashcard], chunk: PdfChunk) -> list[Flashcard]:
    """Shift chunk-relative slide numbers to original PDF pages and clamp to chunk bounds."""
    if not cards:
        return []

    chunk_len = chunk.end_page - chunk.start_page + 1
    shift = 0
    if chunk.start_page > 1 and all(1 <= card.slide_page <= chunk_len for card in cards):
        shift = chunk.start_page - 1

    min_page = max(1, chunk.start_page)
    max_page = min(chunk.total_pages, chunk.end_page)

    normalized: list[Flashcard] = []
    for card in cards:
        adjusted_page = card.slide_page + shift
        clamped_page = max(min_page, min(max_page, adjusted_page))
        if clamped_page != card.slide_page:
            normalized.append(card.model_copy(update={"slide_page": clamped_page}))
        else:
            normalized.append(card)
    return normalized


def create_provider(
    name: str,
    config: ProviderConfig,
    rate_limiter: RateLimiter | None = None,
    on_fallback: FallbackCallback | None = None,
    on_retry: RetryCallback | None = None,
    *,
    language: str = "English",
    include_tags: bool = True,
) -> FlashcardProvider:
    """Instantiate the configured FlashcardProvider by config.type."""
    limiter = rate_limiter if rate_limiter is not None else RateLimiter(0)
    if config.type == "gemini":
        from uniflashcards.providers.gemini import GeminiProvider

        return GeminiProvider(
            config=config,
            rate_limiter=limiter,
            provider_name=name,
            on_fallback=on_fallback,
            on_retry=on_retry,
            language=language,
            include_tags=include_tags,
        )
    if config.type == "openai_compat":
        from uniflashcards.providers.openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(
            config=config,
            rate_limiter=limiter,
            provider_name=name,
            on_fallback=on_fallback,
            on_retry=on_retry,
            language=language,
            include_tags=include_tags,
        )
    raise ProviderError(f"Unsupported provider type: {config.type}")
