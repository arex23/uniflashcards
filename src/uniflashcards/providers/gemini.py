"""Gemini native PDF vision provider using `google-genai` structured output."""

from __future__ import annotations

import io
import os
import re
import threading
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from uniflashcards.config import ProviderConfig
from uniflashcards.models import Flashcard, FlashcardBatch
from uniflashcards.pdf_utils import PdfChunk
from uniflashcards.prompts import build_chunk_user_prompt
from uniflashcards.providers.base import (
    FallbackCallback,
    MAX_RETRY_ATTEMPTS,
    ModelChain,
    ProviderAuthError,
    ProviderError,
    ProviderQuotaExhaustedError,
    ProviderRateLimitError,
    ProviderTransientError,
    RateLimiter,
    RetryCallback,
    format_duration,
    normalize_chunk_cards,
    notify_tenacity_retry,
    parse_flashcard_json,
    wait_with_retry_after,
)


INLINE_PDF_MAX_BYTES = 18 * 1024 * 1024

_MEDIA_RESOLUTION_MAP: dict[str, types.MediaResolution] = {
    "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
    "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
    "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
}

_RETRY_DELAY_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*s\s*$", re.IGNORECASE)


def _parse_retry_delay_seconds(raw: Any) -> float | None:
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        match = _RETRY_DELAY_RE.match(raw)
        if match:
            return float(match.group(1))
    return None


def _extract_gemini_error_info(exc: genai_errors.APIError) -> tuple[str, list[dict[str, Any]], float | None]:
    raw_details = getattr(exc, "details", None)
    error_obj: dict[str, Any] = {}
    detail_items: list[dict[str, Any]] = []

    if isinstance(raw_details, dict):
        if isinstance(raw_details.get("error"), dict):
            error_obj = raw_details["error"]
        else:
            error_obj = raw_details
        if isinstance(error_obj.get("details"), list):
            detail_items = [d for d in error_obj["details"] if isinstance(d, dict)]
    elif isinstance(raw_details, list):
        detail_items = [d for d in raw_details if isinstance(d, dict)]

    msg = str(getattr(exc, "message", None) or error_obj.get("message") or str(exc))
    retry_delay: float | None = None
    violations: list[dict[str, Any]] = []

    for item in detail_items:
        if "retryDelay" in item and retry_delay is None:
            retry_delay = _parse_retry_delay_seconds(item.get("retryDelay"))
        raw_violations = item.get("violations")
        if isinstance(raw_violations, list):
            for v in raw_violations:
                if isinstance(v, dict):
                    violations.append(v)

    return msg, violations, retry_delay


def _classify_gemini_exception(exc: Exception, *, model: str = "") -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg, violations, retry_after = _extract_gemini_error_info(exc)
        first_line = " ".join(msg.strip().splitlines()[:1])[:240]
        model_label = model or "gemini"

        if code in (401, 403):
            return ProviderAuthError(
                f"Gemini authentication/permission error ({code}): {first_line}"
            )

        if code == 429:
            is_daily_quota = False
            quota_limit: str | None = None

            for v in violations:
                quota_id = str(v.get("quotaId", "")).lower()
                desc = str(v.get("description", "")).lower()
                q_val = str(v.get("quotaValue", "")) if v.get("quotaValue") is not None else ""
                if (
                    "perday" in quota_id
                    or "requests per day" in desc
                    or q_val == "0"
                ):
                    is_daily_quota = True
                    if q_val:
                        quota_limit = q_val

            msg_lower = msg.lower()
            if "per day" in msg_lower or "perday" in msg_lower or "daily" in msg_lower:
                is_daily_quota = True
            if retry_after is not None and retry_after >= 300.0:
                is_daily_quota = True

            if is_daily_quota:
                parts: list[str] = []
                if quota_limit:
                    parts.append(f"limit {quota_limit}/day")
                if retry_after is not None:
                    parts.append(f"resets in ~{format_duration(retry_after)}")
                suffix = f" ({'; '.join(parts)})" if parts else ""
                return ProviderQuotaExhaustedError(
                    f"Daily quota exhausted (429) on '{model_label}'{suffix}",
                    model=model_label,
                    retry_after_seconds=retry_after,
                )

            delay_note = f" (retry in ~{format_duration(retry_after)})" if retry_after else ""
            return ProviderRateLimitError(
                f"Gemini rate limit (429) on '{model_label}'{delay_note}: {first_line}",
                retry_after_seconds=retry_after,
            )

        if code == 408 or (isinstance(code, int) and code >= 500):
            return ProviderTransientError(f"Gemini transient server error ({code}): {first_line}")
        return ProviderError(f"Gemini API error ({code}): {first_line}")

    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return ProviderTransientError(f"Gemini network/timeout error: {exc}")
    return ProviderError(f"Gemini request failed: {exc}")


class GeminiProvider:
    """Flashcard provider backed by Google Gemini native PDF understanding."""

    def __init__(
        self,
        config: ProviderConfig,
        rate_limiter: RateLimiter | None = None,
        client: Any | None = None,
        provider_name: str = "gemini",
        on_fallback: FallbackCallback | None = None,
        on_retry: RetryCallback | None = None,
        language: str = "English",
        include_tags: bool = True,
    ) -> None:
        self.config = config
        self.provider_name = provider_name
        self._language = language.strip() or "English"
        self._include_tags = include_tags
        self._rate_limiter = rate_limiter if rate_limiter is not None else RateLimiter(0)
        self._on_retry = on_retry
        self._model_chain = ModelChain(
            [config.model, *config.fallback_models],
            on_fallback=on_fallback,
        )
        self._media_lock = threading.Lock()
        self._unsupported_media_resolution_models: set[str] = set()
        self._unsupported_thinking_models: set[str] = set()

        if client is not None:
            self._client = client
        else:
            api_key = os.environ.get(config.api_key_env, "").strip()
            if not api_key:
                raise ProviderAuthError(
                    f"Missing API key environment variable '{config.api_key_env}' for provider '{provider_name}'."
                )
            timeout_ms = int(config.request_timeout_seconds * 1000)
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )

    @property
    def model_name(self) -> str:
        return self._model_chain.current_model

    def _build_config(
        self,
        system_prompt: str,
        *,
        include_media_resolution: bool,
        include_thinking_config: bool,
    ) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self.config.temperature,
            "response_mime_type": "application/json",
            "response_schema": FlashcardBatch,
        }
        if include_media_resolution and self.config.media_resolution in _MEDIA_RESOLUTION_MAP:
            kwargs["media_resolution"] = _MEDIA_RESOLUTION_MAP[self.config.media_resolution]
        if include_thinking_config:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=-1 if self.config.thinking else 0
            )
        return types.GenerateContentConfig(**kwargs)

    @retry(
        stop=stop_after_attempt(MAX_RETRY_ATTEMPTS),
        wait=wait_with_retry_after,
        retry=retry_if_exception_type((ProviderRateLimitError, ProviderTransientError)),
        before_sleep=notify_tenacity_retry,
        reraise=True,
    )
    def _generate_with_retry(self, model_name: str, contents: list[Any], system_prompt: str) -> Any:
        for _ in range(3):
            self._rate_limiter.acquire()
            with self._media_lock:
                use_media_res = model_name not in self._unsupported_media_resolution_models
                use_thinking = model_name not in self._unsupported_thinking_models
            try:
                gen_config = self._build_config(
                    system_prompt,
                    include_media_resolution=use_media_res,
                    include_thinking_config=use_thinking,
                )
                return self._client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=gen_config,
                )
            except Exception as exc:
                if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) == 400:
                    msg_lower = str(exc).lower()
                    if use_media_res and "media" in msg_lower and "resolution" in msg_lower:
                        with self._media_lock:
                            self._unsupported_media_resolution_models.add(model_name)
                        continue
                    if use_thinking and "thinking" in msg_lower:
                        with self._media_lock:
                            self._unsupported_thinking_models.add(model_name)
                        continue
                raise _classify_gemini_exception(exc, model=model_name) from exc
        raise ProviderError(f"Gemini request failed after config fallbacks for '{model_name}'.")

    def generate_cards_for_chunk(
        self,
        *,
        pdf_path: Path,
        chunk: PdfChunk,
        system_prompt: str,
        previous_questions: list[str],
    ) -> list[Flashcard]:
        user_prompt = build_chunk_user_prompt(
            pdf_filename=pdf_path.name,
            start_page=chunk.start_page,
            end_page=chunk.end_page,
            total_pages=chunk.total_pages,
            previous_questions=previous_questions,
            include_json_schema_instructions=False,
            language=self._language,
            include_tags=self._include_tags,
        )

        uploaded_file: Any | None = None
        try:
            if len(chunk.pdf_bytes) <= INLINE_PDF_MAX_BYTES:
                pdf_part = types.Part.from_bytes(
                    data=chunk.pdf_bytes,
                    mime_type="application/pdf",
                )
                contents: list[Any] = [pdf_part, user_prompt]
            else:
                self._rate_limiter.acquire()
                try:
                    uploaded_file = self._client.files.upload(
                        file=io.BytesIO(chunk.pdf_bytes),
                        config={
                            "mime_type": "application/pdf",
                            "display_name": f"{pdf_path.stem}_chunk_{chunk.chunk_index}.pdf",
                        },
                    )
                except Exception as exc:
                    raise _classify_gemini_exception(exc, model=self.model_name) from exc
                contents = [uploaded_file, user_prompt]

            response = self._model_chain.execute(
                lambda active_model: self._generate_with_retry(active_model, contents, system_prompt),
                fallback_on_transient=self.config.fallback_on_transient,
            )
        finally:
            if uploaded_file is not None:
                file_name = getattr(uploaded_file, "name", None)
                if file_name:
                    try:
                        self._client.files.delete(name=file_name)
                    except Exception:
                        pass

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, FlashcardBatch):
            cards = parsed.cards
        elif isinstance(parsed, dict):
            cards = FlashcardBatch.model_validate(parsed).cards
        else:
            raw_text = getattr(response, "text", None) or ""
            cards = parse_flashcard_json(raw_text)

        return normalize_chunk_cards(cards, chunk)
