"""OpenAI-compatible provider supporting DeepSeek, OpenRouter, Groq, MiMo, and local Ollama."""

from __future__ import annotations

import base64
import os
import threading
from pathlib import Path
from typing import Any

import openai
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from uniflashcards.config import ProviderConfig
from uniflashcards.models import Flashcard, FlashcardBatch
from uniflashcards.pdf_utils import (
    PdfChunk,
    extract_chunk_text,
    render_chunk_pages_to_png_bytes,
)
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
    normalize_chunk_cards,
    notify_tenacity_retry,
    parse_flashcard_json,
    wait_with_retry_after,
)


_HARD_QUOTA_MARKERS = (
    "insufficient_quota",
    "per day",
    "daily",
    "exceeded your current quota",
    "billing",
)


def _extract_retry_after_header(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _classify_openai_exception(exc: Exception, *, model: str = "") -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    model_label = model or "openai_compat"
    first_line = " ".join(str(exc).strip().splitlines()[:1])[:240]
    lower_msg = str(exc).lower()

    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return ProviderAuthError(f"Authentication/permission error: {first_line}")
    if isinstance(exc, openai.RateLimitError):
        retry_after = _extract_retry_after_header(exc)
        if any(marker in lower_msg for marker in _HARD_QUOTA_MARKERS):
            return ProviderQuotaExhaustedError(
                f"Quota exhausted (429) on '{model_label}': {first_line}",
                model=model_label,
                retry_after_seconds=retry_after,
            )
        return ProviderRateLimitError(
            f"Rate limit exceeded (429) on '{model_label}': {first_line}",
            retry_after_seconds=retry_after,
        )
    if isinstance(
        exc,
        (openai.InternalServerError, openai.APIConnectionError, openai.APITimeoutError),
    ):
        return ProviderTransientError(f"Transient provider error: {first_line}")
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", None)
        if status == 429:
            retry_after = _extract_retry_after_header(exc)
            if any(marker in lower_msg for marker in _HARD_QUOTA_MARKERS):
                return ProviderQuotaExhaustedError(
                    f"Quota exhausted (429) on '{model_label}': {first_line}",
                    model=model_label,
                    retry_after_seconds=retry_after,
                )
            return ProviderRateLimitError(
                f"Rate limit exceeded (429) on '{model_label}': {first_line}",
                retry_after_seconds=retry_after,
            )
        if status in (401, 403):
            return ProviderAuthError(f"Authentication/permission error ({status}): {first_line}")
        if status == 408 or (isinstance(status, int) and status >= 500):
            return ProviderTransientError(f"Transient HTTP error ({status}): {first_line}")
        return ProviderError(f"Provider API error ({status}): {first_line}")
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return ProviderTransientError(f"Network/timeout error: {first_line}")
    return ProviderError(f"Provider request failed: {first_line}")


def _is_bad_request_error(exc: Exception) -> bool:
    if isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return True
    if isinstance(exc, openai.APIStatusError) and getattr(exc, "status_code", None) in (400, 422):
        return True
    return False


def _extract_message_text(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise ProviderError("Provider returned no completion choices.")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif hasattr(block, "text"):
                parts.append(str(getattr(block, "text", "")))
        return "\n".join(parts)
    raise ProviderError("Provider returned an empty message content.")


class OpenAICompatProvider:
    """Universal OpenAI-compatible provider supporting `images` and `text` input modes."""

    def __init__(
        self,
        config: ProviderConfig,
        rate_limiter: RateLimiter | None = None,
        client: Any | None = None,
        provider_name: str = "openai_compat",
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
        self._tier_lock = threading.Lock()
        self._format_tier_by_model: dict[str, int] = {}  # 0=json_schema, 1=json_object, 2=plain
        self._unsupported_thinking_models: set[str] = set()

        if client is not None:
            self._client = client
        else:
            if not config.api_key_env.strip():
                api_key = "ollama"
            else:
                api_key = os.environ.get(config.api_key_env, "").strip()
                if not api_key:
                    raise ProviderAuthError(
                        f"Missing API key environment variable '{config.api_key_env}' "
                        f"for provider '{provider_name}'."
                    )
            self._client = openai.OpenAI(
                api_key=api_key,
                base_url=config.base_url,
                default_headers=config.extra_headers or None,
                timeout=float(config.request_timeout_seconds),
                max_retries=0,
            )

    @property
    def model_name(self) -> str:
        return self._model_chain.current_model

    def _build_format_tiers(self) -> list[dict[str, Any] | None]:
        schema = FlashcardBatch.model_json_schema()
        return [
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "flashcard_batch",
                    "schema": schema,
                    "strict": False,
                },
            },
            {"type": "json_object"},
            None,
        ]

    @retry(
        stop=stop_after_attempt(MAX_RETRY_ATTEMPTS),
        wait=wait_with_retry_after,
        retry=retry_if_exception_type((ProviderRateLimitError, ProviderTransientError)),
        before_sleep=notify_tenacity_retry,
        reraise=True,
    )
    def _create_completion_with_retry(self, model_name: str, messages: list[dict[str, Any]]) -> Any:
        tiers = self._build_format_tiers()
        with self._tier_lock:
            start_idx = min(self._format_tier_by_model.get(model_name, 0), len(tiers) - 1)

        idx = start_idx
        while idx < len(tiers):
            response_format = tiers[idx]
            with self._tier_lock:
                allow_injected_thinking = (
                    "thinking" not in self.config.extra_body
                    and model_name not in self._unsupported_thinking_models
                )
            extra_body = dict(self.config.extra_body)
            if allow_injected_thinking:
                extra_body["thinking"] = {
                    "type": "enabled" if self.config.thinking else "disabled"
                }

            self._rate_limiter.acquire()
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": self.config.temperature,
            }
            if response_format is not None:
                kwargs["response_format"] = response_format
            if extra_body:
                kwargs["extra_body"] = extra_body

            try:
                response = self._client.chat.completions.create(**kwargs)
                with self._tier_lock:
                    self._format_tier_by_model[model_name] = idx
                return response
            except Exception as exc:
                if _is_bad_request_error(exc):
                    msg_lower = str(exc).lower()
                    if allow_injected_thinking and (
                        "thinking" in msg_lower or idx == len(tiers) - 1
                    ):
                        with self._tier_lock:
                            self._unsupported_thinking_models.add(model_name)
                        continue
                    if idx < len(tiers) - 1:
                        idx += 1
                        with self._tier_lock:
                            self._format_tier_by_model[model_name] = idx
                        continue
                raise _classify_openai_exception(exc, model=model_name) from exc

        raise ProviderError("Exhausted all response_format fallback tiers.")

    def _build_user_content(
        self,
        *,
        pdf_path: Path,
        chunk: PdfChunk,
        user_prompt: str,
    ) -> str | list[dict[str, Any]]:
        if self.config.input_mode == "text":
            slide_text = extract_chunk_text(pdf_path, chunk.start_page, chunk.end_page)
            return f"{user_prompt}\n\n{slide_text}"

        page_images = render_chunk_pages_to_png_bytes(
            pdf_path,
            chunk.start_page,
            chunk.end_page,
            dpi=self.config.image_dpi,
        )
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for page_num, png_bytes in page_images:
            encoded = base64.b64encode(png_bytes).decode("ascii")
            parts.append({"type": "text", "text": f"Slide {page_num}:"})
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                }
            )
        return parts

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
            include_json_schema_instructions=True,
            language=self._language,
            include_tags=self._include_tags,
        )
        user_content = self._build_user_content(
            pdf_path=pdf_path,
            chunk=chunk,
            user_prompt=user_prompt,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        response = self._model_chain.execute(
            lambda active_model: self._create_completion_with_retry(active_model, messages),
            fallback_on_transient=self.config.fallback_on_transient,
        )

        raw_text = _extract_message_text(response)
        cards = parse_flashcard_json(raw_text)
        return normalize_chunk_cards(cards, chunk)
