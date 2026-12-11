"""Tests for RateLimiter, JSON/LaTeX repair parsing, GeminiProvider, and OpenAICompatProvider."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx2
import openai
import pymupdf
import pytest
from google.genai import errors as genai_errors

from uniflashcards.config import ProviderConfig
from uniflashcards.models import Flashcard, FlashcardBatch
from uniflashcards.pdf_utils import PdfChunk
from uniflashcards.providers.base import (
    ModelChain,
    ProviderAuthError,
    ProviderQuotaExhaustedError,
    ProviderRateLimitError,
    ProviderTransientError,
    RateLimiter,
    normalize_chunk_cards,
    parse_flashcard_json,
)
from uniflashcards.providers.gemini import GeminiProvider
from uniflashcards.providers.openai_compat import OpenAICompatProvider


def _make_pdf(path: Path, pages: int = 2) -> Path:
    with pymupdf.open() as doc:
        for i in range(1, pages + 1):
            page = doc.new_page(width=300, height=200)
            page.insert_text((30, 50), f"Slide {i} text content")
        doc.save(str(path))
    return path


def test_parse_flashcard_json_variants_and_latex_repair() -> None:
    # 1. Markdown-fenced object with unescaped LaTeX backslashes (\sigma, \in, \underline)
    raw_fenced = r"""```json
    {
      "cards": [
        {
          "front": "What is $\sigma$?",
          "back": "Standard deviation $\sigma \in (0, \infty)$ with $\underline{x}$.",
          "slide_page": 3,
          "tags": ["Stats", "Variance"],
          "needs_slide_image": false
        }
      ]
    }
    ```"""

    cards = parse_flashcard_json(raw_fenced)
    assert len(cards) == 1
    assert r"\sigma" in cards[0].front
    assert r"\underline" in cards[0].back
    assert cards[0].tags == ["stats", "variance"]

    # 2. Bare JSON array wrapped in conversational prose
    bare_array = 'Here are your cards:\n[{"front": "Q?", "back": "A", "slide_page": 1, "tags": []}]\nDone!'
    cards2 = parse_flashcard_json(bare_array)
    assert len(cards2) == 1
    assert cards2[0].front == "Q?"


def test_normalize_chunk_cards_offsets_and_clamps() -> None:
    chunk = PdfChunk(chunk_index=2, start_page=21, end_page=40, total_pages=45, pdf_bytes=b"%PDF")
    cards = [
        Flashcard(front="Q1?", back="A1", slide_page=1),
        Flashcard(front="Q2?", back="A2", slide_page=5),
    ]
    normalized = normalize_chunk_cards(cards, chunk)
    assert [c.slide_page for c in normalized] == [21, 25]

    # When cards are already absolute (e.g. 22 and out-of-range 99), does not double-shift, clamps 99 -> 40
    mixed = [
        Flashcard(front="Q1?", back="A1", slide_page=22),
        Flashcard(front="Q2?", back="A2", slide_page=99),
    ]
    clamped = normalize_chunk_cards(mixed, chunk)
    assert [c.slide_page for c in clamped] == [22, 40]


def test_rate_limiter_spacing(monkeypatch: pytest.MonkeyPatch) -> None:
    current = [100.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return current[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        current[0] += seconds

    monkeypatch.setattr(time, "monotonic", fake_monotonic)
    monkeypatch.setattr(time, "sleep", fake_sleep)

    limiter = RateLimiter(requests_per_minute=60)  # 1s spacing
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()
    assert sleeps == [pytest.approx(1.0), pytest.approx(1.0)]

    unlimited = RateLimiter(0)
    unlimited.acquire()
    assert len(sleeps) == 2


def test_gemini_provider_auth_retry_and_media_resolution_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderAuthError, match="GEMINI_API_KEY"):
        GeminiProvider(ProviderConfig(type="gemini", api_key_env="GEMINI_API_KEY"))

    pdf = _make_pdf(tmp_path / "lec.pdf", pages=2)
    chunk = PdfChunk(chunk_index=1, start_page=1, end_page=2, total_pages=2, pdf_bytes=pdf.read_bytes())

    call_configs: list[object] = []

    class FakeModels:
        def __init__(self) -> None:
            self.attempts = 0

        def generate_content(self, *, model: str, contents: list[object], config: object) -> object:
            self.attempts += 1
            call_configs.append(config)
            if self.attempts == 1:
                raise genai_errors.APIError(
                    400,
                    {"error": {"message": "media_resolution is not supported for this model"}},
                    None,
                )
            if self.attempts == 2:
                raise genai_errors.APIError(429, {"error": {"message": "Rate limit"}}, None)
            batch = FlashcardBatch(
                cards=[
                    Flashcard(
                        front="What is DNA?",
                        back="Genetic material.",
                        slide_page=2,
                        tags=["genomics"],
                    )
                ]
            )
            return SimpleNamespace(parsed=batch, text=batch.model_dump_json())

    fake_client = SimpleNamespace(models=FakeModels(), files=SimpleNamespace())
    provider = GeminiProvider(
        ProviderConfig(type="gemini", model="gemini-2.5-flash", media_resolution="high"),
        client=fake_client,
    )
    monkeypatch.setattr(provider._generate_with_retry.retry, "sleep", lambda _: None)

    cards = provider.generate_cards_for_chunk(
        pdf_path=pdf,
        chunk=chunk,
        system_prompt="System",
        previous_questions=[],
    )
    assert len(cards) == 1
    assert cards[0].slide_page == 2
    assert fake_client.models.attempts == 3
    # Attempt 1 had media_resolution, attempts 2 & 3 fell back to None
    assert getattr(call_configs[0], "media_resolution") is not None
    assert getattr(call_configs[1], "media_resolution") is None


def test_openai_compat_text_images_fallback_and_ollama_no_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ProviderAuthError, match="DEEPSEEK_API_KEY"):
        OpenAICompatProvider(
            ProviderConfig(
                type="openai_compat",
                base_url="https://api.deepseek.com/v1",
                model="deepseek-chat",
                api_key_env="DEEPSEEK_API_KEY",
                input_mode="text",
            )
        )

    # Empty api_key_env (local Ollama) initializes cleanly without raising
    ollama = OpenAICompatProvider(
        ProviderConfig(
            type="openai_compat",
            base_url="http://localhost:11434/v1",
            model="qwen2.5vl:7b",
            api_key_env="",
            input_mode="images",
        )
    )
    assert ollama.model_name == "qwen2.5vl:7b"

    pdf = _make_pdf(tmp_path / "stats.pdf", pages=2)
    chunk = PdfChunk(chunk_index=1, start_page=1, end_page=2, total_pages=2, pdf_bytes=pdf.read_bytes())

    seen_calls: list[dict[str, object]] = []

    class FakeCompletions:
        def __init__(self) -> None:
            self.calls = 0

        def create(self, **kwargs: object) -> object:
            self.calls += 1
            seen_calls.append(kwargs)
            if self.calls == 1:
                req = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
                resp = httpx2.Response(400, request=req, json={"error": "json_schema unsupported"})
                raise openai.BadRequestError("json_schema unsupported", response=resp, body=None)
            if self.calls == 2:
                req = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
                resp = httpx2.Response(429, request=req, json={"error": "slow down"})
                raise openai.RateLimitError("rate limited", response=resp, body=None)
            payload = json.dumps(
                {
                    "cards": [
                        {
                            "front": "Mean of Bernoulli($p$)?",
                            "back": "$p$",
                            "slide_page": 1,
                            "tags": ["probability"],
                            "needs_slide_image": False,
                        }
                    ]
                }
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    # Test text mode + fallback from json_schema -> json_object + 429 retry
    text_provider = OpenAICompatProvider(
        ProviderConfig(
            type="openai_compat",
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
            api_key_env="",
            input_mode="text",
        ),
        client=fake_client,
    )
    monkeypatch.setattr(text_provider._create_completion_with_retry.retry, "sleep", lambda _: None)
    cards = text_provider.generate_cards_for_chunk(
        pdf_path=pdf,
        chunk=chunk,
        system_prompt="Sys",
        previous_questions=["Prior Q?"],
    )
    assert len(cards) == 1
    assert "=== Slide 1 ===" in seen_calls[0]["messages"][1]["content"]  # type: ignore[index]
    assert seen_calls[0]["response_format"]["type"] == "json_schema"  # type: ignore[index]
    assert seen_calls[1]["response_format"]["type"] == "json_object"  # type: ignore[index]

    # Test images mode sends base64 PNG image_url blocks
    seen_calls.clear()
    fake_client_img = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    fake_client_img.chat.completions.calls = 2  # skip error branches; succeed immediately on tier 0
    img_provider = OpenAICompatProvider(
        ProviderConfig(
            type="openai_compat",
            base_url="https://openrouter.ai/api/v1",
            model="qwen-vl",
            api_key_env="",
            input_mode="images",
            image_dpi=72,
        ),
        client=fake_client_img,
    )
    img_cards = img_provider.generate_cards_for_chunk(
        pdf_path=pdf,
        chunk=chunk,
        system_prompt="Sys",
        previous_questions=[],
    )
    assert len(img_cards) == 1
    user_parts = seen_calls[0]["messages"][1]["content"]  # type: ignore[index]
    image_urls = [p["image_url"]["url"] for p in user_parts if isinstance(p, dict) and p.get("type") == "image_url"]
    assert len(image_urls) == 2
    assert all(url.startswith("data:image/png;base64,") for url in image_urls)


def _make_daily_rpd_error(model: str, quota: str = "20", retry_delay: str = "73665s") -> genai_errors.APIError:
    payload = {
        "error": {
            "code": 429,
            "message": (
                f"You exceeded your current quota. Generate content requests per day limit exceeded "
                f"on Free Tier for model {model}."
            ),
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "description": "Generate content requests per day limit exceeded on Free Tier.",
                            "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaDimensions": {"location": "global", "model": model},
                            "quotaValue": quota,
                        }
                    ],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": retry_delay,
                },
            ],
        }
    }
    return genai_errors.APIError(429, payload, None)


def test_gemini_daily_rpd_stops_immediately_without_retry_and_supports_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = _make_pdf(tmp_path / "lec.pdf", pages=2)
    chunk = PdfChunk(chunk_index=1, start_page=1, end_page=2, total_pages=2, pdf_bytes=pdf.read_bytes())

    # 1. With NO fallback_models, daily RPD error raises ProviderQuotaExhaustedError on attempt 1 (0 retries!)
    attempts_no_fallback: list[str] = []

    class FakeModelsExhausted:
        def generate_content(self, *, model: str, contents: list[object], config: object) -> object:
            attempts_no_fallback.append(model)
            raise _make_daily_rpd_error(model)

    provider_no_fb = GeminiProvider(
        ProviderConfig(type="gemini", model="gemini-4-hydrogen", fallback_models=[]),
        client=SimpleNamespace(models=FakeModelsExhausted(), files=SimpleNamespace()),
    )
    monkeypatch.setattr(provider_no_fb._generate_with_retry.retry, "sleep", lambda _: None)

    with pytest.raises(ProviderQuotaExhaustedError) as exc_info:
        provider_no_fb.generate_cards_for_chunk(
            pdf_path=pdf,
            chunk=chunk,
            system_prompt="System",
            previous_questions=[],
        )
    assert attempts_no_fallback == ["gemini-4-hydrogen"]
    msg = str(exc_info.value)
    assert "limit 20/day" in msg
    assert "20h27m" in msg
    assert "{'error':" not in msg

    # 2. With fallback_models, switches hydrogen -> 3.8-flash -> 3.5-flash-lite cleanly
    calls: list[str] = []
    fallbacks: list[tuple[str, str, str]] = []

    class FakeModelsFallback:
        def generate_content(self, *, model: str, contents: list[object], config: object) -> object:
            calls.append(model)
            if model in {"gemini-4-hydrogen", "gemini-3.8-flash"}:
                raise _make_daily_rpd_error(model)
            batch = FlashcardBatch(
                cards=[Flashcard(front="Q?", back="A", slide_page=1, tags=["bio"])]
            )
            return SimpleNamespace(parsed=batch, text=batch.model_dump_json())

    provider_fb = GeminiProvider(
        ProviderConfig(
            type="gemini",
            model="gemini-4-hydrogen",
            fallback_models=["gemini-3.8-flash", "gemini-3.5-flash-lite"],
        ),
        client=SimpleNamespace(models=FakeModelsFallback(), files=SimpleNamespace()),
        on_fallback=lambda old, new, reason: fallbacks.append((old, new, reason)),
    )
    monkeypatch.setattr(provider_fb._generate_with_retry.retry, "sleep", lambda _: None)

    cards = provider_fb.generate_cards_for_chunk(
        pdf_path=pdf,
        chunk=chunk,
        system_prompt="System",
        previous_questions=[],
    )
    assert len(cards) == 1
    assert calls == ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert provider_fb.model_name == "gemini-3.5-flash-lite"
    assert [(o, n) for o, n, _ in fallbacks] == [
        ("gemini-4-hydrogen", "gemini-3.8-flash"),
        ("gemini-3.8-flash", "gemini-3.5-flash-lite"),
    ]


def test_gemini_transient_rpm_429_still_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = _make_pdf(tmp_path / "lec.pdf", pages=2)
    chunk = PdfChunk(chunk_index=1, start_page=1, end_page=2, total_pages=2, pdf_bytes=pdf.read_bytes())

    rpm_payload = {
        "error": {
            "code": 429,
            "message": "Rate limit exceeded per minute.",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                            "quotaValue": "5",
                        }
                    ],
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "12s",
                },
            ],
        }
    }

    class FakeModelsRPM:
        def __init__(self) -> None:
            self.attempts = 0

        def generate_content(self, *, model: str, contents: list[object], config: object) -> object:
            self.attempts += 1
            if self.attempts == 1:
                raise genai_errors.APIError(429, rpm_payload, None)
            batch = FlashcardBatch(cards=[Flashcard(front="Q?", back="A", slide_page=1)])
            return SimpleNamespace(parsed=batch, text=batch.model_dump_json())

    fake_models = FakeModelsRPM()
    provider = GeminiProvider(
        ProviderConfig(type="gemini", model="gemini-4-hydrogen", fallback_models=["gemini-3.8-flash"]),
        client=SimpleNamespace(models=fake_models, files=SimpleNamespace()),
    )
    sleeps: list[float] = []
    monkeypatch.setattr(provider._generate_with_retry.retry, "sleep", sleeps.append)

    cards = provider.generate_cards_for_chunk(
        pdf_path=pdf,
        chunk=chunk,
        system_prompt="System",
        previous_questions=[],
    )
    assert len(cards) == 1
    assert fake_models.attempts == 2
    assert provider.model_name == "gemini-4-hydrogen"  # did NOT switch away on transient RPM
    assert len(sleeps) == 1
    assert sleeps[0] >= 13.0  # retry_after (12s) + 1.0s cushion


def test_model_chain_thread_safe_no_double_skip() -> None:
    events: list[tuple[str, str]] = []
    chain = ModelChain(
        ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"],
        on_fallback=lambda old, new, _: events.append((old, new)),
    )
    assert chain.current_model == "gemini-4-hydrogen"

    # Both concurrent workers fail on gemini-4-hydrogen; only one promotion happens
    next_a = chain.advance_on_quota_exhausted("gemini-4-hydrogen", "rpd")
    next_b = chain.advance_on_quota_exhausted("gemini-4-hydrogen", "rpd")
    assert next_a == "gemini-3.8-flash"
    assert next_b == "gemini-3.8-flash"
    assert chain.current_model == "gemini-3.8-flash"
    assert events == [("gemini-4-hydrogen", "gemini-3.8-flash")]


def test_openai_compat_daily_quota_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = _make_pdf(tmp_path / "stats.pdf", pages=2)
    chunk = PdfChunk(chunk_index=1, start_page=1, end_page=2, total_pages=2, pdf_bytes=pdf.read_bytes())

    seen_models: list[str] = []

    class FakeCompletions:
        def create(self, **kwargs: object) -> object:
            model = str(kwargs["model"])
            seen_models.append(model)
            if model == "primary-model":
                req = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
                resp = httpx2.Response(429, request=req, json={"error": "insufficient_quota"})
                raise openai.RateLimitError(
                    "You exceeded your current quota (insufficient_quota)",
                    response=resp,
                    body=None,
                )
            payload = json.dumps(
                {"cards": [{"front": "Q?", "back": "A", "slide_page": 1, "tags": []}]}
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
            )

    provider = OpenAICompatProvider(
        ProviderConfig(
            type="openai_compat",
            base_url="https://api.deepseek.com/v1",
            model="primary-model",
            fallback_models=["backup-model"],
            api_key_env="",
            input_mode="text",
        ),
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
    )
    monkeypatch.setattr(provider._create_completion_with_retry.retry, "sleep", lambda _: None)

    cards = provider.generate_cards_for_chunk(
        pdf_path=pdf,
        chunk=chunk,
        system_prompt="Sys",
        previous_questions=[],
    )
    assert len(cards) == 1
    assert seen_models == ["primary-model", "backup-model"]
    assert provider.model_name == "backup-model"


def test_gemini_503_retry_notifications_and_configurable_transient_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = _make_pdf(tmp_path / "lec.pdf", pages=2)
    chunk = PdfChunk(chunk_index=1, start_page=1, end_page=2, total_pages=2, pdf_bytes=pdf.read_bytes())

    def _make_503() -> genai_errors.APIError:
        return genai_errors.APIError(
            503,
            {"error": {"code": 503, "message": "This model is currently experiencing high demand."}},
            None,
        )

    # 1. Default (fallback_on_transient=False): retries 5 times, emits on_retry, raises without switching
    calls_no_fb: list[str] = []
    retries_no_fb: list[tuple[str, int, int]] = []

    class FakeModels503:
        def generate_content(self, *, model: str, contents: list[object], config: object) -> object:
            calls_no_fb.append(model)
            raise _make_503()

    provider_default = GeminiProvider(
        ProviderConfig(
            type="gemini",
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.5-flash-lite"],
            fallback_on_transient=False,
        ),
        client=SimpleNamespace(models=FakeModels503(), files=SimpleNamespace()),
        on_retry=lambda m, attempt, max_a, _wait, _reason: retries_no_fb.append((m, attempt, max_a)),
    )
    monkeypatch.setattr(provider_default._generate_with_retry.retry, "sleep", lambda _: None)

    with pytest.raises(ProviderTransientError, match="503"):
        provider_default.generate_cards_for_chunk(
            pdf_path=pdf, chunk=chunk, system_prompt="Sys", previous_questions=[]
        )
    assert calls_no_fb == ["gemini-3.8-flash"] * 5
    assert provider_default.model_name == "gemini-3.8-flash"
    assert retries_no_fb == [
        ("gemini-3.8-flash", 1, 5),
        ("gemini-3.8-flash", 2, 5),
        ("gemini-3.8-flash", 3, 5),
        ("gemini-3.8-flash", 4, 5),
    ]

    # 2. With fallback_on_transient=True: retries 5 times on 3.8-flash, then switches to 3.5-flash-lite
    calls_fb: list[str] = []
    fallbacks: list[tuple[str, str]] = []

    class FakeModels503Fallback:
        def generate_content(self, *, model: str, contents: list[object], config: object) -> object:
            calls_fb.append(model)
            if model == "gemini-3.8-flash":
                raise _make_503()
            batch = FlashcardBatch(cards=[Flashcard(front="Q?", back="A", slide_page=1)])
            return SimpleNamespace(parsed=batch, text=batch.model_dump_json())

    provider_fb = GeminiProvider(
        ProviderConfig(
            type="gemini",
            model="gemini-3.8-flash",
            fallback_models=["gemini-3.5-flash-lite"],
            fallback_on_transient=True,
        ),
        client=SimpleNamespace(models=FakeModels503Fallback(), files=SimpleNamespace()),
        on_fallback=lambda old, new, _reason: fallbacks.append((old, new)),
    )
    monkeypatch.setattr(provider_fb._generate_with_retry.retry, "sleep", lambda _: None)

    cards = provider_fb.generate_cards_for_chunk(
        pdf_path=pdf, chunk=chunk, system_prompt="Sys", previous_questions=[]
    )
    assert len(cards) == 1
    assert calls_fb == ["gemini-3.8-flash"] * 5 + ["gemini-3.5-flash-lite"]
    assert provider_fb.model_name == "gemini-3.5-flash-lite"
    assert fallbacks == [("gemini-3.8-flash", "gemini-3.5-flash-lite")]


def test_gemini_client_sets_request_timeout_ms(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    provider = GeminiProvider(
        ProviderConfig(type="gemini", model="gemini-3.8-flash", request_timeout_seconds=75)
    )
    assert provider._client._api_client._http_options.timeout == 75_000


def test_openai_compat_thinking_toggle_and_unsupported_fallback(
    tmp_path: Path,
) -> None:
    pdf = _make_pdf(tmp_path / "lec.pdf", pages=1)
    chunk = PdfChunk(chunk_index=1, start_page=1, end_page=1, total_pages=1, pdf_bytes=pdf.read_bytes())

    seen_extra_bodies: list[object] = []

    class FakeCompletions:
        def __init__(self, *, reject_thinking: bool = False) -> None:
            self.reject_thinking = reject_thinking

        def create(self, **kwargs: object) -> object:
            extra_body = kwargs.get("extra_body")
            seen_extra_bodies.append(extra_body)
            if self.reject_thinking and isinstance(extra_body, dict) and "thinking" in extra_body:
                req = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
                resp = httpx2.Response(400, request=req, json={"error": "unknown field: thinking"})
                raise openai.BadRequestError("unknown field: thinking", response=resp, body=None)
            payload = json.dumps({"cards": [{"front": "Q?", "back": "A", "slide_page": 1}]})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=payload))])

    # 1. Default thinking=False injects {"thinking": {"type": "disabled"}}
    p_off = OpenAICompatProvider(
        ProviderConfig(
            type="openai_compat",
            base_url="https://api.xiaomimimo.com/v1",
            model="mimo-v2.6-flash",
            api_key_env="",
            input_mode="text",
        ),
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
    )
    p_off.generate_cards_for_chunk(pdf_path=pdf, chunk=chunk, system_prompt="Sys", previous_questions=[])
    assert seen_extra_bodies[-1] == {"thinking": {"type": "disabled"}}

    # 2. thinking=True injects {"thinking": {"type": "enabled"}}
    p_on = OpenAICompatProvider(
        ProviderConfig(
            type="openai_compat",
            base_url="https://api.xiaomimimo.com/v1",
            model="mimo-v2.6-flash",
            api_key_env="",
            input_mode="text",
            thinking=True,
        ),
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
    )
    p_on.generate_cards_for_chunk(pdf_path=pdf, chunk=chunk, system_prompt="Sys", previous_questions=[])
    assert seen_extra_bodies[-1] == {"thinking": {"type": "enabled"}}

    # 3. Endpoints that reject `thinking` with HTTP 400 automatically fall back and remember
    seen_extra_bodies.clear()
    p_compat = OpenAICompatProvider(
        ProviderConfig(
            type="openai_compat",
            base_url="http://localhost:11434/v1",
            model="qwen2.5vl:7b",
            api_key_env="",
            input_mode="text",
        ),
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(reject_thinking=True))),
    )
    cards = p_compat.generate_cards_for_chunk(
        pdf_path=pdf, chunk=chunk, system_prompt="Sys", previous_questions=[]
    )
    assert len(cards) == 1
    assert seen_extra_bodies == [{"thinking": {"type": "disabled"}}, None]


def test_gemini_thinking_config_and_unsupported_fallback(tmp_path: Path) -> None:
    pdf = _make_pdf(tmp_path / "lec.pdf", pages=1)
    chunk = PdfChunk(chunk_index=1, start_page=1, end_page=1, total_pages=1, pdf_bytes=pdf.read_bytes())

    seen_configs: list[object] = []

    class FakeModels:
        def __init__(self, *, reject_thinking: bool = False) -> None:
            self.reject_thinking = reject_thinking

        def generate_content(self, *, model: str, contents: list[object], config: object) -> object:
            seen_configs.append(config)
            if self.reject_thinking and getattr(config, "thinking_config", None) is not None:
                raise genai_errors.APIError(
                    400, {"error": {"message": "thinking_config is not supported"}}, None
                )
            batch = FlashcardBatch(cards=[Flashcard(front="Q?", back="A", slide_page=1)])
            return SimpleNamespace(parsed=batch, text=batch.model_dump_json())

    # 1. Default thinking=False sets thinking_budget=0; thinking=True sets -1
    for thinking_flag, expected_budget in ((False, 0), (True, -1)):
        seen_configs.clear()
        prov = GeminiProvider(
            ProviderConfig(type="gemini", model="gemini-3.5-flash-lite", thinking=thinking_flag),
            client=SimpleNamespace(models=FakeModels(), files=SimpleNamespace()),
        )
        prov.generate_cards_for_chunk(pdf_path=pdf, chunk=chunk, system_prompt="Sys", previous_questions=[])
        assert seen_configs[0].thinking_config.thinking_budget == expected_budget  # type: ignore[attr-defined]

    # 2. HTTP 400 rejecting thinking_config falls back cleanly
    seen_configs.clear()
    prov_fb = GeminiProvider(
        ProviderConfig(type="gemini", model="gemini-legacy", thinking=False),
        client=SimpleNamespace(models=FakeModels(reject_thinking=True), files=SimpleNamespace()),
    )
    cards = prov_fb.generate_cards_for_chunk(
        pdf_path=pdf, chunk=chunk, system_prompt="Sys", previous_questions=[]
    )
    assert len(cards) == 1
    assert getattr(seen_configs[0], "thinking_config") is not None
    assert getattr(seen_configs[1], "thinking_config") is None


def test_providers_propagate_language_and_include_tags_and_override_legacy_prompt(
    tmp_path: Path,
) -> None:
    from uniflashcards.prompts import apply_prompt_options

    pdf = _make_pdf(tmp_path / "lec.pdf", pages=1)
    chunk = PdfChunk(chunk_index=1, start_page=1, end_page=1, total_pages=1, pdf_bytes=pdf.read_bytes())

    legacy_prompt = "Rule 1: ALWAYS write flashcards in English and provide 1-3 tags."
    overridden = apply_prompt_options(legacy_prompt, language="Italian", include_tags=False)
    assert "Runtime Output Settings" in overridden
    assert "Italian" in overridden
    assert "DISABLED" in overridden

    seen_gemini_contents: list[list[object]] = []

    class FakeGeminiModels:
        def generate_content(self, *, model: str, contents: list[object], config: object) -> object:
            seen_gemini_contents.append(contents)
            batch = FlashcardBatch(cards=[Flashcard(front="Q?", back="A", slide_page=1)])
            return SimpleNamespace(parsed=batch, text=batch.model_dump_json())

    gem = GeminiProvider(
        ProviderConfig(type="gemini", model="gemini-3.5-flash-lite"),
        client=SimpleNamespace(models=FakeGeminiModels(), files=SimpleNamespace()),
        language="Italian",
        include_tags=False,
    )
    gem.generate_cards_for_chunk(pdf_path=pdf, chunk=chunk, system_prompt=overridden, previous_questions=[])
    gem_user_prompt = str(seen_gemini_contents[0][1])
    assert "in Italian" in gem_user_prompt

    seen_openai_messages: list[list[dict[str, object]]] = []

    class FakeOpenAICompletions:
        def create(self, **kwargs: object) -> object:
            seen_openai_messages.append(kwargs["messages"])  # type: ignore[arg-type]
            payload = json.dumps({"cards": [{"front": "Q?", "back": "A", "slide_page": 1, "tags": []}]})
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=payload))])

    oa = OpenAICompatProvider(
        ProviderConfig(
            type="openai_compat",
            base_url="https://api.deepseek.com/v1",
            model="deepseek-chat",
            api_key_env="",
            input_mode="text",
        ),
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeOpenAICompletions())),
        language="auto",
        include_tags=False,
    )
    oa.generate_cards_for_chunk(pdf_path=pdf, chunk=chunk, system_prompt="Sys", previous_questions=[])
    oa_user_prompt = str(seen_openai_messages[0][1]["content"])
    assert "same language as the lecture slides" in oa_user_prompt
    assert '"tags": []' in oa_user_prompt


