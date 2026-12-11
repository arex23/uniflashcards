"""AI flashcard generation providers."""

from uniflashcards.providers.base import (
    FallbackCallback,
    FlashcardProvider,
    ModelChain,
    ProviderAuthError,
    ProviderError,
    ProviderQuotaExhaustedError,
    ProviderRateLimitError,
    ProviderTransientError,
    RateLimiter,
    RetryCallback,
    create_provider,
    normalize_chunk_cards,
    parse_flashcard_json,
)
from uniflashcards.providers.gemini import GeminiProvider
from uniflashcards.providers.openai_compat import OpenAICompatProvider

__all__ = [
    "FallbackCallback",
    "FlashcardProvider",
    "GeminiProvider",
    "ModelChain",
    "OpenAICompatProvider",
    "ProviderAuthError",
    "ProviderError",
    "ProviderQuotaExhaustedError",
    "ProviderRateLimitError",
    "ProviderTransientError",
    "RateLimiter",
    "RetryCallback",
    "create_provider",
    "normalize_chunk_cards",
    "parse_flashcard_json",
]
