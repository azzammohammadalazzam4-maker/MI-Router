"""Provider adapter registry."""

from __future__ import annotations

import httpx

from ..models import ProviderConfig
from .anthropic import AnthropicAdapter
from .base import ProviderAdapter, ProviderError
from .gemini import GeminiAdapter
from .ollama import OllamaAdapter
from .openai_compat import OpenAICompatibleAdapter

ADAPTERS: dict[str, type[ProviderAdapter]] = {
    "openai": OpenAICompatibleAdapter,
    "openai_compatible": OpenAICompatibleAdapter,
    "custom": OpenAICompatibleAdapter,
    "anthropic": AnthropicAdapter,
    "gemini": GeminiAdapter,
    "ollama": OllamaAdapter,
}


def build_adapter(
    provider: ProviderConfig,
    api_key: str | None = None,
    client: httpx.AsyncClient | None = None,
    timeout: float = 120.0,
) -> ProviderAdapter:
    cls = ADAPTERS.get(provider.kind)
    if cls is None:
        raise ValueError(f"unsupported provider kind: {provider.kind}")
    return cls(provider=provider, api_key=api_key, client=client, timeout=timeout)


__all__ = [
    "ProviderAdapter",
    "ProviderError",
    "ADAPTERS",
    "build_adapter",
    "OpenAICompatibleAdapter",
    "AnthropicAdapter",
    "GeminiAdapter",
    "OllamaAdapter",
]
