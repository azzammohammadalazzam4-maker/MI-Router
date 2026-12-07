"""Provider adapter interface and error normalisation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from ..models import ChatCompletionRequest, NormalizedResult, ProviderConfig


class ProviderError(Exception):
    """Normalised provider failure.

    kind is one of: auth, rate_limit, timeout, server, bad_request, unavailable, unsupported.
    """

    def __init__(self, kind: str, message: str, status: int | None = None,
                 retry_after: float | None = None, provider: str = "") -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.retry_after = retry_after
        self.provider = provider

    @property
    def retryable(self) -> bool:
        return self.kind in {"rate_limit", "timeout", "server", "unavailable"}

    def __str__(self) -> str:  # keep messages short and secret-free
        prefix = f"[{self.provider}] " if self.provider else ""
        return f"{prefix}{self.kind}: {self.args[0]}"


@dataclass
class ProviderCredentials:
    api_key: str | None = None
    base_url: str | None = None


class ProviderAdapter(ABC):
    kind: str = "custom"

    def __init__(
        self,
        provider: ProviderConfig,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.provider = provider
        self.api_key = api_key
        self._client = client
        self._owned_client = client is None
        self.timeout = provider.timeout or timeout

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def aclose(self) -> None:
        if self._owned_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _error(self, response: httpx.Response, body: str = "") -> ProviderError:
        status = response.status_code
        snippet = (body or response.text or "").strip().replace("\n", " ")[:300]
        retry_after: float | None = None
        header = response.headers.get("retry-after")
        if header:
            try:
                retry_after = float(header)
            except ValueError:
                retry_after = None
        if status in (401, 403):
            kind = "auth"
        elif status == 429:
            kind = "rate_limit"
        elif status == 408:
            kind = "timeout"
        elif 400 <= status < 500:
            kind = "bad_request"
        elif status >= 500:
            kind = "server"
        else:
            kind = "unavailable"
        return ProviderError(kind, f"HTTP {status}: {snippet}", status=status,
                             retry_after=retry_after, provider=self.provider.name)

    def _wrap_transport(self, exc: Exception) -> ProviderError:
        if isinstance(exc, httpx.TimeoutException):
            return ProviderError("timeout", str(exc) or "request timed out",
                                 provider=self.provider.name)
        return ProviderError("unavailable", f"{type(exc).__name__}: {exc}"[:300],
                             provider=self.provider.name)

    @abstractmethod
    async def complete(self, model: str, request: ChatCompletionRequest,
                       max_tokens: int | None = None) -> NormalizedResult:
        ...

    @abstractmethod
    def stream(self, model: str, request: ChatCompletionRequest,
               max_tokens: int | None = None) -> AsyncIterator[str]:
        ...

    async def list_models(self) -> list[str]:
        return []
