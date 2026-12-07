from __future__ import annotations

import json
from typing import Any, AsyncIterator

from ..models import ChatCompletionRequest, NormalizedResult
from .base import ProviderAdapter, ProviderError


class OpenAICompatibleAdapter(ProviderAdapter):
    """OpenAI, OpenAI-compatible gateways (Groq, vLLM, LM Studio, ...) and custom endpoints."""

    kind = "openai"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _body(self, model: str, request: ChatCompletionRequest, max_tokens: int | None,
              stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "stream": stream,
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        limit = request.max_tokens or request.max_completion_tokens or max_tokens
        if limit:
            body["max_tokens"] = limit
        if request.stop is not None:
            body["stop"] = request.stop
        if request.tools:
            body["tools"] = request.tools
            if request.tool_choice is not None:
                body["tool_choice"] = request.tool_choice
        if request.response_format:
            body["response_format"] = request.response_format
        if request.user:
            body["user"] = request.user
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    async def complete(self, model: str, request: ChatCompletionRequest,
                       max_tokens: int | None = None) -> NormalizedResult:
        url = f"{self.provider.base_url.rstrip('/')}/chat/completions"
        try:
            resp = await self.client.post(
                url, headers=self._headers(),
                json=self._body(model, request, max_tokens, stream=False),
            )
        except ProviderError:
            raise
        except Exception as exc:
            raise self._wrap_transport(exc) from exc
        if resp.status_code >= 400:
            raise self._error(resp)
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        return NormalizedResult(
            text=message.get("content") or "",
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=choice.get("finish_reason") or "stop",
            tool_calls=message.get("tool_calls"),
            raw=data,
            provider_reported_cost=_reported_cost(data),
        )

    async def stream(self, model: str, request: ChatCompletionRequest,
                     max_tokens: int | None = None) -> AsyncIterator[str]:
        url = f"{self.provider.base_url.rstrip('/')}/chat/completions"
        try:
            async with self.client.stream(
                "POST", url, headers=self._headers(),
                json=self._body(model, request, max_tokens, stream=True),
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode(errors="replace")
                    raise self._error(resp, body)
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        content = delta.get("content")
                        if content:
                            yield content
        except ProviderError:
            raise
        except Exception as exc:
            raise self._wrap_transport(exc) from exc

    async def list_models(self) -> list[str]:
        url = f"{self.provider.base_url.rstrip('/')}/models"
        try:
            resp = await self.client.get(url, headers=self._headers())
        except Exception as exc:
            raise self._wrap_transport(exc) from exc
        if resp.status_code >= 400:
            raise self._error(resp)
        data = resp.json()
        items = data.get("data") if isinstance(data, dict) else data
        return [str(item.get("id")) for item in (items or []) if isinstance(item, dict)]


def _reported_cost(data: dict[str, Any]) -> float | None:
    """Some gateways report an explicit cost; trust only explicit numeric fields."""
    for key in ("cost", "total_cost", "cost_usd"):
        value = data.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    usage = data.get("usage") or {}
    for key in ("cost", "total_cost", "cost_usd"):
        value = usage.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None
