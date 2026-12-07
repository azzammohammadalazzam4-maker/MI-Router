from __future__ import annotations

import json
from typing import Any, AsyncIterator

from ..models import ChatCompletionRequest, NormalizedResult
from .base import ProviderAdapter


class AnthropicAdapter(ProviderAdapter):
    kind = "anthropic"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _body(self, model: str, request: ChatCompletionRequest, max_tokens: int | None,
              stream: bool) -> dict[str, Any]:
        system_parts: list[str] = []
        messages: list[dict[str, Any]] = []
        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(str(msg.content))
            else:
                content: Any = msg.content
                if isinstance(content, list):
                    blocks = []
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            blocks.append({"type": "text", "text": block.get("text", "")})
                        elif isinstance(block, dict) and block.get("type") == "image_url":
                            blocks.append({"type": "text", "text": "[image omitted: unsupported mapping]"})
                    content = blocks or "[empty]"
                messages.append({"role": "user" if msg.role == "tool" else msg.role,
                                 "content": content or "[empty]"})
        body: dict[str, Any] = {
            "model": model,
            "messages": messages or [{"role": "user", "content": "[empty]"}],
            "max_tokens": request.max_tokens or request.max_completion_tokens or max_tokens or 1024,
            "stream": stream,
        }
        if system_parts:
            body["system"] = "\n".join(system_parts)
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.top_p is not None:
            body["top_p"] = request.top_p
        if request.stop is not None:
            body["stop_sequences"] = ([request.stop] if isinstance(request.stop, str)
                                      else list(request.stop))
        if request.tools:
            body["tools"] = [
                {
                    "name": (t.get("function") or {}).get("name", "tool"),
                    "description": (t.get("function") or {}).get("description", ""),
                    "input_schema": (t.get("function") or {}).get("parameters", {"type": "object"}),
                }
                for t in request.tools
                if isinstance(t, dict)
            ]
        return body

    async def complete(self, model: str, request: ChatCompletionRequest,
                       max_tokens: int | None = None) -> NormalizedResult:
        url = f"{self.provider.base_url.rstrip('/')}/v1/messages"
        try:
            resp = await self.client.post(
                url, headers=self._headers(),
                json=self._body(model, request, max_tokens, stream=False),
            )
        except Exception as exc:
            raise self._wrap_transport(exc) from exc
        if resp.status_code >= 400:
            raise self._error(resp)
        data = resp.json()
        text = "".join(
            block.get("text", "") for block in data.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        )
        usage = data.get("usage") or {}
        return NormalizedResult(
            text=text,
            prompt_tokens=int(usage.get("input_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or 0),
            finish_reason=data.get("stop_reason") or "stop",
            raw=data,
        )

    async def stream(self, model: str, request: ChatCompletionRequest,
                     max_tokens: int | None = None) -> AsyncIterator[str]:
        url = f"{self.provider.base_url.rstrip('/')}/v1/messages"
        try:
            async with self.client.stream(
                "POST", url, headers=self._headers(),
                json=self._body(model, request, max_tokens, stream=True),
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode(errors="replace")
                    raise self._error(resp, body)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        event = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "content_block_delta":
                        text = (event.get("delta") or {}).get("text")
                        if text:
                            yield text
        except Exception as exc:
            if hasattr(exc, "kind"):
                raise
            raise self._wrap_transport(exc) from exc

    async def list_models(self) -> list[str]:
        url = f"{self.provider.base_url.rstrip('/')}/v1/models"
        try:
            resp = await self.client.get(url, headers=self._headers())
        except Exception as exc:
            raise self._wrap_transport(exc) from exc
        if resp.status_code >= 400:
            raise self._error(resp)
        return [m.get("id", "") for m in resp.json().get("data", []) if m.get("id")]
