from __future__ import annotations

import json
from typing import Any, AsyncIterator

from ..models import ChatCompletionRequest, NormalizedResult
from .base import ProviderAdapter


class OllamaAdapter(ProviderAdapter):
    kind = "ollama"

    def _body(self, model: str, request: ChatCompletionRequest, max_tokens: int | None,
              stream: bool) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.top_p is not None:
            options["top_p"] = request.top_p
        limit = request.max_tokens or request.max_completion_tokens or max_tokens
        if limit:
            options["num_predict"] = limit
        if request.stop is not None:
            options["stop"] = ([request.stop] if isinstance(request.stop, str) else list(request.stop))
        body = {
            "model": model,
            "messages": [
                {"role": m.role, "content": m.content if isinstance(m.content, str) else str(m.content)}
                for m in request.messages
            ],
            "stream": stream,
        }
        if options:
            body["options"] = options
        return body

    async def complete(self, model: str, request: ChatCompletionRequest,
                       max_tokens: int | None = None) -> NormalizedResult:
        url = f"{self.provider.base_url.rstrip('/')}/api/chat"
        try:
            resp = await self.client.post(
                url, json=self._body(model, request, max_tokens, False), timeout=self.timeout)
        except Exception as exc:
            raise self._wrap_transport(exc) from exc
        if resp.status_code >= 400:
            raise self._error(resp)
        data = resp.json()
        return NormalizedResult(
            text=(data.get("message") or {}).get("content", ""),
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            finish_reason="stop" if data.get("done", True) else "length",
            raw=data,
        )

    async def stream(self, model: str, request: ChatCompletionRequest,
                     max_tokens: int | None = None) -> AsyncIterator[str]:
        url = f"{self.provider.base_url.rstrip('/')}/api/chat"
        try:
            async with self.client.stream(
                "POST", url, json=self._body(model, request, max_tokens, True),
                timeout=self.timeout,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode(errors="replace")
                    raise self._error(resp, body)
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    content = (event.get("message") or {}).get("content")
                    if content:
                        yield content
        except Exception as exc:
            if hasattr(exc, "kind"):
                raise
            raise self._wrap_transport(exc) from exc

    async def list_models(self) -> list[str]:
        url = f"{self.provider.base_url.rstrip('/')}/api/tags"
        try:
            resp = await self.client.get(url, timeout=10.0)
        except Exception as exc:
            raise self._wrap_transport(exc) from exc
        if resp.status_code >= 400:
            raise self._error(resp)
        return [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
