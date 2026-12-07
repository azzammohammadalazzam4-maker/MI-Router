from __future__ import annotations

import json
from typing import Any, AsyncIterator

from ..models import ChatCompletionRequest, NormalizedResult
from .base import ProviderAdapter


class GeminiAdapter(ProviderAdapter):
    kind = "gemini"

    def _url(self, model: str, stream: bool) -> str:
        base = self.provider.base_url.rstrip("/") or "https://generativelanguage.googleapis.com"
        action = "streamGenerateContent?alt=sse" if stream else "generateContent"
        return f"{base}/v1beta/models/{model}:{action}"

    def _params(self) -> dict[str, str]:
        return {"key": self.api_key} if self.api_key else {}

    def _body(self, request: ChatCompletionRequest, max_tokens: int | None) -> dict[str, Any]:
        contents: list[dict[str, Any]] = []
        system_parts: list[str] = []
        for msg in request.messages:
            if msg.role == "system":
                system_parts.append(str(msg.content))
                continue
            parts: list[dict[str, Any]] = []
            if isinstance(msg.content, str):
                parts.append({"text": msg.content})
            elif isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append({"text": block.get("text", "")})
            contents.append({"role": "model" if msg.role == "assistant" else "user",
                             "parts": parts or [{"text": ""}]})
        body: dict[str, Any] = {"contents": contents}
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        generation: dict[str, Any] = {}
        if request.temperature is not None:
            generation["temperature"] = request.temperature
        if request.top_p is not None:
            generation["topP"] = request.top_p
        limit = request.max_tokens or request.max_completion_tokens or max_tokens
        if limit:
            generation["maxOutputTokens"] = limit
        if request.stop is not None:
            generation["stopSequences"] = ([request.stop] if isinstance(request.stop, str)
                                           else list(request.stop))
        if generation:
            body["generationConfig"] = generation
        return body

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        out = []
        for candidate in data.get("candidates", []) or []:
            for part in (candidate.get("content") or {}).get("parts", []) or []:
                if "text" in part:
                    out.append(part["text"])
        return "".join(out)

    async def complete(self, model: str, request: ChatCompletionRequest,
                       max_tokens: int | None = None) -> NormalizedResult:
        try:
            resp = await self.client.post(
                self._url(model, False), params=self._params(),
                json=self._body(request, max_tokens),
            )
        except Exception as exc:
            raise self._wrap_transport(exc) from exc
        if resp.status_code >= 400:
            raise self._error(resp)
        data = resp.json()
        usage = data.get("usageMetadata") or {}
        candidates = data.get("candidates") or [{}]
        return NormalizedResult(
            text=self._extract_text(data),
            prompt_tokens=int(usage.get("promptTokenCount") or 0),
            completion_tokens=int(usage.get("candidatesTokenCount") or 0),
            finish_reason=(candidates[0].get("finishReason") or "stop").lower(),
            raw=data,
        )

    async def stream(self, model: str, request: ChatCompletionRequest,
                     max_tokens: int | None = None) -> AsyncIterator[str]:
        try:
            async with self.client.stream(
                "POST", self._url(model, True), params=self._params(),
                json=self._body(request, max_tokens),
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
                    text = self._extract_text(event) if isinstance(event, dict) else ""
                    if text:
                        yield text
        except Exception as exc:
            if hasattr(exc, "kind"):
                raise
            raise self._wrap_transport(exc) from exc

    async def list_models(self) -> list[str]:
        base = self.provider.base_url.rstrip("/") or "https://generativelanguage.googleapis.com"
        try:
            resp = await self.client.get(f"{base}/v1beta/models", params=self._params())
        except Exception as exc:
            raise self._wrap_transport(exc) from exc
        if resp.status_code >= 400:
            raise self._error(resp)
        models = resp.json().get("models", [])
        return [m.get("name", "").replace("models/", "") for m in models if m.get("name")]
