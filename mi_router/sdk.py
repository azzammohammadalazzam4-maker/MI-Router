"""Python SDK for MI-Router.

Two ways to use it:

    from openai import OpenAI
    client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="mi-router-local")

    from mi_router.sdk import RouterClient
    client = RouterClient("http://127.0.0.1:8787", api_key="mi-router-local")
    print(client.complete([{"role": "user", "content": "hi"}], strategy="cost"))
"""

from __future__ import annotations

from typing import Any, Iterable

import httpx


class RouterClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8787",
                 api_key: str | None = None, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        kwargs.setdefault("headers", self._headers())
        resp = self._client.request(method, path, **kwargs)
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "RouterClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- OpenAI-compatible -------------------------------------------
    def complete(self, messages: Iterable[dict[str, Any]], model: str = "mi-auto",
                 strategy: str | None = None, project: str | None = None,
                 max_tokens: int | None = None, temperature: float | None = None,
                 **extra: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"model": model, "messages": list(messages), **extra}
        if strategy:
            body["strategy"] = strategy
        if project:
            body["project"] = project
        if max_tokens:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        return self._request("POST", "/v1/chat/completions", json=body)

    def text(self, prompt: str, **kwargs: Any) -> str:
        data = self.complete([{"role": "user", "content": prompt}], **kwargs)
        return data["choices"][0]["message"]["content"] or ""

    # -- control plane ------------------------------------------------
    def explain(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        body = {"model": kwargs.pop("model", "mi-auto"),
                "messages": [{"role": "user", "content": prompt}], **kwargs}
        return self._request("POST", "/api/routing/explain", json=body)

    def stats(self) -> dict[str, Any]:
        return self._request("GET", "/api/stats")

    def models(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/models")

    def providers(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/providers")

    def requests(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._request("GET", "/api/requests", params={"limit": limit})

    def feedback(self, request_id: str, rating: str = "good", success: bool | None = None,
                 comment: str = "") -> dict[str, Any]:
        return self._request("POST", "/api/feedback", json={
            "request_id": request_id, "rating": rating, "success": success, "comment": comment})

    def set_budget(self, project: str, limit_usd: float, period: str = "monthly") -> dict[str, Any]:
        return self._request("POST", "/api/budgets", json={
            "project": project, "limit_usd": limit_usd, "period": period})

    def add_rule(self, **rule: Any) -> dict[str, Any]:
        return self._request("POST", "/api/rules", json=rule)
