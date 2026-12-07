"""Provider adapter mapping tests and OpenAI-compatible API tests."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from mi_router.api import create_app
from mi_router.config import Settings
from mi_router.models import ChatCompletionRequest, ProviderConfig
from mi_router.providers import ProviderError, build_adapter


def run(coro):
    return asyncio.run(coro)


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


OPENAI_REQ = ChatCompletionRequest(
    messages=[{"role": "system", "content": "be terse"},
              {"role": "user", "content": "hi"}],
    max_tokens=64, temperature=0.2)


def test_openai_adapter_maps_request_and_usage():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3}})

    adapter = build_adapter(
        ProviderConfig(name="openai", kind="openai", base_url="https://api.openai.com/v1"),
        api_key="sk-test", client=_client(handler))
    result = run(adapter.complete("gpt-4o-mini", OPENAI_REQ))
    assert seen["url"].endswith("/chat/completions")
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "gpt-4o-mini"
    assert result.text == "hello"
    assert result.prompt_tokens == 5 and result.completion_tokens == 3


def test_anthropic_adapter_maps_system_and_usage():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["key"] = request.headers.get("x-api-key")
        return httpx.Response(200, json={
            "content": [{"type": "text", "text": "bonjour"}],
            "usage": {"input_tokens": 9, "output_tokens": 4},
            "stop_reason": "end_turn"})

    adapter = build_adapter(
        ProviderConfig(name="anthropic", kind="anthropic", base_url="https://api.anthropic.com"),
        api_key="sk-ant", client=_client(handler))
    result = run(adapter.complete("claude-sonnet-4-5", OPENAI_REQ))
    assert seen["body"]["system"] == "be terse"
    assert seen["body"]["messages"][0]["content"] == "hi"
    assert seen["key"] == "sk-ant"
    assert result.text == "bonjour"
    assert result.prompt_tokens == 9


def test_gemini_adapter_maps_contents():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "gemini says hi"}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3}})

    adapter = build_adapter(
        ProviderConfig(name="gemini", kind="gemini",
                       base_url="https://generativelanguage.googleapis.com"),
        api_key="g-key", client=_client(handler))
    result = run(adapter.complete("gemini-2.0-flash", OPENAI_REQ))
    assert "generateContent" in seen["url"]
    assert seen["body"]["contents"][0]["parts"][0]["text"] == "hi"
    assert result.text == "gemini says hi"


def test_ollama_adapter_uses_local_api():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"message": {"content": "local answer"},
                                         "prompt_eval_count": 6, "eval_count": 2, "done": True})

    adapter = build_adapter(
        ProviderConfig(name="ollama", kind="ollama", base_url="http://127.0.0.1:11434"),
        client=_client(handler))
    result = run(adapter.complete("llama3.2:3b", OPENAI_REQ))
    assert seen["url"].endswith("/api/chat")
    assert result.text == "local answer"
    assert result.prompt_tokens == 6


@pytest.mark.parametrize("status,kind", [(401, "auth"), (429, "rate_limit"),
                                         (400, "bad_request"), (500, "server"), (503, "server")])
def test_error_normalisation(status, kind):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "nope"}})

    adapter = build_adapter(
        ProviderConfig(name="p", kind="openai", base_url="http://x.test/v1"),
        client=_client(handler))
    with pytest.raises(ProviderError) as exc:
        run(adapter.complete("m", OPENAI_REQ))
    assert exc.value.kind == kind
    assert "sk-" not in str(exc.value)


def test_timeout_is_normalised():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    adapter = build_adapter(
        ProviderConfig(name="p", kind="openai", base_url="http://x.test/v1"),
        client=_client(handler))
    with pytest.raises(ProviderError) as exc:
        run(adapter.complete("m", OPENAI_REQ))
    assert exc.value.kind == "timeout"


# ------------------------------------------------------------------ API
@pytest.fixture()
def app_env(tmp_path, registry):
    settings = Settings(home=tmp_path, db_path=tmp_path / "router.db",
                        secrets_path=tmp_path / "secrets.json", api_key="local-test-key")
    app = create_app(settings)
    return app


@pytest.fixture()
def api(app_env):
    with TestClient(app_env) as client:
        yield client


def test_health_is_public(api):
    assert api.get("/api/health").json()["status"] == "ok"


def test_protected_routes_require_key(api):
    assert api.get("/api/stats").status_code == 401
    assert api.get("/api/stats", headers={"Authorization": "Bearer local-test-key"}).status_code == 200


def test_openai_compatible_surface_lists_mi_auto(api):
    models = api.get("/v1/models").json()["data"]
    assert any(m["id"] == "mi-auto" for m in models)


def test_openai_compatible_call_requires_key(api):
    body = {"model": "mi-auto", "messages": [{"role": "user", "content": "hi"}]}
    assert api.post("/v1/chat/completions", json=body).status_code == 401


def test_explain_endpoint(api):
    res = api.post("/api/routing/explain",
                   headers={"Authorization": "Bearer local-test-key"},
                   json={"model": "mi-auto",
                         "messages": [{"role": "user", "content": "Write a Python function"}]})
    assert res.status_code == 200
    body = res.json()
    assert body["classification"]["category"] == "basic_coding"
    assert body["decision"]["chosen_model"]


def test_stats_endpoint_shape(api):
    res = api.get("/api/stats", headers={"Authorization": "Bearer local-test-key"})
    body = res.json()
    for key in ("requests", "successful", "estimated_spend_usd", "reported_spend_usd",
                "by_model", "by_category", "local_requests", "cloud_requests"):
        assert key in body


def test_provider_key_is_masked_and_never_returned(api):
    headers = {"Authorization": "Bearer local-test-key"}
    providers = api.get("/api/providers", headers=headers).json()
    ids = {p["name"]: p["id"] for p in providers}
    res = api.post(f"/api/providers/{ids['mock-openai']}/key", headers=headers,
                   json={"api_key": "sk-very-secret-value"})
    assert res.status_code == 200
    assert res.json()["hint"] == "…alue"
    payload = api.get("/api/providers", headers=headers).json()
    text = json.dumps(payload)
    assert "sk-very-secret-value" not in text


def test_rules_and_budget_endpoints(api):
    headers = {"Authorization": "Bearer local-test-key"}
    created = api.post("/api/rules", headers=headers, json={
        "name": "force premium for research", "priority": 5,
        "match_category": "research", "force_model": "premium-model"})
    assert created.status_code == 201
    assert api.get("/api/rules", headers=headers).json()[0]["name"] == "force premium for research"

    budget = api.post("/api/budgets", headers=headers,
                      json={"project": "demo", "limit_usd": 5, "period": "monthly"})
    assert budget.status_code == 200
    assert api.get("/api/budgets", headers=headers).json()[0]["project"] == "demo"


def test_dashboard_is_served(api):
    res = api.get("/")
    assert res.status_code == 200
    assert "MI-Router" in res.text
