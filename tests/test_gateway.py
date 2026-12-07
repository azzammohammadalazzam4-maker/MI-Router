"""Gateway execution, fallback, breaker, streaming and cost tests (mocked providers)."""

from __future__ import annotations

import asyncio
import json

import pytest

from mi_router.gateway import BudgetExceeded, Gateway, RoutingFailed
from mi_router.models import Budget, ChatCompletionRequest


def req(text: str = "Write a function that reverses a list", model: str = "mi-auto", **kwargs):
    return ChatCompletionRequest(messages=[{"role": "user", "content": text}],
                                 model=model, **kwargs)


@pytest.fixture()
def gateway(store, registry, settings, mock_client) -> Gateway:
    return Gateway(store, settings, registry, client=mock_client)


def run(coro):
    return asyncio.run(coro)


def test_successful_routed_call_records_usage_and_cost(store, registry, gateway):
    response = run(gateway.complete(req()))
    assert response.choices[0].message.content.startswith("answer from ")
    assert response.usage.prompt_tokens == 12
    assert response.usage.completion_tokens == 7
    assert response.mi_router["selected_model"] == response.model

    row = store.one("SELECT * FROM requests")
    assert row["status"] == "ok"
    assert row["selected_model"] == response.model
    assert row["prompt_tokens"] == 12
    assert row["completion_tokens"] == 7
    assert row["cost_estimated"] > 0
    assert row["category"]
    assert row["attempts"] == 1


def test_explicit_model_bypasses_routing(store, registry, gateway):
    response = run(gateway.complete(req(model="premium-model")))
    assert response.model == "premium-model"
    decision = response.mi_router
    assert decision["requested_model"] == "premium-model"


def test_fallback_after_provider_failure(store, registry, gateway, mock):
    mock.behaviour["budget-model"] = "fail500"
    # cost strategy with a quality floor picks budget-model as primary for basic coding
    response = run(gateway.complete(req(min_quality=0.55), strategy="cost"))
    assert response.model != "budget-model"
    record = store.one("SELECT * FROM requests")
    assert record["fallback_used"] == 1
    attempts = store.query("SELECT * FROM attempts WHERE status='error'")
    assert any(a["model"] == "budget-model" for a in attempts)
    assert response.mi_router["attempts"]


def test_rate_limit_is_normalised_and_falls_back(store, registry, gateway, mock):
    mock.behaviour["budget-model"] = "rate429"
    response = run(gateway.complete(req(min_quality=0.55), strategy="cost"))
    assert response.model != "budget-model"
    attempts = store.query("SELECT * FROM attempts")
    assert any("rate_limit" in (a["error"] or "") for a in attempts)


def test_auth_error_skips_that_model_and_falls_back(store, registry, gateway, mock):
    mock.behaviour["budget-model"] = "auth401"
    response = run(gateway.complete(req(min_quality=0.55), strategy="cost"))
    # a bad key for one provider must not take the whole router down while others work
    assert response.model != "budget-model"
    attempts = store.query("SELECT * FROM attempts")
    assert any("auth" in (a["error"] or "") for a in attempts)


def test_all_failures_are_recorded(store, registry, gateway, mock):
    # the local model also fails, so every candidate in the chain is dead
    for name in ("budget-model", "premium-model", "fast-model", "local-model"):
        mock.behaviour[name] = "fail500"
    with pytest.raises(RoutingFailed):
        run(gateway.complete(req(), strategy="cost"))
    row = store.one("SELECT * FROM requests")
    assert row["status"] == "error"
    assert row["error"]


def test_circuit_breaker_opens_after_repeated_failures(store, registry, settings, mock, mock_client):
    gateway = Gateway(store, settings, registry, client=mock_client,
                      sleep=lambda _s: asyncio.sleep(0))
    mock.behaviour["budget-model"] = "fail500"
    for _ in range(2):
        with pytest.raises(RoutingFailed):
            run(gateway.complete(req(model="budget-model")))
    row = store.one("SELECT * FROM breakers WHERE model='budget-model'")
    assert row is not None and row["failures"] >= 2 and row["opened_at"]
    with pytest.raises(RoutingFailed):
        run(gateway.complete(req(model="budget-model")))
    assert store.one("SELECT * FROM requests ORDER BY created_at DESC")["error"]


def test_budget_blocks_execution(store, registry, gateway):
    registry.set_budget(Budget(project="demo", limit_usd=0.000001, period="daily"))
    store.execute(
        "INSERT INTO requests(id, request_id, project, category, complexity, strategy,"
        " requested_model, selected_model, provider, cost_estimated, latency_ms, status, created_at)"
        " VALUES ('x','r','demo','basic_coding',0.3,'cost','m','m','p',0.5,10,'ok','2999-01-01T00:00:00+00:00')")
    with pytest.raises(BudgetExceeded) as exc:
        run(gateway.complete(req(project="demo")))
    assert exc.value.budget["exceeded"] is True


def test_streaming_yields_real_sse_and_records(store, registry, gateway, mock, mock_client):
    import httpx

    def streaming_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body.get("model")
        if body.get("stream"):
            chunks = [
                f'data: {json.dumps({"choices": [{"delta": {"content": part}}]})}\n\n'
                for part in ["Hello", " from", f" {model}"]
            ]
            chunks.append("data: [DONE]\n\n")
            return httpx.Response(200, text="".join(chunks),
                                  headers={"content-type": "text/event-stream"})
        return mock.handler(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(streaming_handler))
    gw = Gateway(store, gateway.settings, registry, client=client)

    async def collect():
        out = []
        async for chunk in gw.stream(req()):
            out.append(chunk)
        return out

    chunks = asyncio.run(collect())
    text = "".join(
        json.loads(c[6:])["choices"][0]["delta"].get("content", "")
        for c in chunks if c.startswith("data: {") and "delta" in c
    )
    assert "Hello" in text
    assert chunks[-1].strip() == "data: [DONE]"
    row = store.one("SELECT * FROM requests WHERE stream=1")
    assert row["status"] == "ok"
    assert row["completion_tokens"] > 0


def test_feedback_updates_model_stats(store, registry, gateway):
    response = run(gateway.complete(req()))
    record = store.one("SELECT * FROM requests ORDER BY created_at DESC")
    result = gateway.record_feedback(record["id"], "good", success=True, comment="nice")
    assert result["recorded"] is True
    stats = store.feedback_stats(record["selected_model"])
    assert stats["count"] == 1


def test_reason_is_recorded_for_audit(store, registry, gateway):
    run(gateway.complete(req()))
    row = store.one("SELECT * FROM requests")
    assert row["routing_reason"]
    payload = json.loads(row["decision"])
    assert payload["category"]
    assert payload["classification"]["signals"]
