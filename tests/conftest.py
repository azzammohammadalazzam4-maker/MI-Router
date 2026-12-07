from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mi_router.config import Settings  # noqa: E402
from mi_router.db import RouterStore  # noqa: E402
from mi_router.models import CapabilityProfile, ModelSpec, Pricing, ProviderConfig  # noqa: E402
from mi_router.registry import Registry  # noqa: E402


def _cap(**quality: float) -> CapabilityProfile:
    base = dict.fromkeys(
        ["simple_question", "summarization", "translation", "basic_coding", "complex_coding",
         "debugging", "math_reasoning", "research", "architecture_design", "multimodal"], 0.5)
    base.update(quality)
    return CapabilityProfile(quality=base)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(home=tmp_path, db_path=tmp_path / "router.db",
                    secrets_path=tmp_path / "secrets.json", max_attempts=3,
                    breaker_threshold=2, breaker_cooldown=60)


@pytest.fixture()
def store(settings: Settings) -> RouterStore:
    st = RouterStore(settings.db_path)
    yield st
    st.close()


@pytest.fixture()
def registry(store: RouterStore, settings: Settings) -> Registry:
    reg = Registry(store, settings)
    # Control the catalog in tests: drop the seeded models, add deterministic ones.
    for row in store.models(enabled_only=False):
        store.execute("DELETE FROM models WHERE id = ?", (row["id"],))
    for row in store.providers(enabled_only=False):
        store.execute("DELETE FROM providers WHERE id = ?", (row["id"],))

    openai = reg.add_provider(ProviderConfig(name="mock-openai", kind="openai",
                                             base_url="http://openai.test/v1"))
    local = reg.add_provider(ProviderConfig(name="mock-ollama", kind="ollama",
                                            base_url="http://local.test:11434"))
    alt = reg.add_provider(ProviderConfig(name="mock-alt", kind="openai_compatible",
                                          base_url="http://alt.test/v1"))

    reg.add_model(ModelSpec(
        provider_id=openai.id, name="budget-model", display_name="Budget",
        capability=_cap(simple_question=0.8, summarization=0.8, basic_coding=0.62,
                        complex_coding=0.45, debugging=0.6, math_reasoning=0.5,
                        research=0.55, architecture_design=0.35),
        pricing=Pricing(input_per_mtok=0.15, output_per_mtok=0.6),
        latency_prior_ms=900))
    reg.add_model(ModelSpec(
        provider_id=openai.id, name="premium-model", display_name="Premium",
        capability=_cap(simple_question=0.9, summarization=0.9, basic_coding=0.92,
                        complex_coding=0.94, debugging=0.92, math_reasoning=0.9,
                        research=0.9, architecture_design=0.93),
        pricing=Pricing(input_per_mtok=5.0, output_per_mtok=20.0),
        latency_prior_ms=2200))
    reg.add_model(ModelSpec(
        provider_id=alt.id, name="fast-model", display_name="Fast",
        capability=_cap(simple_question=0.72, summarization=0.7, basic_coding=0.55,
                        complex_coding=0.35, debugging=0.45, math_reasoning=0.4,
                        research=0.45, architecture_design=0.3),
        pricing=Pricing(input_per_mtok=1.0, output_per_mtok=3.0),
        latency_prior_ms=250))
    reg.add_model(ModelSpec(
        provider_id=local.id, name="local-model", display_name="Local",
        capability=CapabilityProfile(
            quality={"simple_question": 0.62, "summarization": 0.55, "basic_coding": 0.5,
                     "complex_coding": 0.2, "debugging": 0.35, "translation": 0.5,
                     "architecture_design": 0.2, "research": 0.3, "math_reasoning": 0.3},
            default_quality=0.25,
            context_window=8192, supports_streaming=True, supports_tools=False, local=True),
        pricing=Pricing(input_per_mtok=0.0, output_per_mtok=0.0),
        latency_prior_ms=400))
    return reg


def openai_payload(model: str, text: str = "", prompt_tokens: int = 12,
                   completion_tokens: int = 7) -> dict[str, Any]:
    return {
        "id": "chatcmpl-mock", "object": "chat.completion", "created": 1,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant",
                                             "content": text or f"answer from {model}"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
    }


class MockProvider:
    """Deterministic provider behaviour keyed by model name."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.behaviour: dict[str, str] = {}   # model -> ok|fail500|rate429|auth401|timeout

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        model = body.get("model", "unknown")
        mode = self.behaviour.get(model, "ok")
        self.calls.append({"url": str(request.url), "model": model, "mode": mode,
                           "auth": request.headers.get("authorization", "")})
        if mode == "fail500":
            return httpx.Response(500, json={"error": {"message": "upstream exploded"}})
        if mode == "rate429":
            return httpx.Response(429, json={"error": {"message": "slow down"}},
                                  headers={"retry-after": "1"})
        if mode == "auth401":
            return httpx.Response(401, json={"error": {"message": "bad key"}})
        if mode == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if "local.test" in str(request.url):
            return httpx.Response(200, json={
                "model": model, "done": True,
                "message": {"role": "assistant", "content": f"answer from {model}"},
                "prompt_eval_count": 11, "eval_count": 5})
        return httpx.Response(200, json=openai_payload(model))


@pytest.fixture()
def mock() -> MockProvider:
    return MockProvider()


@pytest.fixture()
def mock_client(mock: MockProvider) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(mock.handler))
