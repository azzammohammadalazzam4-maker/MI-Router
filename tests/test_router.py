"""Routing strategy and feasibility tests."""

from mi_router.models import ChatCompletionRequest, RoutingRule
from mi_router.router import Router


def req(text: str, **kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[{"role": "user", "content": text}], **kwargs)


def test_cost_strategy_picks_cheapest_that_qualifies(store, registry):
    decision = Router(store, registry).route(
        req("Write a function to reverse a list", min_quality=0.55), strategy_override="cost")
    assert decision.chosen_model == "budget-model"
    assert "cheapest" in decision.reason
    assert decision.estimated_cost > 0


def test_cost_strategy_can_choose_a_free_local_model(store, registry):
    decision = Router(store, registry).route(req("Write a function to reverse a list"),
                                             strategy_override="cost")
    assert decision.chosen_model == "local-model"
    assert decision.estimated_cost == 0.0


def test_quality_strategy_picks_highest_capability(store, registry):
    decision = Router(store, registry).route(
        req("Design the system architecture for a multi-tenant platform"), strategy_override="quality")
    assert decision.chosen_model == "premium-model"


def test_speed_strategy_picks_lowest_latency(store, registry):
    decision = Router(store, registry).route(req("Summarize this"), strategy_override="speed")
    assert decision.chosen_model == "fast-model"


def test_local_first_uses_local_when_adequate(store, registry):
    decision = Router(store, registry).route(req("What is HTTP?"), strategy_override="local_first")
    assert decision.chosen_model == "local-model"
    assert "local" in decision.reason


def test_local_first_falls_back_for_hard_tasks(store, registry):
    decision = Router(store, registry).route(
        req("Design a distributed architecture with trade-offs for a payments system"),
        strategy_override="local_first")
    assert decision.chosen_model != "local-model"
    assert "no sufficient local model" in decision.reason or "local" not in decision.reason


def test_balanced_prefers_reasonable_mix(store, registry):
    decision = Router(store, registry).route(req("Explain caching"), strategy_override="balanced")
    assert decision.chosen_model in {"budget-model", "fast-model", "local-model", "premium-model"}
    assert decision.candidates
    assert all("score" in c for c in decision.candidates)


def test_context_window_excludes_small_models(store, registry):
    huge = "word " * 12000  # ~12000 tokens
    decision = Router(store, registry).route(req(huge))
    assert decision.chosen_model in {"premium-model"} or decision.chosen_model is None
    excluded = [c for c in decision.candidates if c.get("reason", "").startswith("context window")]
    assert excluded


def test_vision_requirement_filters_models(store, registry):
    request = ChatCompletionRequest(messages=[{"role": "user", "content": [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "x"}}]}])
    decision = Router(store, registry).route(request)
    # none of the mock models support vision -> no candidate
    assert decision.chosen_model is None
    assert any("vision" in c.get("reason", "") for c in decision.candidates)


def test_rule_forces_model(store, registry):
    registry.add_rule(RoutingRule(name="force local for simple", priority=1,
                                  match_category="simple_question", force_model="local-model"))
    decision = Router(store, registry).route(req("What is TCP?"))
    assert decision.chosen_model == "local-model"
    assert "force local for simple" in decision.applied_rules


def test_rule_forces_strategy(store, registry):
    registry.add_rule(RoutingRule(name="cheap research", priority=1,
                                  match_category="research", strategy="cost"))
    decision = Router(store, registry).route(req("Compare vector databases and evaluate options"))
    assert decision.strategy == "cost"
    assert decision.chosen_model in {"budget-model", "local-model"}


def test_high_complexity_excludes_weak_models(store, registry):
    text = "```python\n" + "\n".join(f"def f{i}(): pass" for i in range(80)) + "\n```\n" \
           "Refactor and add comprehensive tests and documentation."
    decision = Router(store, registry).route(req(text))
    assert decision.chosen_model in {"premium-model", "budget-model"}
    assert decision.chosen_model != "local-model"


def test_unknown_strategy_falls_back_to_balanced(store, registry):
    decision = Router(store, registry).route(req("hello"), strategy_override="nonsense")
    assert decision.strategy == "balanced"


def test_per_request_budget_rejects_expensive_models(store, registry):
    decision = Router(store, registry).route(
        req("Design a complex distributed architecture with trade-offs", budget_usd=0.000001),
        strategy_override="quality")
    assert decision.chosen_model in {None, "local-model", "budget-model"}


def test_decision_is_transparent(store, registry):
    decision = Router(store, registry).route(req("Write a Python function"))
    payload = decision.model_dump()
    assert payload["category"]
    assert payload["reason"]
    assert payload["classification"]["signals"]
    assert payload["candidates"]
