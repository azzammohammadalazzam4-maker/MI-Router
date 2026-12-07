"""Routing engine: candidate feasibility, weighted scoring, strategies, rules.

No model is treated as universally best. Every score is derived from the configured
capability profile for the detected task category, the configured price, the prior or
measured latency, and (when enough observations exist) measured success/feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .classifier import TaskClassification, classify
from .cost import estimate_cost
from .db import RouterStore
from .models import ChatCompletionRequest, ModelSpec, Pricing, RoutingDecision, RoutingRule
from .registry import Registry

STRATEGIES = ("cost", "quality", "balanced", "speed", "local_first", "custom")


@dataclass
class Candidate:
    model: ModelSpec
    provider: str
    quality: float
    cost: float
    latency: float
    local: bool
    score: float = 0.0
    notes: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.name,
            "provider": self.provider,
            "quality": round(self.quality, 4),
            "estimated_cost": round(self.cost, 8),
            "estimated_latency_ms": round(self.latency, 1),
            "local": self.local,
            "score": round(self.score, 5),
            "notes": self.notes or [],
        }


class Router:
    def __init__(self, store: RouterStore, registry: Registry) -> None:
        self.store = store
        self.registry = registry

    # ------------------------------------------------------------------
    def route(
        self,
        request: ChatCompletionRequest,
        classification: TaskClassification | None = None,
        strategy_override: str | None = None,
        project: str | None = None,
        min_quality_override: float | None = None,
    ) -> RoutingDecision:
        cls = classification or classify(request)
        options = request.routing_options()
        strategy = (strategy_override or options.get("strategy") or "balanced").lower()
        if strategy not in STRATEGIES:
            strategy = "balanced"
        project_name = project or options.get("project") or ""
        min_quality = float(options.get("min_quality") or min_quality_override or 0.0)
        budget_usd = options.get("budget_usd")

        applied: list[str] = []
        forced_model: str | None = None
        forced_provider: str | None = None
        for rule in self._matching_rules(cls, options):
            applied.append(rule.get("name", "rule"))
            if rule.get("strategy"):
                strategy = rule["strategy"]
            if rule.get("force_model"):
                forced_model = rule["force_model"]
            if rule.get("force_provider"):
                forced_provider = rule["force_provider"]

        models = self.registry.models()
        candidates: list[Candidate] = []
        excluded: list[dict[str, Any]] = []
        for model in models:
            cand, reason = self._evaluate(model, request, cls, min_quality, budget_usd)
            if cand is None:
                excluded.append({"model": model.name, "reason": reason})
                continue
            candidates.append(cand)

        if not candidates:
            return RoutingDecision(
                category=cls.category, complexity=cls.complexity, strategy=strategy,
                chosen_model=None, provider=None,
                reason="no configured model satisfies the request constraints",
                candidates=[], classification=cls.to_dict(), applied_rules=applied,
                estimated_cost=0.0, fallback_chain=[],
            ).model_copy(update={"candidates": excluded})

        if forced_model or forced_provider:
            forced = [c for c in candidates
                      if (not forced_model or c.model.name == forced_model)
                      and (not forced_provider or c.provider == forced_provider)]
            if forced:
                candidates = forced
                applied.append("forced selection from rules")
            else:
                excluded.extend({
                    "model": forced_model or "*", "reason": "rule target unavailable or infeasible"})

        ordered = self._order(candidates, strategy, cls)
        chosen = ordered[0]
        reason = self._reason(chosen, strategy, cls, ordered)
        fallback = [f"{c.model.name}@{c.provider}" for c in ordered[1:4]]
        return RoutingDecision(
            category=cls.category,
            complexity=cls.complexity,
            strategy=strategy,
            chosen_model=chosen.model.name,
            provider=chosen.provider,
            reason=reason,
            candidates=[c.to_dict() for c in ordered] + excluded,
            classification=cls.to_dict(),
            applied_rules=applied,
            estimated_cost=round(chosen.cost, 8),
            fallback_chain=fallback,
        )

    # ------------------------------------------------------------------
    def _matching_rules(self, cls: TaskClassification,
                        options: dict[str, Any]) -> list[dict[str, Any]]:
        matched: list[dict[str, Any]] = []
        prompt = ""
        for rule in self.registry.rules():
            if rule.get("match_category") and rule["match_category"] != cls.category:
                continue
            keywords = [k.lower() for k in rule.get("match_keywords") or []]
            if keywords:
                prompt = prompt or " ".join(cls.signals).lower()
                if not any(k in prompt for k in keywords):
                    continue
            if rule.get("match_min_tokens") and cls.prompt_tokens < rule["match_min_tokens"]:
                continue
            if rule.get("match_max_tokens") and cls.prompt_tokens > rule["match_max_tokens"]:
                continue
            matched.append(rule)
        return matched

    def _evaluate(
        self, model: ModelSpec, request: ChatCompletionRequest,
        cls: TaskClassification, min_quality: float, budget_usd: float | None,
    ) -> tuple[Candidate | None, str]:
        cap = model.capability
        if not model.enabled:
            return None, "disabled"
        if cls.prompt_tokens + cls.expected_output_tokens > cap.context_window:
            return None, f"context window {cap.context_window} too small"
        if cls.needs_vision and not cap.supports_vision:
            return None, "vision not supported"
        if cls.needs_tools and not cap.supports_tools:
            return None, "tool calling not supported"

        quality = cap.for_category(cls.category)
        quality, notes = self._adjust_quality(model.name, quality)
        # de-prioritise models whose profile cannot handle the complexity at all
        if cls.complexity > 0.75 and quality < 0.5:
            return None, "insufficient quality for a high-complexity request"
        if quality < max(0.0, min_quality):
            return None, f"quality {quality:.2f} below minimum {min_quality:.2f}"

        cost = estimate_cost(model.pricing, cls.prompt_tokens, cls.expected_output_tokens)
        if budget_usd is not None and cost > float(budget_usd):
            return None, f"estimated cost {cost:.6f} exceeds request budget {budget_usd}"
        latency = self._latency(model)
        return Candidate(
            model=model, provider=self._provider_name(model), quality=quality,
            cost=cost, latency=latency, local=cap.local, notes=notes,
        ), "ok"

    def _provider_name(self, model: ModelSpec) -> str:
        for provider in self.registry.providers(enabled_only=False):
            if provider.id == model.provider_id:
                return provider.name
        return ""

    def _latency(self, model: ModelSpec) -> float:
        stats = self.store.latency_stats(model.name, limit=10)
        if stats["samples"] >= 3 and stats["avg_ms"]:
            return float(stats["avg_ms"])
        return float(model.latency_prior_ms)

    def _adjust_quality(self, model_name: str, base: float) -> tuple[float, list[str]]:
        notes: list[str] = []
        quality = base
        success = self.store.success_stats(model_name)
        if success["total"] >= 5 and success["rate"] is not None:
            delta = 0.08 * (success["rate"] - 0.5)
            quality += delta
            notes.append(f"success rate {success['rate']:.0%} over {success['total']} requests")
        feedback = self.store.feedback_stats(model_name)
        if feedback["count"] >= 3 and feedback["score"] is not None:
            quality += 0.10 * (feedback["score"] - 0.5)
            notes.append(f"feedback {feedback['score']:.0%} of {feedback['count']} ratings")
        return max(0.0, min(1.0, quality)), notes

    def _order(self, candidates: list[Candidate], strategy: str,
               cls: TaskClassification) -> list[Candidate]:
        if strategy == "quality":
            key = lambda c: (-c.quality, c.cost)  # noqa: E731
        elif strategy == "cost":
            key = lambda c: (c.cost, -c.quality)  # noqa: E731
        elif strategy == "speed":
            key = lambda c: (c.latency, -c.quality)  # noqa: E731
        elif strategy == "local_first":
            # A local model is only preferred when it is genuinely good enough for this
            # category; otherwise the strategy degrades to best quality among remote models.
            floor = max(0.55, cls.complexity - 0.1)
            key = lambda c: (0 if (c.local and c.quality >= floor) else 1, -c.quality, c.cost)  # noqa: E731
        else:  # balanced (also default for custom rules without a strategy)
            max_cost = max(c.cost for c in candidates) or 1.0
            max_latency = max(c.latency for c in candidates) or 1.0
            for c in candidates:
                cost_score = 1.0 - (c.cost / max_cost) if max_cost else 1.0
                latency_score = 1.0 - (c.latency / max_latency) if max_latency else 1.0
                c.score = round(0.5 * c.quality + 0.3 * cost_score + 0.2 * latency_score, 6)
            key = lambda c: (-c.score, -c.quality)  # noqa: E731
        ordered = sorted(candidates, key=key)
        for index, cand in enumerate(ordered):
            if cand.score == 0.0:
                cand.score = round(1.0 - index / max(1, len(ordered)), 6)
        return ordered

    def _reason(self, cand: Candidate, strategy: str, cls: TaskClassification,
                ordered: list[Candidate]) -> str:
        base = (f"{cls.category.replace('_', ' ')} (complexity {cls.complexity:.2f}, "
                f"~{cls.prompt_tokens} prompt tokens) routed to {cand.model.name} via "
                f"{cand.provider}: strategy '{strategy}', quality {cand.quality:.2f}, "
                f"estimated cost ${cand.cost:.6f}, expected latency ~{cand.latency:.0f} ms")
        if strategy == "cost":
            cheapest = min(c.quality for c in ordered)
            base += f"; cheapest candidate meeting the quality floor (min quality {cheapest:.2f})"
        elif strategy == "quality":
            base += "; highest capability profile for this category within budget"
        elif strategy == "speed":
            base += "; lowest expected latency among feasible models"
        elif strategy == "local_first":
            base += "; local model preferred because it meets the quality requirement" if cand.local \
                else "; no sufficient local model, fell back to remote"
        if cand.notes:
            base += "; learning: " + ", ".join(cand.notes)
        return base

    # ------------------------------------------------------------------
    def explain(self, request: ChatCompletionRequest) -> dict[str, Any]:
        cls = classify(request)
        decision = self.route(request, cls)
        return {"classification": cls.to_dict(), "decision": decision.model_dump()}
