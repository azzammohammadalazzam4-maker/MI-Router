"""Gateway: route, execute against real providers, fall back safely, record everything."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Awaitable, Callable

import httpx

from .classifier import TaskClassification, classify
from .config import Settings
from .cost import estimate_cost, estimate_tokens
from .db import RouterStore
from .models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    AssistantMessage,
    Usage,
    iso,
    utcnow,
)
from .providers import ProviderAdapter, ProviderError, build_adapter
from .registry import Registry, resolve_api_key
from .router import Router, Candidate


class RoutingFailed(Exception):
    def __init__(self, message: str, attempts: list[dict[str, Any]] | None = None,
                 decision: dict[str, Any] | None = None, status_code: int = 502) -> None:
        super().__init__(message)
        self.attempts = attempts or []
        self.decision = decision or {}
        self.status_code = status_code


class BudgetExceeded(RoutingFailed):
    def __init__(self, message: str, budget: dict[str, Any]) -> None:
        super().__init__(message, status_code=402)
        self.budget = budget


class Gateway:
    """Executes real provider requests with safe, observable fallback."""

    def __init__(
        self,
        store: RouterStore,
        settings: Settings,
        registry: Registry | None = None,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.store = store
        self.settings = settings
        self.registry = registry or Registry(store, settings)
        self.router = Router(store, self.registry)
        self._client = client
        self._owned_client = client is None
        self._sleep = sleep
        self._adapters: dict[str, ProviderAdapter] = {}
        self._pending_attempts: list[dict[str, Any]] = []

    async def aclose(self) -> None:
        for adapter in self._adapters.values():
            await adapter.aclose()
        self._adapters.clear()
        if self._owned_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    # ------------------------------------------------------------------
    async def complete(
        self,
        request: ChatCompletionRequest,
        project: str | None = None,
        strategy: str | None = None,
        classification: TaskClassification | None = None,
    ) -> ChatCompletionResponse:
        cls = classification or classify(request)
        project_name = project or request.routing_options().get("project") or ""
        self._check_budget(project_name)
        self._pending_attempts = []
        decision = None

        if self._is_direct(request.model):
            decision_model, provider_name, chain = self._direct_target(request.model)
        else:
            decision = self.router.route(request, cls, strategy_override=strategy,
                                         project=project_name or None)
            if not decision.chosen_model:
                raise RoutingFailed(
                    decision.reason or "no eligible model", decision=decision.model_dump())
            decision_model, provider_name = decision.chosen_model, decision.provider or ""
            chain = [decision_model] + [item.split("@")[0] for item in decision.fallback_chain]

        attempts: list[dict[str, Any]] = []
        last_error: Exception | None = None
        started = time.perf_counter()
        blocked_providers: set[str] = set()

        for model_name in chain[: max(1, self.settings.max_attempts)]:
            if self._breaker_open(model_name):
                attempts.append({"model": model_name, "status": "skipped",
                                 "error": "circuit breaker open"})
                continue
            model = self.registry.get_model(model_name)
            if model is None or not model.enabled:
                attempts.append({"model": model_name, "status": "skipped",
                                 "error": "model not registered or disabled"})
                continue
            provider_name = self._provider_name(model.provider_id)
            if provider_name in blocked_providers:
                attempts.append({"model": model_name, "status": "skipped",
                                 "error": "provider credentials rejected earlier in this request"})
                continue
            try:
                adapter = self._adapter(provider_name)
            except (KeyError, ValueError) as exc:
                attempts.append({"model": model_name, "status": "skipped", "error": str(exc)})
                continue
            attempt_started = time.perf_counter()
            try:
                result = await adapter.complete(model.name, request, model.capability.max_output)
            except ProviderError as exc:
                self._record_breaker_failure(model.name)
                attempts.append({
                    "model": model.name, "provider": provider_name, "status": "error",
                    "error": str(exc), "kind": exc.kind,
                    "latency_ms": round((time.perf_counter() - attempt_started) * 1000, 2),
                })
                last_error = exc
                self._record_attempt(request, model.name, provider_name, len(attempts),
                                     "error", str(exc), attempt_started)
                if exc.kind == "auth":
                    # Wrong credentials are provider-wide: stop trying this provider, but keep
                    # the other configured providers in the fallback chain.
                    blocked_providers.add(provider_name)
                continue
            except Exception as exc:  # defensive: adapters normalise, but never leak a crash
                self._record_breaker_failure(model.name)
                attempts.append({"model": model.name, "provider": provider_name,
                                 "status": "error", "error": f"{type(exc).__name__}: {exc}",
                                 "latency_ms": round((time.perf_counter() - attempt_started) * 1000, 2)})
                last_error = exc
                self._record_attempt(request, model.name, provider_name, len(attempts),
                                     "error", str(exc), attempt_started)
                continue

            latency_ms = round((time.perf_counter() - attempt_started) * 1000, 2)
            self._record_breaker_success(model.name)
            prompt_tokens = result.prompt_tokens or cls.prompt_tokens
            completion_tokens = result.completion_tokens or estimate_tokens(result.text)
            cost_est = estimate_cost(model.pricing, prompt_tokens, completion_tokens)
            cost_reported = result.provider_reported_cost
            fallback_used = len(attempts) > 0
            decision_payload = {
                "requested_model": request.model,
                "category": cls.category,
                "complexity": cls.complexity,
                "strategy": strategy or request.routing_options().get("strategy") or "balanced",
                "selected_model": model.name,
                "provider": provider_name,
                "reason": (decision.reason if decision else
                           self._attempt_reason(model.name, attempts)),
                "attempts": attempts,
                "classification": cls.to_dict(),
            }
            if decision is not None:
                decision_payload["routing"] = decision.model_dump()
            self._record_request(
                request, project_name, cls, model.name, provider_name, decision_payload,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                prompt_tokens_est=cls.prompt_tokens,
                cost_est=cost_est, cost_reported=cost_reported,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                status="ok", attempts=len(attempts) + 1, fallback_used=fallback_used,
            )
            return self._response(result, model.name, decision_payload)

        # all attempts failed
        total_latency = round((time.perf_counter() - started) * 1000, 2)
        error_text = str(last_error) if last_error else "all candidates unavailable"
        self._record_request(
            request, project_name, cls, decision_model, provider_name,
            {"requested_model": request.model, "attempts": attempts,
             "classification": cls.to_dict(), "error": error_text},
            prompt_tokens=0, completion_tokens=0, prompt_tokens_est=cls.prompt_tokens,
            cost_est=0.0, cost_reported=None, latency_ms=total_latency,
            status="error", attempts=max(1, len(attempts)), fallback_used=len(attempts) > 1,
            error=error_text,
        )
        raise RoutingFailed(
            f"all routing attempts failed: {error_text}", attempts=attempts,
            status_code=502,
        )

    # ------------------------------------------------------------------
    async def stream(
        self,
        request: ChatCompletionRequest,
        project: str | None = None,
        strategy: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield OpenAI-compatible SSE lines, executing real provider streaming."""
        cls = classify(request)
        project_name = project or request.routing_options().get("project") or ""
        self._check_budget(project_name)
        decision = self.router.route(request, cls, strategy_override=strategy,
                                     project=project_name or None)
        chain = ([decision.chosen_model] if decision.chosen_model else []) + [
            item.split("@")[0] for item in decision.fallback_chain
        ]
        request_pk = str(uuid.uuid4())
        self._pending_attempts = []
        stream_request = request.model_copy(update={"stream": True})
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        accumulated: list[str] = []
        started = time.perf_counter()
        attempts: list[dict[str, Any]] = []
        selected = ""
        provider_name = ""
        emitted = False

        yield self._sse({
            "id": completion_id, "object": "chat.completion.chunk", "created": created,
            "model": decision.chosen_model or request.model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            "mi_router": {"routing": decision.model_dump()},
        })

        for model_name in chain[: max(1, self.settings.max_attempts)]:
            if self._breaker_open(model_name):
                continue
            model = self.registry.get_model(model_name)
            if model is None:
                continue
            provider_name = self._provider_name(model.provider_id)
            try:
                adapter = self._adapter(provider_name)
            except (KeyError, ValueError):
                continue
            try:
                async for delta in adapter.stream(model.name, request, model.capability.max_output):
                    emitted = True
                    accumulated.append(delta)
                    yield self._sse({
                        "id": completion_id, "object": "chat.completion.chunk",
                        "created": created, "model": model.name,
                        "choices": [{"index": 0, "delta": {"content": delta},
                                     "finish_reason": None}],
                    })
                selected = model.name
                self._record_breaker_success(model.name)
                break
            except ProviderError as exc:
                self._record_breaker_failure(model.name)
                attempts.append({"model": model.name, "provider": provider_name,
                                 "status": "error", "error": str(exc), "kind": exc.kind})
                self._record_attempt(request, model.name, provider_name, len(attempts) + 1,
                                     "error", str(exc), started)
                if emitted:
                    # partial output already reached the client: do not switch models mid-stream
                    yield self._sse({"error": {"message": str(exc), "type": "provider_error"}})
                    yield "data: [DONE]\n\n"
                    self._record_request(
                        stream_request, project_name, cls, model.name, provider_name,
                        {"attempts": attempts, "stream": True}, prompt_tokens=cls.prompt_tokens,
                        completion_tokens=estimate_tokens("".join(accumulated)),
                        prompt_tokens_est=cls.prompt_tokens, cost_est=0.0, cost_reported=None,
                        latency_ms=round((time.perf_counter() - started) * 1000, 2),
                        status="error", attempts=len(attempts), fallback_used=False,
                        error=str(exc),
                    )
                    return
                continue
            except Exception as exc:
                self._record_breaker_failure(model.name)
                attempts.append({"model": model.name, "provider": provider_name,
                                 "status": "error", "error": str(exc)})
                continue

        if not selected:
            error_text = attempts[-1]["error"] if attempts else "no eligible model"
            self._record_request(
                stream_request, project_name, cls, decision.chosen_model or request.model,
                provider_name or "", {"attempts": attempts, "stream": True},
                prompt_tokens=cls.prompt_tokens, completion_tokens=0,
                prompt_tokens_est=cls.prompt_tokens, cost_est=0.0, cost_reported=None,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                status="error", attempts=max(1, len(attempts)), fallback_used=False,
                error=error_text,
            )
            yield self._sse({"error": {"message": error_text, "type": "routing_failed"}})
            yield "data: [DONE]\n\n"
            return

        model = self.registry.get_model(selected)
        text = "".join(accumulated)
        completion_tokens = estimate_tokens(text)
        cost_est = estimate_cost(model.pricing, cls.prompt_tokens, completion_tokens) if model else 0.0
        yield self._sse({
            "id": completion_id, "object": "chat.completion.chunk", "created": created,
            "model": selected,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "mi_router": {
                "selected_model": selected,
                "provider": provider_name,
                "category": cls.category,
                "strategy": decision.strategy,
                "reason": decision.reason,
                "estimated_cost_usd": round(cost_est, 8),
                "usage_estimated": True,
                "attempts": attempts,
            },
        })
        yield "data: [DONE]\n\n"
        self._record_request(
            stream_request, project_name, cls, selected, provider_name,
            {"stream": True, "attempts": attempts, "reason": decision.reason},
            prompt_tokens=cls.prompt_tokens, completion_tokens=completion_tokens,
            prompt_tokens_est=cls.prompt_tokens, cost_est=cost_est, cost_reported=None,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            status="ok", attempts=len(attempts) + 1, fallback_used=bool(attempts),
        )

    # ------------------------------------------------------------------
    def _adapter(self, provider_name: str) -> ProviderAdapter:
        if provider_name in self._adapters:
            return self._adapters[provider_name]
        provider = self.registry.provider_by_name(provider_name)
        if provider is None:
            raise KeyError(f"unknown provider {provider_name}")
        api_key = resolve_api_key(self.settings, provider.name, provider.api_key_env)
        adapter = build_adapter(provider, api_key=api_key, client=self._client,
                                timeout=self.settings.request_timeout)
        self._adapters[provider_name] = adapter
        return adapter

    def _provider_name(self, provider_id: str) -> str:
        for provider in self.registry.providers(enabled_only=False):
            if provider.id == provider_id:
                return provider.name
        return ""

    def _is_direct(self, model: str) -> bool:
        return model not in {"mi-auto", "auto", ""} and self.registry.get_model(model) is not None

    def _direct_target(self, model_name: str) -> tuple[str, str, list[str]]:
        model = self.registry.get_model(model_name)
        assert model is not None
        return model.name, self._provider_name(model.provider_id), [model.name]

    def _attempt_reason(self, model_name: str, attempts: list[dict[str, Any]]) -> str:
        if not attempts:
            return "primary candidate selected by routing engine"
        previous = ", ".join(a["model"] for a in attempts)
        return f"primary candidate(s) failed ({previous}); fallback to {model_name}"

    # ------------------------------------------------------------------
    def _check_budget(self, project: str) -> None:
        if not project:
            return
        budget = self.registry.budget(project)
        if budget and budget["exceeded"]:
            raise BudgetExceeded(
                f"budget exhausted for project '{project}': spent ${budget['spent_usd']:.4f} "
                f"of ${budget['limit_usd']:.2f} per {budget['period']}", budget)

    def _breaker_open(self, model_name: str) -> bool:
        row = self.store.one("SELECT * FROM breakers WHERE model = ?", (model_name,))
        if row is None or not row["opened_at"]:
            return False
        try:
            opened = datetime.fromisoformat(row["opened_at"])
        except ValueError:
            return False
        if opened.tzinfo is None:
            opened = opened.replace(tzinfo=timezone.utc)
        return utcnow() - opened < timedelta(seconds=self.settings.breaker_cooldown)

    def _record_breaker_failure(self, model_name: str) -> None:
        now = iso()
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO breakers(model, failures, opened_at, updated_at) VALUES (?,1,?,?)"
                " ON CONFLICT(model) DO UPDATE SET failures = failures + 1, updated_at = excluded.updated_at",
                (model_name, now if self.settings.breaker_threshold <= 1 else None, now),
            )
            row = conn.execute("SELECT failures FROM breakers WHERE model = ?", (model_name,)).fetchone()
            if row and int(row["failures"]) >= self.settings.breaker_threshold:
                conn.execute("UPDATE breakers SET opened_at = ? WHERE model = ?", (now, model_name))

    def _record_breaker_success(self, model_name: str) -> None:
        self.store.execute(
            "INSERT INTO breakers(model, failures, opened_at, updated_at) VALUES (?,0,NULL,?)"
            " ON CONFLICT(model) DO UPDATE SET failures = 0, opened_at = NULL, updated_at = excluded.updated_at",
            (model_name, iso()),
        )

    def _record_attempt(self, request: ChatCompletionRequest, model: str, provider: str,
                        attempt_number: int, status: str, error: str, started: float) -> None:
        # attempt rows are linked by request id generated later; keep them in a side table keyed
        # by the completed request primary key through the request record payload. For failures
        # recorded mid-flight we store against a temporary request key.
        self._pending_attempts.append({
            "model": model, "provider": provider, "attempt_number": attempt_number,
            "status": status, "error": error[:500],
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        })

    # ------------------------------------------------------------------
    def _response(self, result, model_name: str, decision_payload: dict[str, Any]) -> ChatCompletionResponse:
        message = AssistantMessage(content=result.text or None)
        if result.tool_calls:
            message.tool_calls = [  # type: ignore[assignment]
                {
                    "id": tc.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                    "type": "function",
                    "function": tc.get("function", {}),
                }
                for tc in result.tool_calls
            ]
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=model_name,
            choices=[Choice(message=message, finish_reason=result.finish_reason)],
            usage=Usage(
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.prompt_tokens + result.completion_tokens,
            ),
            mi_router=decision_payload,
        )

    def _record_request(
        self,
        request: ChatCompletionRequest,
        project: str,
        cls: TaskClassification,
        model_name: str,
        provider: str,
        decision: dict[str, Any],
        *,
        prompt_tokens: int,
        completion_tokens: int,
        prompt_tokens_est: int,
        cost_est: float,
        cost_reported: float | None,
        latency_ms: float,
        status: str,
        attempts: int,
        fallback_used: bool,
        error: str = "",
    ) -> str:
        pk = str(uuid.uuid4())
        request_id = f"req_{uuid.uuid4().hex[:20]}"
        now = iso()
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO requests(id, request_id, project, category, complexity, strategy,"
                " requested_model, selected_model, provider, routing_reason, prompt_tokens_est,"
                " prompt_tokens, completion_tokens, cost_estimated, cost_reported, latency_ms,"
                " status, error, stream, attempts, fallback_used, decision, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    pk, request_id, project, cls.category, cls.complexity,
                    decision.get("strategy", "balanced"), request.model, model_name, provider,
                    decision.get("reason", ""), prompt_tokens_est, prompt_tokens,
                    completion_tokens, cost_est, cost_reported, latency_ms, status, error[:1000],
                    1 if request.stream else 0, attempts, 1 if fallback_used else 0,
                    json.dumps(decision, default=str), now,
                ),
            )
            for attempt in self._pending_attempts:
                conn.execute(
                    "INSERT INTO attempts(request_pk, model, provider, attempt_number, status,"
                    " error, latency_ms, created_at) VALUES (?,?,?,?,?,?,?,?)",
                    (pk, attempt["model"], attempt["provider"], attempt["attempt_number"],
                     attempt["status"], attempt["error"], attempt["latency_ms"], now),
                )
        self._pending_attempts = []
        if not self.store.kv_get("latest_request_pk"):
            self.store.kv_set("latest_request_pk", pk)
        return pk

    @staticmethod
    def _sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, default=str)}\n\n"

    # ------------------------------------------------------------------
    def record_feedback(self, request_id: str, rating: str, success: bool | None = None,
                        comment: str = "") -> dict[str, Any]:
        row = self.store.one(
            "SELECT * FROM requests WHERE id = ? OR request_id = ?", (request_id, request_id))
        if row is None:
            raise KeyError(request_id)
        self.store.execute(
            "INSERT INTO feedback(request_pk, model, provider, rating, success, comment, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (row["id"], row["selected_model"], row["provider"], rating,
             1 if success else 0 if success is False else None, comment[:1000], iso()),
        )
        return {"recorded": True, "model": row["selected_model"], "rating": rating}
