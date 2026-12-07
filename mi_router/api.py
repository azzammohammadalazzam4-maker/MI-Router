"""FastAPI application: OpenAI-compatible gateway + control API + dashboard."""

from __future__ import annotations

import json
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from . import __version__
from .config import Settings
from .db import RouterStore
from .gateway import BudgetExceeded, Gateway, RoutingFailed
from .models import (
    Budget,
    ChatCompletionRequest,
    ProviderConfig,
    RoutingRule,
    iso,
    utcnow,
)
from .registry import Registry, mask_secret, resolve_api_key, save_secret
from .router import Router

DASHBOARD = Path(__file__).parent / "dashboard" / "index.html"


def create_app(settings: Settings | None = None,
               client: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = RouterStore(settings.db_path)
        registry = Registry(store, settings)
        registry.seed_defaults()
        gateway = Gateway(store, settings, registry, client=client)
        state.update({"store": store, "registry": registry, "gateway": gateway})
        yield
        await gateway.aclose()
        store.close()

    app = FastAPI(title="MI-Router", version=__version__,
                  description="Intelligent model routing infrastructure.", lifespan=lifespan)
    if settings.allow_origin:
        app.add_middleware(CORSMiddleware, allow_origins=[settings.allow_origin],
                           allow_methods=["*"], allow_headers=["*"])

    def boot() -> tuple[RouterStore, Registry, Gateway]:
        if "store" not in state:
            store = RouterStore(settings.db_path)
            registry = Registry(store, settings)
            registry.seed_defaults()
            state.update({"store": store, "registry": registry,
                          "gateway": Gateway(store, settings, registry, client=client)})
        return state["store"], state["registry"], state["gateway"]

    def auth(authorization: Optional[str] = Header(default=None),
             x_api_key: Optional[str] = Header(default=None)) -> None:
        if not settings.api_key:
            return
        provided = x_api_key or ""
        if authorization and authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()
        if not provided or not secrets.compare_digest(provided, settings.api_key):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    guarded = [Depends(auth)]

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        store, registry, _ = boot()
        return {
            "status": "ok", "version": __version__, "database": str(store.path),
            "providers": len(registry.providers(enabled_only=False)),
            "models": len(registry.models(enabled_only=False)),
            "auth_required": bool(settings.api_key),
        }

    # ------------------------------------------------------------- OpenAI surface
    @app.get("/v1/models")
    def openai_models() -> dict[str, Any]:
        store, registry, _ = boot()
        data = [{"id": "mi-auto", "object": "model", "created": 0, "owned_by": "mi-router",
                 "description": "Automatic routing across all configured models"}]
        for row in registry.list_models_raw():
            if row["enabled"]:
                data.append({"id": row["name"], "object": "model", "created": 0,
                             "owned_by": row["provider"]})
        return {"object": "list", "data": data}

    @app.get("/v1/models/{model_id}")
    def openai_model(model_id: str) -> dict[str, Any]:
        _, registry, _ = boot()
        if model_id == "mi-auto":
            return {"id": "mi-auto", "object": "model", "owned_by": "mi-router"}
        model = registry.get_model(model_id)
        if model is None:
            raise HTTPException(status_code=404, detail="model not found")
        return {"id": model.name, "object": "model", "owned_by": model.provider_id}

    @app.post("/v1/chat/completions", dependencies=guarded)
    async def chat_completions(payload: ChatCompletionRequest):
        _, _, gateway = boot()
        try:
            if payload.stream:
                async def event_stream():
                    async for chunk in gateway.stream(payload):
                        yield chunk
                return StreamingResponse(event_stream(), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache",
                                                  "X-Accel-Buffering": "no"})
            response = await gateway.complete(payload)
            return JSONResponse(response.model_dump(exclude_none=True))
        except BudgetExceeded as exc:
            raise HTTPException(status_code=402, detail={
                "error": "budget_exceeded", "message": str(exc), "budget": exc.budget})
        except RoutingFailed as exc:
            raise HTTPException(status_code=exc.status_code, detail={
                "error": "routing_failed", "message": str(exc),
                "attempts": exc.attempts, "decision": exc.decision})

    # ------------------------------------------------------------- control API
    @app.get("/api/stats", dependencies=guarded)
    def stats() -> dict[str, Any]:
        store, _, _ = boot()
        row = store.one(
            "SELECT COUNT(*) AS total,"
            " SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END) AS ok,"
            " SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) AS errors,"
            " AVG(CASE WHEN status='ok' THEN latency_ms END) AS avg_latency,"
            " COALESCE(SUM(CASE WHEN status='ok' THEN cost_estimated ELSE 0 END),0) AS est,"
            " COALESCE(SUM(CASE WHEN status='ok' THEN COALESCE(cost_reported, cost_estimated) ELSE 0 END),0) AS actual,"
            " SUM(fallback_used) AS fallbacks"
            " FROM requests")
        total = int(row["total"] or 0)
        ok = int(row["ok"] or 0)
        by_model = [
            {"model": r["selected_model"], "provider": r["provider"], "count": r["c"],
             "cost": round(r["cost"], 6), "avg_latency": round(r["lat"] or 0, 1)}
            for r in store.query(
                "SELECT selected_model, provider, COUNT(*) AS c, SUM(cost_estimated) AS cost,"
                " AVG(latency_ms) AS lat FROM requests WHERE status='ok'"
                " GROUP BY selected_model, provider ORDER BY c DESC")
        ]
        by_category = [
            {"category": r["category"], "count": r["c"]}
            for r in store.query(
                "SELECT category, COUNT(*) AS c FROM requests GROUP BY category ORDER BY c DESC")
        ]
        by_strategy = [
            {"strategy": r["strategy"], "count": r["c"]}
            for r in store.query(
                "SELECT strategy, COUNT(*) AS c FROM requests GROUP BY strategy")
        ]
        local_requests = 0
        providers = {p.name: p for p in boot()[1].providers(enabled_only=False)}
        models_local = {m.name: m.capability.local for m in boot()[1].models(enabled_only=False)}
        for entry in by_model:
            if models_local.get(entry["model"]):
                local_requests += entry["count"]
        return {
            "requests": total,
            "successful": ok,
            "errors": int(row["errors"] or 0),
            "success_rate": round(ok / total, 4) if total else None,
            "avg_latency_ms": round(float(row["avg_latency"] or 0), 2),
            "estimated_spend_usd": round(float(row["est"] or 0), 6),
            "reported_spend_usd": round(float(row["actual"] or 0), 6),
            "fallback_requests": int(row["fallbacks"] or 0),
            "local_requests": local_requests,
            "cloud_requests": ok - local_requests,
            "by_model": by_model,
            "by_category": by_category,
            "by_strategy": by_strategy,
            "providers_configured": len([p for p in providers.values() if p.api_key_set]),
        }

    @app.get("/api/requests", dependencies=guarded)
    def list_requests(limit: int = Query(default=50, ge=1, le=500),
                      project: Optional[str] = None,
                      status: Optional[str] = None,
                      model: Optional[str] = None) -> list[dict[str, Any]]:
        store, _, _ = boot()
        sql = "SELECT * FROM requests WHERE 1=1"
        params: list[Any] = []
        for column, value in (("project", project), ("status", status), ("selected_model", model)):
            if value:
                sql += f" AND {column} = ?"
                params.append(value)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        return [
            {
                "id": r["id"], "request_id": r["request_id"], "project": r["project"],
                "category": r["category"], "complexity": r["complexity"],
                "strategy": r["strategy"], "requested_model": r["requested_model"],
                "selected_model": r["selected_model"], "provider": r["provider"],
                "reason": r["routing_reason"], "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "cost_estimated": r["cost_estimated"], "cost_reported": r["cost_reported"],
                "latency_ms": r["latency_ms"], "status": r["status"], "error": r["error"],
                "stream": bool(r["stream"]), "attempts": r["attempts"],
                "fallback_used": bool(r["fallback_used"]),
                "decision": json.loads(r["decision"] or "{}"), "created_at": r["created_at"],
            }
            for r in store.query(sql, params)
        ]

    @app.get("/api/requests/{request_id}", dependencies=guarded)
    def get_request(request_id: str) -> dict[str, Any]:
        store, _, _ = boot()
        row = store.one("SELECT * FROM requests WHERE id = ? OR request_id = ?",
                        (request_id, request_id))
        if row is None:
            raise HTTPException(status_code=404, detail="request not found")
        attempts = store.query("SELECT * FROM attempts WHERE request_pk = ? ORDER BY attempt_number",
                               (row["id"],))
        feedback = store.query("SELECT * FROM feedback WHERE request_pk = ?", (row["id"],))
        return {
            "request": {k: row[k] for k in row.keys()},
            "decision": json.loads(row["decision"] or "{}"),
            "attempts": [dict(a) for a in attempts],
            "feedback": [dict(f) for f in feedback],
        }

    @app.post("/api/feedback", dependencies=guarded)
    def feedback(payload: dict[str, Any]) -> dict[str, Any]:
        _, _, gateway = boot()
        try:
            return gateway.record_feedback(
                str(payload.get("request_id", "")),
                str(payload.get("rating", "good")),
                payload.get("success"),
                str(payload.get("comment", "")),
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="request not found")

    @app.get("/api/models", dependencies=guarded)
    def models() -> list[dict[str, Any]]:
        _, registry, _ = boot()
        return registry.list_models_raw()

    @app.patch("/api/models/{name}", dependencies=guarded)
    def update_model(name: str, payload: dict[str, Any]) -> dict[str, Any]:
        _, registry, _ = boot()
        try:
            registry.update_model(name, **payload)
        except KeyError:
            raise HTTPException(status_code=404, detail="model not found")
        return {"updated": name}

    @app.get("/api/providers", dependencies=guarded)
    def providers() -> list[dict[str, Any]]:
        _, registry, _ = boot()
        out = []
        for p in registry.providers(enabled_only=False):
            key = resolve_api_key(settings, p.name, p.api_key_env)
            out.append({
                "id": p.id, "name": p.name, "kind": p.kind, "base_url": p.base_url,
                "enabled": p.enabled, "api_key_env": p.api_key_env,
                "api_key_set": key is not None, "api_key_hint": mask_secret(key),
                "models": [m.name for m in registry.models(enabled_only=False)
                           if m.provider_id == p.id],
            })
        return out

    @app.post("/api/providers", status_code=201, dependencies=guarded)
    def add_provider(payload: dict[str, Any]) -> dict[str, Any]:
        _, registry, _ = boot()
        try:
            config = ProviderConfig(
                name=payload["name"], kind=payload.get("kind", "openai_compatible"),
                base_url=payload["base_url"], api_key_env=payload.get("api_key_env"),
                timeout=payload.get("timeout"),
            )
            created = registry.add_provider(config, api_key=payload.get("api_key"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"id": created.id, "name": created.name, "kind": created.kind,
                "api_key_set": created.api_key_set}

    @app.post("/api/providers/{provider_id}/key", dependencies=guarded)
    def set_provider_key(provider_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        _, registry, _ = boot()
        provider = registry.get_provider(provider_id)
        if provider is None:
            raise HTTPException(status_code=404, detail="provider not found")
        key = str(payload.get("api_key", ""))
        if len(key) < 8:
            raise HTTPException(status_code=400, detail="api key looks too short")
        save_secret(settings, provider.name, key)
        return {"provider": provider.name, "api_key_set": True, "hint": mask_secret(key)}

    @app.post("/api/providers/{provider_id}/discover", dependencies=guarded)
    async def discover_models(provider_id: str) -> dict[str, Any]:
        _, registry, gateway = boot()
        provider = registry.get_provider(provider_id)
        if provider is None:
            raise HTTPException(status_code=404, detail="provider not found")
        try:
            adapter = gateway._adapter(provider.name)
            found = await adapter.list_models()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"discovery failed: {exc}")
        return {"provider": provider.name, "models": found}

    @app.post("/api/routing/explain", dependencies=guarded)
    def explain(payload: ChatCompletionRequest) -> dict[str, Any]:
        _, registry, _ = boot()
        router = Router(boot()[0], registry)
        return router.explain(payload)

    @app.post("/api/routing/test", dependencies=guarded)
    async def routing_test(payload: ChatCompletionRequest) -> dict[str, Any]:
        _, registry, gateway = boot()
        router = Router(boot()[0], registry)
        from .classifier import classify
        from .cost import estimate_cost

        cls = classify(payload)
        decision = router.route(payload, cls)
        if not decision.chosen_model:
            return {"classification": cls.to_dict(), "decision": decision.model_dump(),
                    "provider_call": None}
        model = registry.get_model(decision.chosen_model)
        try:
            adapter = gateway._adapter(decision.provider or "")
            result = await adapter.complete(model.name, payload, model.capability.max_output)
            cost = estimate_cost(model.pricing, result.prompt_tokens or cls.prompt_tokens,
                                 result.completion_tokens or 60)
            return {"classification": cls.to_dict(), "decision": decision.model_dump(),
                    "provider_call": {"model": model.name, "text": result.text[:500],
                                      "prompt_tokens": result.prompt_tokens,
                                      "completion_tokens": result.completion_tokens,
                                      "cost": cost}}
        except Exception as exc:
            return {"classification": cls.to_dict(), "decision": decision.model_dump(),
                    "provider_call": {"error": str(exc)}}

    @app.get("/api/rules", dependencies=guarded)
    def list_rules() -> list[dict[str, Any]]:
        _, registry, _ = boot()
        return registry.rules()

    @app.post("/api/rules", status_code=201, dependencies=guarded)
    def add_rule(payload: dict[str, Any]) -> dict[str, Any]:
        _, registry, _ = boot()
        rule = RoutingRule(**payload)
        return {"id": registry.add_rule(rule)}

    @app.delete("/api/rules/{rule_id}", dependencies=guarded)
    def delete_rule(rule_id: str) -> dict[str, Any]:
        _, registry, _ = boot()
        return {"deleted": registry.delete_rule(rule_id)}

    @app.get("/api/budgets", dependencies=guarded)
    def budgets() -> list[dict[str, Any]]:
        store, registry, _ = boot()
        out = []
        for row in store.query("SELECT * FROM budgets ORDER BY project"):
            info = registry.budget(row["project"])
            if info:
                out.append(info)
        return out

    @app.post("/api/budgets", dependencies=guarded)
    def set_budget(payload: Budget) -> dict[str, Any]:
        _, registry, _ = boot()
        registry.set_budget(payload)
        return registry.budget(payload.project) or {}

    @app.get("/api/analytics/performance", dependencies=guarded)
    def performance() -> list[dict[str, Any]]:
        _, registry, _ = boot()
        out = []
        for row in registry.list_models_raw():
            stats = registry.store.latency_stats(row["name"], limit=100)
            success = registry.store.success_stats(row["name"])
            feedback = registry.store.feedback_stats(row["name"])
            out.append({
                "model": row["name"], "provider": row["provider"],
                "samples": success["total"], "success_rate": success["rate"],
                "avg_latency_ms": round(stats["avg_ms"], 1) if stats["avg_ms"] else None,
                "prior_latency_ms": row["latency_prior_ms"],
                "feedback_count": feedback["count"], "feedback_score": feedback["score"],
                "pricing": row["pricing"], "local": row["capability"].get("local", False),
            })
        return out

    @app.get("/api/analytics/cost", dependencies=guarded)
    def cost_analytics(days: int = Query(default=30, ge=1, le=365)) -> dict[str, Any]:
        store, _, _ = boot()
        since = (utcnow() - timedelta(days=days)).isoformat(timespec="microseconds")
        rows = store.query(
            "SELECT selected_model AS model, provider, COUNT(*) AS requests,"
            " SUM(prompt_tokens) AS prompt_tokens, SUM(completion_tokens) AS completion_tokens,"
            " SUM(cost_estimated) AS estimated, SUM(COALESCE(cost_reported, 0)) AS reported"
            " FROM requests WHERE status='ok' AND created_at >= ?"
            " GROUP BY selected_model, provider ORDER BY estimated DESC", (since,))
        daily = store.query(
            "SELECT substr(created_at,1,10) AS day, SUM(cost_estimated) AS estimated,"
            " COUNT(*) AS requests FROM requests WHERE status='ok' AND created_at >= ?"
            " GROUP BY day ORDER BY day", (since,))
        return {
            "window_days": days,
            "by_model": [
                {"model": r["model"], "provider": r["provider"], "requests": r["requests"],
                 "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                 "estimated_usd": round(float(r["estimated"] or 0), 6),
                 "reported_usd": round(float(r["reported"] or 0), 6)}
                for r in rows
            ],
            "daily": [
                {"day": r["day"], "estimated_usd": round(float(r["estimated"] or 0), 6),
                 "requests": r["requests"]}
                for r in daily
            ],
            "totals": {
                "estimated_usd": round(sum(float(r["estimated"] or 0) for r in rows), 6),
                "reported_usd": round(sum(float(r["reported"] or 0) for r in rows), 6),
            },
        }

    @app.get("/api/settings", dependencies=guarded)
    def settings_view() -> dict[str, Any]:
        return {
            "version": __version__, "database": str(settings.db_path),
            "host": settings.host, "port": settings.port,
            "request_timeout": settings.request_timeout,
            "max_attempts": settings.max_attempts,
            "breaker_threshold": settings.breaker_threshold,
            "breaker_cooldown": settings.breaker_cooldown,
            "auth_required": bool(settings.api_key),
            "secrets_file": str(settings.secrets_path),
            "loopback_only": settings.host in {"127.0.0.1", "localhost"},
        }

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        if not DASHBOARD.exists():
            raise HTTPException(status_code=500, detail="dashboard not installed")
        return FileResponse(DASHBOARD, media_type="text/html")

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    return app


app = create_app()


def main() -> None:  # pragma: no cover
    import uvicorn

    settings = Settings.from_env()
    uvicorn.run("mi_router.api:app", host=settings.host, port=settings.port)
