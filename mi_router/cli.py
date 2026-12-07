"""CLI for MI-Router."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import Settings
from .db import RouterStore
from .models import Budget, ProviderConfig, RoutingRule, iso
from .registry import Registry, save_secret
from .router import Router


def _store(args: argparse.Namespace) -> tuple[RouterStore, Registry, Settings]:
    settings = Settings.from_env()
    if getattr(args, "db", None):
        settings.db_path = Path(args.db)
        settings.home = Path(args.db).parent
        settings.secrets_path = settings.home / "secrets.json"
    store = RouterStore(settings.db_path)
    registry = Registry(store, settings)
    registry.seed_defaults()
    return store, registry, settings


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = Settings.from_env()
    if args.db:
        settings.db_path = Path(args.db)
    uvicorn.run("mi_router.api:app", host=args.host, port=args.port)
    return 0


def cmd_seed(args: argparse.Namespace) -> int:
    _, registry, _ = _store(args)
    _print(registry.seed_defaults())
    return 0


def cmd_providers(args: argparse.Namespace) -> int:
    _, registry, settings = _store(args)
    if args.action == "add":
        config = ProviderConfig(name=args.name, kind=args.kind, base_url=args.base_url,
                                api_key_env=args.api_key_env)
        created = registry.add_provider(config, api_key=args.api_key)
        _print({"id": created.id, "name": created.name, "api_key_set": created.api_key_set})
    elif args.action == "key":
        provider = registry.provider_by_name(args.name)
        if provider is None:
            _print({"error": f"unknown provider {args.name}"})
            return 1
        save_secret(settings, args.name, args.api_key)
        _print({"provider": args.name, "api_key_set": True})
    else:
        _print([p.model_dump() for p in registry.providers(enabled_only=False)])
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    _, registry, _ = _store(args)
    if args.action == "enable" or args.action == "disable":
        try:
            registry.update_model(args.name, enabled=args.action == "enable")
        except KeyError:
            _print({"error": f"unknown model {args.name}"})
            return 1
        _print({"model": args.name, "enabled": args.action == "enable"})
    else:
        _print(registry.list_models_raw())
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    store, registry, _ = _store(args)
    from .classifier import classify
    from .models import ChatCompletionRequest

    request = ChatCompletionRequest(model=args.model or "mi-auto",
                                    messages=[{"role": "user", "content": args.prompt}],
                                    strategy=args.strategy)
    router = Router(store, registry)
    _print({"classification": classify(request).to_dict(),
            "decision": router.route(request).model_dump()})
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    import httpx

    settings = Settings.from_env()
    base = args.base or f"http://{settings.host}:{settings.port}"
    headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
    body = {"model": args.model or "mi-auto",
            "messages": [{"role": "user", "content": args.prompt}],
            "strategy": args.strategy}
    try:
        resp = httpx.post(f"{base}/v1/chat/completions", json=body, headers=headers, timeout=300)
    except httpx.HTTPError as exc:
        _print({"error": f"cannot reach router at {base}: {exc}"})
        return 1
    if resp.status_code >= 400:
        _print({"status": resp.status_code, "error": resp.text[:1000]})
        return 1
    data = resp.json()
    _print({
        "model": data.get("model"),
        "content": data["choices"][0]["message"]["content"],
        "usage": data.get("usage"),
        "routing": {
            k: (data.get("mi_router") or {}).get(k)
            for k in ("selected_model", "provider", "category", "strategy", "reason", "attempts")
        },
    })
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    store, _, _ = _store(args)
    row = store.one(
        "SELECT COUNT(*) AS total, SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END) AS ok,"
        " COALESCE(SUM(cost_estimated),0) AS est, AVG(latency_ms) AS lat FROM requests")
    _print({
        "requests": row["total"], "successful": row["ok"] or 0,
        "estimated_spend_usd": round(float(row["est"] or 0), 6),
        "avg_latency_ms": round(float(row["lat"] or 0), 2),
        "models": [{"model": r["selected_model"], "count": r["c"]} for r in store.query(
            "SELECT selected_model, COUNT(*) AS c FROM requests GROUP BY selected_model")],
    })
    return 0


def cmd_requests(args: argparse.Namespace) -> int:
    store, _, _ = _store(args)
    rows = store.query(
        "SELECT request_id, selected_model, provider, category, strategy, cost_estimated,"
        " latency_ms, status, created_at FROM requests ORDER BY created_at DESC LIMIT ?",
        (args.limit,))
    _print([dict(r) for r in rows])
    return 0


def cmd_rule(args: argparse.Namespace) -> int:
    _, registry, _ = _store(args)
    if args.action == "add":
        rule = RoutingRule(
            name=args.name, priority=args.priority, match_category=args.category,
            match_keywords=args.keyword or [], force_model=args.force_model,
            force_provider=args.force_provider, strategy=args.strategy, note=args.note or "",
        )
        _print({"id": registry.add_rule(rule)})
    elif args.action == "delete":
        _print({"deleted": registry.delete_rule(args.name)})
    else:
        _print(registry.rules())
    return 0


def cmd_budget(args: argparse.Namespace) -> int:
    _, registry, _ = _store(args)
    if args.project and args.limit is not None:
        registry.set_budget(Budget(project=args.project, limit_usd=args.limit,
                                   period=args.period))
        _print(registry.budget(args.project) or {})
    elif args.project:
        _print(registry.budget(args.project) or {"error": "no budget configured"})
    else:
        store, _, _ = _store(args)
        projects = [r["project"] for r in store.query("SELECT project FROM budgets")]
        _print([registry.budget(p) for p in projects])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mi-router", description="Intelligent model router")
    parser.add_argument("--db", help="path to router.db")
    parser.add_argument("--version", action="version", version=f"mi-router {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run the gateway and dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("seed", help="insert the default catalog")
    p.set_defaults(func=cmd_seed)

    p = sub.add_parser("providers", help="list, add or configure providers")
    p.add_argument("action", choices=["list", "add", "key"], nargs="?", default="list")
    p.add_argument("name", nargs="?", default="")
    p.add_argument("--kind", default="openai_compatible")
    p.add_argument("--base-url", default="")
    p.add_argument("--api-key-env")
    p.add_argument("--api-key")
    p.set_defaults(func=cmd_providers)

    p = sub.add_parser("models", help="list or toggle models")
    p.add_argument("action", choices=["list", "enable", "disable"], nargs="?", default="list")
    p.add_argument("name", nargs="?", default="")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("explain", help="show the routing decision without calling a provider")
    p.add_argument("prompt")
    p.add_argument("--model", default="mi-auto")
    p.add_argument("--strategy")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("chat", help="send one routed request through a running gateway")
    p.add_argument("prompt")
    p.add_argument("--model", default="mi-auto")
    p.add_argument("--strategy", default=None)
    p.add_argument("--base")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("stats", help="aggregate usage statistics")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("requests", help="recent request records")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_requests)

    p = sub.add_parser("rule", help="manage routing rules")
    p.add_argument("action", choices=["list", "add", "delete"], nargs="?", default="list")
    p.add_argument("name", nargs="?", default="")
    p.add_argument("--priority", type=int, default=100)
    p.add_argument("--category")
    p.add_argument("--keyword", action="append")
    p.add_argument("--force-model")
    p.add_argument("--force-provider")
    p.add_argument("--strategy")
    p.add_argument("--note")
    p.set_defaults(func=cmd_rule)

    p = sub.add_parser("budget", help="set or show project budgets")
    p.add_argument("--project")
    p.add_argument("--limit", type=float)
    p.add_argument("--period", default="monthly", choices=["daily", "monthly"])
    p.set_defaults(func=cmd_budget)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
