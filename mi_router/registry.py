"""Provider/model registry, secrets handling and the seeded catalog."""

from __future__ import annotations

import json
import os
import stat
import uuid
from pathlib import Path
from typing import Any

from .db import RouterStore
from .models import (
    Budget,
    CapabilityProfile,
    ModelSpec,
    Pricing,
    ProviderConfig,
    RoutingRule,
    iso,
)
from .config import Settings

# Seeded defaults. Prices are USD per million tokens and are CDN-published list
# prices at the time of writing; they are editable and must be verified by the user.
# Quality profiles are opinionated priors per task category, not claims of universal
# superiority - they are replaced by measured behaviour when enough data exists.
SEED_PROVIDERS: list[dict[str, Any]] = [
    {"name": "openai", "kind": "openai", "base_url": "https://api.openai.com/v1",
     "api_key_env": "OPENAI_API_KEY"},
    {"name": "anthropic", "kind": "anthropic", "base_url": "https://api.anthropic.com",
     "api_key_env": "ANTHROPIC_API_KEY"},
    {"name": "gemini", "kind": "gemini", "base_url": "https://generativelanguage.googleapis.com",
     "api_key_env": "GEMINI_API_KEY"},
    {"name": "ollama", "kind": "ollama", "base_url": "http://127.0.0.1:11434",
     "api_key_env": None},
]

QUALITY = {
    "simple_question": 0.0,
    "summarization": 0.0,
    "translation": 0.0,
    "basic_coding": 0.0,
    "complex_coding": 0.0,
    "debugging": 0.0,
    "math_reasoning": 0.0,
    "research": 0.0,
    "architecture_design": 0.0,
    "multimodal": 0.0,
}


def _quality(**kwargs: float) -> dict[str, float]:
    profile = dict(QUALITY)
    profile.update(kwargs)
    return profile


SEED_MODELS: list[dict[str, Any]] = [
    {
        "provider": "openai", "name": "gpt-4o-mini", "display_name": "GPT-4o mini",
        "pricing": {"input_per_mtok": 0.15, "output_per_mtok": 0.60, "cached_input_per_mtok": 0.075},
        "capability": {
            "quality": _quality(simple_question=0.82, summarization=0.84, translation=0.8,
                                basic_coding=0.78, complex_coding=0.62, debugging=0.68,
                                math_reasoning=0.6, research=0.66, architecture_design=0.55,
                                multimodal=0.75),
            "context_window": 128000, "max_output": 16384, "supports_vision": True,
            "supports_tools": True, "local": False,
        },
        "latency_prior_ms": 900,
    },
    {
        "provider": "openai", "name": "gpt-4o", "display_name": "GPT-4o",
        "pricing": {"input_per_mtok": 2.50, "output_per_mtok": 10.00, "cached_input_per_mtok": 1.25},
        "capability": {
            "quality": _quality(simple_question=0.9, summarization=0.9, translation=0.9,
                                basic_coding=0.88, complex_coding=0.86, debugging=0.86,
                                math_reasoning=0.84, research=0.85, architecture_design=0.86,
                                multimodal=0.9),
            "context_window": 128000, "max_output": 16384, "supports_vision": True,
            "supports_tools": True, "local": False,
        },
        "latency_prior_ms": 1600,
    },
    {
        "provider": "anthropic", "name": "claude-3-5-haiku-latest", "display_name": "Claude 3.5 Haiku",
        "pricing": {"input_per_mtok": 0.80, "output_per_mtok": 4.00},
        "capability": {
            "quality": _quality(simple_question=0.85, summarization=0.85, translation=0.83,
                                basic_coding=0.8, complex_coding=0.65, debugging=0.7,
                                math_reasoning=0.62, research=0.68, architecture_design=0.6,
                                multimodal=0.7),
            "context_window": 200000, "max_output": 8192, "supports_vision": True,
            "supports_tools": True, "local": False,
        },
        "latency_prior_ms": 950,
    },
    {
        "provider": "anthropic", "name": "claude-sonnet-4-5", "display_name": "Claude Sonnet 4.5",
        "pricing": {"input_per_mtok": 3.00, "output_per_mtok": 15.00},
        "capability": {
            "quality": _quality(simple_question=0.9, summarization=0.91, translation=0.9,
                                basic_coding=0.92, complex_coding=0.93, debugging=0.92,
                                math_reasoning=0.88, research=0.9, architecture_design=0.93,
                                multimodal=0.88),
            "context_window": 200000, "max_output": 64000, "supports_vision": True,
            "supports_tools": True, "local": False,
        },
        "latency_prior_ms": 2200,
    },
    {
        "provider": "gemini", "name": "gemini-2.0-flash", "display_name": "Gemini 2.0 Flash",
        "pricing": {"input_per_mtok": 0.10, "output_per_mtok": 0.40},
        "capability": {
            "quality": _quality(simple_question=0.84, summarization=0.85, translation=0.84,
                                basic_coding=0.76, complex_coding=0.6, debugging=0.66,
                                math_reasoning=0.64, research=0.7, architecture_design=0.56,
                                multimodal=0.82),
            "context_window": 1000000, "max_output": 8192, "supports_vision": True,
            "supports_tools": True, "local": False,
        },
        "latency_prior_ms": 700,
    },
    {
        "provider": "ollama", "name": "llama3.2:3b", "display_name": "Llama 3.2 3B (local)",
        "pricing": {"input_per_mtok": 0.0, "output_per_mtok": 0.0},
        "capability": {
            "quality": _quality(simple_question=0.6, summarization=0.55, translation=0.5,
                                basic_coding=0.45, complex_coding=0.25, debugging=0.3,
                                math_reasoning=0.3, research=0.3, architecture_design=0.2,
                                multimodal=0.0),
            "context_window": 8192, "max_output": 4096, "supports_vision": False,
            "supports_tools": False, "local": True,
        },
        "latency_prior_ms": 500,
    },
    {
        "provider": "ollama", "name": "qwen2.5-coder:7b", "display_name": "Qwen2.5 Coder 7B (local)",
        "pricing": {"input_per_mtok": 0.0, "output_per_mtok": 0.0},
        "capability": {
            "quality": _quality(simple_question=0.6, summarization=0.55, translation=0.5,
                                basic_coding=0.7, complex_coding=0.5, debugging=0.55,
                                math_reasoning=0.45, research=0.4, architecture_design=0.35,
                                multimodal=0.0),
            "context_window": 32768, "max_output": 8192, "supports_vision": False,
            "supports_tools": False, "local": True,
        },
        "latency_prior_ms": 1200,
    },
]


class Registry:
    def __init__(self, store: RouterStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings

    # -- providers ---------------------------------------------------
    def add_provider(self, config: ProviderConfig, api_key: str | None = None) -> ProviderConfig:
        pid = config.id or str(uuid.uuid4())
        self.store.execute(
            "INSERT INTO providers(id, name, kind, base_url, api_key_env, enabled, timeout,"
            " metadata, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (pid, config.name, config.kind, config.base_url, config.api_key_env,
             1 if config.enabled else 0, config.timeout, json.dumps(config.metadata), iso()),
        )
        if api_key:
            save_secret(self.settings, config.name, api_key)
        return self.get_provider(pid)

    def get_provider(self, provider_id: str) -> ProviderConfig | None:
        row = self.store.one("SELECT * FROM providers WHERE id = ?", (provider_id,))
        return self._provider(row) if row else None

    def provider_by_name(self, name: str) -> ProviderConfig | None:
        row = self.store.one("SELECT * FROM providers WHERE name = ?", (name,))
        return self._provider(row) if row else None

    def providers(self, enabled_only: bool = True) -> list[ProviderConfig]:
        return [self._provider(r) for r in self.store.providers(enabled_only)]

    def _provider(self, row) -> ProviderConfig:
        return ProviderConfig(
            id=row["id"], name=row["name"], kind=row["kind"], base_url=row["base_url"],
            api_key_env=row["api_key_env"], enabled=bool(row["enabled"]),
            timeout=row["timeout"], metadata=json.loads(row["metadata"] or "{}"),
            api_key_set=resolve_api_key(self.settings, row["name"], row["api_key_env"]) is not None,
        )

    def update_provider(self, provider_id: str, **fields: Any) -> ProviderConfig:
        allowed = {"base_url", "api_key_env", "enabled", "timeout", "kind"}
        sets, values = [], []
        for key, value in fields.items():
            if key not in allowed or value is None:
                continue
            sets.append(f"{key} = ?")
            values.append(int(value) if key == "enabled" else value)
        if sets:
            values.append(provider_id)
            self.store.execute(f"UPDATE providers SET {', '.join(sets)} WHERE id = ?", values)
        provider = self.get_provider(provider_id)
        if provider is None:
            raise KeyError(provider_id)
        return provider

    # -- models ------------------------------------------------------
    def add_model(self, spec: ModelSpec) -> ModelSpec:
        mid = spec.id or str(uuid.uuid4())
        self.store.execute(
            "INSERT INTO models(id, provider_id, name, display_name, capability, pricing,"
            " latency_prior_ms, enabled, metadata, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (mid, spec.provider_id, spec.name, spec.display_name or spec.name,
             spec.capability.model_dump_json(), spec.pricing.model_dump_json(),
             spec.latency_prior_ms, 1 if spec.enabled else 0,
             json.dumps(spec.metadata), iso()),
        )
        row = self.store.model_by_id(mid)
        assert row is not None
        return self._model(row)

    def get_model(self, name: str) -> ModelSpec | None:
        row = self.store.find_model(name)
        return self._model(row) if row else None

    def models(self, enabled_only: bool = True) -> list[ModelSpec]:
        return [self._model(r) for r in self.store.models(enabled_only)]

    def list_models_raw(self) -> list[dict[str, Any]]:
        out = []
        for row in self.store.models(enabled_only=False):
            pricing = Pricing(**json.loads(row["pricing"] or "{}"))
            out.append(
                {
                    "id": row["id"], "name": row["name"],
                    "display_name": row["display_name"] or row["name"],
                    "provider": row["provider_name"], "provider_id": row["provider_id"],
                    "enabled": bool(row["enabled"]),
                    "capability": json.loads(row["capability"] or "{}"),
                    "pricing": pricing.model_dump(),
                    "latency_prior_ms": row["latency_prior_ms"],
                    "latency_observed_ms": self.store.latency_stats(row["name"]).get("avg_ms"),
                    "success": self.store.success_stats(row["name"]),
                    "feedback": self.store.feedback_stats(row["name"]),
                }
            )
        return out

    def _model(self, row) -> ModelSpec:
        return ModelSpec(
            id=row["id"], provider_id=row["provider_id"], name=row["name"],
            display_name=row["display_name"] or row["name"],
            capability=CapabilityProfile(**json.loads(row["capability"] or "{}")),
            pricing=Pricing(**json.loads(row["pricing"] or "{}")),
            latency_prior_ms=float(row["latency_prior_ms"]),
            enabled=bool(row["enabled"]),
            metadata=json.loads(row["metadata"] or "{}"),
        )

    def update_model(self, name: str, **fields: Any) -> ModelSpec:
        row = self.store.find_model(name)
        if row is None:
            raise KeyError(name)
        sets, values = [], []
        if "enabled" in fields and fields["enabled"] is not None:
            sets.append("enabled = ?")
            values.append(1 if fields["enabled"] else 0)
        if fields.get("capability") is not None:
            sets.append("capability = ?")
            values.append(json.dumps(fields["capability"]))
        if fields.get("pricing") is not None:
            sets.append("pricing = ?")
            values.append(json.dumps(fields["pricing"]))
        if fields.get("latency_prior_ms") is not None:
            sets.append("latency_prior_ms = ?")
            values.append(float(fields["latency_prior_ms"]))
        if sets:
            values.append(name)
            self.store.execute(f"UPDATE models SET {', '.join(sets)} WHERE name = ?", values)
        model = self.get_model(name)
        assert model is not None
        return model

    # -- rules / budgets ---------------------------------------------
    def add_rule(self, rule: RoutingRule) -> str:
        rid = rule.id or str(uuid.uuid4())
        payload = rule.model_dump()
        self.store.execute(
            "INSERT INTO rules(id, name, priority, enabled, payload, created_at) VALUES (?,?,?,?,?,?)",
            (rid, rule.name, rule.priority, 1 if rule.enabled else 0, json.dumps(payload), iso()),
        )
        return rid

    def rules(self) -> list[dict[str, Any]]:
        return [json.loads(r["payload"]) for r in self.store.rules()]

    def delete_rule(self, rule_id: str) -> bool:
        cur = self.store.execute("DELETE FROM rules WHERE id = ?", (rule_id,))
        return cur.rowcount > 0

    def set_budget(self, budget: Budget) -> None:
        self.store.execute(
            "INSERT INTO budgets(project, limit_usd, period, updated_at) VALUES (?,?,?,?)"
            " ON CONFLICT(project) DO UPDATE SET limit_usd=excluded.limit_usd,"
            " period=excluded.period, updated_at=excluded.updated_at",
            (budget.project, budget.limit_usd, budget.period, iso()),
        )

    def budget(self, project: str) -> dict[str, Any] | None:
        row = self.store.one("SELECT * FROM budgets WHERE project = ?", (project,))
        if row is None:
            return None
        from datetime import datetime, timedelta, timezone

        now = datetime.now(timezone.utc)
        since = (now - timedelta(days=1)) if row["period"] == "daily" else now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        spent = self.store.spend_since(project, since.isoformat(timespec="microseconds"))
        return {
            "project": row["project"], "limit_usd": row["limit_usd"],
            "period": row["period"], "spent_usd": round(spent, 6),
            "remaining_usd": round(max(0.0, row["limit_usd"] - spent), 6),
            "exceeded": spent >= row["limit_usd"],
        }

    # -- seeding -----------------------------------------------------
    def seed_defaults(self) -> dict[str, int]:
        created_providers = created_models = 0
        for prov in SEED_PROVIDERS:
            if self.provider_by_name(prov["name"]) is None:
                self.add_provider(ProviderConfig(**prov))
                created_providers += 1
        by_name = {p.name: p for p in self.providers(enabled_only=False)}
        for spec in SEED_MODELS:
            if self.get_model(spec["name"]) is not None:
                continue
            provider = by_name.get(spec["provider"])
            if provider is None or provider.id is None:
                continue
            self.add_model(ModelSpec(
                provider_id=provider.id,
                name=spec["name"],
                display_name=spec["display_name"],
                capability=CapabilityProfile(**spec["capability"]),
                pricing=Pricing(**spec["pricing"]),
                latency_prior_ms=spec["latency_prior_ms"],
                metadata={"seeded": True, "verify_pricing": True},
            ))
            created_models += 1
        self.store.kv_set("seeded", "1")
        return {"providers": created_providers, "models": created_models}


# ---------------------------------------------------------------------- secrets
def _secrets_file(settings: Settings) -> Path:
    path = Path(settings.secrets_path or (settings.home / "secrets.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_secrets(settings: Settings) -> dict[str, str]:
    path = _secrets_file(settings)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return {str(k): str(v) for k, v in data.items() if v}


def save_secret(settings: Settings, provider_name: str, api_key: str) -> None:
    path = _secrets_file(settings)
    data = load_secrets(settings)
    data[provider_name] = api_key
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def resolve_api_key(settings: Settings, provider_name: str,
                    api_key_env: str | None = None) -> str | None:
    if api_key_env and os.environ.get(api_key_env):
        return os.environ[api_key_env]
    return load_secrets(settings).get(provider_name)


def mask_secret(value: str | None) -> str:
    if not value:
        return ""
    return "…" + value[-4:] if len(value) > 4 else "…"
