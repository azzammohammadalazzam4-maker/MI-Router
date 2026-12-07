from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS providers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,
    base_url TEXT NOT NULL,
    api_key_env TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    timeout REAL,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    provider_id TEXT NOT NULL REFERENCES providers(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    capability TEXT NOT NULL DEFAULT '{}',
    pricing TEXT NOT NULL DEFAULT '{}',
    latency_prior_ms REAL NOT NULL DEFAULT 1500,
    enabled INTEGER NOT NULL DEFAULT 1,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    UNIQUE(provider_id, name)
);

CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    project TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL,
    complexity REAL NOT NULL,
    strategy TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    selected_model TEXT NOT NULL,
    provider TEXT NOT NULL,
    routing_reason TEXT NOT NULL DEFAULT '',
    prompt_tokens_est INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_estimated REAL NOT NULL DEFAULT 0,
    cost_reported REAL,
    latency_ms REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    stream INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    fallback_used INTEGER NOT NULL DEFAULT 0,
    decision TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_requests_created ON requests(created_at);
CREATE INDEX IF NOT EXISTS idx_requests_project ON requests(project);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_pk TEXT NOT NULL,
    model TEXT NOT NULL,
    provider TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    status TEXT NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    latency_ms REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_pk TEXT NOT NULL,
    model TEXT NOT NULL,
    provider TEXT NOT NULL,
    rating TEXT NOT NULL,
    success INTEGER,
    comment TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rules (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 100,
    enabled INTEGER NOT NULL DEFAULT 1,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS budgets (
    project TEXT PRIMARY KEY,
    limit_usd REAL NOT NULL,
    period TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS breakers (
    model TEXT PRIMARY KEY,
    failures INTEGER NOT NULL DEFAULT 0,
    opened_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class RouterStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        conn = self.conn
        conn.executescript(SCHEMA)
        conn.commit()

    @property
    def conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.conn
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return list(self.conn.execute(sql, tuple(params)).fetchall())

    def one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, tuple(params)).fetchone()

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self.transaction() as conn:
            return conn.execute(sql, tuple(params))

    def kv_set(self, key: str, value: str) -> None:
        self.execute(
            "INSERT INTO kv(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )

    def kv_get(self, key: str, default: str | None = None) -> str | None:
        row = self.one("SELECT value FROM kv WHERE key=?", (key,))
        return row["value"] if row else default

    # -- convenience loaders ----------------------------------------
    def providers(self, enabled_only: bool = True) -> list[sqlite3.Row]:
        sql = "SELECT * FROM providers"
        if enabled_only:
            sql += " WHERE enabled = 1"
        return self.query(sql + " ORDER BY name")

    def models(self, enabled_only: bool = True) -> list[sqlite3.Row]:
        sql = (
            "SELECT m.*, p.name AS provider_name, p.kind AS provider_kind,"
            " p.base_url, p.api_key_env, p.enabled AS provider_enabled"
            " FROM models m JOIN providers p ON p.id = m.provider_id"
        )
        if enabled_only:
            sql += " WHERE m.enabled = 1 AND p.enabled = 1"
        return self.query(sql + " ORDER BY m.name")

    def find_model(self, name: str) -> sqlite3.Row | None:
        return self.one(
            "SELECT m.*, p.name AS provider_name, p.kind AS provider_kind, p.base_url,"
            " p.api_key_env, p.enabled AS provider_enabled FROM models m"
            " JOIN providers p ON p.id = m.provider_id WHERE m.name = ?",
            (name,),
        )

    def model_by_id(self, model_id: str) -> sqlite3.Row | None:
        return self.one(
            "SELECT m.*, p.name AS provider_name, p.kind AS provider_kind, p.base_url,"
            " p.api_key_env FROM models m JOIN providers p ON p.id = m.provider_id"
            " WHERE m.id = ?",
            (model_id,),
        )

    def rules(self) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM rules WHERE enabled = 1 ORDER BY priority ASC")

    def budgets(self) -> dict[str, sqlite3.Row]:
        return {r["project"]: r for r in self.query("SELECT * FROM budgets")}

    def spend_since(self, project: str, since_iso: str) -> float:
        row = self.one(
            "SELECT COALESCE(SUM(CASE WHEN cost_reported IS NOT NULL THEN cost_reported"
            " ELSE cost_estimated END), 0) AS total FROM requests"
            " WHERE project = ? AND status = 'ok' AND created_at >= ?",
            (project, since_iso),
        )
        return float(row["total"]) if row else 0.0

    def latency_stats(self, model: str, limit: int = 25) -> dict[str, Any]:
        rows = self.query(
            "SELECT latency_ms FROM requests WHERE selected_model = ? AND status='ok'"
            " ORDER BY created_at DESC LIMIT ?",
            (model, limit),
        )
        if not rows:
            return {"samples": 0, "avg_ms": None}
        values = [float(r["latency_ms"]) for r in rows]
        return {"samples": len(values), "avg_ms": sum(values) / len(values)}

    def success_stats(self, model: str) -> dict[str, Any]:
        row = self.one(
            "SELECT COUNT(*) AS total, SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END) AS ok"
            " FROM requests WHERE selected_model = ?",
            (model,),
        )
        total = int(row["total"] or 0) if row else 0
        ok = int(row["ok"] or 0) if row else 0
        return {"total": total, "ok": ok, "rate": (ok / total) if total else None}

    def feedback_stats(self, model: str) -> dict[str, Any]:
        row = self.one(
            "SELECT COUNT(*) AS c, SUM(CASE WHEN rating='good' THEN 1 ELSE 0 END) AS good"
            " FROM feedback WHERE model = ?",
            (model,),
        )
        c = int(row["c"] or 0) if row else 0
        good = int(row["good"] or 0) if row else 0
        return {"count": c, "good": good, "score": (good / c) if c else None}
