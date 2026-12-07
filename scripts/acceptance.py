"""End-to-end acceptance test using real HTTP sockets.

Starts:
  1. a local OpenAI-compatible provider (this script, real HTTP server), which deliberately
     fails for one model so fallback can be observed;
  2. the MI-Router gateway (uvicorn subprocess) against a temporary database.

Then it sends real HTTP requests through the OpenAI-compatible endpoint and verifies
routing metadata, token usage, cost recording, fallback, streaming and analytics.

Usage: python scripts/acceptance.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mi_router.config import Settings  # noqa: E402
from mi_router.db import RouterStore  # noqa: E402
from mi_router.models import CapabilityProfile, ModelSpec, Pricing, ProviderConfig  # noqa: E402
from mi_router.registry import Registry  # noqa: E402

PROVIDER_PORT = 8899
ROUTER_PORT = 8798
BASE = f"http://127.0.0.1:{ROUTER_PORT}"
FAILING_MODEL = "mock-primary"


class MockProviderHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep output clean
        pass

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.endswith("/models"):
            self._json(200, {"data": [{"id": "mock-primary"}, {"id": "mock-backup"}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        model = body.get("model", "unknown")
        if model == FAILING_MODEL:
            self._json(500, {"error": {"message": "simulated upstream crash"}})
            return
        text = f"real provider answer from {model}"
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for part in ["real ", "stream ", f"from {model}"]:
                chunk = {"choices": [{"delta": {"content": part}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.02)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        self._json(200, {
            "id": "chatcmpl-mock", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30},
        })


def prepare_db(db_path: Path, home: Path) -> None:
    settings = Settings(home=home, db_path=db_path, secrets_path=home / "secrets.json")
    store = RouterStore(db_path)
    registry = Registry(store, settings)
    registry.seed_defaults()
    # No cloud credentials exist in this environment: keep the catalog honest so routing
    # cannot choose models that are guaranteed to fail with 401.
    for model in registry.models(enabled_only=False):
        if model.name not in {"mock-primary", "mock-backup"}:
            registry.update_model(model.name, enabled=False)
    provider = registry.add_provider(ProviderConfig(
        name="local-mock", kind="openai_compatible",
        base_url=f"http://127.0.0.1:{PROVIDER_PORT}/v1"))
    # primary must be strictly better so quality routing always tries it first; the mock
    # provider then returns 500 for it, which is what exercises the fallback path.
    best = {k: 0.99 for k in (
        "simple_question", "summarization", "translation", "basic_coding", "complex_coding",
        "debugging", "math_reasoning", "research", "architecture_design", "multimodal")}
    good = {k: 0.85 for k in best}
    registry.add_model(ModelSpec(
        provider_id=provider.id, name="mock-primary", display_name="Mock primary",
        capability=CapabilityProfile(quality=best, context_window=128000,
                                     supports_streaming=True, supports_vision=True),
        pricing=Pricing(input_per_mtok=1.0, output_per_mtok=2.0), latency_prior_ms=100))
    registry.add_model(ModelSpec(
        provider_id=provider.id, name="mock-backup", display_name="Mock backup",
        capability=CapabilityProfile(quality=good, context_window=128000,
                                     supports_streaming=True),
        pricing=Pricing(input_per_mtok=0.5, output_per_mtok=1.0), latency_prior_ms=150))
    store.close()


def wait_ready(timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE}/api/health", timeout=1) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    raise SystemExit("router did not become ready")


def call(method: str, path: str, payload: dict | None = None) -> tuple[int, object]:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode()
            return resp.status, (json.loads(raw) if raw.strip().startswith(("{", "[")) else raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode()
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def stream_call(payload: dict) -> tuple[int, list[str]]:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=30) as resp:
        for raw in resp:
            line = raw.decode(errors="replace").strip()
            if line.startswith("data:"):
                chunks.append(line)
    return 200, chunks


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="mi-router-accept-"))
    db_path = tmp / "router.db"
    prepare_db(db_path, tmp)

    server = ThreadingHTTPServer(("127.0.0.1", PROVIDER_PORT), MockProviderHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    env = dict(os.environ)
    env.update({"MI_ROUTER_DB": str(db_path), "MI_ROUTER_HOME": str(tmp),
                "MI_ROUTER_PORT": str(ROUTER_PORT)})
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "mi_router.api:app",
         "--host", "127.0.0.1", "--port", str(ROUTER_PORT), "--log-level", "warning"],
        cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    checks: list[tuple[str, bool, str]] = []
    try:
        wait_ready()

        status, models = call("GET", "/v1/models")
        ids = [m["id"] for m in (models or {}).get("data", [])]
        checks.append(("openai /v1/models", status == 200 and "mi-auto" in ids, f"{len(ids)} models"))

        # quality routing picks mock-primary, which fails -> fallback to mock-backup
        status, body = call("POST", "/v1/chat/completions", {
            "model": "mi-auto",
            "messages": [{"role": "user", "content": "Write a Python function to parse CSV rows"}],
            "strategy": "quality", "project": "acceptance"})
        ok = status == 200 and "mock-backup" in json.dumps(body)
        routing = (body or {}).get("mi_router", {}) if isinstance(body, dict) else {}
        checks.append(("routed response with fallback", ok,
                       f"model={(body or {}).get('model')}, reason={(routing.get('reason') or '')[:60]}"))
        usage = (body or {}).get("usage", {}) if isinstance(body, dict) else {}
        checks.append(("real token usage", usage.get("prompt_tokens") == 21
                       and usage.get("completion_tokens") == 9, str(usage)))

        status, body = call("POST", "/v1/chat/completions", {
            "model": "mi-auto",
            "messages": [{"role": "user", "content": "What is HTTP?"}],
            "strategy": "cost"})
        checks.append(("routing shows a reason", status == 200
                       and bool(((body or {}).get("mi_router") or {}).get("reason")),
                       ((body or {}).get("mi_router") or {}).get("reason", "")[:70]))

        status, chunks = stream_call({
            "model": "mi-auto", "stream": True, "strategy": "quality",
            "messages": [{"role": "user", "content": "Summarize this short text"}]})
        text = "".join(json.loads(c[5:]).get("choices", [{}])[0].get("delta", {}).get("content", "")
                       for c in chunks if c.startswith("data: {") and "delta" in c)
        checks.append(("streaming over real socket", status == 200 and "real stream" in text,
                       f"{len(chunks)} chunks"))

        status, stats = call("GET", "/api/stats")
        checks.append(("analytics from records", status == 200
                       and (stats or {}).get("successful", 0) >= 3
                       and (stats or {}).get("estimated_spend_usd", 0) > 0,
                       f"{stats.get('successful')} ok, est ${stats.get('estimated_spend_usd')}"))

        status, requests = call("GET", "/api/requests?limit=10")
        checks.append(("request history", status == 200 and len(requests) >= 3,
                       f"{len(requests)} records"))
        fallback = [r for r in (requests or []) if r.get("fallback_used")]
        checks.append(("fallback recorded", bool(fallback),
                       f"{len(fallback)} fallback request(s)"))

        status, explain = call("POST", "/api/routing/explain", {
            "model": "mi-auto", "messages": [{"role": "user", "content": "Design a scalable architecture"}]})
        checks.append(("explain endpoint", status == 200
                       and (explain or {}).get("classification", {}).get("category") == "architecture_design",
                       (explain or {}).get("decision", {}).get("chosen_model", "")))

        status, dash = call("GET", "/")
        checks.append(("dashboard served", status == 200 and "MI-Router" in str(dash),
                       f"{len(str(dash))} bytes"))
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        server.shutdown()

    width = max(len(name) for name, _, _ in checks) + 2
    ok = True
    for name, passed, detail in checks:
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {name.ljust(width)} {detail}")
    print(f"\n{sum(1 for _, p, _ in checks if p)}/{len(checks)} acceptance checks passed")
    print(f"database: {db_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
