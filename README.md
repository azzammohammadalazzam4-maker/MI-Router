# MI-Router — Intelligent Model Routing Infrastructure

MI-Router sits between your application and AI model providers. It classifies each request,
picks the smallest capable model for the job, executes the call against the real provider,
and records what actually happened: tokens, latency, estimated cost, provider errors and
fallbacks.

**Use the smallest capable model for each task, not the largest available model.**

## What it does

- Accepts any OpenAI-style request on one local endpoint (`model="mi-auto"`).
- Classifies the task deterministically, then routes to the cheapest/best/fastest model that
  actually satisfies context, modality, tool and budget constraints.
- Executes the call against the real provider and records real token usage, latency and cost.
- Falls back across models and providers on failure, with bounded retries and circuit breakers.
- Keeps estimated and provider-reported cost separate, and enforces per-project budgets.
- Exposes routing reasons, cost analytics and per-model performance measured on your traffic.

```
 application ──▶ POST /v1/chat/completions (model="mi-auto")
                        │
                ┌───────▼────────┐    classify (deterministic)
                │  classifier    │──▶ category, complexity, tokens, modality
                └───────┬────────┘
                ┌───────▼────────┐    feasibility + weighted scoring
                │  router        │──▶ candidate ranking, rules, strategy
                └───────┬────────┘
                ┌───────▼────────┐    real HTTP, streaming, retries
                │  gateway       │──▶ provider adapters + circuit breakers
                └───────┬────────┘
                ┌───────▼────────┐
                │  SQLite records│──▶ dashboard, cost + performance analytics
                └────────────────┘
```

## Install

```bash
cd "D:/MI-Router — Intelligent AI Model Router"
python -m venv .venv
.venv/Scripts/activate        # Windows
python -m pip install -e ".[dev]"
mi-router seed                # insert the starter provider/model catalog
mi-router serve               # http://127.0.0.1:8787  (dashboard at /)
```

## Connect providers

Keys are read from a provider-specific environment variable (e.g. `OPENAI_API_KEY`) or from
`~/.mi-router/secrets.json`, which is written with owner-only permissions and never returned
by the API.

```bash
# environment variables (recommended)
export OPENAI_API_KEY=...        # Windows: set OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
export GEMINI_API_KEY=...

# or store locally
mi-router providers key openai --api-key "sk-..."

# add any OpenAI-compatible endpoint (Groq, vLLM, LM Studio, Together, ...)
mi-router providers add groq --kind openai_compatible \
  --base-url https://api.groq.com/openai/v1 --api-key-env GROQ_API_KEY
```

Then register a model with real prices and a capability profile (prices and quality priors
live in the registry and are editable):

```bash
mi-router models list
mi-router models enable gpt-4o-mini
```

## Send requests

Any OpenAI SDK works against the gateway:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8787/v1",
    api_key="mi-router-local",     # only needed if MI_ROUTER_API_KEY is set
)

response = client.chat.completions.create(
    model="mi-auto",
    messages=[{"role": "user", "content": "Explain this Python function"}],
)

print(response.choices[0].message.content)
print(response.model)                # the model the router actually chose
print(response.usage.total_tokens)    # real usage reported by the provider
```

Routing metadata (category, complexity, strategy, reason, candidates, attempts) is attached
as an extra `mi_router` field; streaming chunks carry it too. Nothing is simulated: when a
provider fails, the response reflects the failure or the successful fallback.

```bash
# inspect a routing decision without spending money
mi-router explain "Design a multi-tenant billing service" --strategy balanced

# one real call through a running gateway
mi-router chat "Summarize this diff" --strategy cost

# usage and spend
mi-router stats
mi-router requests --limit 20
```

## Routing strategies

| Strategy | Behaviour |
|---|---|
| `cost` | cheapest feasible model that meets the quality floor (`min_quality`) |
| `quality` | highest capability profile for the detected category |
| `balanced` | weighted quality / cost / latency (default) |
| `speed` | lowest measured (or prior) latency |
| `local_first` | local model when its quality clears the floor for this task |
| `custom` | your rules decide (category, keywords, forced model/provider, strategy) |

Rules are evaluated by priority before the strategy:

```bash
mi-router rule add "cheap research" --category research --strategy cost --priority 10
mi-router rule add "premium architecture" --category architecture_design --force-model claude-sonnet-4-5
mi-router rule list
```

## Fallback and failure handling

- Errors are normalised to `auth`, `rate_limit`, `timeout`, `bad_request`, `server`,
  `unavailable`, `unsupported`.
- Retryable failures move to the next candidate in the fallback chain (up to
  `MI_ROUTER_MAX_ATTEMPTS`).
- An `auth` failure blocks the rest of that provider's chain for the request but other
  providers are still tried.
- A per-model circuit breaker opens after `MI_ROUTER_BREAKER_THRESHOLD` consecutive failures
  and stays open for `MI_ROUTER_BREAKER_COOLDOWN` seconds.
- If output already streamed to the client, the router never switches models mid-stream; it
  terminates the stream with an error event instead.
- Request bodies are never stored; only token counts, routing metadata and outcomes.

## Cost engine

- Prices are configured per model (input, output, optional cached input) per million tokens.
- Estimated cost = configured price × tokens (estimated before the call, actual usage after).
- Provider-reported cost is stored separately and shown separately when a provider returns
  it; the two are never mixed silently.
- Budgets per project (`daily` or `monthly`) block further requests with HTTP 402 once
  exhausted:

```bash
mi-router budget --project demo --limit 5 --period monthly
```

## API

OpenAI surface: `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions`
(streaming supported).

Control surface: `GET /api/health`, `GET /api/stats`, `GET /api/requests`,
`GET /api/requests/{id}`, `POST /api/feedback`, `GET|PATCH /api/models`,
`GET|POST /api/providers`, `POST /api/providers/{id}/key`,
`POST /api/providers/{id}/discover`, `POST /api/routing/explain`,
`POST /api/routing/test`, `GET|POST|DELETE /api/rules`, `GET|POST /api/budgets`,
`GET /api/analytics/cost`, `GET /api/analytics/performance`, `GET /api/settings`.

## Dashboard

Served at `/` with real data only: requests routed, models selected, average latency,
estimated vs provider-reported spend, local vs cloud usage, routing distribution, error
rates, per-model performance measured on your own traffic, fallback history, budgets, and
an interactive routing playground (explain, or make a real provider call).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MI_ROUTER_HOME` | `~/.mi-router` | data directory |
| `MI_ROUTER_DB` | `$HOME/router.db` | SQLite database |
| `MI_ROUTER_HOST` / `MI_ROUTER_PORT` | `127.0.0.1` / `8787` | bind address |
| `MI_ROUTER_API_KEY` | unset | if set, `/api/*` and `/v1/*` require a bearer token |
| `MI_ROUTER_TIMEOUT` | `120` | per-request provider timeout (s) |
| `MI_ROUTER_MAX_ATTEMPTS` | `3` | candidate attempts per request |
| `MI_ROUTER_BREAKER_THRESHOLD` | `3` | failures before a model's breaker opens |
| `MI_ROUTER_BREAKER_COOLDOWN` | `60` | seconds the breaker stays open |
| `MI_ROUTER_ALLOW_ORIGIN` | unset | enables CORS for exactly one origin |

Provider keys: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, or any variable you
reference with `--api-key-env`; local Ollama needs no key.

## Tests

```bash
python -m pytest -q          # 56 tests: classifier, router, adapters, gateway, API
python scripts/acceptance.py # real sockets: local provider server + gateway subprocess
```

Tests use `httpx.MockTransport` for deterministic provider behaviour (failures, rate limits,
timeouts, streaming). The acceptance script starts a real HTTP provider and a real uvicorn
gateway, then verifies routing, fallback, token usage, streaming, analytics and the
dashboard over sockets.

## Docker

```bash
docker build -t mi-router .
docker run --rm -p 8787:8787 -v "$PWD/data:/data" \
  -e MI_ROUTER_HOME=/data -e OPENAI_API_KEY=sk-... mi-router
```

## Limitations

- The dashboard is a single static HTML page (no build step) rather than a React/Vite SPA so
  the tool installs offline without Node; all data comes from the API.
- Streaming usage is estimated from streamed text (providers usually do not return usage in
  SSE); non-streaming records use exact provider-reported usage. Records are flagged by the
  `stream` column.
- Token pre-estimation is a heuristic (≈4 chars/token for Latin text) used only for routing
  cost prediction before the call.
- Quality profiles are editable priors, not measured benchmarks; observed success and
  feedback shift them, but the router never claims objective superiority.
- SQLite is single-writer; for very high throughput put a queue in front or swap the store.

## Author

Built by **محمد حسام العزام (Muhammad Husam Al-Azzam)**.

## License

MIT — Copyright (c) 2026 محمد حسام العزام (Muhammad Husam Al-Azzam).
See `LICENSE`, `SECURITY.md` and `CONTRIBUTING.md`.
