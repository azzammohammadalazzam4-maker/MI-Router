# MI-Router — Engineering Report

## What was built

A working routing gateway between applications and real AI providers: deterministic request
classification, feasibility filtering, weighted model scoring, five strategies plus custom
rules, provider adapters, fallback with circuit breakers, cost accounting, an OpenAI-compatible
endpoint (streaming included), analytics, a dashboard and a test suite.

| Layer | Files | Behaviour |
|---|---|---|
| Providers | `providers/{openai_compat,anthropic,gemini,ollama,base}.py` | real HTTP, streaming (SSE), usage extraction, normalised errors (`auth`, `rate_limit`, `timeout`, `bad_request`, `server`, `unavailable`) |
| Classification | `classifier.py` | 10 categories, complexity, token estimate, modality/tool requirements — pure rules, reproducible |
| Routing | `router.py` | capability × price × latency scoring; `cost`, `quality`, `balanced`, `speed`, `local_first`, `custom`; context/vision/tool/budget feasibility; rule overrides; measured success/latency/feedback adjust priors |
| Execution | `gateway.py` | fallback chain, bounded retries, provider-wide auth blocking, per-model circuit breaker, streaming without mid-stream model switches, full record-keeping |
| Cost | `cost.py`, `db.py` | configured prices, estimated vs provider-reported cost stored separately, token estimation for pre-flight, daily/monthly project budgets (HTTP 402) |
| Interfaces | `api.py`, `cli.py`, `sdk.py` | OpenAI-compatible `/v1/chat/completions` (stream + non-stream), control API, `mi-router` CLI, Python SDK |
| UI | `dashboard/index.html` | Overview, Model Registry, Providers, Rules, History, Cost, Performance, Budgets, Playground, Settings — real records only |

Seeded catalog includes OpenAI, Anthropic, Gemini and local Ollama models with editable
prices/quality priors; nothing is presented as a benchmark result.

## Verification (actual runs)

```
python -m pytest -p no:warnings   → 56 passed in 8.88s
python scripts/acceptance.py      → 10/10 checks passed over real HTTP sockets
```

The acceptance script starts a real local OpenAI-compatible provider server (`http.server`
on 127.0.0.1:8899) that deliberately returns HTTP 500 for the primary model, plus a real
uvicorn gateway in a subprocess. Verified end to end:

- `/v1/models` exposes `mi-auto`
- quality routing selects the 0.99-quality primary, fails, and falls back to the backup model
  in the same request (`fallback_used` recorded)
- real provider token usage (21/9) is stored and returned
- routing reason is returned with the response
- SSE streaming over a real socket (6 chunks, content assembled)
- analytics derived from records (successful count, spend > 0)
- request history and fallback records
- routing explanation for an architecture prompt
- dashboard served (30 KB)

Tests use `httpx.MockTransport` deterministically for: adapter request/response mapping for all
four provider kinds, error normalisation and timeout, all strategies, rule forcing, context and
vision feasibility, budget filtering, fallback on 500/429, auth-provider blocking, circuit
breaker opening, all-candidates-failure recording, streaming SSE assembly and record, usage/cost
persistence, feedback, OpenAI API compatibility, auth enforcement, masked secrets, rules and
budgets endpoints.

## Acceptance criteria mapping

1. Install — `pip install -e .` + `mi-router seed`.
2. Connect two providers — `providers add` / env keys (any OpenAI-compatible endpoint counts).
3. One local endpoint — `POST /v1/chat/completions` on `127.0.0.1:8787`.
4. Classify — deterministic classifier records category/complexity/signals.
5. See selected model and reason — `model` + `mi_router.reason` / `/api/requests/{id}`.
6. Real provider response — adapters call the provider; acceptance proves it over sockets.
7. Real token usage — stored per request from provider usage (streams estimated and flagged).
8. Compare costs — `/api/analytics/cost` per model with estimated/reported split.
9. Budgets and rules — `/api/budgets`, `/api/rules`.
10. Fallback on failure — proven in tests and acceptance.

## Limitations (honest)

- No real cloud credentials exist in this environment, so live OpenAI/Anthropic/Gemini calls
  were not executed; their adapters are covered by mapping tests against mocked transports and
  by a real local provider server that speaks the same protocol.
- Dashboard is static HTML rather than React/Vite (offline install, no Node); data is real.
- Streaming usage is estimated from streamed text because SSE responses rarely include usage.
- Token pre-estimation is a character heuristic used only for routing cost prediction.
- Quality profiles are editable priors; observed success/feedback shift scores, but no claim of
  objective model superiority is made.
- SQLite is single-writer.

## Run

```bash
cd "D:/MI-Router — Intelligent AI Model Router"
python -m pip install -e ".[dev]"
mi-router seed
set OPENAI_API_KEY=...          # and/or ANTHROPIC_API_KEY, GEMINI_API_KEY
mi-router serve                 # http://127.0.0.1:8787
mi-router explain "Design a multi-tenant billing service"
python -m pytest -q
```
