# Security Policy — MI-Router

## Credentials

- Provider API keys are never stored in the database and never returned by the API. The
  `/api/providers` response exposes only `api_key_set` and a masked hint (`…abcd`).
- Keys come from environment variables or `~/.mi-router/secrets.json`, written with
  owner-only permissions (mode 600 where the OS supports it).
- Errors are normalised and truncated to 300 characters; request headers and keys are never
  included in stored records, logs or API responses.
- Prompt bodies are not persisted. Only token counts, model/provider identifiers, routing
  metadata and outcomes are stored.

## Network exposure

- Default bind is `127.0.0.1`.
- If `MI_ROUTER_API_KEY` is set, every `/v1/*` and `/api/*` route except `/api/health`
  requires `Authorization: Bearer <key>` (constant-time comparison).
- CORS is disabled unless `MI_ROUTER_ALLOW_ORIGIN` names one origin.
- For non-loopback deployments put MI-Router behind a TLS-terminating reverse proxy and set
  an API key.

## Untrusted inputs

- Incoming requests are validated with Pydantic models; unknown fields are preserved but not
  executed.
- Provider responses are parsed defensively; a malformed body is reported as a provider
  error rather than crashing the gateway.
- The router never executes code from prompts, provider responses or model metadata.
- Provider base URLs are operator-configured; users cannot redirect traffic through a request.

## Budgets and abuse control

- Per-project daily/monthly budgets stop spend at the gateway (HTTP 402).
- Per-model circuit breakers stop hammering a failing provider.
- Retries are bounded (`MI_ROUTER_MAX_ATTEMPTS`) and only apply to retryable error kinds, so
  a request is not repeatedly billed.
- Streaming never switches models after output has started.

## What is intentionally not secured

- The dashboard has no login of its own: it relies on loopback binding or the API key.
- Local secrets are protected by filesystem permissions, not encryption at rest. Use
  full-disk encryption if the host is shared.

## Reporting a vulnerability

Contact the maintainers privately with the affected version, a reproduction, impact and any
suggested fix. Do not file a public issue for an unpatched security problem.
