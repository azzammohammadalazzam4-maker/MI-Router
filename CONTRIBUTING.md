# Contributing to MI-Router

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # or source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/acceptance.py
```

## Ground rules

1. **No fabricated traffic.** Analytics must be computed from `requests`, `attempts` and
   `feedback` rows.
2. **No fake provider responses in production paths.** Provider adapters must make real HTTP
   calls; mocks belong in tests.
3. **Provider-neutral core.** New providers go in `mi_router/providers/` behind the
   `ProviderAdapter` interface and must normalise errors to `ProviderError`.
4. **Costs stay honest.** Estimated and provider-reported costs are stored in separate
   columns and displayed separately.
5. **Secrets never leave the machine.** Do not log tokens, keys or prompt bodies.

## Adding a provider

1. Create `mi_router/providers/<name>.py` implementing `complete()`, `stream()` and, where
   supported, `list_models()`.
2. Map the incoming `ChatCompletionRequest` explicitly (system prompt placement, max tokens,
   stop sequences, tools) and extract usage from the provider's response.
3. Raise `ProviderError` via `_error()` / `_wrap_transport()`; never raise raw HTTP errors.
4. Register it in `ADAPTERS` and add a mapping test in `tests/test_providers_api.py`.
5. Add a seeded catalog entry only with a note that pricing must be verified.

## Changing routing

- Score components must remain explainable: every decision records its category, strategy,
  candidates and reason.
- New strategies must be added to `STRATEGIES`, the CLI choices, the dashboard selector and
  the test matrix.
- Never hardcode "model X is best"; use capability profiles and measured data.

## Schema changes

Add the column to `SCHEMA` in `db.py` with a default, and handle existing databases (the
`CREATE TABLE IF NOT EXISTS` path does not alter old tables — add an explicit migration).
