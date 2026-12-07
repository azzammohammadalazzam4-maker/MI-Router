"""Cost engine: token estimation, cost computation and budget checks."""

from __future__ import annotations

from .models import Pricing


def estimate_tokens(text: str) -> int:
    """Conservative heuristic used only when the provider has not answered yet.

    ~4 characters per token for Latin text, ~1.5 for non-ASCII. Actual usage from
    the provider always replaces this in records.
    """
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    other = len(text) - ascii_chars
    return max(1, int(ascii_chars / 4 + other / 1.5))


def estimate_cost(pricing: Pricing, prompt_tokens: int, completion_tokens: int,
                  cached_tokens: int = 0) -> float:
    """Cost in the pricing currency, from per-million-token prices."""
    cached_price = pricing.cached_input_per_mtok
    if cached_tokens and cached_price is not None:
        uncached = max(0, prompt_tokens - cached_tokens)
        input_cost = (uncached * pricing.input_per_mtok + cached_tokens * cached_price) / 1_000_000
    else:
        input_cost = prompt_tokens * pricing.input_per_mtok / 1_000_000
    output_cost = completion_tokens * pricing.output_per_mtok / 1_000_000
    return round(input_cost + output_cost, 8)


def format_cost(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value < 0.01:
        return f"${value:.6f}"
    return f"${value:.4f}"
