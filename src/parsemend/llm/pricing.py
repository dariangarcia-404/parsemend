"""Per-token prices used to *estimate* the cost of a heal.

Prices are USD per million tokens for the Anthropic first-party API, as
published when this table was written (November 2026). They change; pass your
own table to :class:`parsemend.llm.AnthropicLLM` (``prices=...``) or check
https://www.anthropic.com/pricing. Cache prices for Haiku 5.5 assume the
usual multipliers (reads 0.1x, writes 1.25x of input). Unknown models get a
cost of ``None`` rather than a guess.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float
    # Some models charge more above a prompt-size threshold.
    long_context_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20, cache_write=5.00),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10, cache_write=2.50),
    "claude-haiku-5-5": Price(
        input=0.10,
        output=0.50,
        cache_read=0.01,
        cache_write=0.125,
        long_context_threshold=100_000,
        long_input=0.50,
        long_output=2.50,
    ),
}


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    prices: dict[str, Price] | None = None,
) -> float | None:
    table = PRICES if prices is None else prices
    price = table.get(model)
    if price is None:
        return None
    prompt_size = input_tokens + cache_read_tokens + cache_write_tokens
    inp, out = price.input, price.output
    if (
        price.long_context_threshold is not None
        and prompt_size > price.long_context_threshold
        and price.long_input is not None
        and price.long_output is not None
    ):
        inp, out = price.long_input, price.long_output
    return (
        input_tokens * inp
        + output_tokens * out
        + cache_read_tokens * price.cache_read
        + cache_write_tokens * price.cache_write
    ) / 1_000_000
