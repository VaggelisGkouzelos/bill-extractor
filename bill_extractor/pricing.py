"""Cost of a model call in USD and EUR, from the token usage reported by the API."""

from __future__ import annotations

from dataclasses import dataclass

from .config import PRICES_CHECKED_ON, PRICES_USD_PER_MTOK


@dataclass
class CostBreakdown:
    model: str
    input_tokens: int
    output_tokens: int
    price_in_usd_per_mtok: float
    price_out_usd_per_mtok: float
    eur_usd_rate: float
    cost_usd: float
    cost_eur: float
    calculation: str


def price_for(model: str, input_tokens: int) -> tuple[float, float]:
    if model not in PRICES_USD_PER_MTOK:
        raise KeyError(f"No price configured for model {model!r} in config.py.")
    for limit, p_in, p_out in PRICES_USD_PER_MTOK[model]:
        if limit is None or input_tokens <= limit:
            return p_in, p_out
    raise RuntimeError("Invalid price table in config.py")


def compute_cost(model: str, input_tokens: int, output_tokens: int, eur_usd_rate: float) -> CostBreakdown:
    p_in, p_out = price_for(model, input_tokens)
    cost_in = input_tokens * p_in / 1_000_000
    cost_out = output_tokens * p_out / 1_000_000
    cost_usd = cost_in + cost_out
    cost_eur = cost_usd / eur_usd_rate

    calculation = (
        f"Input: {input_tokens} tokens × ${p_in}/1M = ${cost_in:.6f}\n"
        f"Output: {output_tokens} tokens × ${p_out}/1M = ${cost_out:.6f}\n"
        f"Total: ${cost_usd:.6f} ÷ {eur_usd_rate} USD/EUR = €{cost_eur:.6f}\n"
        f"(Anthropic list price for {model}, checked {PRICES_CHECKED_ON})"
    )
    return CostBreakdown(
        model=model, input_tokens=input_tokens, output_tokens=output_tokens,
        price_in_usd_per_mtok=p_in, price_out_usd_per_mtok=p_out,
        eur_usd_rate=eur_usd_rate, cost_usd=cost_usd, cost_eur=cost_eur,
        calculation=calculation,
    )
