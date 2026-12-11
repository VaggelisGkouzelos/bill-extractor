"""Application settings, read from environment variables with sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# USD per million tokens: list of (max input tokens or None, input price, output price).
# Source: https://platform.claude.com/docs/en/about-claude/pricing
PRICES_USD_PER_MTOK: dict[str, list[tuple[int | None, float, float]]] = {
    "claude-haiku-5-5": [(100_000, 0.10, 0.50), (None, 0.50, 2.50)],
    "claude-sonnet-5-5": [(None, 2.00, 10.00)],
    "claude-opus-5-5": [(None, 4.00, 20.00)],
    "claude-haiku-4-5": [(None, 1.00, 5.00)],
}
PRICES_CHECKED_ON = "2026-12-11"


@dataclass(frozen=True)
class Settings:
    model: str = os.getenv("BILL_MODEL", "claude-haiku-5-5")
    effort: str = os.getenv("BILL_EFFORT", "low")
    disable_thinking: bool = os.getenv("BILL_DISABLE_THINKING", "false").lower() == "true"
    max_pages: int = int(os.getenv("BILL_MAX_PAGES", "2"))
    max_image_edge: int = int(os.getenv("BILL_MAX_IMAGE_EDGE", "1568"))
    # Per-page image token cap documented by Anthropic; larger images are downscaled server-side.
    image_token_budget: int = int(os.getenv("BILL_IMAGE_TOKEN_BUDGET", "1568"))
    eur_usd_rate: float = float(os.getenv("EUR_USD_RATE", "1.0865"))  # USD per 1 EUR
    max_tokens: int = 4096
    timeout_s: float = 60.0
    max_retries: int = 2


def get_settings() -> Settings:
    return Settings()
