"""Extraction pipeline: preprocess -> model call -> validation -> cost."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass

import anthropic

from .config import Settings, get_settings
from .preprocessing import prepare_file
from .pricing import CostBreakdown, compute_cost
from .prompts import SYSTEM_PROMPT, USER_PROMPT
from .schema import BillExtraction
from .validation import FieldResult, validate_extraction


class ExtractionError(RuntimeError):
    pass


@dataclass
class ExtractionResult:
    fields: dict[str, FieldResult]
    raw: BillExtraction
    model: str
    n_pages: int
    preprocess_s: float
    api_latency_s: float
    total_s: float
    cost: CostBreakdown

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "n_pages": self.n_pages,
            "fields": {k: asdict(v) for k, v in self.fields.items()},
            "provider": self.raw.provider,
            "warnings": self.raw.warnings,
            "metrics": {
                "preprocess_s": round(self.preprocess_s, 3),
                "api_latency_s": round(self.api_latency_s, 3),
                "total_s": round(self.total_s, 3),
                "input_tokens": self.cost.input_tokens,
                "output_tokens": self.cost.output_tokens,
                "cost_usd": round(self.cost.cost_usd, 6),
                "cost_eur": round(self.cost.cost_eur, 6),
                "cost_calculation": self.cost.calculation,
            },
        }


def _build_messages(images) -> list[dict]:
    content: list[dict] = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img.base64}}
        for img in images
    ]
    content.append({"type": "text", "text": USER_PROMPT.format(n_pages=len(images))})
    return [{"role": "user", "content": content}]


def extract_bill(
    data: bytes,
    filename: str,
    settings: Settings | None = None,
    client: anthropic.Anthropic | None = None,
) -> ExtractionResult:
    settings = settings or get_settings()
    t0 = time.perf_counter()

    images = prepare_file(
        data, filename, settings.max_pages, settings.max_image_edge, settings.image_token_budget
    )
    t1 = time.perf_counter()

    if client is None and not os.getenv("ANTHROPIC_API_KEY"):
        raise ExtractionError(
            "Λείπει το ANTHROPIC_API_KEY. Αντέγραψε το .env.example σε .env και βάλε το κλειδί σου."
        )
    client = client or anthropic.Anthropic(timeout=settings.timeout_s, max_retries=settings.max_retries)

    kwargs: dict = dict(
        model=settings.model,
        max_tokens=settings.max_tokens,
        system=SYSTEM_PROMPT,
        messages=_build_messages(images),
        output_format=BillExtraction,
        output_config={"effort": settings.effort},
    )
    if settings.disable_thinking:
        kwargs["thinking"] = {"type": "disabled"}

    try:
        response = client.messages.parse(**kwargs)
    except anthropic.AuthenticationError as exc:
        raise ExtractionError("Μη έγκυρο κλειδί API (ANTHROPIC_API_KEY).") from exc
    except anthropic.RateLimitError as exc:
        raise ExtractionError("Υπερβολικά πολλά αιτήματα (rate limit). Δοκίμασε σε λίγο.") from exc
    except anthropic.APITimeoutError as exc:
        raise ExtractionError("Το μοντέλο άργησε να απαντήσει (timeout). Δοκίμασε ξανά.") from exc
    except anthropic.APIConnectionError as exc:
        raise ExtractionError("Δεν υπάρχει σύνδεση με το API.") from exc
    except anthropic.APIStatusError as exc:
        raise ExtractionError(f"Σφάλμα API ({exc.status_code}): {exc.message}") from exc
    t2 = time.perf_counter()

    extraction = response.parsed_output
    if extraction is None:  # e.g. stop_reason == "max_tokens" or a refusal
        raise ExtractionError(
            f"Το μοντέλο δεν επέστρεψε έγκυρα δεδομένα (stop_reason={response.stop_reason})."
        )

    fields = validate_extraction(extraction)
    cost = compute_cost(
        settings.model, response.usage.input_tokens, response.usage.output_tokens, settings.eur_usd_rate
    )
    t3 = time.perf_counter()

    return ExtractionResult(
        fields=fields,
        raw=extraction,
        model=settings.model,
        n_pages=len(images),
        preprocess_s=t1 - t0,
        api_latency_s=t2 - t1,
        total_s=t3 - t0,
        cost=cost,
    )
