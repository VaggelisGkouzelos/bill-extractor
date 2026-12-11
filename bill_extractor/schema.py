"""Structured output schema returned by the model."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["high", "medium", "low"]


class ExtractedField(BaseModel):
    value: str | None = Field(
        description="Value exactly as printed on the bill, or null if missing or illegible. Do not guess."
    )
    confidence: Confidence = Field(
        description=(
            "high: clearly printed under an unambiguous label. "
            "medium: ambiguous (e.g. two candidate addresses) or hard to read. "
            "low: not found or a guess."
        )
    )
    source: str = Field(description="Short name of the bill label/section the value came from.")


class BillExtraction(BaseModel):
    full_name: ExtractedField = Field(description="Account holder's full name (customer, not supplier).")
    street_address: ExtractedField = Field(
        description="Street and number of the SUPPLY POINT (property/meter), without postal code or city."
    )
    postal_code: ExtractedField = Field(description="Postal code of the supply point.")
    city: ExtractedField = Field(description="City or municipality of the supply point.")
    supply_number: ExtractedField = Field(
        description="ΔΕΔΔΗΕ supply number (Αριθμός Παροχής). Not the meter, contract or customer number."
    )
    provider: str | None = Field(description="Electricity supplier that issued the bill, or null.")
    warnings: list[str] = Field(
        description="Short notes on ambiguities the user should check. Empty list if none."
    )


FORM_FIELDS: dict[str, str] = {
    "full_name": "Ονοματεπώνυμο",
    "street_address": "Διεύθυνση",
    "postal_code": "ΤΚ",
    "city": "Πόλη / Περιοχή",
    "supply_number": "Αριθμός παροχής",
}
