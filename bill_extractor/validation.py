"""Deterministic validation and normalization of extracted fields."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema import FORM_FIELDS, BillExtraction, ExtractedField

_CONF_ORDER = {"low": 0, "medium": 1, "high": 2}


@dataclass
class FieldResult:
    value: str
    raw_value: str | None
    confidence: str
    source: str
    issues: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        return self.confidence != "high" or bool(self.issues)


def _cap(conf: str, at_most: str) -> str:
    return conf if _CONF_ORDER[conf] <= _CONF_ORDER[at_most] else at_most


def _clean_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def normalize_postal_code(raw: str) -> tuple[str, list[str]]:
    digits = re.sub(r"\D", "", raw)
    issues: list[str] = []
    if len(digits) != 5:
        issues.append(f"Ο ΤΚ πρέπει να έχει 5 ψηφία (βρέθηκαν {len(digits)}).")
        return _clean_spaces(raw), issues
    if digits[0] == "0":
        issues.append("Ελληνικός ΤΚ δεν ξεκινά από 0.")
    return digits, issues


def normalize_supply_number(raw: str) -> tuple[str, list[str]]:
    """Format as 'X XXXXXXXX-XX X' (12 digits) or 'X XXXXXXXX-XX' (11 digits).

    The check digit is never inferred; an 11-digit number is flagged for review.
    """
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 12:
        return f"{digits[0]} {digits[1:9]}-{digits[9:11]} {digits[11]}", []
    if len(digits) == 11:
        return (
            f"{digits[0]} {digits[1:9]}-{digits[9:11]}",
            ["Ο αριθμός παροχής έχει 11 ψηφία: πιθανώς λείπει το τελευταίο ψηφίο ελέγχου. Επιβεβαίωσε."],
        )
    return _clean_spaces(raw), [
        f"Ο αριθμός παροχής συνήθως έχει 11-12 ψηφία (βρέθηκαν {len(digits)}). Ίσως είναι άλλος αριθμός (π.χ. μετρητή)."
    ]


def _check_field(name: str, f: ExtractedField) -> FieldResult:
    raw = f.value
    if raw is None or not raw.strip():
        return FieldResult(
            value="", raw_value=raw, confidence="low", source=f.source,
            issues=["Δεν βρέθηκε στον λογαριασμό: συμπλήρωσέ το χειροκίνητα."],
        )

    conf = f.confidence
    issues: list[str] = []

    if name == "postal_code":
        value, issues = normalize_postal_code(raw)
    elif name == "supply_number":
        value, issues = normalize_supply_number(raw)
    elif name == "street_address":
        value = _clean_spaces(raw)
        if not re.search(r"\d", value):
            issues.append("Η διεύθυνση δεν περιέχει αριθμό: έλεγξέ την.")
    else:
        value = _clean_spaces(raw)

    if issues:
        conf = _cap(conf, "medium")
    return FieldResult(value=value, raw_value=raw, confidence=conf, source=f.source, issues=issues)


def validate_extraction(ex: BillExtraction) -> dict[str, FieldResult]:
    return {name: _check_field(name, getattr(ex, name)) for name in FORM_FIELDS}
