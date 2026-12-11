"""Field-level accuracy against data/ground_truth.json."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


def normalize_text(s: str) -> str:
    """Uppercase, strip accents and punctuation, collapse whitespace."""
    s = unicodedata.normalize("NFD", s.upper())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_match(field: str, predicted: str, accepted: list[str]) -> bool:
    if field in ("supply_number", "postal_code"):
        digits = re.sub(r"\D", "", predicted)
        return any(digits == re.sub(r"\D", "", a) for a in accepted)
    return any(normalize_text(predicted) == normalize_text(a) for a in accepted)


def load_ground_truth(path: str | Path = "data/ground_truth.json") -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def score(results: dict[str, dict], truth: dict) -> dict:
    per_field: dict[str, list[bool]] = {}
    errors: list[dict] = []
    for fname, predicted in results.items():
        if fname not in truth:
            continue
        for field, accepted in truth[fname].items():
            if field.startswith("_"):
                continue
            ok = is_match(field, predicted.get(field, ""), accepted)
            per_field.setdefault(field, []).append(ok)
            if not ok:
                errors.append({"file": fname, "field": field,
                               "predicted": predicted.get(field, ""), "expected": accepted})
    total = [ok for oks in per_field.values() for ok in oks]
    return {
        "field_accuracy": {f: f"{sum(v)}/{len(v)}" for f, v in per_field.items()},
        "overall_accuracy": round(sum(total) / len(total), 3) if total else None,
        "errors": errors,
    }
