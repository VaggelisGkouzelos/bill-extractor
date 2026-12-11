"""Run extraction on every bill in samples/ and write results/results_<model>.json.

Usage:
    python run_batch.py
    python run_batch.py --model claude-sonnet-5-5
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

from bill_extractor.config import get_settings
from bill_extractor.evaluation import load_ground_truth, score
from bill_extractor.extractor import ExtractionError, extract_bill
from bill_extractor.preprocessing import SUPPORTED_EXTENSIONS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="π.χ. claude-haiku-5-5 ή claude-sonnet-5-5")
    parser.add_argument("--effort", help="low / medium / high")
    parser.add_argument("--samples", default="samples")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    settings = get_settings()
    if args.model:
        settings = replace(settings, model=args.model)
    if args.effort:
        settings = replace(settings, effort=args.effort)

    files = sorted(p for p in Path(args.samples).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        raise SystemExit(f"Δεν βρέθηκαν αρχεία στο {args.samples}/")

    bills: dict[str, dict] = {}
    for path in files:
        print(f"→ {path.name} ...", end=" ", flush=True)
        try:
            result = extract_bill(path.read_bytes(), path.name, settings=settings)
        except ExtractionError as exc:
            print(f"ΣΦΑΛΜΑ: {exc}")
            bills[path.name] = {"error": str(exc)}
            continue
        bills[path.name] = result.to_dict()
        m = bills[path.name]["metrics"]
        print(f"{m['api_latency_s']:.2f}s, {m['input_tokens']} in / {m['output_tokens']} out, €{m['cost_eur']:.5f}")

    ok = {k: v for k, v in bills.items() if "error" not in v}
    predicted = {k: {f: d["value"] for f, d in v["fields"].items()} for k, v in ok.items()}
    evaluation = score(predicted, load_ground_truth())

    latencies = [v["metrics"]["api_latency_s"] for v in ok.values()]
    costs = [v["metrics"]["cost_eur"] for v in ok.values()]
    summary = {
        "model": settings.model,
        "effort": settings.effort,
        "n_bills": len(files),
        "n_failed": len(files) - len(ok),
        "mean_api_latency_s": round(statistics.mean(latencies), 3) if latencies else None,
        "max_api_latency_s": round(max(latencies), 3) if latencies else None,
        "mean_cost_eur": round(statistics.mean(costs), 6) if costs else None,
        "total_cost_eur": round(sum(costs), 6),
        "evaluation": evaluation,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"results_{settings.model}.json"
    out_path.write_text(
        json.dumps({"summary": summary, "bills": bills}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nΑκρίβεια ανά πεδίο:", evaluation["field_accuracy"])
    print("Συνολική ακρίβεια:", evaluation["overall_accuracy"])
    for err in evaluation["errors"]:
        print(f"  ✗ {err['file']} / {err['field']}: «{err['predicted']}» αντί για {err['expected']}")
    print(f"\nΑποθηκεύτηκε: {out_path}")


if __name__ == "__main__":
    main()
