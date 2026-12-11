"""Robustness test: run extraction on degraded photo-like versions of each sample bill.

Each bill's first page is rendered and degraded (tilt, perspective, blur, darkness,
shadow, noise, low resolution, JPEG artefacts, EXIF rotation, a combined phone photo).
Every variant is sent as a single image, the way a user would upload a phone photo.

Usage:
    python stress_test.py
    python stress_test.py --model claude-sonnet-5-5 --workers 4
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import anthropic
import pymupdf
from PIL import Image, ImageDraw, ImageOps

from bill_extractor.augment import VARIANTS, exif_rotated_jpeg, to_jpeg_bytes
from bill_extractor.config import get_settings
from bill_extractor.evaluation import is_match, load_ground_truth
from bill_extractor.extractor import ExtractionError, extract_bill
from bill_extractor.schema import FORM_FIELDS

RENDER_DPI = 200


def first_page(pdf_path: Path) -> Image.Image:
    with pymupdf.open(pdf_path) as doc:
        pix = doc[0].get_pixmap(dpi=RENDER_DPI)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def build_cases(samples: Path, image_dir: Path) -> list[dict]:
    image_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for pdf in sorted(samples.glob("*.pdf")):
        page = first_page(pdf)
        variants = {name: to_jpeg_bytes(fn(page.copy())) for name, fn in VARIANTS.items()}
        variants["exif_rotated"] = exif_rotated_jpeg(page)
        for name, data in variants.items():
            preview = image_dir / f"{pdf.stem}__{name}.jpg"
            preview.write_bytes(data)
            cases.append({"bill": pdf.name, "variant": name, "data": data, "filename": preview.name})
    return cases


def save_preview_grid(cases: list[dict], bill: str, path: Path, cols: int = 7, cell: int = 300) -> None:
    tiles = []
    for c in (c for c in cases if c["bill"] == bill):
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(c["data"])))
        img.thumbnail((cell - 10, int(cell * 1.4) - 30))
        tiles.append((c["variant"], img))
    rows = -(-len(tiles) // cols)
    grid = Image.new("RGB", (cols * cell, rows * int(cell * 1.4)), "white")
    draw = ImageDraw.Draw(grid)
    for i, (name, img) in enumerate(tiles):
        x, y = (i % cols) * cell, (i // cols) * int(cell * 1.4)
        grid.paste(img, (x + 5, y + 5))
        draw.text((x + 8, y + int(cell * 1.4) - 22), name, fill=(0, 0, 0))
    grid.save(path, quality=80)


def run_case(case: dict, truth: dict, settings, client) -> dict:
    try:
        res = extract_bill(case["data"], case["filename"], settings=settings, client=client)
    except ExtractionError as exc:
        return {"bill": case["bill"], "variant": case["variant"], "error": str(exc)}
    expected = truth[case["bill"]]
    fields = {}
    for name in FORM_FIELDS:
        value = res.fields[name].value
        fields[name] = {
            "value": value,
            "correct": is_match(name, value, expected[name]),
            "flagged": res.fields[name].needs_review,
        }
    return {
        "bill": case["bill"],
        "variant": case["variant"],
        "fields": fields,
        "n_correct": sum(f["correct"] for f in fields.values()),
        # A wrong value the UI did NOT flag is the dangerous case: the user may not notice it.
        "n_silent_errors": sum(not f["correct"] and not f["flagged"] for f in fields.values()),
        "api_latency_s": round(res.api_latency_s, 3),
        "input_tokens": res.cost.input_tokens,
        "output_tokens": res.cost.output_tokens,
        "cost_eur": round(res.cost.cost_eur, 6),
    }


def summarize(rows: list[dict], variants: list[str], bills: list[str]) -> tuple[dict, str]:
    ok = [r for r in rows if "error" not in r]
    per_variant = {}
    for v in variants:
        vr = [r for r in ok if r["variant"] == v]
        n = 5 * len(vr)
        per_variant[v] = {
            "correct": sum(r["n_correct"] for r in vr),
            "total": n,
            "silent_errors": sum(r["n_silent_errors"] for r in vr),
            "mean_latency_s": round(statistics.mean(r["api_latency_s"] for r in vr), 2) if vr else None,
        }
    total = sum(p["total"] for p in per_variant.values())
    correct = sum(p["correct"] for p in per_variant.values())
    summary = {
        "n_cases": len(rows),
        "n_failed_calls": len(rows) - len(ok),
        "field_accuracy": round(correct / total, 3) if total else None,
        "silent_errors": sum(p["silent_errors"] for p in per_variant.values()),
        "total_cost_eur": round(sum(r["cost_eur"] for r in ok), 4),
        "per_variant": per_variant,
    }

    lines = ["| Παραλλαγή | " + " | ".join(Path(b).stem for b in bills) + " | Σύνολο | Σιωπηλά λάθη |",
             "|---" * (len(bills) + 3) + "|"]
    for v in variants:
        cells = []
        for b in bills:
            r = next((x for x in rows if x["bill"] == b and x["variant"] == v), None)
            if r is None or "error" in r:
                cells.append("σφάλμα")
            else:
                wrong = [FORM_FIELDS[k] for k, f in r["fields"].items() if not f["correct"]]
                cells.append(f"{r['n_correct']}/5" + (f" ({', '.join(wrong)})" if wrong else ""))
        p = per_variant[v]
        lines.append(f"| {v} | " + " | ".join(cells) + f" | {p['correct']}/{p['total']} | {p['silent_errors']} |")
    return summary, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--samples", default="samples")
    parser.add_argument("--out", default="results")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    settings = get_settings()
    if args.model:
        settings = replace(settings, model=args.model)

    out_dir = Path(args.out)
    cases = build_cases(Path(args.samples), out_dir / "stress_images")
    save_preview_grid(cases, cases[0]["bill"], out_dir / "stress_preview.jpg")
    truth = load_ground_truth()
    client = anthropic.Anthropic(timeout=settings.timeout_s, max_retries=settings.max_retries)

    print(f"{len(cases)} περιπτώσεις με {settings.model}, {args.workers} παράλληλα...")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda c: run_case(c, truth, settings, client), cases))

    variants = list(dict.fromkeys(c["variant"] for c in cases))
    bills = list(dict.fromkeys(c["bill"] for c in cases))
    summary, table = summarize(rows, variants, bills)

    json_path = out_dir / f"stress_{settings.model}.json"
    json_path.write_text(json.dumps({"summary": summary, "cases": rows}, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    md_path = out_dir / f"stress_{settings.model}.md"
    md_path.write_text(table + "\n", encoding="utf-8")

    print("\n" + table)
    print(f"\nΑκρίβεια πεδίων: {summary['field_accuracy']} · "
          f"Σιωπηλά λάθη: {summary['silent_errors']} · "
          f"Αποτυχημένες κλήσεις: {summary['n_failed_calls']} · "
          f"Κόστος: €{summary['total_cost_eur']}")
    print(f"Αποθηκεύτηκε: {json_path}, {md_path}")


if __name__ == "__main__":
    main()
