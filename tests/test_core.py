"""Offline tests: no API calls."""

import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from bill_extractor.config import Settings
from bill_extractor.evaluation import is_match, normalize_text, score
from bill_extractor.extractor import extract_bill
from bill_extractor.preprocessing import UnsupportedFileError, prepare_file, prepare_path
from bill_extractor.pricing import compute_cost
from bill_extractor.schema import BillExtraction, ExtractedField
from bill_extractor.validation import normalize_postal_code, normalize_supply_number

SAMPLES = Path(__file__).parent.parent / "samples"


# --- normalization ---
@pytest.mark.parametrize("raw,expected", [
    ("1 00527419-03 6", "1 00527419-03 6"),
    ("221849307-02 5", "2 21849307-02 5"),
    ("100527419036", "1 00527419-03 6"),
])
def test_supply_number_12_digits(raw, expected):
    value, issues = normalize_supply_number(raw)
    assert value == expected and issues == []


def test_supply_number_11_digits_is_flagged_not_completed():
    value, issues = normalize_supply_number("1-07214837-09")
    assert value == "1 07214837-09"
    assert issues


def test_supply_number_meter_number_is_flagged():
    _, issues = normalize_supply_number("05283614")  # meter number
    assert issues


def test_postal_code():
    assert normalize_postal_code("113 62") == ("11362", [])
    assert normalize_postal_code("1136")[1]


# --- pricing ---
def test_cost_haiku_low_tier():
    c = compute_cost("claude-haiku-5-5", 4000, 400, eur_usd_rate=1.0)
    assert c.cost_usd == pytest.approx(0.0006)


def test_cost_haiku_high_tier():
    c = compute_cost("claude-haiku-5-5", 200_000, 0, eur_usd_rate=1.0)
    assert c.price_in_usd_per_mtok == 0.50


# --- preprocessing ---
@pytest.mark.skipif(not SAMPLES.exists(), reason="no samples")
def test_pdf_pages_fit_token_budget():
    for pdf in SAMPLES.glob("*.pdf"):
        images = prepare_path(pdf, max_pages=2)
        assert 1 <= len(images) <= 2
        assert all(img.estimated_tokens <= 1568 for img in images)


def test_phone_photo_rotation_and_png_alpha():
    img = Image.new("RGBA", (3000, 4000), (255, 255, 255, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    [out] = prepare_file(buf.getvalue(), "photo.png")
    assert out.estimated_tokens <= 1568
    assert out.jpeg_bytes[:2] == b"\xff\xd8"


def test_rejects_unsupported():
    with pytest.raises(UnsupportedFileError):
        prepare_file(b"hello", "bill.docx")
    with pytest.raises(UnsupportedFileError):
        prepare_file(b"not an image", "bill.jpg")


# --- evaluation ---
def test_normalize_text_ignores_accents_case_punctuation():
    assert normalize_text("Αγ. Ανάργυροι") == normalize_text("ΑΓ.ΑΝΑΡΓΥΡΟΙ")


def test_score():
    truth = {"a.pdf": {"street_address": ["ΣΜΥΡΝΗΣ 22"]}}
    report = score({"a.pdf": {"street_address": "ΣΜΥΡΝΗΣ 14"}}, truth)
    assert report["overall_accuracy"] == 0.0 and report["errors"]
    assert is_match("supply_number", "1 07214837-09", ["1-07214837-09"])


# --- full pipeline with a fake client ---
def _f(v, c="high", s="test"):
    return ExtractedField(value=v, confidence=c, source=s)


class FakeMessages:
    def __init__(self):
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        parsed = BillExtraction(
            full_name=_f("ΚΑΡΑΓΙΑΝΝΗ ΜΑΡΙΑ"),
            street_address=_f("ΣΜΥΡΝΗΣ 22", "medium", "Δ/νση Μετρητή"),
            postal_code=_f("13561"),
            city=_f("ΑΓ.ΑΝΑΡΓΥΡΟΙ"),
            supply_number=_f("1-07214837-09"),
            provider="nrg",
            warnings=["Διαφορετική διεύθυνση αλληλογραφίας (ΣΜΥΡΝΗΣ 14) και παροχής (ΣΜΥΡΝΗΣ 22)."],
        )
        return SimpleNamespace(
            parsed_output=parsed,
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=3500, output_tokens=350),
        )


@pytest.mark.skipif(not (SAMPLES / "logariasmos_2.pdf").exists(), reason="no samples")
def test_pipeline_with_fake_client():
    fake = SimpleNamespace(messages=FakeMessages())
    data = (SAMPLES / "logariasmos_2.pdf").read_bytes()
    res = extract_bill(data, "logariasmos_2.pdf", settings=Settings(model="claude-haiku-5-5"), client=fake)

    sent = fake.messages.kwargs
    assert sent["output_format"] is BillExtraction
    assert sum(1 for b in sent["messages"][0]["content"] if b["type"] == "image") == 2

    assert res.fields["supply_number"].value == "1 07214837-09"
    assert res.fields["supply_number"].needs_review
    assert res.fields["street_address"].needs_review
    assert not res.fields["postal_code"].needs_review
    assert res.cost.cost_usd == pytest.approx(3500 * 0.10 / 1e6 + 350 * 0.50 / 1e6)
    assert res.to_dict()["metrics"]["cost_eur"] > 0
