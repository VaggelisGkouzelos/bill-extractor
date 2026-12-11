"""Offline tests for the degradations and the stress-test scoring (no API calls)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from bill_extractor.augment import VARIANTS, exif_rotated_jpeg
from bill_extractor.config import Settings
from bill_extractor.evaluation import load_ground_truth
from bill_extractor.preprocessing import prepare_file

from .test_core import FakeMessages

ROOT = Path(__file__).parent.parent
SAMPLES = ROOT / "samples"


@pytest.fixture(scope="module")
def page():
    img = Image.new("RGB", (600, 850), "white")
    img.paste((30, 30, 120), (40, 40, 560, 120))  # a dark header block
    return img


@pytest.mark.parametrize("name", list(VARIANTS))
def test_every_variant_returns_rgb_image(page, name):
    out = VARIANTS[name](page.copy())
    assert out.mode == "RGB" and out.width > 0 and out.height > 0
    if name != "clean":
        assert out.tobytes() != page.tobytes()


def test_exif_rotation_is_undone_by_preprocessing(page):
    [img] = prepare_file(exif_rotated_jpeg(page), "photo.jpg")
    assert img.height > img.width  # portrait again, as the user saw it


@pytest.mark.skipif(not SAMPLES.exists(), reason="no samples")
def test_stress_scoring_with_fake_client(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    import stress_test

    cases = [c for c in stress_test.build_cases(SAMPLES, tmp_path) if c["bill"] == "logariasmos_2.pdf"]
    assert len(cases) == len(VARIANTS) + 1  # + exif_rotated

    fake = SimpleNamespace(messages=FakeMessages())
    rows = [stress_test.run_case(c, load_ground_truth(), Settings(model="claude-haiku-5-5"), fake)
            for c in cases[:3]]
    assert all(r["n_correct"] == 5 and r["n_silent_errors"] == 0 for r in rows)

    summary, table = stress_test.summarize(rows, [r["variant"] for r in rows], ["logariasmos_2.pdf"])
    assert summary["field_accuracy"] == 1.0
    assert "| clean |" in table
