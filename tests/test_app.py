"""UI smoke test: upload -> form -> correction -> submit, with a fake model."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import bill_extractor.extractor as ex
from bill_extractor.config import Settings

from .test_core import FakeMessages

ROOT = Path(__file__).parent.parent


@pytest.mark.skipif(not (ROOT / "samples" / "logariasmos_2.pdf").exists(), reason="no samples")
def test_app_flow(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    real = ex.extract_bill

    def fake_extract(data, filename, settings=None, client=None):
        return real(data, filename, settings=Settings(model="claude-haiku-5-5"),
                    client=SimpleNamespace(messages=FakeMessages()))

    monkeypatch.setattr(ex, "extract_bill", fake_extract)
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    pdf = (ROOT / "samples" / "logariasmos_2.pdf").read_bytes()
    at.file_uploader[0].upload("logariasmos_2.pdf", pdf, "application/pdf").run()

    assert not at.error
    assert at.text_input[1].value == "ΣΜΥΡΝΗΣ 22"

    at.text_input[1].set_value("ΣΜΥΡΝΗΣ 22Α")
    at.button[0].click().run()
    assert at.success

    [saved] = list((tmp_path / "submissions").glob("*.json"))
    assert json.loads(saved.read_text())["corrected_fields"] == ["street_address"]
