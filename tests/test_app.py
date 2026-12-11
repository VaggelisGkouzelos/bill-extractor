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


def _fake(monkeypatch):
    real = ex.extract_bill

    def fake_extract(data, filename, settings=None, client=None):
        return real(data, filename, settings=Settings(model="claude-haiku-5-5"),
                    client=SimpleNamespace(messages=FakeMessages()))

    monkeypatch.setattr(ex, "extract_bill", fake_extract)


@pytest.mark.skipif(not (ROOT / "samples").exists(), reason="no samples")
def test_sample_picker(monkeypatch, tmp_path):
    import shutil
    from streamlit.testing.v1 import AppTest

    _fake(monkeypatch)
    shutil.copytree(ROOT / "samples", tmp_path / "samples")
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.selectbox[0].set_value("logariasmos_2.pdf").run()
    assert not at.error
    assert at.text_input[1].value == "ΣΜΥΡΝΗΣ 22"


def test_access_code_gate(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    _fake(monkeypatch)
    monkeypatch.setenv("APP_ACCESS_CODE", "secret-123")
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert len(at.file_uploader) == 0          # nothing usable before the code
    at.text_input[0].set_value("wrong").run()
    assert at.error
    at.text_input[0].set_value("secret-123").run()
    assert len(at.file_uploader) == 1


@pytest.mark.skipif(not (ROOT / "samples").exists(), reason="no samples")
def test_daily_limit(monkeypatch, tmp_path):
    import shutil
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    _fake(monkeypatch)
    st.cache_resource.clear()
    monkeypatch.setenv("DAILY_EXTRACTION_LIMIT", "1")
    shutil.copytree(ROOT / "samples", tmp_path / "samples")
    monkeypatch.chdir(tmp_path)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    at.selectbox[0].set_value("logariasmos_1.pdf").run()
    assert not at.warning or "ημερήσιο" not in at.warning[0].value
    at.selectbox[0].set_value("logariasmos_2.pdf").run()
    assert any("ημερήσιο όριο" in w.value for w in at.warning)
    st.cache_resource.clear()
