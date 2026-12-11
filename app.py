"""Streamlit UI: upload a bill, review the pre-filled form, correct and submit.

Run with: streamlit run app.py
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
from datetime import date, datetime
from pathlib import Path

import streamlit as st

from bill_extractor.config import get_settings
from bill_extractor.extractor import ExtractionError, extract_bill
from bill_extractor.preprocessing import UnsupportedFileError, prepare_file
from bill_extractor.schema import FORM_FIELDS

SUBMISSIONS_DIR = Path("submissions")
SAMPLES_DIR = Path("samples")
MAX_EXTRACTIONS_PER_SESSION = 20
DAILY_EXTRACTION_LIMIT = int(os.getenv("DAILY_EXTRACTION_LIMIT", "200"))


@st.cache_resource
def _daily_counter() -> dict:
    """Process-wide counter shared by all visitors (resets on app restart)."""
    return {"day": date.today(), "count": 0, "lock": threading.Lock()}


def _reserve_daily_slot() -> bool:
    """Cost guardrail for a public demo: cap model calls per day across all users."""
    c = _daily_counter()
    with c["lock"]:
        if c["day"] != date.today():
            c["day"], c["count"] = date.today(), 0
        if c["count"] >= DAILY_EXTRACTION_LIMIT:
            return False
        c["count"] += 1
        return True

st.set_page_config(page_title="Λογαριασμός → Φόρμα", layout="wide")
settings = get_settings()

st.title("Συμπλήρωση φόρμας από λογαριασμό ρεύματος")
st.caption(f"Μοντέλο: {settings.model} · effort: {settings.effort}")

# Public demo protection: if APP_ACCESS_CODE is set, ask for it before any paid call.
access_code = os.getenv("APP_ACCESS_CODE")
if access_code and not st.session_state.get("authorized"):
    entered = st.text_input("Κωδικός πρόσβασης", type="password")
    if entered and hmac.compare_digest(entered, access_code):
        st.session_state["authorized"] = True
        st.rerun()
    elif entered:
        st.error("Λάθος κωδικός.")
    st.stop()

st.info("Demo: δοκιμάστε με τους λογαριασμούς της άσκησης ή με δικά σας δοκιμαστικά αρχεία. "
        "Μην ανεβάζετε πραγματικούς λογαριασμούς με προσωπικά δεδομένα.")

samples = sorted(SAMPLES_DIR.glob("*.pdf")) if SAMPLES_DIR.exists() else []
source = st.radio("Πηγή", ["Δείγμα της άσκησης", "Ανέβασμα αρχείου"], horizontal=True,
                  label_visibility="collapsed") if samples else "Ανέβασμα αρχείου"

if source == "Δείγμα της άσκησης":
    choice = st.selectbox("Λογαριασμός", [p.name for p in samples], index=None,
                          placeholder="Διάλεξε λογαριασμό")
    if choice is None:
        st.stop()
    data, filename = (SAMPLES_DIR / choice).read_bytes(), choice
else:
    uploaded = st.file_uploader("Ανέβασε λογαριασμό (PDF, JPG ή PNG)", type=["pdf", "jpg", "jpeg", "png"])
    if uploaded is None:
        st.stop()
    data, filename = uploaded.getvalue(), uploaded.name

file_id = hashlib.sha256(data).hexdigest()[:16]

# Streamlit reruns the script on every interaction; cache the result per file
# so that editing the form does not trigger a new (paid) model call.
if st.session_state.get("file_id") != file_id:
    if st.session_state.get("n_extractions", 0) >= MAX_EXTRACTIONS_PER_SESSION:
        st.warning("Έφτασες το όριο εξαγωγών για αυτή την επίσκεψη.")
        st.stop()
    if not _reserve_daily_slot():
        st.warning("Η εφαρμογή έφτασε το ημερήσιο όριο εξαγωγών. Δοκίμασε ξανά αύριο.")
        st.stop()
    try:
        with st.spinner("Διαβάζω τον λογαριασμό..."):
            result = extract_bill(data, filename, settings=settings)
    except (UnsupportedFileError, ExtractionError) as exc:
        st.error(str(exc))
        st.stop()
    st.session_state["file_id"] = file_id
    st.session_state["result"] = result
    st.session_state["n_extractions"] = st.session_state.get("n_extractions", 0) + 1

result = st.session_state["result"]

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Ο λογαριασμός")
    pages = prepare_file(data, filename, settings.max_pages,
                         settings.max_image_edge, settings.image_token_budget)
    for i, img in enumerate(pages):
        st.image(img.jpeg_bytes, caption=f"Σελίδα {i + 1}", width="stretch")

with right:
    st.subheader("Η φόρμα")
    st.write("Έλεγξε τα στοιχεία. Τα πεδία με ⚠️ ή ❗ χρειάζονται προσοχή.")

    for w in result.raw.warnings:
        st.warning(w)

    with st.form("bill_form"):
        values: dict[str, str] = {}
        for name, label in FORM_FIELDS.items():
            fr = result.fields[name]
            badge = "✅" if not fr.needs_review else ("❗" if fr.confidence == "low" else "⚠️")
            help_text = f"Πηγή: {fr.source}"
            if fr.issues:
                help_text += "\n\n" + "\n".join(fr.issues)
            values[name] = st.text_input(
                f"{badge} {label}", value=fr.value, help=help_text, key=f"{file_id}_{name}"
            )
            for issue in fr.issues:
                st.caption(f"↳ {issue}")
        submitted = st.form_submit_button("Υποβολή", type="primary")

    if submitted:
        missing = [FORM_FIELDS[n] for n, v in values.items() if not v.strip()]
        if missing:
            st.error("Συμπλήρωσε: " + ", ".join(missing))
        else:
            corrected = [n for n, v in values.items() if v.strip() != result.fields[n].value]
            record = {
                "submitted_at": datetime.now().isoformat(timespec="seconds"),
                "file_name": filename,
                "file_sha256_16": file_id,
                "final_form": {n: v.strip() for n, v in values.items()},
                "corrected_fields": corrected,
                "extraction": result.to_dict(),
            }
            SUBMISSIONS_DIR.mkdir(exist_ok=True)
            out = SUBMISSIONS_DIR / f"{record['submitted_at'].replace(':', '-')}_{file_id}.json"
            out.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            st.success(f"Η φόρμα υποβλήθηκε. Διορθώθηκαν: {len(corrected)} πεδία.")
            st.json(record["final_form"])

    with st.expander("Μετρήσεις κλήσης (χρόνος, tokens, κόστος)"):
        c = result.cost
        st.metric("Χρόνος απόκρισης μοντέλου", f"{result.api_latency_s:.2f} s")
        st.write(f"Σελίδες που στάλθηκαν: {result.n_pages} · Συνολικός χρόνος: {result.total_s:.2f} s")
        st.write(f"Tokens: {c.input_tokens} είσοδος / {c.output_tokens} έξοδος")
        st.code(c.calculation, language=None)
