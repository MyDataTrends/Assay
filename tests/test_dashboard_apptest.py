"""Smoke test for the Streamlit dashboard using st.testing.AppTest.

Runs the real script in Streamlit's simulated runtime — no browser, no
mocked streamlit module — and asserts the app boots cleanly. This
replaces the retired v1 test (legacy/test_dashboard_v1_summary.py),
which faked the entire streamlit module.
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "ui" / "dashboard.py"


def test_dashboard_boots_without_exception():
    at = AppTest.from_file(str(DASHBOARD), default_timeout=60)
    at.run()
    assert not at.exception, f"Dashboard raised on boot: {at.exception}"


def test_home_page_renders_upload_flow():
    at = AppTest.from_file(str(DASHBOARD), default_timeout=60)
    at.run()
    # Home page hero + sample-data buttons should be present
    body_text = " ".join(md.value for md in at.markdown)
    assert "Welcome to Assay" in body_text
    sample_buttons = [b for b in at.button if b.label.startswith("Load ")]
    assert sample_buttons, "Expected sample-dataset buttons on the home page"
