"""Smoke test for the Streamlit dashboard using st.testing.AppTest.

Runs the real script in Streamlit's simulated runtime — no browser, no
mocked streamlit module — and asserts the app boots cleanly. This
replaces the retired v1 test (legacy/test_dashboard_v1_summary.py),
which faked the entire streamlit module.
"""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

DASHBOARD = Path(__file__).resolve().parents[1] / "ui" / "dashboard.py"


@pytest.fixture
def isolated_learning(monkeypatch, tmp_path):
    """Keep chat AppTests hermetic: temp learner DB, stubbed logger, no LLM.

    AppTest runs the script in-process, so the lazy `from x import y` calls
    inside the chat path resolve to these patched module attributes.
    """
    from orchestration.plan_learner import PlanLearner

    test_learner = PlanLearner(db_path=tmp_path / "learning.db")
    monkeypatch.setattr("orchestration.plan_learner.get_learner",
                        lambda: test_learner)

    il = MagicMock()
    il.log.return_value = 1
    monkeypatch.setattr("llm_learning.interaction_logger.get_interaction_logger",
                        lambda: il)

    # cascade_execute resolves get_artifact_store from the package namespace
    monkeypatch.setattr("orchestration.get_artifact_store", lambda: MagicMock())

    monkeypatch.setattr("llm_manager.llm_interface.get_llm_completion",
                        lambda *a, **k: "")
    monkeypatch.setattr("llm_manager.llm_interface.is_llm_available",
                        lambda: False)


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


def _chat_apptest(df: pd.DataFrame) -> AppTest:
    at = AppTest.from_file(str(DASHBOARD), default_timeout=120)
    at.session_state["data"] = df
    at.session_state["page"] = "chat"
    return at


_DF = pd.DataFrame({
    "Sales": [100.0, 6000.0, None, 8000.0],
    "Region": ["North", "South", "East", "West"],
})


def test_chat_keyword_rung_answers_faq(isolated_learning):
    """FAQ-shaped question is answered by the deterministic keyword rung."""
    at = _chat_apptest(_DF)
    at.run()
    at.chat_input[0].set_value("Which columns have missing values?").run()
    assert not at.exception, f"Chat raised: {at.exception}"

    history = at.session_state["chat_history"]
    assert history[-1]["role"] == "assistant"
    assert history[-1]["source"] == "keyword"
    assert "Sales" in history[-1]["content"]


def test_chat_actionable_query_routes_to_planner(isolated_learning):
    """An actionable query bypasses the keyword rung and hits the planner."""
    at = _chat_apptest(_DF)
    at.run()
    at.chat_input[0].set_value("Filter rows where Sales greater than 5000").run()
    assert not at.exception, f"Chat raised: {at.exception}"

    history = at.session_state["chat_history"]
    assert history[-1]["role"] == "assistant"
    assert history[-1]["source"] == "planner"
    assert history[-1]["plan_type"] in ("template", "learned")
    assert history[-1]["intent"] == "filter"
    # Filtered result frame is attached for rendering
    assert isinstance(history[-1].get("data"), pd.DataFrame) or history[-1]["content"]
