"""Tests for the self-contained HTML report generator."""
import pandas as pd
import pytest

from reports.report_generator import (
    generate_auto_report_bytes,
    generate_html_report,
    generate_results_html,
)


@pytest.fixture
def df():
    return pd.DataFrame({
        "Region": ["North", "South", "North", "West"] * 25,
        "Sales": [100.0, 200.0, None, 400.0] * 25,
        "Units": [1, 2, 3, 4] * 25,
    })


@pytest.fixture
def result():
    return {
        "analysis_type": "regression",
        "metrics": {"r2": 0.82, "rmse": 12.5},
        "modeling_decision": {"reasoning": "Numeric target with strong predictors."},
        "needs_role_review": False,
    }


def test_results_section_uses_result(df, result):
    html = generate_results_html(df, result)
    assert "Executive Summary" in html
    assert "Regression" in html            # analysis type surfaced
    assert "82.0%" in html                 # r2 rendered as score
    assert "Rmse" in html                  # metrics table populated
    assert "Key Findings" in html
    assert "Recommendations" in html


def test_report_is_self_contained_with_figures(df, result):
    report = generate_auto_report_bytes(df, result, title="T").decode("utf-8")
    # Plotly must be inlined, not fetched from a CDN at view time.
    # (The inlined bundle itself mentions cdn.plot.ly, so check the tag.)
    assert 'src="https://cdn.plot.ly' not in report
    assert len(report) > 1_000_000         # inline plotly.js bundle present
    assert "plotly-graph-div" in report    # at least one chart embedded


def test_report_escapes_untrusted_text(df, result):
    chat = [{"role": "user", "content": "<script>alert(1)</script>"}]
    html = generate_html_report(
        df, result, figures=None, chat_history=chat,
        title="<img src=x onerror=alert(1)>",
    )
    assert "<script>alert(1)</script>" not in html
    assert "<img src=x" not in html


def test_report_without_result_still_renders(df):
    html = generate_html_report(df, result=None)
    assert "Dataset Overview" in html
    assert "Executive Summary" not in html
