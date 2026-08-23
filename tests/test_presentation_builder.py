"""Tests for reports.presentation_builder (P2-5, ADR-004)."""
import re

from reports.presentation_builder import build_presentation

_RESULT = {
    "analysis_type": "regression",
    "run_id": "abc123",
    "rows": 300,
    "columns": 4,
    "metrics": {"semantic_merge": {"r2": 0.984, "mape": 3.0, "mae": 1.5}},
    "feature_importance": {"feat_a": 2.98, "feat_b": 0.50, "noise": 0.11},
    "insights": ["Trained regression model on 300 samples"],
}


def _build(**overrides):
    kwargs = {
        "result": _RESULT,
        "claim": "Rates drive churn",
        "audience": "decision_maker",
        "confound_tags": [{"description": "Sales data excludes returns", "severity": "high"}],
        "data_name": "sales.csv",
        "source_ref": "Assay run abc123",
    }
    kwargs.update(overrides)
    return build_presentation(**kwargs)


def test_output_is_complete_html_document():
    html_out = _build()
    assert html_out.startswith("<!DOCTYPE html>")
    assert "</html>" in html_out


def test_self_contained_no_external_resources():
    html_out = _build()
    assert "<script" not in html_out.lower()
    assert not re.search(r'src\s*=\s*["\']https?://', html_out)
    assert not re.search(r'href\s*=\s*["\']https?://', html_out)


def test_contains_thesis_evidence_chart_and_confound():
    html_out = _build()
    assert "Rates drive churn" in html_out          # thesis (deterministic fallback)
    assert "0.984" in html_out                      # evidence: R²
    assert "feat_a" in html_out                     # chart: top driver bar
    assert "bar-fill" in html_out                   # CSS chart markup
    assert "Sales data excludes returns" in html_out  # confound note


def test_missing_confounds_stated_honestly():
    html_out = _build(confound_tags=[])
    assert "No confounds were recorded" in html_out
    assert "not evidence" in html_out


def test_no_llm_is_disclosed():
    # Repo conftest stubs the LLM to "" — the deterministic path must say so
    html_out = _build()
    assert "without an LLM" in html_out


def test_user_input_is_escaped():
    html_out = _build(claim='<script>alert("x")</script>')
    assert "<script>alert" not in html_out
    assert "&lt;script&gt;" in html_out


def test_invalid_audience_falls_back():
    html_out = _build(audience="alien")
    assert "collaborator" in html_out.lower()
