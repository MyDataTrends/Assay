"""End-to-end pipeline guards, using the bundled Telco churn sample.

This dataset is what the dashboard's "Load Telco Churn" button loads, and it
exercises three things a synthetic frame does not: a per-row identifier
column, a categorical (Yes/No) target, and blank numeric strings. All three
silently forced the pipeline into its descriptive fallback.
"""
from pathlib import Path

import pandas as pd
import pytest

from modeling.model_selector import evaluate_model
from orchestration.analyzer_selector_helper import AnalyzerSelector
from preprocessing.llm_preprocessor import score_similarity
from preprocessing.metadata_parser import infer_column_meta

DATASET = Path(__file__).resolve().parents[1] / "datasets" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


@pytest.fixture(scope="module")
def telco():
    if not DATASET.exists():
        pytest.skip("Telco sample dataset not present")
    return pd.read_csv(DATASET)


def test_similarity_scoring_survives_text_columns(telco):
    """Summary vectors carry strings; cosine_similarity needs floats."""
    scores = score_similarity(telco, {"self": telco})
    assert scores[0][0] == "self"
    assert scores[0][1] == pytest.approx(1.0, abs=1e-6)


def test_similarity_scoring_handles_mismatched_shapes(telco):
    """Datasets with different column counts produce different vector sizes."""
    other = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    scores = dict(score_similarity(telco, {"self": telco, "other": other}))
    assert 0.0 <= scores["other"] <= 1.0
    assert scores["self"] > scores["other"]


def test_identifier_columns_excluded_from_features(telco):
    """A per-row ID is highly separable and would dominate importances."""
    meta = infer_column_meta(telco)
    dropped = AnalyzerSelector._identifier_columns(telco, meta, "Churn")
    assert "customerID" in dropped
    # Real categoricals must survive
    assert "Contract" not in dropped
    assert "gender" not in dropped


def test_identifier_exclusion_keeps_the_target(telco):
    meta = infer_column_meta(telco)
    assert "Churn" not in AnalyzerSelector._identifier_columns(telco, meta, "Churn")


def test_evaluate_model_handles_categorical_target():
    """Regression metrics on 'Yes'/'No' hit abs() on a str and killed the run."""
    class YesNoModel:
        def predict(self, X):
            return pd.Series(["Yes", "No", "Yes", "No"])

    X = pd.DataFrame({"f": [1, 2, 3, 4]})
    y = pd.Series(["Yes", "No", "No", "No"])

    metrics = evaluate_model(YesNoModel(), X, y)

    assert metrics["accuracy"] == pytest.approx(0.75)
    for key in ("r2", "mape", "mae", "rmse"):
        assert isinstance(metrics[key], float)


def test_self_merge_is_rejected(telco):
    """The bundled samples double as the enrichment corpus.

    Without this guard, analysing a sample joins it to itself and drags the
    target back in as a _y column — a meaningless near-perfect score.
    """
    from Integration.semantic_merge import _is_self_merge

    assert _is_self_merge(telco, telco.copy()) is True
    # A copy with a couple of extra columns is still the same table
    near = telco.copy()
    near["extra_1"] = 0
    assert _is_self_merge(telco, near) is True


def test_genuine_enrichment_table_is_not_rejected(telco):
    from Integration.semantic_merge import _is_self_merge

    reference = pd.DataFrame({
        "customerID": telco["customerID"].head(10),
        "median_income": range(10),
        "population": range(10),
    })
    assert _is_self_merge(telco, reference) is False


def test_evaluate_model_still_reports_regression_metrics():
    class LinearModel:
        def predict(self, X):
            return pd.Series([1.0, 2.0, 3.0])

    metrics = evaluate_model(LinearModel(), pd.DataFrame({"f": [1, 2, 3]}),
                             pd.Series([1.0, 2.0, 3.0]))
    assert metrics["r2"] == pytest.approx(1.0)
    assert "accuracy" not in metrics  # numeric target is not a classification
