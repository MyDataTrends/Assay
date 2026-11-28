"""Tests for connectors.registry (P2-4, ADR-001)."""
from unittest.mock import MagicMock

import pandas as pd
import pytest

from connectors.registry import ConnectorRegistry, Dataset, get_connector_registry
from orchestration.persona import PersonaContext


@pytest.fixture
def registry():
    # Real connectors: search() runs offline against their series catalogs
    return ConnectorRegistry()


def test_search_unemployment_rate_finds_fred_unrate(registry):
    hits = registry.search("unemployment rate")
    assert hits, "expected offline catalog hits for 'unemployment rate'"
    top = hits[0]
    assert top.connector_id == "fred"
    assert top.series_id == "UNRATE"
    assert top.dataset_id == "fred:UNRATE"


def test_suggest_fred_for_validator_economic_query(registry):
    persona = PersonaContext(posture="validator", source="declared", confidence=1.0)
    suggestions = registry.suggest(persona, "is unemployment driving my churn thesis?")
    assert suggestions
    assert suggestions[0].connector_id == "fred"
    assert "validator" in suggestions[0].reason


def test_suggest_world_bank_for_explorer_international(registry):
    persona = PersonaContext(posture="explorer", source="inferred", confidence=0.5)
    suggestions = registry.suggest(persona, "compare life expectancy across countries")
    ids = [s.connector_id for s in suggestions]
    assert "world_bank" in ids


def test_suggest_empty_without_signal(registry):
    persona = PersonaContext(posture="storyteller", source="inferred", confidence=0.5)
    suggestions = registry.suggest(persona, "make my slides prettier")
    assert suggestions == []


def test_fetch_routes_to_connector_and_returns_dataframe():
    fake = MagicMock()
    fake.fetch_data.return_value = pd.DataFrame({"date": ["2024-01-01"], "UNRATE": [3.7]})
    registry = ConnectorRegistry(connectors={"fred": fake})

    df = registry.fetch("fred:UNRATE", start_date="2024-01-01")

    fake.fetch_data.assert_called_once_with("UNRATE", start_date="2024-01-01")
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1


def test_fetched_frame_is_planner_ready(isolated_learner):
    """A fetched frame drives a CascadePlanner query end-to-end."""
    from ui.chat_logic import cascade_execute

    fake = MagicMock()
    fake.fetch_data.return_value = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=6, freq="MS"),
        "UNRATE": [3.7, 3.8, 3.9, 3.8, 4.0, 4.1],
    })
    registry = ConnectorRegistry(connectors={"fred": fake})
    df = registry.fetch("fred:UNRATE")

    result = cascade_execute(df, "filter rows where UNRATE greater than 3.8")
    assert result["success"]


def test_fetch_validates_dataset_id():
    registry = ConnectorRegistry(connectors={})
    with pytest.raises(ValueError):
        registry.fetch("UNRATE")
    with pytest.raises(KeyError):
        registry.fetch("nope:UNRATE")


def test_global_registry_singleton():
    assert get_connector_registry() is get_connector_registry()
