"""Tests for ENRICH_DATA intent routing to the api_fetch tool.

These tests are offline-safe: they exercise intent classification, plan
building, and tool registration only. Execution (which would hit the
network via APIDiscoveryAgent) is deliberately not tested here.
"""
from orchestration.cascade_planner import Intent, get_planner
from orchestration.tool_registry import TOOL_REGISTRY


def test_fetch_query_classifies_as_enrich():
    planner = get_planner()
    plan = planner.plan("Fetch data for US GDP", context={})
    assert plan.intent == Intent.ENRICH_DATA
    assert any(step.tool == "api_fetch" for step in plan.steps)


def test_between_fetch_query_routes_to_enrich_not_compare():
    planner = get_planner()
    plan = planner.plan("Fetch relationship between GDP and inflation", context={})
    assert plan.intent == Intent.ENRICH_DATA


def test_api_fetch_tool_registered():
    tool = TOOL_REGISTRY["api_fetch"]
    assert tool.handler is not None
    assert tool.input_schema["query"]["required"] is True
