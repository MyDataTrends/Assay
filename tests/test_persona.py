"""Tests for orchestration.persona (P2-1, ADR-001)."""
from unittest.mock import patch

import pandas as pd

from orchestration.cascade_planner import CascadePlanner, classify_intent_detailed
from orchestration.persona import PersonaContext, infer_persona, persona_prompt_fragment


def test_dataclass_roundtrip():
    p = PersonaContext(posture="validator", domain="macroeconomics",
                       audience="decision_maker", confidence=0.8, source="declared")
    assert PersonaContext.from_dict(p.to_dict()) == p


def test_infer_validator_posture():
    p = infer_persona(["I have a thesis that rates drive churn — stress-test it"])
    assert p.posture == "validator"
    assert p.source == "inferred"
    assert p.confidence > 0


def test_infer_storyteller_with_audience():
    p = infer_persona(["I need to explain this to the board next week"])
    assert p.posture == "storyteller"
    assert p.audience == "decision_maker"


def test_no_signal_returns_default():
    p = infer_persona(["filter rows where sales > 100"])
    assert p.source == "default"
    assert p.confidence == 0.0


def test_prompt_fragment_renders_and_empty_for_none():
    p = PersonaContext(posture="benchmarker", industry="retail", source="inferred")
    frag = persona_prompt_fragment(p)
    assert "benchmarker" in frag and "retail" in frag
    assert persona_prompt_fragment(None) == ""


def test_routing_decision_carries_persona():
    p = PersonaContext(posture="monitor", source="declared", confidence=1.0)
    decision = classify_intent_detailed("filter rows where sales > 100",
                                        llm_fallback=False, persona=p)
    assert decision.persona is p
    assert decision.to_dict()["persona"]["posture"] == "monitor"


def test_plan_metadata_carries_persona_from_context():
    p = PersonaContext(posture="validator", source="declared", confidence=1.0)
    planner = CascadePlanner()
    plan = planner.plan("describe the dataset",
                        context={"df": pd.DataFrame({"a": [1]}), "persona": p})
    assert plan.metadata["persona"]["posture"] == "validator"


# Capture the real function at import time: the repo-level conftest's autouse
# paid-API guard replaces llm_interface.get_llm_completion with a stub for the
# duration of each test, and this test exercises the real function's persona
# enrichment against a fake provider (no network, no keys).
from llm_manager import llm_interface as _llm_interface

_REAL_GET_LLM_COMPLETION = _llm_interface.get_llm_completion


def test_llm_completion_prompt_enriched_by_persona():
    """persona reaches the provider prompt but is not forwarded as a kwarg."""
    captured = {}

    class FakeProvider:
        def complete(self, prompt, max_tokens, temperature, **kwargs):
            captured["prompt"] = prompt
            captured["kwargs"] = kwargs
            return "ok"

    class FakeRegistry:
        def get_active_model(self):
            return type("M", (), {"name": "fake"})()
        def get_local_models(self):
            return []
        def get_active_provider(self, auto_load=False):
            return FakeProvider()
        def load_active_model(self):
            return FakeProvider()
        def set_active_model(self, mid):
            return True

    p = PersonaContext(posture="validator", source="declared", confidence=1.0)
    with patch("llm_manager.registry.get_registry", return_value=FakeRegistry()):
        result = _REAL_GET_LLM_COMPLETION("What drives churn?", persona=p)

    assert result == "ok"
    assert "validator" in captured["prompt"]
    assert "What drives churn?" in captured["prompt"]
    assert "persona" not in captured["kwargs"]
