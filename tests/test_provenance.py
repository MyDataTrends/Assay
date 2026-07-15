"""Phase 1 provenance instrumentation + PlanLearner negative feedback.

Covers:
- classify_intent_detailed: method/scores provenance and the llm_fallback switch
- classify_intent wrapper parity
- plan(): plan_source + routing recorded in ExecutionPlan.metadata
- execute(): per-step input_resolution provenance
- PlanLearner: learned patterns lose confidence when their plans fail
"""
import os
import sys
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchestration.cascade_planner import (
    CascadePlanner,
    ExecutionPlan,
    ExecutionResult,
    Intent,
    PlanStatus,
    PlanStep,
    RoutingDecision,
    classify_intent,
    classify_intent_detailed,
)
from orchestration.plan_learner import PlanLearner


@pytest.fixture
def df():
    return pd.DataFrame({
        "sales": [10, 5000, 9000],
        "region": ["North", "South", "East"],
    })


@pytest.fixture
def noop_learner():
    learner = MagicMock()
    learner.get_suggested_plan.return_value = None
    learner.get_suggested_inputs.return_value = {}
    learner.learn_from_execution.return_value = None
    return learner


# ---------------------------------------------------------------------------
# classify_intent_detailed
# ---------------------------------------------------------------------------

class TestClassifyIntentDetailed:
    def test_regex_provenance(self):
        decision = classify_intent_detailed("Filter rows where sales greater than 5000")
        assert decision.intent == Intent.FILTER
        assert decision.method == "regex"
        assert "filter" in decision.scores
        assert decision.matched_patterns["filter"]
        assert decision.confidence >= 0.7

    def test_wrapper_parity(self):
        query = "Show me a bar chart of sales by region"
        decision = classify_intent_detailed(query)
        intent, confidence = classify_intent(query)
        assert intent == decision.intent
        assert confidence == decision.confidence

    def test_default_when_no_match_and_llm_empty(self):
        with patch("llm_manager.llm_interface.get_llm_completion", return_value=""):
            decision = classify_intent_detailed("qwerty zxcvb")
        assert decision.intent == Intent.UNKNOWN
        assert decision.method == "default"
        assert decision.scores == {}

    def test_llm_method_recorded(self):
        with patch("llm_manager.llm_interface.get_llm_completion",
                   return_value="aggregate"):
            decision = classify_intent_detailed("qwerty zxcvb")
        assert decision.intent == Intent.AGGREGATE
        assert decision.method == "llm"
        assert decision.confidence == 0.6

    def test_llm_fallback_switch_skips_llm(self):
        mock_llm = MagicMock(side_effect=AssertionError("LLM must not be called"))
        with patch("llm_manager.llm_interface.get_llm_completion", mock_llm):
            decision = classify_intent_detailed("qwerty zxcvb", llm_fallback=False)
        assert decision.intent == Intent.UNKNOWN
        assert decision.method == "default"
        mock_llm.assert_not_called()

    def test_to_dict_roundtrip(self):
        decision = classify_intent_detailed("Describe the dataset")
        d = decision.to_dict()
        assert d["intent"] == decision.intent.value
        assert d["method"] == decision.method
        assert isinstance(d["scores"], dict)


# ---------------------------------------------------------------------------
# plan() provenance
# ---------------------------------------------------------------------------

class TestPlanProvenance:
    def test_template_source(self, df, noop_learner):
        planner = CascadePlanner()
        with patch("orchestration.plan_learner.get_learner", return_value=noop_learner):
            plan = planner.plan("Describe the dataset", context={"df": df})
        assert plan.metadata["plan_source"] == "template"
        assert plan.metadata["routing"]["method"] == "regex"
        assert plan.metadata["routing"]["intent"] == "describe_data"

    def test_llm_fallback_source_when_llm_unavailable(self, df, noop_learner):
        planner = CascadePlanner()
        with patch("orchestration.plan_learner.get_learner", return_value=noop_learner), \
             patch("llm_manager.llm_interface.get_llm_completion", return_value=""):
            plan = planner.plan("qwerty zxcvb", context={"df": df})
        assert plan.metadata["plan_source"] == "llm_fallback"
        assert plan.metadata["routing"]["method"] == "default"
        # Degraded mode still produces the safe describe plan
        assert plan.steps and plan.steps[0].tool == "data_profiler"

    def test_learned_source(self, df, noop_learner):
        pattern = MagicMock()
        pattern.tool_sequence = ["data_profiler"]
        pattern.input_mappings = {}
        noop_learner.get_suggested_plan.return_value = pattern

        planner = CascadePlanner()
        with patch("orchestration.plan_learner.get_learner", return_value=noop_learner):
            plan = planner.plan("Describe the dataset", context={"df": df})
        assert plan.metadata["plan_source"] == "learned"


# ---------------------------------------------------------------------------
# execute() input-resolution provenance
# ---------------------------------------------------------------------------

class TestInputResolutionProvenance:
    def test_static_and_heuristic_tags(self, df, noop_learner):
        planner = CascadePlanner()
        with patch("orchestration.plan_learner.get_learner", return_value=noop_learner):
            plan = planner.plan("Filter rows where sales greater than 5000",
                                context={"df": df})
            result = planner.execute(plan, context={"df": df})

        assert result.success
        tags = plan.steps[0].metadata["input_resolution"]
        assert "static" in tags
        # filter placeholders (__infer_column__ etc.) are resolved heuristically
        assert "heuristic" in tags


# ---------------------------------------------------------------------------
# PlanLearner negative feedback
# ---------------------------------------------------------------------------

def _make_plan(query: str, plan_source: str, status: PlanStatus) -> ExecutionPlan:
    step = PlanStep(
        step_id="step_1",
        action="filter_data",
        tool="filter_rows",
        inputs={},
        expected_output="",
        status=status,
    )
    return ExecutionPlan(
        plan_id="test_plan",
        intent=Intent.FILTER,
        query=query,
        steps=[step],
        metadata={"plan_source": plan_source},
    )


class TestPatternFailureFeedback:
    QUERY = "filter rows where sales greater than 5000"

    def _learner(self, tmp_path) -> PlanLearner:
        return PlanLearner(db_path=tmp_path / "learning.db")

    def _teach_success(self, learner):
        plan = _make_plan(self.QUERY, "template", PlanStatus.SUCCESS)
        result = ExecutionResult(plan_id="test_plan", success=True,
                                 steps_completed=1, total_steps=1)
        learner.learn_from_execution(plan, result)

    def test_failure_decays_confidence_and_stops_suggestion(self, tmp_path):
        learner = self._learner(tmp_path)
        self._teach_success(learner)

        suggested = learner.get_suggested_plan(Intent.FILTER.value, self.QUERY)
        assert suggested is not None, "sanity: pattern should be suggested after success"
        assert suggested.fail_count == 0

        # A learned-source plan fails at execution
        failed_plan = _make_plan(self.QUERY, "learned", PlanStatus.FAILED)
        failed_result = ExecutionResult(plan_id="test_plan", success=False,
                                        steps_completed=0, total_steps=1)
        learner.learn_from_execution(failed_plan, failed_result)

        pattern = learner._find_pattern(Intent.FILTER.value,
                                        learner._query_to_pattern(self.QUERY))
        assert pattern.fail_count == 1
        assert pattern.confidence < 0.7
        assert learner.get_suggested_plan(Intent.FILTER.value, self.QUERY) is None

    def test_failure_persists_across_reload(self, tmp_path):
        learner = self._learner(tmp_path)
        self._teach_success(learner)
        failed_plan = _make_plan(self.QUERY, "learned", PlanStatus.FAILED)
        failed_result = ExecutionResult(plan_id="test_plan", success=False,
                                        steps_completed=0, total_steps=1)
        learner.learn_from_execution(failed_plan, failed_result)

        # Fresh instance reading the same DB sees the decayed confidence
        reloaded = self._learner(tmp_path)
        patterns = reloaded.get_learned_patterns(Intent.FILTER.value)
        assert len(patterns) == 1
        assert patterns[0].fail_count == 1
        assert patterns[0].confidence < 0.7

    def test_non_learned_failure_does_not_touch_patterns(self, tmp_path):
        learner = self._learner(tmp_path)
        self._teach_success(learner)

        failed_plan = _make_plan(self.QUERY, "template", PlanStatus.FAILED)
        failed_result = ExecutionResult(plan_id="test_plan", success=False,
                                        steps_completed=0, total_steps=1)
        learner.learn_from_execution(failed_plan, failed_result)

        pattern = learner._find_pattern(Intent.FILTER.value,
                                        learner._query_to_pattern(self.QUERY))
        assert pattern.fail_count == 0
