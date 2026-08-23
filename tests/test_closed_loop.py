import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import ANY, MagicMock, patch

import pandas as pd

# Ensure project root is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from orchestration.cascade_planner import (
    CascadePlanner,
    ExecutionPlan,
    ExecutionResult,
    Intent,
    PlanStatus,
    PlanStep,
    RoutingDecision,
    classify_intent_detailed,
)
from orchestration.plan_learner import PlanLearner


class TestClosedLoop(unittest.TestCase):
    def setUp(self):
        self.planner = CascadePlanner()
        self.df = pd.DataFrame({"id": [1], "revenue": [100]})
        self.context = {"df": self.df}

    @patch("orchestration.plan_learner.get_learner")
    @patch("orchestration.cascade_planner.classify_intent_detailed")
    def test_plan_from_learned_pattern(self, mock_classify, mock_get_learner):
        # Setup mocks
        mock_classify.return_value = RoutingDecision(
            intent=Intent.VISUALIZE, confidence=0.8, method="regex"
        )
        
        mock_learner = MagicMock()
        mock_get_learner.return_value = mock_learner
        
        # Mock a learned pattern
        mock_pattern = MagicMock()
        mock_pattern.tool_sequence = ["tool_A", "tool_B"]
        mock_pattern.input_mappings = {"y": "revenue", "strategy": "mean"}
        mock_pattern.confidence = 0.9
        
        mock_learner.get_suggested_plan.return_value = mock_pattern
        
        # Execute
        query = "visualize revenue trend"
        plan = self.planner.plan(query, self.context)
        
        # Verify
        self.assertEqual(len(plan.steps), 2)
        self.assertEqual(plan.steps[0].tool, "tool_A")
        self.assertEqual(plan.steps[1].tool, "tool_B")
        
        # Verify inputs propagated
        # Step 1 should have learned inputs + df
        self.assertEqual(plan.steps[0].inputs["y"], "revenue")
        self.assertEqual(plan.steps[0].inputs["strategy"], "mean")
        self.assertEqual(plan.steps[0].inputs["df"], "__context.df__")
        
        # Verify learner was queried
        mock_learner.get_suggested_plan.assert_called_once_with(Intent.VISUALIZE.value, query)

    @patch("orchestration.plan_learner.get_learner")
    @patch("orchestration.cascade_planner.classify_intent_detailed")
    def test_fallback_when_no_pattern(self, mock_classify, mock_get_learner):
        # Setup mocks
        mock_classify.return_value = RoutingDecision(
            intent=Intent.UNKNOWN, confidence=0.5, method="default"
        )
        
        mock_learner = MagicMock()
        mock_get_learner.return_value = mock_learner
        mock_learner.get_suggested_plan.return_value = None # No pattern found
        
        # Mock _llm_generate_plan (part of planner)
        with patch.object(self.planner, "_llm_generate_plan") as mock_llm_gen:
            mock_llm_gen.return_value = [PlanStep("step1", "action", "tool", {}, "")]
            
            # Execute
            query = "something novel"
            plan = self.planner.plan(query, self.context)
            
            # Verify fallback to LLM
            mock_llm_gen.assert_called_once()
            self.assertEqual(len(plan.steps), 1)

class TestFeedbackLoopReadSide(unittest.TestCase):
    """P1-3: learning written to SQLite must influence runtime behaviour."""

    def setUp(self):
        # ignore_cleanup_errors: sqlite handles can outlive the test on Windows
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.learner = PlanLearner(db_path=Path(self._tmp.name) / "learning.db")

    def tearDown(self):
        self._tmp.cleanup()

    def _successful_plan(self, intent, query, tool="filter_rows", plan_source="template"):
        step = PlanStep(
            step_id="step_1", action="a", tool=tool, inputs={},
            expected_output="", status=PlanStatus.SUCCESS, execution_time_ms=5,
        )
        plan = ExecutionPlan(
            plan_id="p1", intent=intent, query=query, steps=[step],
            metadata={"plan_source": plan_source},
        )
        result = ExecutionResult(plan_id="p1", success=True, steps_completed=1, total_steps=1)
        return plan, result

    def test_learned_intent_pattern_routes_with_method_learned(self):
        """A query with no deterministic regex match is classified via a
        learned intent pattern with method='learned' on repeat."""
        query = "crosstab regions against performance"
        # Baseline: no deterministic rule matches this phrasing
        with patch("orchestration.plan_learner.get_learner", return_value=self.learner):
            baseline = classify_intent_detailed(query, llm_fallback=False)
            self.assertEqual(baseline.method, "default")

            # Simulate a prior successful execution classified as AGGREGATE
            plan, result = self._successful_plan(Intent.AGGREGATE, query)
            self.learner.learn_from_execution(plan, result)

            decision = classify_intent_detailed(query, llm_fallback=False)

        self.assertEqual(decision.intent, Intent.AGGREGATE)
        self.assertEqual(decision.method, "learned")
        self.assertGreaterEqual(decision.confidence, 0.6)

    def test_intent_patterns_not_learned_from_failures(self):
        plan, _ = self._successful_plan(Intent.AGGREGATE, "crosstab regions against performance")
        failed = ExecutionResult(plan_id="p1", success=False, steps_completed=0, total_steps=1)
        self.learner.learn_from_execution(plan, failed)
        self.assertIsNone(self.learner.match_intent("crosstab regions against performance"))

    def test_tool_weights_promote_fallback_tool(self):
        """Historical failures of a primary tool promote its fallback."""
        # data_profiler keeps failing for describe_data; basic_stats keeps working
        for _ in range(5):
            self.learner._update_tool_weight("data_profiler", "describe_data", False, 10)
            self.learner._update_tool_weight("basic_stats", "describe_data", True, 10)

        planner = CascadePlanner()
        with patch("orchestration.plan_learner.get_learner", return_value=self.learner):
            plan = planner.plan("describe the dataset", {"df": pd.DataFrame({"a": [1]})})

        step = plan.steps[0]
        self.assertEqual(step.tool, "basic_stats")
        self.assertEqual(step.fallback_tool, "data_profiler")
        self.assertIn("tool_weight_swap", step.metadata)

    def test_tool_weights_no_swap_without_history(self):
        planner = CascadePlanner()
        with patch("orchestration.plan_learner.get_learner", return_value=self.learner):
            plan = planner.plan("describe the dataset", {"df": pd.DataFrame({"a": [1]})})
        step = plan.steps[0]
        self.assertEqual(step.tool, "data_profiler")
        self.assertNotIn("tool_weight_swap", step.metadata)

    def test_negative_feedback_deweights_learned_pattern(self):
        """A learned pattern that starts failing drops below the suggestion gate."""
        query = "filter rows where sales > 100"
        plan, result = self._successful_plan(Intent.FILTER, query)
        self.learner.learn_from_execution(plan, result)
        self.assertIsNotNone(self.learner.get_suggested_plan("filter", query))

        # Same plan now sourced from the learned pattern — and it fails
        failed_plan, _ = self._successful_plan(Intent.FILTER, query, plan_source="learned")
        failed_result = ExecutionResult(plan_id="p2", success=False, steps_completed=0, total_steps=1)
        self.learner.learn_from_execution(failed_plan, failed_result)

        self.assertIsNone(self.learner.get_suggested_plan("filter", query))


if __name__ == "__main__":
    unittest.main()
