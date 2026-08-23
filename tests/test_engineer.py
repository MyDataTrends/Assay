"""
Tests for the Engineer agent.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from agents.base import AgentConfig, Priority
from agents.engineer import EngineerAgent


class TestEngineerAgent:

    @pytest.fixture(autouse=True)
    def stub_llm(self, monkeypatch):
        """Keep tests hermetic — never call a live LLM provider."""
        import llm_manager.llm_interface as llm_interface
        monkeypatch.setattr(
            llm_interface,
            "get_llm_chat",
            lambda messages, max_tokens=600, temperature=0.2: (
                '{"score": 3, "maturity": "production", '
                '"reason": "stubbed assessment", "gap": "stubbed gap"}'
            ),
        )

    @pytest.fixture
    def engineer(self, tmp_path):
        config = AgentConfig(name="engineer", dry_run=True)
        agent = EngineerAgent(config=config)
        # Use temp dirs for state and knowledge base
        agent.memory.db_dir = tmp_path / "state"
        agent.memory.db_dir.mkdir()
        agent.memory.db_path = agent.memory.db_dir / "engineer.db"
        agent.memory._init_db()
        agent.kb.base_dir = tmp_path / "kb"
        agent.kb._ensure_structure()
        return agent

    def test_instantiation(self, engineer):
        assert engineer.name == "engineer"
        assert engineer.is_dry_run is True

    def test_subsystems_defined(self, engineer):
        """Engineer knows about all subsystems from the vision doc."""
        assert len(engineer.SUBSYSTEMS) > 0
        assert "cascade_planner" in engineer.SUBSYSTEMS
        assert "mcp_server" in engineer.SUBSYSTEMS

    def test_run_produces_gap_analysis(self, engineer, tmp_path):
        """Engineer produces a gap analysis report."""
        result = engineer.run()

        assert result.success is True
        assert result.agent_name == "engineer"
        assert "scored" in result.actions_taken[0]
        assert "identified_top_gap" in result.actions_taken[1]

        # Verify gap analysis was written to knowledge base
        gap_report = engineer.kb.read_doc("product/vision_gap_analysis.md")
        assert gap_report is not None
        assert "Vision Gap Analysis" in gap_report
        assert "Subsystem Maturity Scores" in gap_report

    def test_selects_highest_priority(self, engineer):
        """Engineer identifies the subsystem with the largest gap."""
        result = engineer.run()

        # Should have an escalation about the top improvement
        review_escalations = [
            e for e in result.escalations if e.priority == Priority.REVIEW
        ]
        assert len(review_escalations) >= 1
        assert "improvement target" in review_escalations[0].title.lower() or "engineer" in review_escalations[0].title.lower()

    def test_maturity_scoring(self, engineer):
        """Test the maturity scoring schema."""
        scores = engineer._score_subsystems()

        for _name, info in scores.items():
            assert 1 <= info["score"] <= 4
            assert info["maturity"] in engineer.MATURITY_LEVELS.values()
            assert "reason" in info
            assert "gap" in info

    def test_gap_report_format(self, engineer):
        """Gap report contains expected markdown structure."""
        result = engineer.run()
        report = engineer.kb.read_doc("product/vision_gap_analysis.md")

        assert "| Subsystem |" in report
        assert "Top Priority Improvement" in report
        assert "Maturity Standards" in report
        assert "█" in report  # Progress bars

    def test_metrics_in_result(self, engineer):
        """Result includes maturity metrics."""
        result = engineer.run()

        assert "subsystems_scored" in result.metrics
        assert "average_maturity" in result.metrics
        assert "top_gap" in result.metrics
        assert result.metrics["subsystems_scored"] == len(engineer.SUBSYSTEMS)

    def test_evaluate_maturity_missing_file(self, engineer):
        """Empty/missing source scores 0 without an LLM call."""
        assessment = engineer._evaluate_maturity("ghost", {"endgame": "n/a"}, "")
        assert assessment["score"] == 0
        assert assessment["maturity"] == "missing"

    def test_evaluate_maturity_stub_file(self, engineer):
        """Skeletal files (<50 lines) score 1 without an LLM call."""
        assessment = engineer._evaluate_maturity("stub", {"endgame": "n/a"}, "x = 1\n")
        assert assessment["score"] == 1
        assert assessment["maturity"] == "prototype"

    def test_find_top_gap_all_perfect(self, engineer):
        """When all subsystems are perfect, returns 'none'."""
        scores = {
            name: {"score": 4, "maturity": "best-in-class",
                   "reason": "Already best-in-class", "gap": ""}
            for name in ["a", "b", "c"]
        }
        top = engineer._find_top_gap(scores)
        assert top["name"] == "none"
        assert top["gap_score"] == 0
