"""Planner eval harness.

Runs a golden set of natural-language queries end-to-end through the
CascadePlanner against the bundled datasets and scores the results.
This measures the *deterministic floor* of the product: by default the
LLM is stubbed out and learning is isolated, so runs are reproducible
and never pollute the PlanLearner DB or usage telemetry.

Usage:
    python -m evals                 # deterministic, isolated (default)
    python -m evals --llm           # allow LLM fallbacks
    python -m evals --network       # include queries that hit public APIs
    python -m evals --fail-under 80 # exit 1 if pass rate below 80%

Reports are written to evals/results/ (gitignored).
"""
from evals.golden_queries import GOLDEN_QUERIES, GoldenQuery
from evals.runner import EvalRunner

__all__ = ["GOLDEN_QUERIES", "EvalRunner", "GoldenQuery"]
