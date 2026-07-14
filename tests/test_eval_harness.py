"""Smoke tests for the planner eval harness (evals/).

Runs a small subset of golden queries in the default deterministic,
isolated mode. Asserts harness mechanics plus a floor: the bread-and-
butter queries (describe / numeric filter / aggregate) must pass.
"""
from evals.golden_queries import GOLDEN_QUERIES
from evals.runner import EvalRunner

SMOKE_IDS = {"ss_describe_1", "ss_filter_num_gt", "ss_agg_avg", "ss_viz_bar"}


def _smoke_queries():
    return [q for q in GOLDEN_QUERIES if q.id in SMOKE_IDS]


def test_harness_scores_all_queries():
    runner = EvalRunner()
    report = runner.run(_smoke_queries())
    assert len(report.results) == len(SMOKE_IDS)
    for result in report.results:
        assert result.actual_intent, f"{result.query_id} never classified"
        assert result.duration_ms >= 0


def test_core_queries_pass_deterministic_floor():
    runner = EvalRunner()
    report = runner.run(_smoke_queries())
    failures = [r.query_id for r in report.results if not r.passed]
    assert not failures, f"Core golden queries regressed: {failures}"


def test_network_queries_skipped_by_default():
    queries = [q for q in GOLDEN_QUERIES if q.requires_network]
    report = EvalRunner(include_network=False).run(queries)
    assert all(r.skipped for r in report.results)
    # Intent + plan are still scored for skipped network queries.
    assert all(r.passed for r in report.results), (
        "ENRICH_DATA queries should classify and plan correctly offline"
    )
