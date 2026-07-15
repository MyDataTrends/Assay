"""Eval runner: executes golden queries through the CascadePlanner and scores them.

Scoring per query:
- intent_ok:  classified intent matches the label
- plan_ok:    a non-empty plan was built (and contains expected_tool, if set)
- exec_ok:    ALL steps completed (stricter than ExecutionResult.success,
              which reports True for partial and even empty plans)
- checks_ok:  query-specific output checks (e.g. a filter actually
              reduced the row count)

Default mode is deterministic and isolated:
- LLM calls are stubbed to return "" (the documented degraded mode),
  so results measure the deterministic floor and are reproducible.
- PlanLearner and InteractionLogger are stubbed so synthetic eval
  traffic never pollutes learned patterns or usage telemetry.
"""
import contextlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from evals.golden_queries import GOLDEN_QUERIES, GoldenQuery

DATASETS_DIR = PROJECT_ROOT / "datasets"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


class _NoOp:
    """Stub whose every attribute is a callable returning None."""

    def get_suggested_plan(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@dataclass
class QueryResult:
    query_id: str
    query: str
    dataset: str
    expected_intent: str
    actual_intent: str = ""
    intent_ok: bool = False
    intent_method: str = ""             # regex | llm | default (routing provenance)
    plan_source: str = ""               # learned | template | llm | llm_fallback
    plan_tools: List[str] = field(default_factory=list)
    plan_ok: bool = False
    exec_ok: Optional[bool] = None      # None => execution skipped
    checks_ok: Optional[bool] = None    # None => no checks defined
    passed: bool = False
    skipped: bool = False
    error: str = ""
    notes: str = ""
    duration_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvalReport:
    started_at: str
    mode: Dict[str, bool]
    results: List[QueryResult] = field(default_factory=list)

    @property
    def scored(self) -> List[QueryResult]:
        return [r for r in self.results if not r.skipped]

    @property
    def pass_rate(self) -> float:
        scored = self.scored
        if not scored:
            return 0.0
        return 100.0 * sum(r.passed for r in scored) / len(scored)

    def by_intent(self) -> Dict[str, Dict[str, int]]:
        agg: Dict[str, Dict[str, int]] = {}
        for r in self.scored:
            bucket = agg.setdefault(r.expected_intent, {"passed": 0, "total": 0})
            bucket["total"] += 1
            bucket["passed"] += int(r.passed)
        return agg

    def by_provenance(self) -> Dict[str, Dict[str, int]]:
        """Pass counts keyed by 'intent_method/plan_source' provenance pair."""
        agg: Dict[str, Dict[str, int]] = {}
        for r in self.scored:
            key = f"{r.intent_method or '?'}/{r.plan_source or '?'}"
            bucket = agg.setdefault(key, {"passed": 0, "total": 0})
            bucket["total"] += 1
            bucket["passed"] += int(r.passed)
        return agg

    def to_dict(self) -> Dict[str, Any]:
        return {
            "started_at": self.started_at,
            "mode": self.mode,
            "pass_rate": round(self.pass_rate, 1),
            "scored": len(self.scored),
            "skipped": len(self.results) - len(self.scored),
            "by_intent": self.by_intent(),
            "by_provenance": self.by_provenance(),
            "results": [r.to_dict() for r in self.results],
        }


def _extract_df(output: Any) -> Optional[pd.DataFrame]:
    if isinstance(output, pd.DataFrame):
        return output
    if isinstance(output, dict):
        for value in output.values():
            if isinstance(value, pd.DataFrame):
                return value
    return None


def _run_checks(query: GoldenQuery, output: Any, input_df: pd.DataFrame) -> bool:
    for check in query.checks:
        if check == "filter_reduces_rows":
            out_df = _extract_df(output)
            if out_df is None or len(out_df) > len(input_df):
                return False
        elif check == "output_not_none":
            if output is None:
                return False
    return True


class EvalRunner:
    def __init__(self, use_llm: bool = False, learn: bool = False,
                 include_network: bool = False):
        self.use_llm = use_llm
        self.learn = learn
        self.include_network = include_network
        self._df_cache: Dict[str, pd.DataFrame] = {}

    def _load_df(self, dataset: str) -> pd.DataFrame:
        if dataset not in self._df_cache:
            self._df_cache[dataset] = pd.read_csv(DATASETS_DIR / dataset)
        return self._df_cache[dataset]

    @contextlib.contextmanager
    def _patched_environment(self):
        with contextlib.ExitStack() as stack:
            if not self.use_llm:
                stack.enter_context(patch(
                    "llm_manager.llm_interface.get_llm_completion",
                    lambda *a, **k: "",
                ))
            if not self.learn:
                stack.enter_context(patch(
                    "orchestration.plan_learner.get_learner",
                    lambda: _NoOp(),
                ))
                stack.enter_context(patch(
                    "llm_learning.interaction_logger.get_interaction_logger",
                    lambda: _NoOp(),
                ))
            yield

    def run(self, queries: Optional[List[GoldenQuery]] = None) -> EvalReport:
        from orchestration.cascade_planner import CascadePlanner

        queries = queries if queries is not None else GOLDEN_QUERIES
        report = EvalReport(
            started_at=datetime.now().isoformat(timespec="seconds"),
            mode={
                "llm": self.use_llm,
                "learn": self.learn,
                "network": self.include_network,
            },
        )

        with self._patched_environment():
            planner = CascadePlanner()
            for query in queries:
                report.results.append(self._run_one(planner, query))

        return report

    def _run_one(self, planner, query: GoldenQuery) -> QueryResult:
        qr = QueryResult(
            query_id=query.id,
            query=query.query,
            dataset=query.dataset,
            expected_intent=query.expected_intent,
            notes=query.notes,
        )
        start = time.perf_counter()
        try:
            df = self._load_df(query.dataset)
            context = {"df": df}

            plan = planner.plan(query.query, context=context)
            qr.actual_intent = plan.intent.value
            qr.intent_ok = qr.actual_intent == query.expected_intent
            routing = plan.metadata.get("routing", {}) or {}
            qr.intent_method = routing.get("method", "")
            qr.plan_source = plan.metadata.get("plan_source", "")
            qr.plan_tools = [step.tool for step in plan.steps]
            qr.plan_ok = bool(plan.steps) and (
                query.expected_tool is None or query.expected_tool in qr.plan_tools
            )

            if query.requires_network and not self.include_network:
                # Score intent + plan only; don't hit public APIs.
                qr.skipped = True
                qr.passed = qr.intent_ok and qr.plan_ok
                return qr

            if qr.plan_ok:
                result = planner.execute(plan, context=context)
                # Strict: every step completed. ExecutionResult.success is
                # True for partial plans and even for empty ones.
                qr.exec_ok = (
                    result.total_steps > 0
                    and result.steps_completed == result.total_steps
                )
                if not qr.exec_ok:
                    qr.error = result.error or (
                        f"{result.steps_completed}/{result.total_steps} steps completed"
                    )
                if query.checks:
                    qr.checks_ok = _run_checks(query, result.output, df)
            else:
                qr.exec_ok = False
                qr.error = "no viable plan (empty or missing expected tool)"

            qr.passed = bool(
                qr.intent_ok
                and qr.plan_ok
                and qr.exec_ok
                and (qr.checks_ok is not False)
            )
        except Exception as exc:  # harness must survive any single query
            qr.error = f"{type(exc).__name__}: {exc}"
            qr.passed = False
        finally:
            qr.duration_ms = int((time.perf_counter() - start) * 1000)
        return qr


def write_reports(report: EvalReport) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = RESULTS_DIR / f"eval_{stamp}.json"
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8"
    )

    lines = [
        "# Planner Eval Report",
        "",
        f"*Run: {report.started_at} — mode: "
        f"llm={report.mode['llm']}, learn={report.mode['learn']}, "
        f"network={report.mode['network']}*",
        "",
        f"## Pass rate: {report.pass_rate:.1f}% "
        f"({sum(r.passed for r in report.scored)}/{len(report.scored)} scored, "
        f"{len(report.results) - len(report.scored)} skipped)",
        "",
        "## By intent",
        "",
        "| Intent | Passed | Total |",
        "|---|---|---|",
    ]
    for intent, counts in sorted(report.by_intent().items()):
        lines.append(f"| {intent} | {counts['passed']} | {counts['total']} |")

    lines += [
        "",
        "## By provenance (intent method / plan source)",
        "",
        "| Provenance | Passed | Total |",
        "|---|---|---|",
    ]
    for key, counts in sorted(report.by_provenance().items()):
        lines.append(f"| {key} | {counts['passed']} | {counts['total']} |")

    failures = [r for r in report.scored if not r.passed]
    if failures:
        lines += ["", "## Failures", ""]
        for r in failures:
            detail = []
            if not r.intent_ok:
                detail.append(f"intent: expected {r.expected_intent}, got {r.actual_intent} "
                              f"(via {r.intent_method or '?'})")
            if not r.plan_ok:
                detail.append(f"plan: {r.plan_tools or 'empty'} (source: {r.plan_source or '?'})")
            if r.exec_ok is False:
                detail.append(f"exec: {r.error}")
            if r.checks_ok is False:
                detail.append("output checks failed")
            lines.append(f"- **{r.query_id}** — “{r.query}” → {'; '.join(detail)}")
            if r.notes:
                lines.append(f"  - note: {r.notes}")

    md_path = RESULTS_DIR / "latest.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def print_summary(report: EvalReport) -> None:
    print(f"\n{'=' * 60}")
    print(f"Planner eval - pass rate {report.pass_rate:.1f}% "
          f"({sum(r.passed for r in report.scored)}/{len(report.scored)})")
    print(f"{'=' * 60}")
    for r in report.results:
        if r.skipped:
            flag = "SKIP" if not r.passed else "PLAN"
        else:
            flag = "PASS" if r.passed else "FAIL"
        prov = f"{r.intent_method or '?'}/{r.plan_source or '?'}"
        print(f"[{flag}] {r.query_id:22s} {r.duration_ms:6d}ms  {prov:18s} {r.query}")
        if not r.passed and r.error:
            print(f"       -> {r.error}")
    print()
