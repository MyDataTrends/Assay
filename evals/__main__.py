"""CLI entry point: python -m evals"""
import argparse
import sys

from evals.golden_queries import GOLDEN_QUERIES
from evals.runner import EvalRunner, print_summary, write_reports


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals",
        description="Run the planner eval harness against the golden query set.",
    )
    parser.add_argument("--llm", action="store_true",
                        help="allow LLM fallbacks (default: deterministic floor)")
    parser.add_argument("--learn", action="store_true",
                        help="let eval runs update PlanLearner/telemetry (default: isolated)")
    parser.add_argument("--network", action="store_true",
                        help="execute queries that hit public APIs")
    parser.add_argument("--id", action="append", dest="ids",
                        help="run only the given query id (repeatable)")
    parser.add_argument("--fail-under", type=float, default=None, metavar="PCT",
                        help="exit 1 if pass rate is below PCT")
    parser.add_argument("--list", action="store_true", help="list query ids and exit")
    args = parser.parse_args()

    if args.list:
        for q in GOLDEN_QUERIES:
            net = " [network]" if q.requires_network else ""
            print(f"{q.id:24s} {q.expected_intent:14s} {q.query}{net}")
        return 0

    queries = GOLDEN_QUERIES
    if args.ids:
        queries = [q for q in GOLDEN_QUERIES if q.id in set(args.ids)]
        missing = set(args.ids) - {q.id for q in queries}
        if missing:
            print(f"Unknown query ids: {', '.join(sorted(missing))}", file=sys.stderr)
            return 2

    runner = EvalRunner(use_llm=args.llm, learn=args.learn,
                        include_network=args.network)
    report = runner.run(queries)
    md_path = write_reports(report)
    print_summary(report)
    print(f"Report written to {md_path}")

    if args.fail_under is not None and report.pass_rate < args.fail_under:
        print(f"FAIL: pass rate {report.pass_rate:.1f}% < --fail-under {args.fail_under}%")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
