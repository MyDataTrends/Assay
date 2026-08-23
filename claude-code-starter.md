# Claude Code — Assay Session Starter

Paste this at the top of every Claude Code session, then append the specific ticket from WORKPLAN.md below it.

---

## Context

You are working on **Assay**, a data analysis platform with agentic routing capabilities. Before writing any code, read these two files in full:

1. `CLAUDE.md` — technical architecture, key file map, existing subsystems
2. `ARCHITECTURE.md` — product vision, the Assay Loop, architecture decisions (ADRs), and **a documented list of known wiring bugs that are the source of most P0 work**

The combination of these two files is your ground truth. Where they conflict, ARCHITECTURE.md takes precedence for product decisions; CLAUDE.md takes precedence for technical implementation details.

---

## Protocol for every change

**Before touching any file:**
1. State the file path and line numbers you will modify
2. State the current behavior (what the code does now)
3. State the intended behavior (what it will do after your change)
4. Confirm this matches the ticket scope — do not fix adjacent issues in the same commit

**While making changes:**
- Make surgical edits; do not reformat or refactor code outside the ticket scope
- If you discover a related bug not in this ticket, add a `# TODO [ticket]: description` comment and move on
- If the change requires touching more than 3 files, pause and check that the scope is still right

**After making changes:**
- Re-read the modified sections to verify the change is what was intended
- Run existing tests that touch the modified module: `pytest tests/ -k <module_name> -x`
- If no tests exist for the module, note that in your response

---

## Critical gotchas — read these before anything else

> The 2026-08 work plan is complete; the original gotchas in this section are
> resolved. What follows are the **current** invariants.

**Working paths — do not break them:**
- Analysis: `ui/dashboard.py` Start Analysis → `orchestration.orchestrate_workflow.run_workflow()` → WorkflowManager → descriptive-stats fallback. Feature importance is normalized into a top-level `result["feature_importance"]` dict.
- Chat: `_chat_respond()` (dashboard.py) → confound recorder → keyword rung → `cascade_execute()` (chat_logic.py) → `CascadePlanner`, with provenance rendering, feedback buttons, and notebook export. Do not refactor these without a ticket that scopes it.

**run_id is not a label:** `DataPreprocessor.run()` treats a non-None `run_id` as "re-run of a stored prior run" and tier-gates it. Never forward a fresh run id into `orchestrate_workflow()`.

**Settings are read at call time:** SHAP (`ENABLE_SHAP_EXPLANATIONS`), advanced models (`ASSAY_ADVANCED_MODELS`), and the No-LLM opt-out (`ASSAY_DISABLE_LLM`) are env vars read per run, set by the UI. Do not cache them at import time.

**The test suite blocks paid LLM calls:** the repo-level `conftest.py` autouse fixture stubs `get_llm_completion`/`get_llm_chat` to `""` for every test. To exercise the real function against a fake provider, capture the function reference at module import time (see `tests/test_persona.py`).

**Learned routing is live:** `classify_intent_detailed()` consults learned intent patterns (`method="learned"`) and `CascadePlanner._apply_tool_weights()` can promote a step's fallback tool. Keep `evals/` deterministic — its `_NoOp` learner stub must keep covering any new learner calls in the hot path.

**Retired v1 surfaces:** `legacy/dashboard_v1.py`, `ui/action_center.py`, `ui/nl_query.py`, and `legacy/unused/` are deleted (2026-08-22). `ui/agent_control.py` is live — it backs the standalone `ops_center.py` admin app and routes through `orchestration.orchestrate_workflow.run_workflow`. `legacy/Data_Intake/` is load-bearing for `cli.py`'s ingest command.

---

## Session ticket

[PASTE YOUR TICKET FROM WORKPLAN.md HERE]

---

## Done signal

When the ticket is complete, provide:
1. A summary of every file changed and what changed in it
2. The test command to verify the fix
3. Any `# TODO [ticket]` comments you left for adjacent issues discovered during the work
