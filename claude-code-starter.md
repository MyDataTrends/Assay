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

**The "Start Analysis" import (P0-1):**
`ui/dashboard.py` line 27 contains `from modeling.llm_dynamic_analyzer import dynamic_analyze as run_workflow`. This means the "Start Analysis" button calls a shallow RandomForest, not the documented pipeline. Every ticket that touches analysis routing must account for this.

**The dead chatbot import (P0-6):**
`orchestration/orchestrate_workflow.py` → `run_workflow()` Strategy 2 tries to import from `orchestration.orchestrator`, which imports the deleted `chatbot/` module. Do not call `orchestrate_workflow()` Strategy 2 or try to fix the chatbot import — remove Strategy 2 when you get to P0-6.

**The working path — do not break it:**
The only correctly wired end-to-end path is:
`_chat_respond()` (dashboard.py) → `cascade_execute()` (chat_logic.py) → `CascadePlanner`

Do not refactor `cascade_execute()`, `_chat_respond()`, or the provenance rendering unless a specific ticket explicitly scopes it.

**The plan_learner state:**
`orchestration/plan_learner.py` writes to `intent_patterns` and `tool_weights` but neither is read back in the hot path. Do not assume learned patterns influence runtime behaviour until P1-3 is complete.

**Dead code in chat_logic.py:**
`detect_intent()`, `should_use_cascade()`, `cascade_detect_intent()`, `generate_visualization_code()`, `safe_execute_viz()`, `fallback_visualization()` are never called. Do not call them, fix them, or extend them — they are removed in P0-5.

---

## Session ticket

[PASTE YOUR TICKET FROM WORKPLAN.md HERE]

---

## Done signal

When the ticket is complete, provide:
1. A summary of every file changed and what changed in it
2. The test command to verify the fix
3. Any `# TODO [ticket]` comments you left for adjacent issues discovered during the work
