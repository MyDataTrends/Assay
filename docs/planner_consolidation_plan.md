# Planner Consolidation & Contribution Measurement Plan

*Created: 2026-07-14 · Status: Phase 1 + the v2 chat port landed 2026-07-15
(branch `feat/planner-provenance-chat-port`); Phases 2–4 and the remaining
Workstream A remounts are pending.*

Companion to [architecture_audit.md](architecture_audit.md) (2026-03-09). That audit made the
binding ruling — all intent detection and NL orchestration route through the CascadePlanner —
and its `chatbot/` removal is complete. This plan supersedes its remaining open action items
and adds the measurement layer that makes future wiring decisions evidence-based.

## Goal

One measured brain. Every natural-language path in Assay routes through the CascadePlanner,
every contributing component (regex rules, learned patterns, templates, LLM fallbacks, RAG,
few-shot examples) is toggleable with recorded provenance, and the eval harness quantifies
each component's lift over the deterministic floor before it earns a default-on position.

## Design principles (adapted from the Ingist project)

1. **Provenance on every decision.** Routing and planning decisions record *how* they were
   made (rule / learned / LLM / default), not just the outcome. No more inferring plan
   source from confidence values (`chat_logic.py` currently guesses).
2. **Paired measurement.** A component's value is its delta over the deterministic floor on
   the same golden set — never assumed. Interference (queries a component breaks) is
   reported alongside lift.
3. **Baseline-anchored learning.** Learned weights initialize at pseudo-counts that
   reproduce today's fixed behavior exactly; deviation requires evidence.
4. **Bounded intervention.** Learned adjustments move gates within a clamped band
   (default ±0.15); the deterministic template path can never be disabled by learning.

## Current state (audit findings, 2026-07-14)

### Four parallel NL→analysis paths

| Path | Where | Status |
|---|---|---|
| CascadePlanner | `orchestration/cascade_planner.py` | The measured brain; UI surface lost when v1 retired (only Scheduler agent + artifact replay use it) |
| `llm_dynamic_analyzer` | `modeling/llm_dynamic_analyzer.py` | What v2's Analyze flow runs; LLM code-gen, no planner, no provenance, no eval coverage |
| `nl_query` code-gen | `ui/nl_query.py` (+ `action_center.py`) | RAG-backed NL→pandas; unmounted (v1-only surface) |
| v2 keyword chat | `ui/dashboard.py::_generate_chat_response` | Hardcoded keyword FAQ responder; no LLM/planner/logging |

**Decision:** consolidate on CascadePlanner. `llm_dynamic_analyzer` and the `nl_query`
code-gen become **registered ToolRegistry tools** so "LLM writes custom code" is a plan step
the planner can choose, retry, and be measured on. The keyword responder may survive as the
*first rung* of the chat cascade (cheap deterministic floor) only if the contribution matrix
shows it earns its place.

### Half-wired learning loops

| Feature | Broken link | Fix |
|---|---|---|
| Tool weights (`ToolWeight`) | Written by `learn_from_execution`; `get_best_tool_for_intent`/`get_tool_weights` have zero callers | Consume for fallback/alternative ordering (matrix config `+tool_weights`) |
| Learned-pattern `fail_count` | Never incremented; confidence only ratchets up — learner cannot unlearn | Increment + decay confidence when a learned-source plan fails |
| `intent_patterns` table | Written every execution, never read | Wire behind a flag, measure, keep or delete based on lift |
| `ExampleStore` | Zero writers, zero readers | Resurrect as few-shot channel: promote rated successes in; retrieve top-k into LLM prompts (`+few_shot`) |
| Interaction ratings | Thumbs up/down stored; `get_frustration_signals`/`get_success_rate` have zero callers | `PlanLearner.learn_from_feedback()` batch job; report feedback-utilization stat |
| VectorStore teach loop | Teach (write) and RAG (read) both v1-only surfaces | Remount in v2; optionally feed `_llm_generate_plan` context (`+rag`) |
| `feedback/ratings.json` | v2 writes; read only by tests | Surface avg rating or drop |
| `role_corrections` | Stored by `agent_recipes/role_review`; loaded only by own tests (v2 uses `merge_user_labels`) | Consolidate the two systems |
| Run artifacts / `replay_failures` | Every chat plan saved for replay; replay panel unmounted | Remount in v2 dev area; add artifact→golden-query promotion |

### Dead / stale code

- `orchestration/orchestrator.py` — imports `chatbot.decision`, deleted in commit `6967880`.
  Would `ImportError` if called. **Delete.**
- `orchestration/tool_registry.py` imports `execute_analysis_with_retry` from `ui.chat_logic`
  — layering inversion (orchestration ← ui). **Move the executor into `orchestration/`.**
- `orchestration/orchestrate_workflow.py` was deleted from git in `6967880` while `main.py`,
  `cli.py`, and `adm/__init__.py` still import it; restored and committed in `b97f4de`.
  Remaining item: **complete the migration off it** — the architecture audit schedules it
  for deprecation, not removal.

## Phased plan

### Phase 1 — Provenance instrumentation (no behavior change) — DONE 2026-07-15
- `RoutingDecision` dataclass: full intent score vector, chosen intent, confidence, method
  (`regex` / `llm` / `default`), matched patterns. `classify_intent_detailed()` with the
  existing `classify_intent()` signature preserved as a wrapper.
- `ExecutionPlan.metadata` gains `plan_source` (`learned` / `template` / `llm`) and the
  routing decision; steps record input-resolution path
  (`static` / `learned_inputs` / `llm_resolved` / `semantic_fix`).
- Eval report surfaces provenance columns.
- Rides along: `fail_count` fix (negative feedback for learned patterns) and the
  tool_registry layering-inversion fix.
- **Gate:** existing tests green; `python -m evals` still 100% deterministic pass.

### Phase 2 — Contribution matrix
- `PlannerConfig` on `CascadePlanner.__init__`: per-seam switches (`llm_intent`, `llm_plan`,
  `llm_inputs`, `learned_plans`, `learned_inputs`, later `+tool_weights`, `+few_shot`,
  `+rag`) plus gate thresholds as fields (defaults = today's literals: 0.5 / 0.6 / 0.6 / 0.7).
- `python -m evals --matrix`: named configs (`floor`, `+llm_intent`, `+llm_plan`,
  `+llm_inputs`, `+learner`, `full`) run against the golden set. LLM configs use a pinned
  local model at temperature 0, recorded in the report; skipped with a note when absent.
  Learner configs seed from fixture DBs in temp dirs — never `local_data/`.
- Report: pass rate per config, per-intent delta vs floor, flip table (rescued vs broken).
- Router-accuracy fixture: labeled query → expected intent + expected method, testing
  `classify_intent_detailed` in isolation (analog of Ingist's router accuracy JSON).
- **Matrix and LLM modes stay separate from the default `python -m evals` run** — the
  deterministic floor remains the fast, always-green default (decision 2026-07-14).
- **Gate:** `floor` config byte-identical to today's default run.

### Phase 3 — Blend sweeps
- `python -m evals --sweep <param>`: grid over any `PlannerConfig` threshold; JSON + report
  of pass rate per value per intent.
- Interpretation rule baked into the report: with ~40 golden queries, prefer plateaus over
  peaks; a cliff is a prompt to add golden queries near it, not to tune onto it.

### Phase 4 — Anchored dynamic emphasis
- `source_weights` table in PlanLearner (`source, intent, uses, successes, failures`),
  Bayesian like `ToolWeight`, fed by Phase 1 provenance.
- Planner consults source weights per intent under the two constraints from the design
  principles (anchor init; ±0.15 clamp; template path never disabled).
- Feedback bridge: `learn_from_feedback()` consumes rated interactions (positive →
  reinforce pattern/source weights + ExampleStore candidate; negative → decay).
- Artifact→golden promotion: `python -m evals --promote <artifact_id>` converts a saved
  failed plan into a golden-query regression case.
- `intent_patterns` fate decided by matrix measurement.
- **Gates:** empty DB ⇒ results identical to Phase 2/3 baseline; adversarially seeded
  stats stay inside the clamp; `full` config pass rate ≥ `floor` (enforced via
  `--fail-under`).

### Workstream A (parallel) — v2 chat port
- ~~Port v1's chat wiring into v2's `render_chat()`: `chat_logic.cascade_execute` +
  `feedback_handler` buttons + interaction logging + artifact saves.~~ **Done
  2026-07-15** — the keyword responder survives as the gated first rung
  (regex-only intent check keeps actionable queries on the planner), with
  glass-box provenance captions and per-message feedback buttons.
  `legacy/dashboard_v1.py` remains the reference — keep it until full parity.
- Then remount, in order of value: learning-progress panel, teach mode, `replay_failures`
  (dev area), Action Center panels.
- Longer term: v2's Analyze flow also routes through the planner (full consolidation),
  with `llm_dynamic_analyzer` as a registered tool.

## Decisions log

- **2026-07-14** — LLM/matrix eval modes separate from the deterministic default run.
- **2026-07-14** — Full consolidation on CascadePlanner, including v2's Analyze flow;
  rival NL paths become ToolRegistry tools.
- **2026-07-14** — v2 keyword chat may stay only as a measured first rung of the cascade.
- **2026-07-14** — v1 dashboard stays in `legacy/` until the port reaches parity.

## Estimated effort

Phase 1 ≈ half a day; Phase 2 ≈ 1–2 days; Phase 3 ≈ half a day; Phase 4 ≈ 1–2 days;
Workstream A ≈ 1–2 days. All inside `orchestration/`, `evals/`, and `ui/` — no new
subsystems.
