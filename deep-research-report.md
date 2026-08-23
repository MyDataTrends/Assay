# Deep Technical Assessment of the Minerva Codebase

## Executive summary

This assessment **did have repository access** via the uploaded snapshot (`/mnt/data/Minerva-main.zip`, extracted to `/mnt/data/minerva_latest/Minerva-main`). However, the snapshot **does not include the `.git/` directory**, so I **cannot** produce a true “recent commits” timeline or authoritative “new vs changed” diffs from Git history (no commit SHAs, authors, dates, or CI logs). I *can* still rigorously assess the **current** structure and behavior from primary sources (the repo’s own modules, tests, and docs).

Key findings (most important first):

- **High severity: deterministic FILTER and generic TRANSFORM plans are currently non-functional** due to unresolved placeholders (`__infer_operator__`, `__infer_value__`, `__llm_generate__`) that are never resolved into valid tool inputs, causing tool failures or schema validation failures. Evidence: deterministic plan templates include those placeholders (orchestration/cascade_planner.py:L266-L330), but placeholder resolution only fills x/y/column/group/agg and never fills operator/value/operations (orchestration/cascade_planner.py:L674-L731). Tool execution requires a valid operator and operations list (orchestration/tool_registry.py:L133-L153, L192-L214, L349-L361).

- **High severity: legacy LLM→codegen→`exec()` execution remains present and actively used (not fully replaced) in scheduling automation**, creating a meaningful privilege escalation and data exfiltration risk. Evidence: `safe_execute()` directly calls `exec()` with only a string blocklist (ui/chat_logic.py:L351-L378). `SchedulerAgent` imports and uses that exact path for scheduled runs (agents/scheduler.py:L97-L167).

- **Medium-high severity: the tool sandboxing model is inconsistent across the system.** You have a more robust AST-based sandbox for the LLM dynamic analyzer (modeling/llm_dynamic_analyzer.py:L214-L356), but scheduled automation uses the weaker blocklist `exec()` path.

- **Medium severity: PlanLearner’s “confidence” can become misleading because failures do not decrement pattern success.** Patterns only update on success (orchestration/plan_learner.py:L224-L230, L281-L359), and there is no mechanism to increment `fail_count` for a matching pattern on failed runs. This risks “overconfident” reuse.

- **Medium severity: the doc claims GitHub Actions CI exists, but no `.github/workflows` is present in the snapshot.** The Feb 2026 readiness report asserts “GitHub Actions CI for automated testing” (docs/MVP_Readiness_Report.md:L65-L71), but the extracted tree contains no workflow definitions.

- **Positive (core architecture): the Cascade Planner + Tool Registry + Artifact Store forms a cohesive orchestration “kernel”** with deterministic execution traces, dependency checks, retries, step-level and tool-level fallbacks, and active learning hooks (orchestration/cascade_planner.py:L360-L534; orchestration/tool_registry.py:L421-L483; orchestration/run_artifacts.py:L138-L206; orchestration/plan_learner.py:L196-L231). Once the placeholder slot-filling is fixed, this becomes a strong backbone for business automation.

## Repository structure and snapshot limitations

### Structure overview

Top-level structure indicates a multi-surface system: Streamlit UI, orchestration engine, agent stack, MCP server, modeling pipeline, and learning/feedback subsystems. Examples of “spines”:

- **Orchestration kernel:** `orchestration/` contains the cascade planner, tool registry, plan learner, workflow manager, and artifact storage.
- **User-facing UI:** `ui/` includes Streamlit dashboards and chat logic; it contains both the legacy LLM-codegen path and partial integration points for the cascade planner.
- **Agentic infrastructure:** `agents/` contains a BaseAgent framework (dry-run by default), a Conductor orchestrator, and multiple specialized agents (agents/base.py:L94-L140; agents/conductor.py:L25-L87; agents/cli.py:L20-L118). Separately, there is also a `SchedulerAgent` for recurring analysis (agents/scheduler.py:L1-L195) that is **not** built on `BaseAgent`.
- **MCP server:** `mcp_server/` implements an MCP JSON-RPC server with tool registration and session management (mcp_server/server.py:L1-L120).
- **Learning & telemetry:** `llm_learning/interaction_logger.py` implements SQLite-backed interaction telemetry and gamification/milestones.

### Snapshot limitations affecting “recent commits”

Because `.git/` is absent, I cannot:

- list or compare commit diffs,
- attribute “recent additions” to specific commits,
- inspect CI logs,
- verify whether the Feb 2026 doc claims match the true repository state.

What I *can* do reliably is infer “recentness” from explicit in-repo artifacts and docs:

- The repo includes generated digests and reports dated **2026-02-17** (agents/digests/2026-02-17.md:L1-L45; reports/test_job_1_20260217_001823.md:L1-L15).
- The repo includes a status document “Updated: February 2026” (docs/MVP_Readiness_Report.md:L1-L4).

**Issue (medium): generated operational artifacts appear present in the repo snapshot** (digest + reports). If these originated from local runs they can leak sensitive operational context and should generally be excluded from version control. Evidence: agents/digests/2026-02-17.md exists and contains agent results; reports/test_job_1_20260217_001823.md exists and contains computed results.

## Cascade planner and closed-loop orchestration

This section covers the cascade planner, tool registry, plan execution, intent classification, placeholder resolution, dependencies, fallbacks, and telemetry/learning.

### Current design and dataflow

The cascade planner implements:

- **Intent classification:** deterministic regex patterns plus LLM fallback classification when regex confidence is low (orchestration/cascade_planner.py:L115-L213).
- **Plan construction cascade:** learned plan → deterministic template plan → LLM-generated plan fallback (orchestration/cascade_planner.py:L373-L397).
- **Execution loop:** dependency checks → placeholder resolution → semantic column auto-correction → tool invocation with retries → step-level fallback → logging and learning (orchestration/cascade_planner.py:L416-L534).
- **Closed-loop learning:** logs executions to InteractionLogger and updates PlanLearner tool weights/patterns (orchestration/cascade_planner.py:L797-L834).

Below is the execution loop as actually implemented.

```mermaid
flowchart TD
  A[User query + context(df)] --> B[classify_intent()]
  B --> C{learned plan available?}
  C -- yes --> D[create_plan_from_pattern]
  C -- no --> E{deterministic template plan?}
  E -- yes --> F[PLAN_BUILDERS[intent]]
  E -- no --> G[_llm_generate_plan]

  D --> H[ExecutionPlan]
  F --> H
  G --> H

  H --> I[execute(plan)]
  I --> J{deps satisfied?}
  J -- no --> J2[mark step failed: deps]
  J -- yes --> K[_resolve_inputs placeholders]
  K --> L{unresolved __... ?}
  L -- yes --> M[_llm_resolve_inputs (learned+heuristic)]
  L -- no --> N[semantic column autocorrect]
  M --> N
  N --> O[invoke_tool(tool, inputs) retry/backoff]
  O --> P{success?}
  P -- no --> Q{step fallback_tool?}
  Q -- yes --> R[invoke_tool(fallback_tool)]
  Q -- no --> S[record failure]
  R --> T[record step result]
  P -- yes --> T
  T --> U[plan status success/partial/failed]
  U --> V[_log_execution: InteractionLogger + PlanLearner]
```

### Concrete issues, severity, and remediations (cascade planner core)

The table below focuses on correctness blockers and “business automation readiness” for the cascade planner.

| Area | Concrete issue | Severity | Evidence | Actionable remediation (code-level) |
|---|---|---:|---|---|
| Placeholder resolution | FILTER plans include `__infer_operator__` and `__infer_value__`, but `_llm_resolve_inputs()` never resolves them, causing tool runtime failure (“Unknown operator”) or nonsense filtering. | **High** | Filter plan placeholders (orchestration/cascade_planner.py:L266-L281); resolver only fills x/y/column/group/agg (orchestration/cascade_planner.py:L674-L731); filter tool rejects unknown ops (orchestration/tool_registry.py:L133-L153). | Implement deterministic operator/value extraction for common patterns (“greater than 15”, “between 1 and 5”, “contains foo”). If extraction fails, call an LLM slot-filler constrained to a strict JSON schema. Example patch sketch below. |
| Placeholder resolution | Generic TRANSFORM plans set `operations="__llm_generate__"` for `pandas_transform`, but there is no mechanism to generate operations; tool requires a list and will hard-fail validation. | **High** | Transform template (orchestration/cascade_planner.py:L301-L330); tool requires list (orchestration/tool_registry.py:L349-L361); unresolved placeholder check triggers `_llm_resolve_inputs()` but it does not handle `operations` (orchestration/cascade_planner.py:L457-L462; L674-L731). | Add `_generate_operations_via_llm(query, df)` returning a validated list of operations. Also add a deterministic operations generator for common transforms. Tie this to `Tool.requires_llm` metadata. |
| Tool validation | `Tool.validate_inputs()` only checks dataframe/str/list types; it does not validate `dict`, `bool`, `int`, etc., despite schemas declaring those types. | Medium | Validator only handles three types (orchestration/tool_registry.py:L75-L93), but schemas include `dict`, `bool`, `int` (orchestration/tool_registry.py:L304-L330, L384-L387). | Extend type checks. Also filter tool invocation kwargs to the schema keys to reduce unexpected parameters entering handlers. |
| Partial success semantics | `ExecutionResult.success=True` for PARTIAL plans (some steps fail). This can mask failure in automation contexts. | Medium | Status logic sets `success=True` even if plan.status=PARTIAL (orchestration/cascade_planner.py:L510-L519). | Change `ExecutionResult` to include `status` or `partial` flag; set `success` to “all steps succeeded” and expose partial separately. |
| Dependencies | Dependencies are checked, but execution order is still linear; there is no topological sort or `SKIPPED` status. Dependent failures are marked as FAILED (not SKIPPED). | Medium | Dependency check exists (orchestration/cascade_planner.py:L441-L449) but no DAG scheduling; also uses FAILED state for dependency skip. | Add `PlanStatus.SKIPPED`. Perform topological ordering and optionally parallelize independent branches. |
| Learning loop | Pattern confidence only increases on success; failure signals are not captured into `fail_count`, so confidence can become inflated. | Medium-high | Learns patterns only if result.success (orchestration/plan_learner.py:L224-L230); `_learn_pattern` never called on failures; `fail_count` not updated elsewhere. | Update matching pattern on failure: increment `fail_count`, recompute confidence, and store. |
| Learned intent patterns | The learner stores `intent_patterns` in DB, but `classify_intent()` does not consult them. | Medium | Learner writes intent_patterns (orchestration/plan_learner.py:L360-L383). Classifier uses only static regex list + LLM fallback (orchestration/cascade_planner.py:L115-L213). | Add an intermediate step: consult learned intent patterns before invoking LLM fallback. |

### Patch sketches for the two correctness blockers (FILTER and TRANSFORM)

Below are deliberately constrained sketches (safe-by-default) rather than full drop-in code.

**Patch sketch: deterministic FILTER slot filling + LLM constrained fallback**

```python
# orchestration/cascade_planner.py (inside CascadePlanner)

_ALLOWED_OPS = {
  "==": ["equals", "equal to", "is"],
  "!=": ["not equal", "is not"],
  ">":  ["greater than", "above", "over"],
  "<":  ["less than", "below", "under"],
  ">=": ["at least", "greater than or equal"],
  "<=": ["at most", "less than or equal"],
  "contains": ["contains", "has", "includes"],
}

def _infer_filter_from_query(self, query: str, df) -> dict:
    q = query.lower()
    # 1) column: pick best matching column name mentioned in query
    cols = list(df.columns)
    mentioned = [c for c in cols if str(c).lower() in q]
    column = max(mentioned, key=len) if mentioned else cols[0]

    # 2) operator + value: common numeric patterns
    m = re.search(r"(>=|<=|==|!=|>|<)\s*([-+]?\d*\.?\d+)", q)
    if m:
        op = m.group(1)
        val = float(m.group(2)) if "." in m.group(2) else int(m.group(2))
        return {"column": column, "operator": op, "value": val}

    # 3) language patterns
    m = re.search(r"(greater than|less than|at least|at most)\s+([-+]?\d*\.?\d+)", q)
    if m:
        phrase = m.group(1)
        val = float(m.group(2)) if "." in m.group(2) else int(m.group(2))
        op = ">=" if phrase == "at least" else "<=" if phrase == "at most" else ">" if "greater" in phrase else "<"
        return {"column": column, "operator": op, "value": val}

    raise ValueError("Could not infer filter operator/value")
```

Then in `_llm_resolve_inputs()`, if `operator/value` are still placeholders, call `_infer_filter_from_query()`; if it fails, call an LLM slot-filler that returns *only* `{column, operator, value}` and you validate `operator` against an allowlist.

**Patch sketch: TRANSFORM operations generation tied to `pandas_transform`**

```python
def _generate_ops_llm(self, query: str, df) -> list[dict]:
    # Prompt LLM to produce:
    # [{"operation": "fill_missing", "params": {...}}, ...]
    # Validate:
    # - operation in {"filter","group_by","select","sort","fill_missing"}
    # - params keys match corresponding handler signature
    # - columns exist in df
    # - list length <= N
    ...
```

### Tool registry: safety strengths and gaps

Strengths:

- Central registry replaces free-form execution with registered functions and retry/backoff (orchestration/tool_registry.py:L421-L483).
- Tool-level fallbacks exist (e.g., `data_profiler → basic_stats`, `chart_generator → table_display`) (orchestration/tool_registry.py:L261-L279, L364-L390).

Gaps:

- Type validation is incomplete (discussed above).
- There is no resource limiting (timeouts/memory caps) per tool invocation; a large dataframe operation can lock UI threads.

## AI-agent orchestration for business automation

There are two distinct “agent” systems in the repo:

1) **The BaseAgent/Conductor ecosystem** (devops/community automation oriented):
- `BaseAgent` defines dry-run safety defaults (`dry_run=True`) and escalation reporting (agents/base.py:L94-L103).
- `ConductorAgent` orchestrates sub-agents, compiles digests, and writes the digest to disk even in dry-run (agents/conductor.py:L41-L86, L199-L208).
- `AdvocateAgent` triages GitHub issues via LLM + heuristics and can auto-label/respond if not dry-run (agents/advocate.py:L37-L132, L151-L220).
- `SentinelAgent` runs pytest + ruff via subprocess to score PR quality and gate review (agents/sentinel.py:L20-L120).

2) **The SchedulerAgent + Action Agent ecosystem** (business automation oriented):
- `SchedulerAgent` schedules recurring analysis jobs and runs LLM-generated code via `ui.chat_logic.safe_execute()` (agents/scheduler.py:L97-L167).
- `WorkflowManager → AgentTrigger → execute_actions()` publishes notifications, writes results to SQLite, optionally sends to SNS, and optionally calls external “recipes” endpoints (orchestration/workflow_manager.py:L245-L340; orchestration/agent_trigger.py:L9-L31; agents/action_agent.py:L1-L132; agent_recipes/*.py).

### What’s solid for business automation

- There is a clear **workflow pipeline**: preprocess → enrich → analyze → outputs → agent actions (orchestration/orchestrate_workflow.py:L1-L110; orchestration/workflow_manager.py:L1-L340).
- There is a clear **action hook point**: `trigger_agent_actions()` called after outputs generation (orchestration/workflow_manager.py:L245-L340).
- There is at least partial **human-in-the-loop** logic: role review recipe prompts for corrections and stores them (agent_recipes/role_review.py:L1-L40).

### Concrete issues, severity, and remediations (agent orchestration)

| Area | Concrete issue | Severity | Evidence | Actionable remediation |
|---|---|---:|---|---|
| Scheduling automation | Scheduled jobs run **LLM-generated code via `exec()`** with weak blocklist checks. | **High** | Scheduler uses `generate_analysis_code` + `safe_execute` (agents/scheduler.py:L105-L132). `safe_execute` calls `exec()` (ui/chat_logic.py:L351-L378). | Replace scheduler execution path with the cascade planner tool registry (preferred) or the AST-sandbox engine from `llm_dynamic_analyzer` (modeling/llm_dynamic_analyzer.py:L214-L356). |
| Governance consistency | `BaseAgent` has dry-run safety, but the core business automation actions (`execute_actions`) are not controlled by the same mechanism and may send notifications/publish SNS based on env vars. | Medium-high | `ActionAgent` always calls `_send_notification` and `_record_result` (agents/action_agent.py:L41-L78). Recipes can call external APIs (agent_recipes/anomaly_alert.py:L1-L31; reorder.py:L1-L31). | Introduce a unified “ActionPolicy” and require explicit approval or dry-run gating consistently across all action-producing modules. |
| Supervision | There is no centralized supervisor that evaluates “should this action run now?” across scheduler + workflow-triggered actions. | Medium | Scheduler is standalone; workflow-triggered actions are direct (agents/scheduler.py:L97-L167; orchestration/agent_trigger.py:L9-L31). | Add an “Action Supervisor” layer: validate action intent, enforce rate limits, require confidence thresholds, and log every outbound effect. |
| Audit | Actions and scheduled reports write to local files/SQLite, but do not produce a consistent cross-system audit record tied to the orchestration artifacts (plan_id, dataset hash, approvals). | Medium | Results recorded to SQLite “action_log.db” (agents/action_agent.py:L16-L112). Scheduler writes markdown reports (agents/scheduler.py:L142-L166). ArtifactStore exists but isn’t used here. | Standardize on ArtifactStore and include action events as part of the run artifact metadata. |

## Security, safety, failure modes, and governance

### Tool sandboxing and privilege escalation

You effectively have **three** execution models:

1) **Tool registry execution (good baseline)**  
Registered handlers, retries, fallbacks; no arbitrary code execution (orchestration/tool_registry.py:L421-L483).

2) **AST-validated code sandbox (stronger than blocklist)**  
The LLM dynamic analyzer validates AST, bans imports, restricts builtins, and exposes only allowlisted symbols (modeling/llm_dynamic_analyzer.py:L214-L356).

3) **Blocklist `exec()` (weak; highest risk)**  
`safe_execute` uses a string blocklist and then calls `exec()` with full Python semantics available (ui/chat_logic.py:L351-L378). This is historically difficult to secure.

**Highest-risk path today:** recurring scheduled automation uses the weakest execution mode (agents/scheduler.py:L105-L132).

### Data leakage risks (telemetry & artifacts)

- ArtifactStore snapshots the first rows (`sample_data`) and stores query text, steps, and outputs (orchestration/run_artifacts.py:L33-L59, L138-L206). That can expose PII if the dataset contains it.
- InteractionLogger stores prompts/responses and execution success in a home-directory SQLite DB (llm_learning/interaction_logger.py:L70-L132, L165-L214). It does not enforce redaction at the point of logging.

### Concrete issues, severity, and remediations (security/governance)

| Risk | Concrete issue | Severity | Evidence | Remediation |
|---|---|---:|---|---|
| RCE / escalation | `exec()` used for LLM-generated code with only a string blocklist; scheduler automation uses it. | **High** | `exec()` in ui/chat_logic.py:L351-L378; scheduler imports/uses `safe_execute` (agents/scheduler.py:L105-L132). | Deprecate blocklist exec; move scheduling to tool registry or AST sandbox. Treat as a hard “no-go” for business automation. |
| PII retention | ArtifactStore keeps sample rows and outputs by default. | High | Sample snapshot saved (orchestration/run_artifacts.py:L33-L59, L160-L183). | Add a config flag: `ARTIFACTS_INCLUDE_SAMPLE=false` default for production; redact using the existing sanitize/redaction utilities before writing. |
| Misleading learning confidence | LearnedPattern confidence increases but failure counts don’t update; risks repeated bad plans in automation. | Medium-high | Pattern learned only on success (orchestration/plan_learner.py:L224-L230). | Track failures; require confidence decay; gate plan reuse by minimum observation counts and rolling success rate. |
| Action governance | Outbound recipes + notifications lack centralized approval gating. | Medium-high | Recipes call external endpoints when configured (agent_recipes/*.py); notifications triggered automatically (agents/action_agent.py:L41-L78). | Add an ActionPolicy and require explicit enablement per action type + human approval for high-impact actions. |

## Testing/CI, performance/scalability, and UX integration

### Test coverage and current runnability

The repo includes substantial tests for orchestration and agents (e.g., tests/test_closed_loop.py; tests/test_robustness.py; tests/test_true_llm_fallback.py). For example:

- Dependency skipping and step fallback are explicitly tested (tests/test_robustness.py:L17-L78).
- LLM plan generation JSON parsing is tested (tests/test_true_llm_fallback.py:L15-L58).

However, **the test suite requires dependencies like `moto`** because `tests/conftest.py` imports it unconditionally (tests/conftest.py:L4-L8). The dependency is declared in requirements (requirements.txt includes `moto`), but in constrained environments missing it, the suite is blocked at import time.

**Key coverage gap:** there are no tests asserting that deterministic FILTER and generic TRANSFORM plans actually execute successfully end-to-end—this is why the placeholder-resolution blockers can ship unnoticed.

### CI status (in this snapshot)

- A Feb 2026 report claims “GitHub Actions CI for automated testing” (docs/MVP_Readiness_Report.md:L65-L71).
- The extracted snapshot contains **no** `.github/workflows` directory, so CI cannot be verified from this artifact alone.

### Performance and scalability

Factors that will materially drive latency and scalability:

- **Retries and exponential backoff** in tool invocation can add seconds to a single failed step (0.5s + 1s + 2s…) (orchestration/tool_registry.py:L451-L473). This is great for robustness but can surprise UI latency expectations.
- **SQLite writes on every execution**: the learner updates tool weights and patterns in SQLite (orchestration/plan_learner.py:L262-L279, L336-L358); InteractionLogger writes per execution (orchestration/cascade_planner.py:L808-L834). Under concurrent usage, SQLite “database locked” issues are plausible.
- **LLM tokens**: `_llm_generate_plan()` requests up to 1000 tokens (orchestration/cascade_planner.py:L617-L660); this may be expensive/slow depending on the configured model/provider.

On the “GIF/ffmpeg” point: this repo snapshot does **not** contain a video→GIF pipeline or ffmpeg integration. Any encoding constraints you observed are therefore an **environment/runtime constraint** rather than a codebase module concern.

### UX integration points: what exists vs what’s wired

- `ui/chat_logic.py` contains functions for cascade intent detection and cascade execution (ui/chat_logic.py:L56-L144), but within this file snapshot there’s no evidence the main chat loop actually routes through `should_use_cascade()`—the functions are present but integration appears incomplete.
- `ui/replay_failures.py` exposes a UI panel to replay failed executions from ArtifactStore (ui/replay_failures.py:L21-L120), but there is no evidence it is embedded in the main dashboard pages from this snapshot alone.
- Dev settings include a “Trace Executions” toggle (ui/dev_settings.py:L60-L120), but the cascade planner does not consult this flag for trace verbosity.

### Concrete issues, severity, and remediations (tests/CI/perf/UX)

| Area | Issue | Severity | Evidence | Remediation |
|---|---|---:|---|---|
| Tests | End-to-end execution tests do not catch FILTER/TRANSFORM placeholder failures. | **High** | FILTER placeholders exist (orchestration/cascade_planner.py:L266-L281) and resolver doesn’t fill them (orchestration/cascade_planner.py:L674-L731). | Add integration tests: run `planner.plan()` + `planner.execute()` on a small DataFrame for FILTER and TRANSFORM intents and assert success. |
| CI | Doc claims GitHub Actions CI but workflows are not present in snapshot. | Medium | Claim (docs/MVP_Readiness_Report.md:L65-L71). | Add `.github/workflows/ci.yml` to run pytest + lint + type checking; publish coverage. |
| Perf | Tool retries + backoff can cause multi-second latency spikes. | Medium | Backoff loop (orchestration/tool_registry.py:L451-L473). | Add config to cap backoff in UI mode; or short-circuit retries for deterministic schema errors. |
| UX | Artifact replay UX exists but appears not embedded into main dashboards (inferred from lack of references). | Medium | Replay component exists (ui/replay_failures.py), but no cross-references found in snapshot. | Add a small “Replay last failure” widget in the dashboard sidebar and link it to ArtifactStore. |

## Appendix: comparison tables and remediation artifacts

### “Old vs new” behavior comparison (execution engine)

Since Git history isn’t available, the most meaningful “old vs new” comparison in this snapshot is **legacy LLM code execution vs the new tool-registered cascade runtime**.

| Dimension | Legacy path: LLM→generated code→`exec()` | New path: intent→plan→tool registry |
|---|---|---|
| Execution surface | Arbitrary Python code (ui/chat_logic.py:L351-L378) | Registered handlers only (orchestration/tool_registry.py:L421-L483) |
| Safety model | String blocklist (fragile) | Schema validation + allowlisted tools |
| Observability | Weak (unless separately logged) | Step status, retries, artifacts, learning hooks (orchestration/cascade_planner.py:L416-L534; run_artifacts.py:L138-L206) |
| Determinism | Low | Medium-high for deterministic plans; depends on placeholder slot filling |
| Business automation suitability | Risky for unattended runs | Stronger baseline once FILTER/TRANSFORM are fixed |

### Mermaid sequence diagram: learning loop

```mermaid
sequenceDiagram
  participant U as User/UI
  participant P as CascadePlanner
  participant T as ToolRegistry
  participant L as PlanLearner
  participant I as InteractionLogger
  participant A as ArtifactStore (UI)

  U->>P: plan(query, context)
  P->>P: classify_intent()
  P->>L: get_suggested_plan(intent, query)
  P-->>U: ExecutionPlan

  U->>P: execute(plan, context)
  loop for each step
    P->>P: resolve placeholders
    P->>T: invoke_tool(tool, inputs)
    T-->>P: ToolResult
  end

  P->>I: log(prompt, response, success, latency)
  P->>L: learn_from_execution(plan, result, resolved_inputs)
  U->>A: save(plan, result, context) (when UI calls store.save)
```

### Minimal “must-fix before business automation” checklist

1) Fix FILTER and TRANSFORM placeholder resolution blockers (orchestration/cascade_planner.py:L266-L330; L674-L731).  
2) Remove or sandbox `exec()` from scheduled automation (agents/scheduler.py:L105-L132; ui/chat_logic.py:L351-L378).  
3) Add failure-aware learning updates (orchestration/plan_learner.py:L224-L230).  
4) Add CI workflows and execution tests for FILTER/TRANSFORM and scheduling safety (docs/MVP_Readiness_Report.md:L65-L71).  
5) Add governance defaults: disable outbound actions by default, require explicit allowlisting and approval paths for production (agents/action_agent.py:L41-L132; agent_recipes/*.py).