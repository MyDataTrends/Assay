# Assay — Work Plan

> ## Status: COMPLETE (2026-08-22)
>
> All 16 tickets executed and committed on `feat/planner-provenance-chat-port`
> (`git log --grep="P0-\|P1-\|P2-"`). Full suite green (339 passed, 1 skipped);
> planner evals at 100% (24/24). Notable deviations from ticket text, found
> during the pre-execution code audit:
>
> - **P0-1**: an extra latent blocker was fixed — `TextModel` was function-local
>   and unpicklable, so the WorkflowManager pipeline had never completed
>   end-to-end. Also, `run_id` is not forwarded (DataPreprocessor treats it as
>   a tier-gated "rerun"), and two additional `dynamic_analyze` import sites
>   remain in unmounted v1 surfaces (`ui/action_center.py`, `ui/agent_control.py`).
> - **P0-2**: the real bug was deeper than the documented wrong key — the
>   WorkflowManager result carried no importance data at all; it is now
>   normalized into a top-level `feature_importance` dict.
> - **P0-4**: `category` is a semantic-enrichment domain tag, not an analysis
>   mode; analysis type flows via `select_and_run_analysis`'s
>   `modeling_decision` intent instead.
> - **P0-6**: the dead `orchestrator` import had already been removed; the fix
>   became restructuring `run_workflow`'s fallback chain.
> - **P2-4**: the registry wraps the existing `public_data` connectors instead
>   of reimplementing them; BLS has no connector yet and is documented as future.
> - **P2-5**: implemented as a results-page section rather than a tab to avoid
>   restructuring the working report layout.

Three priority tiers. Do P0 before anything else — these are bugs where the product contradicts its own claims. P1 connects components that exist but aren't wired. P2 builds the new architecture from the product vision.

Each ticket is scoped to be achievable in a single Claude Code session. Feed one ticket at a time into Claude Code along with the starter prompt in `claude-code-starter.md`.

---

## P0 — Fix the broken wiring

These tickets make existing claims true. None of them add new features — they fix gaps between what the UI implies and what the code does.

---

### P0-1: Fix "Start Analysis" routing

**Why this matters:** ADR-002. The entire documented analysis pipeline — WorkflowManager, LightGBM/XGBoost sweep, SHAP, semantic merge — is unreachable from the UI. Users get RandomForest n_estimators=50 whether they know it or not.

**File:** `ui/dashboard.py`

**Current behavior:**
```python
# Line 27
from modeling.llm_dynamic_analyzer import dynamic_analyze as run_workflow
```
The "Start Analysis" button calls `dynamic_analyze()`, which falls through to `_fallback_analyze()` in the default config.

**Intended behavior:**
Replace the import with a call to `orchestration.orchestrate_workflow.run_workflow`, which attempts the full WorkflowManager pipeline. Update `run_workflow()` in `orchestrate_workflow.py` to remove Strategy 2 (dead import — see P0-6) so the fallback chain is: WorkflowManager → descriptive stats, no broken intermediate step.

**Acceptance criteria:**
- `dashboard.py` no longer imports from `modeling.llm_dynamic_analyzer`
- Clicking "Start Analysis" invokes `WorkflowManager` (verify with a log statement or debug output)
- If WorkflowManager fails gracefully, falls back to descriptive stats, not a stack trace

**Do not touch:** `cascade_execute()`, `_chat_respond()`, anything in `ui/chat_logic.py`

---

### P0-2: Fix feature importance display

**Why this matters:** The results page has never rendered feature importance on any result ever produced. Users see nothing where they should see a chart.

**Files:** `ui/dashboard.py` (results rendering section)

**Current behavior:**
```python
fi = result.get("explanations", {}).get("feature_importances")  # wrong key path
if isinstance(fi, list):                                          # wrong type check
    ...
```

**Intended behavior:**
The correct key is `result.get("feature_importance")` (top-level, no 's'). The value is a `dict` mapping column name → importance score, not a list. Render it as a horizontal bar chart sorted descending by importance value. Handle the case where the key is absent or the dict is empty with a graceful "not available" state rather than silent omission.

**Acceptance criteria:**
- Feature importance chart renders when `feature_importance` is present in the result dict
- Bars are sorted highest → lowest
- Empty/absent state shows a readable message, not a blank panel

---

### P0-3: Fix target column drop in LLM codegen

**Why this matters:** When LLM code generation is active, the user's target column selection is silently ignored. The generated function never receives it.

**File:** `modeling/llm_dynamic_analyzer.py`, function `_execute_generated_code()`

**Current behavior:**
```python
result = func(df.copy())  # target_col is not passed
```

**Intended behavior:**
1. Update the LLM prompt in `_build_analysis_prompt()` (or equivalent) to instruct the model to generate `def analyze(df, target_col=None):` instead of `def analyze(df):`
2. Pass target_col at call time: `result = func(df.copy(), target_col)`
3. The AST validator in `_validate_code_ast()` should not need changes — it validates structure, not signature

**Acceptance criteria:**
- Generated analysis function signature accepts `target_col`
- `target_col` is passed through at execution time
- Existing AST security validation continues to pass

---

### P0-4: Wire analysis type selection to run_workflow

**Why this matters:** The analysis type radio button (classification / regression / clustering / auto) sets `st.session_state.analysis_type` but it is discarded before analysis runs. ADR-001: persona context must flow into execution.

**File:** `ui/dashboard.py`

**Current behavior:**
`st.session_state.analysis_type` is set but `run_workflow(data, target)` never receives it.

**Intended behavior:**
Pass analysis type through to `run_workflow()`. Update `run_workflow()` in `orchestrate_workflow.py` to accept and forward it to WorkflowManager (which already has a `category` parameter that maps to this).

**Acceptance criteria:**
- `run_workflow(data, target, analysis_type)` signature exists
- `analysis_type` from session state is passed at call site in `dashboard.py`
- WorkflowManager receives it as the `category` parameter

---

### P0-5: Delete dead code in chat_logic.py

**Why this matters:** Legacy functions from the pre-CascadePlanner era make it impossible to understand what actually runs in the chat path. They are never called.

**File:** `ui/chat_logic.py`

**Functions to remove entirely:**
- `detect_intent()` — 4-rung legacy classifier, superseded by `_chat_respond()` in `dashboard.py`
- `should_use_cascade()` — always returns True, never called
- `cascade_detect_intent()` — maps CascadePlanner intents to 3 legacy categories, only used by `detect_intent()`
- `generate_visualization_code()` — v1 visualization codegen path
- `safe_execute_viz()` — v1 viz execution
- `fallback_visualization()` — v1 viz fallback

**Keep untouched:**
- `cascade_execute()` — this is the working path
- `get_planner()`, `get_artifact_store()` — used by `cascade_execute()`
- Any helpers called by `cascade_execute()`

**Acceptance criteria:**
- All six dead functions removed
- `cascade_execute()` and its helpers remain and pass existing tests
- No import errors after deletion

---

### P0-6: Fix orchestrate_workflow.py Strategy 2 dead import

**Why this matters:** `run_workflow()` Strategy 2 silently fails at import time, making the fallback chain unreliable. The failure is swallowed by a broad except block.

**File:** `orchestration/orchestrate_workflow.py`, function `run_workflow()`

**Current behavior:**
Strategy 2 tries:
```python
result = orchestrate_workflow(user_id=..., file_name=..., datalake_dfs=..., target_column=...)
```
`orchestrate_workflow()` at module level imports `from orchestration.orchestrator import orchestrate_dashboard`, which imports the deleted `chatbot/` module. This raises an ImportError that is silently caught.

**Intended behavior:**
Remove Strategy 2 entirely. The file already emits a `DeprecationWarning` pointing users toward CascadePlanner. The simplified fallback chain is:
1. WorkflowManager (via `orchestrate_workflow()` function — fix the broken import there separately or wrap it)
2. Descriptive stats

**Acceptance criteria:**
- `run_workflow()` no longer has a try/except block that silently swallows ImportError
- The fallback to descriptive stats (Strategy 3) remains as the final safety net
- No new ImportErrors introduced

---

### P0-7: Wire _call_llm() to LLM Manager

**Why this matters:** The LLM Manager infrastructure (`llm_manager/`, provider abstraction, registry, auto-scan) is completely bypassed by the analysis path. `_call_llm()` uses the old singleton interface from `preprocessing.llm_preprocessor`.

**File:** `modeling/llm_dynamic_analyzer.py`, function `_call_llm()`

**Current behavior:**
```python
from preprocessing.llm_preprocessor import llm_completion  # old interface
```

**Intended behavior:**
```python
from llm_manager.llm_interface import get_llm_completion
```
Use `get_llm_completion(prompt, max_tokens=..., temperature=...)` in place of the current call. The `ENABLE_LOCAL_LLM` flag check can remain or be replaced with `from llm_manager.llm_interface import is_llm_available` as the gate.

**Acceptance criteria:**
- `_call_llm()` uses `llm_manager.llm_interface.get_llm_completion()`
- No import from `preprocessing.llm_preprocessor` remains in this file
- `is_llm_available()` used as the guard instead of the hardcoded flag (or flag is wired to registry state)

---

## P1 — Connect what exists

These tickets surface functionality that is implemented but not exposed or not wired through to the user.

---

### P1-1: LLM settings UI with honest status

**Why this matters:** ADR-003, ADR-007. Settings page is cosmetic. Users have no way to know whether they have a working LLM, which model is active, or what analysis quality they're getting.

**File:** `ui/dashboard.py` (settings page section)

**Intended behavior:**
Replace cosmetic checkboxes with a three-tier LLM selector:
1. **Local GGUF** — shows current model name from `llm_manager.registry.get_active_model()`, a "Change model" button, and context window size
2. **Bring Your Own Key** — text inputs for OpenAI / Anthropic / Ollama API keys, stored in session (not persisted to disk unless user opts in), a "Test connection" button
3. **No LLM** — explicit opt-out; UI makes clear what features are unavailable

Status indicator: show `is_llm_available()` result as a visible badge on the settings page and in the sidebar/header. Never silently fall back without the user knowing.

**Acceptance criteria:**
- Three-tier selector is present and functional
- Current LLM status is visible at a glance
- BYOK inputs are available; keys are not logged or displayed after entry
- Settings changes persist in `st.session_state` for the duration of the session

---

### P1-2: Wire settings to analysis behavior

**Why this matters:** Even after P0-1 fixes routing, settings like "enable SHAP" and "advanced models" must actually reach the WorkflowManager.

**File:** `ui/dashboard.py`, `orchestration/orchestrate_workflow.py`

**Intended behavior:**
- Add `on_change` handlers to settings checkboxes that update session state
- Pass a `diagnostics_config` dict built from session state settings when calling `run_workflow()`
- `WorkflowManager` already accepts `diagnostics_config` — verify the parameter flows through

**Acceptance criteria:**
- Toggling SHAP on/off in settings changes whether SHAP runs in the next analysis
- "Advanced models" toggle enables/disables the LightGBM/XGBoost path
- Settings changes take effect on the next "Start Analysis" without requiring a page reload

---

### P1-3: Fix plan_learner feedback loop

**Why this matters:** Learning accumulates in SQLite but never influences runtime behavior. The system claims to learn; it does not.

**Files:** `orchestration/plan_learner.py`, `orchestration/cascade_planner.py`

**Gaps:**
1. `intent_patterns` table written by `_learn_intent_pattern()` but never read into `classify_intent_detailed()`
2. `tool_weights` computed and stored correctly but `get_best_tool_for_intent()` is never called in the plan-building hot path

**Intended behavior:**
1. In `classify_intent_detailed()`, add a lookup against `intent_patterns` before the LLM fallback. If a learned pattern matches the normalized query, use it and set `method="learned"` in the RoutingDecision.
2. In `PLAN_BUILDERS` or `CascadePlanner.plan()`, call `get_best_tool_for_intent()` to weight tool selection for intents that have learned preferences.

**Acceptance criteria:**
- A query that previously succeeded via learned pattern is routed with `method="learned"` on repeat
- `tool_weights` table influences tool selection for at least one intent type
- Negative feedback via `_record_pattern_failure()` correctly de-weights a learned pattern

---

### P1-4: Project persistence model

**Why this matters:** Every session is amnesia. The knowledge web (ADR-006) requires artifacts and confound tags to persist across sessions. This is the foundational change that makes everything else in P2 possible.

**New file:** `storage/project_store.py`
**New directory:** `local_data/projects/`

**Intended behavior:**
- A "Project" has a name, creation date, list of dataset references, list of artifact IDs, and confound tag index
- Projects stored as JSON in `local_data/projects/{project_id}/manifest.json`
- Dashboard gets a project selector at startup: "Open project" / "New project" / "Quick analysis (no project)"
- Artifacts produced during a session are saved to the active project

**Acceptance criteria:**
- `ProjectStore` class with `create()`, `load()`, `save()`, `list_artifacts()`, `add_artifact()` methods
- Dashboard shows project selector before file upload
- Running an analysis in a project context saves the result as an artifact in that project
- Reopening a project shows prior artifact history

---

## P2 — New architecture

These tickets build the product vision. Do not start P2 until P0 is complete and P1-4 (project persistence) is done.

---

### P2-1: Persona context schema and injection

**Why this matters:** ADR-001. Persona must flow into every query, routing decision, and artifact generation step.

**New file:** `orchestration/persona.py`

**Schema:**
```python
@dataclass
class PersonaContext:
    posture: str          # "validator" | "explorer" | "monitor" | "benchmarker" | "storyteller"
    domain: str | None    # e.g. "macroeconomics", "real estate", "consumer goods"
    industry: str | None  # user-stated industry
    audience: str | None  # "self" | "collaborator" | "decision_maker"
    confidence: float     # 0.0–1.0, how confident the inference is
    source: str           # "declared" | "inferred" | "default"
```

**Integration points:**
- `CascadePlanner.plan(query, context, persona)` — persona passed to LLM prompt enrichment
- `llm_manager.llm_interface.get_llm_completion(prompt, persona=persona)` — persona context appended to system prompt
- Inferred from leading turns of chat if not declared at session start

**Acceptance criteria:**
- `PersonaContext` dataclass exists and is importable
- `classify_intent_detailed()` can accept and return persona context
- At least one downstream prompt (in `llm_interface` or CascadePlanner) is enriched by persona context

---

### P2-2: Notebook artifact builder

**Why this matters:** ADR-004. CascadePlanner already generates executable Python per step. Notebook export is structurally near-free.

**New file:** `artifacts/notebook_builder.py`

**Intended behavior:**
`build_notebook(plan_result: dict) -> str` — converts a CascadePlanner execution result into a Jupyter notebook JSON string.

Structure:
- Cell 1: Markdown — session context (query, persona, timestamp)
- Per step: Code cell (the generated Python) + Markdown cell (step description, epistemic assessment if present)
- Final cell: Markdown — confound tags and notes

**Integration point:** After `cascade_execute()` succeeds, offer "Export as notebook" button in the chat result panel.

**Acceptance criteria:**
- `build_notebook()` produces valid `.ipynb` JSON for any CascadePlanner result
- The notebook runs without modification when opened in Jupyter
- Epistemic concerns from plan execution appear as commentary cells, not code

---

### P2-3: Confound tag system

**Why this matters:** ADR-006, ADR-007. Documented limitations become retrieval hooks. This is the mechanism by which the knowledge web forms over time.

**New table in `local_data/cascade_learning.db`:** `confound_tags`

Schema: `(id, project_id, artifact_id, domain, description, severity, created_at)`

**Intended behavior:**
- When the LLM epistemic mediator (ADR-003) flags a data quality issue or coverage gap during an analysis, it generates a confound tag and saves it
- Tags are displayed in the notebook artifact as commentary cells
- When a new analysis in the same project touches the same domain, existing confound tags are surfaced in the chat: "In [prior artifact], you noted that [confound]. This analysis may be relevant."
- Users can manually add confound tags via chat: "Note that this finding may be confounded by X"

**Acceptance criteria:**
- `confound_tags` table exists and is queried on each new analysis
- At least one automatic confound tag is generated when data quality is flagged
- Prior confound tags surface as a context note in the chat interface when domain matches

---

### P2-4: Connector registry — first-class public APIs

**Why this matters:** The core product vision is active data discovery, not passive file upload. The connector registry (ADR-001) is what makes research postures actionable.

**New file:** `connectors/registry.py`

**First-class connectors to implement:**

| Connector | API | Auth | Research postures |
|-----------|-----|------|-------------------|
| FRED | `api.stlouisfed.org/fred` | Free API key | Validator, Monitor, Benchmarker |
| Census Bureau | `api.census.gov` | Free API key | Explorer, Benchmarker |
| BLS | `api.bls.gov` | Free API key (or open) | Monitor, Benchmarker |
| World Bank | `api.worldbank.org` | Open | Explorer |

**Intended behavior:**
- `ConnectorRegistry.suggest(persona, query) -> list[Connector]` — returns ranked connector suggestions given posture and query intent
- Each connector implements `search(query) -> list[Dataset]` and `fetch(dataset_id) -> pd.DataFrame`
- In chat, after intent classification, if posture is Validator/Monitor/Benchmarker and no data is loaded, suggest relevant connectors: "Your question looks like it touches macro employment data. Want me to pull the relevant FRED series?"

**Acceptance criteria:**
- FRED connector implemented and tested with a real query (e.g., "unemployment rate")
- `ConnectorRegistry.suggest()` returns FRED for Validator posture with economic domain
- Fetched data loads as a DataFrame and can be passed to CascadePlanner

---

### P2-5: Presentation Builder stub

**Why this matters:** ADR-004. The Distill stage produces a notebook; the Persuade stage needs to distill it for an audience. This is the artifact that leaves Assay.

**New tab in results panel:** "Build Presentation"

**Intended behavior:**
- Takes the notebook artifact from the current session
- Prompts: "Who is the audience?" (self / collaborator / decision-maker) and "What is the core claim?"
- LLM extracts: thesis statement, 3 supporting evidence points, 2–3 key visuals, caveats (from confound tags)
- Output: self-contained HTML report (can be opened in browser, shared as a file) with the above, linked back to the source notebook

**Acceptance criteria:**
- "Build Presentation" tab appears after a successful analysis
- Audience selector and claim prompt are present
- Output is a valid, self-contained HTML file that renders in browser
- Output includes at least: thesis, evidence points, one chart, one confound note if present
