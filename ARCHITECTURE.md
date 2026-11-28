# Assay — Architecture & Product Decisions

This document is the product-layer complement to `CLAUDE.md`. Where CLAUDE.md describes what the code does, this document describes what it is supposed to do and the decisions that govern how it should be built going forward. Read both before touching any code.

---

## What Assay Is

Assay is a **research-to-persuasion platform** for data-curious decision-makers. It discovers, ingests, and semantically classifies data from the world; cross-references findings against known patterns; and distills the result into trustworthy artifacts the user can act on or share. The name is intentional: a metallurgical assay tests ore and produces a document of record. The product does the same — it does not flatter the user's thesis, it tells them what is actually in the data.

---

## The Assay Loop

Every feature in the product must map to one of these four stages. A feature that cannot be mapped should be questioned.

| Stage | Job |
|-------|-----|
| **Mine** | Discover and ingest data. Semantic classification identifies data type and surfaces linkages to known connectors and patterns. |
| **Verify** | Cross-reference findings against benchmarks. Assess epistemic fit — how well the available data actually addresses the question. Flag confounds and coverage gaps. |
| **Distill** | Notebook-format artifact with embedded commentary, epistemic assessments, and confound tags. Documented limitations become future retrieval hooks. |
| **Persuade** | Presentation Builder extracts thesis, strongest evidence, and key visuals into a format calibrated for the decision-making audience. Linked back to the source notebook. |

---

## Architecture Decision Records (summary)

Full rationale is in `assay-foundations.html`. These are the binding decisions.

**ADR-001 — Persona as first-class execution context.**
User persona (research posture, domain, typical audience) is stored as a structured schema and injected into every query, routing decision, and artifact generation step. It is not a UI filter. Persona is inferred from chat intent when not explicitly declared; onboarding is a modality, not a gate.

**ADR-002 — Artifact is the primary deliverable, not the analysis.**
The product is measured by what leaves Assay in someone else's hands. Analysis is infrastructure. Every feature traces back to the Assay Loop stage it serves. A feature that produces better analysis but does not improve the artifact needs a strong argument to exist.

**ADR-003 — LLM as epistemic mediator, not analysis engine.**
The LLM's primary job in the artifact phase is to assess the fit between the user's question, the data, and the confidence of the claim being built. Overclaiming prevention is a first-class feature. Warnings must cite specific evidence gaps — a generic confidence badge earns nothing.

**ADR-004 — Notebook as canonical research format; Presentation Builder as distillation layer.**
The primary artifact is a Jupyter-style notebook (code, commentary, epistemic assessments, confound tags). The Presentation Builder is a separate sub-tool that extracts the persuasive subset. CascadePlanner already generates executable Python per step — notebook export is structurally near-free.

**ADR-005 — Warn, never block.**
Epistemic concerns surface as conversation and embedded commentary. They are never blocking gates. User agency over their own data and framing is absolute.

**ADR-006 — Project-scoped knowledge web with opt-in cross-domain library.**
The knowledge web (artifacts, confound tags, connections) is scoped to a project. A separate meta-layer library indexes published findings across projects and surfaces them as opt-in context when semantically relevant. Cross-project connections are never automatic.

**ADR-007 — Automated web-building; the amplifier principle.**
Confound-to-finding connections are built automatically via semantic retrieval. Assay amplifies invested effort; it does not replace it. A feature that produces confident-looking output from zero context is a product defect, not a feature.

---

## Known Wiring Gaps (from code audit)

> **Status 2026-08-22: all nine gaps below are FIXED** (work plan P0 tier; see
> `git log --grep="fix(P0"`). The list is kept as the historical record of what
> was broken. Two audit corrections worth knowing: Gap 6's dead import had
> already been removed by the time P0 ran (the remaining fix was restructuring
> `run_workflow`'s fallback chain), and the modeled pipeline had a second,
> undocumented blocker — `TextModel` was a function-local class and therefore
> unpicklable, so `OutputGenerator.save_model()` could never complete. Both are
> resolved.

These were bugs where the codebase contradicted its own claims. They were the P0 work items.

### Gap 1 — "Start Analysis" bypasses the entire real pipeline
**File:** `ui/dashboard.py`, line 27
**What it does:** `from modeling.llm_dynamic_analyzer import dynamic_analyze as run_workflow`
**Effect:** The "Start Analysis" button calls `dynamic_analyze()`, which in the default configuration (ENABLE_LOCAL_LLM=False) runs a RandomForestClassifier/Regressor with n_estimators=50, max_depth=5. The documented WorkflowManager, LightGBM/XGBoost sweep, cross-validation, SHAP, and semantic merge are unreachable from the UI.

### Gap 2 — Feature importance chart never renders
**File:** `ui/dashboard.py` (results rendering section)
**What it does:** Looks for `result.get("explanations", {}).get("feature_importances")` (wrong key path) then checks `isinstance(fi, list)` (wrong type — it is a dict).
**Effect:** Feature importance visualization never renders on any result, ever.

### Gap 3 — Target column silently dropped in LLM codegen
**File:** `modeling/llm_dynamic_analyzer.py`, `_execute_generated_code()`
**What it does:** `result = func(df.copy())` — target_col is never passed in.
**Effect:** When LLM codegen is active, the target column the user selected is ignored by the generated analysis function.

### Gap 4 — Analysis type selection is cosmetic
**File:** `ui/dashboard.py`
**What it does:** `st.session_state.analysis_type` is set by the radio button but never passed to `run_workflow()`.
**Effect:** User's analysis type selection is discarded before any analysis runs.

### Gap 5 — Settings checkboxes have no effect
**File:** `ui/dashboard.py` (settings page)
**What it does:** Settings checkboxes have no `on_change` handlers and the values are not read in the analysis path.
**Effect:** The entire settings page is cosmetic.

### Gap 6 — orchestrate_workflow.py Strategy 2 dead import
**File:** `orchestration/orchestrate_workflow.py`, `run_workflow()` Strategy 2
**What it does:** Tries `from orchestration.orchestrator import orchestrate_dashboard`, which imports the deleted `chatbot/` module and fails.
**Effect:** Strategy 2 silently fails and is caught by the except block. Strategy 1 (`dynamic_analyze`) almost always returns something, so the failure is never surfaced.

### Gap 7 — _call_llm() uses wrong LLM interface
**File:** `modeling/llm_dynamic_analyzer.py`, `_call_llm()`
**What it does:** Imports from `preprocessing.llm_preprocessor` (the old singleton interface), not `llm_manager.llm_interface`.
**Effect:** The entire LLM Manager infrastructure (provider abstraction, registry, auto-scan) is bypassed by the analysis path.

### Gap 8 — Dead code graveyard in chat_logic.py
**File:** `ui/chat_logic.py`
**What it does:** Contains `detect_intent()`, `should_use_cascade()`, `cascade_detect_intent()`, `generate_visualization_code()`, `safe_execute_viz()`, `fallback_visualization()` — all from the pre-CascadePlanner era.
**Effect:** These functions are never called by the current `_chat_respond()` flow. They add confusion about what actually runs.

### Gap 9 — plan_learner feedback loop is write-only
**File:** `orchestration/plan_learner.py` + `orchestration/cascade_planner.py`
**What it does:** `intent_patterns` are written on successful executions but never read back into `classify_intent_detailed()`. `tool_weights` are computed correctly but `get_best_tool_for_intent()` is never called in the plan-building hot path.
**Effect:** Learning accumulates in SQLite but never influences runtime behaviour.

---

## Working Paths (do not break these)

The chat path is correctly wired end-to-end and is the only path that is:

1. `ui/dashboard.py` → `_chat_respond()` → keyword gate using `classify_intent_detailed(llm_fallback=False)`
2. If intent is not DESCRIBE_DATA or UNKNOWN → `ui/chat_logic.py` → `cascade_execute()` → `CascadePlanner.plan()` → `CascadePlanner.execute()`
3. Provenance display (source / intent / method / step details / feedback buttons) renders correctly
4. Feedback loop writes to SQLite via `plan_learner`

Do not refactor `cascade_execute()`, `_chat_respond()`, or the provenance rendering without a specific ticket.

---

## Research Postures (the five persona modes)

Personas are defined by research posture — what the user is doing right now, not who they are. Posture is inferred from chat intent and can shift within a session.

| Posture | Trigger phrase | Default connectors | Artifact |
|---------|---------------|-------------------|---------|
| Validator | "I have a thesis, stress-test it" | FRED, SEC EDGAR, Census | Research notebook with epistemic fit score |
| Explorer | "I don't know what I don't know" | FRED, World Bank, Open Data | Discovery report |
| Monitor | "Tell me when things change" | FRED time series, BLS | Dashboard / alert summary |
| Benchmarker | "How does my situation compare?" | Census, BLS, industry surveys | Comparative brief |
| Storyteller | "I need to explain this to someone" | Whatever prior analysis used | Presentation Builder output |

---

## Design Principles

- **Warn, never block.** Surface epistemic concerns in conversation and embedded in the artifact. Never gate the user's ability to use their own data.
- **Specific over generic.** A warning that names the exact data coverage gap earns trust. A generic confidence badge trains users to ignore it.
- **Amplifier, not oracle.** More context in → better output. A feature that produces confident-looking output from no context is a defect.
- **Artifact first.** The analysis is infrastructure. The artifact that leaves Assay is the product.
- **Provenance always visible.** The chat path already shows routing source, intent, and step details. Extend this pattern, do not erode it.
