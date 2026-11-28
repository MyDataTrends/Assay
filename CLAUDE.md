# CLAUDE.md — Assay Project Context

## What This Project Is

Assay is a **local-first, AI-powered autonomous data analyst** (~47K lines of Python, ~220 source files). Users upload CSVs and get automated cleaning, profiling, modeling, visualization, and insights — zero configuration. It runs as a Streamlit dashboard, FastAPI backend, CLI, and MCP server.

**Business context**: The owner (a former Lowe's business analytics consultant, now working in data at PetScreening) maintains Assay as a long-horizon personal project. There is no launch deadline or growth pressure — the goal is craftsmanship: get the codebase into a genuinely good state and improve it deliberately over time. Prefer reliability, consolidation, and measurability over new subsystems or agents.

## Architecture (Three Layers)

### Layer 1: Core Engine (Deterministic)
- **Entry points**: `main.py` (FastAPI), `ui/dashboard.py` (Streamlit), `cli.py`
- **Data pipeline**: `storage/local_backend.py` → `preprocessing/` → `orchestration/data_preprocessor.py`
- **Modeling**: `modeling/` — pluggable analyzer registry (regression, classification, clustering, anomaly, descriptive). Each reports `suitability_score`. Cross-validated sweep over LightGBM/XGBoost/Ridge/LogReg from `config/model_allowlist.py`. SHAP explanations.
- **Storage**: Dual-backend (local filesystem + S3), SQLite sessions, Parquet support, chunked CSV for large files.

### Layer 2: Cognitive Core (Planning)
- **CascadePlanner** (`orchestration/cascade_planner.py`): Intent classification (regex first, LLM fallback) → JSON plan → tool execution with retry/fallback.
- **ToolRegistry** (`orchestration/tool_registry.py`): Typed, schema-validated tool handlers (profiler, filter, group_by, chart_generator, etc.).
- **PlanLearner** (`orchestration/plan_learner.py`): Active learning — stores successful patterns, tool weights (Bayesian), and intent patterns in SQLite.

### Layer 3: Agent Layer (Autonomous Workforce)
All agents inherit from `BaseAgent` (`agents/base.py`). Communication is via artifacts (files), not direct calls. Conductor orchestrates.

| Agent | File | Role |
|-------|------|------|
| Conductor | `agents/conductor.py` | Daily orchestrator, compiles digest (🔴/🟡/🟢/📊) |
| Engineer | `agents/engineer.py` | Scores subsystem maturity (1-4), writes gap analysis |
| Sentinel | `agents/sentinel.py` | Runs pytest + ruff, gates PRs with confidence score (1-10) |
| Scheduler | `agents/scheduler.py` | Recurring analysis via CascadePlanner |
| Advocate | `agents/advocate.py` | GitHub issue triage, auto-label, draft responses |
| Productizer | `agents/productizer.py` | Matches datasets to vertical templates, generates MVP plans |

**Deferred agent ideas** (explicitly deprioritized — see Current Priorities; do not build without owner direction): Marketing agent, Support agent (extend Advocate), Telemetry agent, Billing/Onboarding module (Stripe + license keys).

## Key Subsystems

- **MCP Server** (`mcp_server/`): JSON-RPC 2.0, stdio + HTTP transport. Tools for analysis, visualization, semantic enrichment, API discovery, feedback, workflow. Session management.
- **API Discovery** (`mcp_server/discovery_agent.py`): NL → API registry search with Kaggle-derived vertical weighting → LLM parameter mapping → web search fallback → dynamic connector generation.
- **Semantic Merge** (`Integration/semantic_merge.py`): Auto-joins user data with public datasets by column *roles* (not names). Supports zip→FIPS, city+state hashing, multi-strategy type coercion.
- **Vector Store** (`learning/vector_store.py`): SQLite + cosine similarity. Teachable memory — users store domain rules retrieved via RAG.
- **Smart Charts** (`visualization/smart_charts.py`): Column profiling → chart recommendation with confidence scores.
- **LLM Manager** (`llm_manager/`): Pluggable providers (local/Anthropic/OpenAI/Ollama). Registry with auto-scan for GGUF files. Interface cascades: registry → auto-select → subprocess fallback.
- **Credential Manager** (`mcp_server/credential_manager.py`): Fernet AES-128 encryption, PBKDF2 key derivation.

## Coding Conventions

- **Agent pattern**: Inherit `BaseAgent`, implement `run(**kwargs) -> AgentResult`. Use `OperationalMemory` for state, `KnowledgeBase` for shared artifacts. Config via `agents/agents_config.yaml` + env vars. Default `dry_run=True`.
- **Escalation levels**: `Priority.URGENT` (🔴), `Priority.REVIEW` (🟡), `Priority.FYI` (🟢), `Priority.METRIC` (📊).
- **LLM calls**: Use `llm_manager.llm_interface.get_llm_completion()` or `get_llm_chat()`. Never assume LLM is available — always handle empty string returns.
- **Security**: Use `utils.security.secure_join()` for all file paths. Restricted globals for `exec()`. Never send row-level PII to LLM — schema/metadata only.
- **Config**: All settings in `config/__init__.py` via env vars with sensible defaults. Feature flags in `config/feature_flags.py`. Use `get_bool()`, `get_int()`, `get_env()`.
- **Logging**: Use `utils.logging.get_logger(__name__)`. JSON structured logging. Redaction enabled by default.
- **Testing**: pytest. Tests live in `tests/` **and** inline `test_*.py` files under
  `Integration/`, `preprocessing/`, `modeling/`, `feedback/` — run bare `pytest` to get all
  374; `pytest tests/` silently skips the inline ones. Conftest in `tests/conftest.py`;
  the repo-level `conftest.py` stubs LLM calls so the suite never hits a paid API.
- **Linting**: `ruff check .` — config is explicit in `pyproject.toml`. Baseline is 51
  known findings: 18 `B905` (zip `strict=`, needs per-site review since it changes runtime
  behavior on length mismatch) and ~33 formatting items with no autofix. Anything beyond
  that is new debt.
- **Error handling**: Three-strategy fallback pattern (LLM → deterministic → safe default). Use `config.feature_flags.diagnostic_raise()` instead of silent swallowing.

## File Layout Cheat Sheet

```
agents/          — Agent implementations + memory + tools
artifacts/       — Notebook builder (Distill stage; ADR-004)
catalog/         — Public data source registry + semantic index
config/          — All configuration, feature flags, model allowlist
connectors/      — Persona-aware connector registry over public_data (Mine stage)
Data_Intake/     — Ingestion from S3/API/local
Integration/     — Semantic merge (auto-join logic)
learning/        — Vector store, embeddings, cache
llm_learning/    — Interaction logger, example store
llm_manager/     — LLM providers, registry, scanner, downloader
mcp_server/      — MCP server, tools, discovery agent, credential manager
modeling/        — ML analyzers, model selector, training, suitability checks
orchestration/   — Cascade planner, tool registry, plan learner, workflow manager
output/          — Output formatting
preprocessing/   — Data cleaning, metadata, column meta, LLM preprocessor
public_data/     — Connectors (FRED, Census, Alpha Vantage, World Bank, etc.)
reports/         — Report generation
scripts/         — Utility scripts (drift monitor, imputation, viz selector)
storage/         — Local + S3 backends, session DB
tagging/         — Category management
tests/           — Test suite (~60 test files)
tools/           — Alignment drift monitor, dependency checker
ui/              — Streamlit frontend. dashboard.py is canonical (v2 shell); agent_control
                   backs the standalone ops_center.py admin app; teach_logic,
                   learning_progress, replay_failures are unmounted panels pending re-port
utils/           — Logging, security, metrics, safe pickle, usage tracker
visualization/   — Smart chart selection + rendering
```

## Commands

```bash
# Run dashboard
streamlit run ui/dashboard.py

# Run API server
uvicorn main:app --reload

# Run agent system
python -m agents run conductor
python -m agents run engineer

# Run tests
pytest tests/ -v
pytest tests/test_health.py -v  # Quick sanity check

# Run planner eval harness (deterministic, isolated; report in evals/results/)
python -m evals
python -m evals --list          # show golden query ids

# Setup public data
python -m catalog.public_data_sources setup
python -m catalog.public_data_sources rebuild

# Full demo
python -m examples.full_demo
```

## Current State & Known Gaps (2026-08)

- The 2026-08 work plan (`WORKPLAN.md`) is fully executed: all P0 wiring bugs fixed,
  P1 connections live, P2 foundations built (persona context, notebook export,
  confound tags, connector registry, presentation builder). See `git log --grep="P0-\|P1-\|P2-"`.
- **"Start Analysis" runs the real pipeline**: `ui/dashboard.py` →
  `orchestration.orchestrate_workflow.run_workflow` → WorkflowManager (model sweep,
  SHAP, enrichment), with analysis-type, diagnostics, enrichment, and SHAP/advanced-model
  toggles honored per run. Descriptive-stats fallback remains the safety net.
- **Chat page** routes: confound recorder → deterministic keyword rung → CascadePlanner
  via `chat_logic.cascade_execute`, with glass-box provenance, feedback buttons,
  persona inference, and notebook export. `legacy/dashboard_v1.py`, `ui/action_center.py`,
  `ui/nl_query.py`, and `legacy/unused/` were retired 2026-08-22 (v1 chat/code-gen
  superseded by the planner's `custom_python` tool; engine lives in
  `orchestration/analysis_codegen.py`). `legacy/Data_Intake/` stays — `cli.py`'s
  ingest command imports it.
- `modeling/llm_dynamic_analyzer.py` is no longer imported by any UI surface; it
  remains as a library (LLM codegen + fallback analyzer) pending final consolidation
  per `docs/planner_consolidation_plan.md`.
- **Learning loops closed** for: learned intent patterns (`method="learned"` in routing),
  tool weights (fallback promotion in plan building), learned-pattern `fail_count`.
  Still write-only: ExampleStore, interaction ratings, `role_corrections` — see
  `docs/planner_consolidation_plan.md`.
- **Persistence**: projects + artifacts under `local_data/projects/`
  (`storage/project_store.py`); confound tags in `local_data/cascade_learning.db`
  (`orchestration/confound_tags.py`).

## Current Priorities

1. Repo hygiene — keep generated artifacts, scratch scripts, and logs out of version control
2. Consolidate on `ui/dashboard.py` as the single dashboard; port v1's chat/learning wiring
   into the v2 shell (`legacy/dashboard_v1.py` is the reference implementation)
3. Planner eval harness (`evals/`) — golden query set run end-to-end against CascadePlanner
   (`python -m evals`); drive the deterministic pass rate up before adding features
4. Planner consolidation & contribution measurement — route all NL paths through
   CascadePlanner and measure each component's lift (`docs/planner_consolidation_plan.md`)
5. Self-contained HTML report export from analysis results
6. Explicitly deprioritized for now: new agents, Stripe/billing, marketing/launch work
