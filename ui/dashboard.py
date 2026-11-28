# === Ensure project root is in Python path ===
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import os

os.environ.setdefault("STREAMLIT_SERVER_ENABLECORS", "true")

import json
from typing import Any

import pandas as pd
import streamlit as st

# Configure page - MUST be first Streamlit command
st.set_page_config(
    page_title="Assay Analytics",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Imports after page config
from datetime import datetime

from orchestration.data_quality_scorer import compute_safety_metrics, summarize_for_display
from orchestration.orchestrate_workflow import run_workflow
from preprocessing.metadata_parser import infer_column_meta
from ui.exploratory_tab import render_exploratory_tab

# ============================================================================
# AUTO-SAVE RESULTS
# ============================================================================
OUTPUT_DIR = _PROJECT_ROOT / "output_files"
OUTPUT_DIR.mkdir(exist_ok=True)

def _auto_save_results(result: dict, data_name: str) -> Path:
    """Auto-save analysis results to output_files/ with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in data_name)
    filename = f"{safe_name}_{timestamp}.json"
    filepath = OUTPUT_DIR / filename
    
    # Save the result
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    
    # Also save a "latest" symlink/copy for easy access
    latest_path = OUTPUT_DIR / f"{safe_name}_latest.json"
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    
    # Update index file
    index_path = OUTPUT_DIR / "index.json"
    try:
        with open(index_path) as f:
            index = json.load(f)
    except Exception:
        index = {"runs": []}
    
    index["runs"].append({
        "filename": filename,
        "data_name": data_name,
        "timestamp": timestamp,
        "analysis_type": result.get("analysis_type", "unknown"),
    })
    index["runs"] = index["runs"][-50:]  # Keep last 50
    
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    
    return filepath

# ============================================================================
# CUSTOM CSS FOR BETTER UI
# ============================================================================
st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Welcome hero section */
    .hero-section {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        color: white;
        margin-bottom: 2rem;
    }
    
    /* Feature cards */
    .feature-card {
        background: #1e1e1e;
        border: 1px solid #333;
        border-radius: 0.5rem;
        padding: 1.5rem;
        margin: 0.5rem 0;
        transition: transform 0.2s;
    }
    .feature-card:hover {
        transform: translateY(-2px);
        border-color: #667eea;
    }
    
    /* Step indicators */
    .step-indicator {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 2rem;
        height: 2rem;
        background: #667eea;
        border-radius: 50%;
        color: white;
        font-weight: bold;
        margin-right: 0.5rem;
    }
    
    /* Chat container */
    .chat-container {
        border: 1px solid #333;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
        max-height: 400px;
        overflow-y: auto;
    }
    
    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 0.5rem;
        padding: 1rem;
        text-align: center;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if "page" not in st.session_state:
    st.session_state.page = "home"
if "data" not in st.session_state:
    st.session_state.data = None
if "result" not in st.session_state:
    st.session_state.result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "analysis_running" not in st.session_state:
    st.session_state.analysis_running = False

# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================
def llm_status_badge() -> str:
    """One-line honest LLM status shared by the sidebar and settings page."""
    # Derive the process-level opt-out from THIS session's choice on every
    # rerun: the badge is correct the moment the setting changes, and a stale
    # opt-out from a previous browser session can't leak into a new one.
    os.environ["ASSAY_DISABLE_LLM"] = (
        "1" if st.session_state.get("llm_mode") == "No LLM" else "0"
    )
    try:
        from llm_manager.llm_interface import get_active_model_name, is_llm_available
        if is_llm_available():
            return f"🟢 LLM: {get_active_model_name()}"
        return "⚪ No LLM — deterministic mode"
    except Exception:
        return "⚪ LLM status unavailable"


with st.sidebar:
    st.markdown("## 🦉 Assay")
    st.caption(llm_status_badge())
    st.markdown("---")
    
    # Navigation
    st.markdown("### 🧭 Navigation")
    
    if st.button("🏠 Home", type="secondary"):
        st.session_state.page = "home"
        st.rerun()
    
    if st.button("📊 Analyze Data", 
                 type="primary" if st.session_state.data is not None else "secondary",
                 disabled=st.session_state.data is None):
        st.session_state.page = "analyze"
        st.rerun()
    
    if st.button("📈 Results",
                 type="primary" if st.session_state.result is not None else "secondary",
                 disabled=st.session_state.result is None):
        st.session_state.page = "results"
        st.rerun()
    
    if st.button("💬 Chat"):
        st.session_state.page = "chat"
        st.rerun()
    
    if st.button("⚙️ Settings"):
        st.session_state.page = "settings"
        st.rerun()
    
    st.markdown("---")

    # Project selector (P1-4): artifacts persist to the active project
    st.markdown("### 📂 Project")
    try:
        from storage.project_store import get_project_store
        _pstore = get_project_store()
        _projects = _pstore.list_projects()
        _options = ["Quick analysis (no project)"] + [p["name"] for p in _projects]
        _ids = [None] + [p["project_id"] for p in _projects]
        _current = st.session_state.get("active_project_id")
        _idx = _ids.index(_current) if _current in _ids else 0
        _sel = st.selectbox("Active project", _options, index=_idx,
                            label_visibility="collapsed")
        st.session_state.active_project_id = _ids[_options.index(_sel)]

        with st.expander("➕ New project", expanded=False):
            _new_name = st.text_input("Project name", key="new_project_name")
            if st.button("Create project") and _new_name.strip():
                _proj = _pstore.create(_new_name.strip())
                st.session_state.active_project_id = _proj.project_id
                st.rerun()

        if st.session_state.get("active_project_id"):
            _arts = _pstore.list_artifacts(st.session_state.active_project_id)
            with st.expander(f"📚 History ({len(_arts)} artifact(s))", expanded=False):
                if not _arts:
                    st.caption("No artifacts yet — run an analysis.")
                for _a in _arts[:10]:
                    _c1, _c2 = st.columns([3, 1])
                    _c1.caption(f"{_a['name']} · {_a['created_at'][:16]}")
                    if _c2.button("Load", key=f"load_{_a['artifact_id']}",
                                  disabled=st.session_state.data is None,
                                  help=("Loads this stored result into the Results page. "
                                        "Requires a dataset to be loaded.")):
                        st.session_state.result = _pstore.load_artifact(
                            st.session_state.active_project_id, _a["artifact_id"])
                        st.session_state.page = "results"
                        st.rerun()
    except Exception as _e:
        st.caption(f"Projects unavailable: {_e}")

    st.markdown("---")

    # Quick upload in sidebar
    st.markdown("### 📁 Quick Upload")
    uploaded_file = st.file_uploader(
        "Drop your CSV here",
        type=["csv"],
        label_visibility="collapsed",
    )
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.data = df
            st.session_state.data_name = uploaded_file.name
            st.success(f"✅ Loaded {len(df):,} rows")
            if st.session_state.page == "home":
                st.session_state.page = "analyze"
                st.rerun()
        except Exception as e:
            st.error(f"Error loading file: {e}")
    
    # Data status
    if st.session_state.data is not None:
        st.markdown("---")
        st.markdown("### 📋 Current Data")
        st.caption(f"**{st.session_state.get('data_name', 'Dataset')}**")
        st.caption(f"{len(st.session_state.data):,} rows × {len(st.session_state.data.columns)} cols")
        
        if st.button("🗑️ Clear Data"):
            st.session_state.data = None
            st.session_state.result = None
            st.session_state.page = "home"
            st.rerun()

# ============================================================================
# HOME PAGE
# ============================================================================
def render_home():
    # Hero section
    st.markdown("""
    <div class="hero-section">
        <h1>🔮 Welcome to Assay</h1>
        <p style="font-size: 1.2rem; opacity: 0.9;">
            Your AI-powered data analysis assistant. Upload data, get insights, make decisions.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Quick start steps
    st.markdown("## 🚀 Get Started in 3 Steps")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3><span class="step-indicator">1</span> Upload Data</h3>
            <p>Drag and drop your CSV file or use the sidebar uploader.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3><span class="step-indicator">2</span> Auto-Analyze</h3>
            <p>Assay automatically detects patterns, anomalies, and insights.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3><span class="step-indicator">3</span> Get Insights</h3>
            <p>View results, chat with your data, and export findings.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Main upload area
    st.markdown("## 📁 Upload Your Data")
    
    upload_col, sample_col = st.columns([2, 1])
    
    with upload_col:
        uploaded = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            help="Upload a CSV file to begin analysis",
            key="main_uploader"
        )
        
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
                st.session_state.data = df
                st.session_state.data_name = uploaded.name
                st.success(f"✅ Successfully loaded **{uploaded.name}** ({len(df):,} rows × {len(df.columns)} columns)")
                
                if st.button("🚀 Start Analysis", type="primary"):
                    st.session_state.page = "analyze"
                    st.rerun()
            except Exception as e:
                st.error(f"Error reading file: {e}")
    
    with sample_col:
        st.markdown("### 📦 Or Try Sample Data")
        
        sample_datasets = {
            "Telco Churn": "datasets/WA_Fn-UseC_-Telco-Customer-Churn.csv",
            "Store Sales": "datasets/transactions.csv",
            "Oil Prices": "datasets/oil.csv",
        }
        
        for name, path in sample_datasets.items():
            if st.button(f"Load {name}", key=f"sample_{name}"):
                try:
                    df = pd.read_csv(_PROJECT_ROOT / path)
                    st.session_state.data = df
                    st.session_state.data_name = name
                    st.session_state.page = "analyze"
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not load sample: {e}")
    
    st.markdown("---")
    
    # Features overview
    st.markdown("## ✨ What Assay Can Do")
    
    feat_col1, feat_col2, feat_col3, feat_col4 = st.columns(4)
    
    with feat_col1:
        st.markdown("### 🔍 Auto-Detection")
        st.caption("Automatically identifies column types, patterns, and relationships")
    
    with feat_col2:
        st.markdown("### 🤖 Smart Modeling")
        st.caption("Selects the best ML model for your data automatically")
    
    with feat_col3:
        st.markdown("### 🔗 Data Enrichment")
        st.caption("Joins with public datasets to enhance your analysis")
    
    with feat_col4:
        st.markdown("### 💬 Chat Interface")
        st.caption("Ask questions about your data in natural language")

# ============================================================================
# ANALYZE PAGE
# ============================================================================
def render_analyze():
    st.markdown("# 📊 Data Analysis")
    
    if st.session_state.data is None:
        st.warning("⚠️ No data loaded. Please upload a file first.")
        if st.button("← Go to Home"):
            st.session_state.page = "home"
            st.rerun()
        return
    
    data = st.session_state.data
    
    # Data overview tabs
    tab1, tab2, tab_explore, tab3, tab4 = st.tabs(["📋 Preview", "📊 Statistics", "🔍 Explore", "🎯 Configure", "🚀 Run Analysis"])
    
    with tab1:
        st.markdown("### Data Preview")
        st.dataframe(data.head(100), height=400)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Rows", f"{len(data):,}")
        with col2:
            st.metric("Columns", len(data.columns))
        with col3:
            st.metric("Missing Values", f"{data.isna().sum().sum():,}")
        with col4:
            memory_mb = data.memory_usage(deep=True).sum() / 1024 / 1024
            st.metric("Memory", f"{memory_mb:.1f} MB")
    
    with tab2:
        st.markdown("### Column Statistics")
        
        # Data quality score
        metrics = compute_safety_metrics(data)
        summary = summarize_for_display(metrics)
        
        qual_col1, qual_col2, qual_col3 = st.columns(3)
        with qual_col1:
            st.metric("Quality Score", f"{summary['score']}%", 
                     delta="Good" if summary['score'] >= 80 else "Needs Review")
        with qual_col2:
            st.metric("Completeness", f"{summary['completeness_pct']}%")
        with qual_col3:
            st.metric("Complete Rows", f"{summary['rows_complete_pct']}%")
        
        if summary['warnings']:
            st.warning("**Data Quality Warnings:**")
            for w in summary['warnings']:
                st.write(f"- {w}")
        
        st.markdown("---")
        st.markdown("### Column Details")
        
        # Infer column metadata
        meta = infer_column_meta(data)
        
        col_data = []
        for m in meta:
            col = data[m.name]
            col_data.append({
                "Column": m.name,
                "Type": str(col.dtype),
                "Role": m.role,
                "Unique": col.nunique(),
                "Missing": col.isna().sum(),
                "Missing %": f"{col.isna().mean()*100:.1f}%",
            })
        
        st.dataframe(pd.DataFrame(col_data), hide_index=True)
    
    with tab_explore:
        # Interactive Plotly visualizations with AI insights
        render_exploratory_tab(data, meta)
    
    with tab3:
        st.markdown("### Analysis Configuration")
        
        # Target column selection
        st.markdown("#### 🎯 Target Column")
        target_options = ["Auto-detect", *list(data.columns)]
        target = st.selectbox(
            "Select the column you want to predict/analyze",
            target_options,
            help="Leave as 'Auto-detect' to let Assay choose the best target"
        )
        st.session_state.target_column = None if target == "Auto-detect" else target
        
        # Analysis type
        st.markdown("#### 📈 Analysis Type")
        _ANALYSIS_TYPE_LABELS = {
            "🤖 Auto (Recommended)": "auto",
            "📊 Descriptive Only": "descriptive",
            "🔮 Predictive Modeling": "predictive",
        }
        analysis_type = st.radio(
            "Choose analysis approach",
            list(_ANALYSIS_TYPE_LABELS),
            horizontal=True,
        )
        st.session_state.analysis_type = _ANALYSIS_TYPE_LABELS.get(analysis_type, "auto")
        
        # Advanced options (session-state keys are read at Start Analysis time)
        with st.expander("⚙️ Advanced Options"):
            col1, col2 = st.columns(2)
            with col1:
                st.checkbox("Enable SHAP explanations", value=True, key="enable_shap")
                st.checkbox("Auto-enrich with public data", value=True, key="enable_enrichment")
            with col2:
                st.checkbox("Run diagnostics", value=True, key="enable_diagnostics")
                st.checkbox("Advanced models (LightGBM/XGBoost)", value=True, key="advanced_models")
    
    with tab4:
        st.markdown("### 🚀 Run Analysis")
        
        st.info("""
        **Ready to analyze!** Click the button below to start. Assay will:
        1. Clean and preprocess your data
        2. Detect patterns and anomalies
        3. Select and train the best model
        4. Generate insights and explanations
        """)

        # Knowledge web (P2-3): prior confounds recorded for this project/data
        try:
            from orchestration.confound_tags import get_confound_store
            _proj_id = st.session_state.get("active_project_id")
            if _proj_id:
                _prior = get_confound_store().get_tags(
                    _proj_id, domain=st.session_state.get("data_name"), limit=5)
                if _prior:
                    with st.expander(f"📌 Prior confounds in this project ({len(_prior)})",
                                     expanded=True):
                        for _t in _prior:
                            st.markdown(f"- **[{_t['severity']}]** {_t['description']}")
        except Exception:
            pass
        
        if st.button("🚀 Start Analysis", type="primary"):
            with st.spinner("Analyzing your data... This may take a moment."):
                try:
                    # Apply Advanced Options: flags are read at call time by the
                    # modeling layer, so they take effect on this run.
                    os.environ["ENABLE_SHAP_EXPLANATIONS"] = (
                        "1" if st.session_state.get("enable_shap", True) else "0"
                    )
                    os.environ["ASSAY_ADVANCED_MODELS"] = (
                        "1" if st.session_state.get("advanced_models", True) else "0"
                    )
                    run_diag = st.session_state.get("enable_diagnostics", True)
                    diagnostics_config = {
                        "check_misalignment": run_diag,
                        "score_imputations": run_diag,
                        "monitor_drift": run_diag,
                    }

                    # Run the workflow
                    result = run_workflow(
                        data,
                        target=st.session_state.get("target_column"),
                        analysis_type=st.session_state.get("analysis_type", "auto"),
                        diagnostics_config=diagnostics_config,
                        enrich=st.session_state.get("enable_enrichment", True),
                    )
                    st.session_state.result = result

                    # Auto-save results to output_files/
                    _auto_save_results(result, st.session_state.get("data_name", "analysis"))

                    # Persist as a project artifact when a project is active
                    _proj_id = st.session_state.get("active_project_id")
                    if _proj_id:
                        _artifact_id = None
                        try:
                            from storage.project_store import get_project_store
                            _artifact_id = get_project_store().add_artifact(
                                _proj_id,
                                "analysis_result",
                                f"Analysis — {st.session_state.get('data_name', 'dataset')}",
                                payload=json.loads(json.dumps(result, default=str)),
                                dataset=st.session_state.get("data_name"),
                            )
                            st.caption("💾 Saved to project history.")
                        except Exception as _e:
                            st.caption(f"Could not save to project: {_e}")

                        # Auto confound tags from quality signals (P2-3)
                        try:
                            from orchestration.confound_tags import auto_tags_from_result, get_confound_store
                            _auto = auto_tags_from_result(result, data)
                            for _t in _auto:
                                get_confound_store().add_tag(
                                    _proj_id, _t["description"],
                                    domain=st.session_state.get("data_name"),
                                    artifact_id=_artifact_id,
                                    severity=_t["severity"],
                                )
                            if _auto:
                                st.caption(f"📌 {len(_auto)} confound tag(s) recorded "
                                           "from data-quality signals.")
                        except Exception:
                            pass

                    st.success("✅ Analysis complete!")
                    st.session_state.page = "results"
                    st.rerun()
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    import traceback
                    with st.expander("Error details"):
                        st.code(traceback.format_exc())

# ============================================================================
# RESULTS PAGE
# ============================================================================
def render_results():
    if st.session_state.result is None:
        st.warning("⚠️ No results available. Please run an analysis first.")
        if st.button("← Go to Analyze"):
            st.session_state.page = "analyze"
            st.rerun()
        return
    
    result = st.session_state.result
    data = st.session_state.data
    
    # Header with export buttons
    header_col1, header_col2, header_col3 = st.columns([3, 1, 1])
    with header_col1:
        st.markdown("# 📈 Analysis Report")
    with header_col2:
        from reports.report_generator import generate_auto_report_bytes

        data_name = st.session_state.get("data_name", "Dataset")
        st.download_button(
            "📄 HTML Report",
            generate_auto_report_bytes(
                data, result, title=f"{data_name} — Analysis Report"
            ),
            file_name="assay_report.html",
            mime="text/html",
            help="Self-contained interactive report — share it with anyone, no install needed",
        )
    with header_col3:
        st.download_button(
            "📥 Export JSON",
            json.dumps(result, indent=2, default=str),
            file_name="analysis_results.json",
            mime="application/json",
        )
    
    # ========== EXECUTIVE SUMMARY ==========
    st.markdown("---")
    st.markdown("## 📋 Executive Summary")
    
    # Key metrics in cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 1rem; border-radius: 0.5rem; text-align: center;">
            <h3 style="margin: 0; color: white;">📊 Dataset</h3>
            <p style="font-size: 1.5rem; margin: 0.5rem 0; color: white; font-weight: bold;">
                {len(data):,} rows
            </p>
            <p style="margin: 0; color: rgba(255,255,255,0.8);">{len(data.columns)} columns</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        analysis_type = result.get("analysis_type", "descriptive")
        type_emoji = {"regression": "📈", "classification": "🏷️", "clustering": "🎯", 
                      "forecasting": "🔮", "descriptive": "📊"}.get(analysis_type, "📊")
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); 
                    padding: 1rem; border-radius: 0.5rem; text-align: center;">
            <h3 style="margin: 0; color: white;">{type_emoji} Analysis</h3>
            <p style="font-size: 1.5rem; margin: 0.5rem 0; color: white; font-weight: bold;">
                {analysis_type.title() if analysis_type else "Descriptive"}
            </p>
            <p style="margin: 0; color: rgba(255,255,255,0.8);">Auto-selected</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        # WorkflowManager nests metrics per attempt ({"semantic_merge": {...}}),
        # while the fallback paths return them flat. Flatten one level so the
        # score card and the metrics table work for both shapes.
        raw_metrics = result.get("metrics", {}) or {}
        metrics = {}
        for key, value in raw_metrics.items():
            if isinstance(value, dict):
                metrics.update({k: v for k, v in value.items()
                                if isinstance(v, (int, float))})
            elif isinstance(value, (int, float)):
                metrics[key] = value
        score = metrics.get("accuracy") or metrics.get("score") or metrics.get("r2")
        score_display = f"{score:.1%}" if score and score <= 1 else (f"{score:.2f}" if score else "N/A")
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); 
                    padding: 1rem; border-radius: 0.5rem; text-align: center;">
            <h3 style="margin: 0; color: white;">🎯 Score</h3>
            <p style="font-size: 1.5rem; margin: 0.5rem 0; color: white; font-weight: bold;">
                {score_display}
            </p>
            <p style="margin: 0; color: rgba(255,255,255,0.8);">Model performance</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        status = "✅ Complete" if not result.get("needs_role_review") else "⚠️ Review"
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); 
                    padding: 1rem; border-radius: 0.5rem; text-align: center;">
            <h3 style="margin: 0; color: white;">📌 Status</h3>
            <p style="font-size: 1.5rem; margin: 0.5rem 0; color: white; font-weight: bold;">
                {status}
            </p>
            <p style="margin: 0; color: rgba(255,255,255,0.8);">Analysis status</p>
        </div>
        """, unsafe_allow_html=True)
    
    # ========== DATA VISUALIZATIONS ==========
    st.markdown("---")
    st.markdown("## 📊 Data Visualizations")
    
    viz_col1, viz_col2 = st.columns(2)
    
    with viz_col1:
        # Always show data distribution
        st.markdown("### 📈 Data Distribution")
        numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
        if numeric_cols:
            selected_col = st.selectbox("Select column", numeric_cols, key="dist_col")
            st.bar_chart(data[selected_col].value_counts().head(20))
        else:
            st.info("No numeric columns to visualize")
    
    with viz_col2:
        # Show time series if date column exists
        date_cols = [c for c in data.columns if 'date' in c.lower() or data[c].dtype == 'datetime64[ns]']
        if date_cols and numeric_cols:
            st.markdown("### 📅 Trend Over Time")
            date_col = date_cols[0]
            value_col = st.selectbox("Select value", numeric_cols, key="trend_col")
            try:
                trend_data = data.copy()
                trend_data[date_col] = pd.to_datetime(trend_data[date_col])
                trend_data = trend_data.sort_values(date_col)
                st.line_chart(trend_data.set_index(date_col)[value_col])
            except Exception:
                st.info("Could not create time series chart")
        else:
            # Show correlation or top values
            st.markdown("### 🔝 Top Values")
            if numeric_cols:
                top_col = numeric_cols[0]
                st.dataframe(data.nlargest(10, top_col)[[top_col]], hide_index=True)
    
    # Feature importance (canonical top-level key, normalized by orchestrate_workflow)
    st.markdown("### 🎯 Feature Importance")
    fi = result.get("feature_importance")
    if isinstance(fi, dict) and fi:
        import plotly.express as px

        fi_sorted = sorted(fi.items(), key=lambda kv: abs(kv[1]), reverse=True)[:15]
        # Reverse so the highest-importance bar renders at the top
        labels = [name for name, _ in fi_sorted][::-1]
        values = [score for _, score in fi_sorted][::-1]
        fig = px.bar(
            x=values,
            y=labels,
            orientation="h",
            labels={"x": "Importance", "y": "Feature"},
            template="plotly_dark",
        )
        fig.update_layout(margin={"l": 10, "r": 10, "t": 10, "b": 10}, height=max(240, 28 * len(labels)))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info(
            "Feature importance isn't available for this analysis — descriptive "
            "runs and some model types don't produce importance scores."
        )
    
    # ========== KEY FINDINGS ==========
    st.markdown("---")
    st.markdown("## 💡 Key Findings")
    
    findings = []
    
    # Generate findings from the data and results
    # 1. Data shape
    findings.append(f"📊 **Dataset Size**: Your data contains **{len(data):,} records** across **{len(data.columns)} variables**.")
    
    # 2. Missing data
    missing_pct = (data.isna().sum().sum() / data.size) * 100
    if missing_pct > 0:
        findings.append(f"⚠️ **Data Quality**: Found **{missing_pct:.1f}% missing values**. Consider data cleaning for better results.")
    else:
        findings.append("✅ **Data Quality**: No missing values detected. Your data is complete!")
    
    # 3. Analysis type reasoning
    decision = result.get("modeling_decision", {})
    if decision.get("reasoning"):
        findings.append(f"🤖 **Analysis Choice**: {decision['reasoning']}")
    
    # 4. Model performance
    if score:
        if score > 0.8:
            findings.append(f"🌟 **Strong Performance**: Model achieved **{score_display}** accuracy - excellent predictive power!")
        elif score > 0.6:
            findings.append(f"👍 **Good Performance**: Model achieved **{score_display}** accuracy - solid results.")
        else:
            findings.append(f"📈 **Room for Improvement**: Model achieved **{score_display}** - consider adding more features or data.")
    
    # 5. Column insights
    cat_cols = data.select_dtypes(include=['object']).columns
    if len(cat_cols) > 0:
        findings.append(f"🏷️ **Categorical Variables**: Found **{len(cat_cols)} text/category columns** that could be used for grouping.")
    
    # 6. Numeric insights
    if numeric_cols:
        findings.append(f"📈 **Numeric Variables**: Found **{len(numeric_cols)} numeric columns** suitable for statistical analysis.")
    
    # Display findings as a nice report
    for finding in findings:
        st.markdown(f"""
        <div style="background: #1e1e2e; padding: 1rem; border-radius: 0.5rem; 
                    margin: 0.5rem 0; border-left: 4px solid #667eea;">
            {finding}
        </div>
        """, unsafe_allow_html=True)
    
    # ========== DETAILED METRICS ==========
    if metrics:
        st.markdown("---")
        st.markdown("## 📏 Detailed Metrics")
        
        metrics_col1, metrics_col2 = st.columns(2)
        
        with metrics_col1:
            st.markdown("### Performance Metrics")
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    st.markdown(f"- **{key.replace('_', ' ').title()}**: {value:.4f}" if isinstance(value, float) else f"- **{key.replace('_', ' ').title()}**: {value}")
        
        with metrics_col2:
            if result.get("model_info", {}).get("merge_report"):
                st.markdown("### Data Enrichment")
                merge = result["model_info"]["merge_report"]
                st.markdown(f"- **Tables Considered**: {merge.get('tables_considered', 'N/A')}")
                st.markdown(f"- **Successful Merges**: {merge.get('successful_merges', 0)}")
                st.markdown(f"- **New Columns Added**: {merge.get('total_new_columns', 0)}")
    
    # ========== RECOMMENDATIONS ==========
    st.markdown("---")
    st.markdown("## 🎯 Recommendations")
    
    recommendations = []
    
    if result.get("needs_role_review"):
        recommendations.append("🔍 **Review Column Roles**: The model suggests reviewing how columns are interpreted. Go to Analyze → Configure to adjust.")
    
    if missing_pct > 10:
        recommendations.append("🧹 **Clean Your Data**: High missing value percentage. Consider imputation or removing incomplete records.")
    
    if not score or score < 0.6:
        recommendations.append("📊 **Add More Features**: Model performance could improve with additional relevant data columns.")
    
    if len(data) < 1000:
        recommendations.append("📈 **More Data Needed**: Small dataset detected. More records typically improve model accuracy.")
    
    if not recommendations:
        recommendations.append("✅ **Looking Good!**: Your analysis completed successfully. Explore the visualizations above for insights.")

    for rec in recommendations:
        st.info(rec)

    # ========== BUILD PRESENTATION (P2-5, Persuade stage) ==========
    st.markdown("---")
    st.markdown("## 🎤 Build Presentation")
    st.caption("Distill this analysis into a self-contained brief for a specific audience.")

    pres_col1, pres_col2 = st.columns([1, 2])
    with pres_col1:
        audience_label = st.selectbox(
            "Who is the audience?",
            ["Collaborator", "Decision-maker", "Myself"],
        )
    with pres_col2:
        claim = st.text_input(
            "What is the core claim?",
            placeholder="e.g. Rising rates are driving churn in the west region",
        )

    if claim:
        try:
            from reports.presentation_builder import build_presentation
            _confounds = []
            try:
                from orchestration.confound_tags import get_confound_store
                _pid = st.session_state.get("active_project_id")
                if _pid:
                    _confounds = get_confound_store().get_tags(
                        _pid, domain=st.session_state.get("data_name"), limit=5)
            except Exception:
                pass
            _audience_map = {"Collaborator": "collaborator",
                             "Decision-maker": "decision_maker",
                             "Myself": "self"}
            html_out = build_presentation(
                result,
                claim,
                audience=_audience_map[audience_label],
                confound_tags=_confounds,
                data_name=st.session_state.get("data_name", ""),
                source_ref=f"Assay run {result.get('run_id', '')}",
            )
            st.download_button(
                "📄 Download presentation (HTML)",
                html_out,
                file_name="assay_brief.html",
                mime="text/html",
            )
        except Exception as e:
            st.error(f"Presentation build failed: {e}")
    else:
        st.caption("Enter a core claim to generate the brief.")

# ============================================================================
# CHAT PAGE
# ============================================================================
# Cascade: keyword responder (deterministic first rung) -> CascadePlanner
# (glass-box path ported from v1: plan provenance, artifact saves via
# cascade_execute, interaction logging, feedback buttons).

def _log_chat_interaction(prompt: str, response: str, success: bool) -> int | None:
    """Log a chat exchange; returns the interaction id (None if unavailable)."""
    try:
        from llm_learning.interaction_logger import InteractionType, get_interaction_logger
        return get_interaction_logger().log(
            prompt=prompt,
            response=str(response)[:1000],
            interaction_type=InteractionType.CHAT,
            execution_success=success,
        )
    except Exception:
        return None


def _chat_respond(prompt: str, data: pd.DataFrame) -> dict[str, Any]:
    """Answer a chat prompt: confound notes, then keyword rung, then planner."""
    # Rung 0: manual confound tags (P2-3) — "this may be confounded by X".
    # Must run before the keyword rung, whose "note/pattern" keywords would
    # otherwise hijack the message.
    try:
        from orchestration.confound_tags import get_confound_store, parse_manual_confound
        confound_desc = parse_manual_confound(prompt)
    except Exception:
        confound_desc = None
    if confound_desc:
        proj_id = st.session_state.get("active_project_id")
        if proj_id:
            try:
                get_confound_store().add_tag(
                    proj_id, confound_desc,
                    domain=st.session_state.get("data_name"),
                )
                content = (f"📌 Noted as a confound on this project: *{confound_desc}*. "
                           "It will resurface when future analyses touch this data.")
            except Exception as e:
                content = f"I couldn't record that confound: {e}"
        else:
            content = ("I can record confound notes durably only inside a project — "
                       "select or create one in the sidebar, then tell me again.")
        return {"role": "assistant", "content": content, "source": "confound",
                "interaction_id": _log_chat_interaction(prompt, content, success=True)}

    # Rung 1: deterministic keyword responder (no LLM, no planner). Only
    # eligible for FAQ-shaped queries — anything actionable (filter, chart,
    # aggregate, model, ...) must reach the planner, so we gate on the
    # regex-only intent decision.
    keyword_eligible = True
    try:
        from orchestration import Intent, classify_intent_detailed
        decision = classify_intent_detailed(prompt, llm_fallback=False)
        keyword_eligible = decision.intent in (Intent.DESCRIBE_DATA, Intent.UNKNOWN)
    except Exception:
        pass

    quick = _keyword_chat_response(prompt, data) if keyword_eligible else None
    if quick is not None:
        return {
            "role": "assistant",
            "content": quick,
            "source": "keyword",
            "interaction_id": _log_chat_interaction(prompt, quick, success=True),
        }

    # Rung 2: CascadePlanner (plans, executes tools, saves run artifacts)
    try:
        from ui.chat_logic import cascade_execute, generate_natural_answer
    except ImportError as e:
        content = f"Chat engine unavailable ({e})."
        return {"role": "assistant", "content": content, "source": "error",
                "interaction_id": None}

    # Persona inference from leading chat turns (ADR-001). Only forwarded when
    # actually inferred — injecting a zero-signal default would fabricate
    # context the user never provided.
    persona = None
    try:
        from orchestration.persona import infer_persona
        user_turns = [m.get("content", "")
                      for m in st.session_state.get("chat_history", [])
                      if m.get("role") == "user"][:6]
        user_turns.append(prompt)
        inferred = infer_persona(user_turns)
        if inferred.source != "default":
            persona = inferred
    except Exception:
        pass

    result = cascade_execute(data, prompt,
                             context={"persona": persona} if persona else None)

    if not result.get("success"):
        content = ("I couldn't complete that request. "
                   f"Reason: {result.get('error') or 'unknown error'}")
        return {
            "role": "assistant",
            "content": content,
            "source": "planner",
            "plan_type": result.get("plan_type", ""),
            "intent": result.get("intent", ""),
            "intent_method": result.get("intent_method", ""),
            "steps": result.get("steps", []),
            "interaction_id": _log_chat_interaction(prompt, content, success=False),
        }

    output = result.get("output")
    payload = None
    if output is None or (isinstance(output, str) and not output):
        content = "I've processed your request."
    elif isinstance(output, str):
        content = output
    else:
        natural = generate_natural_answer(prompt, output)
        content = natural or ("I've processed your request — "
                              "see the results below.")
        payload = output

    # Surface prior confound tags when this project's data has recorded ones
    confound_context = []
    try:
        from orchestration.confound_tags import get_confound_store
        proj_id = st.session_state.get("active_project_id")
        if proj_id:
            confound_context = get_confound_store().get_tags(
                proj_id, domain=st.session_state.get("data_name"), limit=3)
    except Exception:
        confound_context = []
    if confound_context:
        notes = "; ".join(t["description"][:140] for t in confound_context[:2])
        content += f"\n\n📌 *Previously noted in this project: {notes}*"

    return {
        "role": "assistant",
        "content": content,
        "data": payload,
        "source": "planner",
        "plan_type": result.get("plan_type", ""),
        "intent": result.get("intent", ""),
        "intent_method": result.get("intent_method", ""),
        "steps": result.get("steps", []),
        "query": prompt,
        "persona": result.get("persona"),
        "dataset": st.session_state.get("data_name"),
        "confound_tags": confound_context,
        "success": True,
        "interaction_id": _log_chat_interaction(prompt, content, success=True),
    }


def _render_chat_message(msg: dict[str, Any], idx: int) -> None:
    """Render one chat history entry, with data, provenance, and feedback."""
    role = msg.get("role", "assistant")
    with st.chat_message("user" if role == "user" else "assistant"):
        st.markdown(msg.get("content", ""))

        data = msg.get("data")
        if data is not None:
            if isinstance(data, pd.DataFrame):
                st.dataframe(data)
            elif isinstance(data, (dict, list)):
                with st.expander("View results data", expanded=False):
                    st.json(data)
            else:
                st.write(data)

        if role != "user":
            # Glass-box provenance
            source = msg.get("source", "")
            if source == "keyword":
                st.caption("via keyword rung (deterministic)")
            elif source == "confound":
                st.caption("via confound recorder (knowledge web)")
            elif source == "planner":
                bits = [f"via planner — source: {msg.get('plan_type') or '?'}"]
                if msg.get("intent"):
                    bits.append(f"intent: {msg['intent']} ({msg.get('intent_method') or '?'})")
                st.caption(", ".join(bits))
                steps = msg.get("steps") or []
                if steps:
                    with st.expander("Execution steps", expanded=False):
                        for s in steps:
                            line = (f"{s.get('step_num')}. `{s.get('tool')}` — "
                                    f"{s.get('status')} ({s.get('duration_ms', 0)}ms)")
                            if s.get("input_resolution"):
                                line += f" · inputs: {', '.join(s['input_resolution'])}"
                            st.markdown(line)
                            if s.get("error"):
                                st.caption(f"error: {s['error']}")

                # Distill stage (ADR-004): export the run as a Jupyter notebook
                if steps and msg.get("success"):
                    try:
                        from artifacts.notebook_builder import build_notebook
                        st.download_button(
                            "📓 Export as notebook",
                            build_notebook(msg),
                            file_name="assay_analysis.ipynb",
                            mime="application/x-ipynb+json",
                            key=f"nb_{idx}",
                        )
                    except Exception as e:
                        st.caption(f"Notebook export unavailable: {e}")

            # Feedback buttons (thumbs up/down -> InteractionLogger rating)
            interaction_id = msg.get("interaction_id")
            if interaction_id:
                try:
                    from ui.feedback_handler import render_feedback_buttons
                    render_feedback_buttons(interaction_id, msg.get("content", ""),
                                            key_prefix=f"chat_{idx}")
                except Exception:
                    pass


def render_chat():
    st.markdown("# 💬 Chat with Your Data")

    if st.session_state.data is None:
        # Mine stage (P2-4): no data yet — suggest public data sources
        st.info("No data loaded yet. Describe what you're investigating and "
                "I'll suggest public data sources — or upload a CSV from the sidebar.")
        no_data_q = st.chat_input("What are you investigating? (e.g. 'unemployment rate trends')")
        if no_data_q:
            st.session_state.pending_connector_query = no_data_q
        pending = st.session_state.get("pending_connector_query")
        if pending:
            try:
                from connectors.registry import get_connector_registry
                from orchestration.persona import infer_persona
                persona = infer_persona([pending])
                registry = get_connector_registry()
                suggestions = registry.suggest(persona, pending)
                datasets = registry.search(pending, limit=5)
            except Exception as e:
                suggestions, datasets = [], []
                st.error(f"Connector registry unavailable: {e}")

            if not suggestions and not datasets:
                st.warning("I couldn't map that to a known public data source. "
                           "Try economic or demographic terms, or upload a CSV.")
            else:
                st.markdown(f"*Your question:* **{pending}**")
                for sugg in suggestions:
                    st.markdown(f"**{sugg.name}** — {sugg.reason}")
                for ds in datasets:
                    ds_col1, ds_col2 = st.columns([4, 1])
                    ds_col1.markdown(
                        f"`{ds.dataset_id}` — **{ds.name}** ({ds.frequency})  \n"
                        f"{ds.description[:100]}"
                    )
                    if ds_col2.button("Fetch", key=f"fetch_{ds.dataset_id}"):
                        try:
                            fetched = registry.fetch(ds.dataset_id)
                            st.session_state.data = fetched
                            st.session_state.data_name = ds.name
                            st.session_state.pending_connector_query = None
                            st.rerun()
                        except Exception as e:
                            st.error(f"Fetch failed: {e} — is the API key set "
                                     "(e.g. FRED_API_KEY)?")
        if st.button("← Go to Home"):
            st.session_state.page = "home"
            st.rerun()
        return

    # Chat interface
    st.markdown("Ask questions about your data in natural language.")

    # Display chat history
    chat_container = st.container()
    with chat_container:
        for idx, msg in enumerate(st.session_state.chat_history):
            _render_chat_message(msg, idx)

    # Chat input
    st.markdown("---")

    # Suggested questions
    if not st.session_state.chat_history:
        st.markdown("### 💡 Suggested Questions")
        suggestions = [
            "What are the main patterns in this data?",
            "Which columns have the most missing values?",
            "Show me a summary of the numeric columns",
            "What would be a good target variable to predict?",
        ]

        cols = st.columns(2)
        for i, sugg in enumerate(suggestions):
            with cols[i % 2]:
                if st.button(sugg, key=f"sugg_{i}"):
                    st.session_state.chat_history.append({"role": "user", "content": sugg})
                    st.session_state.chat_history.append(
                        _chat_respond(sugg, st.session_state.data)
                    )
                    st.rerun()

    # Text input
    user_input = st.chat_input("Ask a question about your data...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("Working on it..."):
            st.session_state.chat_history.append(
                _chat_respond(user_input, st.session_state.data)
            )
        st.rerun()

    # Clear chat button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


def _keyword_chat_response(question: str, data: pd.DataFrame) -> str | None:
    """Deterministic first rung: answer FAQ-shaped questions via keyword rules.

    Returns None when no rule matches, so the caller falls through to the
    CascadePlanner. No LLM calls belong in this function.
    """
    question_lower = question.lower()
    
    # Simple pattern matching for common questions
    if any(kw in question_lower for kw in ["missing", "null", "na ", "nan"]):
        missing = data.isna().sum()
        missing = missing[missing > 0]
        if len(missing) == 0:
            return "Great news! Your data has no missing values."
        return "Here are the columns with missing values:\n\n" + "\n".join(
            f"- **{col}**: {count:,} missing ({count/len(data)*100:.1f}%)"
            for col, count in missing.items()
        )
    
    if any(kw in question_lower for kw in ["summary", "describe", "statistics", "stats"]):
        desc = data.describe().round(2)
        return f"Here's a statistical summary of your numeric columns:\n\n{desc.to_markdown()}"
    
    if any(kw in question_lower for kw in ["column", "feature", "field", "variable"]):
        lines = [f"Your dataset has **{len(data.columns)} columns**:\n"]
        for col in data.columns:
            dtype = str(data[col].dtype)
            nunique = data[col].nunique()
            missing_pct = data[col].isna().mean() * 100
            lines.append(f"- **{col}** — {dtype}, {nunique:,} unique values" + 
                        (f", {missing_pct:.1f}% missing" if missing_pct > 0 else ""))
        return "\n".join(lines)
    
    if any(kw in question_lower for kw in ["rows", "size", "shape", "how many", "count"]):
        mem_mb = data.memory_usage(deep=True).sum() / 1024 / 1024
        return f"Your dataset has **{len(data):,} rows** and **{len(data.columns)} columns** ({mem_mb:.1f} MB in memory)."
    
    if any(kw in question_lower for kw in ["time series", "timeseries", "temporal", "date", "time"]):
        # Look for date/time columns
        date_cols = []
        for col in data.columns:
            if data[col].dtype == "datetime64[ns]":
                date_cols.append((col, "datetime"))
            elif "date" in col.lower() or "time" in col.lower():
                date_cols.append((col, str(data[col].dtype)))
        
        if date_cols:
            lines = ["📅 **Time-related columns found:**\n"]
            for col, dtype in date_cols:
                sample = data[col].dropna().iloc[0] if len(data[col].dropna()) > 0 else "N/A"
                lines.append(f"- **{col}** ({dtype}) — e.g., `{sample}`")
            lines.append("\nThis data appears suitable for time-series analysis!")
            return "\n".join(lines)
        return "No obvious date/time columns found. Check if dates are stored as strings or integers."
    
    if any(kw in question_lower for kw in ["pattern", "insight", "interesting", "notice"]):
        insights = []
        # Check for date columns
        date_cols = [c for c in data.columns if "date" in c.lower() or data[c].dtype == "datetime64[ns]"]
        if date_cols:
            insights.append(f"📅 Found date columns: {', '.join(date_cols)} — this could be time-series data")
        
        # Check for high cardinality (ID columns)
        for col in data.columns:
            if data[col].nunique() == len(data):
                insights.append(f"🔑 Column '{col}' has all unique values — likely an ID column")
        
        # Check for binary columns
        binary_cols = [c for c in data.columns if data[c].nunique() == 2]
        if binary_cols:
            insights.append(f"✅ Binary columns found: {', '.join(binary_cols)} — good for classification")
        
        # Check for low cardinality (categorical)
        cat_cols = [c for c in data.columns if 2 < data[c].nunique() <= 20]
        if cat_cols:
            insights.append(f"📊 Categorical columns: {', '.join(cat_cols[:5])} — good for grouping/segmentation")
        
        # Check for numeric columns
        num_cols = data.select_dtypes(include=["int64", "float64"]).columns.tolist()
        if num_cols:
            insights.append(f"📈 Numeric columns: {', '.join(num_cols[:5])} — suitable for regression/correlation")
        
        if insights:
            return "Here are some patterns I noticed:\n\n" + "\n".join(insights)
        return "I'd need to run a deeper analysis to find patterns. Try running the full analysis!"
    
    if any(kw in question_lower for kw in ["target", "predict", "forecast", "model"]):
        # Suggest potential targets
        suggestions = []
        for col in data.columns:
            if data[col].nunique() <= 10 and data[col].nunique() > 1:
                suggestions.append(f"- **{col}** (categorical, {data[col].nunique()} classes) — classification")
            elif data[col].dtype in ["int64", "float64"] and "id" not in col.lower():
                suggestions.append(f"- **{col}** (numeric) — regression")
        
        if suggestions:
            return "Here are potential target columns for prediction:\n\n" + "\n".join(suggestions[:8])
        return "I couldn't identify obvious target columns. What are you trying to predict?"
    
    if any(kw in question_lower for kw in ["correlation", "correlate", "related", "relationship"]):
        num_data = data.select_dtypes(include=["int64", "float64"])
        if len(num_data.columns) < 2:
            return "Need at least 2 numeric columns to compute correlations."
        corr = num_data.corr()
        # Find top correlations
        pairs = []
        for i, col1 in enumerate(corr.columns):
            for col2 in corr.columns[i+1:]:
                pairs.append((col1, col2, corr.loc[col1, col2]))
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        
        lines = ["**Top correlations:**\n"]
        for col1, col2, r in pairs[:5]:
            strength = "strong" if abs(r) > 0.7 else "moderate" if abs(r) > 0.4 else "weak"
            direction = "positive" if r > 0 else "negative"
            lines.append(f"- **{col1}** ↔ **{col2}**: {r:.3f} ({strength} {direction})")
        return "\n".join(lines)
    
    if any(kw in question_lower for kw in ["type", "dtype", "data type"]):
        type_counts = data.dtypes.value_counts()
        lines = ["**Column data types:**\n"]
        for dtype, count in type_counts.items():
            cols = data.select_dtypes(include=[dtype]).columns.tolist()
            lines.append(f"- **{dtype}**: {count} columns — {', '.join(cols[:5])}" + 
                        (f"... (+{len(cols)-5} more)" if len(cols) > 5 else ""))
        return "\n".join(lines)
    
    # No keyword rule matched: fall through to the CascadePlanner rung.
    return None

# ============================================================================
# SETTINGS PAGE
# ============================================================================
def render_settings():
    st.markdown("# ⚙️ Settings")


    st.markdown(f"**Status:** {llm_status_badge()}")
    st.caption(
        "Without an LLM, Assay still runs the full deterministic pipeline "
        "(profiling, modeling, charts). LLM features — natural-language "
        "answers, generated analysis code, business summaries — need one."
    )
    st.markdown("---")
    st.markdown("### 🤖 LLM Configuration")

    _MODES = ["Local model (GGUF)", "Bring your own key", "No LLM"]
    mode = st.radio("LLM mode", _MODES, key="llm_mode",
                    horizontal=True)

    # "No LLM" is an explicit, honest opt-out enforced in llm_interface
    os.environ["ASSAY_DISABLE_LLM"] = "1" if mode == "No LLM" else "0"

    try:
        from llm_manager.registry import get_registry
        registry = get_registry()
    except Exception as e:
        st.error(f"LLM registry unavailable: {e}")
        registry = None

    if mode == "Local model (GGUF)" and registry is not None:
        local_models = registry.get_local_models()
        active = registry.get_active_model()
        if local_models:
            names = [m.name for m in local_models]
            default_idx = next(
                (i for i, m in enumerate(local_models) if active and m.id == active.id), 0
            )
            chosen = st.selectbox("Local model", names, index=default_idx)
            chosen_model = local_models[names.index(chosen)]
            st.caption(
                f"Context window: {chosen_model.context_length:,} tokens"
                + (f" · {chosen_model.size_gb:.1f} GB" if chosen_model.size_gb else "")
            )
            if st.button("Use this model"):
                if registry.set_active_model(chosen_model.id):
                    st.success(f"Active model: {chosen_model.name}")
                else:
                    st.error("Could not activate model — see logs.")
        else:
            st.info("No local GGUF models found. Drop a .gguf file in "
                    "`adm/llm_backends/local_model/` or rescan.")
        if st.button("🔄 Rescan local models"):
            found = registry.scan_local_models()
            st.success(f"Scan complete — {found} model(s) registered.")
            st.rerun()

    elif mode == "Bring your own key" and registry is not None:
        st.caption("Keys are held in this session's environment only — they are "
                   "not written to disk or logged.")
        key_col1, key_col2 = st.columns(2)
        with key_col1:
            openai_key = st.text_input("OpenAI API key", type="password", key="byok_openai")
            if openai_key:
                os.environ["OPENAI_API_KEY"] = openai_key
        with key_col2:
            anthropic_key = st.text_input("Anthropic API key", type="password", key="byok_anthropic")
            if anthropic_key:
                os.environ["ANTHROPIC_API_KEY"] = anthropic_key

        cloud_models = registry.get_cloud_models() + registry.get_ollama_models()
        if cloud_models:
            active = registry.get_active_model()
            names = [m.name for m in cloud_models]
            default_idx = next(
                (i for i, m in enumerate(cloud_models) if active and m.id == active.id), 0
            )
            chosen = st.selectbox("Provider model", names, index=default_idx)
            chosen_model = cloud_models[names.index(chosen)]
            if st.button("Use this model"):
                if registry.set_active_model(chosen_model.id):
                    st.success(f"Active model: {chosen_model.name}")
                else:
                    st.error("Could not activate model — see logs.")

        if st.button("🔌 Test connection"):
            with st.spinner("Testing..."):
                try:
                    from llm_manager.llm_interface import get_llm_completion
                    reply = get_llm_completion(
                        "Reply with exactly: OK", max_tokens=5, temperature=0.0
                    )
                    if reply.strip():
                        st.success(f"Connection works — model replied: {reply.strip()[:40]}")
                    else:
                        st.error("No response. Check the key, model selection, and network.")
                except Exception as e:
                    st.error(f"Connection failed: {e}")

    elif mode == "No LLM":
        st.info(
            "LLM features are off. Unavailable until re-enabled: chat "
            "natural-language answers, LLM plan fallback for novel queries, "
            "generated analysis code, and business summaries. Everything "
            "deterministic keeps working."
        )

    st.markdown("---")

    st.markdown("### 📊 Current Analysis Configuration")
    st.caption("Set per-run in Analyze → Configure → Advanced Options. "
               "Values below are environment-derived defaults.")
    from config import MAX_FEATURES_FIRST_PASS, MAX_ROWS_FIRST_PASS
    cfg_col1, cfg_col2, cfg_col3 = st.columns(3)
    cfg_col1.metric("Max rows (first pass)", f"{MAX_ROWS_FIRST_PASS:,}")
    cfg_col2.metric("Max features (first pass)", f"{MAX_FEATURES_FIRST_PASS:,}")
    cfg_col3.metric("Local data dir", os.getenv("LOCAL_DATA_DIR", "local_data"))

    st.markdown("---")

    st.markdown("### ℹ️ About")
    st.info("""
    **Assay Analytics** v1.0

    An AI-powered data analysis platform featuring:
    - Automatic model selection
    - Semantic data enrichment
    - Local LLM integration
    - SHAP explanations

    Built with Streamlit, scikit-learn, and ❤️
    """)

# ============================================================================
# MAIN ROUTING
# ============================================================================
def main():
    page = st.session_state.page
    
    if page == "home":
        render_home()
    elif page == "analyze":
        render_analyze()
    elif page == "results":
        render_results()
    elif page == "chat":
        render_chat()
    elif page == "settings":
        render_settings()
    else:
        render_home()

if __name__ == "__main__":
    main()
