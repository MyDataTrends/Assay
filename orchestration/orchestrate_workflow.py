from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import (
    MAX_FEATURES_FIRST_PASS,
    MAX_ROWS_FIRST_PASS,
    PROFILE_SAMPLE_ROWS,
)
from orchestration.data_preprocessor import DataPreprocessor
from orchestration.workflow_manager import WorkflowManager
from preprocessing.metadata_parser import parse_metadata, pre_scan_metadata
from utils.logging import configure_logging
from utils.usage_tracker import check_quota

configure_logging()

def orchestrate_workflow(
    user_id: str | None = None,
    file_name: str | None = None,
    datalake_dfs=None,
    target_column=None,
    category=None,
    user_labels: dict[str, str] | None = None,
    run_id: str | None = None,
    diagnostics_config: dict | None = None,
    analysis_type: str | None = None,
    enrich: bool = True,
):
    """Entry point for running the workflow via ``WorkflowManager``.

    ``analysis_type`` is the user's analysis-mode selection: "auto",
    "descriptive", or "predictive". Note this is distinct from ``category``,
    which is a data-domain tag consumed by semantic enrichment. ``enrich``
    gates the public-data enrichment step (Advanced Options checkbox).
    """
    # Pre-scan the dataset under analysis. Prefer the user's file: datalake_dfs
    # is the enrichment corpus, so reading the subject from it size-checks
    # whichever reference table happens to come first.
    df = None
    if user_id and file_name:
        try:
            dp = DataPreprocessor()
            df, _ = dp.load_dataset(user_id, file_name, run_id)
        except Exception as exc:  # pragma: no cover - safety
            logging.warning("Pre-scan failed: %s", exc)
    if df is None and datalake_dfs:
        df = next(iter(datalake_dfs.values()), None)

    if df is not None:
        scan = pre_scan_metadata(df)
        if scan["rows"] > MAX_ROWS_FIRST_PASS or scan["columns"] > MAX_FEATURES_FIRST_PASS:
            logging.warning(
                "Dataset over caps - rows: %d cols: %d mem_mb: %.2f",
                scan["rows"],
                scan["columns"],
                scan["memory_bytes"] / (1024 ** 2),
            )
            sample = df.head(PROFILE_SAMPLE_ROWS)
            summary = parse_metadata(sample)
            return {"error": "dataset_over_cap", "summary": summary}

    manager = WorkflowManager(
        user_id or "",
        file_name or "",
        datalake_dfs,
        target_column=target_column,
        category=category,
        user_labels=user_labels,
        run_id=run_id,
    )
    result = manager.preprocess_and_cache(diagnostics_config)
    if result:
        return result
    if enrich:
        manager.enrich_with_public_data()

    warning = None
    if user_id:
        allowed, msg, _ = check_quota(user_id)
        if not allowed:
            return msg or {"error": "quota_exceeded"}
        warning = msg.get("warning") if msg else None

    intent = None
    if analysis_type == "descriptive":
        intent = {
            "modeling_decision": {
                "modeling_required": False,
                "reasoning": "User selected Descriptive Only for this analysis.",
            }
        }
    elif analysis_type == "predictive":
        intent = {
            "modeling_decision": {
                "modeling_required": True,
                "reasoning": "User selected Predictive Modeling for this analysis.",
            }
        }

    result = manager.select_and_run_analysis(intent=intent)
    if result:
        if warning:
            result["warning"] = warning
        return result

    if user_id:
        allowed, msg, _ = check_quota(user_id)
        if not allowed:
            return msg or {"error": "quota_exceeded"}
        if warning is None and msg:
            warning = msg.get("warning")

    manager.generate_outputs()
    if manager.result and warning:
        manager.result["warning"] = warning

    # Surface feature importance as a canonical top-level dict {feature: score}.
    # The trained wrapper carries raw explanation lists plus the post-preprocessing
    # feature names; without this normalization the UI has nothing to render.
    if manager.result and manager.best_model is not None:
        expl = getattr(manager.best_model, "explanations", None) or {}
        names = getattr(manager.best_model, "feature_names", None) or []
        values = (
            expl.get("feature_importances")
            or expl.get("shap_importance")
            or expl.get("coefficients")
        )
        # Linear-model coefficients can arrive as a single-row 2-D list
        if isinstance(values, list) and len(values) == 1 and isinstance(values[0], list):
            values = values[0]
        if values and len(names) == len(values):
            try:
                manager.result["feature_importance"] = {
                    str(n): float(v) for n, v in zip(names, values)
                }
            except (TypeError, ValueError):
                pass

    manager.trigger_agent_actions()
    return manager.result or {}

def run_workflow(
    data: pd.DataFrame,
    target: str | None = None,
    analysis_type: str | None = None,
    diagnostics_config: dict | None = None,
    enrich: bool = True,
):
    """
    UI entry point for "Start Analysis".

    Runs the full WorkflowManager pipeline (preprocess -> enrich -> model
    sweep -> outputs) and falls back to descriptive statistics if the
    pipeline cannot produce a result.

    Args:
        data (pd.DataFrame): The input dataset for processing.
        target (str, optional): The target column name. Defaults to None.
        analysis_type (str, optional): "auto", "descriptive", or "predictive".
        diagnostics_config (dict, optional): Per-run diagnostics toggles
            forwarded to WorkflowManager.preprocess_and_cache.
        enrich (bool): Whether to run public-data enrichment.

    Returns:
        dict: The result of the workflow execution.
    """
    import uuid
    from datetime import datetime

    run_id = str(uuid.uuid4())[:8]
    errors_encountered = []

    # Strategy 1: full WorkflowManager pipeline
    try:
        logging.info("Start Analysis: invoking WorkflowManager pipeline (run_id=%s)", run_id)
        user_id = "local_user"
        file_name = "local_upload.csv"
        user_dir = Path("local_data") / "User_Data" / user_id
        user_dir.mkdir(parents=True, exist_ok=True)

        csv_path = user_dir / file_name
        data.to_csv(csv_path, index=False)

        # Note: run_id is deliberately NOT forwarded here — DataPreprocessor.run()
        # interprets a run_id as "re-run of a stored prior run" and gates it by tier.
        # datalake_dfs is the *enrichment* corpus, not the subject of the
        # analysis (the dataset itself is loaded from disk by DataPreprocessor).
        # Passing the uploaded frame here made semantic merge join it to itself,
        # re-introducing the target as a suffixed column and producing a
        # meaningless near-perfect score.
        from storage.local_backend import load_datalake_dfs
        try:
            datalake = {k: v for k, v in load_datalake_dfs().items() if k != file_name}
        except Exception as exc:
            logging.warning("Could not load datalake for enrichment: %s", exc)
            datalake = {}

        result = orchestrate_workflow(
            user_id=user_id,
            file_name=file_name,
            datalake_dfs=datalake,
            target_column=target,
            analysis_type=analysis_type,
            diagnostics_config=diagnostics_config,
            enrich=enrich,
        )

        if result and not result.get('error'):
            result.setdefault('run_id', run_id)
            result.setdefault('timestamp', datetime.now().isoformat())
            result.setdefault('rows', len(data))
            result.setdefault('columns', len(data.columns))
            logging.info("WorkflowManager pipeline succeeded")
            return result
        else:
            errors_encountered.append(f"WorkflowManager error: {result.get('error') if result else 'empty result'}")
    except Exception as e:
        errors_encountered.append(f"WorkflowManager failed: {e}")
        logging.warning(f"WorkflowManager failed: {e}")

    # Strategy 2: Minimal fallback - just return descriptive stats
    try:
        logging.info("Using minimal fallback analysis")
        
        # Basic descriptive statistics
        numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
        stats = data[numeric_cols].describe().to_dict() if numeric_cols else {}
        
        return {
            'run_id': run_id,
            'timestamp': datetime.now().isoformat(),
            'analysis_type': 'descriptive',
            'rows': len(data),
            'columns': len(data.columns),
            'column_names': list(data.columns),
            'dtypes': {col: str(data[col].dtype) for col in data.columns},
            'stats': stats,
            'metrics': {
                'completeness': (1 - data.isna().sum().sum() / data.size) * 100,
                'numeric_columns': len(numeric_cols),
            },
            'insights': [
                f"Dataset has {len(data):,} rows and {len(data.columns)} columns",
                f"Found {len(numeric_cols)} numeric columns",
                f"Data completeness: {(1 - data.isna().sum().sum() / data.size) * 100:.1f}%",
            ],
            'warnings': errors_encountered,
            'model_info': {},
        }
    except Exception as e:
        logging.error(f"Even minimal fallback failed: {e}")
        return {
            'run_id': run_id,
            'analysis_type': 'error',
            'error': str(e),
            'warnings': errors_encountered,
        }


def setup(*_args, **_kwargs):
    """Legacy no-op setup hook preserved for backward-compatible tests."""
    return None