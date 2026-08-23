"""Notebook artifact builder (P2-2, ADR-004).

Converts a CascadePlanner execution result (the dict returned by
ui.chat_logic.cascade_execute) into a Jupyter notebook JSON string. Each plan
step becomes a markdown commentary cell plus a code cell: the LLM-generated
Python where the step produced it, otherwise a deterministic pandas
reconstruction of the registered tool call.

The notebook is self-guarding: the preamble loads the dataset if the recorded
path exists and otherwise leaves an empty frame with a printed notice, and
step cells trap missing-column/missing-data errors, so the exported file runs
top-to-bottom in Jupyter without modification.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional


def _md_cell(source: str) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code_cell(source: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def _guard(code: str) -> str:
    """Wrap step code so the notebook still runs end-to-end on missing data."""
    indented = "\n".join("    " + line for line in code.rstrip().splitlines())
    return (
        "try:\n"
        f"{indented}\n"
        "except Exception as e:\n"
        "    print(f\"Step skipped: {e}\")"
    )


def _reconstruct_step_code(tool: str, inputs: Dict[str, Any]) -> Optional[str]:
    """Deterministic pandas equivalent for a registered tool invocation."""
    if tool in ("data_profiler", "basic_stats"):
        return "display(df.describe(include='all'))\ndf.info()"

    if tool == "filter_rows":
        col, op, val = inputs.get("column"), inputs.get("operator", "=="), inputs.get("value")
        if col is None:
            return None
        val_repr = repr(val)
        if op == "contains":
            return f"df = df[df[{col!r}].astype(str).str.contains({val_repr}, na=False)]\ndf"
        return f"df = df[df[{col!r}] {op} {val_repr}]\ndf"

    if tool == "group_by":
        group_cols, agg = inputs.get("group_cols"), inputs.get("agg_dict")
        if not group_cols:
            return None
        if agg:
            return f"result = df.groupby({group_cols!r}).agg({agg!r}).reset_index()\nresult"
        return f"result = df.groupby({group_cols!r}).size().reset_index(name='count')\nresult"

    if tool == "fill_missing":
        strategy = inputs.get("strategy", "mean")
        if strategy in ("mean", "median"):
            return (
                f"num_cols = df.select_dtypes('number').columns\n"
                f"df[num_cols] = df[num_cols].fillna(df[num_cols].{strategy}())\ndf"
            )
        return f"df = df.fillna({inputs.get('fill_value', 0)!r})\ndf"

    if tool == "chart_generator":
        chart, x, y = inputs.get("chart_type", "bar"), inputs.get("x"), inputs.get("y")
        px_fn = {"bar": "bar", "line": "line", "scatter": "scatter",
                 "histogram": "histogram", "pie": "pie", "heatmap": "imshow"}.get(chart, "bar")
        if chart == "heatmap":
            return "import plotly.express as px\nfig = px.imshow(df.select_dtypes('number').corr())\nfig.show()"
        args = ", ".join(a for a in (f"x={x!r}" if x else "", f"y={y!r}" if y else "") if a)
        return f"import plotly.express as px\nfig = px.{px_fn}(df{', ' + args if args else ''})\nfig.show()"

    if tool == "sort_values":
        col = inputs.get("column") or inputs.get("by")
        if col is None:
            return None
        return f"df = df.sort_values({col!r}, ascending={inputs.get('ascending', False)!r})\ndf"

    return None


def build_notebook(plan_result: Dict[str, Any]) -> str:
    """Convert a CascadePlanner execution result into Jupyter notebook JSON.

    Args:
        plan_result: dict as returned by cascade_execute() — keys used:
            query, intent, intent_method, plan_type, steps, persona,
            confound_tags (optional), success.

    Returns:
        A valid .ipynb JSON string (nbformat 4).
    """
    query = plan_result.get("query", "")
    persona = plan_result.get("persona") or {}
    steps: List[Dict[str, Any]] = plan_result.get("steps") or []

    cells: List[Dict[str, Any]] = []

    # ---- Cell 1: session context ----
    persona_line = ""
    if persona:
        posture = persona.get("posture", "")
        source = persona.get("source", "")
        if posture:
            persona_line = f"\n- **Persona:** {posture} ({source})"
    header = (
        f"# Assay Analysis Notebook\n\n"
        f"- **Query:** {query or '(not recorded)'}\n"
        f"- **Intent:** {plan_result.get('intent', '?')} "
        f"(routed via {plan_result.get('intent_method') or 'unknown'})\n"
        f"- **Plan source:** {plan_result.get('plan_type', '?')}"
        f"{persona_line}\n"
        f"- **Exported:** {datetime.now().isoformat(timespec='seconds')}\n\n"
        f"Generated by Assay's CascadePlanner. Each step below shows the tool "
        f"that ran and equivalent Python."
    )
    cells.append(_md_cell(header))

    # ---- Preamble: data loading (self-guarding) ----
    dataset = plan_result.get("dataset") or "your_data.csv"
    cells.append(_code_cell(
        "import pandas as pd\n"
        "from pathlib import Path\n\n"
        f"DATA_PATH = {str(dataset)!r}  # adjust to your dataset location\n"
        "if Path(DATA_PATH).exists():\n"
        "    df = pd.read_csv(DATA_PATH)\n"
        "else:\n"
        "    df = pd.DataFrame()\n"
        "    print(f'Dataset not found at {DATA_PATH!r} — cells below will be skipped.')"
    ))

    # ---- Per-step cells ----
    for step in steps:
        tool = step.get("tool", "?")
        status = step.get("status", "?")
        commentary = (
            f"## Step {step.get('step_num', '?')}: {step.get('label', tool)}\n\n"
            f"- **Tool:** `{tool}` — status: {status} "
            f"({step.get('duration_ms', 0)}ms)\n"
        )
        resolution = step.get("input_resolution") or []
        if resolution:
            commentary += f"- **Input resolution:** {', '.join(resolution)}\n"
        if step.get("error"):
            commentary += f"- **Error:** {step['error']}\n"
        cells.append(_md_cell(commentary))

        code = step.get("code_generated")
        if not code:
            code = _reconstruct_step_code(tool, step.get("resolved_inputs") or {})
        if code:
            cells.append(_code_cell(_guard(code)))
        else:
            cells.append(_code_cell(
                f"# Tool '{tool}' ran inside Assay's tool registry; no direct\n"
                f"# pandas equivalent is recorded for this step.\n"
                f"# Inputs: {json.dumps(step.get('resolved_inputs') or {}, default=str)}"
            ))

    # ---- Final cell: confounds and notes ----
    confounds = plan_result.get("confound_tags") or []
    if confounds:
        lines = ["## Confounds & limitations\n"]
        for tag in confounds:
            desc = tag.get("description", str(tag)) if isinstance(tag, dict) else str(tag)
            sev = tag.get("severity", "") if isinstance(tag, dict) else ""
            lines.append(f"- {'**[' + str(sev) + ']** ' if sev else ''}{desc}")
        cells.append(_md_cell("\n".join(lines)))
    else:
        cells.append(_md_cell(
            "## Confounds & limitations\n\n"
            "_No confound tags were recorded for this analysis. Absence of "
            "recorded confounds is not evidence of their absence._"
        ))

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "assay": {
                "generator": "assay.notebook_builder",
                "plan_id": plan_result.get("plan_id"),
            },
        },
        "cells": cells,
    }
    return json.dumps(notebook, indent=1)
