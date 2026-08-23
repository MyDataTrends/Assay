"""Tests for artifacts.notebook_builder (P2-2, ADR-004)."""
import ast
import json

import nbformat
import pandas as pd

from artifacts.notebook_builder import build_notebook


def _plan_result(**overrides):
    base = {
        "success": True,
        "query": "filter rows where sales > 100",
        "intent": "filter",
        "intent_method": "regex",
        "plan_type": "template",
        "dataset": "sales.csv",
        "persona": {"posture": "validator", "source": "inferred"},
        "steps": [
            {
                "step_num": 1,
                "label": "filter_data",
                "tool": "filter_rows",
                "status": "success",
                "duration_ms": 3,
                "error": None,
                "input_resolution": ["static", "heuristic"],
                "resolved_inputs": {"column": "sales", "operator": ">", "value": 100.0},
                "code_generated": None,
            },
        ],
    }
    base.update(overrides)
    return base


def _code_cells(nb_json: str):
    nb = json.loads(nb_json)
    return [
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    ]


def test_produces_valid_nbformat_json():
    nb_json = build_notebook(_plan_result())
    nb = nbformat.reads(nb_json, as_version=4)
    nbformat.validate(nb)


def test_all_code_cells_are_valid_python():
    nb_json = build_notebook(_plan_result())
    for src in _code_cells(nb_json):
        ast.parse(src)  # raises SyntaxError on invalid code


def test_step_reconstruction_and_context():
    nb_json = build_notebook(_plan_result())
    nb = json.loads(nb_json)
    all_md = " ".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"
    )
    all_code = " ".join(_code_cells(nb_json))

    assert "filter rows where sales > 100" in all_md      # query in context cell
    assert "validator" in all_md                          # persona in context cell
    assert "filter_rows" in all_md                        # step commentary
    assert "df['sales'] > 100.0" in all_code              # reconstructed pandas


def test_generated_code_takes_precedence():
    result = _plan_result()
    result["steps"][0]["code_generated"] = "result = df.head(5)\nresult"
    nb_json = build_notebook(result)
    assert "df.head(5)" in " ".join(_code_cells(nb_json))


def test_confound_tags_become_commentary_not_code():
    result = _plan_result(confound_tags=[
        {"description": "Sales data excludes returns", "severity": "medium"},
    ])
    nb_json = build_notebook(result)
    nb = json.loads(nb_json)
    md = " ".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    code = " ".join(_code_cells(nb_json))
    assert "Sales data excludes returns" in md
    assert "Sales data excludes returns" not in code


def test_notebook_runs_without_data_file():
    """Every code cell executes cleanly even when the dataset is absent."""
    nb_json = build_notebook(_plan_result(dataset="definitely_missing_9x.csv"))
    namespace = {}
    for src in _code_cells(nb_json):
        src = src.replace("display(", "print(")  # display() is Jupyter-only
        exec(compile(src, "<cell>", "exec"), namespace)  # must not raise


def test_end_to_end_from_cascade_execute(isolated_learner):
    """A real planner run converts to a valid notebook."""
    from ui.chat_logic import cascade_execute

    df = pd.DataFrame({"Sales": [50.0, 150.0, 250.0], "Region": ["N", "S", "E"]})
    result = cascade_execute(df, "filter rows where Sales greater than 100")
    assert result["success"]

    nb_json = build_notebook(result)
    nb = nbformat.reads(nb_json, as_version=4)
    nbformat.validate(nb)
    for src in _code_cells(nb_json):
        ast.parse(src)
