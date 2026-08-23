"""The orchestration layer must not depend on Streamlit.

Previously OutputGenerator.generate() called sys.modules.pop("streamlit")
and this test asserted the result. That made the assertion pass by force
while corrupting any live Streamlit process: the next rerun re-imported the
module and raised "DeltaGeneratorSingleton instance already exists!", so the
dashboard crashed after every completed analysis.

Purity is now checked the honest way — in a clean subprocess, where nothing
else has imported streamlit first.
"""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd

from orchestration.output_generator import OutputGenerator

REPO_ROOT = Path(__file__).resolve().parents[1]


class DummyModel:
    def __str__(self):
        return "DummyModel"


def test_output_generator_result_is_serializable(monkeypatch, tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "sales": [1, 2, 3]})
    og = OutputGenerator()
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    result = og.generate(
        DummyModel(),
        pd.Series([1, 2, 3]),
        {},
        {"model_type": "Dummy"},
        "rid",
        df,
        "sales",
        False,
        "file.csv",
    )
    payload = json.dumps(result)
    assert isinstance(payload, str)


def test_output_generator_does_not_import_streamlit(tmp_path):
    """Importing and running the generator must not pull in streamlit."""
    script = textwrap.dedent(f"""
        import sys, os
        sys.path.insert(0, {str(REPO_ROOT)!r})
        os.environ["LOCAL_DATA_DIR"] = {str(tmp_path)!r}
        import pandas as pd
        from orchestration.output_generator import OutputGenerator

        class DummyModel:
            def __str__(self):
                return "DummyModel"

        OutputGenerator().generate(
            DummyModel(), pd.Series([1, 2, 3]), {{}}, {{"model_type": "Dummy"}},
            "rid", pd.DataFrame({{"a": [1, 2, 3], "sales": [1, 2, 3]}}),
            "sales", False, "file.csv",
        )
        print("STREAMLIT_IMPORTED" if "streamlit" in sys.modules else "CLEAN")
    """)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(REPO_ROOT), timeout=300,
    )
    assert "CLEAN" in proc.stdout, (
        f"orchestration pulled in streamlit.\nstdout: {proc.stdout}\nstderr: {proc.stderr[-800:]}"
    )


def test_output_generator_leaves_streamlit_loaded(monkeypatch, tmp_path):
    """It must never unload a streamlit already imported by the caller.

    The dashboard runs inside streamlit; removing the module from sys.modules
    breaks the live app on its next rerun.
    """
    import streamlit  # noqa: F401 - the point is that it stays imported

    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))
    OutputGenerator().generate(
        DummyModel(), pd.Series([1, 2, 3]), {}, {"model_type": "Dummy"},
        "rid", pd.DataFrame({"a": [1, 2, 3], "sales": [1, 2, 3]}),
        "sales", False, "file.csv",
    )
    assert "streamlit" in sys.modules
