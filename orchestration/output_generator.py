from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from output.output_formatter import format_analysis, format_output
from preprocessing.llm_analyzer import ask_follow_up_question
from preprocessing.llm_summarizer import generate_summary
from preprocessing.metadata_parser import infer_column_meta, parse_metadata
from storage.local_backend import log_run_metadata


class OutputGenerator:
    """Compile results and summaries."""

    def generate(
        self,
        model,
        predictions,
        metrics: dict[str, Any],
        model_info: dict[str, Any],
        run_id: str,
        data: pd.DataFrame,
        target_column: str,
        needs_role_review: bool,
        file_name: str,
    ) -> dict[str, Any]:
        # NOTE: this used to pop "streamlit" from sys.modules before pickling
        # the model. Inside the running dashboard that corrupts Streamlit —
        # the next rerun re-imports it and dies with "DeltaGeneratorSingleton
        # instance already exists!", so the app crashed after every completed
        # analysis. Model pickling is handled by utils.safe_pickle and does
        # not need streamlit unloaded.
        from modeling.model_training import save_model

        save_model(model, "best_model", run_id)
        output_dir = Path("output_files")
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / f"{run_id}_predictions.csv"
        pd.DataFrame({"prediction": predictions}).to_csv(output_path, index=False)
        formatted_output = format_output(predictions)
        context = f"Model: {model}"
        try:
            best_answer = ask_follow_up_question("What is the accuracy of the model?", context)
        except Exception:
            best_answer = "analysis"
        formatted_analysis = format_analysis(best_answer)
        log_run_metadata(
            run_id,
            True,
            needs_role_review,
            file_name=file_name,
            model_type=type(model).__name__,
            model_path=str(Path("models") / run_id / "best_model"),
            metadata_path=str(output_path),
            output_path=str(output_path),
        )
        result = {
            "output": formatted_output,
            "analysis": formatted_analysis,
            "metrics": metrics,
            "recommended_models": {},
            "actions": [],
            "needs_role_review": needs_role_review,
            "run_id": run_id,
            "model_info": model_info,
        }
        summary_prompt = (
            "Given these data statistics and model outputs, write a one-page business summary, "
            "list the top 3 next steps, and include a clear call to action."
        )
        # Generate rich metadata for the summarizer
        dataset_meta = parse_metadata(data)
        column_meta = infer_column_meta(data)
        summary_output = generate_summary(
            data_stats=metrics,
            model_results=model_info,
            prompt=summary_prompt,
            dataset_meta=dataset_meta,
            column_meta=column_meta,
        )
        result.update(summary_output)
        return result
