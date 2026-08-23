"""Utilities for preprocessing data with a local LLM backend.

Now unified with the central llm_manager.
"""

import logging
import threading
import time

import pandas as pd

from config import (
    LLM_CACHE_TTL,
    LLM_MAX_CONCURRENCY,
    LLM_MAX_INPUT_CHARS,
    LLM_NON_PRINTABLE_THRESHOLD,
    LLM_TOKEN_BUDGET,
)

# Import unified interface
from llm_manager.llm_interface import get_llm_completion
from preprocessing.metadata_parser import parse_metadata
from preprocessing.prompt_templates import generate_prompt
from preprocessing.sanitize import redact

_logger = logging.getLogger(__name__)

def _guard_input(text: str) -> str:
    red = redact(text)
    if not red:
        return red
    total = len(red)
    non_printables = sum(
        1 for c in red if not c.isprintable() and c not in "\n\r\t"
    )
    if total and (non_printables / total) > LLM_NON_PRINTABLE_THRESHOLD:
        _logger.warning(
            "LLM input rejected due to non-printable ratio %.2f",
            non_printables / total,
        )
        raise ValueError("Input appears to be binary or high-entropy data")
    if total > LLM_MAX_INPUT_CHARS:
        truncated = red[:LLM_MAX_INPUT_CHARS] + "[TRUNCATED]"
        _logger.warning("LLM input truncated: %s", truncated)
        return truncated
    return red


# Repeated identical prompts are common (retries, multi-step pipelines re-asking
# the same schema question), and a local model serves them slowly. The cap keeps
# concurrent generations bounded, which matters for single-process local models.
_CACHE: dict[tuple, tuple] = {}
_CACHE_LOCK = threading.Lock()
_CONCURRENCY = threading.Semaphore(max(1, LLM_MAX_CONCURRENCY))


def llm_completion(prompt: str, max_tokens: int = LLM_TOKEN_BUDGET) -> str:
    """
    Get completion from the central LLM manager.

    Results are cached for ``LLM_CACHE_TTL`` seconds and concurrent calls are
    capped at ``LLM_MAX_CONCURRENCY``. Failures are never cached.
    """
    try:
        prompt = _guard_input(prompt)
    except ValueError:
        return "LLM input rejected"

    key = (prompt, max_tokens)
    now = time.monotonic()

    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            cached_at, value = hit
            if now - cached_at < LLM_CACHE_TTL:
                return value
            del _CACHE[key]

    try:
        with _CONCURRENCY:
            result = get_llm_completion(prompt, max_tokens=max_tokens)
    except Exception as exc:
        return f"LLM error: {exc}"

    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic(), result)
    return result


def preprocess_data_with_llm(data, task: str = "text-classification"):
    """Deprecated: returning input unchanged."""
    if isinstance(data, pd.DataFrame):
        return data
    return pd.DataFrame(data)


def analyze_dataset_with_llm(df: pd.DataFrame) -> str:
    metadata = parse_metadata(df)
    prompt = generate_prompt(metadata)
    return llm_completion(prompt, max_tokens=LLM_TOKEN_BUDGET)


def preprocess_multiple_tasks(data, tasks=None):
    if tasks is None:
        tasks = ["text-classification", "sentiment-analysis"]
    results = {}
    for task in tasks:
        results[task] = llm_completion(f"Perform {task} on: {data}", max_tokens=LLM_TOKEN_BUDGET)
    return results


def handle_missing_values(data: pd.DataFrame, strategy: str = "mean"):
    if strategy == "mean":
        return data.fillna(data.mean())
    if strategy == "median":
        return data.fillna(data.median())
    if strategy == "mode":
        return data.fillna(data.mode().iloc[0])
    raise ValueError("Unsupported strategy")


def handle_outliers(data: pd.DataFrame, method: str = "IQR"):
    if method == "IQR":
        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        return data[~((data < (q1 - 1.5 * iqr)) | (data > (q3 + 1.5 * iqr)))]
    if method == "Z-score":
        from scipy import stats
        return data[(abs(stats.zscore(data)) < 3)]
    raise ValueError("Unsupported method")


def encode_categorical_data(data: pd.Series) -> pd.Series:
    return data.astype("category").cat.codes


def preprocess_data_with_agents(data: pd.DataFrame) -> pd.DataFrame:
    data = handle_missing_values(data)
    data = handle_outliers(data)
    data = encode_categorical_data(data)
    return data


def score_similarity(uploaded_df: pd.DataFrame, datalake_dfs: dict) -> list:
    """Return datalake files sorted by similarity to the uploaded DataFrame."""
    try:
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        raise RuntimeError("scikit-learn is required for similarity scoring") from None
        
    def _summary_vector(metadata: dict):
        """Flatten a describe()-style summary into a purely numeric vector.

        The summary holds strings for categorical columns (count/unique/top/
        freq), and cosine_similarity requires floats — feeding it raw was a
        hard failure on any dataset with a text column.
        """
        frame = pd.DataFrame(metadata["summary"])
        numeric = frame.apply(pd.to_numeric, errors="coerce")
        return numeric.to_numpy(dtype=float).flatten()

    def _align(a, b):
        """Zero-pad to a common length: vector size scales with column count,
        so two different datasets otherwise produce incomparable shapes."""
        import numpy as np
        size = max(a.size, b.size)
        pad_a = np.nan_to_num(np.resize(np.pad(a, (0, size - a.size)), size))
        pad_b = np.nan_to_num(np.resize(np.pad(b, (0, size - b.size)), size))
        return pad_a, pad_b

    uploaded_metadata = parse_metadata(uploaded_df)
    uploaded_vector = _summary_vector(uploaded_metadata)
    uploaded_tags = {str(col).lower() for col in uploaded_metadata["columns"]}

    similarity_scores = {}
    for file_name, datalake_df in datalake_dfs.items():
        datalake_metadata = parse_metadata(datalake_df)
        datalake_vector = _summary_vector(datalake_metadata)
        datalake_tags = {str(col).lower() for col in datalake_metadata["columns"]}

        # Vector similarity based on dataset summaries
        vec_a, vec_b = _align(uploaded_vector, datalake_vector)
        if not vec_a.any() or not vec_b.any():
            vec_score = 0.0  # cosine is undefined against a zero vector
        else:
            vec_score = float(cosine_similarity([vec_a], [vec_b])[0][0])

        # Tag similarity based on overlapping column names
        union = uploaded_tags | datalake_tags
        tag_score = len(uploaded_tags & datalake_tags) / len(union) if union else 0.0

        # Combine the scores with equal weight
        similarity_scores[file_name] = (vec_score + tag_score) / 2

    sorted_files = sorted(similarity_scores.items(), key=lambda item: item[1], reverse=True)
    return sorted_files


def tag_dataset_with_llm(df: pd.DataFrame) -> str:
    metadata = parse_metadata(df)
    prompt = (
        "Tag the dataset columns and infer structure.\n"
        f"Columns: {metadata['columns']}\n"
        f"Types: {metadata['dtypes']}\n"
    )
    return llm_completion(prompt, max_tokens=LLM_TOKEN_BUDGET)


def recommend_models_with_llm(df: pd.DataFrame) -> str:
    metadata = parse_metadata(df)
    prompt = (
        "Recommend modeling approaches for the dataset.\n"
        f"Summary: {metadata['summary']}\n"
    )
    return llm_completion(prompt, max_tokens=LLM_TOKEN_BUDGET)
