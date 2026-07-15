"""
LLM code-generation executor for analytical queries.

Home of the generate → sandbox-execute → self-correct loop that backs the
`custom_python` tool. Lives in orchestration (not ui/) so the tool registry
never imports from the UI layer; ui/chat_logic re-exports these names for
its own callers.

No streamlit dependencies allowed in this module.
"""
import threading
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from utils.logging import get_logger

logger = get_logger(__name__)


# ============================================================================
# LLM access
# ============================================================================

def _llm(prompt: str, max_tokens: int = 1024) -> str:
    """Get an LLM completion via the unified interface ("" when unavailable)."""
    try:
        from llm_manager.llm_interface import get_llm_completion, is_llm_available
        if is_llm_available():
            return get_llm_completion(prompt, max_tokens=max_tokens, temperature=0.3)
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"LLM error: {e}")
    return ""


# ============================================================================
# Learning-system access (RAG) — lazy singletons, no streamlit caching
# ============================================================================

_learning_lock = threading.Lock()
_vector_store: Optional[Any] = None
_embedder: Optional[Any] = None
_learning_unavailable = False


def _learning_components() -> Tuple[Optional[Any], Optional[Any]]:
    """Return (vector_store, embedder), initialising them once."""
    global _vector_store, _embedder, _learning_unavailable
    if _learning_unavailable:
        return None, None
    if _vector_store is None or _embedder is None:
        with _learning_lock:
            if (_vector_store is None or _embedder is None) and not _learning_unavailable:
                try:
                    from learning.vector_store import VectorStore
                    from learning.embeddings import EmbeddingModel
                    _vector_store = VectorStore()
                    _embedder = EmbeddingModel()
                except Exception as e:
                    logger.warning(f"Learning system init failed: {e}")
                    _learning_unavailable = True
    return _vector_store, _embedder


def get_rag_context(query: str) -> str:
    """Retrieve similar code examples for the query."""
    vs, emb = _learning_components()
    if not vs or not emb:
        return ""

    try:
        vector = emb.embed_query(query)
        results = vs.search(vector, limit=2, threshold=0.7)
        if not results:
            return ""

        examples_str = "\nRELEVANT EXAMPLES:\n"
        for res in results:
            examples_str += f"- Intent: {res['intent']}\n  Code:\n{res['code']}\n"
        return examples_str
    except Exception as e:
        logger.warning(f"RAG retrieval failed: {e}")
        return ""


def get_style_rules() -> str:
    """Retrieve active style rules from the vector store."""
    vs, emb = _learning_components()
    if not vs or not emb:
        return ""

    try:
        vector = emb.embed_query("formatting style guidelines colors fonts")
        results = vs.search(vector, limit=5, threshold=0.4)

        # Filter client-side for source='style_rule' to be sure
        style_rules = [res for res in results if res.get("source") == "style_rule"]

        if not style_rules:
            return ""

        rules_str = "\nSTYLE & FORMATTING GUIDELINES:\n"
        for res in style_rules:
            rules_str += f"- {res['intent']}: {res['code']}\n"
        return rules_str
    except Exception as e:
        logger.warning(f"Style retrieval failed: {e}")

    return ""


# ============================================================================
# Code generation + sandboxed execution
# ============================================================================

def generate_analysis_code(df: pd.DataFrame, query: str, context: str = "", datasets: Optional[Dict[str, pd.DataFrame]] = None) -> str:
    """Generate pandas code to answer a natural language query."""
    columns = df.columns.tolist()
    dtypes = {col: str(df[col].dtype) for col in columns}
    sample = df.head(3).to_string()

    context_str = f"\nDATASET CONTEXT: {context}\n" if context else ""

    # RAG Injection
    rag_context = get_rag_context(query)
    style_context = get_style_rules()

    # Add datasets info if available
    datasets_info = ""
    if datasets:
        datasets_info = "\nAVAILABLE DATASETS (access via 'datasets' dict):\n"
        for name in datasets:
            if name != "primary": # avoid confusion if primary is in there twice
                datasets_info += f"- datasets['{name}']\n"

    prompt = f"""You are a data analyst. Generate Python pandas code to answer this question.
{context_str}
{rag_context}
{style_context}
{datasets_info}
DATAFRAME INFO:
- Variable name: df (Primary Dataset)
- Columns: {columns}
- Types: {dtypes}
- Sample data:
{sample}

QUESTION: {query}

Generate ONLY the Python code (no markdown, no explanation). The code must be valid Python.
1. Use the 'df' variable for the primary dataset.
2. Use 'datasets[name]' for other datasets if needed.
3. Store the final result in a variable called 'result'.
4. Be safe (no file operations, no external imports).
5. DO NOT use multi-line f-strings with single quotes. Use concatenation or triple quotes if needed.
6. DO NOT generate plots or charts here.

Code:"""

    return _llm(prompt, max_tokens=1500)


def safe_execute(code: str, df: pd.DataFrame, datasets: Optional[Dict[str, pd.DataFrame]] = None) -> tuple:
    """
    Safely execute generated code.
    Returns (success, result, error)
    """
    # Clean code
    code = code.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    # Security checks
    dangerous = ["import os", "import sys", "subprocess", "open(", "exec(",
                 "eval(", "__import__", "shutil", "requests."]
    for pattern in dangerous:
        if pattern in code:
            logger.warning(f"Security: Blocked code containing '{pattern}'")
            return False, None, f"Blocked unsafe pattern: {pattern}"

    # Execute
    logger.info("Security: Executing generated code (Blocklist Sandbox)")
    namespace = {"df": df, "pd": pd, "np": np, "result": None}
    if datasets:
        namespace["datasets"] = datasets # Inject all datasets

    try:
        exec(code, namespace)
        return True, namespace.get("result"), None
    except Exception as e:
        return False, None, str(e)


def execute_analysis_with_retry(df: pd.DataFrame, query: str, context: str = "", datasets: Optional[Dict[str, pd.DataFrame]] = None, max_retries: int = 3) -> tuple:
    """
    Generate and execute analysis code with self-correction retry loop.
    Returns (success, result, code, error_message)
    """
    import time

    # Initial generation
    code = generate_analysis_code(df, query, context, datasets)

    error = None
    for attempt in range(max_retries + 1):
        if not code:
            return False, None, "", "LLM failed to generate code."

        success, result, error = safe_execute(code, df, datasets)

        if success:
            return True, result, code, None

        # If failed, try to correct
        if attempt < max_retries:
            logger.info(f"Attempt {attempt+1} failed: {error}. Retrying...")

            # Short sleep to avoid rate limits
            time.sleep(1)

            correction_prompt = f"""The previous Python code you generated failed with this error:
{error}

Original Question: {query}

Generated Code:
{code}

Please correct the code to fix the error. Return ONLY the corrected Python code.
CRITICAL FIX INSTRUCTIONS:
1. Fix the specific error mentioned above.
2. Check for unclosed parentheses ')' or brackets ']'.
3. Check for unclosed string literals (match your quotes).
4. Avoid multi-line f-strings (they are error-prone).
5. Ensure all lines are properly indented.
"""

            code = _llm(correction_prompt, max_tokens=600)

    return False, None, code, error
