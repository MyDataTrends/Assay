"""
Chat Mode - Pure conversation interface for Assay.

A Julius AI-style chat experience where users can:
- Upload data via chat
- Ask questions in natural language
- Get visualizations and insights through conversation
"""

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from utils.logging import get_logger

logger = get_logger(__name__)

# Ensure project root is in path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ============================================================================
# LLM Integration
# ============================================================================

def get_llm_response(prompt: str, max_tokens: int = 1024) -> str:
    """Get LLM response using the unified interface."""
    try:
        from llm_manager.llm_interface import get_llm_completion, is_llm_available
        if is_llm_available():
            return get_llm_completion(prompt, max_tokens=max_tokens, temperature=0.3)
    except ImportError:
        pass
    except Exception as e:
        print(f"LLM Error: {e}")
    return ""

def count_tokens(text: str, model_name: str = "gpt-4o") -> int:
    """Safely count tokens in a string using tiktoken."""
    try:
        import tiktoken
        encoding = tiktoken.encoding_for_model(model_name)
        return len(encoding.encode(text))
    except ImportError:
        # Fallback approximation (roughly 4 chars per token for English)
        return len(text) // 4
    except Exception as e:
        logger.warning(f"Token counting failed: {e}")
        return len(text) // 4


def is_llm_ready() -> bool:
    """Check if LLM is available."""
    try:
        from llm_manager.llm_interface import is_llm_available
        return is_llm_available()
    except ImportError:
        return False


# ============================================================================
# Code Generation & Execution
# ============================================================================


# ============================================================================
# Cascade Planner Integration (2026 Execution Hardening)
# ============================================================================

def cascade_execute(df, query: str, context: dict | None = None) -> dict:
    """
    Execute a query using the cascade planner.
    
    This is the structured alternative to raw code generation + exec().
    Uses registered tools with retry logic and fallbacks.
    
    Returns:
        Dict with keys: success, output, error, intent, steps_completed
    """
    try:
        from orchestration import get_artifact_store, get_planner
        
        context = context or {}
        context["df"] = df
        
        planner = get_planner()
        store = get_artifact_store()
        
        # Generate and execute plan
        plan = planner.plan(query, context=context)
        result = planner.execute(plan, context=context)
        
        # Save artifact for replay
        try:
            store.save(plan, result, context)
        except Exception as e:
            print(f"Artifact save failed: {e}")
        
        # Plan provenance is recorded by the planner itself; the confidence
        # heuristic remains only as a fallback for plans from older sessions.
        confidence = plan.metadata.get("confidence", 0.0)
        plan_type = plan.metadata.get("plan_source")
        if not plan_type:
            if confidence >= 0.7:
                plan_type = "template"
            elif confidence >= 0.6:
                plan_type = "llm_generated"
            else:
                plan_type = "learned"
        routing = plan.metadata.get("routing", {}) or {}

        steps = [
            {
                "step_num": i + 1,
                "label": step.action,
                "tool": step.tool,
                "status": step.status.value if hasattr(step.status, "value") else str(step.status),
                "duration_ms": step.execution_time_ms,
                "error": step.error,
                "output_preview": str(step.result)[:200] if step.result is not None else None,
                "input_resolution": step.metadata.get("input_resolution", []),
                "resolved_inputs": step.metadata.get("resolved_inputs", {}),
                "code_generated": (
                    step.result.get("code_generated")
                    if isinstance(step.result, dict) else None
                ),
            }
            for i, step in enumerate(plan.steps)
        ]

        return {
            "success": result.success,
            "output": result.output,
            "error": result.error,
            "query": query,
            "persona": plan.metadata.get("persona"),
            "intent": plan.intent.value,
            "intent_method": routing.get("method", ""),
            "plan_id": plan.plan_id,
            "steps_completed": result.steps_completed,
            "total_steps": result.total_steps,
            "plan_type": plan_type,
            "confidence": confidence,
            "steps": steps,
        }
        
    except ImportError as e:
        print(f"Orchestration not available: {e}")
        return {"success": False, "error": "Orchestration not available", "output": None}
    except Exception as e:
        print(f"Cascade execution failed: {e}")
        return {"success": False, "error": str(e), "output": None}


# ============================================================================
# Learning System Integration + Code Generation
# ============================================================================
# The generate → sandbox-execute → self-correct loop and its RAG helpers live
# in orchestration.analysis_codegen (no UI deps) so the tool registry can use
# them; re-exported here for backward compatibility with existing importers.

from orchestration.analysis_codegen import (  # noqa: F401
    execute_analysis_with_retry,
    generate_analysis_code,
    get_rag_context,
    get_style_rules,
    safe_execute,
)


def generate_informational_response(query: str, context: str = "") -> str:
    """Generate a purely natural language response using available context."""
    from llm_manager.llm_interface import get_llm_chat, is_llm_available
    
    if not is_llm_available():
        return ""

    system_prompt = f"""You are a helpful data analyst. Answer the user's question based on the dataset context provided.
    
CONTEXT:
{context}

Answer in a clear, helpful, and professional manner. Do not generate code."""
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]
    
    return get_llm_chat(messages, max_tokens=4096)


def generate_natural_answer(query: str, result: Any) -> str:
    """Generate a natural language explanation of the result."""
    prompt = f"""Based on this data analysis result, provide a brief natural language answer.

QUESTION: {query}
RESULT: {result}

CRITICAL FORMATTING RULES:
1. Always include a space between words and numbers/symbols (e.g., "sales of $6.09M").
2. DO NOT squish numbers and text together like "6.09Mandahealthyprofit".
3. Use standard markdown bolding/italics sparingly, do not use LaTeX or math formatting ($$).

Answer in 1-2 clear sentences:"""
    
    return get_llm_response(prompt, max_tokens=200)


# ============================================================================
# Chat Message Components
# ============================================================================

def render_message(role: str, content: str, data: Any = None):
    """Render a chat message."""
    with st.chat_message(role):
        st.markdown(content)
        if data is not None:
            if isinstance(data, pd.DataFrame):
                st.dataframe(data, width="stretch")
            elif hasattr(data, 'show'):  # Plotly figure
                st.plotly_chart(data, width="stretch")
            elif isinstance(data, (dict, list)):
                st.json(data)
            else:
                st.write(data)


def get_data_summary(df: pd.DataFrame) -> str:
    """Get a natural language summary of the DataFrame."""
    rows, cols = df.shape
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    date_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    
    summary = f"Your dataset has **{rows:,} rows** and **{cols} columns**.\n\n"
    
    if num_cols:
        summary += f"📊 **Numeric columns** ({len(num_cols)}): {', '.join(num_cols[:5])}"
        if len(num_cols) > 5:
            summary += f" +{len(num_cols)-5} more"
        summary += "\n\n"
    
    if cat_cols:
        summary += f"🏷️ **Categorical columns** ({len(cat_cols)}): {', '.join(cat_cols[:5])}"
        if len(cat_cols) > 5:
            summary += f" +{len(cat_cols)-5} more"
        summary += "\n\n"
    
    if date_cols:
        summary += f"📅 **Date columns** ({len(date_cols)}): {', '.join(date_cols)}\n\n"
    
    # Sample questions
    summary += "**Try asking:**\n"
    if num_cols:
        summary += f"- What's the average {num_cols[0]}?\n"
    if num_cols and cat_cols:
        summary += f"- Show me {num_cols[0]} by {cat_cols[0]}\n"
    if len(num_cols) >= 2:
        summary += f"- Is there a correlation between {num_cols[0]} and {num_cols[1]}?\n"
    
    return summary


# ============================================================================
# Main Chat Interface
# ============================================================================
# Logic module - no main execution block needed
