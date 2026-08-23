"""
LLM Manager - Unified interface for managing LLM providers.

Supports:
- Local models (GGUF format via llama-cpp-python)
- Cloud APIs (OpenAI, Anthropic, etc.)
- Model discovery and download
"""
from llm_manager.providers.base import LLMProvider
from llm_manager.registry import (
    ModelRegistry,
    get_active_model,
    get_available_models,
    set_active_model,
)
from llm_manager.scanner import scan_for_local_models

__all__ = [
    "LLMProvider",
    "ModelRegistry",
    "get_active_model",
    "get_available_models",
    "scan_for_local_models",
    "set_active_model",
]
