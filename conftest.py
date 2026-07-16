"""
Repo-level pytest configuration.

Blocks paid LLM API calls (Anthropic/OpenAI) for every collected test,
including the inline test_*.py files outside tests/. Mirrors the stubbing
pattern in evals/runner.py::EvalRunner._patched_environment.

Under the guard, LLM-dependent code sees the documented "no LLM available"
contract (empty-string returns). Individual tests can still simulate LLM
output by patching llm_manager.llm_interface.get_llm_completion, exactly as
tests/test_marketing_agent.py and tests/test_true_llm_fallback.py do.

Set ASSAY_TEST_REAL_LLM=1 to disable the guard for a deliberate, paid
integration run.
"""
import os
import sys

import pytest


def _no_llm_completion(*_args, **_kwargs) -> str:
    # "No LLM available" contract: callers must handle "".
    return ""


def _no_llm_chat(messages, max_tokens=512, temperature=0.7, **kwargs):
    # Mirror get_llm_chat's no-provider fallback so tests that patch
    # get_llm_completion still drive chat-based code paths through it.
    import llm_manager.llm_interface as llm_interface

    prompt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
    prompt += "\nASSISTANT:"
    return llm_interface.get_llm_completion(prompt, max_tokens, temperature, **kwargs)


@pytest.fixture(autouse=True)
def _block_paid_llm_apis(monkeypatch):
    """Keep the suite off paid LLM APIs (see module docstring)."""
    if os.environ.get("ASSAY_TEST_REAL_LLM") == "1":
        yield
        return

    # Even a code path that slips past the stubs cannot authenticate.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    import llm_manager.llm_interface as llm_interface
    from llm_manager.providers.anthropic_provider import AnthropicProvider
    from llm_manager.providers.openai_provider import OpenAIProvider

    originals = {
        "get_llm_completion": llm_interface.get_llm_completion,
        "get_llm_chat": llm_interface.get_llm_chat,
    }
    stubs = {
        "get_llm_completion": _no_llm_completion,
        "get_llm_chat": _no_llm_chat,
    }

    for name, stub in stubs.items():
        monkeypatch.setattr(llm_interface, name, stub)

    # Cloud providers refuse to load, so code that reaches them through the
    # model registry (bypassing llm_interface) cannot open an API client.
    monkeypatch.setattr(AnthropicProvider, "load", lambda self: False)
    monkeypatch.setattr(OpenAIProvider, "load", lambda self: False)

    # Modules that did `from llm_manager.llm_interface import ...` at module
    # level hold their own reference to the originals; rebind those copies.
    for module in list(sys.modules.values()):
        module_dict = getattr(module, "__dict__", None)
        if not isinstance(module_dict, dict) or module is llm_interface:
            continue
        for name, original in originals.items():
            if module_dict.get(name) is original:
                monkeypatch.setattr(module, name, stubs[name])

    yield
