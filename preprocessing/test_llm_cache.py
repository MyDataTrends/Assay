import threading
import time
from unittest.mock import patch

import pytest

from config import LLM_MAX_CONCURRENCY
from preprocessing import llm_preprocessor
from preprocessing.llm_preprocessor import llm_completion


@pytest.fixture(autouse=True)
def clear_cache():
    """Each test starts with an empty completion cache."""
    with llm_preprocessor._CACHE_LOCK:
        llm_preprocessor._CACHE.clear()
    yield
    with llm_preprocessor._CACHE_LOCK:
        llm_preprocessor._CACHE.clear()


class DummyLLM:
    def __init__(self):
        self.calls = 0

    def __call__(self, prompt, max_tokens=None, **kwargs):
        self.calls += 1
        return f"{prompt}-{max_tokens}"


def test_llm_completion_caches_within_ttl():
    dummy = DummyLLM()
    # load_local_llm was removed when this module was unified with
    # llm_manager; get_llm_completion is the current seam.
    with patch("preprocessing.llm_preprocessor.get_llm_completion", dummy):
        first = llm_completion("hello", max_tokens=10)
        second = llm_completion("hello", max_tokens=10)
    assert first == second
    assert dummy.calls == 1


def test_llm_completion_refetches_after_ttl(monkeypatch):
    dummy = DummyLLM()
    monkeypatch.setattr(llm_preprocessor, "LLM_CACHE_TTL", 0)
    with patch("preprocessing.llm_preprocessor.get_llm_completion", dummy):
        llm_completion("hello", max_tokens=10)
        llm_completion("hello", max_tokens=10)
    assert dummy.calls == 2


def test_llm_completion_does_not_cache_failures():
    calls = {"n": 0}

    def boom(prompt, max_tokens=None, **kwargs):
        calls["n"] += 1
        raise RuntimeError("provider down")

    with patch("preprocessing.llm_preprocessor.get_llm_completion", boom):
        first = llm_completion("hello", max_tokens=10)
        second = llm_completion("hello", max_tokens=10)
    assert "LLM error" in first and "LLM error" in second
    assert calls["n"] == 2


class SlowLLM:
    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self.lock = threading.Lock()

    def __call__(self, prompt, max_tokens=None, **kwargs):
        with self.lock:
            self.active += 1
            self.calls += 1
            if self.active > self.max_active:
                self.max_active = self.active
        time.sleep(0.1)
        with self.lock:
            self.active -= 1
        return prompt


def test_llm_completion_concurrency_cap():
    dummy = SlowLLM()
    with patch("preprocessing.llm_preprocessor.get_llm_completion", dummy):
        def call(p):
            llm_completion(p, max_tokens=5)
        threads = [threading.Thread(target=call, args=(f"p{i}",)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert dummy.calls == 3
    assert dummy.max_active <= LLM_MAX_CONCURRENCY
