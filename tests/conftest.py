import pytest


@pytest.fixture(autouse=True)
def fast_llm_timeout(monkeypatch):
    """Keep an unmocked LLM call from hanging if a test forgets to stub it."""
    monkeypatch.setenv("LLM_TIMEOUT", "1")
