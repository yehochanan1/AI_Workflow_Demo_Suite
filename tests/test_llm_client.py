import json

import pytest
import requests

import llm_client
from llm_client import LLMError, chat_completion
from helpers import make_response


def _patch_post(monkeypatch, responder):
    calls = []

    def fake_post(url, json, timeout):
        calls.append({"url": url, "json": json, "timeout": timeout})
        return responder(url, json, timeout)

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    return calls


def test_success_strips_text_and_omits_empty_max_tokens(monkeypatch):
    def responder(url, payload, timeout):
        assert "max_tokens" not in payload
        body = {"choices": [{"message": {"content": "  hello \n"}}]}
        return make_response(200, json.dumps(body), url=url)

    calls = _patch_post(monkeypatch, responder)
    text = chat_completion(
        [{"role": "user", "content": "hi"}],
        temperature=0.2,
        api_url="http://localhost:9/v1/chat/completions",
        model="demo-model",
        timeout=3,
    )
    assert text == "hello"
    assert calls[0]["url"] == "http://localhost:9/v1/chat/completions"
    assert calls[0]["timeout"] == 3
    assert calls[0]["json"]["model"] == "demo-model"
    assert calls[0]["json"]["temperature"] == 0.2
    assert calls[0]["json"]["messages"][0]["content"] == "hi"


def test_includes_max_tokens_when_set(monkeypatch):
    def responder(url, payload, timeout):
        return make_response(200, json.dumps({"choices": [{"message": {"content": "ok"}}]}))

    calls = _patch_post(monkeypatch, responder)
    assert chat_completion([{"role": "user", "content": "hi"}], max_tokens=80) == "ok"
    assert calls[0]["json"]["max_tokens"] == 80


def test_env_overrides_url_model_and_timeout(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "https://example.test/v1/chat/completions")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    monkeypatch.setenv("LLM_TIMEOUT", "4.5")

    def responder(url, payload, timeout):
        return make_response(200, json.dumps({"choices": [{"message": {"content": "ok"}}]}), url=url)

    calls = _patch_post(monkeypatch, responder)
    chat_completion([{"role": "user", "content": "hi"}])
    assert calls[0]["url"] == "https://example.test/v1/chat/completions"
    assert calls[0]["json"]["model"] == "env-model"
    assert calls[0]["timeout"] == 4.5


def test_explicit_arguments_win_over_env(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "https://example.test/v1/chat/completions")
    monkeypatch.setenv("LLM_MODEL", "env-model")

    def responder(url, payload, timeout):
        return make_response(200, json.dumps({"choices": [{"message": {"content": "ok"}}]}))

    calls = _patch_post(monkeypatch, responder)
    chat_completion(
        [{"role": "user", "content": "hi"}],
        api_url="http://127.0.0.1:1234/v1/chat/completions",
        model="cli-model",
    )
    assert calls[0]["url"] == "http://127.0.0.1:1234/v1/chat/completions"
    assert calls[0]["json"]["model"] == "cli-model"


def test_default_timeout_and_endpoint(monkeypatch):
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)
    monkeypatch.delenv("LLM_API_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    def responder(url, payload, timeout):
        return make_response(200, json.dumps({"choices": [{"message": {"content": "ok"}}]}))

    calls = _patch_post(monkeypatch, responder)
    chat_completion([{"role": "user", "content": "hi"}])
    assert calls[0]["timeout"] == llm_client.DEFAULT_TIMEOUT
    assert calls[0]["url"] == llm_client.DEFAULT_API_URL
    assert calls[0]["json"]["model"] == llm_client.DEFAULT_MODEL
    assert calls[0]["url"].endswith("/v1/chat/completions")


@pytest.mark.parametrize(
    ("exc", "match"),
    [
        (requests.Timeout("slow"), "Timed out"),
        (requests.ConnectionError("down"), "Could not reach"),
    ],
)
def test_network_errors(monkeypatch, exc, match):
    def responder(url, payload, timeout):
        raise exc

    _patch_post(monkeypatch, responder)
    with pytest.raises(LLMError, match=match):
        chat_completion([{"role": "user", "content": "hi"}], api_url="http://127.0.0.1:9/v1/chat/completions")


def test_http_error_includes_status_and_body(monkeypatch):
    def responder(url, payload, timeout):
        return make_response(503, "overloaded", url=url)

    _patch_post(monkeypatch, responder)
    with pytest.raises(LLMError, match="HTTP 503") as raised:
        chat_completion([{"role": "user", "content": "hi"}])
    assert "overloaded" in str(raised.value)


def test_non_json_body(monkeypatch):
    def responder(url, payload, timeout):
        return make_response(200, "not-json")

    _patch_post(monkeypatch, responder)
    with pytest.raises(LLMError, match="non-JSON"):
        chat_completion([{"role": "user", "content": "hi"}])


def test_missing_message(monkeypatch):
    def responder(url, payload, timeout):
        return make_response(200, json.dumps({"choices": []}))

    _patch_post(monkeypatch, responder)
    with pytest.raises(LLMError, match="did not include a message"):
        chat_completion([{"role": "user", "content": "hi"}])


def test_empty_completion(monkeypatch):
    def responder(url, payload, timeout):
        return make_response(200, json.dumps({"choices": [{"message": {"content": "  "}}]}))

    _patch_post(monkeypatch, responder)
    with pytest.raises(LLMError, match="empty completion"):
        chat_completion([{"role": "user", "content": "hi"}])


def test_rejects_bad_configuration():
    with pytest.raises(ValueError, match="messages"):
        chat_completion([])
    with pytest.raises(LLMError, match="http"):
        chat_completion([{"role": "user", "content": "hi"}], api_url="ftp://files.example/model")
    with pytest.raises(LLMError, match="positive"):
        chat_completion([{"role": "user", "content": "hi"}], timeout=0)


def test_rejects_non_numeric_timeout(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT", "soon")
    with pytest.raises(LLMError, match="LLM_TIMEOUT"):
        chat_completion([{"role": "user", "content": "hi"}])
