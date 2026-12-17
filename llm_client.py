"""OpenAI-compatible chat client used by the summarizer and knowledge bot.

One configuration applies to every demo that calls a model. Override the
defaults with environment variables when pointing at LM Studio, OpenAI, Azure,
or another compatible server:

    LLM_API_URL   chat completions URL
    LLM_MODEL     model name sent in the request body
    LLM_TIMEOUT   request timeout in seconds
"""

from __future__ import annotations

import os

import requests

DEFAULT_API_URL = "http://127.0.0.1:1234/v1/chat/completions"
DEFAULT_MODEL = "openai-oss-20b"
DEFAULT_TIMEOUT = 120.0


class LLMError(RuntimeError):
    """The language-model endpoint did not return a usable completion."""


def _setting(name: str, default: str, override: str | None) -> str:
    if override is not None and str(override).strip():
        return str(override).strip()
    value = os.environ.get(name, "").strip()
    return value or default


def _timeout(override: float | None) -> float:
    if override is not None:
        timeout = float(override)
    else:
        raw = os.environ.get("LLM_TIMEOUT", "").strip()
        if not raw:
            timeout = DEFAULT_TIMEOUT
        else:
            try:
                timeout = float(raw)
            except ValueError as exc:
                raise LLMError(f"LLM_TIMEOUT must be a number, got {raw!r}.") from exc
    if timeout <= 0:
        raise LLMError("LLM timeout must be positive.")
    return timeout


def chat_completion(
    messages: list[dict],
    *,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    timeout: float | None = None,
    api_url: str | None = None,
    model: str | None = None,
) -> str:
    """Send a chat completion request and return the assistant text.

    Raises LLMError when the server cannot be reached or the body is unusable.
    """
    if not messages:
        raise ValueError("messages must not be empty.")

    url = _setting("LLM_API_URL", DEFAULT_API_URL, api_url)
    if not url.startswith(("http://", "https://")):
        raise LLMError(f"LLM_API_URL must be an http(s) URL, got {url!r}.")
    model_name = _setting("LLM_MODEL", DEFAULT_MODEL, model)
    request_timeout = _timeout(timeout)

    payload: dict = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    try:
        response = requests.post(url, json=payload, timeout=request_timeout)
        response.raise_for_status()
    except requests.Timeout as exc:
        raise LLMError(f"Timed out waiting for the LLM API at {url}.") from exc
    except requests.ConnectionError as exc:
        raise LLMError(
            f"Could not reach the LLM API at {url}. "
            "Start the model server, or set LLM_API_URL."
        ) from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        detail = ""
        if exc.response is not None:
            detail = exc.response.text[:300].strip()
        message = f"LLM API returned HTTP {status}."
        if detail:
            message = f"{message} {detail}"
        raise LLMError(message) from exc
    except requests.RequestException as exc:
        raise LLMError(f"LLM request failed: {exc}") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise LLMError("LLM API returned a non-JSON response.") from exc

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("LLM API response did not include a message.") from exc

    if not isinstance(content, str) or not content.strip():
        raise LLMError("LLM API returned an empty completion.")
    return content.strip()
