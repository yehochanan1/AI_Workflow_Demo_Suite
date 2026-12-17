"""Small HTTP stubs shared by the offline tests."""

from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_response(status: int, body: str | bytes, url: str = "http://127.0.0.1:1234/v1/chat/completions"):
    response = requests.Response()
    response.status_code = status
    response._content = body if isinstance(body, bytes) else body.encode("utf-8")
    response.url = url
    response.encoding = "utf-8"
    return response
