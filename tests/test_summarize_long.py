import json
import re

import pytest

import summarize_long
from helpers import REPO_ROOT, make_response
from summarize_long import chunk_text, summarize_document


def test_chunk_text_prefers_paragraphs_and_words():
    assert chunk_text("alpha beta\n\ngamma delta", 1000) == ["alpha beta\n\ngamma delta"]
    assert chunk_text("alpha beta\n\ngamma delta", 12) == ["alpha beta", "gamma delta"]
    assert chunk_text("one two three four", 10) == ["one two", "three four"]
    assert chunk_text("abcdefghij", 4) == ["abcd", "efgh", "ij"]
    assert chunk_text("a\r\n\r\nb", 100) == ["a\n\nb"]
    assert chunk_text(" \n\n ", 100) == []
    with pytest.raises(ValueError, match="positive"):
        chunk_text("hello", 0)


def test_blog_chunks_preserve_words_and_breaks():
    blog = (REPO_ROOT / "text_summarizer" / "input" / "Chainlink_blog.txt").read_text(encoding="utf-8")
    chunks = chunk_text(blog, 2000)
    paragraphs = [part for part in re.split(r"\n\s*\n", blog.strip()) if part.strip()]
    assert 1 < len(chunks) < len(paragraphs)
    assert all(len(chunk) <= 2000 for chunk in chunks)
    assert any("\n" in chunk for chunk in chunks)
    assert re.findall(r"\S+", "\n".join(chunks)) == re.findall(r"\S+", blog)


def _install_canned_model(monkeypatch):
    calls = []

    def fake_post(url, timeout, **kwargs):
        payload = kwargs["json"]
        calls.append(payload)
        content = f"sum {len(calls)}"
        body = json.dumps({"choices": [{"message": {"content": content}}]})
        return make_response(200, body, url=url)

    monkeypatch.setattr("llm_client.requests.post", fake_post)
    return calls


def test_single_chunk_is_summarized_once(monkeypatch):
    calls = _install_canned_model(monkeypatch)
    assert summarize_document("short note", chunk_size=1000) == "sum 1"
    assert len(calls) == 1
    assert calls[0]["messages"][1]["content"] == "short note"
    assert calls[0]["max_tokens"] == 800
    assert "Decisions:" in calls[0]["messages"][0]["content"]


def test_multiple_chunks_are_merged(monkeypatch):
    calls = _install_canned_model(monkeypatch)
    result = summarize_document("para one here\n\npara two here", chunk_size=14)
    assert result == "sum 3"
    assert [call["messages"][1]["content"] for call in calls[:2]] == [
        "para one here",
        "para two here",
    ]
    assert calls[0]["max_tokens"] == 800
    assert calls[1]["max_tokens"] == 800
    assert "max_tokens" not in calls[2]
    assert "sum 1" in calls[2]["messages"][1]["content"]
    assert "sum 2" in calls[2]["messages"][1]["content"]


def test_empty_document_does_not_call_the_model(monkeypatch):
    def fake_post(*args, **kwargs):
        raise AssertionError("empty input should not call the LLM")

    monkeypatch.setattr("llm_client.requests.post", fake_post)
    with pytest.raises(ValueError, match="empty"):
        summarize_document(" \n\n ")


def test_main_writes_long_summary(monkeypatch, tmp_path):
    calls = _install_canned_model(monkeypatch)
    source = tmp_path / "notes.txt"
    source.write_text("para one here\n\npara two here\n", encoding="utf-8")
    code = summarize_long.main(["notes.txt"], input_dir=tmp_path, output_dir=tmp_path)
    assert code == 0
    assert len(calls) == 1
    written = (tmp_path / "notes_summary.txt").read_text(encoding="utf-8")
    assert written == "sum 1\n"


def test_main_usage_and_missing_file(capsys, tmp_path):
    assert summarize_long.main([], output_dir=tmp_path) == 1
    assert "Usage:" in capsys.readouterr().err
    assert summarize_long.main(["missing.txt"], input_dir=tmp_path, output_dir=tmp_path) == 1
