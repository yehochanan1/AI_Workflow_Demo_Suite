import json

import pytest

import summarize
from helpers import REPO_ROOT, make_response
from summarize import resolve_input_file, summarize_text


def _ok_response(content, url):
    body = {"choices": [{"message": {"content": content}}]}
    return make_response(200, json.dumps(body), url=url)


def test_summarize_text_uses_chat_completions(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT", "5")
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return _ok_response("Decisions:\n- delay the release\n", url)

    monkeypatch.setattr("llm_client.requests.post", fake_post)
    result = summarize_text("prod was down")
    assert result == "Decisions:\n- delay the release"
    assert captured["url"] == "http://127.0.0.1:1234/v1/chat/completions"
    assert captured["timeout"] == 5
    assert "prompt" not in captured["json"]
    payload = captured["json"]
    assert payload["model"] == "openai-oss-20b"
    assert payload["temperature"] == 0.2
    assert payload["max_tokens"] == 800
    assert payload["messages"][0]["role"] == "system"
    assert "Action Items:" in payload["messages"][0]["content"]
    assert payload["messages"][1] == {"role": "user", "content": "prod was down"}


def test_summarize_text_rejects_blank_input(monkeypatch):
    def fake_post(*args, **kwargs):
        raise AssertionError("blank input should not call the LLM")

    monkeypatch.setattr("llm_client.requests.post", fake_post)
    with pytest.raises(ValueError, match="empty"):
        summarize_text("  \n")


def test_resolve_input_file_stays_in_the_input_directory():
    root = REPO_ROOT / "text_summarizer" / "input"
    resolved = resolve_input_file(root, "Slack_example.txt")
    assert resolved == (root / "Slack_example.txt").resolve()
    with pytest.raises(ValueError, match="inside the input directory"):
        resolve_input_file(root, "../../requirements.txt")
    with pytest.raises(ValueError, match="empty"):
        resolve_input_file(root, "  ")


def test_main_writes_summary_independent_of_cwd(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)

    def fake_post(url, json, timeout):
        assert json["messages"][1]["content"].startswith("# Slack Channel")
        return _ok_response("Decisions:\n- delay release", url)

    monkeypatch.setattr("llm_client.requests.post", fake_post)
    code = summarize.main(["Slack_example.txt"], output_dir=tmp_path)
    assert code == 0
    written = (tmp_path / "Slack_example_summary.txt").read_text(encoding="utf-8")
    assert written == "Decisions:\n- delay release\n"
    assert "Slack_example_summary.txt" in capsys.readouterr().out


def test_main_usage_missing_file_and_path_escape(monkeypatch, tmp_path, capsys):
    def fake_post(*args, **kwargs):
        raise AssertionError("LLM should not be called")

    monkeypatch.setattr("llm_client.requests.post", fake_post)
    assert summarize.main([], output_dir=tmp_path) == 1
    assert "Usage:" in capsys.readouterr().err

    code = summarize.main(["missing.txt"], input_dir=tmp_path, output_dir=tmp_path)
    assert code == 1
    assert "does not exist" in capsys.readouterr().err

    code = summarize.main(
        ["../../requirements.txt"],
        input_dir=REPO_ROOT / "text_summarizer" / "input",
        output_dir=tmp_path,
    )
    assert code == 1
    assert "inside the input directory" in capsys.readouterr().err
    assert list(tmp_path.glob("*_summary.txt")) == []


def test_main_reports_empty_and_non_utf8_files(monkeypatch, tmp_path, capsys):
    def fake_post(*args, **kwargs):
        raise AssertionError("LLM should not be called")

    monkeypatch.setattr("llm_client.requests.post", fake_post)
    (tmp_path / "empty.txt").write_text(" \n", encoding="utf-8")
    (tmp_path / "latin1.txt").write_bytes("caf\xe9".encode("latin-1"))

    assert summarize.main(["empty.txt"], input_dir=tmp_path, output_dir=tmp_path) == 1
    assert "empty" in capsys.readouterr().err
    assert summarize.main(["latin1.txt"], input_dir=tmp_path, output_dir=tmp_path) == 1
    assert "UTF-8" in capsys.readouterr().err


def test_main_reports_llm_failure_without_writing_output(monkeypatch, tmp_path, capsys):
    def fake_post(*args, **kwargs):
        raise __import__("requests").ConnectionError("down")

    monkeypatch.setattr("llm_client.requests.post", fake_post)
    code = summarize.main(["Slack_example.txt"], output_dir=tmp_path)
    assert code == 1
    assert "Could not reach" in capsys.readouterr().err
    assert not (tmp_path / "Slack_example_summary.txt").exists()
