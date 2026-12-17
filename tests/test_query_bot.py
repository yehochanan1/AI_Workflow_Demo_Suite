import json
import warnings

import pytest

import query_bot
from build_index import INDEX_PATH, build_index
from helpers import REPO_ROOT
from query_bot import (
    SYSTEM_PROMPT,
    answer_question,
    cosine_similarity,
    load_index,
    rank_passages,
)


def test_cosine_similarity_edges():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert cosine_similarity([0, 0], [1, 0]) == 0.0
        assert cosine_similarity([0, 0], [0, 0]) == 0.0
    with pytest.raises(ValueError, match="same length"):
        cosine_similarity([1, 0], [1, 0, 0])
    with pytest.raises(ValueError, match="non-empty"):
        cosine_similarity([], [])


def test_rank_and_answer_use_only_the_closest_passages():
    index = [
        {"source": "far.txt", "text": "far passage", "embedding": [0.0, 1.0]},
        {"source": "near.txt", "text": "Work began on December 21, 2025.", "embedding": [1.0, 0.0]},
    ]
    ranked = rank_passages([1.0, 0.0], index, top_k=1)
    assert [item["source"] for _, item in ranked] == ["near.txt"]

    seen = {}

    def complete(messages, temperature=0.0, **kwargs):
        seen["messages"] = messages
        seen["temperature"] = temperature
        return "Work began on December 21, 2025."

    answer = answer_question("When did work begin?", index, lambda query: [1.0, 0.0], complete, top_k=1)
    assert answer == "Work began on December 21, 2025."
    assert seen["temperature"] == 0.0
    user = seen["messages"][1]["content"]
    assert "December 21, 2025" in user
    assert "far passage" not in user
    assert "Question:\nWhen did work begin?" in user
    assert "not available in the knowledge base" in SYSTEM_PROMPT
    assert SYSTEM_PROMPT == seen["messages"][0]["content"]


def test_answer_rejects_empty_question_and_bad_top_k():
    index = [{"source": "a.txt", "text": "alpha", "embedding": [1.0, 0.0]}]
    with pytest.raises(ValueError, match="empty"):
        answer_question("  ", index, lambda query: [1.0], lambda *args, **kwargs: "x")
    with pytest.raises(ValueError, match="top_k"):
        rank_passages([1.0, 0.0], index, top_k=0)


def test_load_index_validation(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError, match="build_index.py"):
        load_index(missing)

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_index(broken)

    empty = tmp_path / "empty.json"
    empty.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no passages"):
        load_index(empty)

    bad_entry = tmp_path / "bad.json"
    bad_entry.write_text(json.dumps([{"source": "a.txt", "text": " ", "embedding": [1]}]), encoding="utf-8")
    with pytest.raises(ValueError, match="empty text"):
        load_index(bad_entry)


def test_shipped_index_matches_the_knowledge_base():
    index = load_index(INDEX_PATH)
    assert {item["source"] for item in index} == {
        "ownership.txt",
        "decisions_log.txt",
        "known_issues.txt",
        "project_overview.txt",
    }
    blob = "\n".join(item["text"] for item in index)
    assert "December 21, 2025" in blob
    assert "John Brown" in blob
    for item in index:
        assert len(item["embedding"]) == 384
        assert cosine_similarity(item["embedding"], item["embedding"]) == pytest.approx(1.0, abs=1e-6)
    cross = cosine_similarity(index[0]["embedding"], index[1]["embedding"])
    assert -1.0 <= cross <= 1.0
    assert INDEX_PATH == REPO_ROOT / "knowledge_bot" / "embeddings" / "index.json"


def test_built_index_can_answer_without_a_model_server(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "decisions.txt").write_text("Work officially began on December 21, 2025.\n", encoding="utf-8")
    (docs / "other.txt").write_text("The owner likes long walks.\n", encoding="utf-8")

    class Model:
        def encode(self, text):
            if "December" in text:
                return [1.0, 0.0, 0.0]
            return [0.0, 1.0, 0.0]

    index_path = tmp_path / "index.json"
    build_index(docs, index_path, model=Model())
    index = load_index(index_path)

    def complete(messages, temperature=0.0, **kwargs):
        context = messages[1]["content"]
        assert "December 21, 2025" in context
        assert "long walks" not in context
        assert temperature == 0.0
        return "December 21, 2025."

    answer = answer_question(
        "When did work begin?",
        index,
        lambda query: [1.0, 0.0, 0.0],
        complete,
        top_k=1,
    )
    assert answer == "December 21, 2025."


class _FakeEmbedder:
    def encode(self, text):
        return [1.0, 0.0]


def test_main_answers_joined_arguments(monkeypatch, tmp_path, capsys):
    index_path = tmp_path / "index.json"
    index_path.write_text(
        json.dumps([{"source": "a.txt", "text": "Alpha fact.", "embedding": [1.0, 0.0]}]),
        encoding="utf-8",
    )
    seen = {}

    def complete(messages, temperature=0.0, **kwargs):
        seen["question"] = messages[1]["content"]
        return "Alpha fact."

    monkeypatch.setattr(query_bot, "load_embedding_model", lambda: _FakeEmbedder())
    monkeypatch.setattr(query_bot, "chat_completion", complete)
    code = query_bot.main(["What", "is", "alpha?"], index_path=index_path)
    assert code == 0
    assert "Question:\nWhat is alpha?" in seen["question"]
    assert "Alpha fact." in capsys.readouterr().out


def test_main_help_eof_and_missing_index(monkeypatch, tmp_path, capsys):
    assert query_bot.main(["--help"], index_path=tmp_path / "missing.json") == 0
    assert "Usage:" in capsys.readouterr().out

    def raise_eof(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    assert query_bot.main([], index_path=tmp_path / "missing.json") == 1
    assert "No question" in capsys.readouterr().err

    monkeypatch.setattr("builtins.input", lambda prompt: "   ")
    assert query_bot.main([], index_path=tmp_path / "missing.json") == 1
    assert "empty" in capsys.readouterr().err

    monkeypatch.setattr("builtins.input", lambda prompt: "A real question?")
    assert query_bot.main([], index_path=tmp_path / "missing.json") == 1
    assert "build_index.py" in capsys.readouterr().err


def test_main_reports_missing_embedding_library(monkeypatch, tmp_path, capsys):
    index_path = tmp_path / "index.json"
    index_path.write_text(
        json.dumps([{"source": "a.txt", "text": "Alpha fact.", "embedding": [1.0]}]),
        encoding="utf-8",
    )

    def missing():
        raise query_bot.MissingDependencyError("sentence-transformers is not installed.")

    monkeypatch.setattr(query_bot, "load_embedding_model", missing)
    code = query_bot.main(["What is alpha?"], index_path=index_path)
    assert code == 1
    assert "sentence-transformers" in capsys.readouterr().err
