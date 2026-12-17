import json

import numpy as np
import pytest

import build_index
from build_index import MissingDependencyError, build_index as build, chunk_text


def test_chunk_text_windows_words():
    words = [f"w{i}" for i in range(401)]
    chunks = list(chunk_text(" ".join(words), chunk_size=400))
    assert len(chunks) == 2
    assert chunks[0].split() == words[:400]
    assert chunks[1] == "w400"
    assert list(chunk_text("   \n", chunk_size=400)) == []
    with pytest.raises(ValueError, match="positive"):
        list(chunk_text("hello", chunk_size=0))


def test_build_index_orders_files_and_skips_blank_and_nontxt(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "b.txt").write_text("beta file\n", encoding="utf-8")
    (docs / "a.txt").write_text("alpha file\n", encoding="utf-8")
    (docs / "blank.txt").write_text(" \n\n", encoding="utf-8")
    (docs / "notes.md").write_text("ignore me\n", encoding="utf-8")

    class Model:
        def encode(self, text):
            return np.array([float(len(text.split())), 1.0], dtype=np.float32)

    destination = tmp_path / "out" / "index.json"
    index = build(docs, destination, model=Model(), chunk_size=400)
    assert [item["source"] for item in index] == ["a.txt", "b.txt"]
    assert index[0]["text"] == "alpha file"
    assert index[0]["embedding"] == pytest.approx([2.0, 1.0])

    reloaded = json.loads(destination.read_text(encoding="utf-8"))
    assert reloaded[1]["source"] == "b.txt"
    assert reloaded[1]["embedding"] == pytest.approx([2.0, 1.0])


def test_build_index_errors(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="Input directory"):
        build(missing, tmp_path / "index.json", model=object())

    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "notes.md").write_text("no txt", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="No .txt"):
        build(empty, tmp_path / "index.json", model=object())

    blank = tmp_path / "blank"
    blank.mkdir()
    (blank / "empty.txt").write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No text"):
        build(blank, tmp_path / "index.json", model=object())

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "latin1.txt").write_bytes("caf\xe9".encode("latin-1"))
    with pytest.raises(ValueError, match="UTF-8"):
        build(bad, tmp_path / "index.json", model=object())


def test_main_prints_count_and_reports_errors(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "one.txt").write_text("only chunk", encoding="utf-8")
    destination = tmp_path / "index.json"

    class Model:
        def encode(self, text):
            return [1.0, 0.0]

    code = build_index.main(docs, destination, model=Model())
    assert code == 0
    assert "Indexed 1 chunks." in capsys.readouterr().out
    assert json.loads(destination.read_text(encoding="utf-8"))[0]["text"] == "only chunk"

    code = build_index.main(tmp_path / "nope", destination, model=Model())
    assert code == 1
    assert "Input directory" in capsys.readouterr().err


def test_missing_sentence_transformers(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "sentence_transformers":
            raise ImportError("blocked for test")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(MissingDependencyError, match="sentence-transformers"):
        build_index.load_embedding_model()
