"""Answer a question from the local knowledge-base index."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_index import INDEX_PATH, MissingDependencyError, load_embedding_model
from llm_client import LLMError, chat_completion

TOP_K = 4

SYSTEM_PROMPT = """You are a knowledge bot.

Rules:
- Answer ONLY using the provided context.
- If the answer is not explicitly present, say "The information is not available in the knowledge base."
- Do not speculate or infer beyond the text.
"""


def cosine_similarity(left, right) -> float:
    """Cosine similarity of two vectors. Zero vectors score 0 instead of NaN."""
    a = np.asarray(left, dtype=float).reshape(-1)
    b = np.asarray(right, dtype=float).reshape(-1)
    if a.size == 0 or a.shape != b.shape:
        raise ValueError("Embeddings must be non-empty vectors of the same length.")
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(a, b) / denominator)


def load_index(path: Path = INDEX_PATH) -> list[dict]:
    """Load the JSON index written by build_index.py."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No index at {path}. Build one with: python build_index.py")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Index at {path} is not valid JSON.") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Index at {path} is not valid UTF-8.") from exc

    if not isinstance(data, list) or not data:
        raise ValueError(f"Index at {path} has no passages.")

    required = {"source", "text", "embedding"}
    for position, item in enumerate(data):
        if not isinstance(item, dict) or not required <= item.keys():
            raise ValueError(f"Index entry {position} is missing source, text, or embedding.")
        if not isinstance(item["text"], str) or not item["text"].strip():
            raise ValueError(f"Index entry {position} has empty text.")
        if not isinstance(item["embedding"], list) or not item["embedding"]:
            raise ValueError(f"Index entry {position} has an empty embedding.")
    return data


def rank_passages(query_embedding, index: list[dict], top_k: int = TOP_K) -> list[tuple[float, dict]]:
    """Return the `top_k` passages closest to the query embedding."""
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    scored = []
    for item in index:
        score = cosine_similarity(query_embedding, item["embedding"])
        scored.append((score, item))
    scored.sort(key=lambda pair: (-pair[0], pair[1].get("source", ""), pair[1].get("text", "")))
    return scored[:top_k]


def build_user_message(query: str, passages: list[tuple[float, dict]]) -> str:
    context = "\n\n".join(item["text"] for _, item in passages)
    return f"Context:\n{context}\n\nQuestion:\n{query}"


def answer_question(query: str, index: list[dict], embed, complete, top_k: int = TOP_K) -> str:
    """Embed `query`, retrieve the closest passages, and ask the chat model."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Question is empty.")
    if not index:
        raise ValueError("Index has no passages.")

    query = query.strip()
    passages = rank_passages(embed(query), index, top_k=top_k)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(query, passages)},
    ]
    return complete(messages, temperature=0.0)


def main(argv: list[str] | None = None, index_path: Path | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    path = INDEX_PATH if index_path is None else Path(index_path)

    if args in (["-h"], ["--help"]):
        print("Usage: python query_bot.py [question]")
        return 0

    if args:
        query = " ".join(args)
    else:
        try:
            query = input("Ask a question: ")
        except EOFError:
            print("No question provided.", file=sys.stderr)
            return 1

    if not query.strip():
        print("Error: question is empty.", file=sys.stderr)
        return 1

    try:
        index = load_index(path)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        model = load_embedding_model()
        answer = answer_question(query, index, model.encode, chat_completion)
    except (LLMError, ValueError, MissingDependencyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"\nAnswer:\n{answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
