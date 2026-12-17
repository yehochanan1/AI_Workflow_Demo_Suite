"""Build a local embedding index from the knowledge-base text files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
INDEX_PATH = BASE_DIR / "embeddings" / "index.json"
MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_WORDS = 400


class MissingDependencyError(RuntimeError):
    """sentence-transformers is not installed."""


def load_embedding_model(model_name: str = MODEL_NAME):
    """Load the local embedding model. The import is deferred on purpose."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise MissingDependencyError(
            "sentence-transformers is not installed. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc
    return SentenceTransformer(model_name)


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_WORDS):
    """Yield whitespace-normalized chunks of at most `chunk_size` words."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    words = text.split()
    for start in range(0, len(words), chunk_size):
        chunk = " ".join(words[start : start + chunk_size]).strip()
        if chunk:
            yield chunk


def _as_vector(embedding) -> list[float]:
    if hasattr(embedding, "tolist"):
        embedding = embedding.tolist()
    try:
        vector = [float(value) for value in embedding]
    except (TypeError, ValueError) as exc:
        raise ValueError("Embedding model returned a non-numeric vector.") from exc
    if not vector:
        raise ValueError("Embedding model returned an empty vector.")
    return vector


def build_index(
    input_dir: Path = INPUT_DIR,
    output_path: Path = INDEX_PATH,
    model=None,
    chunk_size: int = DEFAULT_CHUNK_WORDS,
) -> list[dict]:
    """Embed every `.txt` file in `input_dir` and write `output_path`.

    Files are read in name order so a rebuild is reproducible. `model` must
    provide `encode(text)`; when it is omitted the MiniLM model is loaded.
    """
    input_dir = Path(input_dir)
    output_path = Path(output_path)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    files = sorted(path for path in input_dir.glob("*.txt") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No .txt files found in {input_dir}")

    if model is None:
        model = load_embedding_model()

    index = []
    for file in files:
        try:
            text = file.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{file.name} is not valid UTF-8.") from exc
        for chunk in chunk_text(text, chunk_size):
            index.append(
                {
                    "source": file.name,
                    "text": chunk,
                    "embedding": _as_vector(model.encode(chunk)),
                }
            )

    if not index:
        raise ValueError(f"No text to index in {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return index


def main(input_dir: Path = INPUT_DIR, output_path: Path = INDEX_PATH, model=None) -> int:
    try:
        index = build_index(input_dir, output_path, model=model)
    except (OSError, ValueError, MissingDependencyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Indexed {len(index)} chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
