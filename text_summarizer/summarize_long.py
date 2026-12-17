"""Summarize a long text file by chunking it, then merging the summaries."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import LLMError
from summarize import resolve_input_file, summarize_text

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

# Character budget for one model call. Paragraphs are kept intact when they fit.
CHUNK_SIZE = 2000


def _split_word(word: str, size: int) -> list[str]:
    return [word[i : i + size] for i in range(0, len(word), size)]


def _split_long_paragraph(para: str, size: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for word in para.split():
        if not current:
            if len(word) <= size:
                current = word
            else:
                chunks.extend(_split_word(word, size))
            continue
        candidate = f"{current} {word}"
        if len(candidate) <= size:
            current = candidate
            continue
        chunks.append(current)
        if len(word) <= size:
            current = word
        else:
            chunks.extend(_split_word(word, size))
            current = ""
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    """Split text into chunks of at most `size` characters.

    Breaks on paragraph boundaries first, then on words. Newlines inside a
    paragraph are preserved when that paragraph fits in a chunk.
    """
    if size <= 0:
        raise ValueError("chunk size must be positive")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", normalized) if part.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        pieces = [para] if len(para) <= size else _split_long_paragraph(para, size)
        for piece in pieces:
            if not current:
                current = piece
                continue
            candidate = f"{current}\n\n{piece}"
            if len(candidate) <= size:
                current = candidate
            else:
                chunks.append(current)
                current = piece
    if current:
        chunks.append(current)
    return chunks


def summarize_document(text: str, chunk_size: int = CHUNK_SIZE) -> str:
    """Summarize `text`, merging chunk summaries when there is more than one."""
    chunks = chunk_text(text, chunk_size)
    if not chunks:
        raise ValueError("Input text is empty.")

    partials = []
    total = len(chunks)
    for index, chunk in enumerate(chunks, start=1):
        print(f"Processing chunk {index}/{total}...")
        partials.append(summarize_text(chunk))
    if total == 1:
        return partials[0]

    print("Generating final combined summary...")
    return summarize_text("\n\n".join(partials), max_tokens=None)


def main(argv: list[str] | None = None, input_dir: Path | None = None, output_dir: Path | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    source_dir = INPUT_DIR if input_dir is None else Path(input_dir)
    destination_dir = OUTPUT_DIR if output_dir is None else Path(output_dir)

    if len(args) != 1:
        print("Usage: python summarize_long.py <filename.txt>", file=sys.stderr)
        return 1

    try:
        input_file = resolve_input_file(source_dir, args[0])
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not input_file.is_file():
        print(f"Error: {input_file} does not exist", file=sys.stderr)
        return 1

    try:
        text = input_file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        print(f"Error: {input_file.name} is not valid UTF-8.", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        summary = summarize_document(text)
    except (LLMError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    destination_dir.mkdir(parents=True, exist_ok=True)
    output_file = destination_dir / f"{input_file.stem}_summary.txt"
    body = summary if summary.endswith("\n") else summary + "\n"
    try:
        output_file.write_text(body, encoding="utf-8")
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Final summary written to {output_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
