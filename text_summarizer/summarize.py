"""Summarize a short text file into decisions, issues, and action items."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import LLMError, chat_completion

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
MAX_TOKENS = 800

SYSTEM_PROMPT = """You are a summarization engine.

Rules:
- Summarize only what is present in the input.
- Do not add facts.
- Do not speculate.
- Ignore casual chatter and jokes.
- Preserve decisions, issues, and action items.

Output format:

Decisions:
- ...

Issues:
- ...

Action Items:
- ...
"""


def resolve_input_file(input_dir: Path, filename: str) -> Path:
    """Resolve `filename` inside `input_dir`, rejecting paths that escape it."""
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename is empty.")
    root = Path(input_dir).resolve()
    candidate = (Path(input_dir) / filename).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Filename must stay inside the input directory.")
    return candidate


def summarize_text(text: str, *, max_tokens: int | None = MAX_TOKENS) -> str:
    """Summarize `text` with the shared chat-completions client."""
    if not text or not text.strip():
        raise ValueError("Input text is empty.")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    return chat_completion(messages, temperature=0.2, max_tokens=max_tokens)


def _read_input(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path.name} is not valid UTF-8.") from exc


def _write_summary(summary: str, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    text = summary if summary.endswith("\n") else summary + "\n"
    output_file.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None, input_dir: Path | None = None, output_dir: Path | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    source_dir = INPUT_DIR if input_dir is None else Path(input_dir)
    destination_dir = OUTPUT_DIR if output_dir is None else Path(output_dir)

    if len(args) != 1:
        print("Usage: python summarize.py <filename.txt>", file=sys.stderr)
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
        summary = summarize_text(_read_input(input_file))
    except (LLMError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_file = destination_dir / f"{input_file.stem}_summary.txt"
    try:
        _write_summary(summary, output_file)
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Summarized: {input_file.name} -> {output_file.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
