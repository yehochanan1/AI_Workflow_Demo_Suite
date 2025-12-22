import sys
import requests
from pathlib import Path
import textwrap

# Directories
INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")

# Local LLM API (Chat endpoint recommended)
API_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL = "openai-oss-20b"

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

# Chunk size in characters (~500 tokens is safe for CPU inference)
CHUNK_SIZE = 2000

def summarize_text(text: str) -> str:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text}
        ],
        "temperature": 0.2
    }

    response = requests.post(API_URL, json=payload)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()

def chunk_text(text: str, size: int):
    # Wrap text into fixed-size chunks
    return textwrap.wrap(text, size)

def main():
    if len(sys.argv) != 2:
        print("Usage: python summarize_long.py <filename.txt>")
        sys.exit(1)

    input_file = INPUT_DIR / sys.argv[1]

    if not input_file.exists():
        print(f"Error: {input_file} does not exist")
        sys.exit(1)

    OUTPUT_DIR.mkdir(exist_ok=True)
    text = input_file.read_text(encoding="utf-8")

    # Chunk input
    chunks = chunk_text(text, CHUNK_SIZE)
    summaries = []

    for i, chunk in enumerate(chunks, start=1):
        print(f"Processing chunk {i}/{len(chunks)}...")
        summary = summarize_text(chunk)
        summaries.append(summary)

    # Optionally, summarize all chunk summaries for a final output
    final_input = "\n\n".join(summaries)
    print("Generating final combined summary...")
    final_summary = summarize_text(final_input)

    output_file = OUTPUT_DIR / f"{input_file.stem}_summary.txt"
    output_file.write_text(final_summary, encoding="utf-8")

    print(f"Final summary written to {output_file}")

if __name__ == "__main__":
    main()

