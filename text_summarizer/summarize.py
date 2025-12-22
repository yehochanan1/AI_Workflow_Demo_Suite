import sys
import requests
from pathlib import Path

# Directories
INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")

# Local LLM API
API_URL = "http://127.0.0.1:1234/v1/completions"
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

def summarize_text(text: str) -> str:
    prompt = f"""{SYSTEM_PROMPT}

INPUT:
{text}

SUMMARY:
"""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "temperature": 0.2,
        "max_tokens": 500
    }

    response = requests.post(API_URL, json=payload)
    response.raise_for_status()

    return response.json()["choices"][0]["text"].strip()


def main():
    if len(sys.argv) != 2:
        print("Usage: python summarize.py <filename.txt>")
        sys.exit(1)

    input_file = INPUT_DIR / sys.argv[1]

    if not input_file.exists():
        print(f"Error: {input_file} does not exist")
        sys.exit(1)

    OUTPUT_DIR.mkdir(exist_ok=True)

    text = input_file.read_text(encoding="utf-8")
    summary = summarize_text(text)

    output_file = OUTPUT_DIR / f"{input_file.stem}_summary.txt"
    output_file.write_text(summary, encoding="utf-8")

    print(f"Summarized: {input_file.name} → {output_file.name}")

if __name__ == "__main__":
    main()

