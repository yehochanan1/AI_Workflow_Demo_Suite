from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer

INPUT_DIR = Path("input")
OUTPUT_DIR = Path("embeddings")
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_NAME = "all-MiniLM-L6-v2"

def chunk_text(text, chunk_size=400):
    words = text.split()
    for i in range(0, len(words), chunk_size):
        yield " ".join(words[i:i + chunk_size])

def main():
    model = SentenceTransformer(MODEL_NAME)
    index = []

    for file in INPUT_DIR.glob("*.txt"):
        text = file.read_text(encoding="utf-8")
        for chunk in chunk_text(text):
            embedding = model.encode(chunk).tolist()
            index.append({
                "source": file.name,
                "text": chunk,
                "embedding": embedding
            })

    with open(OUTPUT_DIR / "index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2)

    print(f"Indexed {len(index)} chunks.")

if __name__ == "__main__":
    main()

