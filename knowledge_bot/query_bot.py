import json
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

API_URL = "http://127.0.0.1:1234/v1/chat/completions"
MODEL = "openai-oss-20b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

SYSTEM_PROMPT = """
You are a knowledge bot.

Rules:
- Answer ONLY using the provided context.
- If the answer is not explicitly present, say "The information is not available in the knowledge base."
- Do not speculate or infer beyond the text.
"""

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def main():
    query = input("Ask a question: ")

    with open("embeddings/index.json", "r", encoding="utf-8") as f:
        index = json.load(f)

    model = SentenceTransformer(EMBEDDING_MODEL)
    query_embedding = model.encode(query)

    scored = []
    for item in index:
        score = cosine_similarity(query_embedding, np.array(item["embedding"]))
        scored.append((score, item["text"]))

    top_context = "\n\n".join(text for _, text in sorted(scored, reverse=True)[:4])

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{top_context}\n\nQuestion:\n{query}"}
        ],
        "temperature": 0.0
    }

    response = requests.post(API_URL, json=payload)
    response.raise_for_status()

    answer = response.json()["choices"][0]["message"]["content"]
    print("\nAnswer:\n", answer)

if __name__ == "__main__":
    main()

