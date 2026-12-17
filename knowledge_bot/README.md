# Knowledge Bot

Answer questions from a small local knowledge base. `build_index.py` embeds the `.txt` files in `input/` with `sentence-transformers` (`all-MiniLM-L6-v2`). `query_bot.py` retrieves the four closest passages and asks a chat model to answer only from that text.

The chat call uses the shared client in `llm_client.py` (`LLM_API_URL`, `LLM_MODEL`, `LLM_TIMEOUT`).

## Knowledge base

- `project_overview.txt` — what the three demos cover
- `decisions_log.txt` — mock decisions, including the December 21, 2025 start
- `known_issues.txt` — why these demos call a local model
- `ownership.txt` — owner details that exist only in this folder

`embeddings/index.json` is a ready-made index of those files. Rebuild it after changing the notes.

## Run

From the repository root, with the suite requirements installed:

```bash
python knowledge_bot/build_index.py
python knowledge_bot/query_bot.py
python knowledge_bot/query_bot.py "When did work on this project begin?"
```

With no question, the bot prompts on stdin. The system prompt requires this refusal when the passages do not contain the answer:

```
The information is not available in the knowledge base.
```

The first build downloads the embedding model. If `embeddings/index.json` is missing, `query_bot.py` exits with status 1 and tells you to run `build_index.py`.
