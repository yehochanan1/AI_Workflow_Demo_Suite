# Text Summarizer

Extract decisions, issues, and action items from a `.txt` file. Both scripts call an OpenAI-compatible chat completions endpoint through the shared client in `llm_client.py`.

Point that client at LM Studio, OpenAI, Azure, or another compatible server with `LLM_API_URL`, `LLM_MODEL`, and `LLM_TIMEOUT`. The defaults target LM Studio at `http://127.0.0.1:1234/v1/chat/completions` and the model `openai-oss-20b`.

## Versions

- `summarize.py` sends a short file in one request. The sample input is `input/Slack_example.txt`.
- `summarize_long.py` splits a longer file on paragraph boundaries (about 2,000 characters), summarizes each chunk, and merges those summaries. A file that fits in one chunk is summarized once. The sample input is `input/Chainlink_blog.txt`.

## Run

Put the file in `text_summarizer/input/`, then from the repository root:

```bash
python text_summarizer/summarize.py Slack_example.txt
python text_summarizer/summarize_long.py Chainlink_blog.txt
```

Pass the file name, not a path. The summary is written to `text_summarizer/output/<stem>_summary.txt`. The working directory does not matter. Files already in `output/` are sample results from an earlier local-model run; a new run overwrites the matching summary. The Slack sample still contains control tokens from an older completions request. Current runs use the chat completions API.

A connection error, an empty file, or a response the client cannot parse exits with status 1 and does not write a new summary.
