# AI Workflows Demo Suite

Three Python demos that can be run on their own or chained into a small operational workflow:

1. **API puller** saves recent Slack channel messages as a text transcript.
2. **Text summarizer** turns a transcript (or any `.txt` file) into decisions, issues, and action items.
3. **Knowledge bot** embeds those documents and answers questions from the indexed text.

The checked-in `input/` files are sample data, so the summarizer and knowledge bot can be inspected without Slack credentials. Calling a model still requires a running chat endpoint. The test suite does not.

## Requirements

- Python 3.11 or newer
- For the summarizer and knowledge bot: an OpenAI-compatible chat completions endpoint. The default is a local LM Studio server.
- For the Slack puller: a bot token and the channel id to read
- For the knowledge bot's index: `sentence-transformers` (installed with the requirements below). The first index build downloads `all-MiniLM-L6-v2`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

Install pytest as well when you want to run the tests:

```bash
pip install -r requirements-dev.txt
```

### Language model

The summarizer and the knowledge bot share one client, `llm_client.py`. Change where it sends requests with environment variables:

| Variable | Default |
| --- | --- |
| `LLM_API_URL` | `http://127.0.0.1:1234/v1/chat/completions` |
| `LLM_MODEL` | `openai-oss-20b` |
| `LLM_TIMEOUT` | `120` (seconds) |

Both summarizers and the knowledge bot use that chat completions endpoint. Export either variable to override the default.

### Slack

Copy the example env file and fill in the real values. `api_puller/.env` is gitignored:

```bash
cp api_puller/.env.example api_puller/.env
```

```
SLACK_BOT_TOKEN=xoxb-your-bot-token
CHANNEL_ID=C0123456789
```

The Slack app needs the bot scopes `channels:history`, `groups:history`, and `users:read`. Invite the bot to the channel. Environment variables already exported in the shell take precedence over the file.

## Demos

Scripts resolve their data directories from their own location, so the working directory does not matter. Pass a file name that already lives in that demo's `input/` directory, not a filesystem path.

### Text summarizer

```bash
python text_summarizer/summarize.py Slack_example.txt
python text_summarizer/summarize_long.py Chainlink_blog.txt
```

`summarize.py` sends the whole file in one request. `summarize_long.py` packs the file into chunks of about 2,000 characters, breaking on paragraph boundaries, summarizes each chunk, and makes one more call to merge those summaries. A file that already fits in one chunk is summarized once.

Input is read from `text_summarizer/input/`. The summary is written to `text_summarizer/output/<stem>_summary.txt`. The files already in `output/` are sample results from an earlier local-model run. The Slack sample still contains control tokens from the old completions request; current runs use the chat completions API.

### API puller

```bash
python api_puller/puller.py
```

This saves up to 200 of the most recent channel messages to `api_puller/input/Slack_pull.txt`, oldest first. User ids and `<@U123>` / `<@U123|name>` mentions are resolved to display names. Thread replies are not included. A sample transcript from an earlier pull is already in that file.

### Knowledge bot

```bash
python knowledge_bot/build_index.py
python knowledge_bot/query_bot.py
python knowledge_bot/query_bot.py "When did work on this project begin?"
```

`build_index.py` embeds every `.txt` file in `knowledge_bot/input/` and writes `knowledge_bot/embeddings/index.json`. Files are indexed in name order. `query_bot.py` embeds the question, keeps the four closest passages, and asks the chat model to answer only from that text. With no question argument it prompts interactively. `--help` prints usage.

The indexed notes currently include:

- `project_overview.txt` — scope of the three demos
- `decisions_log.txt` — mock decisions, including the December 21, 2025 start
- `known_issues.txt` — why the demos use a local model
- `ownership.txt` — project owner details used to show retrieval of specific facts

The system prompt tells the model to answer with "The information is not available in the knowledge base." when the passages do not contain the answer. Questions such as a favorite color are not in these notes.

Re-running `build_index.py` replaces `embeddings/index.json`. The copy in the repo was built with `all-MiniLM-L6-v2`.

## Example workflow

```bash
python api_puller/puller.py
cp api_puller/input/Slack_pull.txt text_summarizer/input/Slack_pull.txt
python text_summarizer/summarize.py Slack_pull.txt
cp text_summarizer/output/Slack_pull_summary.txt knowledge_bot/input/Slack_pull_summary.txt
python knowledge_bot/build_index.py
python knowledge_bot/query_bot.py "What decisions were made?"
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite is offline. Slack and the chat endpoint are stubbed, and the embedding model is replaced with a fake encoder, so no API keys or model download are required. `sentence-transformers` is not imported unless a test is explicitly checking the missing-dependency error.

## Layout

```
llm_client.py            shared chat-completions client
api_puller/              Slack transcript puller
text_summarizer/         short and long summarizers
knowledge_bot/           embedding index and query bot
tests/                   pytest suite
requirements.txt         runtime dependencies
requirements-dev.txt     runtime dependencies plus pytest
```

## Limits

- The puller requests one page of channel history (200 messages) and does not follow threads.
- The long summarizer merges chunk summaries with a single follow-up call. A very large source can still exceed the model's context on that merge.
- Retrieval is nearest-neighbor over MiniLM embeddings. The chat model is instructed to stay inside the retrieved passages; that instruction is not a guarantee.
- Failed Slack calls and failed model calls exit with status 1 and do not write a partial output file.
