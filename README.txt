AI Workflows Demo Suite

Overview
This repository contains a set of three operational LLM demos designed to showcase hands-on ability with Python, APIs, and local LLMs. Each demo is self-contained, but can be pipelined to simulate a small scale operational workflow.

The demos demonstrate:
- Pulling real-time data from APIs (Slack as example)
- Summarizing unstructured text into structured outputs
- Building a knowledge-based retrieval bot that answers questions grounded in documents

Demos
1. Text Summarizer
Purpose: Extract decisions, issues,, and action items from raw text files.

- Uses a local LLM (OpenAI-OSS-20B) via LM Studio, OpenAI, Azure, or like compatible with a single API switch
- Handles noisy text and produces structured outputs
- Two Versions:
	- summarize.py - short texts
	- summarize_long.py - longer texts capable which chunks files down into shorter lengths and then condenses summarizes to a single file
Usage:
python summarize.py {filename}.txt
python summarize_long.py {filename}.txt

Input files go into text_summarizer/input/, outputs are saved in ~/output/


2. API Puller (Slack)
Purpose: Pull messages from Slack channels and save as .txt for downstream processing.
- Uses slack_sdk with bot token
- Resolves human-readable usernames
- Handles chronological ordering

Usage:
python puller.py

Saved messages appear in api_puller/input/slack_pull.txt

3. Knowledge Bot
Purpose: Retrieval-based bot answering questions from a knowledge base.
- Uses sentence-transformers embedding
- Answers only from indexed documents; refuses to hallucinate
- Ideal for operational or project-specific knowledge bases

Documents indexed:
- project_overview.txt
- decisions_log.txt
- known_issues.txt
- ownership.txt

Usage:
python build_index.py   #builds embeddings inddex
python query_bot.py     #interactively query the bot


Requirements
- Python 3.12+
- Virtual environment recommended
- Dependencies listed in each demo's requirements.txt
- LM Studio local API running for summarizer

Demo Notes
-Local CPU operation works; GPU optional for speed
-Embedding and summarization process are modular
-All demos are reproducible and self-contained
-Can be extended to enterprise API or larger knowledge bases

Example Workflow
1. Pull Slack Messages
2. Summarize Messages
3. Feed summaries into knowledge bot, query for decisions, action items, project info.
