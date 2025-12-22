			Text Summarizer Demo

*Purpose*

This demo extracts decisions, issues, and action items from raw .txt files using a local LLM (OpenAI-OSS-20B) with LM Studio’s OpenAI-compatible API. The API endpoint can easily be swapped for any other compatible service (OpenAI, Azure, local, etc.) by updating the header in the demo code.

The demo demonstrates the ability to:

	-Summarize noisy or unstructured text
	-Produce structured output suitable for downstream workflows
	-Handle realistic operational inputs


*Versions*

There are two versions included:

summarize.py – Standard summarizer for short text files, such as mock Slack conversations

summarize_long.py – Handles longer texts by automatically chunking input into smaller segments, summarizing each chunk, and then combining the summaries into a final consolidated output

For demonstration purposes:

The short version uses a fake Slack conversation

The long version uses a blog post

All input files are located in the input folder, and outputs are saved in the output folder. This workflow is ideal for summarizing group chats like Slack threads but can be applied to any text content.


*Usage*
Place the file you want to summarize in the ~/input folder, then run

	python summarize.py {filename}.txt

or

	python summarize_long.py {filename}.txt

The summarized output will appear in the ~/output folder.
