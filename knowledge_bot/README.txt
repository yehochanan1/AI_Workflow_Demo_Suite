			Knowledge Bot Demo
*Purpose*
This demo demonstrates a retrieval-based knowledge bot using a local LLM (OpenAI-OSS-20B) and document embeddings. It answers questions strictly from a predefined knowledge base, showing operational capacity for:
	- Storing structured knowledge
	- Deterministic Retrieval
	- Producing reliable answers without hallucination
This demo complements the Text Summarizer and API Puller demos and can be pipelined after them for a full operational workflow.

*Knowledge Base*
The bot currently uses the following documents (in ~/input):
	-project_overview.txt - High level description of the project scope and purpose
	-decisions_log.txt - Mock decisions made during project development
	-known_issues.txt - Current limitations or constraints for the project
	-ownership.txt - Personal and professional information about the project owner.
	
*Features*
	-Builds embeddings for all knowledge files
	-Retrieves relevant context for a question
	-Answers only from the knowledge base
	-Explicitly refuses to answer questions not found in the knowledge base

Example Behavior:
Ask: When did work on this project begin?
Answer: Work on the project officially began on December 21, 2025.

Ask: What is the owner's favorite color?
Answer: The information is not available in the knowledge base.

*Usage*
1. Install dependencies.
source ../venv/bin/activate
pip install -r requirements.txt

2. Build the index (run once)
python build_index.py

3. Query the bot
python query_boy.py

Enter questions interactively; the bot will return grounded answers.

