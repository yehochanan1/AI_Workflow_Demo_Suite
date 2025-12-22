			Slack Message Puller (Demo)

A simple Python script that pulls recent messages from a Slack channel and saves them as a human-readable .txt file for downstream processing (e.g. LLM summarization)

This demo focuses only on message extraction and formatting.

*What this Does*
-Connects to Slack using a Bot Token
-Pulls recent messages from a specified channel
-Resolves user IDs into real human names
-Outputs a clean, chronological .txt file

Example output:
John: Hi!
Jane: This is to test pulling API data
Slackbot: has renamed the channel from "All-api-puller-demo" to "api-puller-demo"

*Requirements*
-Python 3.9
-Slack workspace access
-A Slack App with a Bot Token

*Setup*
Create a Slack App with the following Bot Token Scopes:
-Channels:history
-groups:history
-users:read

*Environment Variables*
Create an .env file in the project root:
SLACK_BOT_TOKEN=xoxb-your-bot-token
CHANNEL_ID=C_Your_Channel_ID

Run the script
python puller.py

Messages are saved to input/Slack_pull.txt


