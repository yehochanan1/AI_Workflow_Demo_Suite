# Slack Message Puller

Pull recent messages from a Slack channel and save them as a plain text transcript for later summarization.

The script connects with a bot token, requests the latest channel history, resolves user ids to display names, and writes the messages oldest-first.

Example line:

```
Ada Lovelace: Can you review the cache change, Grace?
```

## Setup

From the repository root:

```bash
pip install -r requirements.txt
cp api_puller/.env.example api_puller/.env
```

Set `SLACK_BOT_TOKEN` and `CHANNEL_ID` in `api_puller/.env`. A variable already exported in the shell wins over the file.

Create a Slack app with the bot scopes `channels:history`, `groups:history`, and `users:read`, then invite the bot to the channel. Python 3.11 or newer is required. Full setup, including the shared model client used by the other demos, is in the repository README.

## Run

```bash
python api_puller/puller.py
```

Messages are written to `api_puller/input/Slack_pull.txt`. The run keeps up to 200 of the newest channel messages. Thread replies are not included. A sample transcript is already in that file.

If the token or channel id is missing, or Slack returns an error, the script exits with status 1 and leaves any previous transcript in place.
