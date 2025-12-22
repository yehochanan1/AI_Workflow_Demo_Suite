import os
import re
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

SLACK_TOKEN = os.getenv("SLACK_BOT_TOKEN")
CHANNEL_ID = os.getenv("CHANNEL_ID")

client = WebClient(token=SLACK_TOKEN)
INPUT_DIR = Path("input")
INPUT_DIR.mkdir(exist_ok=True)

# Cache for resolved user names
user_cache = {}

def get_username(user_id):
    """Resolve Slack user ID to real name with caching."""
    if not user_id:
        return "system"
    if user_id in user_cache:
        return user_cache[user_id]
    try:
        user_info = client.users_info(user=user_id)
        name = user_info['user']['real_name']
    except SlackApiError:
        name = "unknown"
    user_cache[user_id] = name
    return name

def resolve_mentions(text):
    """Convert <@USERID> mentions in text to real names."""
    if not text:
        return ""
    pattern = r"<@([A-Z0-9]+)>"
    def replacer(match):
        uid = match.group(1)
        return get_username(uid)
    return re.sub(pattern, replacer, text)

def pull_messages(limit=100):
    """Pull messages from the channel."""
    try:
        response = client.conversations_history(channel=CHANNEL_ID, limit=limit)
        messages = response.get("messages", [])
        return messages
    except SlackApiError as e:
        print(f"Error fetching messages: {e}")
        return []

def save_messages(messages, filename="Slack_pull.txt"):
    """Save messages to a text file with readable names and mentions resolved."""
    lines = []
    for msg in reversed(messages):  # chronological order
        user_id = msg.get("user")
        user = get_username(user_id)
        text = resolve_mentions(msg.get("text", ""))
        lines.append(f"{user}: {text}")
    output_file = INPUT_DIR / filename
    output_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {len(messages)} messages to {output_file}")

if __name__ == "__main__":
    msgs = pull_messages(limit=200)  # adjust limit as needed
    save_messages(msgs)

