"""Pull recent Slack channel messages into a plain text transcript."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = BASE_DIR / "input" / "Slack_pull.txt"
DEFAULT_LIMIT = 200

# <@U123> or <@U123|display name>
MENTION_RE = re.compile(r"<@([A-Za-z0-9]+)(?:\|[^>]+)?>")


class SlackPullError(RuntimeError):
    """Slack credentials, the Slack SDK, or the Slack API call failed."""


def _clean(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def load_settings(env_file: Path | None = None) -> tuple[str | None, str | None]:
    """Return the Slack token and channel id.

    Values already set in the environment win over `env_file`. The file is
    read without copying it into the process environment.
    """
    path = BASE_DIR / ".env" if env_file is None else Path(env_file)
    file_values: dict = {}
    if path.is_file():
        loaded = dotenv_values(path)
        file_values = dict(loaded) if loaded else {}
    token = _clean(os.getenv("SLACK_BOT_TOKEN")) or _clean(file_values.get("SLACK_BOT_TOKEN"))
    channel_id = _clean(os.getenv("CHANNEL_ID")) or _clean(file_values.get("CHANNEL_ID"))
    return token, channel_id


def build_client(token: str):
    """Build a Slack Web API client. Imported lazily so tests can skip the SDK."""
    try:
        from slack_sdk import WebClient
    except ImportError as exc:
        raise SlackPullError(
            "slack_sdk is not installed. Install it with: pip install -r requirements.txt"
        ) from exc
    return WebClient(token=token, timeout=30)


def _profile_name(user, user_id: str) -> str:
    if not isinstance(user, dict):
        return "unknown"
    for key in ("real_name", "name"):
        value = user.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return user_id


def get_username(client, user_id: str | None, cache: dict) -> str:
    """Resolve a Slack user id to a display name, caching lookups."""
    if not user_id:
        return "system"
    if user_id in cache:
        return cache[user_id]

    try:
        from slack_sdk.errors import SlackApiError
    except ImportError as exc:
        raise SlackPullError(
            "slack_sdk is not installed. Install it with: pip install -r requirements.txt"
        ) from exc

    try:
        info = client.users_info(user=user_id)
        name = _profile_name(info["user"], user_id)
    except SlackApiError:
        name = "unknown"
    except (KeyError, TypeError):
        name = "unknown"
    cache[user_id] = name
    return name


def resolve_mentions(client, text: str | None, cache: dict) -> str:
    """Replace `<@USERID>` mentions with display names."""
    if not text:
        return ""

    def replacer(match: re.Match) -> str:
        return get_username(client, match.group(1), cache)

    return MENTION_RE.sub(replacer, text)


def message_author(client, message: dict, cache: dict) -> str:
    user_id = message.get("user")
    if user_id:
        return get_username(client, user_id, cache)
    username = _clean(message.get("username"))
    if username:
        return username
    profile = message.get("bot_profile") or {}
    if isinstance(profile, dict):
        bot_name = _clean(profile.get("name"))
        if bot_name:
            return bot_name
    return "system"


def format_messages(client, messages, cache: dict | None = None) -> list[str]:
    """Render Slack messages oldest-first as `Name: text` lines."""
    cache = {} if cache is None else cache
    lines = []
    for message in reversed(list(messages)):
        if not isinstance(message, dict):
            raise SlackPullError("Slack returned a message that was not an object.")
        author = message_author(client, message, cache)
        text = resolve_mentions(client, message.get("text") or "", cache)
        lines.append(f"{author}: {text}")
    return lines


def pull_messages(client, channel_id: str, limit: int = DEFAULT_LIMIT) -> list:
    """Return up to `limit` recent messages. Slack lists newest first."""
    if not channel_id:
        raise SlackPullError("CHANNEL_ID is empty.")
    if limit <= 0:
        raise SlackPullError("limit must be positive.")

    try:
        from slack_sdk.errors import SlackApiError
    except ImportError as exc:
        raise SlackPullError(
            "slack_sdk is not installed. Install it with: pip install -r requirements.txt"
        ) from exc

    try:
        response = client.conversations_history(channel=channel_id, limit=limit)
    except SlackApiError as exc:
        detail = _slack_error_detail(exc)
        raise SlackPullError(f"Error fetching messages: {detail}") from exc

    messages = response.get("messages", []) if response is not None else []
    if not isinstance(messages, list):
        raise SlackPullError("Slack response did not include a message list.")
    return messages


def _slack_error_detail(exc) -> str:
    response = getattr(exc, "response", None)
    getter = getattr(response, "get", None)
    if callable(getter):
        error = getter("error")
        if error:
            return str(error)
    first_line = str(exc).splitlines()[0].strip()
    return first_line or "unknown Slack API error"


def save_messages(client, messages, output_path, cache: dict | None = None) -> Path:
    """Write a chronological transcript and return its path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = format_messages(client, messages, cache)
    text = "\n".join(lines)
    if lines:
        text += "\n"
    output_path.write_text(text, encoding="utf-8")
    count = len(messages)
    label = "message" if count == 1 else "messages"
    print(f"Saved {count} {label} to {output_path}")
    return output_path


def main(output_path: Path | None = None, limit: int = DEFAULT_LIMIT, env_file: Path | None = None) -> int:
    destination = DEFAULT_OUTPUT if output_path is None else Path(output_path)
    try:
        token, channel_id = load_settings(env_file)
        if token is None or channel_id is None:
            print(
                "SLACK_BOT_TOKEN and CHANNEL_ID must be set in the environment or api_puller/.env.",
                file=sys.stderr,
            )
            return 1
        client = build_client(token)
        messages = pull_messages(client, channel_id, limit=limit)
        save_messages(client, messages, destination)
    except (SlackPullError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
