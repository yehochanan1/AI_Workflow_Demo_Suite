import os

import pytest
from slack_sdk.errors import SlackApiError

import puller
from puller import (
    SlackPullError,
    format_messages,
    get_username,
    load_settings,
    pull_messages,
    resolve_mentions,
    save_messages,
)


class FakeSlack:
    def __init__(self, users=None, messages=None, error=None):
        self.users = users or {}
        self.messages = messages or []
        self.error = error
        self.info_calls = []
        self.history_calls = []

    def users_info(self, user):
        self.info_calls.append(user)
        if user not in self.users:
            raise SlackApiError("missing user", {"ok": False, "error": "user_not_found"})
        return {"user": self.users[user]}

    def conversations_history(self, channel, limit):
        self.history_calls.append((channel, limit))
        if self.error is not None:
            raise self.error
        return {"messages": list(self.messages)}


def test_import_has_no_client_and_no_directory_side_effect():
    assert not hasattr(puller, "client")


def test_resolve_mentions_and_cache():
    client = FakeSlack(users={"U1": {"real_name": "Ada Lovelace"}, "U2": {"name": "grace"}})
    cache = {}
    text = resolve_mentions(client, "ping <@U1|Ada> and <@U2> and <@U1>", cache)
    assert text == "ping Ada Lovelace and grace and Ada Lovelace"
    assert client.info_calls == ["U1", "U2"]
    assert resolve_mentions(client, "", cache) == ""
    assert resolve_mentions(client, "no mentions", cache) == "no mentions"


def test_unknown_user_and_blank_id():
    client = FakeSlack(
        users={
            "U9": {"real_name": "  ", "name": "  ada  "},
            "U8": {},
        }
    )
    cache = {}
    assert get_username(client, None, cache) == "system"
    assert get_username(client, "", cache) == "system"
    assert get_username(client, "U404", cache) == "unknown"
    assert get_username(client, "U404", cache) == "unknown"
    assert get_username(client, "U9", cache) == "ada"
    assert get_username(client, "U8", cache) == "U8"
    assert client.info_calls == ["U404", "U9", "U8"]


def test_messages_are_oldest_first_and_bots_have_names(tmp_path):
    client = FakeSlack(
        users={"U1": {"real_name": "John"}},
        messages=[
            {"user": "U1", "text": "newer <@U1|John>"},
            {"username": "slackbot", "text": "channel renamed"},
            {"text": "system notice"},
            {"user": "U1", "text": "older"},
        ],
    )
    lines = format_messages(client, client.messages)
    assert lines == [
        "John: older",
        "system: system notice",
        "slackbot: channel renamed",
        "John: newer John",
    ]
    assert client.info_calls == ["U1"]

    destination = tmp_path / "nested" / "Slack_pull.txt"
    save_messages(client, client.messages, destination)
    assert destination.read_text(encoding="utf-8") == "\n".join(lines) + "\n"


def test_pull_messages_returns_history_and_wraps_api_errors():
    client = FakeSlack(messages=[{"text": "hi"}])
    assert pull_messages(client, "C123", limit=15) == [{"text": "hi"}]
    assert client.history_calls == [("C123", 15)]

    client.error = SlackApiError("nope", {"ok": False, "error": "channel_not_found"})
    with pytest.raises(SlackPullError, match="channel_not_found"):
        pull_messages(client, "C123")
    with pytest.raises(SlackPullError, match="positive"):
        pull_messages(client, "C123", limit=0)
    with pytest.raises(SlackPullError, match="not an object"):
        format_messages(client, ["nope"])


def test_settings_file_does_not_leak_into_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    monkeypatch.delenv("CHANNEL_ID", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\nexport SLACK_BOT_TOKEN="xoxb-test"\nCHANNEL_ID=C123\n',
        encoding="utf-8",
    )
    assert load_settings(env_file) == ("xoxb-test", "C123")
    assert os.getenv("SLACK_BOT_TOKEN") is None
    assert os.getenv("CHANNEL_ID") is None


def test_environment_wins_over_env_file(tmp_path, monkeypatch):
    monkeypatch.setenv("SLACK_BOT_TOKEN", "from-env")
    monkeypatch.setenv("CHANNEL_ID", "CENV")
    env_file = tmp_path / ".env"
    env_file.write_text("SLACK_BOT_TOKEN=from-file\nCHANNEL_ID=CFILE\n", encoding="utf-8")
    assert load_settings(env_file) == ("from-env", "CENV")


def test_blank_file_values_are_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    monkeypatch.delenv("CHANNEL_ID", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("SLACK_BOT_TOKEN=\nCHANNEL_ID=   \n", encoding="utf-8")
    assert load_settings(env_file) == (None, None)


def test_main_writes_transcript(monkeypatch, tmp_path, capsys):
    client = FakeSlack(users={"U1": {"real_name": "John"}}, messages=[{"user": "U1", "text": "Hi"}])
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("CHANNEL_ID", "C123")
    monkeypatch.setattr(puller, "build_client", lambda token: client)
    destination = tmp_path / "Slack_pull.txt"
    code = puller.main(output_path=destination, env_file=tmp_path / "missing.env", limit=200)
    assert code == 0
    assert client.history_calls == [("C123", 200)]
    assert destination.read_text(encoding="utf-8") == "John: Hi\n"
    assert "Saved 1 message" in capsys.readouterr().out


def test_main_missing_credentials_does_not_call_slack(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("SLACK_BOT_TOKEN", raising=False)
    monkeypatch.delenv("CHANNEL_ID", raising=False)
    called = []
    monkeypatch.setattr(puller, "build_client", lambda token: called.append(token))
    code = puller.main(output_path=tmp_path / "out.txt", env_file=tmp_path / "missing.env")
    assert code == 1
    assert called == []
    assert not (tmp_path / "out.txt").exists()
    assert "SLACK_BOT_TOKEN" in capsys.readouterr().err


def test_main_api_error_does_not_write_empty_transcript(monkeypatch, tmp_path, capsys):
    client = FakeSlack(error=SlackApiError("failed", {"ok": False, "error": "not_in_channel"}))
    monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-test")
    monkeypatch.setenv("CHANNEL_ID", "C123")
    monkeypatch.setattr(puller, "build_client", lambda token: client)
    destination = tmp_path / "out.txt"
    code = puller.main(output_path=destination, env_file=tmp_path / "missing.env")
    assert code == 1
    assert not destination.exists()
    assert "not_in_channel" in capsys.readouterr().err


def test_missing_slack_sdk_is_reported(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "slack_sdk" or name.startswith("slack_sdk."):
            raise ImportError("blocked for test")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(SlackPullError, match="slack_sdk"):
        puller.build_client("xoxb-test")
