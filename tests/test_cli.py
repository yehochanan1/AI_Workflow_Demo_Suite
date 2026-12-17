"""Run the demo entry points the way a shell would."""

import os
import subprocess
import sys

from helpers import REPO_ROOT


def _run(script, *args, env=None):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / script), *args],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_summarizer_scripts_print_usage_from_another_directory():
    short = _run("text_summarizer/summarize.py")
    assert short.returncode == 1
    assert "Usage:" in short.stderr

    missing = _run("text_summarizer/summarize.py", "missing.txt")
    assert missing.returncode == 1
    assert "does not exist" in missing.stderr

    long = _run("text_summarizer/summarize_long.py")
    assert long.returncode == 1
    assert "Usage:" in long.stderr


def test_puller_reports_missing_credentials_without_calling_slack():
    env = os.environ.copy()
    env.pop("SLACK_BOT_TOKEN", None)
    env.pop("CHANNEL_ID", None)
    result = _run("api_puller/puller.py", env=env)
    assert result.returncode == 1
    assert "SLACK_BOT_TOKEN" in result.stderr


def test_query_bot_help_does_not_load_a_model():
    result = _run("knowledge_bot/query_bot.py", "--help")
    assert result.returncode == 0
    assert "Usage:" in result.stdout
    assert "sentence-transformers" not in result.stderr
