from helpers import REPO_ROOT


def test_demo_inputs_are_present():
    slack = (REPO_ROOT / "api_puller" / "input" / "Slack_pull.txt").read_text(encoding="utf-8")
    assert "John:" in slack
    assert "Coffee" in slack

    example = (REPO_ROOT / "text_summarizer" / "input" / "Slack_example.txt").read_text(encoding="utf-8")
    assert "delay release" in example
    blog = REPO_ROOT / "text_summarizer" / "input" / "Chainlink_blog.txt"
    assert blog.is_file() and blog.stat().st_size > 1000

    overview = (REPO_ROOT / "knowledge_bot" / "input" / "project_overview.txt").read_text(encoding="utf-8")
    assert "Knowledge Bot" in overview
    decisions = (REPO_ROOT / "knowledge_bot" / "input" / "decisions_log.txt").read_text(encoding="utf-8")
    assert "December 21, 2025" in decisions
