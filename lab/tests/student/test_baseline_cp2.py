"""Baseline history boundaries and exact multi-turn token accounting."""
import pytest

from agent_baseline import BaselineAgent
from memory_store import estimate_tokens


@pytest.mark.cp2
def test_exact_prompt_and_output_accounting(config):
    agent = BaselineAgent(config, force_offline=True)
    history = []
    total_prompt = total_tokens = 0
    for message in ("Mình tên là Mai.", "Mình tên gì?", "Xin chào"):
        expected_prompt = sum(estimate_tokens(text) for text in history + [message])
        result = agent.reply("user", "thread", message)
        assert result["prompt_tokens"] == expected_prompt
        total_prompt += expected_prompt
        total_tokens += estimate_tokens(message) + estimate_tokens(result["response"])
        assert agent.prompt_token_usage("thread") == total_prompt
        assert agent.token_usage("thread") == total_tokens
        history.extend([message, result["response"]])
    assert agent.compaction_count("thread") == 0
    assert agent.token_usage("missing") == agent.prompt_token_usage("missing") == 0


@pytest.mark.cp2
def test_correction_isolation_and_restart(config):
    agent = BaselineAgent(config, force_offline=True)
    agent.reply("a", "one", "Mình tên là Mai. Mình ở Vinh.")
    agent.reply("a", "one", "Giờ mình ở Đà Lạt chứ không còn ở Vinh.")
    answer = agent.reply("a", "one", "Mình tên gì và đang ở đâu?")["response"]
    assert "Mai" in answer and "Đà Lạt" in answer and "Vinh" not in answer
    assert "Mai" not in agent.reply("a", "new", "Mình tên gì?")["response"]
    assert "Mai" not in agent.reply("b", "other", "Mình tên gì?")["response"]
    with pytest.raises(ValueError):
        agent.reply("b", "one", "Mình tên gì?")
    restarted = BaselineAgent(config, force_offline=True)
    assert "Mai" not in restarted.reply("a", "one", "Mình tên gì?")["response"]
    assert not list(config.state_dir.rglob("User.md"))


@pytest.mark.cp2
def test_offline_responses_are_deterministic(config):
    first = BaselineAgent(config, force_offline=True)
    second = BaselineAgent(config, force_offline=True)
    for message in ("Mình làm giáo viên.", "Hiện tại mình làm nghề gì?"):
        assert first.reply("a", "thread", message) == second.reply("a", "thread", message)
