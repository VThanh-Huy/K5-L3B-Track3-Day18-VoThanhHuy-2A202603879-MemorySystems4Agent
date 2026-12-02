"""Extra persistence, context accounting and stale-memory checks for CP3."""
import pytest

from agent_advanced import AdvancedAgent
from memory_store import estimate_tokens


@pytest.mark.cp3
def test_exact_prompt_context_at_response_time(config, monkeypatch):
    agent = AdvancedAgent(config, force_offline=True)
    original = agent._offline_response
    observed = []

    def inspect_context(user_id, thread_id, message):
        context = agent.compact_memory.context(thread_id)
        expected = (
            estimate_tokens(agent.profile_store.read_text(user_id))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(item["content"]) for item in context["messages"])
        )
        observed.append(expected)
        return original(user_id, thread_id, message)

    monkeypatch.setattr(agent, "_offline_response", inspect_context)
    total_tokens = 0
    for message in (
        "Mình tên là Hà. Mình ở Vinh.",
        "Thảo luận vận hành và độ trễ hệ thống. " * 40,
        "Mình tên gì và đang ở đâu?",
    ):
        result = agent.reply("user", "one", message)
        assert result["prompt_tokens"] == observed[-1]
        total_tokens += estimate_tokens(message) + estimate_tokens(result["response"])
        assert agent.token_usage("one") == total_tokens
        assert agent.prompt_token_usage("one") == sum(observed)
    assert agent.compaction_count("one") > 0


@pytest.mark.cp3
def test_disk_correction_overrides_old_thread_summary(config):
    old = AdvancedAgent(config, force_offline=True)
    old.reply("a", "old", "Mình tên là Hà. Mình ở Vinh.")
    for _ in range(4):
        old.reply("a", "old", "Bối cảnh triển khai hệ thống. " * 40)
    assert "Vinh" in old.compact_memory.context("old")["summary"]

    writer = AdvancedAgent(config, force_offline=True)
    writer.reply("a", "correction", "Mình chuyển sang sống ở Đà Lạt.")
    answer = old.reply("a", "old", "Mình đang ở đâu?")["response"]
    assert "Đà Lạt" in answer and "Vinh" not in answer
    profile = writer.profile_store.read_text("a")
    assert "Đà Lạt" in profile and "Vinh" not in profile
    assert "profession" not in profile


@pytest.mark.cp3
def test_questions_do_not_change_profile_and_users_stay_separate(config):
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("a", "one", "Mình tên là Hà. Mình ở Vinh.")
    before = agent.profile_store.read_text("a")
    agent.reply("a", "question", "Mình đang ở Tokyo phải không?")
    assert agent.profile_store.read_text("a") == before
    agent.reply("b", "two", "Mình tên là Sơn. Mình ở Seoul.")
    with pytest.raises(ValueError):
        agent.reply("b", "one", "Mình tên gì?")
    assert agent.profile_store.read_text("a") == before
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("a", "fresh", "Mình tên gì và đang ở đâu?")["response"]
    assert "Hà" in answer and "Vinh" in answer
    assert "Sơn" not in answer and "Seoul" not in answer and "Tokyo" not in answer


@pytest.mark.cp3
def test_greeting_does_not_create_profile_and_updates_keep_notes(config):
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("empty", "greet", "Xin chào")
    assert agent.memory_file_size("empty") == 0
    agent.profile_store.write_text("a", "# Ghi chú riêng\nThích ví dụ có số liệu.\n")
    agent.reply("a", "learn", "Mình làm giáo viên.")
    profile = agent.profile_store.read_text("a")
    assert "Thích ví dụ có số liệu." in profile
    assert "- profession: giáo viên" in profile
    assert agent.memory_file_size("a") == len(profile.encode("utf-8"))


@pytest.mark.cp3
@pytest.mark.parametrize("question", [
    "Nhắc lại giúp mình tên và style trả lời mình thích.",
    "Bạn thử nhớ lại xem đồ uống yêu thích của mình là gì.",
    "Tóm tắt thông tin về mình.",
    "Nhắc lại giúp mình món ăn yêu thích và mình nuôi con gì.",
])
def test_recall_without_question_mark_never_overwrites_profile(config, question):
    agent = AdvancedAgent(config, True)
    agent.reply("a", "learn", "Mình tên là Thu Hà. Đồ uống yêu thích là trà sen.")
    agent.reply("a", "learn", "Mình muốn bạn trả lời ngắn gọn. Mình nuôi mèo tên Mây.")
    before = agent.profile_store.read_text("a")
    agent.reply("a", "fresh", question)
    assert agent.profile_store.read_text("a") == before
