from __future__ import annotations

from pathlib import Path
from dataclasses import replace

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """Keep all state within this test and trigger compact with short inputs."""
    return replace(
        load_config(tmp_path), state_dir=tmp_path / "runtime",
        compact_threshold_tokens=80, compact_keep_messages=2, live_mode=False,
    )


@pytest.mark.cp5
def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Check persistence, one replacement, missing text and user separation."""
    config = make_config(tmp_path)
    store = UserProfileStore(config.state_dir / "profiles")
    assert store.read_text("new") == ""
    path = store.write_text("a", "Nơi ở: Vinh\nGhi chú: Vinh\n")
    store.write_text("b", "Nơi ở: Seoul\n")
    assert path.is_file() and path == store.path_for("a")
    assert store.edit_text("a", "Vinh", "Đà Lạt") is True
    expected = "Nơi ở: Đà Lạt\nGhi chú: Vinh\n"
    assert store.read_text("a") == expected
    assert store.file_size("a") == len(expected.encode("utf-8"))
    assert store.edit_text("a", "không tồn tại", "x") is False
    assert store.read_text("b") == "Nơi ở: Seoul\n"
    restarted = UserProfileStore(config.state_dir / "profiles")
    assert restarted.read_text("a") == expected


@pytest.mark.cp5
def test_compact_trigger(tmp_path: Path) -> None:
    """Check that compaction preserves early facts and exact recent messages."""
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    messages = ["Mình tên là Thu Hà."] + [
        "Thảo luận kiến trúc phần mềm và độ trễ. " * 20 + str(index)
        for index in range(8)
    ] + ["gần nhất một", "gần nhất hai"]
    for content in messages:
        manager.append("long", "user", content)
    context = manager.context("long")
    assert context["compactions"] == manager.compaction_count("long") >= 2
    assert "Thu Hà" in context["summary"]
    assert context["messages"][-2:] == [
        {"role": "user", "content": content} for content in messages[-2:]
    ]
    manager.append("other", "user", "độc lập")
    assert manager.compaction_count("other") == 0
    assert manager.context("other")["summary"] == ""


@pytest.mark.cp5
def test_cross_session_recall(tmp_path: Path) -> None:
    """Recreate both agents: only Advanced should recover facts from disk."""
    config = make_config(tmp_path)
    baseline_config = replace(config, state_dir=tmp_path / "baseline")
    baseline = BaselineAgent(baseline_config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply("a", "learn", "Mình tên là Thu Hà. Mình ở Vinh.")
        assert "Thu Hà" in agent.reply("a", "learn", "Mình tên gì?")["response"]
    assert "Thu Hà" not in baseline.reply("a", "fresh", "Mình tên gì?")["response"]
    assert baseline.memory_file_size("a") == 0
    assert not list(baseline_config.state_dir.rglob("User.md"))
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("a", "fresh", "Mình tên gì và ở đâu?")["response"]
    assert "Thu Hà" in answer and "Vinh" in answer
    assert "Thu Hà" not in restarted.reply("b", "other", "Mình tên gì?")["response"]
    assert "Thu Hà" not in BaselineAgent(baseline_config, True).reply(
        "a", "learn", "Mình tên gì?"
    )["response"]


@pytest.mark.cp5
def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare identical inputs and verify facts survive repeated compaction."""
    config = make_config(tmp_path)
    baseline = BaselineAgent(replace(config, state_dir=tmp_path / "baseline"), True)
    advanced = AdvancedAgent(config, True)
    messages = ["Mình tên là Thu Hà."] + [
        "Bối cảnh hệ thống về độ trễ, vận hành và chi phí. " * 20 + str(index)
        for index in range(24)
    ] + ["Mình tên gì?"]
    for message in messages:
        baseline_result = baseline.reply("a", "long", message)
        advanced_result = advanced.reply("a", "long", message)
    assert "Thu Hà" in baseline_result["response"]
    assert "Thu Hà" in advanced_result["response"]
    assert baseline.compaction_count("long") == 0
    assert advanced.compaction_count("long") > 1
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
