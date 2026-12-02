"""Benchmark repeatability, state preservation and multi-user accounting."""
from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

import benchmark
from agent_advanced import AdvancedAgent


@pytest.mark.cp4
def test_quality_formula_and_empty_suite(config):
    answer = unicodedata.normalize("NFD", "HUẾ")
    assert benchmark.heuristic_quality(answer, ["huế", "Python", "AI"]) == pytest.approx(5 / 3)
    assert benchmark.heuristic_quality("anything", []) == 0
    assert benchmark.recall_points("", [""]) == 0
    row = benchmark.run_agent_benchmark("Advanced", AdvancedAgent(config, True), [], config)
    assert row == benchmark.BenchmarkRow("Advanced", 0, 0, 0, 0, 0, 0)


@pytest.mark.cp4
def test_multiple_users_memory_growth_includes_all_profiles(config):
    conversations = [
        {"id": "duplicate", "user_id": user, "turns": [f"Mình tên là {name}."],
         "recall_questions": [{"question": "Mình tên gì?", "expected_contains": [name]}]}
        for user, name in (("a", "Hà"), ("b", "Sơn"))
    ]
    agent = AdvancedAgent(config, True)
    agent.reply("a", "existing", "Mình ở Vinh.")
    before = agent.memory_file_size("a")
    row = benchmark.run_agent_benchmark("Advanced", agent, conversations, config)
    assert row.recall_score == 1
    assert row.memory_growth_bytes == sum(agent.memory_file_size(user) for user in ("a", "b")) - before
    threads = ["train-0", "train-1", "recall-0-0", "recall-1-0"]
    assert row.agent_tokens_only == sum(agent.token_usage(thread) for thread in threads)
    assert row.prompt_tokens_processed == sum(agent.prompt_token_usage(thread) for thread in threads)
    assert row.compactions == sum(agent.compaction_count(thread) for thread in threads)


@pytest.mark.cp4
def test_main_repeats_and_preserves_existing_state(config, monkeypatch, capsys):
    data_dir = Path(__file__).resolve().parents[2] / "raw-data"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    sentinel = config.state_dir / "existing-profile.md"
    sentinel.write_text("Keep existing runtime data", encoding="utf-8")
    monkeypatch.setattr(benchmark, "load_config", lambda root: replace(config, data_dir=data_dir))
    benchmark.main()
    first = capsys.readouterr().out
    benchmark.main()
    assert capsys.readouterr().out == first
    assert "10 conversations / 101 turns / 14 recall questions" in first
    assert "1 conversations / 16 turns / 3 recall questions" in first
    assert sentinel.read_text(encoding="utf-8") == "Keep existing runtime data"
    assert not list(config.base_dir.glob(".benchmark-*"))
