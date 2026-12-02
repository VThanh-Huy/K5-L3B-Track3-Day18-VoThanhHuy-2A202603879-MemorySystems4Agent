from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Load the supplied conversations without modifying their contents."""
    conversations = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(conversations, list):
        raise ValueError("Conversation dataset must be a JSON list")
    return conversations


def _matched_count(answer: str, expected: list[str]) -> int:
    normalized = unicodedata.normalize("NFC", answer).casefold()
    return sum(
        bool(needle) and needle in normalized
        for needle in (unicodedata.normalize("NFC", item).casefold() for item in expected)
    )


def recall_points(answer: str, expected: list[str]) -> float:
    """Give 1 for all expected strings, 0.5 for some and 0 for none."""
    if not expected:
        return 0.0
    matches = _matched_count(answer, expected)
    return 1.0 if matches == len(expected) else (0.5 if matches else 0.0)


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality = 5 * matched expected strings / total expected strings.

    Empty expectations score 0. This measures string coverage only; it cannot
    detect contradictory facts, assess prose or judge actual LLM semantics.
    """
    return 5.0 * _matched_count(answer, expected) / len(expected) if expected else 0.0


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Train then recall immediately, keeping each recall in a fresh thread.

    The caller supplies a fresh agent and suite state. Only question text is
    sent to the agent; expected strings are used exclusively for scoring.
    """
    users = {conversation["user_id"] for conversation in conversations}
    memory_before = sum(agent.memory_file_size(user) for user in users)
    threads: set[str] = set()
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    for index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        # Index-based identifiers remain unique even if dataset IDs repeat.
        training_thread = f"train-{index}"
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)
            threads.add(training_thread)
        for question_index, item in enumerate(conversation["recall_questions"]):
            recall_thread = f"recall-{index}-{question_index}"
            result = agent.reply(user_id, recall_thread, item["question"])
            threads.add(recall_thread)
            recall_scores.append(recall_points(result["response"], item["expected_contains"]))
            quality_scores.append(heuristic_quality(result["response"], item["expected_contains"]))
    memory_after = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=memory_after - memory_before,
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format the six required measurements for each agent."""
    headers = [
        "Agent", "Agent tokens only", "Prompt tokens processed", "Cross-session recall",
        "Response quality", "Memory growth (bytes)", "Compactions",
    ]
    values = [
        [row.agent_name, row.agent_tokens_only, row.prompt_tokens_processed,
         row.recall_score, row.response_quality, row.memory_growth_bytes, row.compactions]
        for row in rows
    ]
    return tabulate(values, headers=headers, tablefmt="github", floatfmt=".4f")


def main() -> None:
    """Run offline suites in temporary directories, leaving real profiles alone."""
    config = load_config(Path(__file__).resolve().parents[2])
    print("Offline benchmark; tokens are estimates, not billed API usage.")
    print("Quality (0-5) = 5 * matched expected strings / expected strings; empty = 0.")
    print("Recall and quality use NFC/casefold string matching; neither detects contradictions.")
    for title, filename in (
        ("Standard benchmark", "conversations.json"),
        ("Long-context stress benchmark", "advanced_long_context.json"),
    ):
        conversations = load_conversations(config.data_dir / filename)
        # Use workspace storage for portability in restricted Windows sessions.
        # Every suite and agent receives separate state, cleaned on exit.
        with TemporaryDirectory(prefix=".benchmark-", dir=config.base_dir) as directory:
            rows = []
            for name, agent_class in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                suite_config = replace(config, state_dir=Path(directory) / name, live_mode=False)
                agent = agent_class(suite_config, force_offline=True)
                rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
        print(f"\n{title}")
        print(
            f"{len(conversations)} conversations / "
            f"{sum(len(item['turns']) for item in conversations)} turns / "
            f"{sum(len(item['recall_questions']) for item in conversations)} recall questions"
        )
        print(format_rows(rows))


if __name__ == "__main__":
    main()
