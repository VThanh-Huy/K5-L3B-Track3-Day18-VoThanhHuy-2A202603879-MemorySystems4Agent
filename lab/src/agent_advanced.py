from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Offline agent with persistent profiles and compact thread history.

    Required memory layers:
    1. within-session memory
    2. persistent `User.md`
    3. compact memory for long threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.thread_users: dict[str, str] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Run the deterministic core path, keeping thread ownership explicit."""
        owner = self.thread_users.get(thread_id)
        if owner is not None and owner != user_id:
            raise ValueError("A thread belongs to one user; use a different thread_id")
        self.thread_users[thread_id] = user_id
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Persist updates before constructing this turn's input context."""
        updates = extract_profile_updates(message)
        if updates:
            self._persist_profile_updates(user_id, updates)
        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + (
            estimate_tokens(message) + estimate_tokens(response)
        )
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _read_profile_facts(self, user_id: str) -> dict[str, str]:
        """Read our Markdown fields; also accept plain-language profile notes."""
        text = self.profile_store.read_text(user_id)
        facts = extract_profile_updates(text)
        for line in text.splitlines():
            if line.startswith("- ") and ": " in line:
                key, value = line[2:].split(": ", 1)
                if key in PROFILE_FIELDS:
                    facts[key] = value
        return facts

    def _persist_profile_updates(self, user_id: str, updates: dict[str, str]) -> None:
        """Replace managed fields rather than appending contradictory values.

        Keep unrelated Markdown notes, including manually supplied profiles.
        The file is the source of truth; no profile cache survives in RAM.
        """
        previous = self.profile_store.read_text(user_id)
        facts = self._read_profile_facts(user_id)
        facts.update(updates)
        notes = []
        for line in previous.splitlines():
            if line.startswith("- ") and line[2:].partition(": ")[0] in PROFILE_FIELDS:
                continue
            notes.append(line)
        header = "\n".join(notes).rstrip() or "# User profile"
        fields = [f"- {key}: {normalize_text(facts[key])}" for key in PROFILE_FIELDS if key in facts]
        self.profile_store.write_text(user_id, header + "\n\n" + "\n".join(fields) + "\n")

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Count profile, summary and recent messages, including current input."""
        context = self.compact_memory.context(thread_id)
        return (
            estimate_tokens(self.profile_store.read_text(user_id))
            + estimate_tokens(context["summary"])
            + sum(estimate_tokens(item["content"]) for item in context["messages"])
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Answer from bounded thread context and the latest on-disk profile."""
        context = self.compact_memory.context(thread_id)
        summary = json.loads(context["summary"]) if context["summary"] else {}
        facts = dict(summary.get("facts", {}))
        for item in context["messages"]:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))
        # Persistent facts can have been corrected in a different thread.
        facts.update(self._read_profile_facts(user_id))
        query = normalize_text(message).casefold()
        recall = "?" in query or any(phrase in query for phrase in (
            "nhắc lại", "nhớ lại", "tóm tắt", "tên gì", "tên mình", "ở đâu", "nghề gì",
        ))
        if not recall:
            return "Mình đã ghi nhận thông tin."
        fields = {
            "name": ("tên", "là ai"),
            "location": ("ở đâu", "nơi ở", "đang ở", "sống", "hiện ở", "còn ở"),
            "profession": ("nghề", "công việc", "làm gì"),
            "response_style": ("style", "trả lời", "phong cách", "kiểu trả lời"),
            "interests": ("quan tâm", "sở thích", "kỹ thuật"),
            "favorite_drink": ("đồ uống", "thức uống"),
            "favorite_food": ("món ăn",),
            "pet": ("thú cưng", "nuôi", "con gì"),
        }
        requested = [key for key, words in fields.items() if any(word in query for word in words)]
        if not requested:
            requested = list(PROFILE_FIELDS)
        answers = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in requested if key in facts]
        if answers:
            return "; ".join(answers)
        if any(word in query for word in ("chủ đề", "nội dung vừa", "vừa trao đổi")):
            notes = summary.get("notes", [])
            if notes:
                return "; ".join(notes)
        return "Mình chưa có thông tin đó trong hồ sơ hoặc thread này."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
