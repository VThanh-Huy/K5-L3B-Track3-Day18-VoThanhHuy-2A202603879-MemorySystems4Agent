from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Deterministic offline agent with full history confined to each thread."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.thread_users: dict[str, str] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Reply offline; reject attempts to reuse another user's thread."""
        owner = self.thread_users.get(thread_id)
        if owner is not None and owner != user_id:
            raise ValueError("A thread belongs to one user; use a different thread_id")
        self.thread_users[thread_id] = user_id
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Use only this thread's history, counting the actual input context."""
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)
        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))

        query = normalize_text(message).casefold()
        recall = "?" in query or any(phrase in query for phrase in (
            "nhắc lại", "nhớ lại", "tóm tắt", "tên gì", "tên mình", "ở đâu", "nghề gì",
        ))
        if recall:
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
            response = "; ".join(answers) if answers else "Mình chưa có thông tin đó trong thread này."
        else:
            response = "Mình đã ghi nhận thông tin trong thread này."

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
