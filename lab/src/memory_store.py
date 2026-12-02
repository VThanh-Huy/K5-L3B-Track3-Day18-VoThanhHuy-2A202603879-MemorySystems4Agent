from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from hashlib import sha256
import json
import re

from vi_text import normalize_text, split_sentences
# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    text = text.strip()
    if not text:
        return 0
    return (len(text) + 3) // 4

@dataclass
class UserProfileStore:
    """Persistent UTF-8 profiles, stored separately for each user."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        folder = sha256(user_id.encode("utf-8")).hexdigest()
        return self.root_dir / folder / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)

        if not path.exists():
            return ""

        with path.open("r", encoding="utf-8", newline="") as stream:
            return stream.read()

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Avoid Windows newline translation so stored UTF-8 bytes match content.
        path.write_text(content, encoding="utf-8", newline="")
        return path

    def edit_text(
        self,
        user_id: str,
        search_text: str,
        replacement: str,
    ) -> bool:
        if not search_text:
            return False

        content = self.read_text(user_id)

        if search_text not in content:
            return False

        updated = content.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)

        if not path.exists():
            return 0

        return path.stat().st_size


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract explicit Vietnamese profile statements with conservative rules.

    Questions and hypothetical/noisy clauses do not become facts. Later
    affirmative clauses override earlier values for the same field.
    This is an offline heuristic, not a general language understanding model.
    """
    updates: dict[str, str] = {}
    subject = r"(?:mình|tôi|tớ|em)"
    patterns = {
        "name": rf"{subject}\s+tên\s+(?:là\s+)?(.+)",
        "location": rf"{subject}\s+(?:(?:hiện(?:\s+tại)?|vẫn|đang|giờ)\s+)*"
                    r"(?:sống\s+ở|ở|chuyển\s+sang\s+sống\s+ở|chuyển\s+(?:đến|tới)|chuyển\s+về)\s+(.+)",
        "profession": rf"{subject}\s+(?:(?:hiện(?:\s+tại)?|vẫn|đang|giờ)\s+)*"
                      r"làm\s+(?:nghề\s+|việc\s+là\s+)?(.+)",
        "favorite_drink": r"(?:đồ uống|thức uống)\s+yêu thích(?:\s+của\s+(?:mình|tôi|tớ|em))?\s+là\s+(.+)",
        "favorite_food": r"món ăn\s+yêu thích(?:\s+của\s+(?:mình|tôi|tớ|em))?\s+là\s+(.+)",
        "pet": rf"{subject}\s+(?:đang\s+)?nuôi\s+(.+)",
        "interests": rf"{subject}\s+(?:(?:vẫn|đang)\s+)*(?:thích|quan tâm(?:\s+nhiều)?\s+(?:đến|tới))\s+(.+)",
    }
    for sentence in split_sentences(message):
        if "?" in sentence or re.search(
            r"\b(?:phải không|đúng không|gì|đâu|thế nào|bao nhiêu|nhắc lại|nhớ lại|tóm tắt|nhắc ngắn gọn)\b",
            sentence, re.I,
        ):
            continue
        # Split contrasts so a negated old value cannot hide a new assertion.
        clauses = re.split(
            r"[,;:]|\b(?:chứ không|nhưng|còn|dù|giờ)\b|"
            r"\bvà\s+(?=(?:mình|tôi|tớ|em|đang làm)\b)", sentence,
            flags=re.I,
        )
        for clause in clauses:
            clause = normalize_text(clause).strip(" .!:")
            if not clause:
                continue
            if re.search(
                r"\b(?:không|chưa|đừng|nếu|giả sử|có thể|đùa|đi họp|để họp|công tác|trước đây|lúc đầu|trước đó)\b",
                clause, re.I,
            ):
                continue
            # Elliptical corrections: 'giờ chuyển sang ...', 'và đang làm ...'.
            candidate = clause
            if re.match(r"(?:đang\s+làm|chuyển\s+sang)\b", clause, re.I):
                candidate = "mình " + clause
            for key, pattern in patterns.items():
                match = re.search(pattern, candidate, re.I)
                if match:
                    value = re.split(
                        r"\s+(?:cho|để|vì|từ tuần|trong giai đoạn|mỗi ngày)\b",
                        match.group(1), maxsplit=1, flags=re.I,
                    )[0].strip(" .!:")
                    if key == "profession" and re.match(
                        r"(?:việc\b|sạch\b|bài\b|benchmark\b|thử\b)", value, re.I
                    ):
                        continue
                    if value:
                        updates[key] = value
            correction = re.match(r"(?:mình\s+)?chuyển sang\s+(.+)", candidate, re.I)
            if correction and not re.match(r"sống\s+ở\b", correction.group(1), re.I):
                updates["profession"] = correction.group(1).strip(" .!")
        # Lists of interests span commas, so extract them before clause splitting
        # would discard later list items. Exclude negations and hypothetical talk.
        if not re.search(r"\b(?:không|chưa|nếu|đùa|giả sử)\b", sentence, re.I):
            interest = re.search(patterns["interests"], normalize_text(sentence), re.I)
            if interest:
                updates["interests"] = interest.group(1).rstrip(".!")
        # Keep response instructions together: commas and conjunctions carry style.
        if re.search(r"(?:trả lời|giải thích|trình bày|style)", sentence, re.I) and re.search(
            r"(?:mình muốn|tôi muốn|mình thích|tôi thích|hãy|vẫn giữ|vẫn muốn)", sentence, re.I
        ):
            if not re.search(r"\b(?:nếu sau này|chỉ là câu đùa)\b", sentence, re.I):
                updates["response_style"] = normalize_text(sentence).rstrip(".!")
    return updates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Keep profile facts and bounded, deduplicated topic notes.

    Our own previous summary can be passed as a system message. Structured
    serialization lets repeated compactions retain old facts without retaining
    the entire old transcript. Facts are independent of the topic-note limit.
    """
    if max_items < 0:
        raise ValueError("max_items must be non-negative")
    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        content = message["content"]
        if message["role"] == "system":
            try:
                previous = json.loads(content)
            except (ValueError, TypeError):
                previous = None
            if isinstance(previous, dict) and previous.get("format") == "compact-v1":
                facts.update(previous["facts"])
                notes.extend(previous["notes"])
                continue
        if message["role"] == "user":
            facts.update(extract_profile_updates(content))
        for sentence in split_sentences(content):
            note = sentence[:120]
            if len(sentence) > 120:
                note += "…"
            if note and note not in notes:
                notes.append(note)
    # Recent topic notes are bounded, while stable facts survive every pass.
    notes = list(dict.fromkeys(notes))[-max_items:] if max_items else []
    if not facts and not notes:
        return ""
    return json.dumps(
        {"format": "compact-v1", "facts": facts, "notes": notes},
        ensure_ascii=False, separators=(",", ":"),
    )


@dataclass
class CompactMemoryManager:
    """Keep exact recent messages and compact older content per thread."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.threshold_tokens <= 0 or self.keep_messages < 0:
            raise ValueError("threshold_tokens must be positive; keep_messages non-negative")

    def append(self, thread_id: str, role: str, content: str) -> None:
        self.context(thread_id)
        current = self.state[thread_id]
        messages = current["messages"]
        messages.append({"role": role, "content": content})
        tokens = estimate_tokens(current["summary"]) + sum(
            estimate_tokens(message["content"]) for message in messages
        )
        if tokens <= self.threshold_tokens or len(messages) <= self.keep_messages:
            return
        split_at = len(messages) - self.keep_messages
        old, recent = messages[:split_at], messages[split_at:]
        previous = [{"role": "system", "content": current["summary"]}] if current["summary"] else []
        current["summary"] = summarize_messages(previous + old)
        current["messages"] = recent
        current["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        current = self.state.setdefault(
            thread_id, {"messages": [], "summary": "", "compactions": 0}
        )
        # Callers receive a snapshot so inspecting context cannot alter history.
        return {
            "messages": [dict(message) for message in current["messages"]],
            "summary": current["summary"],
            "compactions": current["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        return self.state.get(thread_id, {}).get("compactions", 0)
