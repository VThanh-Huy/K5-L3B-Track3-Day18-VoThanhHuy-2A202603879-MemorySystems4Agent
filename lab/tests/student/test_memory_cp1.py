"""Additional CP1 checks independent of the supplied benchmark data."""
import json
import unicodedata

import pytest

from memory_store import CompactMemoryManager, extract_profile_updates, estimate_tokens


@pytest.mark.cp1
def test_profile_correction_questions_and_noise():
    facts = extract_profile_updates("Mình tên là Lan. Mình đang sống ở Tokyo.")
    assert facts == {"name": "Lan", "location": "Tokyo"}
    facts.update(extract_profile_updates(
        "Giờ mình ở Seoul chứ không còn ở Tokyo. "
        "Mình không còn làm kế toán nữa, giờ chuyển sang giáo viên."
    ))
    assert facts["location"] == "Seoul"
    assert facts["profession"] == "giáo viên"
    assert extract_profile_updates("Mình ở Tokyo phải không?") == {}
    assert extract_profile_updates("Mình ở Hà Nội để họp.") == {}
    assert extract_profile_updates("Mình đùa là chuyển sang ca sĩ.") == {}
    assert extract_profile_updates("Mình đang làm sạch dữ liệu.") == {}


@pytest.mark.cp1
def test_unicode_multiple_facts_and_interests():
    message = "Mình tên là Ánh. Mình ở Vinh và đang làm giáo viên."
    facts = extract_profile_updates(unicodedata.normalize("NFD", message))
    assert facts == {"name": "Ánh", "location": "Vinh", "profession": "giáo viên"}
    interests = extract_profile_updates("Mình thích toán và khoa học.")
    assert interests["interests"] == "toán và khoa học"
    interests = extract_profile_updates("Mình thích toán, khoa học và hội họa.")
    assert interests["interests"] == "toán, khoa học và hội họa"


@pytest.mark.cp1
def test_repeated_compaction_keeps_facts_updates_and_reduces_context():
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    texts = ["Mình tên là Lan. Mình sống ở Tokyo."]
    texts.extend(["Thảo luận kiến trúc hệ thống và độ trễ. " * 30] * 12)
    texts.append("Mình đang ở Seoul.")
    texts.extend(["Thảo luận độ tin cậy và chi phí. " * 30] * 12)
    for text in texts:
        manager.append("thread", "user", text)
    context = manager.context("thread")
    summary = json.loads(context["summary"])
    assert summary["facts"]["name"] == "Lan"
    assert summary["facts"]["location"] == "Seoul"
    assert context["messages"] == [{"role": "user", "content": text} for text in texts[-2:]]
    compact_tokens = estimate_tokens(context["summary"]) + sum(
        estimate_tokens(message["content"]) for message in context["messages"]
    )
    assert compact_tokens < sum(estimate_tokens(text) for text in texts)
    context["messages"].clear()
    assert len(manager.context("thread")["messages"]) == 2


@pytest.mark.cp1
def test_zero_recent_and_unknown_thread():
    manager = CompactMemoryManager(threshold_tokens=1, keep_messages=0)
    assert manager.compaction_count("missing") == 0
    manager.append("thread", "user", "Mình tên là Lan.")
    assert manager.context("thread")["messages"] == []
    assert "Lan" in manager.context("thread")["summary"]
    assert manager.compaction_count("thread") == 1
