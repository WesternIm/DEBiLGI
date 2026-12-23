from datetime import UTC, datetime, timedelta

import pytest

from debilgi.events.models import Event, EventType
from debilgi.language.lexical_gaps import nonblocking_reference_terms
from debilgi.language.structured_utterance import analyze_structured_utterance


def turn(text, index=0, **changes):
    return Event(event_id=f"discord:message:{index}", guild_id=1, channel_id=10,
                 actor_id=100, target_id=123, event_type=EventType.MESSAGE_REPLIED,
                 timestamp=datetime(2026, 9, 13, tzinfo=UTC) + timedelta(seconds=index),
                 payload={"content": text, "bot_mentioned": True, "bot_user_id": 123,
                          **changes}, source="test")


@pytest.mark.parametrize("text", [
    "Я вчера потерял зюзюбрик", "Когда я потерял зюзюбрик?", "Где я потерял зюзюбрик?",
])
def test_unknown_object_is_a_reference_in_literal_event_tasks(text):
    assert nonblocking_reference_terms(analyze_structured_utterance(text), ("зюзюбрик",)) == (
        "зюзюбрик",
    )


@pytest.mark.parametrize("text", [
    "Можно ли есть зюзюбрик?", "Что такое зюзюбрик?", "Почему я потерял зюзюбрик?",
    "Зюзюбрик съедобный?", "Я фырбил зюзюбрик", "Если я потерял зюзюбрик, что делать?",
])
def test_properties_definitions_and_unknown_actions_still_need_meaning(text):
    assert nonblocking_reference_terms(analyze_structured_utterance(text), ("зюзюбрик",)) == ()
