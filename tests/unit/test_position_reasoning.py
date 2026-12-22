from debilgi.language.dialogue_acts import DialogueActFrame
from debilgi.language.position_reasoning import PositionReasoningService


def _frame(*, predicate: str | None = None) -> DialogueActFrame:
    return DialogueActFrame(
        kind="opinion_question",
        response_obligation="express_position",
        subject=None,
        predicate=predicate,
        objects=("бобун", "лох"),
        polarity=0.0,
        register="neutral",
        complete=True,
        confidence=0.88,
        evidence=("opinion_request",),
    )


async def test_opinion_wrapper_does_not_replace_a_concrete_capability_reasoner() -> None:
    decision = await PositionReasoningService().resolve(1, _frame(predicate="уметь"))

    assert decision is None
