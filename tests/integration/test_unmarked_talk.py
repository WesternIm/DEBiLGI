"""People ask with no «?» too (lines of open articles)."""

from tests.integration.test_scene_talk import chat  # noqa: F401


async def test_a_question_with_no_mark_is_answered_by_what_was_told(chat, monkeypatch):  # noqa: F811
    for flag in ("BOARD", "TURN_SCOPE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    await chat.say("В 1904 году было принято новое Положение об учреждениях мелкого кредита.")
    await chat.say("Седловина между Тепе-Оба и Лысой представляет собой узкий коридор.")
    said = await chat.say("в каком году было принято Положение об учреждениях мелкого кредита")
    assert said and "1904" in said
    # asked again, the question itself is not what was told
    said = await chat.say("Что представляет собой седловина между Тепе-Оба и Лысой")
    assert said and "узкий коридор" in said
    for line in ("Когда я пришёл, было темно.", "как же я устал", "Ладно, пока."):
        said = await chat.say(line)
        assert not said or "Положени" not in said and "коридор" not in said


async def test_what_was_told_is_not_kept_silent_about(chat, monkeypatch):  # noqa: F811
    for flag in ("BOARD", "TURN_SCOPE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    # (a line of XQuAD, CC BY-SA)
    await chat.say("Иммунология занимается изучением всех аспектов иммунной системы.")
    said = await chat.say("Какая область занимается изучением иммунной системы?")
    assert said and "иммунология" in said.casefold()
