"""Thinking (``DEBILGI_THINKING``): an elliptic counter-question («а ты?») is restated from words
already said and read again, a rule of another turn kind may answer at lower confidence, and
every draft is read back before it is said; without the flag the first pass decides alone."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from debilgi.discord.replies import SafeMentionReplyService, _InnerFailure
from debilgi.language.dialogue_learning import draft_issues, restate_reciprocal


@pytest.mark.parametrize(("text", "turns", "expected"), [
    ("а ты?", ("user: я люблю читать", "agent: ого!"), "ты любишь читать?"),
    ("Я учусь в институте, а ты?", (), "Ты учишься в институте?"),
    ("Я из Оренбурга, а ты?)", (), "Ты из Оренбурга?"),
    ("Я езжу на море летом.А ты?", (), "Ты ездишь на море летом?"),
    ("Мы ездим на море, а вы?", (), "Вы ездите на море?"),
    ("Нет, а у Вас ?", ("agent: у тебя есть животные?",), "у тебя есть животные?"),
    ("Хорошо, а ты?", ("agent: как дела?",), "как дела?"),
    ("Тебе?", ("user: мне нравится рок",), "тебе нравится рок?"),
])
def test_an_elliptic_counter_question_is_restated(text, turns, expected):
    assert restate_reciprocal(text, turns) == expected


@pytest.mark.parametrize(("text", "turns"), [
    ("как у тебя дела?", ()),
    ("а ты что любишь?", ("user: я люблю читать",)),
    ("А ваш?", ()),
    ("а ты? я вот читаю", ("user: я люблю читать",)),
    ("а ты?", ()),
])
def test_nothing_is_invented_without_an_antecedent(text, turns):
    assert restate_reciprocal(text, turns) is None


class _Service:
    """Only what the thinking path touches: passes are scripted by the prompt they read."""

    _generate = SafeMentionReplyService._generate_canonical_reply
    _think = SafeMentionReplyService._think
    _flush_steps = SafeMentionReplyService._flush_steps

    def __init__(self, answers):
        self.answers, self.prompts, self.steps = answers, [], []
        self._held_steps = {}

    async def _canonical_pass(self, event, utterance, **kwargs):
        prompt = utterance.context.prompt
        self.prompts.append((prompt, kwargs.get("may_think", False)))
        answer = self.answers.get((prompt, kwargs.get("generalize", False)),
                                  self.answers.get(prompt))
        if answer is None and kwargs.get("may_think"):
            return _InnerFailure("no_observed_social_form")
        return answer or ""

    async def _trace_step(self, event_id, **step):
        held = self._held_steps.get(event_id)
        (held if held is not None else self.steps).append(step)


@dataclass(frozen=True)
class _Context:
    prompt: str
    turn_prompt: str
    consultation_messages: tuple
    focus_reason: str = ""


@dataclass(frozen=True)
class _Utterance:
    context: _Context


def utterance(prompt, turns):
    return _Utterance(_Context(prompt, prompt, turns))


EVENT = SimpleNamespace(event_id="e1")


async def test_the_restated_reading_answers_when_the_first_fails(monkeypatch):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.delenv("DEBILGI_THINKING_GENERALIZE", raising=False)
    monkeypatch.delenv("DEBILGI_THOUGHT_CONTENT", raising=False)
    service = _Service({"ты любишь читать?": "ну да, конечно"})
    reply = await service._generate(EVENT, utterance("а ты?", ("user: я люблю читать",)))
    assert reply == "ну да, конечно"
    (thinking,) = [s for s in service.steps if s["component"] == "thinking"]
    assert thinking["status"] == "resolved"
    assert [m["move"] for m in thinking["details"]["chain"]] == [
        "first_pass", "restate", "self_check"]
    assert thinking["details"]["chain"][1]["to"] == "ты любишь читать?"


async def test_an_unresolved_chain_falls_back_to_the_first_reading(monkeypatch):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.delenv("DEBILGI_THINKING_GENERALIZE", raising=False)
    monkeypatch.delenv("DEBILGI_THOUGHT_CONTENT", raising=False)
    service = _Service({})
    reply = await service._generate(EVENT, utterance("а ты?", ("user: я люблю читать",)))
    assert reply == ""
    assert service.prompts == [("а ты?", True), ("ты любишь читать?", True), ("а ты?", False)]
    (thinking,) = [s for s in service.steps if s["component"] == "thinking"]
    assert thinking["status"] == "unresolved"


async def test_without_the_flag_there_is_one_pass(monkeypatch):
    monkeypatch.delenv("DEBILGI_THINKING", raising=False)
    monkeypatch.delenv("DEBILGI_THOUGHT_CONTENT", raising=False)
    service = _Service({"ты любишь читать?": "ну да, конечно"})
    reply = await service._generate(EVENT, utterance("а ты?", ("user: я люблю читать",)))
    assert reply == ""
    assert service.prompts == [("а ты?", False)]
    assert not service.steps


async def test_a_draft_that_answers_a_question_with_a_question_is_dropped(monkeypatch):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.setenv("DEBILGI_THINKING_GENERALIZE", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_CONTENT", raising=False)
    service = _Service({("ты из оренбурга?", False): "какого оренбург?",
                        ("ты из оренбурга?", True): "Я не знаю, из Оренбурга ли я."})
    reply = await service._generate(EVENT, utterance("я из оренбурга, а ты?", ()))
    assert reply == "Я не знаю, из Оренбурга ли я."
    (thinking,) = [s for s in service.steps if s["component"] == "thinking"]
    checks = [m for m in thinking["details"]["chain"] if m["move"] == "self_check"]
    assert checks[0]["issues"] == ["question_for_question"]
    assert checks[1]["outcome"] == "accepted"


def test_the_self_check_reads_the_draft_back():
    assert draft_issues("какого оренбург?)", "Ты из Оренбурга?") == ("question_for_question",)
    assert draft_issues("ну да, конечно, кто не любит?", "ты любишь читать?") == ()
    assert "echo" in draft_issues("и любишь?", "ты любишь читать?")
    assert draft_issues("Я не знаю, учусь ли я в институте.", "Ты учишься в институте?") == ()
