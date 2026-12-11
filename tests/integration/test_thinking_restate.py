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
    ("Я из Оренбурга, а ты?)", ()),
    ("Меня зовут Катя, студентка, а ты?", ()),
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
        if held is not None:
            held.append(dict(event_id=event_id, **step))
        else:
            self.steps.append(step)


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
    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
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
    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    service = _Service({})
    reply = await service._generate(EVENT, utterance("а ты?", ("user: я люблю читать",)))
    assert reply == ""
    assert service.prompts == [("а ты?", True), ("ты любишь читать?", True), ("а ты?", False)]
    (thinking,) = [s for s in service.steps if s["component"] == "thinking"]
    assert thinking["status"] == "unresolved"


async def test_without_the_flag_there_is_one_pass(monkeypatch):
    monkeypatch.delenv("DEBILGI_THINKING", raising=False)
    monkeypatch.delenv("DEBILGI_THOUGHT_CONTENT", raising=False)
    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    service = _Service({"ты любишь читать?": "ну да, конечно"})
    reply = await service._generate(EVENT, utterance("а ты?", ("user: я люблю читать",)))
    assert reply == ""
    assert service.prompts == [("а ты?", False)]
    assert not service.steps


async def test_a_draft_that_answers_a_question_with_a_question_is_dropped(monkeypatch):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.setenv("DEBILGI_THINKING_GENERALIZE", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_CONTENT", raising=False)
    monkeypatch.delenv("DEBILGI_THOUGHT_LANGUAGE", raising=False)
    service = _Service({("ты учишься в институте?", False): "в каком институте?",
                        ("ты учишься в институте?", True): "Я не знаю, учусь ли я в институте."})
    reply = await service._generate(EVENT, utterance("я учусь в институте, а ты?", ()))
    assert reply == "Я не знаю, учусь ли я в институте."
    (thinking,) = [s for s in service.steps if s["component"] == "thinking"]
    checks = [m for m in thinking["details"]["chain"] if m["move"] == "self_check"]
    assert checks[0]["issues"] == ["question_for_question"]
    assert checks[1]["outcome"] == "accepted"


async def test_with_thought_language_the_moves_go_on_records(monkeypatch):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.delenv("DEBILGI_THINKING_GENERALIZE", raising=False)
    monkeypatch.delenv("DEBILGI_THOUGHT_CONTENT", raising=False)
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    service = _Service({"Ты любишь читать?": "ну да, конечно"})
    reply = await service._generate(EVENT, utterance("а ты?", ("user: я люблю читать",)))
    assert reply == "ну да, конечно"
    (thinking,) = [s for s in service.steps if s["component"] == "thinking"]
    restate = thinking["details"]["chain"][1]
    assert (restate["to"], restate["on"]) == ("Ты любишь читать?", "records")


def test_the_self_check_reads_the_draft_back():
    assert draft_issues("какого оренбург?)", "Ты из Оренбурга?") == ("question_for_question",)
    assert draft_issues("ну да, конечно, кто не любит?", "ты любишь читать?") == ()
    assert "echo" in draft_issues("и любишь?", "ты любишь читать?")
    assert draft_issues("Я не знаю, учусь ли я в институте.", "Ты учишься в институте?") == ()


class _Learning:
    """The record of the agent's last turn, as `open_own_view` would read it."""

    def __init__(self, open_view):
        self.open_view = open_view

    async def prior_response_for(self, event):
        return {"plan": {"knowledge_limit": {}}}

    async def open_own_view(self, event, prior):
        return self.open_view


class _ViewService(_Service):
    _reconsider_view = SafeMentionReplyService._reconsider_view

    def __init__(self, open_view, view):
        super().__init__({})
        self._semantic_assimilation = SimpleNamespace(dialogue_learning=_Learning(open_view))
        self._meaning_intents = object()
        self.view, self.read = view, []

    async def _canonical_pass(self, event, utterance, **kwargs):
        context = utterance.context
        self.read.append((context.prompt, context.focus_reason, context.thinking_topics))
        if context.focus_reason == "thinking_reconsider" and self.view:
            await self._trace_step(event.event_id, component="response_arbitrator",
                                   status="selected", stage="selection", summary="",
                                   details={"diagnostic": {"operation": "opinion"}})
            return self.view
        return "обычный ответ"


@dataclass(frozen=True)
class _ViewContext:
    prompt: str
    turn_prompt: str
    consultation_messages: tuple = ()
    focus_reason: str = ""
    thinking_topics: tuple = ()


async def test_a_description_gives_a_view_after_not_knowing(monkeypatch):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    service = _ViewService(("ты любишь джаз?", "джаз"), "Думаю, я люблю джаз.")
    said = "это музыка такая, спокойная"
    reply = await service._generate(EVENT, _Utterance(_ViewContext(said, said)))
    assert reply == "Думаю, я люблю джаз."
    assert service.read == [("ты любишь джаз?", "thinking_reconsider", ("музыка", "спокойный"))]
    (thinking,) = [s for s in service.steps if s["component"] == "thinking"]
    assert thinking["details"]["chain"][0]["outcome"] == "view"


async def test_no_ground_no_view_and_the_turn_goes_on(monkeypatch):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    service = _ViewService(("ты любишь джаз?", "джаз"), "")
    said = "это музыка такая, спокойная"
    assert await service._generate(EVENT, _Utterance(_ViewContext(said, said))) == (
        "обычный ответ")
    (thinking,) = [s for s in service.steps if s["component"] == "thinking"]
    assert thinking["status"] == "unresolved"


async def test_a_question_of_the_person_is_not_read_as_a_description(monkeypatch):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    service = _ViewService(("ты любишь джаз?", "джаз"), "Думаю, я люблю джаз.")
    said = "а что такое джаз?"
    assert await service._generate(EVENT, _Utterance(_ViewContext(said, said))) == (
        "обычный ответ")
    assert all(r[1] != "thinking_reconsider" for r in service.read)


async def test_a_turn_about_something_else_is_not_read_as_a_description(monkeypatch):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    service = _ViewService(("ты любишь джаз?", "джаз"), "Думаю, я люблю джаз.")
    said = "Недавно мама меня записала в новую спортивную секцию"
    assert await service._generate(EVENT, _Utterance(_ViewContext(said, said))) == (
        "обычный ответ")
    assert all(r[1] != "thinking_reconsider" for r in service.read)


class _Rows:
    def __init__(self, content):
        self.content = content

    async def fetchone(self, *args):
        return {"content": self.content}


@pytest.mark.parametrize(("plan", "question", "expected"), [
    ({"knowledge_limit": {}}, "ты любишь джаз?", ("ты любишь джаз?", "джаз")),
    ({"claim": {"clause_kind": "question"}}, "тебе нравится рок?", ("тебе нравится рок?", "рок")),
    ({"claim": {"clause_kind": "statement"}}, "ты любишь джаз?", None),
    ({"knowledge_limit": {}}, "ты учишься в институте?", None),
])
async def test_the_open_question_is_read_back_from_the_record(plan, question, expected):
    from debilgi.language.dialogue_learning import DialogueStructureLearning

    learning = DialogueStructureLearning(_Rows(question), None)
    prior = {"plan": plan, "prompt_event_id": "e0"}
    assert await learning.open_own_view(SimpleNamespace(), prior) == expected
