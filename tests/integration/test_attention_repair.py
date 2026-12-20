"""Stage Н7 (``DEBILGI_ATTENTION``): the repair of an elliptic «какой?» names the noun the
question attends to; without the flag it asks «о чём?» as before."""

from types import SimpleNamespace

from debilgi.language.communication import ResponseComposer
from debilgi.language.dialogue_learning import DialogueStructureLearning, exchange_analysis
from tests.integration.test_thought_content_440 import db, event, ledger, vocabulary  # noqa: F401


def context(prompt, turns):
    return SimpleNamespace(
        prompt=prompt, turn_prompt=prompt, structure=exchange_analysis(prompt)[0],
        consultation_messages=turns, turn_form=SimpleNamespace(kind="question", addressed=True))


async def repair_text(db, prompt, turns):  # noqa: F811
    (plan,) = await DialogueStructureLearning(db, None).repair_plans(
        event(), context(prompt, turns), "no_observed_social_form",
        boredom=ledger("express_query_unknown", "supposition", "supposition", "supposition"))
    return plan, [s.text for s in ResponseComposer(exchange_analysis(prompt)[0])
                  .compose(plan.plan, ())]


async def test_the_repair_names_the_attended_noun(db, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    monkeypatch.setenv("DEBILGI_ATTENTION", "1")
    await vocabulary(db)
    plan, texts = await repair_text(db, "так какую?", ("user: я читаю книгу",))
    assert texts == ["Ты спрашиваешь о книге?"]
    assert any(p.kind == "attention" and p.text.startswith("книга:") for p in plan.premises)


async def test_without_the_flag_the_repair_asks_what_was_meant(db, monkeypatch):  # noqa: F811
    monkeypatch.setenv("DEBILGI_THOUGHT_CONTENT", "1")
    monkeypatch.delenv("DEBILGI_ATTENTION", raising=False)
    await vocabulary(db)
    plan, texts = await repair_text(db, "так какую?", ("user: я читаю книгу",))
    assert texts == ["О чём ты спрашиваешь?"]
    assert not any(p.kind == "attention" for p in plan.premises)
