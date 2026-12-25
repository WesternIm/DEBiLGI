"""What is only supposed, in a talk: said with a doubt, gone with its case, kept by nobody."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language import heard_forms
from debilgi.language.heard_forms import HeardForms

HARNESS = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "seed_harness.py"
CATS = ["Муся кошка.", "Мурка кошка.", "Алиса кошка.", "Муся любит рыбу.", "Мурка любит рыбу.",
        "Алиса любит рыбу.", "Ася кошка."]

PACK = ["Все волки звери.", "Наша группа называет себя волками."]


@pytest.mark.parametrize("said, answer", [
    ([*CATS, "Ася любит рыбу?"], "Наверное, Ася любит рыбу."),
    # a case taken back takes the supposition back
    ([*CATS, "Ася любит рыбу?", "Мурка не любит рыбу.", "Ася любит рыбу?"],
     "Я не знаю, любит ли Ася рыбу."),
    ([*CATS, "Все кошки любят рыбу?"], "Наверное, все кошки любят рыбу."),
    ([*CATS, "Мурка не любит рыбу.", "Все кошки любят рыбу?"], "Мурка не любит рыбу."),
    # asked why, it names all it goes by
    ([*CATS, "Ася любит рыбу?", "Почему?"],
     "Я помню, что Муся, Мурка и Алиса любят рыбу. Ася кошка."),
    (["Олег повар.", "Иван повар.", "Глеб повар.", "Олег плавает.", "Иван плавает.",
      "Глеб плавает.", "Женя повар.", "Женя плавает?"], "Наверное, Женя плавает."),
    # what was told is over what was supposed
    ([*CATS, "Ася любит рыбу?", "Нет.", "Ася любит рыбу?"], "Ася не любит рыбу."),
    (["Либо дождь не идёт, либо зонт открыт.", "Дождь идёт.", "Зонт открыт?"], "Зонт открыт."),
    (["Все программисты любят кофе.", "Некоторые студенты программисты.",
      "Некоторые студенты любят кофе?"], "Некоторые студенты любят кофе."),
    (["Некоторые люди пьют чай.", "Кто пьёт чай?"], "Некоторые люди пьют чай."),
    # which way he went is told, and where he is is not
    (["Антон пошёл на восток.", "Где Антон?"], "Наверное, Антон на востоке."),
    # who does, but for whom; and what a kind is, before who is one
    (["Все повара курят.", "Глеб повар.", "Глеб не курит.", "Вася курит.", "Кто курит?"],
     "Повара и Вася курят. Глеб не курит."),
    (["Все тигры звери.", "Оля тигр.", "Кто такие тигры?"], "Все тигры звери."),
    (["Все тигры звери.", "Наша команда называет себя тиграми.", "Кто такие тигры?"],
     "Тигры звери. Ваша команда называет себя тиграми."),
    # in which sense he is one is asked, and the answer settles it
    ([*PACK, "Рекс волк.", "Рекс зверь?"], "Наверное, Рекс зверь. Рекс из вашей группы?"),
    ([*PACK, "Рекс волк.", "Рекс зверь?", "Нет.", "Рекс зверь?"], "Рекс зверь."),
    ([*PACK, "Рекс волк.", "Рекс зверь?", "Да, из нашей.", "Рекс зверь?"],
     "Рекс из вашей группы."),
    (["Все волки звери.", "Иногда волки это люди.", "Дима волк.", "Дима зверь?"],
     "Наверное, Дима зверь. Дима человек?"),
    ([*PACK, "Наша группа сдала экзамен.", "Дима волк.", "Дима сдал экзамен.", "Дима зверь?"],
     "Наверное, Дима из вашей группы."),
    # what was told of the others called so is said of them, and nothing the other way round
    ([*PACK, "Наша группа играет в футбол.", "Волки играют в футбол?"],
     "Ваша группа играет в футбол."),
    (["Волки живут в лесу.", *PACK, "Наша группа живёт в палатках.", "Где живут волки?"],
     "Волки живут в лесу. Ваша группа живёт в палатках."),
    ([*PACK, "Волки воют.", "Наша группа воет?"], "Я не знаю, воет ли наша группа."),
    # asked again it is still only supposed, and nothing follows from it
    ([*CATS, "Ася любит рыбу?", "Ася любит рыбу?"], "Наверное, Ася любит рыбу."),
    ([*CATS, "Ася любит рыбу?", "Кто любит рыбу?"], "Муся, Мурка и Алиса любят рыбу."),
])
async def test_it_supposes_and_says_so(tmp_path, monkeypatch, said, answer):
    reply = await _talk(tmp_path, monkeypatch, said)
    assert reply.casefold() == answer.casefold()


async def _talk(tmp_path, monkeypatch, said) -> str:
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    for flag in ("THINKING", "THINKING_GENERALIZE"):  # as the one switch turns them on
        monkeypatch.setenv(f"DEBILGI_{flag}", "1")
    book = HeardForms(holding=frozenset({"думать"}), asides=frozenset({"наверное"}),
                      said={"собака": 1200, "врач": 400, "мама": 900, "жучка": 3, "шарик": 20})
    monkeypatch.setattr(heard_forms, "heard", lambda: book)
    spec = importlib.util.spec_from_file_location("offline_seed_harness_supposing", HARNESS)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    async with harness.OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for line in said:
            reply = await chat.say(line)
    return reply


DOGS = ["Жучка собака.", "Рекс собака.", "Шарик собака.", "Рекс любит кости.",
        "Шарик любит кости."]


@pytest.mark.parametrize("said, answer", [
    ([*DOGS, "Кто любит кости?"], "Рекс и Шарик любят кости."),
    ([*DOGS, "Жучка любит мёд?"], "Я не знаю, любит ли Жучка мёд."),
    (["Мама врач.", "Олег врач.", "Олег любит чай.", "Мама любит чай.", "Кто любит чай?"],
     "Олег и мама любят чай."),
])
async def test_one_told_to_be_someone_goes_by_a_name(tmp_path, monkeypatch, said, answer):
    assert await _talk(tmp_path, monkeypatch, said) == answer


@pytest.mark.parametrize("said, answer", [
    (["Все студенты учатся.", "Витя студент.", "Витя не учится.", "Все студенты учатся?"],
     "Студенты учатся. Витя не учится."),
    (["Все рыбы плавают.", "Наша команда зовёт себя рыбами.", "Вадим тренер.", "Вадим рыба.",
      "Вадим плавает?"], "Я не знаю, плавает ли Вадим."),
    (["Соня любит рыбу.", "Лиза любит рыбу.", "Глеб не любит рыбу.", "Глеб любит рыбу?"],
     "Глеб не любит рыбу."),
])
async def test_a_nuance_is_kept_beside_and_not_thrown_in(tmp_path, monkeypatch, said, answer):
    assert await _talk(tmp_path, monkeypatch, said) == answer
