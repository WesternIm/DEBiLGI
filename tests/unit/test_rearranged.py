"""The same line said in the order, and in the shape, people mostly say it in."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def ears(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


def _read(line: str) -> list[dict[str, str]]:
    return [{"doing": ("не " if t.negated else "") + t.predicate.lemma,
             "sure": "guess" not in t.evidence} | {
        d.role: " ".join((*(m.surface for m in d.argument.modifiers), d.argument.head.surface,
                          *(p.surface for p in d.argument.postmodifiers
                            if p.part_of_speech == "as_said")))
        for d in t.dependencies} for t in read_thoughts(line, perspective="other")]


@pytest.mark.parametrize("line, told", [
    ("Нам денег не хватает.", {"doing": "не хватать", "direct_object": "денег"}),
    ("Денег не хватает.", {"doing": "не хватать", "direct_object": "денег"}),
    ("Высокого развития достигло ткачество.", {"subject": "ткачество"}),
    ("Главным богатством страны является нефть.", {"subject": "нефть"}),
    ("Древними индейцами были созданы образцы искусства.", {"subject": "образцы"}),
    ("У Оли детей двое.", {"subject": "двое детей"}),
    ("Сиропа осталось мало.", {"doing": "остаться", "subject": "мало сиропа"}),
    ("Оле уже 7 лет.", {"subject": "7 лет"}),
    ("В лесу много грибов.", {"doing": "быть", "subject": "много грибов"}),
    ("Петя, конечно, дома.", {"subject": "петя", "location": "дома", "sure": True}),
    ("Петя, видимо, дома.", {"subject": "Петя", "location": "дома", "sure": False}),
    ("Кисти, как правило, не применяются.", {"doing": "не применяться", "subject": "кисти"}),
    ("Искусство -- это память народа.", {"predicate_complement": "память"}),
    ("Сколько карт он получил?", {"doing": "получить", "subject": "он",
                                  "direct_object": "сколько карт"}),
    ("Сколько мотков синей пряжи он потратит?", {"subject": "он"}),
    ("Всего у него 25 велосипедов.", {"subject": "25 велосипедов", "topic": "него"}),
    ("Если у Дениса осталось 7 банок, сколько банок он открыл?",
     {"doing": "открыть", "subject": "он", "direct_object": "сколько банок",
      "condition": "если у Дениса осталось 7 банок"}),
    ("Кит — одно из самых больших животных.",
     {"subject": "кит", "predicate_complement": "одно из самых больших животных"}),
    ("В городе есть магазин с мебелью.", {"subject": "магазин с мебелью"}),
])
def test_a_line_is_understood_in_any_order_that_tells_the_same(line, told):
    (found,) = _read(line)
    assert told.items() <= found.items()


@pytest.mark.parametrize("line, qualities", [
    ("Суп вкусный, но холодный.", ["вкусный", "холодный"]),
    ("Врачи внимательные и вежливые.", ["внимательные", "вежливые"]),
    ("Комната светлая, тёплая и чистая.", ["светлая", "тёплая", "чистая"]),
])
def test_each_quality_is_told(line, qualities):
    assert [t["predicate_complement"] for t in _read(line)] == qualities


def test_two_things_are_told_of_each_and_people_together():
    assert [t["subject"] for t in _read("Собор и ратуша возводились на площади.")] == [
        "собор", "ратуша"]
    assert _read("Коля и Оля поженились.") == []  # (the two of them, and not each)
    assert {t["doing"] for t in _read("Собор и ратуша стоят на площади.")} == {"стоять"}


@pytest.mark.parametrize("line", ["Мать дочь любит.", "Суп не вкусный и не горячий, а какой."])
def test_where_the_forms_do_not_tell_nothing_is_moved(line):
    assert not [t for t in _read(line) if t["sure"]]


def test_off_the_order_stays(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LOOSE", "0")
    assert _read("Нам денег не хватает.") == []
