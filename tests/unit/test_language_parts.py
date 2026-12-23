"""Close ways of speaking stay one language with parts inside, found from habits alone."""

import random
from collections import Counter

from debilgi.language.language_clusters import learn_languages

NOUNS = ["casa", "gato", "perro", "libro", "agua", "pan",
         "sol", "luna", "mesa", "silla", "tren", "cielo"]
VERBS = ["come", "bebe", "mira", "tiene", "quiere", "lleva"]
RU_NOUNS = ["кот", "пёс", "дом", "хлеб", "вода", "стол"]
RU_VERBS = ["ест", "пьёт", "видит", "берёт"]


def _talk(rng, kind):
    lines = []
    for _ in range(6):
        a, b, c = (rng.choice(NOUNS) for _ in range(3))
        verb = rng.choice(VERBS)
        if kind == "A":
            lines.append(f"el {a} {verb} la {b} y el {c}")
        elif kind == "B":
            lines.append(f"el {a} {verb} la {b} e el {c} pois")
        else:
            x, y, z = (rng.choice(RU_NOUNS) for _ in range(3))
            lines.append(f"{x} {rng.choice(RU_VERBS)} {y} и {z}")
    return lines


def _learned():
    rng = random.Random(1)
    kinds = ["A"] * 12 + ["B"] * 12 + ["R"] * 12
    rng.shuffle(kinds)
    return learn_languages([_talk(rng, k) for k in kinds]), kinds


def test_two_dialects_are_one_language_with_two_parts():
    languages, kinds = _learned()
    found = {frozenset(Counter(kinds[i] for i in lang.conversations)): lang
             for lang in languages.languages}
    assert set(found) == {frozenset("AB"), frozenset("R")}
    close = found[frozenset("AB")]
    assert close.parts is not None
    parts = {kinds[lang.conversations[0]]: lang for lang in close.parts.languages}
    assert {k: {kinds[i] for i in p.conversations} for k, p in parts.items()} == {
        "A": {"A"}, "B": {"B"}}
    assert set(parts["A"].marks) == {"y"}
    assert set(parts["B"].marks) == {"e", "pois"}
    assert found[frozenset("R")].parts is None


def test_a_line_walks_down_to_its_part_when_its_words_tell():
    languages, kinds = _learned()
    close = next(lang for lang in languages.languages if lang.parts is not None)
    by_kind = {kinds[p.conversations[0]]: p.name for p in close.parts.languages}
    path = languages.path_of_line("el gato come la casa e el sol pois")
    assert [g.language for g in path] == [close.name, by_kind["B"]]
    path = languages.path_of_line("el perro mira la mesa y el pan")
    assert [g.language for g in path] == [close.name, by_kind["A"]]
    assert [g.language for g in languages.path_of_line("кот ест хлеб")][-1] is not None


RU = {"plants": ["Корень этого растения толстый и белый.", "Листья у него длинные, а цветок синий.",
                 "Семена собирают осенью, когда они сухие.", "Это трава растёт у воды в тени.",
                 "Стебель тонкий, на нём много мелких листьев.",
                 "Из корня делают отвар, он горький.",
                 "Цветы открываются утром и закрываются к вечеру.",
                 "Плод круглый и красный, его едят птицы."],
      "baths": ["Женщины сидят в тёплой воде.", "Вода течёт из трубы в большой бассейн.",
                "После бани все пьют чай и отдыхают.", "Пар поднимается, и в комнате жарко.",
                "Она моет руки и вытирает лицо полотенцем.", "В купальне было шумно, но весело.",
                "Мы пришли рано, и вода была ещё холодная.", "Дети прыгают в бассейн и смеются."]}


def test_two_topics_are_no_two_languages() -> None:
    talks = [[line] for lines in RU.values() for line in lines]
    found = learn_languages(talks).languages
    assert len(found[0].conversations) >= 14
    assert len(learn_languages([a + b for a, b in zip(talks[::2], talks[1::2], strict=True)])
               .languages) == 1


def test_topics_that_repeat_their_words_are_not_called_languages_for_sure() -> None:
    herbs = ["The root of the herb is white.", "The leaf of the herb is green.",
             "The flower of the herb is red.", "The root is bitter.",
             "The leaf is long and green.", "The herb grows near water.",
             "The juice of the root is bitter.", "The juice of the leaf is white."]
    baths = ["Women sit in warm water.", "Women bathe in a pool.",
             "Warm water flows into a pool.", "A pipe carries water.",
             "Women wash in warm water.", "Steam comes from a pipe.",
             "Water comes from a hot pipe.", "Women rest by a pool."]
    found = learn_languages([[line] for line in herbs + baths]).languages
    assert not any(language.sure for language in found)


def test_a_language_of_which_little_was_heard_is_not_swallowed() -> None:
    talks = [[line] for lines in RU.values() for line in lines]
    found = learn_languages([*talks, ["The women sit in the warm water."],
                             ["The root of the plant is in the water."]]).languages
    apart = [language for language in found if set(language.conversations) & {16, 17}]
    assert all(set(language.conversations) <= {16, 17} and not language.sure for language in apart)


def test_one_way_of_speaking_is_seldom_parted_by_chance() -> None:
    parted = 0
    for seed in range(20):
        rng = random.Random(100 + seed)
        talks = [_talk(rng, kind)[:3] for kind in "A" * 14 + "R" * 6]
        found = [language for language in learn_languages(talks).languages
                 if min(language.conversations) < 14]
        assert len(found) == 1
        parted += found[0].parts is not None
    assert parted <= 2
