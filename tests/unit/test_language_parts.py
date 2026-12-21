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
