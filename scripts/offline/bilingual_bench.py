"""Two languages, one thought: is what the agent knows its own, or Russian?

Facts are told in Russian or in English and asked in the other. Every word is replaced by the
agent's own concept number on the way in; the agent reasons on concepts alone (as in
``concept_bench``); the answer is put back into the words of the language it was asked in.
English is read and said by ``english_reading`` (a dictionary of English forms, no neural
model); Russian by the agent's usual reader and speaker.

What links «live» and «жить» is only a taught glossary: a person saying which English word is
which Russian one, as the agent would hear it. Without it nothing passes between the languages,
and a word with no pair stays a concept the agent can think of but say only in the language it
heard it in. The case a Russian preposition takes is not given: the agent takes it from how it
read Russian before («в Москве»).

Run: PYTHONPATH=src python scripts/offline/bilingual_bench.py
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace

for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE",
             "CONCEPTS"):
    os.environ.setdefault(f"DEBILGI_THOUGHT_{flag}", "1")

sys.path.insert(0, os.path.dirname(__file__))

from concept_bench import _map  # noqa: E402

from debilgi.language.english_reading import read_english, say_english  # noqa: E402
from debilgi.language.productive_nlg import (  # noqa: E402
    ConceptArgument,
    realize_thought,
)
from debilgi.language.semantic_graph import (  # noqa: E402
    install_binding,
    moves_on_records,
    proposition_key,
    read_thoughts,
)

# the people of the world: one account whatever language they are spoken of in, so the only
# nodes the two webs share from the start
PEOPLE = (("Петя", "Petya"), ("Маша", "Masha"), ("Оля", "Olya"), ("Вася", "Vasya"),
          ("Дима", "Dima"), ("Лена", "Lena"))
# a doing: its Russian and English form and who does it
DOINGS = {
    "drink": ("пьёт", "drinks", "ПМО"), "cook": ("варит", "cooks", "ПВД"),
    "eat": ("ест", "eats", "МВЛ"), "read": ("читает", "reads", "ОДЛ"),
    "write": ("пишет", "writes", "ПОЛ"), "buy": ("покупает", "buys", "МДП"),
    "love": ("любит", "loves", "ВОЛ"), "wash": ("моет", "washes", "ПМЛ"),
    "open": ("открывает", "opens", "ВДО"), "sell": ("продаёт", "sells", "ДЛП"),
    "live": ("живёт в", "lives in", "МОВ"), "work": ("работает в", "works in", "ПВЛ"),
    "walk": ("гуляет в", "walks in", "МДО"), "rest": ("отдыхает в", "rests in", "МВД"),
}
# a thing or a place: its Russian and English words and the doings it takes part in
THINGS = {
    ("кофе", "coffee"): "drink cook buy love", ("чай", "tea"): "drink love sell",
    ("суп", "soup"): "cook eat love", ("хлеб", "bread"): "eat buy sell",
    ("книгу", "the book"): "read write buy sell", ("письмо", "the letter"): "read write open",
    ("окно", "the window"): "wash open sell", ("машину", "the car"): "wash buy sell love",
    ("Москве", "Moscow"): "live work walk", ("Лондоне", "London"): "live walk rest",
    ("Казани", "Kazan"): "work rest live", ("парке", "the park"): "walk rest work",
}
# what each English word in the world is in Russian: only to check the bench, never told
TRUE = {"coffee": "кофе", "tea": "чай", "soup": "суп", "bread": "хлеб", "book": "книга",
        "letter": "письмо", "window": "окно", "car": "машина", "moscow": "москва",
        "london": "лондон", "kazan": "казань",
        # the Russian reader takes «в парке» as of «парка»: the label lands on that node
        "park": "парка", "drink": "пить",
        "cook": "варить", "eat": "есть", "read": "читать", "write": "писать",
        "buy": "покупать", "love": "любить", "wash": "мыть", "open": "открывать",
        "sell": "продавать", "live": "жить", "work": "работать", "walk": "гулять",
        "rest": "отдыхать"}


def world(seed: int = 0, share: float = 1.0, varied: bool = False
          ) -> tuple[list[str], list[str]]:
    """What people said of one world in Russian and, separately, in English: each fact said in
    each language with the chance ``share``, so the two tellings overlap but differ. ``varied``:
    of those who do a thing, each thing has its own two (Петя пьёт кофе, Оля пьёт чай), as in
    life, instead of all of them doing everything."""
    import random

    rng = random.Random(seed)
    letters = {ru[0]: (ru, en) for ru, en in PEOPLE}
    russian, english = [], []
    for index, ((ru_thing, en_thing), doings) in enumerate(THINGS.items()):
        for doing in doings.split():
            ru_verb, en_verb, doers = DOINGS[doing]
            if varied:
                doers = (doers * 2)[index % 3: index % 3 + 2]
            for letter in doers:
                ru_name, en_name = letters[letter]
                if rng.random() < share:
                    russian.append(f"{ru_name} {ru_verb} {ru_thing}")
                if rng.random() < share:
                    english.append(f"{en_name} {en_verb} {en_thing}")
    return russian, english


def labels(russian, english, taught=()) -> dict:
    """English word → Russian word, by the place each stands in its own web (``align_graphs``):
    the people are the only anchors, with any pair the person confirmed (``taught``)."""
    from debilgi.language.semantic_graph import align_graphs, thought_graph

    mine = thought_graph([t for line in russian for t in read(line)[0]])
    theirs = thought_graph([t for line in english for t in read(line)[0]])
    anchors = {en.casefold(): ru.casefold() for ru, en in PEOPLE} | dict(taught)
    matched = align_graphs(theirs, mine, anchors)
    return {en: ru for en, (ru, _) in matched.items()}, (theirs, mine, matched)


class Bindings:
    """Words of two languages ↔ the agent's concept numbers: a Russian word and the English
    word put on the same place in the web are one concept."""

    def __init__(self, pairs=None):
        self.of: dict[tuple[str, str], str] = {}
        self.words: dict[str, dict[str, str]] = {}
        for en, ru in (pairs or {}).items():
            number = self.concept(ru, "ru")
            self.of[(en, "en")] = number
            self.words[number]["en"] = en

    def concept(self, word: str, language: str) -> str:
        if (word, language) not in self.of:
            number = f"c{len(self.words) + 1}"
            self.of[(word, language)] = number
            self.words[number] = {language: word}
        return self.of[(word, language)]

    def word(self, concept: str, language: str) -> str | None:
        return self.words.get(concept, {}).get(language)

    # thinking asks these of concepts; the bench has no word families across languages
    def same_family(self, a, b):
        return a == b

    def kindred(self, a, b):
        return False

    def means(self, concept, primitive):
        from debilgi.language.semantic_graph import _PRIMITIVES
        return self.word(concept, "ru") in _PRIMITIVES[primitive]


def _arguments(value, change):
    """``change`` applied to every argument inside a thought (its preposition is a word too)."""
    from dataclasses import fields, is_dataclass

    if isinstance(value, ConceptArgument):
        return change(value)
    if isinstance(value, tuple):
        return tuple(_arguments(v, change) for v in value)
    if is_dataclass(value) and not isinstance(value, type):
        changes = {f.name: _arguments(getattr(value, f.name), change) for f in fields(value)}
        return replace(value, **changes)
    return value


def to_concepts(thought, language: str, bindings: Bindings):
    """A thought on concept numbers. A preposition is the language's way of marking a role, not
    a thing: the role keeps it, the word goes."""
    def lexeme(x):
        number = bindings.concept(x.lemma, language)
        features = tuple(f for f in x.features if f[0] in {"tense", "number"})
        return replace(x, lemma=number, surface=number, features=features)

    def argument(a):
        return replace(a, preposition=None, grammatical_case=None)
    return _map(_arguments(thought, argument), lexeme)


def heard_marks(lines) -> dict:
    """How each language marked each role in what the agent read: (language, role) → the
    preposition said most, and for Russian (role, preposition) → its case."""
    from collections import Counter

    said: dict = {}
    for line in lines:
        thoughts, language = read(line)
        for t in thoughts:
            for d in t.dependencies:
                if d.argument.preposition:
                    said.setdefault((language, d.role), Counter())[
                        (d.argument.preposition, d.argument.grammatical_case)] += 1
    return {key: counts.most_common(1)[0][0] for key, counts in said.items()}


def to_words(thought, language: str, bindings: Bindings, marks=None):
    """Concepts back into one language's words. A concept with no word there keeps the word it
    has in the other language: the agent knows the thing, not its name here. A role takes the
    preposition (and, in Russian, the case) this language marked it with before."""
    def lexeme(x):
        word = bindings.word(x.lemma, language) or next(
            iter(bindings.words.get(x.lemma, {}).values()), x.lemma)
        return replace(x, lemma=word, surface=word)

    thought = _map(thought, lexeme)
    deps = []
    for dependency in thought.dependencies:
        mark = (marks or {}).get((language, dependency.role))
        if mark and dependency.role not in {"subject", "direct_object"}:
            preposition, case = mark
            dependency = replace(dependency, argument=replace(
                dependency.argument, preposition=preposition,
                grammatical_case=case if language == "ru" else None))
        deps.append(dependency)
    return replace(thought, dependencies=tuple(deps))


def read(line: str):
    """A line in either language, as the agent's thoughts and the language it was in."""
    if any("a" <= c.casefold() <= "z" for c in line):
        return read_english(line), "en"
    return read_thoughts(line, perspective="user"), "ru"


def say(thought, language: str) -> str:
    if language == "en":
        return say_english(thought)
    said = realize_thought(thought)
    return said[0].text if said else ""


def answer(told, question, bindings, heard=()):
    """What the agent answers to ``question`` from what it was ``told``, in the question's
    language, reasoning on concepts only."""
    facts = tuple(to_concepts(t, language, bindings)
                  for line in told for thoughts, language in [read(line)] for t in thoughts
                  if t.clause_kind == "statement")
    asked, language = read(question)
    asked = [to_concepts(t, language, bindings) for t in asked if t.clause_kind == "question"]
    if not asked:
        return "(вопрос не прочитан)"
    before = install_binding(bindings)
    try:
        moves = list(moves_on_records(asked[0], facts))
    finally:
        install_binding(before)
    for kind, thought in moves:
        if kind == "answer":
            return say(to_words(thought, language, bindings, heard_marks([*heard, *told])),
                       language)
    return "(нет ответа)"


def same_thought(russian: str, english: str, bindings) -> bool:
    ru = [proposition_key(to_concepts(t, "ru", bindings)) for t in read(russian)[0]]
    en = [proposition_key(to_concepts(t, "en", bindings)) for t in read(english)[0]]
    return bool(ru) and ru == en


def score(pairs) -> tuple[int, int, int]:
    """(right, wrong, left without a pair) of the world's words."""
    right = sum(pairs.get(en) == ru for en, ru in TRUE.items())
    wrong = sum(en in pairs and pairs[en] != ru for en, ru in TRUE.items())
    return right, wrong, len(TRUE) - right - wrong


def ask_back(seed: int = 0, share: float = 0.6, varied: bool = False):
    """Words left without a pair: the agent asks about its best guess for each («coffee — это
    кофе?»); the person answers as the world is; each yes becomes an anchor, a no is not asked
    again, and the web is matched once more. Returns (asked, yes, pairs before, pairs after)."""
    from debilgi.language.semantic_graph import label_guess

    russian, english = world(seed, share, varied)
    pairs, (theirs, mine, matched) = labels(russian, english)
    nodes = {n for e in theirs for n in (e[0], e[2])}
    asked, taught = [], {}
    for en in sorted(TRUE):
        if en in pairs or en not in nodes:
            continue
        guess = label_guess(theirs, mine, matched, en)
        if guess is None:
            continue
        asked.append(f"{en} — это {guess[0]}?")
        if TRUE[en] == guess[0]:
            taught[en] = guess[0]
    after, _ = labels(russian, english, taught)
    return asked, len(taught), score(pairs), score(after)


def with_events(on: bool, run):
    """``run`` with the web's events (``DEBILGI_THOUGHT_EVENTS``) on or off."""
    before = os.environ.get("DEBILGI_THOUGHT_EVENTS")
    os.environ["DEBILGI_THOUGHT_EVENTS"] = "1" if on else ""
    try:
        return run()
    finally:
        if before is None:
            os.environ.pop("DEBILGI_THOUGHT_EVENTS", None)
        else:
            os.environ["DEBILGI_THOUGHT_EVENTS"] = before


def events_gain(seeds=range(5), share: float = 0.8):
    """In a world where each thing has its own doers: right pairs after asking back, without
    and with events, and the wrong ones with events (all over ``seeds``)."""
    def total(on):
        results = [with_events(on, lambda s=seed: ask_back(s, share, varied=True))
                   for seed in seeds]
        return sum(r[3][0] for r in results), sum(r[3][1] for r in results)
    (without, _), (with_, wrong) = total(False), total(True)
    return without, with_, wrong


RUSSIAN, ENGLISH = world()
PAIRS, _ = labels(RUSSIAN, ENGLISH)
BINDINGS = Bindings(PAIRS)
HEARD = (*RUSSIAN, *ENGLISH)
SMALL, _ = labels(*world(0, 0.4))

CASES = (
    ("все слова мира связаны верно, ошибок нет", lambda: score(PAIRS), (26, 0, 0)),
    ("мало рассказано: часть без пары, но ни одной неверной",
     lambda: score(SMALL)[1] == 0 and score(SMALL)[2] > 0, True),
    ("переспрос: каждое «да» прибавляет пары, ошибок не прибавляется",
     lambda: (lambda r: r[3][0] > r[2][0] and r[3][1] == r[2][1])(ask_back()), True),
    ("события: где каждый делает своё, после переспроса связано больше слов",
     lambda: (lambda g: g[1] > g[0])(events_gain()), True),
    ("одна мысль", lambda: same_thought("Петя пьёт кофе", "Petya drinks coffee", BINDINGS),
     True),
    ("одна мысль: где", lambda: same_thought("Петя живёт в Москве", "Petya lives in Moscow",
                                             BINDINGS), True),
    ("одна мысль: не", lambda: same_thought("Петя не пьёт кофе", "Petya does not drink coffee",
                                            BINDINGS), True),
    ("без ярлыков мысли разные",
     lambda: same_thought("Петя пьёт кофе", "Petya drinks coffee", Bindings()), False),
    ("сказали по-русски, спросили по-английски",
     lambda: answer(["Петя живёт в Москве", "Маша пьёт чай"], "Where does Petya live?",
                    BINDINGS, HEARD), "Petya lives in Moscow."),
    ("сказали по-русски, спросили по-английски: что",
     lambda: answer(["Петя живёт в Москве", "Маша пьёт чай"], "What does Masha drink?",
                    BINDINGS, HEARD), "Masha drinks tea."),
    ("сказали по-английски, спросили по-русски",
     lambda: answer(["Masha lives in London", "Petya drinks coffee"], "где живёт Маша?",
                    BINDINGS, HEARD), "Маша живёт в Лондоне."),
    ("сказали по-английски, спросили по-русски: что",
     lambda: answer(["Masha lives in London", "Petya drinks coffee"], "что пьёт Петя?",
                    BINDINGS, HEARD), "Петя пьёт кофе."),
    ("слово без места в паутине: мысль есть, русского слова нет",
     lambda: answer(["Petya drinks kvass"], "что пьёт Петя?", BINDINGS, HEARD),
     "Петя пьёт kvass."),
)


def main() -> int:
    passed = 0
    for name, run, expected in CASES:
        got = run()
        ok = got == expected
        passed += ok
        note = "" if ok else f" (ждали {expected!r})"
        print(f"{'ok ' if ok else 'НЕТ'} {name}: {got!r}{note}")
    without, with_, wrong = events_gain()
    print(f"события (5 миров, 80% рассказано): верных пар после переспроса без событий "
          f"{without}, с событиями {with_}, неверных с событиями {wrong}")
    asked, yes, before, after = ask_back()
    print(f"переспросов {len(asked)} (например {asked[:2]}), «да» {yes}; "
          f"верно/неверно/без пары до {before}, после {after}")
    print(f"{passed}/{len(CASES)}")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
