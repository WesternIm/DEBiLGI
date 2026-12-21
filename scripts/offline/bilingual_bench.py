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

# what a person taught: which English word is which Russian one
GLOSSARY = (("жить", "live"), ("пить", "drink"), ("петя", "petya"), ("маша", "masha"),
            ("москва", "moscow"), ("лондон", "london"), ("чай", "tea"), ("кофе", "coffee"),
            ("в", "in"), ("где", "where"), ("что", "what"), ("кто", "who"))


class Bindings:
    """Words of two languages ↔ the agent's concept numbers."""

    def __init__(self, glossary=GLOSSARY):
        self.of: dict[tuple[str, str], str] = {}
        self.words: dict[str, dict[str, str]] = {}
        for ru, en in glossary:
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
    def lexeme(x):
        number = bindings.concept(x.lemma, language)
        features = tuple(f for f in x.features if f[0] in {"tense", "number"})
        return replace(x, lemma=number, surface=number, features=features)

    def argument(a):
        return replace(a, preposition=bindings.concept(a.preposition, language)
                       if a.preposition else None, grammatical_case=None)
    return _map(_arguments(thought, argument), lexeme)


def to_words(thought, language: str, bindings: Bindings, cases=None):
    """Concepts back into one language's words. A concept with no word there keeps the word it
    has in the other language: the agent knows the thing, not its name here. A Russian
    preposition takes the case the agent read it with before, for that role."""
    def lexeme(x):
        word = bindings.word(x.lemma, language) or next(
            iter(bindings.words.get(x.lemma, {}).values()), x.lemma)
        return replace(x, lemma=word, surface=word)

    thought = _map(thought, lexeme)
    deps = []
    for dependency in thought.dependencies:
        argument = dependency.argument
        if argument.preposition:
            word = bindings.word(argument.preposition, language) or argument.preposition
            argument = replace(argument, preposition=word, grammatical_case=(cases or {}).get(
                (dependency.role, word)) if language == "ru" else None)
        deps.append(replace(dependency, argument=argument))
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


def heard_cases(lines) -> dict:
    """(role, preposition) → case, from the Russian the agent read."""
    cases = {}
    for line in lines:
        thoughts, language = read(line)
        if language != "ru":
            continue
        for t in thoughts:
            for d in t.dependencies:
                if d.argument.preposition and d.argument.grammatical_case:
                    cases.setdefault((d.role, d.argument.preposition), d.argument.grammatical_case)
    return cases


def answer(told, question, bindings=None):
    """What the agent answers to ``question`` from what it was ``told``, in the question's
    language, reasoning on concepts only."""
    bindings = bindings or Bindings()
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
            return say(to_words(thought, language, bindings, heard_cases(told)), language)
    return "(нет ответа)"


def same_thought(russian: str, english: str, bindings=None) -> bool:
    bindings = bindings or Bindings()
    ru = [proposition_key(to_concepts(t, "ru", bindings)) for t in read(russian)[0]]
    en = [proposition_key(to_concepts(t, "en", bindings)) for t in read(english)[0]]
    return bool(ru) and ru == en


CASES = (
    ("одна мысль", lambda: same_thought("Петя пьёт кофе", "Petya drinks coffee"), True),
    ("одна мысль: где", lambda: same_thought("Петя живёт в Москве", "Petya lives in Moscow"),
     True),
    ("одна мысль: не", lambda: same_thought("Петя не пьёт кофе", "Petya does not drink coffee"),
     True),
    ("без словаря мысли разные",
     lambda: same_thought("Петя пьёт кофе", "Petya drinks coffee", Bindings(())), False),
    ("сказали по-русски, спросили по-английски",
     lambda: answer(["Петя живёт в Москве", "Маша пьёт чай"], "Where does Petya live?"),
     "Petya lives in Moscow."),
    ("сказали по-русски, спросили по-английски: что",
     lambda: answer(["Петя живёт в Москве", "Маша пьёт чай"], "What does Masha drink?"),
     "Masha drinks tea."),
    ("сказали по-английски, спросили по-русски",
     lambda: answer(["Masha lives in London", "Petya drinks coffee", "Петя живёт в Москве"],
                    "где живёт Маша?"),
     "Маша живёт в Лондоне."),
    ("сказали по-английски, спросили по-русски: что",
     lambda: answer(["Masha lives in London", "Petya drinks coffee"], "что пьёт Петя?"),
     "Петя пьёт кофе."),
    ("слово без пары: мысль есть, русского слова нет",
     lambda: answer(["Petya drinks kvass"], "что пьёт Петя?"), "Петя пьёт kvass."),
)


def main() -> int:
    passed = 0
    for name, run, expected in CASES:
        got = run()
        ok = got == expected
        passed += ok
        note = "" if ok else f" (ждали {expected!r})"
        print(f"{'ok ' if ok else 'НЕТ'} {name}: {got!r}{note}")
    print(f"{passed}/{len(CASES)}")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
