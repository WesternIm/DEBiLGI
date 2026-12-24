"""A bare answer set into the question it answers, in the place of the word that asks.

«Когда приедет Тимур?» and «Завтра.» are «Завтра приедет Тимур.»: the line made so is read like any
other, with all the doubts of the reader, so nothing is known here of times, numbers or names."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import replace

from debilgi.language.function_words import QUESTION_WORDS

_ASKS = QUESTION_WORDS | {"сколько"}
_WHY = frozenset({"почему", "зачем", "отчего"})
_SO_AS = re.compile(r"(?i)^чтобы?\s")
_OF_IT = re.compile(r"(?i)^(?:он|она|оно|они)\s")
_BECAUSE = re.compile(r"(?i)^\s*(?:потому\s*,?\s*что|так\s+как|ведь)\s+")


def _parts(question: str) -> tuple[list[str], int] | None:
    """The words of a question and the place of the one word that asks."""
    if len(re.findall(r"[.!?…]+", question.strip())) != 1 or not question.strip().endswith("?"):
        return None
    words = re.sub(r"(?i)^(?:(?:а|ну|и)\s+)+", "", question.strip(" ?")).split()
    asks = [i for i, w in enumerate(words) if w.strip(",").casefold() in _ASKS]
    return (words, asks[0]) if len(asks) == 1 and "," not in question else None


def _line(words: list[str]) -> str:
    said = " ".join(w for w in words if w)
    return said[:1].upper() + said[1:] + "."


def set_in(question: str, answer: str) -> Iterator[str]:
    """The lines a question and a bare answer to it may be together, the likeliest first."""
    if (found := _parts(question)) is None or not (answer := answer.strip(" .!")):
        return
    words, at = found
    before, asks, after = words[:at], words[at].casefold(), words[at + 1:]
    if asks in _WHY:
        if _SO_AS.match(answer):  # («Зачем он уехал?» — «Чтобы учиться.»)
            yield _line([*before, *after])[:-1] + ", " + answer[:1].casefold() + answer[1:] + "."
        return
    if not _a_name(answer.split()[0]):
        answer = answer[:1].casefold() + answer[1:]
    if asks == "сколько":
        yield from _counted(before, answer, after)
    yield _line([*before, answer, *after])
    # («Как зовут кота?» — «Барсик»: «Кота зовут Барсик»)
    yield _line([*before, *after[1:], *after[:1], answer])


def _a_name(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    reads = [r for r in DEFAULT_MORPHOLOGY.parse_word(word) if r.is_known]
    return word[:1] != word[:1].casefold() and (not reads or any(
        {"Name", "Surn", "Patr", "Geox"} & r.grammemes for r in reads))


def small_inside(thought):
    """The thing that opened a bare answer («Мелом.») no longer opens the line it is told in."""
    def small(argument):
        word = argument.head.surface
        return argument if _a_name(word) else replace(argument, head=replace(
            argument.head, surface=word[:1].casefold() + word[1:]))

    return replace(thought, dependencies=tuple(
        replace(d, argument=small(d.argument)) for d in thought.dependencies))


def _counted(before: list[str], answer: str, after: list[str]) -> Iterator[str]:
    """«Сколько у Тимура кошек?» — «Три»: «У Тимура три кошки.»"""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if len(answer.split()) != 1:
        return
    for i, word in enumerate(after):
        many = {"case": "genitive", "number": "plural"}
        for lemma in sorted({r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(word)
                             if r.part_of_speech == "noun" and many.items() <= r.features().items(
                             )}):
            form = _beside(answer)
            one = word if form == many else DEFAULT_MORPHOLOGY.inflect(lemma, **form)
            if one:
                rest = [*before, *after[:i], *after[i + 1:]]
                yield _line([*before, *after[:i], answer, one, *after[i + 1:]])
                yield _line([*rest[1:], *rest[:1], answer, one])


def _beside(number: str) -> dict[str, str]:
    """The form of a thing beside its number: «одна кошка», «три кошки», «пять кошек»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    says = {r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(number)}
    last = int(number[-1]) if number.isdigit() and number[-2:-1] != "1" else None
    if last == 1 or "один" in says:
        return {"case": "nominative", "number": "singular"}
    return {"case": "genitive", "number": "singular" if last in {2, 3, 4} or says & {
        "два", "три", "четыре"} else "plural"}


def set_in_reason(question: str, answer: str) -> str | None:
    """«Почему Тимур плачет?» — «Потому что он упал.», or only «Он упал.»: «Тимур плачет, потому
    что он упал.»"""
    if (found := _parts(question)) is None or found[0][found[1]].casefold() not in _WHY or (
            not _BECAUSE.match(answer) and not _OF_IT.match(answer)):
        return None
    words, at = found
    because = _BECAUSE.sub("", answer).strip(" .!")
    return _line([*words[:at], *words[at + 1:]])[:-1] + ", потому что " + (
        because[:1].casefold() + because[1:] if _OF_IT.match(because) else because) + "."


def answered(question: str, told, answer: str):
    """The thought a bare answer tells, read with its question, or nothing if it answers it not:
    all the question had named is still there, and what is new is of the sort it asked for."""
    from debilgi.language.pragmatics import analyze_pragmatics
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.time_spans import tells_time

    if (found := _parts(question)) is None or analyze_pragmatics(answer).cues:
        return None  # («Привет.» greets)
    asks = found[0][found[1]].casefold()
    had = {d.argument.head.lemma for d in told.dependencies} - _ASKS
    for line in set_in(question, answer):
        read = read_thoughts(line, perspective="user")
        if len(read) != 1 or read[0].clause_kind != "statement" or (
                read[0].predicate.lemma != told.predicate.lemma):
            continue
        said = {d.role: d.argument for d in read[0].dependencies}
        new = {role: a for role, a in said.items() if a.head.lemma not in had}
        if "unread" in said or not had <= {a.head.lemma for a in said.values()}:
            continue
        fits = {
            "когда": set(new) == {"time"} or set(new) == {"manner"} and tells_time(
                new["manner"].head.surface.casefold()),
            "как": set(new) == {"predicate_complement"},
            "сколько": any(m.part_of_speech == "number" or m.surface.isdigit()
                           for a in said.values() for m in a.modifiers),
        } | dict.fromkeys(_WHY, set(new) == {"purpose"})
        if fits.get(asks):
            return read[0]
    return None
