"""«У Веры на 6 бусин больше, чем у Инны», «в 3 раза меньше»: so many, told beside another heap
(``DEBILGI_THOUGHT_NUMBERS``).

The line is read as the same line with a plain amount in it («У Веры 6 бусин»), and the thought
keeps how that amount was meant and beside whose. What such words do to a heap is not here: it is
learnt with the other words of amounts (``reckoning.stories``).
"""

from __future__ import annotations

import re
from dataclasses import replace

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

MEASURE = "measure"
_BY = re.compile(r"(?i)(?<!\w)(на|во?) (сколько|\d+)((?: раза?)?)(?!\w)")
_MORE = re.compile(r"(?i)(?<!\w) ?(больше|меньше)(?!\w)")
_THAN = re.compile(r"(?i),? чем ((?:(?:у|в|на) )?)([а-яё-]+)(?=\s*[.!?]*$)")


def read_measured(line: str, read) -> tuple[ClauseThought, ...]:
    """The one thought of such a line, or ``()``; ``read`` reads a plain line."""
    if (by := _BY.search(line)) is None or len(_MORE.findall(line)) != 1 or (
            len(_BY.findall(line)) != 1) or (by[1].casefold() == "на") == bool(by[3]):
        return ()
    than = _THAN.search(line)
    plain = line[:than.start()] + line[than.end():] if than else line
    how = _MORE.search(plain)
    if how is None or how.start() < by.start():
        return ()
    asks, times = by[2].casefold() == "сколько", bool(by[3])
    many = "сколько" if asks else "5" if times else by[2]  # (in «5 машинок» the thing is of many)
    plain = _MORE.sub("", plain, count=1)
    plain = re.sub(r"\s+", " ", plain[:by.start()] + many + plain[by.end():]).strip()
    found = read(plain[:1].upper() + plain[1:])
    if len(found) != 1 or any(d.role in {"unread", "condition"} for d in found[0].dependencies):
        return ()
    (thought,) = found
    if times and not asks:
        thought = _with_number(thought, "5", by[2])
        if thought is None:
            return ()
    said = f"{'на' if not times else 'в … раз'} {how[1].casefold()}"
    deps = [SemanticDependency(MEASURE, ConceptArgument(ConceptLexeme(said, said, "adverb")))]
    if than:
        if (other := _named(than[2], than[1].strip().casefold())) is None:
            return ()
        deps.append(SemanticDependency("comparison", other))
    return (replace(thought, dependencies=(*thought.dependencies, *deps)),)


def _with_number(thought: ClauseThought, was: str, now: str) -> ClauseThought | None:
    changed = 0

    def put(a: ConceptArgument) -> ConceptArgument:
        nonlocal changed
        if not any(m.surface == was for m in a.modifiers):
            return a
        changed += 1
        return replace(a, modifiers=tuple(
            ConceptLexeme(now, now, "number") if m.surface == was else m for m in a.modifiers),
            head=replace(a.head, features=tuple(
                (k, now if k == "count" else v) for k, v in a.head.features)))

    thought = replace(thought, dependencies=tuple(
        replace(d, argument=put(d.argument)) for d in thought.dependencies))
    return thought if changed == 1 else None


def _named(word: str, preposition: str) -> ConceptArgument | None:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    case = {"у": "genitive", "": "nominative"}.get(preposition, "prepositional")
    fit = [r for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold())
           if r.part_of_speech in {"noun", "pronoun"} and r.case == case]
    if word[:1].isupper():
        fit.sort(key=lambda r: "Name" not in r.grammemes)
    return ConceptArgument(
        ConceptLexeme(fit[0].lemma, word.casefold(), fit[0].part_of_speech, (("case", case),)),
        preposition=preposition or None, grammatical_case=case) if fit else None


def measured(thought: ClauseThought) -> bool:
    return any(d.role == MEASURE for d in thought.dependencies)


def say_measured(thought: ClauseThought, realize) -> tuple:
    """The plain line with the amount put back as it was meant."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.scales import _counted_as

    how = next(d.argument.head.lemma for d in thought.dependencies if d.role == MEASURE)
    than = next((d.argument for d in thought.dependencies if d.role == "comparison"), None)
    plain = replace(thought, dependencies=tuple(
        d for d in thought.dependencies if d.role not in {MEASURE, "comparison"}))
    counted = next((d.argument for d in plain.dependencies if any(
        m.part_of_speech == "number" for m in d.argument.modifiers)), None)
    if counted is None:
        return ()
    many = next(m.surface for m in counted.modifiers if m.part_of_speech == "number")
    word, more = counted.head.surface, how.split()[-1]
    if "раз" in how:
        things = DEFAULT_MORPHOLOGY.inflect(counted.head.lemma, case="genitive", number="plural")
        few = ("genitive", "singular") in _counted_as(many)
        put = f"в {many} {'раза' if few else 'раз'} {more} {things or word}"
    else:
        put = f"на {many} {word} {more}"
    beside = f", чем {than.preposition + ' ' if than.preposition else ''}" + (
        than.head.surface[:1].upper() + than.head.surface[1:] if _is_name(than.head.surface)
        else than.head.surface) if than else ""
    said = []
    for surface in realize(plain):
        text, count = re.subn(rf"(?i)(?<!\w){re.escape(many)} {re.escape(word)}(?!\w)", put,
                              surface.text, count=1)
        if count:
            text = text[:1].upper() + text[1:]
            said.append(replace(surface, text=f"{text.rstrip(' .!?…')}{beside}."))
    return tuple(said)


def _is_name(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return any("Name" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(word)[:2])
