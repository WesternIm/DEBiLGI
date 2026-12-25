"""What stands in the instrumental has a place of its own in a thought (with ``own_word``).

«Мама режет хлеб ножом», «Наша группа называет себя волками»: with what, or as whom, only the
doing tells, and no doings are listed here; the form alone gives the place. So it can be asked
about («Чем мама режет хлеб?», «Кем называет себя ваша группа?»), and a line that has such a word
beside what the reader knows how to read is not lost for it («Кто режет хлеб ножом?»).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

BY = "instrumental"
_ASKED = {"чем": "что", "кем": "кто"}
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


def _reads(word: str):
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return DEFAULT_MORPHOLOGY.parse_word(word.casefold())


def as_argument(piece: str, by: bool = False) -> ConceptArgument | None:
    """«острым ножом» → the thing it is, in the instrumental, with what it is like. ``by``: it
    follows what was done to something, so a word with one form is by whom («отмечено куро»)."""
    from debilgi.language.time_spans import tells_time

    words = _WORD.findall(piece)
    if not words or len(words) > 3 or " ".join(words) != piece.strip():
        return None
    first = _reads(words[-1])
    head = next((r for r in first if r.part_of_speech == "noun" and r.case == "instrumental"), None)
    one_form = by and len({r.case for r in first if r.lemma == words[-1].casefold()}) > 5
    if head is None or first[0].part_of_speech not in {
            "noun", "adjective"} or not one_form and any(
            r.score >= head.score and "Pltm" not in r.grammemes and (
                r.part_of_speech == "adverb" or r.case and r.case != "instrumental")
            for r in first) or head.lemma == "время" or tells_time(
                    words[-1].casefold()):
        return None  # («вечером», «верхом»; «сто раз», which may stand in any case)
    like = []
    for word in words[:-1]:
        quality = next((r for r in _reads(word) if r.part_of_speech == "adjective" and (
            r.case, r.number) == ("instrumental", head.number) and (
                head.number == "plural" or r.gender in {None, head.gender})), None)
        if quality is None:
            return None
        like.append(ConceptLexeme(quality.lemma, word, "adjective", (
            ("case", "instrumental"), ("number", head.number))))
    return ConceptArgument(ConceptLexeme(head.lemma, words[-1], "noun", tuple(
        (name, value) for name, value in (
            ("animacy", head.animacy), ("case", "instrumental"), ("gender", head.gender),
            ("number", head.number)) if value)), tuple(like), grammatical_case="instrumental")


def the_more(line: str) -> bool:
    """«Чем раньше, тем лучше»: how two measures go together, and no «чем» of a tool."""
    words = _WORD.findall(line.casefold())
    return words[:1] == ["чем"] and "тем" in words[2:] and any(
        "COMP" in r.grammemes for r in _reads(words[1]))


def placed(thoughts: tuple[ClauseThought, ...]) -> tuple[ClauseThought, ...]:
    """The pieces kept unread that stand in the instrumental, each put in its place."""
    def put(d: SemanticDependency, thought: ClauseThought) -> SemanticDependency:
        if d.role != "unread" or not is_done(thought) and (
                thought.predicate_class != "lexical" or (
                thought.predicate.lemma == "быть")):  # («она была лётчицей» is who she was)
            return d
        found = as_argument(d.argument.head.surface)
        return d if found is None else replace(d, role=_place(thought), argument=found)

    def with_what(t: ClauseThought) -> ClauseThought:
        """«Чем режет мама?»: with what, and not what is cut."""
        if t.focus_role != "direct_object" or not any(
                d.role == "direct_object" and d.argument.grammatical_case == "instrumental"
                for d in t.dependencies):
            return t
        rest = tuple(d for d in t.dependencies if d.role != "direct_object")
        role = _place(replace(t, dependencies=rest))
        return replace(t, focus_role=role, dependencies=tuple(
            replace(d, role=role) if d.role == "direct_object" else d for d in t.dependencies))

    thoughts = tuple(map(with_what, thoughts))
    return tuple(replace(t, dependencies=tuple(put(d, t) for d in t.dependencies))
                 if sum(d.role == "unread" for d in t.dependencies) == 1 else t for t in thoughts)


def is_done(thought: ClauseThought) -> bool:
    """«Мост построен |рабочими|»: told of what it was done to, and by whom has its place."""
    from debilgi.config import thought_asking_enabled

    return thought_asking_enabled() and thought.predicate_class == "copular" and any(
        d.role == "predicate_complement" and d.argument.head.part_of_speech == "participle"
        for d in thought.dependencies)


def _place(thought: ClauseThought) -> str:
    """The reader puts the one thing a doing goes with («пахнет хлебом») where any such stands;
    what is done to something may leave that unsaid («кормит грудью»)."""
    from debilgi.language.soundness import _takes

    if is_done(thought):
        return BY
    doing = next((d.argument.head for d in thought.dependencies if d.role == "action_complement"),
                 thought.predicate)
    return BY if _takes(doing) or any(
        d.role == "direct_object" for d in thought.dependencies) else "direct_object"


def read(line: str, whole: Callable[[str], tuple]) -> tuple[ClauseThought, ...]:
    """A line that was not read, without its word in the instrumental, and that put back."""
    words = list(_WORD.finditer(line))
    of = range(len(words))
    if line.count(",") == 1 and re.match(r"(?i)\s*если\s", line):
        # («Если принесли хлеб, стол накрыт скатертью»: it is looked for in what follows)
        of = [n for n in of if words[n].start() > line.index(",")]
    elif "," in line:
        return ()
    if len(of) < 3:
        return ()
    opens = words[0].group().casefold()
    if opens in _ASKED:
        if not line.rstrip().endswith("?"):
            return ()
        rest = line[words[0].end():].strip()
        done = words[1].group()
        if any("PRTS" in r.grammemes for r in _reads(done)[:1]):
            # («Кем построен мост?» is asked of «мост построен»)
            rest = f"{line[words[1].end():].strip(' ?')} {done}?"
        found = _alone(whole(rest[:1].upper() + rest[1:]))
        if found is None or found.clause_kind != "question" or found.focus_role is not None:
            return ()
        asked = ConceptArgument(ConceptLexeme(_ASKED[opens], opens, "pronoun", (
            ("case", "instrumental"),)), grammatical_case="instrumental")
        return (replace(found, focus_role=_place(found), dependencies=(
            *found.dependencies, SemanticDependency(_place(found), asked))),)
    could = []
    for size in (3, 2, 1):
        for at in range(len(words) - size, of[0], -1):
            start, end = words[at].start(), words[at + size - 1].end()
            before = words[at - 1].group().casefold()
            # («сходство с Римом и пирамидами»: it goes with what stands before the «и»)
            if before in {"и", "или"} or any(
                    r.part_of_speech == "preposition" for r in _reads(before)) or (
                    argument := as_argument(line[start:end], any(
                        "PRTS" in r.grammemes for r in _reads(before)[:1]))) is None:
                continue
            could.append((start, end, argument))
    if any(a[1] <= b[0] for a in could for b in could):
        return ()  # (put one of them aside, and the other still stands in the way: ``_alone``)
    for start, end, argument in could:
        found = _alone(whole(re.sub(r"\s+([.!?…])", r"\1", " ".join(
            (line[:start] + line[end:]).split()))))
        if found is not None:
            return (replace(found, dependencies=(
                *found.dependencies, SemanticDependency(_place(found), argument))),)
    return ()


_WE = re.compile(r"(?i)^(мы|вы)\s+(со?)\s+([^\W\d_]+)\s+(?=\S)")


def read_we(line: str, whole: Callable[[str], tuple]) -> tuple[ClauseThought, ...]:
    """«Мы с Димой друзья»: who the other of us is, put back beside what is told of us."""
    if (we := _WE.match(line)) is None or (other := as_argument(we[3])) is None:
        return ()
    found = whole(f"{we[1]} {line[we.end():]}")
    if len(found) != 1 or any(d.argument.preposition for d in found[0].dependencies):
        return ()
    return (replace(found[0], dependencies=(*found[0].dependencies, SemanticDependency(
        "topic", replace(other, preposition=we[2].casefold())))),)


def _alone(found: tuple[ClauseThought, ...]) -> ClauseThought | None:
    """The one thought of a doing that was read, with no such place filled yet."""
    if len(found) != 1 or not is_done(found[0]) and (
            found[0].predicate_class != "lexical" or found[0].predicate.lemma == "быть") or any(
            d.role in {BY, "unread"} or d.argument.grammatical_case == "instrumental" or dict(
                d.argument.head.features).get("case") == "instrumental"
            for d in found[0].dependencies):
        return None
    return found[0]
