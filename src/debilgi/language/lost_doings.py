"""A doing the reading lost is found again by the ties (``DEBILGI_THOUGHT_LOST_DOINGS``).

What lights it: a line with a doing that stands in no thought of it. What it takes: the learnt ties
(``held_together``), which know what hangs on what and do not mind the order or the commas. What it
gives: for each doing lost, the short line of it and of those that hang on it («Когда
сосед починит крышу, …» → «сосед починит крышу»), read as any line is. What falls without
it: every third «who» and «whom» of a live line of two doings."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

BY_TIES = "by_ties"
_PLAIN = 6  # (words: a line shorter than this has nothing to lose a doing in)
_MOST = 4  # (doings of one line looked for)
_LEADING = frozenset({"conjunction", "mark"})


def _stems(line, up: dict[int, int]) -> dict[int, list[int]]:
    """Each doing → the words that hang on it and on no other doing below it."""
    doings = set(line.doings)
    told: dict[int, list[int]] = {at: [at] for at in line.doings}
    for at, seen in enumerate(line.looks):
        if at in doings or seen.part == "mark":
            continue
        over, steps = up.get(at, -1), 0
        while over >= 0 and over not in doings and steps < len(line.words):
            over, steps = up.get(over, -1), steps + 1
        if over in told and not _parted(line, at, over):
            told[over].append(at)
    return {at: sorted(words) for at, words in told.items()}


def _parted(line, at: int, doing: int) -> bool:
    """«…, то невозможно»: over a mark, past or nearer to another doing, it is not of this one."""
    low, high = sorted((at, doing))
    return any(line.looks[i].part == "mark" for i in range(low + 1, high)) and any(
        low < other < high or other != doing and abs(other - at) < abs(doing - at)
        for other in line.doings)


def _bare(line, up: dict[int, int], at: int, words: Sequence[int]) -> list[int]:
    """The doing with those that hang on it straight and by no preposition: «Письмо принесло
    радость» of a line that is not read whole."""
    ruled = {up.get(i) for i in words if line.looks[i].part == "preposition"}
    return [i for i in words if i == at or up.get(i) == at and i not in ruled and (
        line.looks[i].thing or line.looks[i].part in {"pronoun", "particle"}
        or line.looks[i].doing is not None)]


def _short(line, at: int, words: Sequence[int]) -> str:
    words = list(words)
    while words and words[0] != at and line.looks[words[0]].part in _LEADING:
        words.pop(0)
    return " ".join(line.words[i] for i in words)


def _opened(line, at: int) -> bool:
    """Is there a word before it, back to the mark, that opens a clause («…, который поёт»)?"""
    for back in range(at - 1, -1, -1):
        if line.looks[back].part == "mark":
            return False
        if line.looks[back].part == "conjunction" or line.low[back].startswith("котор"):
            return True
    return False


def found_again(text: str, found: tuple, read: Callable[[str], tuple]) -> tuple:
    """``found`` with the thoughts of the doings that were lost; as it was where none is."""
    from debilgi.language import by_places, held_together, reading_budget
    from debilgi.language.clauses import _SUPPOSED
    from debilgi.language.unread_parts import holding

    line = by_places.seen(text)
    have = {word for t in found for word in t.predicate.surface.casefold().split()}
    lost = [at for at in line.doings if line.low[at] not in have and not (
        at and line.words[at - 1][-1].isdigit())]  # («20 см»: so many of a thing)
    said = [i for i, seen in enumerate(line.looks) if seen.part != "mark"]
    # what is asked, and what would be so if something else were, is for those who read questions
    # and conditions; where they have read nothing it is understood, and is told as no fact
    open_ = "?" in text or bool(_SUPPOSED.search(text))
    if not lost or len(said) < _PLAIN or open_ and found:
        return found  # (a short line is read whole or not at all)
    if any(t.predicate.lemma != "быть" and own and own.isdisjoint(line.low)
           for t in found for own in [set(t.predicate.surface.casefold().split())]):
        return found  # («Чем быстрее едет …, тем …» is understood whole, as a thing said nowhere)
    up = {tie.word: tie.goes_with for tie in held_together.ties(line)}
    stems = _stems(line, up)
    more: list = []
    doings = set(line.doings)
    for at in lost[:_MOST]:
        if len(stems[at]) < 2:
            continue
        # («…, который поёт», «удалось поймать»: what hangs on another doing or is opened by
        # a word is understood, and is not told as a thing that is so)
        told_of_itself = not open_ and up.get(at, -1) not in doings and (
            line.looks[stems[at][0]].part not in _LEADING or stems[at][0] == at) and not (
            _opened(line, at))
        tried = {text.casefold().strip(" .!?")}
        for words in (stems[at], _bare(line, up, at, stems[at])):
            said = _short(line, at, words)
            if len(words) < 2 or said.casefold() in tried:
                continue
            tried.add(said.casefold())
            reading_budget.check()
            thought = next((t for t in read(said) if t.clause_kind != "question" and line.low[
                at] in t.predicate.surface.casefold().split()), None)
            if thought is not None:
                if not told_of_itself:
                    thought = replace(thought, clause_kind="content")
                # (what hangs there and was not read is kept as not understood)
                if left := [line.words[i] for i in stems[at] if i not in words
                            and line.looks[i].part not in _LEADING]:
                    thought = holding(thought, left)
                more.append(replace(thought, evidence=(*thought.evidence, BY_TIES)))
                break
    return (*found, *more) if more else found


__all__ = ["BY_TIES", "found_again"]
