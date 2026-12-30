"""«Взяли ли крепость?»: the line that tells of it is found, and it is seen whether just what is
asked of is denied there.

What is asked of stands before «ли». In the line it is the same word, or one people ask of it by
(``whole_piece._goes``). It is denied where a denying word goes with it in the tree of the line, or
has grown together with it («неодинаковы»). Denied near by but not itself («не всегда является»),
neither is said.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from debilgi.language import pointed
from debilgi.language.learnt_reader import near, seen

_DENIES, _DOUBTS = frozenset({"не", "нет", "ни"}), frozenset({"вряд", "едва"})
_COVER = 0.3  # so much of the question stands in the line (of 300 talks of something else, none)
# (of 126 live questions, 85 were answered: «нет» right 57 times of 57, «да» 23 of 28)
YES, NO = 0.8, 0.95
_ALIKE, _GROWN, _BY = 0.2, 0.5, 4


class Said(NamedTuple):
    line: int
    text: str
    trust: float


def asked_of(question: str) -> tuple[int, str]:
    """Where «ли» stands and the word before it."""
    low = seen(question).low
    at = low.index("ли") if "ли" in low else 0
    return at, low[at - 1] if at else ""


def answered(question: str, lines: Sequence[str]) -> Said | None:
    from debilgi.language import whole_piece

    at, of = asked_of(question)
    if not at or not (marks := pointed.marks(question, lines, least=1)):
        return None
    best = max(range(len(lines)), key=marks.__getitem__)
    if marks[best] < _COVER:
        return None
    line = seen(lines[best])
    low = line.low
    grown = max((whole_piece._goes(of, w[2:]) for w in low if w.startswith("не") and len(w) > 5),
                default=0.0)
    found = _being(question, at, low) if _is_being(of) else max(
        ((g, i) for i, w in enumerate(low) if (g := whole_piece._goes(of, w)) > _ALIKE),
        default=None)
    if grown > _GROWN and (found is None or grown >= found[0]):
        return Said(best, "нет", NO)
    if found is None:
        return None
    here = found[1]
    onto = whole_piece.tied(line.text, line.spans)
    if any(w in _DENIES and (i in (here - 1, here) or onto.get(i) == here)
           for i, w in enumerate(low)):
        return Said(best, "нет", NO)
    if any(w in _DENIES | _DOUBTS for w in low[max(0, here - _BY):here + _BY + 1]):
        return None
    return Said(best, "да", YES)


def _is_being(word: str) -> bool:
    return word == "есть" or pointed._lemma(word)[0] == "быть"


def _being(question: str, at: int, low: Sequence[str]) -> tuple[float, int] | None:
    """«Есть ли общины?»: the word of being that stands by what is asked of."""
    asked = seen(question)
    named = [w for i, w in enumerate(asked.low) if i > at and asked.says(i) and len(w) > 3]
    by = [i for i, w in enumerate(low) if any(near(w, n) for n in named)]
    return max(((1.0, i) for i, w in enumerate(low) if (w == "нет" or _is_being(w))
                and by and min(abs(i - j) for j in by) <= _BY), default=None)


__all__ = ["Said", "answered", "asked_of"]
