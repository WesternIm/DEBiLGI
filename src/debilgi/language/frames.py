"""What is better depends on what one goes by (``DEBILGI_THOUGHT_FRAMES``).

«Кто лучше?» asks for no quality of the two: it asks to weigh what is known of them, and by what,
somebody has to say. Where all that was told speaks for one, that is the answer; where it speaks
for both, each gets what is told for it, and it is left to the one who asks. «Мне важнее ум» says
what they go by, and from then on that alone counts for them; «Оля сказала, что главное скорость»
says what Olya goes by. A question of a quality itself («Кто быстрее?») is not weighed at all.

Which questions ask to weigh, and how people say what matters to them, is learnt from a lesson of
stories with answers; which quality «скорость» is about, the developers told in plain lines.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.reckoning.measures import _lines, lemma, names

ENV_LESSON = "DEBILGI_FRAMES_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_SENTENCES = re.compile(r"(?<=[.!?])\s+")
_BACK = 12
_ROOT_LONG = 4  # so many letters alike, or the whole of a shorter word, make two words kin


@dataclass(frozen=True)
class Told:
    """«Бублик быстрее Кекса»: the one it speaks for, by what, and over whom."""

    who: str
    quality: str
    how: str  # as it was said: «быстрее»
    whom: str


def _as_written(word: str, story: Sequence[str]) -> str:
    """A line starts with a capital letter anyway: a name is one that is written so inside a line,
    in whatever case, or that the dictionary has as a name."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    inside = [w for line in story for w in _WORD.findall(line)[1:] if _same(w, word)]
    name = inside[-1][:1].isupper() if inside else any(
        r.grammemes & {"Name", "Surn"} for r in DEFAULT_MORPHOLOGY.parse_word(word)[:1])
    return f"{word[:1].upper()}{word[1:]}" if name else word


def compared(line: str) -> Told | None:
    from debilgi.language.scales import read_ordered

    read = read_ordered(line)
    if len(read) != 1 or read[0].clause_kind != "statement" or read[0].negated:
        return None
    roles = {d.role: d.argument for d in read[0].dependencies}
    if set(roles) != {"subject", "predicate_complement", "comparison"} or any(
            a.modifiers or a.postmodifiers for a in roles.values()):
        return None
    how = roles["predicate_complement"].head
    return Told(roles["subject"].head.surface, how.lemma.replace("ё", "е"), how.surface,
                roles["comparison"].head.surface)


def _same(one: str, other: str) -> bool:
    return bool(names(one) & names(other)) or one == other


def _above(told: Sequence[Told]) -> list[Told]:
    """The first by each quality, where every one that is compared by it is below that one."""
    first = []
    for quality in dict.fromkeys(t.quality for t in told):
        of_it = [t for t in told if t.quality == quality]
        tops = [t for t in of_it if not any(_same(t.who, o.whom) for o in of_it)]
        if not tops or any(not _same(t.who, tops[0].who) for t in tops):
            return []  # (nobody is known to be the first)
        first.append(tops[0])
    return first


@dataclass
class Lesson:
    asks: set[str] = field(default_factory=set)  # qualities that are no quality: «лучше»
    requests: set[frozenset[str]] = field(default_factory=set)  # «Что мне взять?»
    leads: set[str] = field(default_factory=set)  # the words that say that something matters
    left_to_you: str = ""

    def matters(self, line: str) -> str | None:
        """What the one who says the line goes by: the one word that is not of saying so."""
        words = [w.casefold() for w in _WORD.findall(line)]
        left = [w for w in words if lemma(w)[0] not in self.leads]
        return left[0] if len(left) == 1 < len(words) else None


def _asked(text: str) -> tuple[str | None, frozenset[str], tuple[str, ...]]:
    """(the quality asked of, the words, the ones it is asked of)"""
    from debilgi.language.scales import read_ordered

    read = [t for t in read_ordered(text) if t.clause_kind == "question"]
    quality, of = None, []
    for t in read:
        roles = {d.role: d.argument.head for d in t.dependencies}
        if how := roles.get("predicate_complement") or roles.get("manner"):
            quality = how.lemma.replace("ё", "е")
        of += [roles[r].surface for r in ("subject", "comparison") if r in roles
               and roles[r].lemma not in {"кто", "что"}]
    return quality, frozenset(lemma(w)[0] for w in _WORD.findall(text)), tuple(dict.fromkeys(of))


def kin(word: str, quality: str, lines: Iterable[str]) -> bool:
    """«ум» is what «умнее» goes by, «скорость» what «быстрее» does, as the developers told."""
    word, name = word.casefold().replace("ё", "е"), lemma(word)[0].replace("ё", "е")
    if name == quality or _quality(word) == quality:
        return True
    stem = name[:-1] if len(name) > 3 and name[-1] in "аяоеьй" else name
    if quality.startswith(stem) or len(os.path.commonprefix((name, quality))) >= _ROOT_LONG:
        return True
    return any(name in (told := [lemma(w)[0] for w in _WORD.findall(line)]) and _quality(
        _WORD.findall(line)[-1]) == quality and told.index(name) < len(told) - 1
        for line in lines)


def _quality(word: str) -> str | None:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return next((r.lemma.replace("ё", "е") for r in DEFAULT_MORPHOLOGY.parse_word(word)
                 if "COMP" in r.grammemes), None)


def _joined(first: Sequence[Told], story: Sequence[str]) -> str:
    groups: dict[str, list[str]] = {}
    for t in first:
        who = next((g for g in groups if _same(g, t.who)), t.who)
        groups.setdefault(who, []).append(t.how)
    said = [f"{_as_written(who, story)} {_row(how)}" for who, how in groups.items()]
    text = ", а ".join((", ".join(said[:-1]), said[-1])) if len(said) > 1 else said[0]
    return f"{text[:1].upper()}{text[1:]}."


def _row(words: Sequence[str]) -> str:
    return " и ".join(filter(None, (", ".join(words[:-1]), words[-1])))


def _weighed(knows: Lesson, story: Sequence[str], of: Sequence[str], lines) -> str | None:
    told = [t for s in story if (t := compared(s))]
    if of:
        told = [t for t in told if all(any(_same(x, o) for o in of) for x in (t.who, t.whom))]
    if not (first := _above(told)):
        return None
    goes_by = next((m for s in reversed(story) if (m := knows.matters(s))), None)
    if goes_by is not None:
        first = [t for t in first if kin(goes_by, t.quality, lines)]
        return _joined(first, story) if first else None
    said = _joined(first, story)
    return said if all(_same(t.who, first[0].who) for t in first) else (
        f"{said} {knows.left_to_you}")


def learn(cases: Iterable[tuple[str, str, str]]) -> Lesson:
    self, cases = Lesson(), list(cases)
    counts: list[set[str]] = []
    for story, question, answer in cases:
        quality, words, _of = _asked(question)
        if answer == "-":
            continue
        if quality is not None:
            self.asks.add(quality)
        else:
            self.requests.add(words)
        told = [t for s in _SENTENCES.split(story) if (t := compared(s))]
        for line in _SENTENCES.split(story):
            if compared(line) is None:
                # (all but the word that the answer goes by)
                counts.append({lemma(w)[0] for w in _WORD.findall(line) if not any(
                    kin(w, t.quality, ()) for t in told)})
        if len({t.who for t in told}) > 1 and all(compared(s) for s in _SENTENCES.split(story)):
            self.left_to_you = _SENTENCES.split(answer)[-1]
    self.leads = set().union(*counts) if counts else set()
    return self


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "frames.txt"


def shipped() -> Path:
    return _ROOT / "books" / "measured" / "qualities.txt"


def lesson() -> tuple[Lesson, tuple[str, ...]] | None:
    paths = lesson_path(), shipped()
    try:
        return _learnt(*paths, *(p.stat().st_mtime_ns for p in paths))
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(asked: Path, told: Path, *_changed: int) -> tuple[Lesson, tuple[str, ...]]:
    return learn(tuple(line.split("|")) for line in _lines(asked)), tuple(_lines(told))


def answered(asked: str, before: Sequence[str] = ()) -> str | None:
    """What was told for each, or for the one that has all of it, or by what matters to them."""
    if "?" not in asked or (held := lesson()) is None:
        return None
    knows, lines = held
    *inside, asked = _SENTENCES.split(asked.strip())
    story = [s for b in (*before[-_BACK:], *inside) for s in _SENTENCES.split(b.strip()) if s]
    quality, words, of = _asked(asked)
    if quality is None and words not in knows.requests or quality is not None and (
            quality not in knows.asks):
        return None
    if any((t := compared(s)) and t.quality in knows.asks for s in story):
        return None  # (it was told who is better: that is for memory to say, and whose word it is)
    return _weighed(knows, story, of, lines)


def why(lines: Sequence[str]) -> str | None:
    """Why the last question was weighed so: what was told, and what they said matters to them."""
    if not lines or (said := answered(lines[-1], lines[:-1])) is None:
        return None
    knows, _told = lesson()
    story = [s for b in lines[-_BACK:-1] for s in _SENTENCES.split(b.strip()) if s]
    said = f"Потому что {_small(said.removesuffix(knows.left_to_you).strip(), story)}"
    by = next((s for s in reversed(story) if knows.matters(s)), None)
    return said if by is None else f"{said} Ты сказал «{by.rstrip('.!')}»."


def _small(text: str, story: Sequence[str]) -> str:
    word = _WORD.match(text)[0]
    return text if _as_written(word.casefold(), story)[:1].isupper() else (
        f"{text[:1].lower()}{text[1:]}")


__all__ = ["Lesson", "answered", "compared", "learn", "lesson", "why"]
