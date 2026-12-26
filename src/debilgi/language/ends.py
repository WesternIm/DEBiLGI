"""The ends of a row and its middle (``DEBILGI_THOUGHT_SCENE``): «Что внизу?», «Кто последний?»,
«Что между стулом и окном?», «Что южнее всего?».

The scene is the one of ``stands``. What a question of it means is seen in a lesson of told rows
with who it was (``DEBILGI_ENDS_LESSON``): how that one stands to all the others, or to the two
named. No word of a question and no way of standing is in the code; a word that is itself a way of
standing («южнее») asks for that way, whichever it is.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

from debilgi.language import stands, thinking
from debilgi.language.stands import Endpoint, Stand, Way

ENV_LESSON = "DEBILGI_ENDS_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_ITSELF = "*"  # the way named in the question
_BETWEEN, _MIDDLE = "between", "middle"
_BACK = 30
_WORD = re.compile(r"[^\W\d_]+")


def _may_be(word: str) -> set[str]:
    """What a word may be of: «выше» is a word of its own, and of «высокий» as well."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.scales import _quality

    return {word, *(_quality(r.lemma) for r in DEFAULT_MORPHOLOGY.parse_word(word))}


def _lemmas(line: str) -> list[str]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    found = []
    for word in _WORD.findall(line.casefold()):
        read = DEFAULT_MORPHOLOGY.best(word)
        found.append(word if read is None else read.lemma)
    return found


def read_told(line: str) -> tuple:
    """A told line, with a word nobody met before heard as what its place asks for."""
    from debilgi.language import new_words
    from debilgi.language.own_talk import taking
    from debilgi.language.semantic_graph import read_thoughts

    def read(said: str) -> tuple:
        return read_thoughts(said, perspective="other", freely=False)

    if not (taken := new_words.meant(line, read)):
        return read_thoughts(line, perspective="other")
    with taking(taken):
        return read_thoughts(line, perspective="other")


def _scene(lines: Sequence[str], known) -> tuple[dict[Stand, tuple], list[Endpoint], dict]:
    """All that is so of the things told of, their names, and the things."""
    from debilgi.language.aftermath import lived_through
    from debilgi.language.unread_parts import sentences_of

    facts = tuple(t for line in lines for s in sentences_of(line) if not s.endswith("?")
                  for t in read_told(s)
                  if t.clause_kind == "statement")
    told, things, _ = stands._told(lived_through(facts), known)
    return known.follows(told), list(things), things


def _unheard(lines: Sequence[str], ways: set[Way]) -> bool:
    """Whether a line tells of standing so, and of which things was not understood: then who is
    last is not known either."""
    from debilgi.language.unread_parts import sentences_of

    words = {w for way in ways for w in way.word.split()}
    return any(not s.endswith("?") and any(
        words & _may_be(w) for w in _WORD.findall(s.casefold())) and not any(
        stands.stand_of(t) for t in read_told(s))
        for line in lines for s in sentences_of(line))


def _ways(found, one: Endpoint, others: Sequence[Endpoint]) -> set[Way]:
    """The ways one thing stands to each of the others."""
    each = [{s.way for s in found if s.so and s.one == one and s.other == other}
            for other in others]
    return set.intersection(*each) if each else set()


def _named(lemmas: Sequence[str], things: Sequence[Endpoint]) -> list[Endpoint]:
    words = set(lemmas)
    return [t for t in things if {w for part in stands.name_words(t) for w in part.split()} <= words]


def _asked(line: str, things: Sequence[Endpoint],
           known) -> tuple[frozenset[str], list[Endpoint], Way | None]:
    """The words of a question that tell which place in the row it asks for; the things it names;
    the way of standing it names."""
    lemmas = _lemmas(line)
    named = _named(lemmas, things)
    way = None
    for at, word in enumerate(_WORD.findall(line.casefold())):
        may_be = _may_be(word)
        if way is None and (way := next((w for w in sorted(known.ways, key=str) if (
                w.role == "comparison" and w.word in may_be)), None)) is not None:
            lemmas[at] = way.word
    doings = {w.doing for w in known.ways}
    names = {word for t in named for part in stands.name_words(t) for word in part.split()}
    rest = {_ITSELF if way and w == way.word else w for w in lemmas
            if w not in {"что", "кто", "самый"} | doings and w not in names}
    return frozenset(rest), named, way


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "ends.txt"


def lesson():
    rows, path = stands.lesson(), lesson_path()
    if rows is None:
        return None
    try:
        return _learnt(path, path.stat().st_mtime_ns, rows)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int, known) -> dict[frozenset[str], object]:
    """The words of a question → the ways the one asked for stands to all others, or ``between``,
    ``middle``."""
    seen: dict = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        told, asked, who = (part.strip() for part in line.split("|"))
        found, things, _ = _scene([told], known)
        one = next(iter(_named(_lemmas(who), things)), None)
        if one is None:
            continue
        words, named, way = _asked(asked, things, known)
        others = [t for t in things if t != one]
        if way is not None and way in _ways(found, one, others):
            seen[words].append(_ITSELF)
        elif len(named) == 2:
            seen[words].append(_BETWEEN if one in _between(found, named, things) else None)
        elif ways := _ways(found, one, others):
            seen[words].append(frozenset(ways))
        else:
            seen[words].append(_MIDDLE if one == _middle(found, things) else None)
    learnt = {}
    for words, each in seen.items():
        if all(isinstance(one, frozenset) for one in each):
            learnt[words] = frozenset.intersection(*each)
        elif len(set(each)) == 1 and each[0]:
            learnt[words] = each[0]
    return learnt


def _between(found, named: Sequence[Endpoint], things: Sequence[Endpoint]) -> list[Endpoint]:
    """What stands to one of the two the way the other stands to it."""
    one, other = named
    return [t for t in things if t not in named and any(
        Stand(s.way, t, there) in found for s in found if s.so and s.other == t and s.one in named
        for there in named if there != s.one)]


def _middle(found, things: Sequence[Endpoint]) -> Endpoint | None:
    """The one with as many before it as after it, in a row where each has its place."""
    for way in {s.way for s in found if s.so}:
        after = {t: sum(Stand(way, t, other) in found for other in things) for t in things}
        if len(things) % 2 and sorted(after.values()) == list(range(len(things))):
            return next(t for t, n in after.items() if n == len(things) // 2)
    return None


def _by_another(line: str, told: Sequence[str], known) -> str | None:
    """«Где аптека?», and all that was told is «Аптека севернее парка.»: then that is where.
    Nothing where the place itself was told."""
    lemmas = _lemmas(line)
    if "где" not in lemmas or len(set(lemmas) - {"где"} - {w.doing for w in known.ways}) != 1:
        return None
    from debilgi.language.aftermath import lived_through
    from debilgi.language.unread_parts import sentences_of

    last, facts = None, ()
    for said in (s for one in told[-_BACK:] for s in sentences_of(one) if not s.endswith("?")):
        facts += (read := read_told(said))
        for got in map(stands.stand_of, read):
            if got is None or not got[0].so or not _named(lemmas, [got[0].one]):
                continue
            # (only what stands or lies so: «Петя выше Васи» tells how tall he is, not where)
            last = said if got[0].way.doing != "быть" else last
    if last is None or any(got[0].way.role != "comparison" and _named(lemmas, [got[0].one])
                           for t in lived_through(facts) if (got := stands.stand_of(t))):
        return None
    return f"{last.rstrip('.! ')}."


def answered(asked: str, before: Sequence[str]) -> str | None:
    """Who stands there, said as the question has it; nothing where the row does not show it."""
    known, learnt = stands.lesson() if stands.enabled() else None, None
    if known is None or "?" not in asked or (learnt := lesson()) is None:
        return None
    from debilgi.language.unread_parts import sentences_of

    *told, line = sentences_of(asked)
    if not {"что", "кто"} & set(_lemmas(line)):
        return _by_another(line, [*before, *told], known)
    words, _, way = _asked(line, (), known)
    loose = {w for one in learnt for w in one}
    if not words & loose:  # (cheap: nothing of a row is asked)
        return None
    found, things, said = _scene([*before[-_BACK:], *told], known)
    words, named, way = _asked(line, things, known)
    if (place := learnt.get(words)) is None or len(things) < 2:
        return None
    if place == _BETWEEN:
        who = _between(found, named, things) if len(named) == 2 else []
    elif place == _MIDDLE:
        who = [one] if (one := _middle(found, things)) else []
    else:
        ways = {way} if place == _ITSELF else place
        rows = {t for s in found if s.so and s.way in ways for t in (s.one, s.other)}
        rows = set(named) or rows  # («Что выше, чашка или стол?»: only these two)
        who = [t for t in rows if ways & _ways(found, t, [o for o in rows if o != t])]
        if who and _unheard([*before[-_BACK:], *told], {
                s.way for s in found if {s.one, s.other} & rows and s.way.role == "comparison"}
                | ways):
            return None
    if not who or len(who) > 1 and place != _BETWEEN:
        return None
    names = [_its_name(said[one]) for one in who]
    if named and place == _ITSELF:
        line = line.split(",")[0]  # («Чашка выше.»: not «чашка выше, чашка или стол»)
    return _as_asked(line, names[0]) if len(names) == 1 else (
        f"{', '.join(names[:-1])} и {names[-1]}.")


def _its_name(thing) -> str:
    from debilgi.language.aftermath import Place, _put
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    named = _put(thing, Place("", None, None, "nominative"))
    read = DEFAULT_MORPHOLOGY.best(thing.head.lemma)
    large = read is not None and "Name" in read.grammemes
    return " ".join((*(m.surface for m in named.modifiers), named.head.surface.capitalize()
                     if large else named.head.surface, *(m.surface for m in named.postmodifiers)))


def _as_asked(line: str, name: str) -> str:
    said = re.sub(r"^\W*(что|кто)\b", name, line.strip().rstrip("? "), count=1, flags=re.I)
    return said[:1].upper() + said[1:] + "."


__all__ = ["answered", "lesson"]
