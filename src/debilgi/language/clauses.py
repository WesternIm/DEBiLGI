"""A long line is taken piece by piece where words of it were left over (``DEBILGI_THOUGHT_LOOSE``).

One who reads a long line does not hold it whole: each doing is taken with what stands round it, and
who did the one before goes over to the next. The places to part it are where a comma, a dash, a
semicolon or a joining word stands and there is a doing on both sides. The judge is the reading
itself: a piece is taken only where it is read, and the line stays as it was read whole unless
clearly more of it finds a place.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache

from debilgi.language import commas

BY_CLAUSES = "by_clauses"
_MORE = 2                                  # words more it has to take in
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_SMALL = {"preposition", "conjunction", "particle", "pronoun", "interjection"}
_CUT = re.compile(r"\s*[,;:]\s*(?:[—–-]\s+)?|\s+[—–-]\s+|\s+(?=(?:и|а|но|да|или)\s)", re.IGNORECASE)
_SUPPOSED = re.compile(r"(?i)\b(?:если|кабы|бы|б)\b")
_LEAD = re.compile(r"^(?:(?:и|а|но|да|или|зато|однако|вот|ну|тут|так|то)\s+)+", re.IGNORECASE)


@lru_cache(maxsize=20000)
def _tensed(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    best = DEFAULT_MORPHOLOGY.best(word)
    return best is not None and best.part_of_speech == "verb" and bool(best.tense)


def _does(piece: str) -> bool:
    """A doing in a form that has a doer (not «делать», not «делая»)."""
    return any(_tensed(w.casefold()) for w in _WORD.findall(piece))


def _share_a_thing(one: str, other: str) -> bool:
    """«написал и издал книгу»: what the first is done to stands after the second."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    before, after = _WORD.findall(one.casefold()), _WORD.findall(_LEAD.sub("", other).casefold())
    return bool(before and after) and _tensed(before[-1]) and _tensed(after[0]) and (
        "tran" in DEFAULT_MORPHOLOGY.best(before[-1]).grammemes)


def pieces(text: str) -> list[str]:
    """The line cut where a doing stands on both sides; what has none stays with its neighbour."""
    out: list[tuple[int, int]] = []
    at = 0
    for start, end in [*(m.span() for m in _CUT.finditer(text)), (len(text), len(text))]:
        if start < at:
            continue
        if out and (not (_does(text[at:start]) and _does(text[out[-1][0]:out[-1][1]])) or
                    _share_a_thing(text[out[-1][0]:out[-1][1]], text[at:start])):
            out[-1] = (out[-1][0], start)
        else:
            out.append((at, start))
        at = end
    return [text[a:b].strip() for a, b in out if text[a:b].strip()]


def _freed(piece: str) -> str | None:
    """The piece without the word that ties it to the rest; nothing where it is no fact by itself
    («если …», «чтобы …», «который …»)."""
    from debilgi.language.structured_utterance import _SUBORDINATE_MARKERS
    from debilgi.language.told_text import answers

    bare = _LEAD.sub("", piece)
    first, _, rest = bare.partition(" ")
    lead = first.casefold()
    if lead in _SUBORDINATE_MARKERS or commas._kind(lead)[0] == "conjunction":
        return rest if rest and answers(lead) in {"когда", "почему"} else None
    if lead.startswith("котор") or re.match(r"(?i)\w{1,4}\s+котор", bare):
        return None
    return bare


def taken_apart(text: str, thoughts, read: Callable) -> tuple:
    """The thoughts of the line with what its pieces, read one by one, tell besides."""
    from debilgi.language.left_out import SAME_DOER, _does_as, _done_to, _may_do
    from debilgi.language.structured_utterance import analyze_structured_utterance

    said = text.strip()
    if re.search(r"[?\n\"]|[.!…]\s+\S", said) or not (
            len(_lost(said, thoughts)) >= _MORE or _left(said, thoughts)):
        return ()
    if _SUPPOSED.search(said):
        return ()  # (what would be so if something else were is no fact by itself)
    parts = pieces(said.rstrip(" .!…"))
    if len(parts) < 2:
        return ()
    found, who = [], None
    for part in parts:
        piece = _freed(part)
        if piece is None:  # (no fact by itself, yet it may tell who the rest is about)
            who = _named_in(part, read) or who
            continue
        tokens = analyze_structured_utterance(piece).tokens
        doing = next((t for t in tokens if _tensed(t.surface.casefold())), None)
        if doing is None:
            continue
        form = dict(doing.grammatical_features)
        others = [t for before, t in zip((None, *tokens), tokens, strict=False) if _may_do(t, form)
                  and t.lemma != "что" and not (
                      before is not None and before.part_of_speech == "preposition")]
        if len(others) == 1 and "tran" in doing.grammemes and _done_to(others[0]) and (
                others[0].index > doing.index):
            others = []
        carried = who is not None and not others and _does_as(who, form)
        line = f"{who.head.surface} {piece}" if carried else piece
        told = read(f"{line[:1].upper()}{line[1:]}.")
        told = tuple(t for t in told or () if t.clause_kind == "statement")
        if not told:
            who = None if others else who
            continue
        own = set(_WORD.findall(piece.casefold())) & {"я", "ты", "мы", "вы"}
        if who is None and found and not own and any(
                d.role == "subject" and d.argument.head.lemma in {"я", "ты"}
                for t in told for d in t.dependencies):
            continue
        found += [replace(t, evidence=(*t.evidence, BY_CLAUSES, *((SAME_DOER,) if carried else ())))
                  for t in told]
        doer = _doers(told, line)
        who = doer[-1] if doer else who
    # what the pieces did not give stays as the whole line gave it
    told = {t.predicate.surface.casefold(): t for t in found}
    for t in thoughts:
        if t.clause_kind != "statement" and t.predicate.surface.casefold() in told:
            continue
        held = told.get(t.predicate.surface.casefold())
        if held is None:
            found.append(t)
        elif _sure(t) and not _sure(held):
            found = [t if one is held else one for one in found]
    if len(_lost(said, thoughts)) - len(_lost(said, found)) < _MORE and not (
            _left(said, thoughts) - _left(said, found)):
        return ()
    low = said.casefold()
    return tuple(sorted(found, key=lambda t: low.find(t.predicate.surface.casefold())))


def _lost(text: str, thoughts) -> set[str]:
    """The words of the line that carry sense and that no thought holds."""
    held = {w for t in thoughts for one in (t.predicate, *(x for d in t.dependencies if (
        d.role != "unread") for x in (d.argument.head, *d.argument.modifiers,
                                      *d.argument.postmodifiers)))
            for w in _WORD.findall(one.surface.casefold())}
    return {w for w in _WORD.findall(text.casefold())
            if commas._kind(w)[0] not in _SMALL and commas._kind(w)[0] != "adverb"} - held


def _left(text: str, thoughts) -> set[str]:
    """The doings among them."""
    return {w for w in _lost(text, thoughts) if _tensed(w)}


def _doers(told, line: str) -> list:
    """Those who do it, each named in the line itself."""
    return [d.argument for t in told for d in t.dependencies if d.role == "subject"
            and d.argument.head.surface and d.argument.head.surface.casefold() in line.casefold()]


def _named_in(part: str, read: Callable):
    """Who does it in «как стал граф помирать»: the one is known though the piece is no fact."""
    bare = _LEAD.sub("", part)
    first, _, rest = bare.partition(" ")
    if not rest or first.casefold().startswith("котор") or first.casefold() in {"что", "где", "куда"}:
        return None
    told = read(f"{rest[:1].upper()}{rest[1:]}.")
    doers = _doers(told, rest)
    return doers[-1] if doers else None


def _sure(thought) -> bool:
    return not {"guess", "loose"} & set(thought.evidence) and not any(
        d.role == "unread" for d in thought.dependencies)
