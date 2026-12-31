"""He sets himself the task: whatever way it is put, what is he to find (``DEBILGI_THOUGHT_BOARD``)?

«Найди вес», «вес?», «о весе», «а длина?» have no word that asks, and the readers, taught on
questions, have nothing to look for. What lights it: a message that asks nothing in words, tells
nothing of its own (no one in it does anything), and names a thing that was told of. What it takes:
the message, the texts, the last question. What it gives: the same ask as a question, or two (by
itself, and as the last question with this thing in place of the one asked before), to the board,
which keeps the one that is answered more surely. What falls without it: every such ask is silent.

No list of phrases and none of words for «find»: an order is known by its form, and what it orders
is not used, for there is one thing he can do with what was told.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import lru_cache

_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_MORE = re.compile(r"[.!?…]+[\s)]+\S|\n")
_SHORT = 4  # words of «а у синих китов»
_ASKS = {"masculine": "какой", "feminine": "какая", "neuter": "какое"}


@lru_cache(maxsize=1 << 14)
def _reads(word: str) -> tuple:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return tuple(DEFAULT_MORPHOLOGY.parse_word(word.casefold())[:4])


def _nouns(word: str) -> set[str]:
    return {r.lemma for r in _reads(word)[:2] if r.part_of_speech == "noun"}


def _acts(word: str) -> bool:
    """Someone does something by it («купил», «спит»): it tells, it does not order."""
    first = _reads(word)[:1]
    return bool(first) and first[0].part_of_speech == "verb" and not _orders(word)


def _orders(word: str) -> bool:
    return any(r.part_of_speech == "verb" and r.features().get("mood") == "imperative"
               for r in _reads(word)[:2])


_KINDS = frozenset({"noun", "adjective", "proper_noun"})


@lru_cache(maxsize=256)
def _told_of(text: str) -> frozenset[str]:
    return frozenset(r.lemma for word in _WORD.findall(text) for r in _reads(word)[:2]
                     if r.part_of_speech in _KINDS)


def _tells_new(message: str, words: Sequence, told: frozenset[str]) -> bool:
    """A thing, a quality or a number that was not told yet: he is told it, not asked."""
    return any(sign.isdigit() for sign in message) or any(
        reads[0].part_of_speech in _KINDS and not told & {r.lemma for r in reads}
        for one in words if (reads := _reads(one.group())[:2]))


def _asked_for(word: str) -> str | None:
    """«длину» → «какая длина»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    noun = next((r for r in _reads(word) if r.part_of_speech == "noun"), None)
    if noun is None:
        return None
    many = noun.features().get("number") == "plural"
    form = DEFAULT_MORPHOLOGY.inflect(word.casefold(), case="nominative") or word.casefold()
    asks = "какие" if many else _ASKS.get(noun.features().get("gender"), "какой")
    return f"{asks} {form}"


def set_by(message: str, texts: Sequence[str]) -> tuple[str, ...]:
    """What he is to find, as questions, the likeliest first; none where nothing is asked of him."""
    words = list(_WORD.finditer(message))
    if not words or _MORE.search(message.strip()):
        return ()  # (one ask is one line; who goes on after it tells something)
    ordered = _orders(words[0].group())
    told = frozenset().union(*map(_told_of, texts)) if texts else frozenset()
    before = next((one for one in reversed(texts) if one.rstrip().endswith("?")), None)
    if before is not None and (of_another := _of_another(before, words, message)) is not None:
        return (of_another,)
    if not ordered and (any(_acts(one.group()) for one in words) or not message.rstrip().endswith(
            "?") and _tells_new(message, words, told)):
        return ()
    at = next((i for i, one in enumerate(words) if _nouns(one.group()) & told), None)
    if at is None or (thing := _asked_for(words[at].group())) is None:
        return ()
    rest = message[words[at].end():].strip(" ?.!,")
    found = [f"{thing} {rest}".strip() + "?"]
    if before is not None and not rest and (put := _in_place(before, thing)) is not None:
        found.insert(0, put)
    return tuple(dict.fromkeys(found))


def turned_down(message: str, texts: Sequence[str]) -> tuple[str, int] | None:
    """«Неправильно»: what was asked last, and how many answers to it were turned down by now."""
    if not _turns_down(message):
        return None
    for back, text in enumerate(reversed(texts)):
        if _turns_down(text):
            continue
        rest = texts[:len(texts) - back - 1]
        return (text, back + 1) if text.rstrip().endswith("?") or set_by(text, rest) else None
    return None


def told_only(texts: Sequence[str]) -> list[str]:
    """What was told and asked, without the short asks and refusals: there is nothing in them."""
    return [text for i, text in enumerate(texts) if text.rstrip().endswith("?")
            or len(_WORD.findall(text)) > 2 * _SHORT
            or not _turns_down(text) and not set_by(text, texts[:i])]


@lru_cache(maxsize=1024)
def _turns_down(message: str) -> bool:
    """A few words that take a thing back: «нет», «не то», «неверно» (what is good without its
    «не»), or call it bad. No thing is named in them, else there is more to them than that."""
    from debilgi.language.dialogue_acts import analyze_turn_form

    words = _WORD.findall(message)
    if not words or len(words) > _SHORT or "?" in message or any(
            (r := _reads(one)[:1]) and r[0].part_of_speech in {"noun", "proper_noun"}
            and _said_well(one) for one in words):
        return False
    return any(one.casefold() in {"не", "нет"} or _undone(one) for one in words) or (
        analyze_turn_form(message, addressed=True).kind == "negative_evaluation")


def _said_well(word: str) -> bool:
    from debilgi.language.dialogue_acts import analyze_turn_form

    return analyze_turn_form(word, addressed=True).kind != "negative_evaluation"


def _undone(word: str) -> bool:
    """«Неверно»: it is how something is, with «не» before it."""
    low = word.casefold()
    return low.startswith("не") and len(low) > 5 and _said_well(low[2:]) and any(
        r.part_of_speech in {"adverb", "adjective"} for r in _reads(low[2:]) if r.is_known)


def _in_place(question: str, thing: str) -> str | None:
    """«Какой вес у пингвинов?», «а длина?» → «какая длина у пингвинов?»."""
    words = list(_WORD.finditer(question))
    asks = next((i for i, one in enumerate(words) if any(
        r.lemma in {"какой", "каков", "сколько"} for r in _reads(one.group()))), None)
    if asks is None:
        return None
    noun = next((i for i in range(asks, len(words)) if _nouns(words[i].group())), None)
    if noun is None:
        return None
    rest = question[words[noun].end():]
    if _nouns(thing.split()[-1]) & _told_of(rest):
        return None  # («какой вес у пингвинов?», «пингвины»: it is of them already)
    return question[:words[asks].start()] + thing + rest


def _of_another(question: str, words: Sequence, message: str) -> str | None:
    """«Какой вес у пингвинов?», «а у китов?» → «какой вес у китов?»: the same small word leads."""
    lead = next((i for i, one in enumerate(words[:-1]) if any(
        r.part_of_speech == "preposition" for r in _reads(one.group())[:1])), None)
    if lead is None or lead > 1 or len(words) > _SHORT or not _named(words[-1].group()):
        return None
    asked = list(_WORD.finditer(question))
    small = words[lead].group().casefold()
    at = next((i for i, one in enumerate(asked[:-1]) if one.group().casefold() == small), None)
    if at is None or not _named(asked[at + 1].group()):
        return None
    return question[:asked[at].start()] + message[
        words[lead].start():words[-1].end()] + question[asked[at + 1].end():]


def _named(word: str) -> bool:
    return any(r.part_of_speech in {"noun", "proper_noun", "pronoun"} for r in _reads(word)[:2])


__all__ = ["set_by", "told_only", "turned_down"]
