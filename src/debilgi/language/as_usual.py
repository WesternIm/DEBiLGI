"""The same said the way it is mostly said (``DEBILGI_THOUGHT_LOOSE``).

People talk in pieces: «Да, приятно пообщались)) мама приехала, буду печь». Where a turn is not
understood as it stands, each piece of it that tells something by itself is read by itself, and a
little word that only opens it («ну», «да», «вот», «зато») is left aside. A piece that hangs on
its neighbour (it opens with «что», «если», «чем», or the next one does) is no piece of its own,
and what is said of another's opinion or on a condition is not told as so.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache

from debilgi.language.loose_reading import _book
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ClauseThought

PIECE = "a_piece"  # (evidence: the rest of the turn was not understood)
_CUT = re.compile(r"\s*(?:[,;:](?!\d)|[.!?…]+(?!\d)|[()]+|(?<!\d)\s[-–—=]+(?=\s)|\n|"
                  r"(?![\s\w.,!?;:()\"'«»%–—-])\S)+\s*")
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
# they tie a piece to its neighbour, so neither is told by itself
_HANGS = frozenset({"что", "чтобы", "чтоб", "если", "когда", "пока", "как", "чем", "хотя", "ли",
                    "который", "где", "куда", "откуда", "кто", "какой", "будто", "якобы", "раз",
                    "или", "либо", "ни", "то", "почему", "зачем", "сколько", "чей", "чё", "шо"})
_KEEP = frozenset({"не", "ни", "нет", "бы", "б", "ли", "пусть", "пускай", "давай", "вряд", "едва",
                   "только", "лишь", "почти", "даже", "неужели", "разве", "будто", "якобы", "это"})
_MOST = 12


@lru_cache(maxsize=4096)
def _best(word: str):
    return DEFAULT_MORPHOLOGY.best(word.casefold())


def _opens_only(word: str) -> bool:
    """A word that only opens what is said («ну», «да», «вот», «а», «зато»)."""
    read = _best(word)
    return read is not None and word.casefold() not in _KEEP | _HANGS and (
        read.part_of_speech in {"interjection", "particle", "conjunction"})


def _bared(piece: str) -> str:
    """The piece without the words that only open it."""
    while (first := _WORD.match(piece)) and _opens_only(first[0]) and piece[first.end():].strip():
        piece = piece[first.end():].lstrip(" ,")
    return piece


def _hangs(piece: str) -> bool:
    words = [w.casefold() for w in _WORD.findall(piece)]
    at = next((w for w in words if not _opens_only(w)), "")
    read = _best(at) if at else None
    return at in _HANGS or (read is not None and read.lemma in _HANGS) or bool(
        {"бы", "б", "ли", "чтобы", "чтоб", "если"} & set(words))


def _only_thinks(piece: str) -> bool:
    """«Думаю, он дома», «Мне кажется, он дома»: a doing that holds an opinion (``holds`` in the
    book: what people put before «что»), and nothing else in the piece."""
    words = [w for w in _WORD.findall(piece) if not _opens_only(w)]
    reads = [r for w in words if (r := _best(w)) is not None]
    holds = (_book() or {}).get("holds", ())
    return len(words) < 4 and any(r.lemma in holds for r in reads) and all(
        r.lemma in holds or r.part_of_speech in {"pronoun", "adverb", "particle"} for r in reads)


def _line(said: str) -> str:
    return f"{said[:1].upper()}{said[1:]}."


def _put_otherwise(piece: str, understood) -> tuple[ClauseThought, ...]:
    """The same with what people leave out put in, or without what they only throw in."""
    words = _WORD.findall(piece)
    small = [w.casefold() for w in words]
    if len(words) > _MOST or " ".join(words) != " ".join(piece.split()):
        return ()
    plain = [w for i, w in enumerate(words) if not i or not (
        (r := _best(w)) is not None and r.part_of_speech == "particle" and small[i] not in (
            _KEEP | _HANGS))]  # («У меня аж два брата»)
    if plain != words and (told := understood(_line(" ".join(plain)))):
        return told
    if small[0] == "есть" and len(words) > 1 and small[1] not in _HANGS and not any(
            (r := _best(w)) is not None and r.part_of_speech in {"verb", "preposition"}
            for w in words[1:]):  # («Есть двое детей»: who has them is not said)
        return tuple(replace(t, evidence=(*t.evidence, "guess"))
                     for t in understood(_line(f"У меня {piece}")))
    at = next((i for i, w in enumerate(words) if (r := _best(w)) is not None
               and r.lemma == "хотеть"), None)
    if at is not None and any(w in {"в", "на", "к", "домой"} for w in small[at + 1:]) and not any(
            "INFN" in r.grammemes for w in words for r in DEFAULT_MORPHOLOGY.parse_word(
                w.casefold())[:1]):  # («Хочу в отпуск»: to get there)
        return understood(_line(" ".join([*words[:at + 1], "попасть", *words[at + 1:]])))
    last = _best(words[-1])
    doing = next((i for i, w in enumerate(words) if (r := _best(w)) is not None
                  and r.part_of_speech == "verb"), None)
    if doing and doing < len(words) - 1 and last is not None and any(
            r.part_of_speech == "adverb" for r in DEFAULT_MORPHOLOGY.parse_word(small[-1])):
        # («Я учился в школе плохо»)
        return understood(_line(" ".join([*words[:doing], small[-1], *words[doing:-1]])))
    return ()


def _shuts(end: str, piece: str, text: str) -> bool:
    """Whether what follows the piece ends a sentence: a full stop, a smile or a picture does."""
    return bool(re.search(r"[.!?…\n]", end)) or ")" in end and "(" not in text or any(
        unicodedata.category(ch) == "So" for ch in end)


def read(text: str, understood: Callable[[str], tuple[ClauseThought, ...]]
         ) -> tuple[ClauseThought, ...]:
    """What the pieces of a turn tell by themselves."""
    pieces, ends, at = [], [], 0
    for cut in _CUT.finditer(text):
        pieces.append(text[at:cut.start()].strip())
        ends.append(cut[0])
        at = cut.end()
    pieces.append(text[at:].strip())
    ends.append("")
    if len(pieces) > _MOST:
        return ()
    told: list[ClauseThought] = []
    tied = False  # to a condition or to someone's opinion told before it in the same sentence
    for n, piece in enumerate(pieces):
        shut = _shuts(ends[n], piece, text)
        here, tied = tied, tied and not shut
        if not piece:
            continue
        if _hangs(piece) or _only_thinks(piece):
            tied = not shut
            continue
        if "?" in ends[n] or here and _WORD.findall(piece)[:1] not in (["но"], ["а"]):
            continue
        after = next(((p, e) for p, e in zip(pieces[n + 1:], ends[n + 1:], strict=True) if p),
                     ("", ""))
        if not shut and (after[0] and _hangs(after[0]) or "?" in after[1] and "," in ends[n]):
            continue
        bare = _bared(piece)
        if len(_WORD.findall(bare)) < 2:
            continue
        found = () if bare == text.strip(" .!") else understood(_line(bare))
        told += found or _put_otherwise(bare, understood)
    whole = len([p for p in pieces if p]) == 1
    return tuple(t if whole else replace(t, evidence=(*t.evidence, PIECE)) for t in told)
