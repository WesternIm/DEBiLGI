"""One mark for what every script writes in its own way: «？», «؟» and «?» all ask; and what
stands on a letter belongs to its word: «Фи́зика», «بِسْمِ», «हिन्दी» are one word each.

Nothing is listed here: what a mark is, its own name in Unicode says («FULLWIDTH QUESTION MARK»,
«ARABIC COMMA»).  Letters, digits and small raised signs are left as they are: «x²» is not «x2».
"""

from __future__ import annotations

import re
import sys
import unicodedata
from functools import lru_cache
from itertools import groupby

_KINDS = {"QUESTION MARK": "?", "EXCLAMATION MARK": "!", "SEMICOLON": ";", "COLON": ":",
          "COMMA": ",", "FULL STOP": "."}
_OTHER = re.compile(r"[^\w\s\x00-\x7f]")


@lru_cache(maxsize=512)
def _same(mark: str) -> str:
    kind = unicodedata.category(mark)
    if kind[0] not in "PS":
        return mark
    name = unicodedata.name(mark, "")
    if kind == "Po" and "INVERTED" not in name and "DOUBLE" not in name:
        for ending, plain in _KINDS.items():
            if name.endswith(ending):
                return plain
    # a wide or narrow writing of a plain sign: «（», «＋», «＝»
    wide = unicodedata.decomposition(mark).startswith(("<wide>", "<narrow>", "<small>"))
    plain = unicodedata.normalize("NFKC", mark)
    return plain if wide and len(plain) == 1 and plain.isascii() else mark


def same_marks(text: str) -> str:
    return _OTHER.sub(lambda found: _same(found[0]), text)


def _stands_on_letters(code: int) -> bool:
    """The signs that are written on another one, but for those that only make an emoji."""
    return unicodedata.category(chr(code))[0] == "M" and not (
        0xFE00 <= code <= 0xFE0F or 0x20D0 <= code <= 0x20FF)


def _writes(code: int) -> bool:
    """A sign that is no letter to Unicode and is written in lines all the same: the Phaistos
    disc, braille, notes. Writing runs one way, left to right, and an arrow, a star or a heart
    has no way to run; pictures for chats have a place of their own, flags among them. What only
    stands for letters written small or in a ring («㎏») is no writing of its own."""
    sign = chr(code)
    return (unicodedata.category(sign) == "So" and not 0x1F000 <= code <= 0x1FAFF
            and unicodedata.bidirectional(sign) in ("L", "R", "AL")
            and not unicodedata.decomposition(sign))


def _ranges(wanted) -> str:
    signs = (code for code in range(sys.maxunicode + 1) if wanted(code))
    runs = ([code for _, code in run] for _, run in groupby(
        enumerate(signs), lambda pair: pair[1] - pair[0]))
    return "".join(f"{chr(run[0])}-{chr(run[-1])}" for run in runs)


ON_LETTERS = _ranges(_stands_on_letters)  # for a pattern: what may stand on a letter
SIGNS = _ranges(_writes)  # for a pattern: what is written like letters and is none
_ON_LETTERS = re.compile(f"[{ON_LETTERS}]+")
_ON_A_LETTER = re.compile(rf"(?<=\w)[{ON_LETTERS}]+")


def bare(word: str) -> str:
    """The word with nothing on its letters; «й» is a letter, and no «и» with something on it."""
    return _ON_LETTERS.sub("", unicodedata.normalize("NFC", word))


def without_accents(text: str) -> str:
    """The line as it is written where no one shows which vowel is stressed («Фи́зика»). A letter
    written as two signs is put together first («и» and its bow are «й»); the vowels and points
    that Arabic, Hebrew or Hindi write on a letter are no accents and stay."""
    text = unicodedata.normalize("NFC", text)
    return _ON_A_LETTER.sub(lambda found: "".join(
        sign for sign in found[0] if not 214 <= unicodedata.combining(sign) <= 234), text)


# Shared *visible* marks: no grammatical category or learned sound information.
# Kept here so the established marks learner and experiments use the same writing.
_LETTER = rf"[^\W\d_][{ON_LETTERS}]*"
_WORD = re.compile(rf"(?:{_LETTER})+(?:['’](?:{_LETTER})+)?|\d+"
                   rf"|[{SIGNS}][{SIGNS}{ON_LETTERS}]*|[^\w\s]", re.U)


def visible_words(line: str) -> list[str]:
    return _WORD.findall(same_marks(unicodedata.normalize("NFC", line)))


def shared_prefix(one: str, other: str) -> int:
    return next((n for n, (a, b) in enumerate(zip(one, other, strict=False)) if a != b),
                min(len(one), len(other)))


def ending_slices(word: str, limit: int, *, min_prefix: int = 2) -> list[str]:
    return [word[-size:] for size in range(1, limit + 1) if len(word) - size >= min_prefix]
