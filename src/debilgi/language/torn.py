"""Words torn in two at the end of a printed line («испыта-⏎ния»), as a copied page has them
(``DEBILGI_THOUGHT_LOOSE``). No list of words: what the two pieces are tells whether they were one.
"""

from __future__ import annotations

import re
from functools import lru_cache

_TORN = re.compile(r"(?<![\w-])([^\W\d_]+)[-\xad\u2010]\s+([^\W\d_]{2,})(?![\w-])")


@lru_cache(maxsize=16384)
def _one(first: str, second: str) -> str | None:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY as words

    if second[0].isupper() and not first.isupper():
        return None  # (what stands at the edge of a page came between: a head, a name)
    whole = first + second
    if words.knows(whole):
        return whole
    if words.knows(f"{first}-{second}"):
        return f"{first}-{second}"  # («кто-⏎то»: the stroke is its own)
    small = any(r.part_of_speech in {"conjunction", "preposition"}
                for r in words.parse_word(second) if r.is_known)
    if small and words.knows(second):
        return None  # («бело- и чёрно-»)
    if words.knows(first) and words.knows(second):
        return f"{first}-{second}"  # («вольт-⏎секундная»)
    return whole                    # («слабоне-⏎однородный»: a piece is no word by itself)


def mended(text: str) -> str:
    """The text with its torn words whole."""
    from debilgi.config import thought_loose_enabled

    text = text.replace("\u0301", "")  # («со́звал»: how it sounds, not another letter)
    if not _TORN.search(text) or not thought_loose_enabled():
        return text
    for _ in range(2):  # (a piece may be torn on both sides)
        text = _TORN.sub(lambda m: _one(m[1], m[2]) or m[0], text)
    return text
