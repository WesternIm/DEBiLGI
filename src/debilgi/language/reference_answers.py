"""Bind a reference definition to a requested topic, not incidental word overlap."""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING

from debilgi.language.content import content_lemmas
from debilgi.language.recovery import lexical_lookup_target

if TYPE_CHECKING:
    pass

_TOPIC_REQUEST = re.compile(
    r"\b(?:расскажи\s+(?:о|об|про)|кто\s+(?:такой|такая|такие)|"
    r"объясни(?:\s+значение)?(?:\s+слова?)?|"
    r"(?:изучи|узнай|найди|поищи)(?:\s+значение\s+слова)?)\s+"
    r"[«\"']?(?P<topic>[^?!.;,\n]+)",
    re.IGNORECASE,
)
_QUESTION_WORDS = frozenset({"как", "почему", "зачем", "где", "когда", "сколько"})
_DEICTIC = frozenset({"это", "этот", "то", "он", "она", "оно", "они", "ты", "я"})


def definition_requested(prompt: str, title: str) -> bool:
    """A search for a whole question does not request definitions of its words."""
    target = lexical_lookup_target(prompt)
    if target is None:
        match = _TOPIC_REQUEST.search(prompt)
        if match is None:
            return False
        target = match.group("topic").strip(" «»\"'").split(" и ", 1)[0]
        if set(target.casefold().split()) & _QUESTION_WORDS:
            return False
    if target.casefold() in _DEICTIC:
        return False
    requested = set(content_lemmas(target))
    subject = set(content_lemmas(title))
    return bool(subject and subject <= requested)


def same_reference_text(left: str, right: str) -> bool:
    def normalize(value: str) -> str:
        value = unicodedata.normalize("NFC", value).replace("\u0301", "")
        return " ".join(value.casefold().replace("ё", "е").split()).rstrip(".!…")

    return normalize(left) == normalize(right)


def unrequested_definition(
    text: str, prompt: str, definitions: tuple[tuple[str, str], ...]
) -> bool:
    return any(
        same_reference_text(text, definition) and not definition_requested(prompt, title)
        for title, definition in definitions
    )
