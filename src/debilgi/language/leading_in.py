"""A question that a line only leads into: «Подскажи, где ключ», «Интересно, сколько будет 2+2.»,
«Можно узнать, кто пришёл?». What leads into one, and what only tells of not knowing («Не знаю,
где ключ»), is written nowhere here: ``books/leads.<lang>.json`` counts how often people close a
line begun so with «?» (``scripts/offline/learnt/leads.py``), by the longest end of the beginning
they were heard with. So a beginning nobody was heard to say yet goes as those that end like it:
«Хочу узнать, где» as every «… узнать, где». The words that ask are counted there too."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

_BOOKS = Path(__file__).resolve().parents[3] / "books"
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_START = "^"
_MOST = 3
# (people close every sixth line with «?»: a beginning that calls for it half as often again asks)
ASKS = 0.24
# (and with no «?» at the end, only one that people mostly go on from with a word that asks)
DRAWS = 0.1


@lru_cache(maxsize=1)
def _book() -> tuple[frozenset[str], dict]:
    try:
        told = json.loads((_BOOKS / "leads.ru.json").read_text(encoding="utf-8"))
        return frozenset(told["ask"]), told["leads"]
    except (OSError, ValueError, KeyError):
        return frozenset(), {}


def asking_words() -> frozenset[str]:
    """The words people begin questions with, as counted."""
    return _book()[0]


def _heard(lead: str) -> list | None:
    words, told = [_START, *_WORD.findall(lead.casefold())], _book()[1]
    return next((row for k in range(len(words), 0, -1)
                 if (row := told.get(" ".join(words[-k:])))), None)


def share(lead: str) -> float | None:
    """How often a line that begins so and goes on with a word that asks is a question."""
    return row[0] / row[1] if (row := _heard(lead)) else None


def led_into(text: str) -> str | None:
    """The question a line of one sentence leads into, as a question by itself."""
    from debilgi.language.grammar import role

    line, ask = text.strip(), _book()[0]
    if not ask or re.search(r"[.!?…]\s+\S", line):
        return None
    words = list(_WORD.finditer(line))
    at = next((i for i, w in enumerate(words[:_MOST + 1]) if w[0].casefold() in ask), None)
    if at and role(words[at - 1][0].casefold()) == "preposition":
        at -= 1  # («Над кем угарает Вася?»: the two ask together)
    if not at:
        return None
    lead, inner = line[:words[at].start()], line[words[at].start():]
    if "," not in lead[words[at - 1].end():]:
        return None  # («Да я-то чем помешаю?»: nothing sets apart what leads in)
    row = _heard(lead)
    if row is None or row[0] / row[1] < ASKS or not line.endswith("?") and row[2] < DRAWS:
        return None  # («Нет, кто последний, тот папа»: no question is waited for after «нет»)
    return inner[:1].upper() + inner[1:].rstrip(" .!?…") + "?"


__all__ = ["ASKS", "DRAWS", "asking_words", "led_into", "share"]
