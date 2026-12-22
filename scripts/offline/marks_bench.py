"""One reader for every language: how many short phrases with a Russian translation does the agent
need before it reads new lines of a language it has never been given a dictionary of?

``lessons/phrases.tsv``: the same 80 everyday phrases in Russian, Kazakh, English and Turkish.
``lessons/check.tsv``: other phrases, mostly of other words, with the role of each word, for
checking only. Both were written for this bench, not taken from people. ``--heard FILE LANG``:
more plain lines of a language (no translation), to know its frequent words.

Run: PYTHONPATH=src python scripts/offline/marks_bench.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER"):
    os.environ.setdefault(f"DEBILGI_THOUGHT_{flag}", "1")

from debilgi.language.marks import LanguageMarks, telling_in_russian  # noqa: E402
from debilgi.language.productive_nlg import realize_thought  # noqa: E402
from debilgi.language.semantic_graph import moves_on_records, read_thoughts  # noqa: E402

LESSONS = Path(__file__).parent / "lessons"
LANGUAGES = ("kk", "en", "tr")
# told in one language, asked in Russian
TOLD = {"kk": (("Марат Қостанайда тұрады", "Где живёт Марат?"),
               ("Мысық балықты жеді", "Что ест кошка?"))}


def rows(name: str) -> list[list[str]]:
    text = (LESSONS / name).read_text(encoding="utf-8")
    return [line.split("\t") for line in text.splitlines()]


def lesson(language: str, size: int | None = None) -> list[tuple]:
    head, *lines = rows("phrases.tsv")
    column = head.index(language)
    return [(line[column], telling_in_russian(line[0])) for line in lines[:size]]


def score(marks: LanguageMarks, language: str) -> tuple[int, int, int, int]:
    """(words right, words, lines wholly right, lines): the roles that carry the thought."""
    right = whole = good = count = 0
    for name, line, truth in rows("check.tsv")[1:]:
        if name != language:
            continue
        wanted = [t.split("|") for t in truth.split()]
        got = [(role, w) for (_, role, _), w in zip(marks.roles(line), wanted, strict=True)
               if w[0] not in {"small", "kind"}]
        hits = sum(role in w for role, w in got)
        right, whole = right + hits, whole + len(got)
        good, count = good + (hits == len(got)), count + 1
    return right, whole, good, count


def main() -> None:
    heard: dict[str, list[str]] = {}
    if "--heard" in sys.argv:
        at = sys.argv.index("--heard")
        heard[sys.argv[at + 2]] = Path(sys.argv[at + 1]).read_text(encoding="utf-8").splitlines()
    for language in LANGUAGES:
        for size in (20, 40, 80):
            marks = LanguageMarks.learn(lesson(language, size), heard.get(language, ()))
            right, whole, good, count = score(marks, language)
            print(f"{language} {size} phrases: words {right}/{whole} = {right / whole:.0%}, "
                  f"whole lines {good}/{count}")
        for told, asked in TOLD.get(language, ()):
            fact = marks.read(told)
            for question in read_thoughts(asked) if fact is not None else ():
                kind, answer = moves_on_records(question, (fact,))[0]
                said = realize_thought(answer)
                print(f"  {told} | {asked} -> {kind}: {said[0].text if said else '—'}")


if __name__ == "__main__":
    main()
