"""Does what was told in one language answer a question put in another?

``lessons/world.tsv``: simple facts in Russian, Kazakh, English and Turkish, with a question
about each in every language. Written for this bench, not taken from people. Set ``seen`` was
looked at while the web was being made and ``later`` after its first run; ``fresh`` was run once,
when everything was done, so it is the honest one (111 of 192 then, none wrong).

Kazakh is taught here from Turkish lines alone, so between those two there is no Russian.

Run: PYTHONPATH=src python scripts/offline/web_bench.py [--no-russian]
``--no-russian``: every Russian word is taken out of the web before anything is told.
"""

from __future__ import annotations

import os
import sys

for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER"):
    os.environ.setdefault(f"DEBILGI_THOUGHT_{flag}", "1")

from marks_bench import rows  # noqa: E402

from debilgi.language.concept_web import RUSSIAN, ConceptWeb  # noqa: E402

LANGUAGES = ("ru", "kk", "en", "tr")
LESSONS = (("tr", "ru"), ("kk", "tr"), ("en", "ru"))  # (language, the one it is taught from)


def taught(lessons=LESSONS) -> ConceptWeb:
    head, *lines = rows("phrases.tsv")
    web = ConceptWeb()
    for language, teacher in lessons:
        web.learn_language(language, [(line[head.index(language)], line[head.index(teacher)])
                                      for line in lines], teacher)
    return web


def facts(name: str) -> list[dict[str, str]]:
    head, *lines = rows("world.tsv")
    return [row for line in lines if (row := dict(zip(head, line, strict=True)))["set"] == name]


def ask_all(web: ConceptWeb, world: list[dict], told: str, asked: str) -> tuple[int, int, int]:
    """(right, wrong, right but only likely): an answer is right when it is what the fact the
    question was written for holds in the asked place."""
    web.told.clear()
    said = [web.tell(row[told], told) for row in world]
    right = wrong = likely = 0
    for row, fact in zip(world, said, strict=True):
        answer = web.ask(row[f"asked_{asked}"], asked)
        if answer is None:
            continue
        place = web.read(row[f"asked_{asked}"], asked).thought.focus_role
        true = fact is not None and answer.node in {
            d.argument.head.lemma for d in fact.thought.dependencies if d.role == place}
        right, wrong, likely = right + true, wrong + (not true), likely + (true and answer.guess)
    return right, wrong, likely


def made_up(web: ConceptWeb, world: list[dict]) -> int:
    """How many questions are answered when all was told but the fact that answers them."""
    count = 0
    for at, row in enumerate(world):
        web.told.clear()
        for other, fact in enumerate(world):
            if other != at:
                language = LANGUAGES[(at + other) % len(LANGUAGES)]
                web.tell(fact[language], language)
        count += sum(web.ask(row[f"asked_{asked}"], asked) is not None for asked in LANGUAGES)
    return count


def main() -> None:
    languages = LANGUAGES
    for name in ("seen", "later", "fresh"):
        world, whole = facts(name), 0
        for told in languages:
            line = []
            for asked in languages:
                web = taught()
                if "--no-russian" in sys.argv:
                    web.forget_language(RUSSIAN)
                    if RUSSIAN in (told, asked):
                        continue
                right, wrong, likely = ask_all(web, world, told, asked)
                whole += right
                line.append(f"{asked} {right}/{len(world)} (likely {likely}, wrong {wrong})")
            if line:
                print(f"{name}: told in {told}, asked in", "; ".join(line))
        print(f"{name}: right {whole}")
        if "--no-russian" not in sys.argv:
            print(f"{name}: answered with the fact never told: {made_up(taught(), world)}")


if __name__ == "__main__":
    main()
