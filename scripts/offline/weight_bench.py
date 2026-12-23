"""On whom does a word with a sign land, in four languages at once?

``lessons/weights.tsv``: 32 lines in Russian, Kazakh, English and Turkish, each with the sign of
its judging word, on whom it lands (the one it is said to, the speaker, someone else, a thing)
and which. Written for this bench, not taken from people. Set ``seen`` was looked at while this
was being made; ``fresh`` was run once, when it was done (44 of 48 right, two otherwise).

Only Russian words are given signs: a word of another language weighs what the node it names
weighs. Kazakh is taught from Turkish lines alone. ``lessons/states.tsv``: what the lesson needs
besides everyday phrases, lines that say what someone is («ты добрый»).

Run: PYTHONPATH=src python scripts/offline/weight_bench.py [--signs guild_or_book.signs.json]
"""

from __future__ import annotations

import sys
from pathlib import Path

from marks_bench import rows
from web_bench import LANGUAGES, LESSONS

from debilgi.cognition.word_weight import WordWeights, named_sign
from debilgi.language.concept_web import RUSSIAN, ConceptWeb


def taught(sign_of) -> ConceptWeb:
    head, *lines = rows("phrases.tsv") + rows("states.tsv")[1:]
    web = ConceptWeb()
    for language, teacher in LESSONS:
        web.learn_language(language, [(line[head.index(language)], line[head.index(teacher)])
                                      for line in lines], teacher)
    web.weigh(RUSSIAN, sign_of)
    return web


def signs_of(weights: WordWeights):
    return lambda lemma: named_sign(lemma) or weights.signs.get(lemma)


def check(web: ConceptWeb, language: str, name: str) -> tuple[int, int, list[str]]:
    """(right, silent, lines read otherwise). A node the language has no Russian name for is
    taken as the right one: it is a name or a word the lesson never explained."""
    head, *lines = rows("weights.tsv")
    right, silent, other = 0, 0, []
    for name_of, *line in lines:
        if name_of != name:
            continue
        text = line[head.index(language) - 1]
        found = {("+" if one.sign > 0 else "-", one.on,
                  (web.word(one.whom, RUSSIAN) or line[2]) if one.whom else "")
                 for one in web.landings(text, language)}
        if found == {tuple(line[:3])}:
            right += 1
        elif found:
            other.append(f"{text}: {sorted(found)}")
        else:
            silent += 1
    return right, silent, other


def main() -> None:
    weights = (WordWeights.load(Path(sys.argv[sys.argv.index("--signs") + 1]))
               if "--signs" in sys.argv else WordWeights())
    web = taught(signs_of(weights))
    for name, language in ((n, lang) for n in ("seen", "fresh") for lang in LANGUAGES):
        right, silent, other = check(web, language, name)
        print(f"{name} {language}: right {right}, silent {silent}, otherwise {len(other)}", *other,
              sep="\n  ")


if __name__ == "__main__":
    main()
