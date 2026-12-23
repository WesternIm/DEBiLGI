"""What reckoning understood of its lesson (``scripts/offline/lessons/reckoning.txt``).

    DEBILGI_THOUGHT=all PYTHONPATH=src python scripts/offline/reckoning_bench.py

Tasks it was never told, by sort: solved, silent (it says it does not know), wrong. Beside it a
parrot that only remembers the answers of the lesson, and a word the lesson does not have, before
and after two cases of it.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from debilgi.config import apply_thought_profile

apply_thought_profile()

from debilgi.reckoning.asked import lesson, told_in  # noqa: E402
from debilgi.reckoning.signs import Signs  # noqa: E402
from debilgi.reckoning.stories import CannotBe, NotTold  # noqa: E402

LESSONS = Path(__file__).with_name("lessons")


def rows(name: str):
    for line in (LESSONS / name).read_text(encoding="utf-8").splitlines():
        if line.strip() and line[0] not in "#@":
            yield line.split("|")


def says(stories, numbers, story: str, question: str) -> str:
    if (told := told_in(story, question, numbers)) is None:
        return "?"
    try:
        return str(stories.answer(*told))
    except NotTold:
        return "?"
    except CannotBe:
        return "!"


def verdict(got: str, wanted: str) -> str:
    return "верно" if got == wanted else "молчит" if got in {"?", "!"} else "врёт"


def words(text: str) -> Counter:
    return Counter(re.findall(r"\w+", text.casefold()))


def main() -> None:
    known = lesson()
    learnt = [(words(f"{s} {q}"), a) for s, q, a in rows("reckoning.txt")]
    by_sort, parrot = defaultdict(Counter), Counter()
    for sort, story, question, wanted in rows("reckoning_exam.txt"):
        got = says(known.stories, known.numbers, story, question)
        by_sort[sort][verdict(got, wanted)] += 1
        if got != wanted:
            print(f"  {sort}: {story} {question} → {got}, надо {wanted}")
        said = words(f"{story} {question}")
        like = max(learnt, key=lambda c: sum((c[0] & said).values()) / sum((c[0] | said).values()))
        parrot[verdict(like[1], wanted)] += 1
    for sort, counts in by_sort.items():
        print(f"{sort:14} {dict(counts)}")
    print("всего         ", dict(sum(by_sort.values(), Counter())))
    print("попугай       ", dict(parrot))

    new = list(rows("reckoning_new_word.txt"))
    asked = [r for r in new if r[0][0] != "+"]
    before = [says(known.stories, known.numbers, *r[1:3]) for r in asked]
    known.stories.add([(*told, int(r[2])) for r in new if r[0][0] == "+" and (
        told := told_in(r[0][1:], r[1], known.numbers))])
    after = [says(known.stories, known.numbers, *r[1:3]) for r in asked]
    print("новое слово: до", before, "после", after, "надо", [r[3] for r in asked])
    signs = Signs.learn([line for line, in rows("reckoning_signs.txt")])
    print("знаки: 5 + 2 * 3 =", signs.reckon("5 + 2 * 3"), "| x + 2 = 5, x =",
          signs.reckon("x + 2 = 5"), "| S = v * t, t:", signs.turned("S = v * t", "t"))


if __name__ == "__main__":
    main()
