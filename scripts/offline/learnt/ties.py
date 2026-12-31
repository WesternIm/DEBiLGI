"""What the small words that open a clause mean («потому что», «чтобы», «когда»): which asking word
is answered by the clause they open, counted over live questions with the place of their answer.
Only the counts are kept, never a text.

    python scripts/offline/learnt/ties.py OUT QUESTIONS.json ...      (in the form of SQuAD)"""

import collections
import json
import re
import sys

sys.path.insert(0, "src")

from debilgi.language import learnt_reader  # noqa: E402
from debilgi.language.morphology import DEFAULT_MORPHOLOGY  # noqa: E402
from debilgi.language.told_text import small_word  # noqa: E402

WORD = re.compile(r"[^\W\d_]+")
ENDS = ",;:.—("
LONG = 3       # words in a tie
SEEN = 5       # fewer say nothing
SURE = 2.0     # so many times oftener than of any answer, with a reserve for few cases


def learn(names) -> dict:
    ties, whole, asks = (collections.Counter() for _ in range(3))
    with open("books/leads.ru.json", encoding="utf-8") as file:
        words = {*json.load(file)["ask"], *learnt_reader.book().asks}
        asked = {w for w in words if small_word(w) and not any(
            r.case for r in DEFAULT_MORPHOLOGY.parse_word(w))}  # («почему», no «какого»)
    for name in names:
        with open(name, encoding="utf-8") as file:
            pages = json.load(file)["data"]
        for text in (p for page in pages for p in page["paragraphs"]):
            for question in text["qas"]:
                word = next((w for w in WORD.findall(question["question"].casefold())
                             if w in asked), "")
                if not question.get("answers"):
                    continue
                answer = question["answers"][0]
                before = text["context"][:answer["answer_start"]]
                near = WORD.findall(before[max(before.rfind(e) for e in ENDS) + 1:].casefold())
                asks[word] += 1
                if len(near) > LONG:
                    continue
                opens = near + WORD.findall(answer["text"].casefold())[:LONG]
                for k in range(1, min(LONG, len(opens)) + 1):
                    ties[" ".join(opens[:k]), word] += 1
                    whole[" ".join(opens[:k])] += 1
    every = sum(asks.values())
    found = {}
    for (tie, word), times in ties.items():
        oftener = times / whole[tie] / (asks[word] / every) * (1 - times ** -0.5)
        if word and times >= SEEN and SURE <= oftener > found.get(tie, ("", 0))[1] and all(
                map(small_word, tie.split())):
            found[tie] = [word, round(oftener, 1), times]
    return found


if __name__ == "__main__":
    out, *names = sys.argv[1:]
    with open(out, "w", encoding="utf-8") as file:
        json.dump(dict(sorted(learn(names).items())), file, ensure_ascii=False, indent=0)
