"""An unseen text and questions to it: everything an answer needs is in the text itself.

    python scripts/offline/reading_exam.py FILE [--texts N] [--from K] [--out OUT.json]

FILE is in the SQuAD form (articles, paragraphs, questions with the words of the answer). Each text
is told to the bot in talk, a sentence to a line, and then each question is asked. An answer is
right when it holds the words asked for (or most of them), silent when the bot says nothing or that
it does not know, and wrong otherwise. A line of the text shown as it was written is counted apart:
the place may be the right one or not, and nothing is claimed either way. The file is an exam: nothing of it goes into code, books or
lessons.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

_PATH = Path(__file__).with_name("seed_harness.py")
_SPEC = importlib.util.spec_from_file_location("seed_harness_reading", _PATH)
harness = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(harness)


def lemmas(text: str) -> list[str]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    joined = re.sub(r"(?<=\d)[ \u00a0](?=\d{3}(?!\d))", "", text.casefold())
    words = re.findall(r"\d+(?:[.,]\d+)?|\w+(?:-\w+)*", joined)
    return [r.lemma if (r := DEFAULT_MORPHOLOGY.best(w)) is not None else w for w in words]


def judged(reply: str | None, golds: list[str], question: str) -> str:
    if not reply or re.search(r"(?i)\bне знаю\b", reply) or reply.rstrip().endswith("?"):
        return "молчит"
    # («Наверное, в 1968 году. Ты написал «…».»: what it answers counts, not what it shows)
    answer, place = re.fullmatch(
        r"(.*?)((?:Ты написал|Может быть, ответ тут:) «.+»\.?)?", reply, re.S).groups()
    shown = not answer.strip()
    said = Counter(lemmas(answer if not shown else place))
    asked = Counter(lemmas(question))
    for gold in golds:
        want = Counter(w for w in lemmas(gold) if len(w) > 2 or w.isdigit()) or Counter(
            lemmas(gold))
        new = want - asked or want  # (the words of the question alone answer nothing)
        if sum((said & new).values()) >= 0.6 * sum(new.values()):
            return "показал где" if shown else "верно"
    return "показал не то" if shown else "неверно"


async def exam(texts, into: Path) -> list[dict]:
    from debilgi.language.unread_parts import sentences_of

    done = []
    for number, text in enumerate(texts):
        async with harness.OfflineChat(into / f"{number}.sqlite3") as chat:
            for sentence in sentences_of(text["context"]):
                await chat.say(sentence, reply=False)
            for asked in text["qas"]:
                reply = await chat.say(asked["question"], reply=False)
                golds = [a["text"] for a in asked["answers"]]
                done.append({"question": asked["question"], "gold": golds[0], "reply": reply,
                             "so": judged(reply, golds, asked["question"]),
                             "reason": chat.last_reason})
                print(done[-1]["so"], "|", asked["question"], "|", golds[0], "|", reply,
                      flush=True)
    return done


def main() -> None:
    options = argparse.ArgumentParser()
    options.add_argument("file", type=Path)
    options.add_argument("--texts", type=int, default=8)
    options.add_argument("--from", dest="start", type=int, default=0)
    options.add_argument("--out", type=Path)
    chosen = options.parse_args()
    data = json.loads(chosen.file.read_text("utf-8"))["data"]
    # the first paragraph of every article, then the second of every one, and so on
    most = max(len(a["paragraphs"]) for a in data)
    texts = [a["paragraphs"][n] for n in range(most) for a in data if n < len(a["paragraphs"])]
    with tempfile.TemporaryDirectory() as into:
        done = asyncio.run(exam(texts[chosen.start:chosen.start + chosen.texts], Path(into)))
    if chosen.out:
        chosen.out.write_text(json.dumps(done, ensure_ascii=False, indent=1), "utf-8")
    counts = Counter(d["so"] for d in done)
    print(f"вопросов {len(done)}: " + ", ".join(f"{so} {counts[so]}" for so in (
        "верно", "неверно", "показал где", "показал не то", "молчит")))


if __name__ == "__main__":
    main()
