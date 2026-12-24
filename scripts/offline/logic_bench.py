"""Bare logic: the same schemes of reasoning told in known words and in ones made up on the spot.

The words of a run come from its seed, so no answer can be learnt by heart: what is right in known
words alone rests on the words, what is right in both rests on the logic. Every scheme says what
follows (yes, no, a word) or that nothing does («не знаю» is right then, and a guess is not).

    python scripts/offline/logic_bench.py --seed 1 --part 0/4     # a quarter of the schemes
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import random
import re
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
_KINDS = ("кот", "волк", "лис", "слон", "повар", "сосед")  # those that do things
_THINGS = ("ваза", "лампа", "шляпа", "груша", "газета", "монета")
_PLACES = ("парк", "зал", "дом", "театр", "подвал")
_NAMES = ("Антон", "Богдан", "Степан", "Тимур", "Руслан", "Захар")


def _made_up(rng: random.Random, end: str) -> str:
    """A word that nobody has said, easy to say: «бурлак», «шмитоха»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    def part() -> str:
        return rng.choice("бвгдзклмнпрстфш") + rng.choice("аиоуы")

    while DEFAULT_MORPHOLOGY.knows(
            word := part() + rng.choice(("р", "л", "м", "н", "")) + part() + end):
        pass
    return word


def forms(word: str) -> dict[str, str]:
    """The cases of a word that is declined by the rule."""
    if word[-1] == "а":
        stem = word[:-1]
        y = "и" if stem[-1] in "гкхжшчщ" else "ы"
        o = "ей" if stem[-1] in "жшчщ" else "ой"
        return {"и": word, "р": stem + y, "д": stem + "е", "в": stem + "у", "т": stem + o,
                "п": stem + "е", "мн": stem + y, "много": stem}
    y = "и" if word[-1] in "гкхжшчщ" else "ы"
    return {"и": word, "р": word + "а", "д": word + "у", "в": word + "а", "т": word + "ом",
            "п": word + "е", "мн": word + y, "много": word + "ов"}


# (name, story, question, what follows, «|» between two that both do). {A:мн}: A in the form «мн»
SCHEMES = (
    ("вывод", "Все {A:мн} любят {T:в}. {N} это {A}.", "{N} любит {T:в}?", "да"),
    ("вывод без «это»", "Все {A:мн} любят {T:в}. {N} {A}.", "{N} любит {T:в}?", "да"),
    ("цепочка", "Все {A:мн} {B:мн}. Все {B:мн} дышат. {N} это {A}.", "{N} дышит?", "да"),
    ("ни один", "Ни один {A} не летает. {N} это {A}.", "{N} летает?", "нет"),
    ("обратно нельзя", "Все {A:мн} {B:мн}. {N} это {B}.", "{N} это {A}?", "не знаю"),
    ("другой вид", "Все {A:мн} спят. {N} это {B}.", "{N} спит?", "не знаю"),
    ("некоторые", "Некоторые {A:мн} спят. {N} это {A}.", "{N} спит?", "не знаю"),
    ("исключение", "Все {A:мн} летают. {N} это {A}. {N} не летает.", "{N} летает?", "нет"),
    ("если", "Если {N} спит, то {T} мокрая. {N} спит.", "{T} мокрая?", "да"),
    ("если наоборот", "Если {N} спит, то {T} мокрая. {T} мокрая.", "{N} спит?", "не знаю"),
    ("если от обратного", "Если {N} спит, то {T} мокрая. {T} не мокрая.", "{N} спит?", "нет"),
    ("вид от обратного", "Все {A:мн} спят. {N} не спит.", "{N} это {A}?", "нет"),
    ("если и", "Если {N} спит и {M} спит, то {T} мокрая. {N} спит.", "{T} мокрая?", "не знаю"),
    ("если и, оба", "Если {N} спит и {M} спит, то {T} мокрая. {N} спит. {M} спит.",
     "{T} мокрая?", "да"),
    ("или", "{N} в {P:п} или в {Q:п}. {N} не в {P:п}.", "Где {N}?", "{Q:п}"),
    ("выше", "{N} выше {M:р}. {M} выше {K:р}.", "{N} выше {K:р}?", "да"),
    ("выше наоборот", "{N} выше {M:р}. {M} выше {K:р}.", "{K} выше {N:р}?", "нет"),
    ("самый", "{N} выше {M:р}. {M} выше {K:р}.", "Кто самый низкий?", "{K}"),
    ("унёс", "{N} взял {T:в}. {N} пошёл в {P}.", "Где {T}?", "{P:п}|у {N:р}"),
    ("отдал", "У {N:р} было 7 {T:много}. {N} отдал 2 {T:мн}.", "Сколько {T:много} у {N:р}?", "5"),
    ("поровну", "У {N:р} 6 {T:много}. У {M:р} 6 {T:много}.", "У кого больше {T:много}?",
     "поровну"),
)


def words(rng: random.Random, made_up: bool) -> dict[str, str]:
    if made_up:
        return {**{k: _made_up(rng, end) for k, end in (
            ("A", "к"), ("B", "н"), ("T", "ха"), ("P", "м"), ("Q", "т"))},
            **{k: _made_up(rng, end).capitalize() for k, end in (
                ("N", "с"), ("M", "д"), ("K", "м"))}}
    (a, b), (p, q) = rng.sample(_KINDS, 2), rng.sample(_PLACES, 2)
    n, m, k = rng.sample(_NAMES, 3)
    return {"A": a, "B": b, "T": rng.choice(_THINGS), "P": p, "Q": q, "N": n, "M": m, "K": k}


def filled(line: str, said: dict[str, str]) -> str:
    def put(match: re.Match) -> str:
        return forms(said[match[1]])[match[2] or "и"]
    return re.sub(r"(?:(?<=^)|(?<=[.?] ))[а-яёa-z]", lambda m: m[0].upper(),
                  re.sub(r"\{([A-Z])(?::([а-я]+))?\}", put, line))


def judged(answer: str | None, follows: str) -> str:
    """right, wrong, or «не знаю» where something did follow."""
    text = (answer or "").casefold()
    unknown = not text or "не знаю" in text or text.endswith("?")
    if follows == "не знаю":
        return "right" if unknown else "beside" if "не " not in text else "wrong"
    if unknown:
        return "unknown"
    if follows in {"да", "нет"}:
        denied = bool(re.search(r"\bне\b|\bнет\b", text))
        return "right" if denied == (follows == "нет") else "wrong"
    return "right" if any(f in text for f in follows.casefold().split("|")) else "wrong"


def _harness():
    spec = importlib.util.spec_from_file_location("seed_harness", HERE / "seed_harness.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["seed_harness"] = module
    spec.loader.exec_module(module)
    return module


async def run(seed: int, part: int, parts: int) -> list[tuple[str, str, str, str, str | None]]:
    harness, out = _harness(), []
    for i, (name, story, question, follows) in enumerate(SCHEMES):
        if i % parts != part:
            continue
        for kind in ("known", "made up"):
            said = words(random.Random(f"{seed}/{i}/{kind}"), kind == "made up")
            asked = filled(question, said)
            with tempfile.TemporaryDirectory() as folder:
                async with harness.OfflineChat(Path(folder) / "l.sqlite3",
                                               start=datetime(2026, 11, 15, 12, tzinfo=UTC)) as c:
                    told = re.split(r"(?<=\.) ", filled(story, said))
                    for line in told:
                        await c.say(line)
                    answer = await c.say(asked)
            out.append((name, kind, judged(answer, filled(follows, said).lower() if (
                "{" in follows) else follows), " ".join((*told, asked)), answer))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--part", default="0/1", help="which part of how many")
    given = parser.parse_args()
    part, parts = map(int, given.part.split("/"))
    found = asyncio.run(run(given.seed, part, parts))
    for name, kind, how, asked, answer in found:
        print(f"{how:8}{kind:8}{name}: {asked} → {answer}")
    print({kind: dict(Counter(how for _, k, how, *_ in found if k == kind))
           for kind in ("known", "made up")})


if __name__ == "__main__":
    main()
