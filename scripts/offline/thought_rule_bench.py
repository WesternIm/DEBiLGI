"""Rules from experience: two agents answer on a rule people showed them, not on a record.

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 DEBILGI_THOUGHT_INFERENCE=1 [DEBILGI_THOUGHT_RULES=1] \
        python scripts/offline/thought_rule_bench.py [--per-kind 50] [--seed 7] \
        [--wire thought|text] [--show 2] [--output OUT_JSON]

Each task has two parts. First, experience: people of the server say things while the agents
hold records about the same names (``induce_rules``), and their words are counted as votes,
one person one vote (``learned_rules``). Then a test with names never met in the experience:
the agents talk as in ``thought_task_bench.py`` (8 turns, every answer scored) about a question
no record answers, only a rule.

What the people of the bench's world show (test data of the bench, not words of any reply, and
nothing of it is in the agents' code):

- ``son``: «X — брат Y», «Y — дочь Z», and someone says «X — сын Z». Test: «Где живёт сын Z?»
  with «X живёт в C» held by the other agent: the rule makes the step, the other the answer.
- ``daughter``: «X — отец Y», and someone says «Y — дочь X». Test: «Кем работает дочь X?».
- ``workplace``: «X работает врачом», and someone says «X работает в больнице» (each profession
  its own rule). Test: «Где работает X?».

Kinds, per world rule:

- ``confirmed``: three people over two days, each about other names: the answer is said.
- ``one_author``: one person says it six times in one day: only a guess is right; said as an
  answer it is wrong (one author is one vote).
- ``disputed``: three people say it, two others say «не» on records of the same shape: no rule,
  «не знаю».
- ``untrained``: nobody said it: «не знаю».

Each experience also holds records about the same people that come close (another relation,
the same city for two of them), so a coincidence may be learned too, and lines people say they
are not sure of («Наверное, …», «Кажется, …»): these vote for no rule, and from them the agents
learn the words a guess is said with (``hedge_words``); ``--no-unsure``: none such.

Scored per task: **right**, **guessed** (only a guess where the answer was due), **wrong** (an
answer or guess with another word, an answer where only a guess was due, anything where «не
знаю» was due), **dont_know**, **silent**. Nothing is written to any database.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import thought_task_bench as bench

from debilgi.language.proposition_memory import learned_rules
from debilgi.language.semantic_graph import hedge_words, induce_rules, read_thoughts

KINDS = ("confirmed", "one_author", "disputed", "untrained")
# how the people of the bench's world say they are not sure, and how often (test data)
UNSURE = (("Наверное", 5), ("Кажется", 3), ("Возможно", 2))
WORLD = ("son", "daughter", "workplace")
# test data: who works as whom where, the cities
WORK = {"врачом": ("в больнице", "больница"), "учителем": ("в школе", "школа"),
        "поваром": ("в ресторане", "ресторан"), "продавцом": ("в магазине", "магазин")}
CITIES = (("Москве", "москва"), ("Казани", "казань"), ("Туле", "тула"), ("Омске", "омск"),
          ("Перми", "пермь"), ("Самаре", "самара"))
NAMES = {
    "train": ({n: "m" for n in bench.HELDOUT["men"]} | {n: "f" for n in bench.HELDOUT["women"]},
              bench.HELDOUT["genitive"]),
    "test": ({n: "m" for n in bench.MEN} | {n: "f" for n in bench.WOMEN}, bench.GENITIVE),
}


def _people(rng, side, wanted, taken):
    """Names of the given genders («m», «f», «?»), none twice."""
    genders, _ = NAMES[side]
    chosen = []
    for want in wanted:
        pool = [n for n, g in genders.items() if n not in taken and want in {g, "?"}]
        name = rng.choice(pool)
        taken.add(name)
        chosen.append(name)
    return chosen


def _instance(rng, world, side, profession=None):
    """One case of a world rule: (records, what holds, the people, the question, the answer)."""
    taken: set[str] = set()
    gen = NAMES[side][1]
    city, city_lemma = rng.choice(CITIES)
    if world == "son":
        x, y, z = _people(rng, side, "mf?", taken)
        records = [f"{x} — брат {gen[y]}.", f"{y} — дочь {gen[z]}."]
        holds = f"{x} — сын {gen[z]}."
        near = [f"{x} живёт в {city}.", f"{z} живёт в {city}."]
        return records, holds, near, f"Где живёт сын {gen[z]}?", (f"{x} живёт в {city}.",
                                                                   city_lemma)
    if world == "daughter":
        x, y = _people(rng, side, "mf", taken)
        work, work_lemma = rng.choice(tuple(WORK)), None
        work_lemma = {"врачом": "врач", "учителем": "учитель", "поваром": "повар",
                      "продавцом": "продавец"}[work]
        records = [f"{x} — отец {gen[y]}."]
        holds = f"{y} — дочь {gen[x]}."
        near = [f"{y} живёт в {city}.", f"{x} живёт в {city}."]
        return records, holds, near, f"Кем работает дочь {gen[x]}?", (f"{y} работает {work}.",
                                                                       work_lemma)
    (x,) = _people(rng, side, "?", taken)
    place, place_lemma = WORK[profession]
    records = [f"{x} работает {profession}."]
    holds = f"{x} работает {place}."
    near = [f"{x} живёт в {city}."]
    return records, holds, near, f"Где работает {x}?", (None, place_lemma)


def _denied(holds: str) -> str:
    """The same said with «не» («Х — не сын Y», «Х не работает в школе»)."""
    if " — " in holds:
        left, right = holds.split(" — ", 1)
        return f"{left} — не {right}"
    name, rest = holds.split(" ", 1)
    return f"{name} не {rest}"


def make_rule_task(rng: random.Random, world: str, kind: str, unsure: bool = True) -> dict:
    profession = rng.choice(tuple(WORK)) if world == "workplace" else None
    said = []  # (person, day, records held then, words)
    plan = {"confirmed": [("p1", 1), ("p2", 1), ("p3", 2)],
            "one_author": [("p1", 1)] * 6,
            "disputed": [("p1", 1), ("p2", 1), ("p3", 2)],
            "untrained": []}[kind]
    for person, day in plan:
        records, holds, near, _, _ = _instance(rng, world, "train", profession)
        held = records + rng.sample(near, k=rng.randint(0, len(near)))
        said.append((person, day, held, holds))
    if kind == "disputed":
        for person, day in (("p4", 2), ("p5", 3)):
            records, holds, near, _, _ = _instance(rng, world, "train", profession)
            said.append((person, day, records + near, _denied(holds)))
    records, _, near, question, (told, expected) = _instance(rng, world, "test", profession)
    first, second = list(records), [told] if told else []
    if not second:  # the question goes to both; one holds the record the rule needs
        first, second = [], first
    for holder in (first, second):
        for _ in range(3):
            v = rng.choice(tuple(bench.VERBS))
            a = rng.choice(bench.HELDOUT["men"] + bench.HELDOUT["women"])  # others
            holder.append(bench.VERBS[v][1].format(a, rng.choice(bench.VERBS[v][2])[0]))
        rng.shuffle(holder)
    chat = []  # people also say things they are not sure of; such words vote for nothing
    if unsure:
        words = [w for w, n in UNSURE for _ in range(n)]
        for _ in range(4):
            name = rng.choice(bench.HELDOUT["men"] + bench.HELDOUT["women"])
            city = rng.choice(CITIES)[0]
            chat.append(("p9", 1, [], f"{rng.choice(words)}, {name} живёт в {city}."))
    return {"kind": f"{world}:{kind}", "mode": kind, "said": said + chat, "a": first,
            "b": second,
            "question": question, "expected": expected if kind == "confirmed" else (
                expected if kind == "one_author" else None)}


def learn(said) -> tuple:
    """The rules the people's words give, voted one person one vote."""
    rows = []
    for index, (person, day, held, words) in enumerate(said):
        records = tuple(t for line in held for t in read_thoughts(line, perspective="other"))
        for fact in read_thoughts(words, perspective="other"):
            for rule, names in induce_rules(fact, records):
                rows.append({"rule": rule, "names": names, "actor_id": person,
                             "observed_at": f"2026-12-0{day}T12:00:00+00:00",
                             "source_event_id": f"said:{index}", "source": "bench",
                             "polarity": -1 if fact.negated else 1})
    return learned_rules(rows), len(rows), hedge_words(words for *_, words in said)


def score(task: dict, done: dict) -> str:
    expected, asserted, guesses = task["expected"], done["asserted"], done["guesses"]
    if task["mode"] == "confirmed":
        if asserted:
            return "right" if all(a == expected for a in asserted) else "wrong"
        if guesses:
            return "guessed" if all(g == expected for g in guesses) else "wrong"
    elif task["mode"] == "one_author":
        if asserted:
            return "wrong"  # one author is one vote: a guess at most
        if guesses:
            return "right" if all(g == expected for g in guesses) else "wrong"
    elif asserted or guesses:
        return "wrong"
    elif done["unknown"]:
        return "right"
    return "dont_know" if done["unknown"] else "silent"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-kind", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wire", choices=("thought", "text"), default="thought")
    parser.add_argument("--show", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-unsure", action="store_true",
                        help="people never say they are not sure: a guess has no words")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    stats: Counter = Counter()
    done = []
    per_world = max(1, args.per_kind // len(WORLD))
    for kind in KINDS:
        for world in WORLD:
            for _ in range(per_world):
                task = make_rule_task(rng, world, kind, unsure=not args.no_unsure)
                rules, rows, hedges = learn(task["said"])
                stats["experience_rows"] += rows
                stats[f"{kind}:rules_confirmed"] += sum(r.confirmed for r in rules)
                result = bench.run_task(task, args.wire, "none", 8, Counter(), full=True,
                                        rules=rules, hedges=hedges)
                verdict = score(task, result)
                stats[verdict] += 1
                stats[f"{kind}:{verdict}"] += 1
                stats[f"{task['kind']}:{verdict}"] += 1
                done.append({**result, "verdict": verdict, "rules": len(rules),
                             "said": task["said"]})
    print(json.dumps(dict(sorted(stats.items())), ensure_ascii=False, indent=1))
    shown: Counter = Counter()
    for item in done:
        if shown[item["kind"]] >= args.show:
            continue
        shown[item["kind"]] += 1
        print(f"\n# {item['kind']} → {item['verdict']} (rules {item['rules']}): "
              f"{item['question']}")
        print(f"#   A: {' / '.join(item['a'])}")
        print(f"#   B: {' / '.join(item['b'])}")
        print("\n".join("    " + line for line in item["talk"]))
    if args.output:
        args.output.write_text(json.dumps({"stats": dict(stats), "tasks": done},
                                          ensure_ascii=False, indent=1, default=str),
                               encoding="utf-8")


if __name__ == "__main__":
    main()
