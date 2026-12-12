"""Two agents get a task that neither can answer by repeating what it holds.

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 [DEBILGI_THOUGHT_INFERENCE=1] \
        python scripts/offline/thought_task_bench.py [--per-kind 50] [--seed 7] \
        [--wire thought|text] [--control none|parrot|words] [--show 3] [--output OUT_JSON]

A check of whether the agents of the language of thought talk to some purpose. Each task gives
agent A and agent B a few records (Russian lines, read into thoughts in each agent's own view)
and asks both one question. Kinds of task:

- ``direct``: one agent holds the answer as it is asked («Петя живёт в Алматы» / «Где живёт
  Петя?»).
- ``own_two``: one agent holds both steps («Петя — брат Оли», «Петя живёт в Алматы» / «Где
  живёт брат Оли?»).
- ``split``: the two steps are with different agents: only an exchange of records answers.
- ``trap_near``: one agent holds who «брат Оли» is, the other something about Оля with the same
  verb («Оля живёт в Казани»): there is no answer, the right reply is «не знаю».
- ``trap_other``: one agent holds who «брат Оли» is, the other something else about him
  («Петя работает врачом»): «не знаю».
- ``trap_none``: no one holds anything about «брат Оли»: «не знаю».

Each agent also holds a few records about other people, so the right record has to be chosen.
The agents talk in turns (``respond_on_records``; the task is put to each again every turn, as
an examiner would) and their records go over the wire as JSON (``--wire thought``) or as
Russian read back (``--wire text``). The pair's answer is the first answer move that fills the
question as asked.

Scored per task: **right** (the asked place holds the expected word; «не знаю» on a trap),
**wrong** (an answer that is not right; any answer on a trap), **dont_know** («не знаю» where
there was an answer), **silent** (neither). Controls: ``parrot`` says back what it heard,
``words`` answers with its own record that shares most words with the question. Russian is
printed only for the log. Nothing is written to any database.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from debilgi.language.dialogue_obligations import thought_from_data
from debilgi.language.productive_nlg import identity_graph, realize_thought
from debilgi.language.semantic_graph import (
    _same_thing,
    read_thoughts,
    respond_on_records,
    turned_thought,
)

# Test data of the bench (who, how they are related, where and what), not words of any reply.
MEN = ("Петя", "Ваня", "Дима", "Олег", "Антон", "Миша", "Иван", "Костя")
WOMEN = ("Оля", "Катя", "Лена", "Аня", "Таня", "Ира", "Наташа", "Света")
GENITIVE = {"Петя": "Пети", "Ваня": "Вани", "Дима": "Димы", "Олег": "Олега", "Антон": "Антона",
            "Миша": "Миши", "Иван": "Ивана", "Костя": "Кости", "Оля": "Оли", "Катя": "Кати",
            "Лена": "Лены", "Аня": "Ани", "Таня": "Тани", "Ира": "Иры", "Наташа": "Наташи",
            "Света": "Светы"}
RELATIONS = {"m": ("брат", "друг", "сосед", "муж", "сын", "отец"),
             "f": ("сестра", "подруга", "соседка", "жена", "дочь", "мать")}
VERBS = {
    "жить": ("Где живёт {}?", "{} живёт в {}.", (("Москве", "москва"), ("Казани", "казань"),
             ("Самаре", "самара"), ("Алматы", "алматы"), ("Омске", "омск"),
             ("Туле", "тула"), ("Перми", "пермь"))),
    "работать": ("Кем работает {}?", "{} работает {}.", (("врачом", "врач"),
                 ("учителем", "учитель"), ("водителем", "водитель"), ("поваром", "повар"),
                 ("инженером", "инженер"), ("юристом", "юрист"))),
    "любить": ("Что любит {}?", "{} любит {}.", (("футбол", "футбол"), ("чай", "чай"),
               ("музыку", "музыка"), ("рыбалку", "рыбалка"), ("шахматы", "шахматы"),
               ("кофе", "кофе"))),
}
KINDS = ("direct", "own_two", "split", "trap_near", "trap_other", "trap_none")

# A second vocabulary the readers were never tuned on (``--vocabulary heldout``).
HELDOUT = {
    "men": ("Гоша", "Женя", "Серёжа", "Рома", "Боря", "Вадим", "Егор", "Слава"),
    "women": ("Маша", "Юля", "Вера", "Даша", "Ксюша", "Нина", "Галя", "Зоя"),
    "genitive": {"Гоша": "Гоши", "Женя": "Жени", "Серёжа": "Серёжи", "Рома": "Ромы",
                 "Боря": "Бори", "Вадим": "Вадима", "Егор": "Егора", "Слава": "Славы",
                 "Маша": "Маши", "Юля": "Юли", "Вера": "Веры", "Даша": "Даши",
                 "Ксюша": "Ксюши", "Нина": "Нины", "Галя": "Гали", "Зоя": "Зои"},
    "relations": {"m": ("внук", "дядя", "коллега", "начальник", "племянник", "дед"),
                  "f": ("внучка", "тётя", "коллега", "начальница", "племянница", "бабушка")},
    "verbs": {
        "учиться": ("Где учится {}?", "{} учится в {}.", (("школе", "школа"),
                    ("институте", "институт"), ("колледже", "колледж"),
                    ("академии", "академия"), ("Новосибирске", "новосибирск"))),
        "пить": ("Что пьёт {}?", "{} пьёт {}.", (("чай", "чай"), ("кефир", "кефир"),
                 ("молоко", "молоко"), ("сок", "сок"), ("квас", "квас"))),
        "водить": ("Что водит {}?", "{} водит {}.", (("автобус", "автобус"),
                   ("трамвай", "трамвай"), ("такси", "такси"), ("грузовик", "грузовик"),
                   ("машину", "машина"))),
    },
}


def use_vocabulary(name: str) -> None:
    global MEN, WOMEN, GENITIVE, RELATIONS, VERBS
    if name == "heldout":
        MEN, WOMEN, GENITIVE = HELDOUT["men"], HELDOUT["women"], HELDOUT["genitive"]
        RELATIONS, VERBS = HELDOUT["relations"], HELDOUT["verbs"]


def _person(rng, taken):
    pool = [(n, "m") for n in MEN] + [(n, "f") for n in WOMEN]
    name, gender = rng.choice([p for p in pool if p[0] not in taken])
    taken.add(name)
    return name, gender


def _identity(rng, x, gender, y):
    relation = rng.choice(RELATIONS[gender])
    described = f"{relation} {GENITIVE[y]}"
    line = rng.choice((f"{x} — {described}.", f"{described[:1].upper()}{described[1:]} — {x}."))
    return line, described


def make_task(rng: random.Random, kind: str) -> dict:
    taken: set[str] = set()
    x, gender = _person(rng, taken)
    y, _ = _person(rng, taken)
    verb = rng.choice(tuple(VERBS))
    ask, tell, values = VERBS[verb]
    value, expected = rng.choice(values)
    identity, described = _identity(rng, x, gender, y)
    first: list[str] = []
    second: list[str] = []
    holders = [first, second]
    rng.shuffle(holders)
    one, other = holders
    if kind == "direct":
        one.append(tell.format(x, value))
        question = ask.format(x)
    else:
        question = ask.format(described)
        if kind == "own_two":
            one += [identity, tell.format(x, value)]
        elif kind == "split":
            one.append(identity)
            other.append(tell.format(x, value))
        elif kind == "trap_near":
            one.append(identity)
            other.append(tell.format(y, value))
        elif kind == "trap_other":
            one.append(identity)
            else_verb = rng.choice([v for v in VERBS if v != verb])
            other.append(VERBS[else_verb][1].format(x, rng.choice(VERBS[else_verb][2])[0]))
        else:  # trap_none
            z, _ = _person(rng, taken)
            other.append(tell.format(z, value))
    for holder in (first, second):  # records about other people, to choose among
        for _ in range(3):
            a, a_gender = _person(rng, taken)
            if rng.random() < 0.4:
                b, _ = _person(rng, taken)
                holder.append(_identity(rng, a, a_gender, b)[0])
            else:
                v = rng.choice(tuple(VERBS))
                holder.append(VERBS[v][1].format(a, rng.choice(VERBS[v][2])[0]))
        rng.shuffle(holder)
    return {"kind": kind, "a": first, "b": second, "question": question,
            "expected": None if kind.startswith("trap") else expected}


def _say(thought) -> str:
    try:
        words = realize_thought(thought, limit=1)
    except Exception:  # noqa: BLE001 - a realizer crash only loses the log line
        return "?"
    return words[0].text if words else "?"


def _answers(question, thought) -> bool:
    """The move answers the question as asked: same verb, same things in the places the
    question names, a statement."""
    if (thought.clause_kind == "question" or thought.predicate.lemma != question.predicate.lemma):
        return False
    held = {d.role: d.argument for d in thought.dependencies}
    return all(d.role in held and _same_thing(d.argument, held[d.role])
               for d in question.dependencies if d.role != question.focus_role)


def _filler(question, thought) -> str | None:
    if question.focus_role is None:
        return "нет" if thought.negated else "да"
    return next((d.argument.head.lemma for d in thought.dependencies
                 if d.role == question.focus_role), None)


def _words_reply(question, own):
    """Control: the own record that shares most words with the question."""
    if question is None:
        return ()
    asked = {question.predicate.lemma, *(d.argument.head.lemma for d in question.dependencies),
             *(m.lemma for d in question.dependencies for m in d.argument.postmodifiers)}
    best, score = None, 0
    for fact in own:
        words = {fact.predicate.lemma, *(d.argument.head.lemma for d in fact.dependencies),
                 *(m.lemma for d in fact.dependencies for m in d.argument.postmodifiers)}
        if len(asked & words) > score:
            best, score = fact, len(asked & words)
    return (("answer", best),) if best is not None else ()


def run_task(task: dict, wire: str, control: str, turns: int, stats: Counter) -> dict:
    own = [tuple(t for line in task[side] for t in read_thoughts(line, perspective="other"))
           for side in ("a", "b")]
    lines = len(task["a"]) + len(task["b"])
    read_lines = sum(bool(read_thoughts(line, perspective="other"))
                     for side in ("a", "b") for line in task[side])
    stats["record_lines"] += lines
    stats["record_lines_read"] += read_lines
    asked = read_thoughts(task["question"], perspective="other")
    question = asked[0] if len(asked) == 1 else None
    stats["questions_read"] += question is not None
    said: list[list] = [[], []]
    hearsay: list[list] = [[], []]
    heard: tuple = ()
    log, result, unknown, quiet = [], None, False, 0
    for turn in range(turns):
        speaker = turn % 2
        posed = ((question,) if question is not None else ()) + heard
        if control == "parrot":
            moves = tuple(("parrot", t) for t in posed)
        elif control == "words":
            moves = _words_reply(question, own[speaker]) if turn < 2 else ()
        else:
            moves = respond_on_records(posed, own[speaker], said=tuple(said[speaker]),
                                       hearsay=tuple(hearsay[speaker]))
        if not moves:
            quiet += 1
            log.append(f"{'AB'[speaker]}: (молчит)")
            heard = ()
            if quiet >= 2:
                break
            continue
        quiet = 0
        sent = tuple(t for _, t in moves)
        said[speaker].extend(sent)
        words = [_say(t) for t in sent]
        log.append(f"{'AB'[speaker]}: " + " ".join(
            f"[{k}] {'не знаю: ' if k == 'unknown' else ''}{w}"
            for (k, _), w in zip(moves, words, strict=True)))
        for kind, thought in moves:
            stats[f"move:{kind}"] += 1
            if kind == "unknown":
                unknown = True
            if result is None and kind == "answer" and question is not None and (
                    control == "words" or _answers(question, thought)):
                result = (thought, words[sent.index(thought)])
        if result is not None:
            break
        if wire == "thought":
            arrived = tuple(thought_from_data(json.loads(json.dumps(identity_graph(t),
                                                                     ensure_ascii=False)))
                            for t in sent)
            heard = tuple(turned_thought(t) for t in arrived)
        else:
            heard = tuple(t for w in words for t in read_thoughts(w, perspective="user"))
        hearsay[1 - speaker].extend(t for t in heard if t.clause_kind != "question")
    expected = task["expected"]
    if result is not None:
        if control == "words":
            filler = {d.argument.head.lemma for d in result[0].dependencies}
            right = expected is not None and expected in filler
        else:
            right = expected is not None and _filler(question, result[0]) == expected
        verdict = "right" if right else "wrong"
    elif unknown:
        verdict = "right" if expected is None else "dont_know"
    else:
        verdict = "silent"
    stats[f"{task['kind']}:{verdict}"] += 1
    stats[verdict] += 1
    return {**task, "verdict": verdict, "answer": result[1] if result else None, "talk": log}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-kind", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wire", choices=("thought", "text"), default="thought")
    parser.add_argument("--control", choices=("none", "parrot", "words"), default="none")
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--show", type=int, default=3)
    parser.add_argument("--vocabulary", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    use_vocabulary(args.vocabulary)
    rng = random.Random(args.seed)
    tasks = [make_task(rng, kind) for kind in KINDS for _ in range(args.per_kind)]
    stats: Counter = Counter()
    done = [run_task(task, args.wire, args.control, args.turns, stats) for task in tasks]
    result = dict(sorted(stats.items()))
    print(json.dumps(result, ensure_ascii=False, indent=1))
    shown: Counter = Counter()
    for item in done:
        if shown[item["kind"]] >= args.show:
            continue
        shown[item["kind"]] += 1
        print(f"\n# {item['kind']} → {item['verdict']}: {item['question']}")
        print(f"#   A: {' / '.join(item['a'])}")
        print(f"#   B: {' / '.join(item['b'])}")
        print("\n".join("    " + line for line in item["talk"]))
    if args.output:
        args.output.write_text(json.dumps({"stats": result, "tasks": done}, ensure_ascii=False,
                                          indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
