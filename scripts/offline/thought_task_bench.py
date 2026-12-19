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

``--set hard`` (the whole talk is scored, every answer of it, over at least 8 turns):

- ``three_split``: «Оля — подруга Иры», «Петя — брат Оли», «Петя живёт в Алматы» spread over
  both agents; «Где живёт брат подруги Иры?» → алматы.
- ``three_trap``: the middle link is about someone else: «не знаю».
- ``polar_yes`` / ``polar_no``: «Живёт ли брат Оли в Москве?» on «Петя (не) живёт в Москве»:
  да / нет.
- ``polar_other``: the record holds something else («Петя живёт в Казани»): an answer that says
  so (казань); «да» or «нет» is wrong.
- ``polar_trap``: the record is about the possessor («Оля живёт в Москве»): «не знаю».
- ``conflict``: «Петя работает врачом» and «Петя работает поваром»: right only if both are said
  as a dispute; one of them given as the answer is wrong, and a dispute on any other task is
  wrong.

``--set harder`` (scored as ``hard``):

- ``four_split`` / ``four_trap``: four records to the answer («Где живёт брат подруги сестры
  Иры?»), or one middle link about someone else («не знаю»).
- ``noisy``: two steps among 8 records more for each agent, some of them close: the same
  relation of another, another relation of the same one, the same verb about the one named
  through, something else about the one asked.
- ``paraphrase``: the question asked another way («Ты знаешь, где живёт…», «В каком городе…»,
  «Кем по профессии…») and «x — y» said another way («x — это y», «У Оли есть брат Петя»).
- ``changed``: «(Раньше) Петя жил в Москве» and «(Теперь) Петя живёт в Казани»: казань; the
  past is no dispute.
- ``changed_past_only``: only the past: any answer about now is wrong.
- ``polar_changed``: «Живёт ли брат Оли в Москве?» on that pair: казань.

An answer in another tense than the question («жил») counts as no answer about now.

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
HARD = ("three_split", "three_trap", "polar_yes", "polar_no", "polar_other", "polar_trap",
        "conflict")
# a relation in the genitive, for a person named through two others («брат подруги Иры»)
REL_GENITIVE = {"брат": "брата", "друг": "друга", "сосед": "соседа", "муж": "мужа",
                "сын": "сына", "отец": "отца", "сестра": "сестры", "подруга": "подруги",
                "соседка": "соседки", "жена": "жены", "дочь": "дочери", "мать": "матери",
                "внук": "внука", "дядя": "дяди", "коллега": "коллеги", "начальник": "начальника",
                "племянник": "племянника", "дед": "деда", "внучка": "внучки", "тётя": "тёти",
                "начальница": "начальницы", "племянница": "племянницы", "бабушка": "бабушки"}
# yes/no questions and the negated statement of each verb: (polar forms, negated statement)
POLAR = {"жить": (("{} живёт в {}?", "Живёт ли {} в {}?"), "{} не живёт в {}."),
         "работать": (("{} работает {}?", "Работает ли {} {}?"), "{} не работает {}."),
         "любить": (("{} любит {}?", "Любит ли {} {}?"), "{} не любит {}."),
         "учиться": (("{} учится в {}?", "Учится ли {} в {}?"), "{} не учится в {}."),
         "пить": (("{} пьёт {}?", "Пьёт ли {} {}?"), "{} не пьёт {}."),
         "водить": (("{} водит {}?", "Водит ли {} {}?"), "{} не водит {}.")}

HARDER = ("four_split", "four_trap", "noisy", "paraphrase", "changed", "changed_past_only",
          "polar_changed")
# the past of each verb, by the gender of who did it
PAST = {"жить": ("{} жил в {}.", "{} жила в {}."),
        "работать": ("{} работал {}.", "{} работала {}."),
        "любить": ("{} любил {}.", "{} любила {}."),
        "учиться": ("{} учился в {}.", "{} училась в {}."),
        "пить": ("{} пил {}.", "{} пила {}."), "водить": ("{} водил {}.", "{} водила {}.")}
# what tells that a record is of now or of before (said with the record, or not at all)
NOW = ("", "Сейчас ", "Теперь ")
BEFORE = ("", "Раньше ")
# other ways to ask the same (test data of the bench, not words of any reply)
ASK_AGAIN = {"жить": ("А где живёт {}?", "{} где живёт?", "Скажи, где живёт {}?",
                      "Ты знаешь, где живёт {}?", "В каком городе живёт {}?"),
             "работать": ("А кем работает {}?", "{} кем работает?", "Кем по профессии работает {}?",
                          "Ты знаешь, кем работает {}?"),
             "любить": ("А что любит {}?", "{} что любит?", "Скажи, что любит {}?",
                        "Ты знаешь, что любит {}?"),
             "учиться": ("А где учится {}?", "{} где учится?", "Ты знаешь, где учится {}?"),
             "пить": ("А что пьёт {}?", "{} что пьёт?", "Ты знаешь, что пьёт {}?"),
             "водить": ("А что водит {}?", "{} что водит?", "Ты знаешь, что водит {}?")}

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


def _tense(thought) -> str:
    return dict(thought.predicate.features).get("tense", "present")


def _changed(question, thought, who: str | None = None) -> list[str]:
    """Roles of a yes/no question that the move fills with something else. The person asked
    about may be named by the name the task gave them (``who``)."""
    held = {d.role: d.argument for d in thought.dependencies}
    return [d.role for d in question.dependencies
            if d.role not in held or not (
                _same_thing(d.argument, held[d.role])
                or (d.role == "subject" and who is not None
                    and held[d.role].head.lemma == who and not held[d.role].postmodifiers))]


def _answers(question, thought, who: str | None = None) -> bool:
    """The move answers the question as asked: same verb, same things in the places the
    question names, a statement. A yes/no question is also answered by a move about the same
    person that puts something else in one other place (a correction)."""
    if (thought.clause_kind == "question" or thought.predicate.lemma != question.predicate.lemma):
        return False
    if question.focus_role is None:
        changed = _changed(question, thought, who)
        held = {d.role for d in thought.dependencies}
        return (len(changed) <= 1 and "subject" not in changed
                and all(r in held for r in changed))
    held = {d.role: d.argument for d in thought.dependencies}
    return all(d.role in held and _same_thing(d.argument, held[d.role])
               for d in question.dependencies if d.role != question.focus_role)


def _filler(question, thought, who: str | None = None) -> str | None:
    if question.focus_role is None:
        changed = _changed(question, thought, who)
        if changed:
            return next(d.argument.head.lemma for d in thought.dependencies
                        if d.role == changed[0])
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


def _spread(rng, lines, first, second):
    """Records over the two agents, each getting at least one."""
    while True:
        sides = [rng.random() < 0.5 for _ in lines]
        if any(sides) and not all(sides):
            break
    for line, side in zip(lines, sides, strict=True):
        (first if side else second).append(line)


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def make_hard_task(rng: random.Random, kind: str) -> dict:
    taken: set[str] = set()
    x, gender = _person(rng, taken)
    y, y_gender = _person(rng, taken)
    z, _ = _person(rng, taken)
    verb = rng.choice(tuple(VERBS))
    ask, tell, values = VERBS[verb]
    forms, negated = POLAR[verb]
    value, expected = rng.choice(values)
    other_value, other_expected = rng.choice([v for v in values if v[1] != expected])
    identity, described = _identity(rng, x, gender, y)
    first: list[str] = []
    second: list[str] = []
    if kind in {"three_split", "three_trap"}:
        relation = rng.choice(RELATIONS[y_gender])
        link = rng.choice((f"{y} — {relation} {GENITIVE[z]}.",
                           f"{_upper(relation)} {GENITIVE[z]} — {y}."))
        outer = described.split()[0]
        question = ask.format(f"{outer} {REL_GENITIVE[relation]} {GENITIVE[z]}")
        if kind == "three_trap":  # the middle link is about someone else
            w, _ = _person(rng, taken)
            identity = _identity(rng, x, gender, w)[0]
        _spread(rng, [link, identity, tell.format(x, value)], first, second)
        expected = expected if kind == "three_split" else None
    else:
        holders = [first, second]
        rng.shuffle(holders)
        one, other = holders
        one.append(identity)
        if kind == "conflict":
            rng.choice(holders).append(tell.format(x, value))
            rng.choice(holders).append(tell.format(x, other_value))
            question = ask.format(described)
            expected = "conflict"
        else:
            question = rng.choice(forms).format(described, value)
            question = _upper(question)
            if kind == "polar_yes":
                other.append(tell.format(x, value))
                expected = "да"
            elif kind == "polar_no":
                other.append(negated.format(x, value))
                expected = "нет"
            elif kind == "polar_other":
                other.append(tell.format(x, other_value))
                expected = other_expected
            else:  # polar_trap: the same verb and value, about the possessor
                other.append(tell.format(y, value))
                expected = None
    for holder in (first, second):
        for _ in range(3):
            a, a_gender = _person(rng, taken)
            if rng.random() < 0.4:
                b, _ = _person(rng, taken)
                holder.append(_identity(rng, a, a_gender, b)[0])
            else:
                v = rng.choice(tuple(VERBS))
                holder.append(VERBS[v][1].format(a, rng.choice(VERBS[v][2])[0]))
        rng.shuffle(holder)
    return {"kind": kind, "a": first, "b": second, "question": question, "expected": expected,
            "who": x.lower()}


def _said_who(rng, x, relation, genitive, paraphrase):
    """«x — брат Оли» in one of the ways it is said."""
    forms = [f"{x} — {relation} {genitive}.", f"{_upper(relation)} {genitive} — {x}."]
    if paraphrase:
        forms += [f"{x} — это {relation} {genitive}.", f"У {genitive} есть {relation} {x}."]
    return rng.choice(forms)


def make_harder_task(rng: random.Random, kind: str) -> dict:
    taken: set[str] = set()
    people = [_person(rng, taken) for _ in range(4)]
    (x, gender), (y, y_gender), (z, z_gender), (w, w_gender) = people
    verb = rng.choice(tuple(VERBS))
    ask, tell, values = VERBS[verb]
    forms, _ = POLAR[verb]
    value, expected = rng.choice(values)
    other_value, other_expected = rng.choice([v for v in values if v[1] != expected])
    past = PAST[verb][gender == "f"]
    rel_x = rng.choice(RELATIONS[gender])  # x is rel_x of y
    lines: list[str] = []
    noise = 3
    paraphrase = kind == "paraphrase"
    if kind in {"four_split", "four_trap"}:
        rel_y, rel_z = rng.choice(RELATIONS[y_gender]), rng.choice(RELATIONS[z_gender])
        # x — rel_x of y; y — rel_y of z; z — rel_z of w
        described = f"{rel_x} {REL_GENITIVE[rel_y]} {REL_GENITIVE[rel_z]} {GENITIVE[w]}"
        question = ask.format(described)
        middle = GENITIVE[z] if kind == "four_split" else GENITIVE[_person(rng, taken)[0]]
        lines = [_said_who(rng, x, rel_x, GENITIVE[y], False),
                 _said_who(rng, y, rel_y, middle, False),
                 _said_who(rng, z, rel_z, GENITIVE[w], False), tell.format(x, value)]
        expected = expected if kind == "four_split" else None
    else:
        described = f"{rel_x} {GENITIVE[y]}"
        lines = [_said_who(rng, x, rel_x, GENITIVE[y], paraphrase)]
        if kind == "noisy":
            noise = 8
            question = ask.format(described)
            lines.append(tell.format(x, value))
            # records that come close: the same relation of another, another relation of the same
            # one, the same verb about the one named through, something else about the one asked
            same = rel_x if z_gender == gender else rng.choice(RELATIONS[z_gender])
            near_rel = rng.choice([r for r in RELATIONS[w_gender] if r != rel_x])
            lines += [_said_who(rng, z, same, GENITIVE[w], False),
                      _said_who(rng, w, near_rel, GENITIVE[y], False),
                      tell.format(y, other_value)]
            else_verb = rng.choice([v for v in VERBS if v != verb])
            lines.append(VERBS[else_verb][1].format(x, rng.choice(VERBS[else_verb][2])[0]))
        elif paraphrase:
            question = rng.choice((ask, *ASK_AGAIN[verb])).format(described)
            question = _upper(question)
            lines.append(tell.format(x, value))
        elif kind == "changed":
            question = ask.format(described)
            lines += [rng.choice(BEFORE) + past.format(x, other_value),
                      rng.choice(NOW) + tell.format(x, value)]
        elif kind == "changed_past_only":
            question = ask.format(described)
            lines.append(rng.choice(BEFORE) + past.format(x, value))
            expected = None
        else:  # polar_changed: it was so before, it is not so now
            question = _upper(rng.choice(forms).format(described, other_value))
            lines += [rng.choice(BEFORE) + past.format(x, other_value),
                      rng.choice(NOW) + tell.format(x, value)]
    first: list[str] = []
    second: list[str] = []
    _spread(rng, lines, first, second)
    others = [(n, "m") for n in MEN if n not in taken] + [(n, "f") for n in WOMEN if n not in taken]
    for holder in (first, second):
        for _ in range(noise):  # about people outside the task, who may come up more than once
            a, a_gender = rng.choice(others)
            if rng.random() < 0.4:
                b, _ = rng.choice([p for p in others if p[0] != a])
                holder.append(_identity(rng, a, a_gender, b)[0])
            else:
                v = rng.choice(tuple(VERBS))
                holder.append(VERBS[v][1].format(a, rng.choice(VERBS[v][2])[0]))
        rng.shuffle(holder)
    return {"kind": kind, "a": first, "b": second, "question": question, "expected": expected,
            "who": x.lower()}


def run_task(task: dict, wire: str, control: str, turns: int, stats: Counter,
             full: bool = False, rules: tuple = (), hedges: tuple = (), alike=None) -> dict:
    own = [tuple(t for line in task[side] for t in read_thoughts(line, perspective="other"))
           for side in ("a", "b")]
    lines = len(task["a"]) + len(task["b"])
    read_lines = sum(bool(read_thoughts(line, perspective="other"))
                     for side in ("a", "b") for line in task[side])
    stats["record_lines"] += lines
    stats["record_lines_read"] += read_lines
    asked = read_thoughts(task["question"], perspective="other")
    # «Ты знаешь, где живёт брат Оли?» reads as two thoughts; the question is the one asked
    questions = [t for t in asked if t.clause_kind == "question"]
    question = asked[0] if len(asked) == 1 else (questions[0] if len(questions) == 1 else None)
    stats["questions_read"] += question is not None
    said: list[list] = [[], []]
    hearsay: list[list] = [[], []]
    heard: tuple = ()
    log, result, unknown, quiet = [], None, False, 0
    answers: list = []
    asserted: list = []  # every answer move to the question, right or not
    guesses: list = []  # what a guess put in the asked place
    conflicts = 0
    for turn in range(turns):
        speaker = turn % 2
        posed = ((question,) if question is not None else ()) + heard
        if control == "parrot":
            moves = tuple(("parrot", t) for t in posed)
        elif control == "words":
            moves = _words_reply(question, own[speaker]) if turn < 2 else ()
        else:
            moves = respond_on_records(posed, own[speaker], said=tuple(said[speaker]),
                                       hearsay=tuple(hearsay[speaker]), rules=rules,
                                       hedges=hedges, alike=alike)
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
            if kind == "guess" and wire == "text" and words[sent.index(thought)] == "?":
                continue  # a guess with no words to say it in was not said
            stats[f"move:{kind}"] += 1
            if kind == "unknown":
                unknown = True
            if kind == "conflict":
                conflicts += 1
            if (kind == "answer" and question is not None and control != "words"
                    and _tense(thought) != _tense(question)):
                unknown = True  # what was so before is no answer to what is so now
                continue
            if kind == "guess" and question is not None and _tense(thought) == _tense(
                    question) and _answers(question, thought, task.get("who")):
                guesses.append(_filler(question, thought, task.get("who")))
            if kind == "answer" and question is not None and control != "words" and _answers(
                    question, thought, task.get("who")):
                asserted.append(_filler(question, thought, task.get("who")))
            if kind == "answer" and question is not None and (
                    control == "words" or _answers(question, thought, task.get("who"))):
                answers.append(thought)
                if result is None:
                    result = (thought, words[sent.index(thought)])
        if result is not None and not full:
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
    if control != "words" and full and (conflicts or expected == "conflict"):
        if expected != "conflict":
            verdict = "wrong"  # a dispute where the records agree
        elif conflicts:
            verdict = "right"
        elif answers:
            verdict = "wrong"  # one side of the dispute given as the answer
        else:
            verdict = "dont_know" if unknown else "silent"
    elif result is not None:
        if control == "words":
            filler = {d.argument.head.lemma for d in result[0].dependencies}
            right = expected is not None and expected in filler
        else:
            right = expected is not None and all(_filler(question, a, task.get("who")) == expected
                                                 for a in (answers if full else [result[0]]))
        verdict = "right" if right else "wrong"
    elif unknown:
        verdict = "right" if expected is None else "dont_know"
    else:
        verdict = "silent"
    stats[f"{task['kind']}:{verdict}"] += 1
    stats[verdict] += 1
    return {**task, "verdict": verdict, "answer": result[1] if result else None, "talk": log,
            "asserted": asserted, "guesses": guesses, "unknown": unknown}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-kind", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wire", choices=("thought", "text"), default="thought")
    parser.add_argument("--control", choices=("none", "parrot", "words"), default="none")
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--set", choices=("easy", "hard", "harder"), default="easy",
                        help="hard: three steps, yes/no questions, records that disagree; "
                             "the whole talk is scored, not only its first answer")
    parser.add_argument("--show", type=int, default=3)
    parser.add_argument("--vocabulary", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    use_vocabulary(args.vocabulary)
    rng = random.Random(args.seed)
    hard = args.set != "easy"
    maker, kinds = {"easy": (make_task, KINDS), "hard": (make_hard_task, HARD),
                    "harder": (make_harder_task, HARDER)}[args.set]
    tasks = [maker(rng, kind) for kind in kinds for _ in range(args.per_kind)]
    stats: Counter = Counter()
    done = [run_task(task, args.wire, args.control, max(args.turns, 8) if hard else args.turns,
                     stats, full=hard) for task in tasks]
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
