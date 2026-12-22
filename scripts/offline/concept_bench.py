"""Я8: does the agent think in its own concepts, or in Russian words?

Every word in what the agent remembers is replaced by an opaque concept number («c7»), the
agent reasons on that, and what it concludes is turned back into words through the same
bindings. Where the result differs from reasoning on the words themselves, thinking leans on a
Russian word somewhere. Prints one line per case: same, differs (with both) or fails.

Run: PYTHONPATH=src python scripts/offline/concept_bench.py
"""

from __future__ import annotations

import os
import sys
import traceback
from dataclasses import fields, is_dataclass, replace

for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE",
             "CONCEPTS"):
    os.environ.setdefault(f"DEBILGI_THOUGHT_{flag}", "1")

from debilgi.language.productive_nlg import ConceptLexeme  # noqa: E402
from debilgi.language.semantic_graph import (  # noqa: E402
    extract_meanings,
    infer_meanings,
    meaning_query,
    moves_on_records,
    proposition_key,
    read_thoughts,
)


class Bindings:
    """Word ↔ concept number: the only place the agent's words live in this run. Thinking asks
    it what only words know (``same_family``, ``kindred``, ``means``), by concept number."""

    def __init__(self):
        self.of: dict[str, str] = {}
        self.word: dict[str, str] = {}

    def concept(self, word: str) -> str:
        if word not in self.of:
            number = f"c{len(self.of) + 1}"
            self.of[word], self.word[number] = number, word
        return self.of[word]

    def _words(self, a, b):
        return self.word.get(a), self.word.get(b)

    def same_family(self, a, b):
        from debilgi.language.lexical_matching import verb_family
        left, right = self._words(a, b)
        return left is not None and right is not None and verb_family(left, right)

    def kindred(self, a, b):
        from debilgi.language.lexical_matching import root_family
        left, right = self._words(a, b)
        return left is not None and right is not None and root_family(left, right)

    def means(self, concept, primitive):
        from debilgi.language.semantic_graph import _PRIMITIVES
        return self.word.get(concept) in _PRIMITIVES[primitive]


def _on_concepts(run, inputs, bindings):
    """Run thinking with the binding between it and the words."""
    from debilgi.language.semantic_graph import install_binding
    before = install_binding(bindings)
    try:
        return run(inputs)
    finally:
        install_binding(before)


def _map(value, lexeme):
    if isinstance(value, ConceptLexeme):
        return lexeme(value)
    if isinstance(value, tuple):
        return tuple(_map(v, lexeme) for v in value)
    if is_dataclass(value) and not isinstance(value, type):
        changes = {}
        for f in fields(value):
            item = getattr(value, f.name)
            mapped = _map(item, lexeme)
            if mapped is not item:
                changes[f.name] = mapped
        return replace(value, **changes) if changes else value
    return value


def to_concepts(value, bindings: Bindings):
    """Words to concept numbers. What the reading knew of a word (that it is a name) goes into
    the concept's own mark, as the interface between words and concepts would keep it."""
    from debilgi.language.semantic_graph import named

    def lexeme(x):
        number = bindings.concept(x.lemma)
        kind = x.entity_kind or ("name" if x.part_of_speech in {"noun", "proper_noun"}
                                 and named(x.lemma) else None)
        return replace(x, lemma=number, surface=f"{number}:{bindings.concept(x.surface)}",
                       entity_kind=kind)
    return _map(value, lexeme)


def to_words(value, bindings: Bindings):
    def lexeme(x):
        word = bindings.word.get(x.lemma, x.lemma)
        kind = None if x.entity_kind == "name" else x.entity_kind
        said = x.surface.split(":", 1)[1] if ":" in (x.surface or "") else x.surface
        return replace(x, lemma=word, entity_kind=kind, surface=bindings.word.get(said, said))
    return _map(value, lexeme)


def _records(*lines):
    return tuple(r for i, line in enumerate(lines) for r in extract_meanings(line, f"e{i}"))


def _keys(thoughts):
    from debilgi.language.productive_nlg import ClauseThought
    return sorted(repr(proposition_key(t)) if isinstance(t, ClauseThought) else repr(t)
                  for t in thoughts)


def _strings_back(value, bindings: Bindings):
    """Concept numbers inside plain values (sets of names, dict keys) back to words."""
    if isinstance(value, str) and value.startswith("⟨"):  # an event as a node
        from debilgi.language.semantic_graph import _frame

        verb, _, rest = value[1:-1].partition("|")
        return _frame(_strings_back(verb, bindings), sorted(
            (role, _strings_back(head, bindings)) for role, _, head in (
                part.partition("=") for part in rest.split(";"))))
    if isinstance(value, str):
        return bindings.word.get(value, value)
    if isinstance(value, (tuple, list, set, frozenset)):
        return type(value)(_strings_back(v, bindings) for v in value)
    if isinstance(value, dict):
        return {_strings_back(k, bindings): _strings_back(v, bindings) for k, v in value.items()}
    return value


def _strings_in(value, bindings: Bindings):
    if isinstance(value, str):
        return bindings.concept(value)
    if isinstance(value, (tuple, list, set, frozenset)):
        return type(value)(_strings_in(v, bindings) for v in value)
    return value


def case_infer(lines):
    def run(records):
        return tuple(p.thought for p in infer_meanings(records))
    return run, _records(*lines)


def case_moves(lines, question):
    asked = next(t for t in read_thoughts(question, perspective="user")
                 if t.clause_kind == "question")
    facts = tuple(t for line in lines for t in read_thoughts(line, perspective="user")
                  if t.clause_kind == "statement")

    def run(inputs):
        q, f = inputs
        return tuple(t for _, t in moves_on_records(q, f))
    return run, (asked, facts)


def case_what_if(lines, question):
    from debilgi.language.generative_planner import _what_if
    query = meaning_query(question)

    def run(inputs):
        records, assumption = inputs
        turned, kept = _what_if(records, assumption)
        return tuple(t for t, _ in turned) + ((kept[0],) if kept else ())
    return run, (_records(*lines), query.assumption)


def case_story(lines, question):
    from debilgi.language.generative_planner import _cause_story
    asked = meaning_query(question).proposition

    def run(inputs):
        records, thought = inputs
        return tuple((_cause_story(records, thought) or {}).get("story", ()))
    return run, (_records(*lines), asked)


def case_standing(lines, later):
    from debilgi.language.generative_planner import standing_records
    told, now = _records(*lines), _records(*later)
    times = {r.meaning_id: "1" for r in told} | {r.meaning_id: "2" for r in now}

    def run(inputs):
        records, said_now = inputs
        kept = standing_records(records, times, frozenset(),
                                tuple(("2", t, "later") for r in said_now for t in r.conclusions))
        return tuple(t for r in kept if r.kind == "cause" for t in r.conclusions)
    return run, (told, now)


def case_rules():
    from debilgi.language.proposition_memory import learned_rules
    from debilgi.language.semantic_graph import induce_rules
    son = [("p1", ("Серёжа — брат Веры.", "Вера — дочь Бори."), "Серёжа — сын Бори."),
           ("p2", ("Рома — брат Юли.", "Юля — дочь Гали."), "Рома — сын Гали."),
           ("p3", ("Егор — брат Нины.", "Нина — дочь Веры."), "Егор — сын Веры.")]

    def one(line):
        return read_thoughts(line, perspective="other")[0]

    cases = tuple((who, tuple(one(h) for h in held), one(words)) for who, held, words in son)
    records = tuple(one(x) for x in ("Антон — брат Лены.", "Лена — дочь Наташи.",
                                     "Антон живёт в Омске."))

    def run(inputs):
        taught, held, question = inputs
        rows = [{"rule": rule, "names": names, "actor_id": who, "observed_at": f"2026-12-0{i}",
                 "source_event_id": f"e{i}", "source": "test", "polarity": 1}
                for i, (who, facts, fact) in enumerate(taught, 1)
                for rule, names in induce_rules(fact, facts)]
        return tuple(t for _, t in moves_on_records(question, held, rules=learned_rules(rows)))
    return run, (cases, records, one("Где живёт сын Наташи?"))


def case_dispute():
    from debilgi.language.generative_planner import _says_otherwise

    def one(line):
        return read_thoughts(line, perspective="user")[0]

    pairs = tuple((one(a), one(b)) for a, b in (
        ("Я живу в Бишкеке", "Я живу в Москве"), ("Я читал журнал", "Я читал книгу"),
        ("Я не замужем", "Я замужем"), ("Я работаю врачом", "Я живу в Москве")))
    places = frozenset({("жить", "location", "present")})

    def run(inputs):
        given, single = inputs
        return tuple(now for now, then in given if _says_otherwise(now, then, False, single))
    return run, (pairs, places), "places"


def case_kin():
    from debilgi.language.communication import reader_goal
    from debilgi.language.generative_planner import _kin_cause_guess
    from debilgi.language.structured_utterance import analyze_structured_utterance
    goal = reader_goal(analyze_structured_utterance("почему я не высыпаюсь?"))

    def run(inputs):
        records, asked = inputs
        found = _kin_cause_guess(goal, asked, records)
        return (found.plan.claim,) if found else ()
    return run, (_records("я не сплю, потому что не могу уснуть"),
                 meaning_query("почему я не высыпаюсь?").proposition)


def case_images():
    from debilgi.language.semantic_graph import thought_graph
    lines = ("я пью сок", "я пью чай", "я наливаю сок в стакан", "я наливаю чай в стакан",
             "я пью отвар", "я наливаю отвар в стакан", "я читаю книгу")
    thoughts = tuple(t for line in lines for t in read_thoughts(line, perspective="user"))

    def run(given):
        edges = thought_graph(given)
        return tuple(sorted((a, r, b) for (a, r, b), _ in edges.items()))
    return run, thoughts, "plain"


def case_had_one():
    lines = ("У Оли есть брат Петя", "Петя живёт в Алматы")

    def one(line):
        return read_thoughts(line, perspective="other")[0]

    def run(inputs):
        question, facts = inputs
        return tuple(t for _, t in moves_on_records(question, facts))
    return run, (one("Где живёт брат Оли?"), tuple(one(x) for x in lines))


COFFEE = ("мне не нравится моя работа, потому что я не высыпаюсь",
          "я не высыпаюсь, потому что не могу уснуть",
          "я не могу уснуть, потому что пью кофе")
FAMILY = ("Оля — подруга Иры", "Петя — брат Оли", "Петя живёт в Алматы")

CASES = {
    "выводы из причин": lambda: case_infer(COFFEE),
    "выводы из фактов": lambda: case_infer(FAMILY),
    "ответ по записям": lambda: case_moves(FAMILY, "Где живёт брат подруги Иры?"),
    "а если бы": lambda: case_what_if(COFFEE, "а если бы я не пил кофе?"),
    "история причин": lambda: case_story(COFFEE, "почему мне не нравится работа?"),
    "пересмотр знания": lambda: case_standing(COFFEE[2:], ("я теперь не пью кофе",)),
    "выученные правила": case_rules,
    "спор о себе": case_dispute,
    "граф мыслей": case_images,
    "догадка по корню": case_kin,
    "семья глаголов": lambda: case_what_if(COFFEE, "а если бы я не выпил кофе?"),
    "у Оли есть брат": case_had_one,
}


def main() -> int:
    same = 0
    for name, build in CASES.items():
        try:
            built = build()
            run, inputs, how = (*built, "thoughts")[:3]
            plain = run(inputs)
            bindings = Bindings()
            if how == "places":
                thoughts, places = inputs
                moved = (to_concepts(thoughts, bindings),
                         frozenset((bindings.concept(v), r, t) for v, r, t in places))
                thought = to_words(_on_concepts(run, moved, bindings), bindings)
            elif how == "plain":
                thought = _strings_back(
                    _on_concepts(run, to_concepts(inputs, bindings), bindings), bindings)
            else:
                thought = to_words(
                    _on_concepts(run, to_concepts(inputs, bindings), bindings), bindings)
        except Exception:  # noqa: BLE001 - the bench reports every failure
            print(f"{name}: ошибка\n" + traceback.format_exc(limit=3))
            continue
        if _keys(plain) == _keys(thought):
            same += 1
            print(f"{name}: так же ({len(plain)})")
        else:
            def show(items):
                return [getattr(getattr(t, "predicate", None), "lemma", t) for t in items][:6]
            print(f"{name}: иначе\n  словами:  {show(plain)}\n  понятиями: {show(thought)}")
    print(f"итого: {same} из {len(CASES)} без слов так же")
    return 0


if __name__ == "__main__":
    sys.exit(main())
