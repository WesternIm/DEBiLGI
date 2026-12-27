"""Learn relations between named columns. No domain vocabulary in the solver."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from debilgi.reckoning import measures, shares
from debilgi.reckoning.quantities import Quantity, Rule, guard_truth

Operation = Callable[..., Fraction | None]


@dataclass(frozen=True)
class Kind:
    unit: str
    switch: str
    role: str
    name: str


def word(text):
    return measures.lemma(text)[0]


def _learn(rows):
    if len(rows[0]) == 2:
        # Constant scale or a repeated operand. Require a unique model in both directions.
        scales = {y / x for x, y in rows if x}
        options = []
        if len(scales) == 1:
            scale = scales.pop()
            options.append(lambda x: x * scale)
        for op in shares.SIGN_WAYS[-2:]:
            options.append(lambda x, f=op: f(x, 2))
    else:
        options = shares.ASKED_WAYS
    matches = [f for f in options if all(f(*r[:-1]) == r[-1] for r in rows)]
    return matches[0] if len(matches) == 1 else None


def _inverse(rows, index, forward):
    """Exchange columns and check each prediction against the original relation."""

    def swapped(row):
        return (*row[:index], row[-1], *row[index + 1 : -1], row[index])

    back = _learn([swapped(row) for row in rows])
    if not back and len(rows[0]) == 3:
        rev = _learn([(b, a, c) for a, b, c in map(swapped, rows)])
        if rev:

            def back(a, b):
                return rev(b, a)

    if not back:
        return None

    def verified(*values):
        n = back(*values)
        if n is None or n < 0:
            return None
        args = (*values[:index], n, *values[index + 1 :])
        return n if forward(*args) == values[index] else None

    return verified


@dataclass(frozen=True)
class Relation:
    kinds: tuple[str, ...]
    guard: str | tuple[str, ...]
    source: str
    directions: tuple[Operation, ...]

    @property
    def guard_kinds(self) -> tuple[str, ...]:
        """The old single-string declaration and in-memory conjunctions."""
        if isinstance(self.guard, str):
            return (self.guard,) if self.guard else ()
        if not isinstance(self.guard, tuple) or any(
            not isinstance(k, str) or not k for k in self.guard
        ):
            raise ValueError("Relation guards must name declared kinds")
        return tuple(dict.fromkeys(self.guard))

    def rules(self, keys, condition=()):
        """Compile an already-bound relation, retaining each guard in its proof.

        Lesson.bind and the on-demand providers bind *all* guard_kinds.
        Empty conditions are also used intentionally for algebraic tests and
        unguarded relations; this helper cannot resolve lesson units itself.
        """
        condition = tuple(dict.fromkeys(condition))
        operands = len(keys) - 1
        for i, op in enumerate(self.directions):
            inputs = list(keys[:-1])
            if i < len(inputs):
                inputs[i] = keys[-1]

            def run(*values, f=op):
                if len(values) != operands + len(condition) or any(
                    guard_truth(value) is not True for value in values[operands:]
                ):
                    return None
                result = f(*values[:operands])
                return result if result is not None and result >= 0 else None

            yield Rule((*inputs, *condition), keys[i], self.source, run, guards=condition)


def relation(kinds, rows, guard="", source="relation"):
    if not rows or any(len(row) != len(kinds) for row in rows):
        return None
    forward = _learn(rows)
    if not forward:
        return None
    ops = [_inverse(rows, i, forward) for i in range(len(kinds) - 1)]
    if all(ops):
        return Relation(kinds, guard, source, (*ops, forward))
    return None


@dataclass
class Lesson:
    kinds: dict[str, Kind] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)
    questions: dict[str, str] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    operations: dict[str, Operation] = field(default_factory=dict)
    per: set[str] = field(default_factory=set)
    connectors: set[str] = field(default_factory=set)
    boundaries: dict[str, str] = field(default_factory=dict)
    scopes: dict[str, str] = field(default_factory=dict)
    portion: Relation | None = None
    changes: dict[str, Relation] = field(default_factory=dict)
    relations: list[Relation] = field(default_factory=list)

    def role(self, role):
        return next((k for k, v in self.kinds.items() if v.role == role), None)

    def guard_kinds(self, link: Relation) -> tuple[str, ...]:
        kinds = link.guard_kinds
        if any(k not in self.kinds for k in kinds):
            raise ValueError("Relation guards must name declared kinds")
        return kinds

    def bind(self, table, owner, states, scopes):
        for link in self.relations:
            if any(k in scopes and scopes[k] not in link.kinds for k in link.kinds):
                continue

            def key(k):
                return states.get(k, Quantity(k, owner, self.kinds[k].unit))

            keys = tuple(key(k) for k in link.kinds)
            guards = tuple(key(k) for k in self.guard_kinds(link))
            for rule in link.rules(keys, guards):
                table.offer(rule)


@lru_cache
def load(path: Path, stamp: int):
    result = Lesson()
    examples = defaultdict(list)
    links = []
    actions = set()
    for line in path.read_text("utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, *data = line.split("|")
        if name == "type":
            result.kinds[data[0]] = Kind(*data[1:])
        elif name == "link":
            output, first, second, guard, source = data
            links.append((tuple(k for k in (first, second, output) if k), guard, source))
        elif name == "alias":
            result.units[data[0]] = data[1]
        elif name.isdigit():
            verb, amount = data[0].split()
            actions.add(word(verb))
            examples[word(verb)].append(tuple(map(Fraction, (name, amount, data[1]))))
        elif "[" in data[0]:
            cue = data[0].split("[")[1].split("]")[0]
            labels = result.questions if line.endswith("?") else result.labels
            kind, _, scope = name.partition("@")
            if kind == "per":
                result.per.add(word(cue))
                continue
            if kind == "connector":
                result.connectors.add(word(cue))
                continue
            labels[word(cue)] = kind
            scope, _, edge = scope.partition(":")
            if edge:
                result.boundaries[word(cue)] = edge
            if scope:
                result.scopes[word(cue)] = scope
        else:
            examples[name].append(tuple(map(Fraction, data)))
    for name, rows in examples.items():
        if op := _learn(rows):
            result.operations[name] = op
        if name == "portion":
            result.portion = relation(("prior", "ratio", "amount"), rows, source=name)
        if name in actions and (
            change := relation(("prior", "amount", "after"), rows, source=name)
        ):
            result.changes[name] = change
    for kinds, guard, source in links:
        if link := relation(kinds, examples[kinds[-1]], guard, source):
            result.guard_kinds(link)
            result.relations.append(link)
    return result
