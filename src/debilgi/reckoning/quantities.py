"""A per-question table. Skills offer inputs and an output, never call one another."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction

from debilgi.language import thinking


@dataclass(frozen=True)
class Quantity:
    kind: str
    owner: str
    unit: str
    step: int = 0


@dataclass(frozen=True)
class Fact:
    what: Quantity
    value: Fraction
    source: str
    grounds: tuple[Quantity, ...] = ()


@dataclass(frozen=True)
class Rule:
    needs: tuple[Quantity, ...]
    gives: Quantity
    how: str
    compute: Callable[..., Fraction | None]


@dataclass(frozen=True)
class Result:
    answer: Fact | None
    facts: dict[Quantity, Fact]
    missing: tuple[Quantity, ...] = ()
    conflict: bool = False


class Table:
    """Finite offers. Walk backwards first, then wake each reachable offer at most once."""

    def __init__(self) -> None:
        self.given: dict[Quantity, list[Fact]] = defaultdict(list)
        self.offers: dict[Quantity, list[Rule]] = defaultdict(list)

        self._units: dict[tuple[str, str, int], set[str]] = defaultdict(set)
        self.providers: list[Callable[[Quantity], Iterable[Rule]]] = []

    def provide(self, provider: Callable[[Quantity], Iterable[Rule]]) -> None:
        """An adapter may offer rules on demand, over the finite quantities in this problem."""
        self.providers.append(provider)

    def units(self, key: Quantity) -> set[str]:
        return self._units[key.kind, key.owner, key.step]

    def tell(self, what: Quantity, value: Fraction, source: str) -> None:
        self.units(what).add(what.unit)
        self.given[what].append(Fact(what, value, source))

    def offer(self, rule: Rule) -> None:
        self.units(rule.gives).add(rule.gives.unit)
        self.offers[rule.gives].append(rule)

    def solve(self, goal: Quantity) -> Result:
        waiting: dict[Quantity, list[int]] = defaultdict(list)
        rules: list[Rule] = []
        left: list[int] = []
        seen: set[Quantity] = set()
        pending = [goal]
        queue: deque[Fact] = deque()
        missing = []
        while pending:
            if not thinking.goes_on():
                return Result(None, {})
            target = pending.pop()
            if target in seen:
                continue
            seen.add(target)
            queue.extend(self.given.get(target, ()))
            candidates = list(self.offers.get(target, ()))
            for provider in self.providers:
                candidates.extend(provider(target))
            if target not in self.given and not candidates:
                missing.append(target)
            for rule in candidates:
                if rule.gives != target or not rule.needs:
                    raise ValueError("An offer must justify the quantity requested")
                for need in rule.needs:
                    waiting[need].append(len(rules))
                    pending.append(need)
                rules.append(rule)
                left.append(len(rule.needs))

        facts: dict[Quantity, Fact] = {}
        while queue:
            if not thinking.goes_on():
                return Result(None, facts)
            fact = queue.popleft()
            old = facts.get(fact.what)
            if old:
                if old.value != fact.value:
                    return Result(None, facts, conflict=True)
                continue
            facts[fact.what] = fact
            for index in waiting[fact.what]:
                left[index] -= 1
                if not left[index]:
                    rule = rules[index]
                    got = rule.compute(*(facts[k].value for k in rule.needs))
                    if got is not None:
                        queue.append(Fact(rule.gives, got, rule.how, rule.needs))
        if goal in facts:
            return Result(facts[goal], facts)
        return Result(None, facts, tuple(missing))
