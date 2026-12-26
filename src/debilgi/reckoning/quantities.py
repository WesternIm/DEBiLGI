"""A per-question table. Skills offer inputs and an output, never call one another."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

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
    # A declared guard is a prerequisite, not an implicit conversion of
    # arbitrary numerical quantities to truth values.
    guards: tuple[Quantity, ...] = ()


def guard_truth(value: object) -> bool | None:
    """Read a *declared* guard in the table's exact binary domain.

    Traits are currently represented as Fraction(1) / Fraction(0). Accept
    those, bools and integer 1 / 0, but not nonzero truthiness, strings,
    floats or other quantities. None means no valid binary evidence.
    """
    if isinstance(value, (int, Fraction)) and value in (0, 1):
        return value == 1
    return None


@dataclass(frozen=True)
class GuardBlock:
    """One blocked prerequisite of one reachable offer, not a global verdict."""

    gives: Quantity
    how: str
    guard: Quantity
    status: Literal["false", "missing", "unknown"]


@dataclass(frozen=True)
class Result:
    answer: Fact | None
    facts: dict[Quantity, Fact]
    missing: tuple[Quantity, ...] = ()
    conflict: bool = False
    # Even when one route is blocked, a different complete proof may answer.
    guard_blocks: tuple[GuardBlock, ...] = ()
    exhausted: bool = False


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
                return Result(None, {}, exhausted=True)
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
                if any(guard not in rule.needs for guard in rule.guards):
                    raise ValueError("A guard must be a prerequisite of its offer")
                for need in rule.needs:
                    waiting[need].append(len(rules))
                    pending.append(need)
                rules.append(rule)
                left.append(len(rule.needs))

        facts: dict[Quantity, Fact] = {}
        declared_guards = {guard for rule in rules for guard in rule.guards}

        def wake(index: int) -> None:
            rule = rules[index]
            if any(guard_truth(facts[k].value) is not True for k in rule.guards):
                return
            got = rule.compute(*(facts[k].value for k in rule.needs))
            if got is not None:
                queue.append(Fact(rule.gives, got, rule.how, rule.needs))

        while queue:
            if not thinking.goes_on():
                return Result(None, facts, exhausted=True)
            fact = queue.popleft()
            old = facts.get(fact.what)
            if old:
                if old.value != fact.value:
                    return Result(None, facts, conflict=True)
                # Python considers e.g. float(1) equal to Fraction(1). Only
                # the latter is valid guard evidence. Keep the independently
                # observed, typed proof regardless of arrival order. This
                # is not a new fact for ordinary arithmetic and does not
                # decrement prerequisites again.
                if (
                    fact.what in declared_guards
                    and guard_truth(old.value) is None
                    and guard_truth(fact.value) is not None
                ):
                    facts[fact.what] = fact
                    for index in dict.fromkeys(waiting[fact.what]):
                        if not left[index] and fact.what in rules[index].guards:
                            wake(index)
                continue
            facts[fact.what] = fact
            for index in waiting[fact.what]:
                left[index] -= 1
                if not left[index]:
                    wake(index)
        if not thinking.goes_on():
            return Result(None, facts, exhausted=True)

        # Distinguish absent leaves from present false/invalid guards and
        # unproved guards with cyclic or otherwise blocked offers. A blocked
        # alternative is not a negative assertion about the goal.
        missing_keys = set(missing)
        blocked: set[GuardBlock] = set()
        for rule in rules:
            for guard in rule.guards:
                if guard not in facts:
                    status = "missing" if guard in missing_keys else "unknown"
                else:
                    truth = guard_truth(facts[guard].value)
                    if truth is True:
                        continue
                    status = "false" if truth is False else "unknown"
                blocked.add(GuardBlock(rule.gives, rule.how, guard, status))
        guard_blocks = tuple(
            sorted(
                blocked,
                key=lambda b: (
                    b.gives.kind,
                    b.gives.owner,
                    b.gives.unit,
                    b.gives.step,
                    b.how,
                    b.guard.kind,
                    b.guard.owner,
                    b.guard.unit,
                    b.guard.step,
                    b.status,
                ),
            )
        )
        if not thinking.goes_on():
            return Result(None, facts, exhausted=True)
        if goal in facts:
            return Result(facts[goal], facts, guard_blocks=guard_blocks)
        return Result(None, facts, tuple(missing), guard_blocks=guard_blocks)
