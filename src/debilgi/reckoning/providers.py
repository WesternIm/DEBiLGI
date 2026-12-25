"""Offers indexed by their result. No producer needs to know the consumer of a fact."""

from dataclasses import replace
from fractions import Fraction

from debilgi.reckoning import boxes, grid, ledgers, measures
from debilgi.reckoning.quantities import Quantity, Rule, Table


def _side(border: Fraction) -> Fraction | None:
    """Invert the learnt grid count on equal sides. Check it in the forward direction."""
    if border <= 0 or not grid.short_way_to("borders"):
        return None
    per = grid.counted("borders", 1, 1)
    if not per:
        return None
    side = border / per
    return side if grid.counted("borders", side, side) == border else None


def _volume(*sizes: Fraction) -> Fraction | None:
    way = boxes.short_way_to("cubes")
    return way(dict(zip(boxes.SIDES, sizes, strict=True))) if way else None


def _fits(*sizes: Fraction) -> Fraction | None:
    known = boxes.lesson()
    if not known:
        return None
    it = iter(sizes)
    first, second = (dict(zip(boxes.SIDES, it, strict=False)) for _ in range(2))
    results = {boxes._FITS[w](first, second) for w in known.ways}
    return Fraction(results.pop()) if len(results) == 1 and None not in results else None


def conversions(table: Table):
    """Convert stated and offered quantities. Ladder handles indirect equivalences."""

    def offers(goal: Quantity):
        if not goal.unit:
            return
        for unit in sorted(table.units(goal) - {goal.unit, ""}):
            key = replace(goal, unit=unit)
            factor = measures.ladder_of().goes(key.unit, goal.unit)
            if factor:
                yield Rule((key,), goal, "measures", lambda n, f=factor: n * f)

    return offers


def plane(goal: Quantity):
    if goal.kind in ("long", "wide"):
        shape = Quantity("square", goal.owner, "")
        border = replace(goal, kind="borders")
        yield Rule((shape, border), goal, "grid", lambda same, n: _side(n) if same else None)


def solid(goal: Quantity):
    if goal.kind == "cubes":
        sides = tuple(
            Quantity(axis, goal.owner, goal.unit.removesuffix("³")) for axis in boxes.SIDES
        )
        yield Rule(sides, goal, "boxes", _volume)


def fitting(goal: Quantity, owners: list[str], unit: str) -> Rule:
    needs = tuple(Quantity(axis, name, unit) for name in owners for axis in boxes.SIDES)
    return Rule(needs, goal, "boxes", _fits)


def inventory(changes: dict[int, str]):
    def offers(goal: Quantity):
        if goal.kind == "balance" and goal.step in changes:
            change = ledgers.WAYS[changes[goal.step]]
            before = replace(goal, step=goal.step - 1)
            amount = replace(goal, kind="amount")

            def remaining(a, b):
                got = change([a, b])
                return got if got >= 0 else None

            yield Rule((before, amount), goal, "ledgers", remaining)

    return offers


def portions(operation):
    def offers(goal: Quantity):
        if goal.kind == "amount" and goal.step and operation:
            before = replace(goal, kind="balance", step=goal.step - 1)
            ratio = replace(goal, kind="ratio")
            yield Rule((before, ratio), goal, "shares", operation)

    return offers


def distance(rate: Quantity, operation) -> Rule:
    length, per = rate.unit.split("/")
    duration = Quantity("duration", rate.owner, per)
    return Rule((rate, duration), Quantity("distance", rate.owner, length), "rate", operation)
