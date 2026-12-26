"""Offers indexed by their result. No producer needs to know the consumer of a fact."""

from dataclasses import replace
from fractions import Fraction

from debilgi.reckoning import boxes, measures
from debilgi.reckoning.quantities import Quantity, Rule, Table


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


def _from_source(goal, source):
    """Single-skill callers may request one provider in their own linear unit."""
    from debilgi.reckoning.on_table import lesson

    known = lesson()
    base = goal.unit.rstrip("²³")
    for link in known.relations:
        if link.source != source or goal.kind not in link.kinds:
            continue

        def key(kind):
            unit = known.kinds[kind].unit
            suffix = unit[len(unit.rstrip("²³")) :]
            return Quantity(kind, goal.owner, base + suffix if unit else "")

        keys = tuple(map(key, link.kinds))
        guards = tuple(key(k) for k in known.guard_kinds(link))
        yield from (r for r in link.rules(keys, guards) if r.gives == goal)


def plane(goal):
    return _from_source(goal, "grid")


def solid(goal):
    return _from_source(goal, "boxes")


def fitting(goal: Quantity, owners: list[str], unit: str) -> Rule:
    needs = tuple(Quantity(axis, name, unit) for name in owners for axis in boxes.SIDES)
    return Rule(needs, goal, "boxes", _fits)
