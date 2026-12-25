"""Offer quantities from one problem to a common table, leaving single skills available."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from debilgi import config
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.reckoning import boxes, grid, hours, ledgers, measures, providers, shares
from debilgi.reckoning.quantities import Quantity, Rule, Table

_TOKEN = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+|[%/]")
_LESSON = Path(__file__).resolve().parents[3] / "scripts/offline/lessons/quantities.txt"
Binary = Callable[[Fraction, Fraction], Fraction | None]


def _word(w: str) -> str:
    return measures.lemma(w)[0]


@dataclass
class Lesson:
    labels: dict[str, str] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    operations: dict[str, Binary] = field(default_factory=dict)
    changes: dict[str, str] = field(default_factory=dict)


@lru_cache
def lesson() -> Lesson:
    """Keep only the operation supported by every example of the same kind."""
    result = Lesson()
    pairs = defaultdict(list)
    changes = defaultdict(list)
    for line in _LESSON.read_text("utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, *data = line.split("|")
        if name == "missing":
            result.missing[data[0]] = data[1]
        elif name == "alias":
            result.units[data[0]] = data[1]
        elif name.isdigit():
            verb, amount = data[0].split()
            changes[_word(verb)].append((Fraction(name), Fraction(amount), Fraction(data[1])))
        elif len(data) == 3:
            pairs[name].append(tuple(map(Fraction, data)))
        elif "[" in data[0]:
            result.labels[_word(data[0].split("[")[1].split("]")[0])] = name
        else:
            result.units[name] = data[0]
    for name, examples in pairs.items():
        ways = [w for w in shares.ASKED_WAYS if all(w(a, b) == c for a, b, c in examples)]
        if len(ways) == 1:
            result.operations[name] = ways[0]
    for verb, examples in changes.items():
        matches = [
            k for k, op in ledgers.WAYS.items() if all(op([a, b]) == c for a, b, c in examples)
        ]
        if len(matches) == 1:
            result.changes[verb] = matches[0]
    return result


def _table(known: Lesson) -> Table:
    """The same capabilities are available regardless of which question was asked."""
    table = Table()
    table.provide(providers.conversions(table))
    if config.thought_scene_enabled():
        table.provide(providers.plane)
        table.provide(providers.solid)
    if config.thought_shares_enabled():
        table.provide(providers.portions(known.operations.get("portion")))
    return table


def _unknown(lacks: Sequence[str] = ()) -> str:
    return "Я не знаю." if not lacks else "Я не знаю: " + ", ".join(lacks) + "."


@lru_cache
def _short(unit: str) -> str:
    held = measures.lesson()
    if not held or measures.lemma(unit)[1] != "noun":
        return unit
    ladder = measures.ladder_of()
    choices = {line.rstrip(".").split()[-1] for line in held[1] if line}
    return min(
        (u for u in choices if len(u) < len(unit) and ladder.goes(unit, u) == 1),
        key=lambda u: (len(u), u),
        default=_word(unit),
    )


def _show(table: Table, goal: Quantity, label: str, missing: dict[str, str]) -> str:
    found = table.solve(goal)
    if not found.answer:
        lacks = list(dict.fromkeys(missing[k.kind] for k in found.missing if k.kind in missing))
        return _unknown(lacks)
    number = shares.told(
        found.answer.value,
        str(found.answer.value) if found.answer.value.denominator > 10**6 else "",
    )
    unit = goal.unit if goal.kind != "balance" else ""
    if unit:
        base = unit.removesuffix("³")
        unit = " " + _short(base) + unit[len(base) :]
    return f"{label.capitalize()} = {number}{unit}."


def _shape(lines: list[str], question: list[str], known: Lesson) -> str | None:
    plane, solid = grid.lesson(), boxes.lesson()
    if not plane or not solid:
        return None
    ask = [_word(w) for w in question]
    volume = next((w for w in ask if solid.counts.get(w) == "cubes"), None)
    fit = bool(solid.goes.intersection(ask))
    if not (volume or fit):
        return None

    kinds = {**plane.counts, **solid.counts}
    # Keep plain solid measurements on their original path.
    independent = plane.counts.keys() - solid.counts.keys() - plane.square
    if volume and not any(_word(w) in independent for line in lines for w in _TOKEN.findall(line)):
        return None
    if fit and any(w[0].isdigit() for w in question):
        return None
    dims = defaultdict(list)
    square = {}
    current = ""
    for line in lines:
        raw = _TOKEN.findall(line)
        words = [_word(w) for w in raw]
        base = [i for i, w in enumerate(words) if known.labels.get(w) == "base"]
        axes = [i for i, w in enumerate(words) if w in kinds]
        if not base and not axes:
            continue
        first = next((i for i, w in enumerate(raw) if w[0].isdigit()), len(raw))
        names = [
            w
            for i, w in enumerate(words[:first])
            if i not in base + axes and w not in plane.square and measures.names(raw[i])
        ]
        if any(known.labels.get(w) == "denied" for w in words) or re.search(r"[-−]\s*\d", line):
            return "Я не знаю."
        if len(names) > 1:
            return "Я не знаю."
        if names:
            current = names[0]
        if (set(words) - kinds.keys()) & plane.square:
            square[current] = line
        for i, stop in zip(axes, [*axes[1:], len(raw)], strict=False):
            nums = [j for j in range(i + 1, stop) if raw[j][0].isdigit()]
            if not nums:
                continue
            j = nums[0]
            if (
                len(nums) != 1
                or j + 1 >= stop
                or not measures.number(raw[j])
                or not measures.ladder_of().goes(raw[j + 1], known.units["length"])
            ):
                return "Я не знаю."
            dims[current].append((kinds[words[i]], raw[j + 1], measures.number(raw[j]), line))
    if not dims:
        return None
    names = [w for w in ask if w in dims]
    if volume and any(
        measures.lemma(w)[1] == "noun"
        and _word(w) not in dims
        and _word(w) != volume
        and not measures.is_measure(w)
        for w in question
    ):
        return "Я не знаю."
    if fit and len({u for items in dims.values() for _, u, *_ in items}) == 1 and not square:
        return None
    if fit:
        if len(names) != 2 or len(set(names)) != 2:
            return None
        into = [
            w
            for i, w in enumerate(ask)
            if i and w in names and measures.lemma(question[i - 1])[1] == "preposition"
        ]
        if len(into) != 1:
            return None
        names.sort(key=lambda n: n == into[0])
    elif not names and len(dims) == 1:
        names = list(dims)
    elif len(names) != 1:
        return "Я не знаю."

    units = [w for w in question if measures.is_measure(w)]
    if units and (len(units) > 1 or not measures.ladder_of().goes(units[0], known.units["length"])):
        return None
    unit = units[0] if units else dims[names[0]][0][1]
    table = _table(known)
    for owner in names:
        for kind, u, value, line in dims[owner]:
            key = Quantity(kind, owner, u)
            table.tell(key, value, line)
        if owner in square:
            table.tell(Quantity("square", owner, ""), Fraction(1), square[owner])
    missing = {**{v: k for k, v in kinds.items()}, **known.missing}
    if fit:
        goal = Quantity("fits", names[0], "")
        table.offer(providers.fitting(goal, names, unit))
        found = table.solve(goal)
        if found.answer:
            return "Да." if found.answer.value else "Нет."
        return _unknown(
            list(dict.fromkeys(missing[k.kind] for k in found.missing if k.kind in missing))
        )
    goal = Quantity("cubes", names[0], unit + "³")
    return _show(table, goal, volume, missing)


def _stock(lines: list[str], question: list[str], known: Lesson) -> str | None:
    label = next((w for w in question if known.labels.get(_word(w)) == "balance"), None)
    if not label:
        return None
    taught = shares.lesson()
    if not taught:
        return None
    table = _table(known)
    current = None
    changes = {}
    person = item = ""
    for line in lines:
        words = _TOKEN.findall(line)
        keys = [_word(w) for w in words]
        nums = [i for i, w in enumerate(words) if w[0].isdigit()]
        if any(known.labels.get(k) == "stock" for k in keys):
            if (
                len(nums) != 1
                or nums[0] + 1 == len(words)
                or current
                or any(known.labels.get(k) == "denied" for k in keys)
                or re.search(r"[-−]\s*\d", line)
            ):
                return None
            owners = [
                k
                for k in keys[: nums[0]]
                if k not in known.labels and measures.lemma(k)[1] == "noun"
            ]
            if len(owners) > 1:
                return None
            person = next(iter(owners), "")
            item = keys[nums[0] + 1]
            current = Quantity("balance", person, item)
            table.tell(current, measures.number(words[nums[0]]), line)
            continue
        action = [known.changes[k] for k in keys if k in known.changes]
        if not current:
            if action and any(
                v.name == "%" for v in shares._values(shares.tokens(line), line, taught.signs)
            ):
                return _unknown([known.missing["balance"]])
            continue
        if any(known.labels.get(k) == "denied" for k in keys) or re.search(r"[-−]\s*\d", line):
            return None
        if not action:
            if item in keys or any(measures.lemma(w)[1] == "verb" for w in words):
                return None
            continue
        tokens = shares.tokens(line)
        given = shares._values(tokens, line, taught.signs)
        if len(action) != 1 or len(given) != 1 or given[0].worth is None:
            return None
        value = given[0]
        for i, token in enumerate(tokens):
            if value.start <= i < value.end or not token.text.isalpha():
                continue
            reading = DEFAULT_MORPHOLOGY.best(token.text.casefold())
            if (
                reading
                and reading.part_of_speech == "noun"
                and reading.case == "nominative"
                and _word(token.text) not in (item, person)
            ):
                return "Я не знаю."
        if value.end < len(tokens):
            noun = tokens[value.end].text
            if measures.lemma(noun)[1] == "noun" and _word(noun) != item:
                return None
        step = current.step + 1
        kind = "ratio" if value.name == "%" else "amount"
        if kind == "ratio" and not 0 <= value.worth <= 1:
            return "Я не знаю."
        table.tell(replace(current, kind=kind, step=step), value.worth, line)
        changes[step] = action[0]
        current = replace(current, step=step)
    if not current or not changes or not any(q.kind == "ratio" for q in table.given):
        return None
    if any(
        measures.lemma(w)[1] == "noun" and _word(w) not in (item, person)
        for w in question
        if w != label
    ):
        return None
    table.provide(providers.inventory(changes))
    return _show(table, current, label, {})


def _travel(lines: list[str], question: list[str], known: Lesson) -> str | None:
    label = next((w for w in question if known.labels.get(_word(w)) == "distance"), None)
    if not label or "distance" not in known.operations or not (held := hours.lesson()):
        return None
    times = held[1]
    rates = []
    periods = []
    for line in lines:
        words = _TOKEN.findall(line)
        if any(known.labels.get(_word(w)) == "rate" for w in words):
            for i, w in enumerate(words):
                if w == "/" and i >= 2 and i + 1 < len(words) and words[i - 2][0].isdigit():
                    rates.append((words[i - 2], words[i - 1], words[i + 1], line))
        if ":" in line:
            stamp = hours.heard(line, times)
            if len(stamp.points) == 2 and all(p[0] == "clock" for p in stamp.points):
                periods.append((stamp, line))
    if not rates:
        return _unknown([known.missing["rate"]]) if periods else None
    if not periods:
        return _unknown([known.missing["duration"]])
    if len(rates) != 1 or len(periods) != 1:
        return "Я не знаю."
    if any(known.labels.get(_word(w)) == "denied" for line in lines for w in _TOKEN.findall(line)):
        return "Я не знаю."
    speed, unit, per, source = rates[0]
    per = known.units.get(per, per)
    if (
        re.search(r"[-−]\s*\d", source)
        or not times.minutes(per)
        or not times.ladder.goes(unit, known.units["length"])
    ):
        return None
    stamp, line = periods[0]
    if stamp.points[0][1] > stamp.points[1][1]:
        return "Я не знаю."
    table = _table(known)
    names = {
        _word(w)
        for w in (*_TOKEN.findall(source), *_TOKEN.findall(line), *question)
        if w.isalpha()
        and w not in known.units
        and _word(w) not in known.labels
        and measures.lemma(w)[1] not in ("preposition", "adverb", "verb")
        and measures.names(w)
        and not measures.is_measure(w)
    }
    if len(names) > 1:
        return "Я не знаю."
    rate = Quantity("rate", next(iter(names), ""), unit + "/" + per)
    table.tell(rate, measures.number(speed), source)
    duration = Quantity("duration", rate.owner, known.units["time"])
    points = tuple(
        Quantity(kind, rate.owner, duration.unit, i) for i, (kind, _) in enumerate(stamp.points)
    )
    for key, (_, value) in zip(points, stamp.points, strict=True):
        table.tell(key, value, line)

    def elapsed(start, end):
        given = replace(
            stamp, points=tuple((p.kind, n) for p, n in zip(points, (start, end), strict=True))
        )
        return hours._ways(given, ()).get("apart")

    table.offer(Rule(points, duration, "hours", elapsed))
    offer = providers.distance(rate, known.operations["distance"])
    table.offer(offer)
    wanted = [w for w in question if measures.is_measure(w)]
    if len(wanted) > 1:
        return None
    goal = replace(offer.gives, unit=wanted[0]) if wanted else offer.gives
    return _show(table, goal, label, {})


def answered(asked: str, before: Sequence[str] = ()) -> str | None:
    if (
        not config.thought_numbers_enabled()
        or asked.count("?") != 1
        or not asked.rstrip().endswith("?")
    ):
        return None
    *lines, last = re.split(r"[.!;](?!\d)\s*", asked.strip())
    question = _TOKEN.findall(last)
    if not question or not lines and not before:
        return None
    if not any(re.search(r"\d", line) for line in lines):
        context = []
        for previous in reversed(before):
            if "?" in previous:
                break
            context.append(previous.strip().rstrip("."))
        lines[:0] = re.split(r"[.!;](?!\d)\s*", ". ".join(reversed(context)))
    if not any(re.search(r"\d", line) for line in lines):
        return None
    if not _LESSON.is_file():
        return None
    known = lesson()
    if any(known.labels.get(_word(w)) == "denied" for w in question):
        return None
    if config.thought_scene_enabled() and (answer := _shape(lines, question, known)):
        return answer
    if config.thought_shares_enabled() and (answer := _stock(lines, question, known)):
        return answer
    if config.thought_time_enabled():
        return _travel(lines, question, known)
    return None
