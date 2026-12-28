"""Read one problem into one table. A measurement needs a fully understood clause."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from debilgi import config
from debilgi.language import thinking
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.semantic_graph import read_thoughts
from debilgi.reckoning import boxes, grid, hours, measures, providers, shares
from debilgi.reckoning.quantities import Quantity, Rule, Table
from debilgi.reckoning.relations import Lesson, load, word

_LESSON = Path(__file__).resolve().parents[3] / "scripts/offline/lessons/quantities.txt"
_SWITCHES = {
    "scene": config.thought_scene_enabled,
    "shares": config.thought_shares_enabled,
    "time": config.thought_time_enabled,
    "numbers": config.thought_numbers_enabled,
}


@lru_cache
def lesson():
    return load(_LESSON, _LESSON.stat().st_mtime_ns)


class Unclear(Exception):
    """Recognised question, but no safe interpretation of the premises."""


_LACKS = "Я не знаю"


def is_unknown(claim) -> bool:
    """Whether an ability only says that it lacks something."""
    from debilgi.reckoning.written import WRITTEN

    return claim is not None and any(e.startswith(WRITTEN + _LACKS) for e in claim.evidence)


def _unknown(lacks=()):
    return f"{_LACKS}." if not lacks else f"{_LACKS}: " + ", ".join(dict.fromkeys(lacks)) + "."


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
        default=word(unit),
    )


def _factor(unit, reference, known):
    unit = known.units.get(unit, known.units.get(word(unit), unit))
    reference = known.units.get(reference, reference)
    if unit == reference:
        return Fraction(1)
    if "/" in unit or "/" in reference:
        if "/" not in unit or "/" not in reference:
            raise Unclear
        a, b = unit.split("/", 1)
        c, d = reference.split("/", 1)
        return _factor(a, c, known) / _factor(b, d, known)
    for power, mark in enumerate(("²", "³"), 2):
        if unit.endswith(mark) and reference.endswith(mark):
            return _factor(unit[:-1], reference[:-1], known) ** power
    factor = measures.ladder_of().goes(
        known.units.get(unit, unit), known.units.get(reference, reference)
    )
    if not factor:
        raise Unclear
    return factor


def _atom(tokens, i, known):
    if i >= len(tokens):
        return "", i
    u = tokens[i].text.lower()
    if not measures.is_measure(u) and u not in known.units and word(u) not in known.units:
        return "", i
    i += 1
    if i < len(tokens) and tokens[i].text in ("²", "³"):
        return u + tokens[i].text, i + 1
    return u, i


def _unit(tokens, i, known):
    u, i = _atom(tokens, i, known)
    if u and i < len(tokens) and tokens[i].text == "/":
        denominator, i = _atom(tokens, i + 1, known)
        if not denominator:
            raise Unclear
        return u + "/" + denominator, i
    return u, i


def _clauses(text):
    start = 0
    for token in shares.tokens(text):
        if token.text in (",", ".", ";", "!", "?"):
            if part := text[start : token.start].strip():
                yield part
            start = token.end
    if part := text[start:].strip():
        yield part


@dataclass(frozen=True)
class Reading:
    source: str
    kind: str
    owner: str
    value: Fraction
    unit: str = ""
    actor: str = ""
    relative: bool = False
    interval: tuple = ()
    scope: str = ""


def _cue(tokens, known):
    return {known.labels.get(word(t.text), word(t.text)) for t in tokens if t.kind == "word"} & (
        known.kinds.keys() | known.changes.keys()
    )


def _aliases(lines, known):
    """A counted unfamiliar noun can disambiguate its later inflected forms."""
    aliases = {}
    for line in lines:
        tokens = shares.tokens(line)
        for previous, t in zip(tokens, tokens[1:], strict=False):
            if previous.kind != "num" or t.kind != "word" or DEFAULT_MORPHOLOGY.knows(t.text):
                continue
            base, pos = measures.lemma(t.text)
            if pos != "noun" or measures.is_measure(t.text) or base in known.labels:
                continue
            for case, number in (("genitive", "singular"), ("nominative", "plural")):
                form = DEFAULT_MORPHOLOGY.inflect(base, case=case, number=number)
                if form and aliases.setdefault(form, base) != base:
                    aliases[form] = None
    return aliases


def _label(token, aliases):
    alias = aliases.get(token.text.casefold())
    return (alias, "noun") if alias else measures.lemma(token.text)


def _read(text: str, known: Lesson, aliases):
    tokens = shares.tokens(text)
    cues = _cue(tokens, known)
    thoughts = read_thoughts(text)
    if any(c.negated or c.clause_kind != "statement" for c in thoughts):
        raise Unclear
    # The semantic reader resolves inflected predicates and their participants.
    subjects = set()
    for c in thoughts:
        predicate = c.predicate.lemma
        if predicate in known.changes:
            cues.add(predicate)
        for dep in c.dependencies:
            if dep.role == "subject":
                subjects.add(dep.argument.head.lemma)
    scopes = {known.scopes[word(t.text)] for t in tokens if word(t.text) in known.scopes}
    traits = {k for k in cues if k in known.kinds and known.kinds[k].role == "trait"}
    if cues - traits:
        cues -= traits
    if len(cues) > 1 or len(scopes) > 1:
        raise Unclear
    kind = next(iter(cues), "")
    info = known.kinds.get(kind)
    role = info.role if info else ""
    used = set()
    relative = False
    unit = ""
    interval = ()
    if ":" in text:
        if role != "interval" or not (clock := hours.lesson()):
            raise Unclear
        stamp = hours.heard(text,clock[1],exact_literals=config.temporal_coordinate_enabled())
        interval = stamp.points
        if (
            stamp.literal_errors or len(interval) != 2
            or any(k != "clock" for k, _ in interval)
            or interval[0][1] > interval[1][1]
        ):
            raise Unclear
        if sum(t.kind == "num" for t in tokens) != 4:
            raise Unclear
        used = {i for i, t in enumerate(tokens) if t.kind == "num" or t.text == ":"}
        value = hours._ways(stamp, ()).get("apart")
        if value is None or not (
            minutes := clock[1].minutes(known.units.get(info.unit, info.unit))
        ):
            raise Unclear
        value /= minutes
        unit = info.unit
    elif role == "trait":
        value = Fraction(1)
    else:
        values = shares._values(tokens, text, shares.lesson().signs)
        if not values and not cues and not any(t.kind == "num" for t in tokens):
            if any(measures.lemma(t.text)[1] == "verb" for t in tokens):
                raise Unclear
            return None
        if not values or values[0].worth is None:
            raise Unclear
        number = values[0]
        value = number.worth
        relative = number.name == "%"
        unit, end = _unit(tokens, number.end, known)
        if (
            unit
            and info
            and "/" in info.unit
            and end < len(tokens)
            and word(tokens[end].text) in known.per
        ):
            end += 1
            if len(values) > 1 and values[1].start == end:
                divisor = values.pop(1)
                if not divisor.worth or divisor.worth < 0:
                    raise Unclear
                value /= divisor.worth
                end = divisor.end
            denominator, end = _unit(tokens, end, known)
            if not denominator:
                raise Unclear
            unit += "/" + denominator
        if len(values) != 1:
            raise Unclear
        used.update(range(number.start, end))
        if not kind and unit:
            compatible = set()
            for k, spec in known.kinds.items():
                if spec.unit:
                    try:
                        _factor(unit, spec.unit, known)
                        compatible.add(k)
                    except Unclear:
                        pass
            if len(compatible) == 1:
                kind = compatible.pop()
                info = known.kinds[kind]
                role = info.role
        if relative and (kind not in known.changes or not 0 <= value <= 1):
            raise Unclear
        if info and info.unit:
            if not unit:
                raise Unclear
            value *= _factor(unit, info.unit, known)
        elif unit and kind:
            raise Unclear
    owners = []
    actors = []
    for i, t in enumerate(tokens):
        if i in used:
            continue
        key, pos = _label(t, aliases)
        if key in known.labels or key in known.changes:
            continue
        if key in known.connectors:
            continue
        if (
            t.kind != "word"
            or (pos != "noun" and not measures.names(t.text))
            or pos in ("verb", "adjective", "adverb", "participle", "particle")
        ):
            raise Unclear
        reading = DEFAULT_MORPHOLOGY.best(t.text.lower())
        case = reading.case if reading else None
        if kind in known.changes and case == "dative":
            continue
        if (role == "state" and i < number.start) or (
            kind in known.changes and (case == "nominative" or key in subjects)
        ):
            actors.append(key)
        else:
            owners.append(key)
    if len(owners) > 1 or len(actors) > 1:
        raise Unclear
    if not kind:
        return None
    if value < 0:
        raise Unclear
    return Reading(
        text,
        kind,
        next(iter(owners), ""),
        value,
        unit,
        next(iter(actors), ""),
        relative,
        interval,
        next(iter(scopes), ""),
    )


def _query(tokens, known, aliases):
    cues = {}
    names = []
    units = []
    skip = 0
    unclear = False
    for i, t in enumerate(tokens):
        if i < skip:
            continue
        key, pos = _label(t, aliases)
        if t.kind == "num":
            return None
        if key in known.questions and pos != "participle":
            cues[known.questions[key]] = t.text
        elif key in known.labels:
            if known.labels[key] in known.kinds and pos != "participle":
                cues.setdefault(known.labels[key], t.text)
        elif t.kind == "word" and (measures.is_measure(t.text) or t.text in known.units):
            unit, skip = _unit(tokens, i, known)
            units.append(unit)
        elif key in known.connectors or (pos == "participle" and key in known.questions):
            continue
        elif pos == "noun" or (pos in ("", "interjection") and measures.names(t.text)):
            names.append((key, bool(i and measures.lemma(tokens[i - 1].text)[1] == "preposition")))
        else:
            unclear = True
    if len(cues) != 1 or len(units) > 1 or not cues.keys() <= known.kinds.keys():
        return None
    k, label = cues.popitem()
    return k, label, names, next(iter(units), ""), unclear


def _join_intervals(lines, known):
    pending = None
    for line in lines:
        keys = [word(t.text) for t in shares.tokens(line)]
        edges = [known.boundaries[k] for k in keys if k in known.boundaries]
        if not edges:
            yield line
        elif edges == ["start"] and pending is None:
            pending = line
        elif edges == ["end"] and pending:
            yield pending + " " + line
            pending = None
        else:
            raise Unclear
    if pending:
        raise Unclear


def _related(kind, known):
    """An unread statement matters only if it could affect this component."""
    relevant = {kind}
    if known.kinds[kind].role == "compare":
        relevant.update(k for k, v in known.kinds.items() if v.role == "axis")
    changed = True
    while changed:
        changed = False
        for rule in known.relations:
            kinds = set(rule.kinds)
            kinds.update(known.guard_kinds(rule))
            if relevant & kinds and kinds - relevant:
                relevant.update(kinds)
                changed = True
    if known.role("state") in relevant:
        relevant.update(known.changes)
    return relevant


def _observations(lines, query, known, aliases):
    relevant = _related(query[0], known)

    def relevant_lines():
        for line in lines:
            tokens = shares.tokens(line)
            cues = _cue(tokens, known)
            if cues and not relevant.intersection(cues):
                if any(
                    word(t.text) not in known.labels and measures.lemma(t.text)[1] == "verb"
                    for t in tokens
                ):
                    raise Unclear
                continue
            yield line

    for line in _join_intervals(relevant_lines(), known):
        tokens = shares.tokens(line)
        cues = _cue(tokens, known)
        try:
            r = _read(line, known, aliases)
        except Unclear:
            # Ignore a separate count of a different named item. An unknown
            # action or qualification is never dismissed as a mere count.
            items = {k for k, _ in query[2]}
            if (
                not cues
                and items
                and sum(t.kind == "num" for t in tokens) == 1
                and items.isdisjoint(_label(t, aliases)[0] for t in tokens)
                and not any(_label(t, aliases)[1] in ("verb", "participle") for t in tokens)
                and any(
                    a.kind == "num"
                    and _label(b, aliases)[1] == "noun"
                    and not measures.is_measure(b.text)
                    for a, b in zip(tokens, tokens[1:], strict=False)
                )
            ):
                continue
            raise
        if not r:
            continue
        for k in cues - {r.kind}:
            if k in known.kinds and known.kinds[k].role == "trait":
                yield Reading(line, k, r.owner, Fraction(1))
        yield r


def _put(table, reading, key, known):
    if reading.interval:
        inputs = tuple(Quantity(k, key.owner, "", i) for i, (k, v) in enumerate(reading.interval))
        for q, (_, v) in zip(inputs, reading.interval, strict=True):
            table.tell(q, v, reading.source)

        def elapsed(a, b):
            return reading.value if (a, b) == tuple(v for _, v in reading.interval) else None

        table.offer(Rule(inputs, key, "hours", elapsed))
    elif reading.unit and reading.unit != key.unit:
        given = replace(key, unit=reading.unit)
        factor = _factor(reading.unit, key.unit, known)
        table.tell(given, reading.value / factor, reading.source)
        table.offer(Rule((given,), key, "measures", lambda n: n * factor))
    else:
        table.tell(key, reading.value, reading.source)


def _explanation(readings, result, known, asked, before):
    """Preserve an existing single skill's worked solution on its original units.

    Only a direct link, fully accounted for by explicit observations, can use this
    path. Do not let a partial answer displace the result of a composition.
    """
    fact = result.answer
    skills = {module.__name__.split(".")[-1]: module for module in (grid, boxes)}
    skill = skills.get(fact.source)
    if not skill or not fact.grounds:
        return None
    observed = {r.kind for r in readings}
    if observed != {q.kind for q in fact.grounds} or len(observed) != len(readings):
        return None
    if not any(
        link.source == fact.source and link.kinds[-1] == fact.what.kind for link in known.relations
    ):
        return None
    units = {r.unit for r in readings if r.unit}
    if len(units) != 1:
        return None
    original = skill.answered(asked, before)
    if not original:
        return None
    # The text must end in the same result in the input unit. Only use an
    # explanation when the common unit also determines the output scale.
    suffix = fact.what.unit[len(fact.what.unit.rstrip("²³")) :]
    try:
        scale = _factor(units.pop() + suffix, fact.what.unit, known)
    except Unclear:
        return None
    tokens = shares.tokens(original.rsplit("=", 1)[-1].rstrip("."))
    if len(tokens) == 1 and tokens[0].value == fact.value / scale:
        return original
    return None


def _preferred(result, goal, known):
    """Use only dimensions in the proof. In mixed scales keep the reference scale."""
    if not goal.unit or "/" in goal.unit:
        return ""
    pending = [goal]
    seen = set()
    choices = set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        fact = result.facts[key]
        pending.extend(fact.grounds)
        if fact.grounds or not key.unit:
            continue
        numerator = key.unit.partition("/")[0].rstrip("²³")
        try:
            _factor(numerator, goal.unit.rstrip("²³"), known)
        except Unclear:
            continue
        choices.add(_short(numerator))
    return choices.pop() if len(choices) == 1 else ""


def _solve(readings, query, known, asked, before, *, receipt=None):
    kind, label, names, wanted, unclear = query
    if unclear:
        raise Unclear
    spec = known.kinds[kind]
    state = known.role("state")
    table = Table()
    owners = set()
    states = {}
    scopes = {}
    # A declared aggregate may refer to a single group among its direct inputs.
    totals = {}
    for link in known.relations:
        *inputs, output = link.kinds
        if known.kinds[output].role == "total":
            totals.setdefault(output, set()).update(
                r.owner for r in readings if r.kind in inputs and r.owner
            )
    # A shared property or enumeration can anchor omitted subjects, never events.
    current = ""
    actor = item = ""
    for r in readings:
        if not thinking.goes_on():
            raise Unclear
        if r.kind in known.changes:
            if state not in states:
                return _unknown([known.kinds[state].name])
            if (r.actor and r.actor != actor) or (r.owner and r.owner != item):
                raise Unclear
            previous = states[state]
            after = replace(previous, step=previous.step + 1)
            amount = replace(after, kind="amount")
            if r.relative:
                ratio = replace(after, kind="ratio")
                table.tell(ratio, r.value, r.source)
                if not known.portion:
                    raise Unclear
                for rule in known.portion.rules((previous, ratio, amount)):
                    table.offer(rule)
            else:
                table.tell(amount, r.value, r.source)
            for rule in known.changes[r.kind].rules((previous, amount, after)):
                table.offer(rule)
            states[state] = after
            continue
        info = known.kinds[r.kind]
        if not _SWITCHES[info.switch]():
            raise Unclear
        if r.owner:
            current = r.owner if info.role in ("trait", "axis") else ""
        owner = r.owner or (current if not r.scope and info.role != "interval" else "")
        if not r.owner and info.role == "total" and len(totals.get(r.kind, ())) == 1:
            owner = next(iter(totals[r.kind]))
        if r.scope and scopes.setdefault((owner, r.kind), r.scope) != r.scope:
            raise Unclear
        key = Quantity(r.kind, owner, info.unit)
        if r.kind == state:
            if state in states:
                raise Unclear
            actor, item = r.actor, owner
            states[state] = key
        owners.add(owner)
        _put(table, r, key, known)
    if not owners:
        return None
    for owner in owners:
        known.bind(
            table,
            owner,
            states if owner == item else {},
            {k: v for (o, k), v in scopes.items() if o == owner},
        )
    if spec.role == "compare":
        if len(names) != 2 or sum(p for n, p in names) != 1 or {n for n, p in names} != owners:
            raise Unclear
        ordered = [n for n, p in sorted(names, key=lambda pair: pair[1])]
        goal = Quantity(kind, ordered[0], "")
        table.offer(providers.fitting(goal, ordered, known.kinds[known.role("axis")].unit))
    else:
        explicit = {n for n, p in names if n != actor}
        if kind in states:
            if explicit and explicit != {states[kind].owner}:
                return None
            explicit = {states[kind].owner}
        if not explicit and len(owners) == 1:
            explicit = owners
        if len(explicit) != 1 or not explicit <= owners:
            return None if spec.role == "state" else _unknown()
        owner = next(iter(explicit))
        goal = states.get(kind, Quantity(kind, owner, spec.unit))
    result = table.solve(goal)
    if receipt is not None:
        # Report the actual native proof, rather than interpreting a rendered
        # string (which can also be an epistemic limit) as a successful solve.
        receipt.update(status=("ready" if result.answer is not None else
                       "exhausted" if result.exhausted else
                       "conflict" if result.conflict else "missing"),
                       goal=asdict(goal),
                       facts=[{**asdict(f), "value": str(f.value)}
                              for f in result.facts.values()],
                       missing=[asdict(x) for x in result.missing],
                       guard_blocks=[asdict(x) for x in result.guard_blocks])
    if not result.answer:
        if result.conflict:
            raise Unclear
        # Report only unresolved premises of a partially grounded route.
        missing = []
        for target, rules in table.offers.items():
            if target in result.facts or target.owner != goal.owner:
                continue
            for rule in rules:
                if any(q in result.facts for q in rule.needs):
                    missing.extend(
                        known.kinds[q.kind].name
                        for q in rule.needs
                        if q not in result.facts and q.kind in known.kinds and q != goal
                    )
        return _unknown(missing)
    if spec.role == "compare":
        return "Да." if result.answer.value else "Нет."
    if not wanted and (original := _explanation(readings, result, known, asked, before)):
        return original
    value = result.answer.value
    unit = goal.unit
    if not wanted:
        wanted = _preferred(result, goal, known)
    if wanted:
        suffix = unit[len(unit.rstrip("²³")) :] if "/" not in unit else ""
        if suffix and not wanted.endswith(suffix):
            wanted += suffix
        value /= _factor(wanted, unit, known)
        unit = wanted if "/" in wanted else _short(wanted.rstrip("²³")) + suffix
    number = shares.told(value, str(value) if value.denominator > 10**6 else "")
    if unit and unit == word(unit) and measures.lemma(unit)[1] == "noun" and len(unit) > 2:
        plural = DEFAULT_MORPHOLOGY.inflect(unit, case="genitive", number="plural")
        return f"{label.capitalize()} = {measures.so_many(value, plural or unit)}."
    return f"{label.capitalize()} = {number}{' ' + unit if unit else ''}."


def answered(asked, before=(), *, receipt=None):
    if receipt is not None:
        receipt["status"] = "unresolved"
    if (
        not config.thought_numbers_enabled()
        or asked.count("?") != 1
        or not asked.rstrip().endswith("?")
        or not _LESSON.is_file()
    ):
        return None
    if not any(c.isdigit() for c in asked) and not any(
        c.isdigit() for turn in before for c in turn
    ):
        return None
    *lines, last = list(_clauses(asked)) or [""]
    if not lines:
        context = []
        for previous in reversed(before):
            if "?" in previous:
                break
            context.append(previous)
        lines[:0] = _clauses(". ".join(reversed(context)))
    if not any(c.isdigit() for c in "".join(lines)):
        return None
    known = lesson()
    aliases = _aliases(lines, known)
    try:
        query = _query(shares.tokens(last), known, aliases)
    except Unclear:
        return _unknown()
    if not query or not _SWITCHES[known.kinds[query[0]].switch]():
        return None
    cues = set().union(*(_cue(shares.tokens(line), known) for line in lines))
    if not cues or cues == {query[0]}:
        return None
    # Plain dimensions already belong to a single skill.
    if known.kinds[query[0]].role != "compare" and all(
        k in known.kinds and known.kinds[k].role == "axis" for k in cues
    ):
        return None
    # Keep isolated ledger calculations with the existing skill. Only a relative
    # change combined with other steps needs the shared state in a conversation.
    if known.kinds[query[0]].role == "state" and query[0] in cues:
        if before and len(lines) == 2 and any(r in cues for r in known.changes):
            return None
        if not any(
            v.name == "%"
            for line in lines
            for v in shares._values(shares.tokens(line), line, shares.lesson().signs)
        ):
            return None
    try:
        readings = list(_observations(lines, query, known, aliases))
        answer = _solve(readings, query, known, asked, before, receipt=receipt)
        return answer
    except Unclear:
        if receipt is not None and receipt.get("status") == "ready":
            receipt["status"] = "unresolved_surface"
        return _unknown()
