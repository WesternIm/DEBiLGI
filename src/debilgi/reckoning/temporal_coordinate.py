"""Offline temporal coordinates and goal-relative timed state replay.

Regular cycles are index+phase, not a dense geometric spiral. Civil labels
are separate from absolute UTC instants; observation availability is separate
from described world occurrence. The supplied finite model is not a parser or
proof of real-world closure. No source observations are overwritten.
"""
from __future__ import annotations

import calendar
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta, timezone
from fractions import Fraction
from hashlib import sha256
import json
from math import prod
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from debilgi.language import stands, thinking
from debilgi.reckoning import grid, rounds, shares


# --- exact regular cycles (highest to lowest phase) -------------------------------------

def _integer(value) -> int:
    if type(value) is not int:
        raise ValueError("exact integer required")
    return value


def _text(value: str) -> str:
    if type(value) is not str or not value:
        raise ValueError("nonempty opaque identity required")
    return value


def _digest(tag: str, value) -> str:
    return sha256(json.dumps((tag, value), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Coordinate:
    index: int
    phase: tuple[int, ...]

    def __post_init__(self):
        _integer(self.index)
        object.__setattr__(self, "phase", tuple(_integer(v) for v in self.phase))


@dataclass(frozen=True, slots=True)
class MixedRadix:
    """Supplied fixed radices, e.g. (24,60,60): period index plus (h,m,s).

    Calendar months and civil days with offset changes are NOT fixed elapsed
    radices. A negative absolute tick has floor-divmod canonical phase.
    """
    radices: tuple[int, ...]

    def __post_init__(self):
        values = tuple(_integer(v) for v in self.radices)
        if not values or any(v <= 0 for v in values):
            raise ValueError("positive fixed radices required")
        object.__setattr__(self, "radices", values)

    @property
    def period(self) -> int:
        return prod(self.radices)

    def flatten(self, coordinate: Coordinate) -> int:
        if type(coordinate) is not Coordinate or len(coordinate.phase) != len(self.radices):
            raise ValueError("matching canonical coordinate required")
        total = coordinate.index
        for digit, base in zip(coordinate.phase, self.radices, strict=True):
            if not 0 <= digit < base:
                raise ValueError("coordinate phase outside its radix")
            total = total * base + digit
        return total

    def unflatten(self, ticks: int) -> Coordinate:
        rest = _integer(ticks)
        phases = []
        for base in reversed(self.radices):
            rest, phase = divmod(rest, base)
            phases.append(phase)
        return Coordinate(rest, tuple(reversed(phases)))

    def shift(self, coordinate: Coordinate, delta: int) -> Coordinate:
        return self.unflatten(self.flatten(coordinate) + _integer(delta))

    def difference(self, first: Coordinate, second: Coordinate) -> int:
        return self.flatten(second) - self.flatten(first)


@dataclass(frozen=True, slots=True)
class NamedCycle:
    """An actual closed one-to-one cycle of native Rows, not new vocabulary."""
    names: tuple[str, ...]

    def __post_init__(self):
        names = tuple(_text(n) for n in self.names)
        if not names or len(set(names)) != len(names):
            raise ValueError("exact nonempty cycle of distinct opaque nodes required")
        object.__setattr__(self, "names", names)

    @classmethod
    def from_rows(cls, rows: rounds.Rows, anchor: str) -> NamedCycle | None:
        if type(rows) is not rounds.Rows or type(anchor) is not str or anchor not in rows.after:
            return None
        names = [anchor]
        while True:
            following = rows.after.get(names[-1])
            if following == anchor:
                break
            if following is None or following in names:
                return None
            names.append(following)
        members = set(names)
        if any(a not in members and b in members for a, b in rows.after.items()):
            return None  # native inverse would have multiple predecessors
        return cls(tuple(names))

    def at(self, coordinate: Coordinate) -> str:
        phase = MixedRadix((len(self.names),)).flatten(coordinate)
        # Native Rows.step performs the periodic navigation over the supplied
        # exact cycle; no linguistic role or new ordering category inferred.
        rows = rounds.Rows(after=dict(zip(self.names, (*self.names[1:], self.names[0]), strict=True)))
        return rows.step(self.names[0], phase)


# --- UTC elapsed instants vs civil/calendar labels --------------------------------------

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROS = 1_000_000


def _micros(delta: timedelta) -> int:
    return (delta.days * 86_400 + delta.seconds) * _MICROS + delta.microseconds


@dataclass(frozen=True, order=True, slots=True)
class Instant:
    """Exact UTC datetime/POSIX-like microsecond coordinate; not leap-second SI time."""
    ticks: int

    def __post_init__(self):
        _integer(self.ticks)

    @classmethod
    def from_datetime(cls, value: datetime) -> Instant:
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("aware instant required, never host timezone")
        # Convert before comparison/subtraction: same ZoneInfo Python fold
        # datetimes may compare equal despite representing different instants.
        utc = value.astimezone(UTC)
        if isinstance(value.tzinfo, ZoneInfo):
            back = utc.astimezone(value.tzinfo)
            if (back.replace(tzinfo=None, fold=0) != value.replace(tzinfo=None, fold=0)
                    or back.fold != value.fold):
                raise ValueError("invalid local ZoneInfo instant (gap or inadmissible fold)")
        return cls(_micros(utc - _EPOCH))

    def to_datetime(self) -> datetime:
        return _EPOCH + timedelta(microseconds=self.ticks)

    def shift(self, ticks: int) -> Instant:
        return Instant(self.ticks + _integer(ticks))

    def difference(self, other: Instant) -> int:
        if type(other) is not Instant:
            raise ValueError("exact instant required")
        return other.ticks - self.ticks


@dataclass(frozen=True, slots=True)
class Interval:
    """Half-open asserted validity [start,end); not a point or uncertain instant."""
    start: Instant
    end: Instant

    def __post_init__(self):
        if type(self.start) is not Instant or type(self.end) is not Instant or self.start >= self.end:
            raise ValueError("nonempty ordered half-open interval required")

    def contains(self, at: Instant) -> bool:
        return self.start <= at < self.end

    def intersects(self, other: Interval) -> bool:
        return max(self.start, other.start) < min(self.end, other.end)

    def intersection(self, other: Interval) -> Interval | None:
        return (Interval(max(self.start, other.start), min(self.end, other.end))
                if self.intersects(other) else None)

    @property
    def ticks(self) -> int:
        return self.start.difference(self.end)


@dataclass(frozen=True, slots=True)
class CivilTime:
    local: datetime  # explicit naive complete Gregorian label, not an instant
    zone: str | None = None
    offset: timedelta | None = None
    fold: int | None = None

    def __post_init__(self):
        if type(self.local) is not datetime or self.local.tzinfo is not None:
            raise ValueError("explicit naive complete civil datetime label required")
        # A hidden datetime.fold default/attribute must not resolve ambiguity.
        object.__setattr__(self, "local", self.local.replace(fold=0))
        if self.zone is not None:
            _text(self.zone)
        if self.offset is not None:
            if type(self.offset) is not timedelta or not -timedelta(days=1) < self.offset < timedelta(days=1):
                raise ValueError("exact bounded UTC offset required")
        if self.fold is not None and (type(self.fold) is not int or self.fold not in (0, 1)):
            raise ValueError("fold is explicitly 0/1 or unknown")


@dataclass(frozen=True, slots=True)
class CivilAlternative:
    instant: Instant
    fold: int
    offset: timedelta


@dataclass(frozen=True, slots=True)
class CivilResolution:
    status: Literal["exact", "ambiguous", "gap", "unknown", "conflict"]
    civil: CivilTime
    alternatives: tuple[CivilAlternative, ...] = ()
    reason: str = ""

    @property
    def instants(self) -> tuple[Instant, ...]:
        return tuple(a.instant for a in self.alternatives)


def resolve_civil(civil: CivilTime) -> CivilResolution:
    if type(civil) is not CivilTime:
        raise ValueError("typed civil label required")
    if civil.zone is None:
        if civil.offset is None:
            return CivilResolution("unknown", civil, reason="no supplied zone or UTC offset")
        if civil.fold is not None:
            return CivilResolution("conflict", civil, reason="fold needs a named civil zone")
        try:
            instant = Instant.from_datetime(civil.local.replace(tzinfo=timezone(civil.offset)))
        except (ValueError, OverflowError):
            return CivilResolution("unknown", civil, reason="instant outside datetime range")
        return CivilResolution("exact", civil, (CivilAlternative(instant, 0, civil.offset),))
    try:
        zone = ZoneInfo(civil.zone)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return CivilResolution("unknown", civil, reason="unknown civil zone")
    # Attaching tzinfo is not validation. Round-trip through UTC and check
    # fold and local label; this removes gap instants and normal-time fold=1.
    alternatives = {}
    try:
        for fold in (0, 1):
            local = civil.local.replace(tzinfo=zone, fold=fold)
            utc = local.astimezone(UTC)
            back = utc.astimezone(zone)
            if back.replace(tzinfo=None, fold=0) != civil.local or back.fold != fold:
                continue
            instant = Instant.from_datetime(utc)
            alternatives[instant] = CivilAlternative(instant, fold, local.utcoffset())
    except (ValueError, OverflowError):
        return CivilResolution("unknown", civil, reason="instant outside datetime range")
    if not alternatives:
        return CivilResolution("gap", civil, reason="local civil label has no instant")
    selected = tuple(a for _, a in sorted(alternatives.items()) if (
        (civil.fold is None or a.fold == civil.fold) and (civil.offset is None or a.offset == civil.offset)))
    if not selected:
        return CivilResolution("conflict", civil, reason="provided offset/fold contradicts zone at this label")
    return CivilResolution("exact" if len(selected) == 1 else "ambiguous", civil, selected)


@dataclass(frozen=True, slots=True)
class DayResolution:
    status: Literal["exact", "unknown"]
    day: date
    zone: str | None
    interval: Interval | None = None
    reason: str = ""


def civil_day(day: date, zone: str | None) -> DayResolution:
    if type(day) is not date:
        raise ValueError("complete date required")
    try:
        a = resolve_civil(CivilTime(datetime.combine(day, datetime.min.time()), zone))
        b = resolve_civil(CivilTime(datetime.combine(day + timedelta(days=1), datetime.min.time()), zone))
    except OverflowError:
        return DayResolution("unknown", day, zone, reason="calendar boundary outside range")
    if a.status != "exact" or b.status != "exact" or a.instants[0] >= b.instants[0]:
        # Some calendars/zones change at midnight or skip a civil date. This
        # bounded adapter deliberately does not guess the first valid minute.
        return DayResolution("unknown", day, zone, reason="midnight boundary gap/ambiguity/unknown")
    return DayResolution("exact", day, zone, Interval(a.instants[0], b.instants[0]))


def _new_label(civil: CivilTime, local: datetime) -> CivilTime:
    # Calendar shifts preserve the civil phase, NOT the old offset or fold
    # of a named zone. Fixed-offset labels have no changing timezone rule.
    return CivilTime(local, civil.zone, civil.offset if civil.zone is None else None)


def shift_civil_days(civil: CivilTime, days: int) -> CivilResolution:
    try:
        shifted = _new_label(civil, civil.local + timedelta(days=_integer(days)))
    except OverflowError:
        return CivilResolution("unknown", civil, reason="calendar shift outside range")
    return resolve_civil(shifted)


def shift_civil_months(civil: CivilTime, months: int, *, clamp: bool = False) -> CivilResolution:
    if type(clamp) is not bool:
        raise ValueError("explicit month overflow policy required")
    year, month0 = divmod(civil.local.year * 12 + civil.local.month - 1 + _integer(months), 12)
    if not 1 <= year <= 9999:
        return CivilResolution("unknown", civil, reason="calendar shift outside range")
    last = calendar.monthrange(year, month0 + 1)[1]
    day = civil.local.day
    if day > last and not clamp:
        return CivilResolution("unknown", civil, reason="day absent in target month; no overflow policy")
    return resolve_civil(_new_label(civil, civil.local.replace(year=year, month=month0 + 1, day=min(day, last))))


# --- immutable timed state records ------------------------------------------------------

ActualKind = Literal["observed", "reported", "quoted", "hypothesis", "simulated", "planned", "derived", "retraction"]


@dataclass(frozen=True, order=True, slots=True)
class StateKey:
    owner: str
    slot: str

    def __post_init__(self):
        _text(self.owner)
        _text(self.slot)

    def data(self):
        return self.owner, self.slot


def _cell(value) -> tuple[int, int]:
    if type(value) is not tuple or len(value) != 2 or any(type(x) is not int for x in value):
        raise ValueError("exact native grid cell pair required")
    return value


@dataclass(frozen=True, slots=True)
class Pose:
    cell: tuple[int, int]
    facing: tuple[int, int] | None = None

    def __post_init__(self):
        _cell(self.cell)
        if self.facing is not None and _cell(self.facing) not in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            raise ValueError("native grid facing is cardinal or unknown")


Value = str | Fraction | tuple[int, int] | Pose


def _value(value):
    if type(value) is str:
        return value
    if type(value) in (int, Fraction):
        return Fraction(value)
    if type(value) is Pose:
        return value
    return _cell(value)


def _value_data(value):
    if type(value) is str:
        return "symbol", value
    if type(value) is Fraction:
        return "number", str(value)
    if type(value) is Pose:
        return "pose", value.cell, value.facing
    return "cell", value


@dataclass(frozen=True, slots=True)
class Evidence:
    source: str
    origin: str
    observed_at: Instant
    recorded_at: Instant | None = None
    kind: ActualKind = "observed"

    def __post_init__(self):
        _text(self.source)
        _text(self.origin)
        if type(self.observed_at) is not Instant or (self.recorded_at is not None and type(self.recorded_at) is not Instant):
            raise ValueError("explicit source/knowledge timestamps required")
        if self.kind not in {"observed", "reported", "quoted", "hypothesis", "simulated", "planned", "derived", "retraction"}:
            raise ValueError("explicit evidence status required")

    @property
    def available_at(self) -> Instant:
        return max(self.observed_at, self.recorded_at or self.observed_at)

    def data(self):
        return self.source, self.origin, self.observed_at.ticks, None if self.recorded_at is None else self.recorded_at.ticks, self.kind


def _validity(value) -> tuple:
    if type(value) is Instant:
        return "point", value.ticks
    if type(value) is Interval:
        return "interval", value.start.ticks, value.end.ticks
    raise ValueError("point or asserted half-open validity required")


def _holds(validity, at):
    return at == validity if type(validity) is Instant else validity.contains(at)


def _future_start(validity, evidence):
    # An actual observation cannot establish a point which has not happened,
    # or an interval that has not started, at its own observation time. Later
    # recording alone supplies no new world observation. An explicitly given
    # already-started validity interval may extend further (not a measured
    # future trajectory).
    start = validity if type(validity) is Instant else validity.start
    return start > evidence.observed_at


@dataclass(frozen=True, slots=True)
class StateFact:
    key: StateKey
    value: Value
    validity: Instant | Interval
    evidence: Evidence
    # A point is NOT persistence. This is an explicitly supplied initial
    # state/until-changed assumption inside a declared event-catalog model.
    persistent: bool = False

    def __post_init__(self):
        if type(self.key) is not StateKey or type(self.evidence) is not Evidence:
            raise ValueError("typed state/source required")
        object.__setattr__(self, "value", _value(self.value))
        _validity(self.validity)
        if type(self.persistent) is not bool or (self.persistent and type(self.validity) is not Instant):
            raise ValueError("persistent anchor must be an explicit observed point")

    def data(self):
        return self.key.data(), _value_data(self.value), _validity(self.validity), self.evidence.data(), self.persistent


@dataclass(frozen=True, slots=True)
class Motion:
    key: StateKey
    operation: Literal["set", "translate", "turn", "forward", "add"]
    value: Value

    def __post_init__(self):
        if type(self.key) is not StateKey:
            raise ValueError("typed motion target required")
        if self.operation == "set":
            value = _value(self.value)
        elif self.operation == "translate":
            value = _cell(self.value)
        elif self.operation in {"turn", "forward"}:
            value = _integer(self.value)
        elif self.operation == "add":
            if type(self.value) not in (int, Fraction):
                raise ValueError("exact numeric motion required")
            value = Fraction(self.value)
        else:
            raise ValueError("unregistered state transformation")
        object.__setattr__(self, "value", value)

    def data(self):
        value = ("integer", self.value) if type(self.value) is int else _value_data(self.value)
        return self.key.data(), self.operation, value


@dataclass(frozen=True, slots=True)
class Occurrence:
    """Possible event instant: alternative points/half-open windows or explicit unknown.

    An interval here is a domain of one occurrence, not a state holding throughout.
    """
    choices: tuple[Instant | Interval, ...] = ()
    unbounded: bool = False

    def __post_init__(self):
        options = tuple(dict.fromkeys(self.choices))
        for option in options:
            _validity(option)
        if type(self.unbounded) is not bool or self.unbounded == bool(options):
            raise ValueError("nonempty temporal alternatives OR explicit unbounded time required")
        object.__setattr__(self, "choices", options)

    def data(self):
        return tuple(_validity(o) for o in self.choices), self.unbounded

    def earliest(self, lower: int, upper: int) -> int | None:
        """Feasibility witness only, never a newly observed occurrence time."""
        if lower > upper:
            return None
        if self.unbounded:
            return lower
        options = []
        for option in self.choices:
            if type(option) is Instant:
                if lower <= option.ticks <= upper:
                    options.append(option.ticks)
            else:
                first = max(lower, option.start.ticks)
                if first < option.end.ticks and first <= upper:
                    options.append(first)
        return min(options, default=None)


@dataclass(frozen=True, slots=True)
class TimedEvent:
    event_id: str
    occurrence: Occurrence
    motions: tuple[Motion, ...]
    evidence: Evidence

    def __post_init__(self):
        _text(self.event_id)
        if self.event_id.startswith("@seed:") or type(self.occurrence) is not Occurrence or type(self.evidence) is not Evidence:
            raise ValueError("typed event/occurrence/evidence with nonreserved identity required")
        seq = tuple(self.motions)
        if not seq or any(type(m) is not Motion for m in seq):
            raise ValueError("actual event requires ordered transformations")
        object.__setattr__(self, "motions", seq)

    def data(self):
        return self.event_id, self.occurrence.data(), tuple(m.data() for m in self.motions), self.evidence.data()


@dataclass(frozen=True, slots=True)
class Before:
    first: str
    then: str
    source: str
    evidence: Evidence | None = None

    def __post_init__(self):
        _text(self.first)
        _text(self.then)
        _text(self.source)
        if self.evidence is not None and (type(self.evidence) is not Evidence or self.evidence.source != self.source):
            raise ValueError("same exact source required on temporal observation")

    def data(self):
        return self.first, self.then, self.source, None if self.evidence is None else self.evidence.data()


@dataclass(frozen=True, slots=True)
class Correction:
    evidence: Evidence
    retracts: tuple[str, ...]

    def __post_init__(self):
        if type(self.evidence) is not Evidence:
            raise ValueError("correction evidence required")
        refs = tuple(dict.fromkeys(_text(s) for s in self.retracts))
        if not refs or self.evidence.source in refs:
            raise ValueError("explicit earlier source references required")
        object.__setattr__(self, "retracts", refs)

    def data(self):
        return self.evidence.data(), self.retracts


@dataclass(frozen=True, slots=True)
class TemporalModel:
    scope: str
    facts: tuple[StateFact, ...] = ()
    events: tuple[TimedEvent, ...] = ()
    orders: tuple[Before, ...] = ()
    corrections: tuple[Correction, ...] = ()
    closed: bool = False
    closure_source: str = ""

    def __post_init__(self):
        _text(self.scope)
        if type(self.closed) is not bool or type(self.closure_source) is not str or (self.closed and not self.closure_source):
            raise ValueError("closed event catalog needs a supplied closure reference")
        for name, cls in (("facts", StateFact), ("events", TimedEvent), ("orders", Before), ("corrections", Correction)):
            seq = tuple(getattr(self, name))
            if any(type(r) is not cls for r in seq):
                raise ValueError("typed temporal model records required")
            object.__setattr__(self, name, seq)
        records = {}
        for r in (*self.facts, *self.events, *self.orders, *self.corrections):
            source = r.source if type(r) is Before else r.evidence.source
            if source in records and records[source] != r:
                raise ValueError("immutable source identity cannot be relabelled")
            records[source] = r

    @property
    def version(self):
        return _digest("temporal-model-v1", (self.scope, self.closed, self.closure_source,
                      tuple(r.data() for r in self.facts), tuple(r.data() for r in self.events),
                      tuple(r.data() for r in self.orders), tuple(r.data() for r in self.corrections)))


@dataclass(frozen=True, slots=True)
class TemporalGoal:
    keys: tuple[StateKey, ...]
    at: Instant  # described world instant
    snapshot: Instant  # information available by this instant

    def __post_init__(self):
        keys = tuple(self.keys)
        if not keys or any(type(k) is not StateKey for k in keys) or type(self.at) is not Instant or type(self.snapshot) is not Instant:
            raise ValueError("nonempty ordered state query with world/knowledge anchors required")
        object.__setattr__(self, "keys", keys)

    @property
    def version(self):
        return _digest("temporal-goal-v1", (tuple(k.data() for k in self.keys), self.at.ticks, self.snapshot.ticks))


@dataclass(frozen=True, slots=True)
class Limits:
    max_orders: int = 256
    max_operations: int = 65536
    max_events: int = 128
    max_edges: int = 512
    max_nodes: int = 8192

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.max_orders, self.max_operations, self.max_events,
                                                       self.max_edges, self.max_nodes)):
            raise ValueError("nonnegative exact limits required")


class _Exhausted(Exception):
    pass


@dataclass(slots=True)
class _Fuel:
    limits: Limits
    operations: int = 0
    nodes: int = 0
    native_operations: int = 0

    def use(self, count=1):
        if self.operations + count > self.limits.max_operations or not thinking.goes_on():
            raise _Exhausted
        self.operations += count

    def node(self):
        if self.nodes >= self.limits.max_nodes:
            raise _Exhausted
        self.use()
        self.nodes += 1


@dataclass(frozen=True, slots=True)
class _Node:
    id: str
    occurrence: Occurrence
    motions: tuple[Motion, ...]
    evidence: Evidence
    seed: bool = False

    def earliest(self, lower):
        # Actual occurrence must have happened by the stated observation time;
        # knowledge/ingestion time cannot make a future prediction actual.
        return self.occurrence.earliest(lower, self.evidence.observed_at.ticks)


@dataclass(frozen=True, slots=True)
class World:
    # Feasible order class relative to T; no internal representative time is
    # published as an acquired timestamp. Suffix permutations are irrelevant.
    before: tuple[str, ...]
    after: tuple[str, ...]
    sequence: tuple[str, ...]  # includes explicit seed anchors
    projection: tuple[Value | None, ...]
    proofs: tuple[tuple[StateKey, tuple[str, ...]], ...]
    unresolved: tuple[StateKey, ...] = ()
    conflict_sources: tuple[str, ...] = ()
    rejected: bool = False  # explicitly observed state-at-T contradiction


@dataclass(frozen=True, slots=True)
class Question:
    event_id: str
    other_event_id: str | None
    reason: Literal["occurrence", "before_query", "relative_order"]
    alternatives: tuple[Instant, ...] = ()
    separates: int = 0
    witness_pairs: int = 0
    # Diagnostic mathematical separator only; whether someone can actually
    # observe this time/offset is outside this prototype.
    actionable: bool = False


@dataclass(frozen=True, slots=True)
class Residual:
    facts: tuple[StateFact, ...]
    events: tuple[TimedEvent, ...]
    orders: tuple[Before, ...]
    corrections: tuple[Correction, ...]


@dataclass(frozen=True, slots=True)
class Certificate:
    model_version: str
    goal_version: str
    scope: str
    closure_source: str
    catalog_closed: bool
    relevant_events: tuple[str, ...]
    active_sources: tuple[str, ...]
    retracted_sources: tuple[str, ...]
    unaccounted_orders: tuple[str, ...]
    complete_enumeration: bool
    model_relative_complete: bool
    attempted_prefixes: int
    feasible_worlds: int
    rejected_worlds: int
    operations: int
    native_operations: int
    observed_origins: tuple[str, ...]
    projection_classes: tuple[tuple[tuple[Value | None, ...], int], ...]
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class HistoryResult:
    status: Literal["ready", "ambiguous", "unknown", "conflict", "exhausted", "conditional"]
    projection: tuple[Value | None, ...] | None
    conditional_projection: tuple[Value | None, ...] | None
    settled: tuple[Value | None, ...]
    worlds: tuple[World, ...]
    question: Question | None
    certificate: Certificate
    residual: Residual
    model: TemporalModel
    goal: TemporalGoal

    def applies_to(self, model: TemporalModel, goal: TemporalGoal) -> bool:
        return self.certificate.model_version == model.version and self.certificate.goal_version == goal.version


def _available(model, snapshot, fuel):
    records = {}
    for r in (*model.facts, *model.events, *model.orders):
        fuel.use()
        evidence = r.evidence
        source = r.source if type(r) is Before else evidence.source
        if evidence is None or evidence.kind == "observed" and evidence.available_at <= snapshot:
            records.setdefault(source, r)
    retracted = set()
    issues = []
    for c in model.corrections:
        fuel.use()
        if c.evidence.kind not in {"observed", "retraction"} or c.evidence.available_at > snapshot:
            continue
        for source in c.retracts:
            fuel.use()
            r = records.get(source)
            if r is None or (r.evidence is not None and r.evidence.available_at > c.evidence.available_at):
                issues.append("unavailable/not-prior correction target:" + c.evidence.source + ":" + source)
            else:
                retracted.add(source)
    return {k: v for k, v in records.items() if k not in retracted}, tuple(sorted(retracted)), issues


def _scope(model, goal, active, fuel):
    wanted = set(goal.keys)
    at = goal.at
    facts = []
    nodes = {}
    orders = []
    conflicts = []
    relevant = set()
    event_conflicts = set()
    seeds = {}
    for r in active.values():
        fuel.use()
        if type(r) is StateFact and r.key in wanted:
            if _future_start(r.validity, r.evidence):
                # Do not use this raw actual claim as an observed state or as
                # an anchor. An inconsistency relevant to this projection is
                # explicit; irrelevant dates are retained in residual.
                if r.persistent or _holds(r.validity, at):
                    conflicts.append("actual state starts after observation:" + r.evidence.source)
                continue
            if r.persistent:
                key = r.key, r.validity
                older = seeds.get(key)
                if older is not None and older.value != r.value:
                    conflicts.append("contradictory observed state anchors:" + repr((r.key.data(), r.validity.ticks)))
                elif older is None or r.evidence.observed_at < older.evidence.observed_at:
                    seeds[key] = r
                if r.validity == at:
                    facts.append(r)  # explicit observed point also constrains this exact slice
            elif _holds(r.validity, at):
                facts.append(r)
        elif type(r) is TimedEvent:
            if any(m.key in wanted for m in r.motions):
                relevant.add(r.event_id)
            if r.event_id in nodes and nodes[r.event_id].evidence.source != r.evidence.source:
                # Same occurrence identity repeated by a second observer:
                # identical motion/time is corroboration, not a second event.
                # The strongest actual observation-time upper bound is the
                # earliest source, independent of record delivery order.
                previous = nodes[r.event_id]
                if previous.occurrence != r.occurrence or previous.motions != r.motions:
                    event_conflicts.add(r.event_id)
                elif r.evidence.observed_at < previous.evidence.observed_at:
                    nodes[r.event_id] = _Node(r.event_id, r.occurrence, r.motions, r.evidence)
                continue
            nodes[r.event_id] = _Node(r.event_id, r.occurrence, r.motions, r.evidence)
        elif type(r) is Before:
            orders.append(r)
    for r in seeds.values():
        event_id = "@seed:" + r.evidence.source
        nodes[event_id] = _Node(event_id, Occurrence((r.validity,)),
                               (Motion(r.key, "set", r.value),), r.evidence, True)
        relevant.add(event_id)
    # An apparently unrelated event can bridge two relevant events by a
    # temporal-order constraint. Keep the whole connected temporal component.
    linked = defaultdict(set)
    for order in orders:
        fuel.use()
        linked[order.first].add(order.then)
        linked[order.then].add(order.first)
    todo = list(relevant)
    while todo:
        fuel.use()
        node = todo.pop()
        for neighbour in sorted(linked.get(node, ())):
            if neighbour not in relevant:
                relevant.add(neighbour)
                todo.append(neighbour)
    conflicts.extend("conflicting observations of same relevant event:" + event_id
                     for event_id in sorted(event_conflicts & relevant))
    if len(relevant) > fuel.limits.max_events:
        raise _Exhausted
    active_orders = tuple(r for r in orders if r.first in relevant or r.then in relevant)
    if len(active_orders) > fuel.limits.max_edges:
        raise _Exhausted
    missing_order = tuple(r.source for r in active_orders if r.first not in nodes or r.then not in nodes)
    predecessors = {node: set() for node in relevant if node in nodes}
    for r in active_orders:
        if r.first in predecessors and r.then in predecessors:
            predecessors[r.then].add(r.first)
    chosen = {key: nodes[key] for key in sorted(relevant) if key in nodes}
    return facts, chosen, predecessors, active_orders, missing_order, conflicts


def _apply(motion, value, fuel):
    fuel.use()
    op, argument = motion.operation, motion.value
    if op == "set":
        return argument
    if value is None:
        return None
    if op == "add" and type(value) is Fraction:
        fuel.native_operations += 1
        return Fraction(shares.SIGN_WAYS[0](value, argument))
    if op == "turn" and type(value) is Pose and value.facing is not None:
        fuel.native_operations += 1
        return Pose(value.cell, grid._turned(value.facing, argument))
    if op == "forward" and type(value) is Pose and value.facing is not None:
        fuel.native_operations += 1
        return Pose(tuple(x + argument * d for x, d in zip(value.cell, value.facing, strict=True)), value.facing)
    if op == "translate" and (type(value) is Pose or type(value) is tuple):
        cell = value.cell if type(value) is Pose else value
        fuel.native_operations += 1
        moved = tuple(x + d for x, d in zip(cell, argument, strict=True))
        return Pose(moved, value.facing) if type(value) is Pose else moved
    return None  # unsupported/missing operand, never zero or unchanged by fiat


def _evaluate(prefix, remaining, nodes, facts, goal, fuel):
    states = {}
    sources = defaultdict(tuple)
    wanted = set(goal.keys)
    for key in prefix:
        node = nodes[key]
        for motion in node.motions:
            if motion.key not in wanted:
                continue
            updated = _apply(motion, states.get(motion.key), fuel)
            states[motion.key] = updated
            sources[motion.key] = ((node.evidence.source,) if motion.operation == "set" else
                                   tuple(dict.fromkeys((*sources[motion.key], node.evidence.source))))
    conflict = []
    # A direct point/interval observation at T is an independently supplied
    # constraint on the history. Keep inconsistent candidate orders as rejected
    # witnesses; do not claim one was an observed event or silently discard it.
    for fact in facts:
        fuel.use()
        current = states.get(fact.key)
        if current is not None and current != fact.value:
            conflict.extend((*sources[fact.key], fact.evidence.source))
        else:
            states[fact.key] = fact.value
            sources[fact.key] = tuple(dict.fromkeys((*sources[fact.key], fact.evidence.source)))
    projection = tuple(states.get(k) for k in goal.keys)
    return World(tuple(key for key in prefix if not nodes[key].seed),
                 tuple(key for key in remaining if not nodes[key].seed), tuple(prefix), projection,
                 tuple((k, sources[k]) for k in dict.fromkeys(goal.keys)),
                 tuple(k for k in dict.fromkeys(goal.keys) if states.get(k) is None),
                 tuple(dict.fromkeys(conflict)), bool(conflict))


def _suffix_possible(nodes, predecessors, remaining, timed, after, fuel):
    """Earliest-feasible schedule for a strict DAG after T, no order enumeration.

    Independent point domains have a monotone earliest choice. In topological
    order the minimal feasible assignment dominates every later assignment for
    feasibility of outgoing before edges. This is an existential witness, not
    the real time. All suffix order permutations have the same query projection.
    """
    held = dict(timed)
    todo = set(remaining)
    while todo:
        fuel.use()
        available = sorted(key for key in todo if predecessors[key] <= held.keys())
        if not available:
            return False
        for key in available:
            fuel.use(1 + len(nodes[key].occurrence.choices))
            lower = max((after, *(held[p] + 1 for p in predecessors[key])))
            stamp = nodes[key].earliest(lower)
            if stamp is None:
                return False
            held[key] = stamp
            todo.remove(key)
    return True


def _enumerate(nodes, predecessors, facts, goal, fuel, worlds):
    at = goal.at.ticks
    # Bound the purely symbolic feasibility floor before finite anchors. There
    # are at most n strict microtick increments before the earliest endpoint;
    # this is not reported as an actual timestamp. No dense time mesh.
    endpoints = [at]
    for node in nodes.values():
        endpoints.append(node.evidence.observed_at.ticks)
        endpoints.extend(o.ticks if type(o) is Instant else o.start.ticks for o in node.occurrence.choices)
    floor = min(endpoints) - len(nodes) - 1

    def visit(prefix, remaining, timed, last):
        fuel.node()
        # Stop exactly at T if all remaining events can occur strictly after T.
        if _suffix_possible(nodes, predecessors, remaining, timed, at + 1, fuel):
            if len(worlds) >= fuel.limits.max_orders:
                raise _Exhausted
            worlds.append(_evaluate(prefix, tuple(sorted(remaining)), nodes, facts, goal, fuel))
        for key in sorted(remaining):
            fuel.use()
            if not predecessors[key] <= timed.keys():
                continue
            lower = max((last, *(timed[p] + 1 for p in predecessors[key])))
            fuel.use(len(nodes[key].occurrence.choices))
            stamp = nodes[key].earliest(lower)
            if stamp is None or stamp > at:
                continue
            visit((*prefix, key), remaining - {key}, {**timed, key: stamp}, stamp)

    visit((), set(nodes), {}, floor)


def _question(worlds, nodes, fuel):
    # Finite witness separation only; no imaginary exact observed time inferred.
    usable = [w for w in worlds if not w.rejected and all(v is not None for v in w.projection)]
    best = None
    pairs = []
    try:
        for i, a in enumerate(usable):
            for j in range(i):
                fuel.use()
                b = usable[j]
                if a.projection != b.projection:
                    pairs.append((a, b))
        for key, node in sorted(nodes.items()):
            if node.seed:
                continue
            separated = 0
            for a, b in pairs:
                fuel.use()
                separated += (key in a.before) != (key in b.before)
            if separated and (best is None or separated > best.separates):
                points = tuple(sorted(o for o in node.occurrence.choices if type(o) is Instant))
                best = Question(key, None, "occurrence" if len(points) > 1 else "before_query", points,
                                separated, len(pairs))
        if best is not None:
            return best
        actual = sorted(key for key in nodes if not nodes[key].seed)
        for i, first in enumerate(actual):
            for then in actual[i+1:]:
                separated = 0
                for a, b in pairs:
                    fuel.use()
                    if first in a.before and then in a.before and first in b.before and then in b.before:
                        separated += (a.before.index(first) < a.before.index(then)) != (
                            b.before.index(first) < b.before.index(then))
                if separated and (best is None or separated > best.separates):
                    best = Question(first, then, "relative_order", (), separated, len(pairs))
    except _Exhausted:
        pass
    return best


def query(model: TemporalModel, goal: TemporalGoal, limits: Limits = Limits()) -> HistoryResult:
    if type(model) is not TemporalModel or type(goal) is not TemporalGoal or type(limits) is not Limits:
        raise ValueError("typed history model, goal, limits required")
    fuel = _Fuel(limits)
    active = {}
    facts, nodes, active_orders = (), {}, ()
    retracted = missing_order = ()
    worlds = []
    reasons = []
    exhausted = False
    conflict = False
    future = goal.at > goal.snapshot
    with thinking.of_a_turn():
        try:
            active, retracted, custody_issues = _available(model, goal.snapshot, fuel)
            reasons.extend(custody_issues)
            facts, nodes, predecessors, active_orders, missing_order, conflicts = _scope(model, goal, active, fuel)
            reasons.extend(conflicts)
            # The same world slice cannot contain contrary observed states.
            values = defaultdict(set)
            for fact in facts:
                values[fact.key].add(fact.value)
            if any(len(v) > 1 for v in values.values()):
                conflicts.append("contradictory observed states at query instant")
                reasons.append(conflicts[-1])
            conflict = bool(conflicts)
            if future:
                reasons.append("world query is after knowledge snapshot; no actual future assertion")
            elif missing_order:
                reasons.append("temporal order refers to unavailable event")
            elif not conflict and not custody_issues:
                _enumerate(nodes, predecessors, facts, goal, fuel, worlds)
                if not worlds:
                    conflict = True
                    reasons.append("no feasible relative ordering within supplied temporal constraints")
        except (_Exhausted, RecursionError):
            exhausted = True
        feasible = tuple(w for w in worlds if not w.rejected)
        if worlds and not feasible and not exhausted:
            conflict = True
            reasons.append("every feasible ordering contradicts explicit observed state at T")
        enumerated = (not exhausted and not future and not conflict and not missing_order
                      and not any(r.startswith("unavailable/not-prior") for r in reasons)
                      and bool(feasible))
        scoped = enumerated and model.closed
        complete = scoped and all(all(v is not None for v in w.projection) for w in feasible)
        stable = tuple((feasible[0].projection[i] if enumerated and feasible[0].projection[i] is not None
                        and all(w.projection[i] == feasible[0].projection[i] for w in feasible) else None)
                       for i in range(len(goal.keys)))
        classes = Counter(w.projection for w in feasible if all(v is not None for v in w.projection))
        projection = conditional = None
        if conflict:
            status = "conflict"
        elif exhausted:
            status = "exhausted"
        elif all(v is not None for v in stable) and complete:
            status, projection = "ready", stable
        elif all(v is not None for v in stable) and enumerated:
            status, conditional = "conditional", stable
        elif len(classes) > 1:
            status = "ambiguous"
        else:
            status = "unknown"
        question = _question(worlds, nodes, fuel) if status in {"ambiguous", "unknown", "exhausted"} else None
    used_sources = {f.evidence.source for f in facts} | {n.evidence.source for n in nodes.values()} | {o.source for o in active_orders}
    residual = Residual(tuple(f for f in model.facts if f.evidence.source not in used_sources),
                        tuple(e for e in model.events if e.evidence.source not in used_sources),
                        tuple(o for o in model.orders if o.source not in used_sources), model.corrections)
    origins = tuple(dict.fromkeys(r.evidence.origin for r in active.values() if r.evidence is not None
                                 and r.evidence.source in used_sources))
    cert = Certificate(model.version, goal.version, model.scope, model.closure_source, model.closed,
                       tuple(key for key, node in nodes.items() if not node.seed), tuple(sorted(active)), retracted,
                       missing_order, enumerated, complete, fuel.nodes, len(feasible), len(worlds)-len(feasible),
                       fuel.operations, fuel.native_operations, origins, tuple(classes.items()), tuple(reasons))
    return HistoryResult(status, projection, conditional, stable if scoped else (None,) * len(goal.keys),
                         tuple(worlds), question, cert, residual, model, goal)


# --- exact co-temporal relation slice using the existing native stands Lesson -------------

@dataclass(frozen=True, slots=True)
class TimedStand:
    stand: stands.Stand
    validity: Instant | Interval
    evidence: Evidence

    def __post_init__(self):
        if type(self.stand) is not stands.Stand or type(self.evidence) is not Evidence:
            raise ValueError("native Stand and temporal evidence required")
        _validity(self.validity)


@dataclass(frozen=True, slots=True)
class RelationResult:
    status: Literal["ready", "unsatisfied", "unknown", "conflict", "exhausted", "conditional"]
    proof: tuple[TimedStand, ...]
    active: tuple[TimedStand, ...]
    residual: tuple[TimedStand, ...]
    at: Instant
    snapshot: Instant
    invalid_sources: tuple[str, ...] = ()
    disputed: tuple[stands.Stand, ...] = ()
    unsupported_rules: tuple[stands.Step, ...] = ()


def relation_at(records: tuple[TimedStand, ...], goal: stands.Stand, at: Instant, snapshot: Instant,
                lesson: stands.Lesson, *, closed: bool = False, closure_source: str = "") -> RelationResult:
    """Check native relation closure only over assertions simultaneous at T.

    Native follows has a bounded closure and only a representative raw
    premise path. Quarantine future-start observations; on contradiction,
    seek an undisputed native proof and verify its premise-only closure.
    Decline if none can be established within this bounded replay. This
    static slice adapter is not general truth maintenance or temporal logic.
    """
    records = tuple(records)
    if (any(type(r) is not TimedStand for r in records) or type(goal) is not stands.Stand
            or type(at) is not Instant or type(snapshot) is not Instant or type(lesson) is not stands.Lesson
            or type(closed) is not bool or type(closure_source) is not str):
        raise ValueError("exact scoped native Stand records and Lesson required")
    # A caller's boolean alone is not an explicit scope reference. Validate
    # native Lesson's supported premise arities rather than silently truncating
    # arbitrary supplied multi-premise rules.
    closed = closed and bool(closure_source)
    available = tuple(r for r in records if at <= snapshot and r.evidence.kind == "observed"
                      and r.evidence.available_at <= snapshot and _holds(r.validity, at))
    invalid = tuple(dict.fromkeys(r.evidence.source for r in available
                                  if _future_start(r.validity, r.evidence)))
    invalid_ids = set(invalid)
    active = tuple(r for r in available if r.evidence.source not in invalid_ids)
    residual = tuple(r for r in records if r not in active)
    disputed = ()
    unsupported_rules = ()

    def result(status, proof=()):
        return RelationResult(status, tuple(proof), active, residual, at, snapshot, invalid,
                              disputed, unsupported_rules)

    by_source = {}
    for r in records:
        earlier = by_source.setdefault(r.evidence.source, r)
        if earlier != r:
            return result("conflict")

    def supported(step, arities):
        if len(step.told) not in arities:
            return False
        # Native stand_of/_learnt excludes self-relation atoms. Manually
        # supplied repeated-variable atoms are outside that learned rule schema:
        # Lesson.follows binds {one: stand.one, other: stand.other}, which
        # silently overwrites the first binding when one == other. Reject
        # both premise and conclusion (including last-pass rules) before any
        # native closure. This does not prohibit explicit reflexive facts.
        if any(one == other for _, one, other, _ in (*step.told, step.then)):
            return False
        ports = [set(p[1:3]) for p in step.told]
        # Native two-premise joins require a shared bound variable; conclusions
        # must only use variables bound by the premises. Do not invoke native
        # follows on malformed externally supplied rules.
        return ((len(ports) == 1 or bool(ports[0] & ports[1]))
                and set(step.then[1:3]) <= set.union(*ports))

    unsupported_rules = tuple(s for s in lesson.steps if not supported(s, (1, 2))) + tuple(
        s for s in lesson.last if not supported(s, (1,)))
    if at > snapshot or unsupported_rules:
        # A partially unsupported supplied lesson is not a complete relation
        # model. Keep all raw records and identify the rejected rules.
        return result("unknown")

    def closure(known):
        if not thinking.goes_on() or len(known) >= stands._MOST:
            raise _Exhausted
        found = lesson.follows(known)
        if not thinking.goes_on() or len(found) >= stands._MOST:
            raise _Exhausted
        return found

    with thinking.of_a_turn():
        try:
            raw = tuple(r.stand for r in active)
            found = closure(raw)
            opposite = replace(goal, so=not goal.so)
            disputed = tuple(s for s in found if replace(s, so=not s.so) in found)
            if goal in found and opposite in found:
                return result("conflict", (r for r in active if r.stand in (*found[goal], *found[opposite])))
            selected = goal if goal in found else opposite if opposite in found else None
            if selected is None:
                return result("unknown")
            witness = found[selected]
            if disputed and selected not in raw:
                blocked = set(disputed)
                # Native path stores raw premises only, not intermediate
                # inferred stands. A premise-only native replay must therefore
                # avoid *all* globally disputed stands, including inferred ones.
                # This is a sufficient, deliberately conservative proof test.
                def clean_path(candidate):
                    if selected not in candidate:
                        return None
                    proof = candidate[selected]
                    if blocked.intersection(proof):
                        return None
                    verified = closure(proof)
                    return proof if selected in verified and not blocked.intersection(verified) else None

                # First remove disputed propositions from the raw scene.
                clean = tuple(s for s in raw if s not in blocked)
                candidate = found if clean == raw else closure(clean)
                witness = clean_path(candidate)
                if witness is None:
                    # A derived contradiction may survive even without any
                    # disputed raw propositions. One more bounded, conservative
                    # retry removes the representative dispute-premise paths;
                    # a genuinely independent alternative can remain. This is
                    # NOT complete enumeration of native alternative proofs.
                    implicated = {p for s in disputed for p in found[s]}
                    reduced = tuple(s for s in clean if s not in implicated)
                    if reduced != clean:
                        witness = clean_path(closure(reduced))
                if witness is None:
                    return result("unknown")
            # An undisputed direct observation is an independent witness; it
            # does not require a derived path through another contradiction.
            proof = tuple(r for r in active if r.stand in witness)
            return result(("ready" if selected == goal else "unsatisfied") if closed else "conditional", proof)
        except _Exhausted:
            return result("exhausted")
