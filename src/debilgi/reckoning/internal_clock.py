"""Offline experiments: an exact clock coordinates time, not knowledge.

World time projects supplied coupled alternatives using existing temporal
coordinates. An internal monotonic clock meters cooperative work and calls the
existing goal-relative native Table/Tree completion checker. These are distinct
spaces. No clock phase is evidence that a goal has been solved, and no online
reader, learning clock, or answer-entrypoint is changed here.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from time import monotonic_ns
from typing import Literal

from debilgi.language import thinking
from debilgi.reckoning import semantic_completion as completion
from debilgi.reckoning.temporal_coordinate import (
    CivilTime, Coordinate, Instant, MixedRadix, resolve_civil,
)


def _nonnegative(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(label + " must be a nonnegative exact integer")
    return value


# --- time in the described world -------------------------------------------------------

Endpoint = int | Coordinate | Instant | CivilTime
TimeAtom = int | str | bool
_TIME_FIELDS = frozenset({"elapsed", "order", "within_limit", "remaining"})


@dataclass(frozen=True, slots=True)
class TimePair:
    """One *coupled* endpoint alternative, supplied, not independently learned."""
    start: Endpoint
    end: Endpoint
    source: str

    def __post_init__(self):
        if any(type(v) not in (int, Coordinate, Instant, CivilTime) for v in (self.start, self.end)):
            raise ValueError("typed exact endpoints required")
        if type(self.source) is not str or not self.source:
            raise ValueError("explicit alternative source required")


@dataclass(frozen=True, slots=True)
class TimeWorld:
    source: str
    start: int
    end: int
    projection: tuple[TimeAtom, ...]


@dataclass(frozen=True, slots=True)
class TimeComparison:
    status: Literal["ready", "ambiguous", "unknown", "conditional", "exhausted"]
    projection: tuple[TimeAtom, ...] | None
    conditional_projection: tuple[TimeAtom, ...] | None
    worlds: tuple[TimeWorld, ...]
    unresolved: tuple[tuple[str, str], ...]
    pairs: tuple[TimePair, ...]
    requirements: tuple[str, ...]
    limit: int | None
    radix: MixedRadix | None
    closed: bool
    closure_source: str
    complete: bool
    operations: int
    unit: Literal["ticks", "UTC_microseconds"] | None


def compare_time(pairs: Iterable[TimePair], requirements: tuple[str, ...], *, limit: int | None = None,
                 radix: MixedRadix | None = None, closed: bool = False, closure_source: str = "",
                 max_combinations: int = 256) -> TimeComparison:
    """Project exact signed elapsed/order/deadline results across supplied pairs.

    Fixed tick coordinates and UTC microseconds are separate domains. Within
    a single pair, civil label ambiguities expand independently; callers with
    correlated offsets must instead supply explicit coupled Instant pairs.
    `within_limit` is a WORLD inclusive nonnegative duration bound, distinct
    from the strict internal computation deadline. A closure reference is a
    supplied finite hypothesis contract, not proof of real-world completeness.
    """
    pairs, requirements = tuple(pairs), tuple(requirements)
    if any(type(p) is not TimePair for p in pairs) or not requirements or any(type(r) is not str or r not in _TIME_FIELDS for r in requirements):
        raise ValueError("typed pairs and nonempty ordered time goal required")
    if radix is not None and type(radix) is not MixedRadix:
        raise ValueError("explicit fixed coordinate radix required")
    if type(closed) is not bool or type(closure_source) is not str or (closed and not closure_source):
        raise ValueError("closed alternatives require an explicit scope source")
    if limit is not None:
        _nonnegative(limit, "world limit")
    elif any(r in {"within_limit", "remaining"} for r in requirements):
        raise ValueError("world duration bound required")
    _nonnegative(max_combinations, "combination cap")
    family = {"ticks" if type(v) in (int, Coordinate) else "UTC_microseconds"
              for p in pairs for v in (p.start, p.end)}
    if len(family) > 1 or (family == {"UTC_microseconds"} and radix is not None):
        raise ValueError("do not mix abstract fixed ticks and absolute/civil time")
    unit = next(iter(family), None)
    sources = {}
    for p in pairs:
        if sources.setdefault(p.source, p) != p:
            raise ValueError("same alternative source cannot be relabelled")

    def resolve(value):
        if type(value) is int:
            return (value,), "exact"
        if type(value) is Coordinate:
            if radix is None:
                return (), "missing radix"
            return (radix.flatten(value),), "exact"
        if type(value) is Instant:
            return (value.ticks,), "exact"
        held = resolve_civil(value)
        return tuple(i.ticks for i in held.instants), held.status

    worlds = []
    unresolved = []
    exhausted = False
    operations = 0
    with thinking.of_a_turn():
        for p in sources.values():
            if not thinking.goes_on() or thinking.was_stopped():
                exhausted = True
                break
            start, why_a = resolve(p.start)
            end, why_b = resolve(p.end)
            if not start or not end:
                unresolved.append((p.source, why_a if not start else why_b))
                continue
            for a in start:
                for b in end:
                    if operations >= max_combinations or not thinking.goes_on() or thinking.was_stopped():
                        exhausted = True
                        break
                    operations += 1
                    d = Instant(a).difference(Instant(b)) if unit == "UTC_microseconds" else b - a
                    values = {"elapsed": d, "order": "earlier" if d < 0 else "later" if d > 0 else "equal"}
                    if limit is not None:
                        values.update(within_limit=0 <= d <= limit, remaining=limit-d)
                    worlds.append(TimeWorld(p.source, a, b, tuple(values[r] for r in requirements)))
                if exhausted:
                    break
            if exhausted:
                break
    complete = bool(worlds) and not unresolved and not exhausted
    distinct = {w.projection for w in worlds}
    projection = conditional = None
    if exhausted:
        status = "exhausted"
    elif not complete:
        status = "unknown"
    elif len(distinct) > 1:
        status = "ambiguous"
    elif closed:
        status, projection = "ready", worlds[0].projection
    else:
        status, conditional = "conditional", worlds[0].projection
    return TimeComparison(status, projection, conditional, tuple(worlds), tuple(unresolved), pairs,
                          requirements, limit, radix, closed, closure_source, complete, operations, unit)


# --- time of the agent's computations --------------------------------------------------

@dataclass(frozen=True, slots=True)
class Work:
    """One supplied cooperative work unit; its declared cost precedes execution.

    Callback returns a new immutable native Model/snapshot. It can acquire
    external evidence in a real harness; no contents are inferred by the clock.
    The declared cost is a logical counter, NOT a measured CPU instruction count.
    """
    operations: int
    run: Callable[[], completion.Model]

    def __post_init__(self):
        _nonnegative(self.operations, "work cost")
        if not callable(self.run):
            raise ValueError("cooperative work callback required")


@dataclass(frozen=True, slots=True)
class ClockLimits:
    budget_ns: int
    max_operations: int
    max_solver_calls: int = 1024
    max_steps: int = 256
    reserve_ns: int = 0
    native_limits: completion.Limits = completion.Limits()

    def __post_init__(self):
        for name in ("budget_ns", "max_operations", "max_solver_calls", "max_steps", "reserve_ns"):
            _nonnegative(getattr(self, name), name)
        if self.reserve_ns > self.budget_ns or type(self.native_limits) is not completion.Limits:
            raise ValueError("reserve within total budget and exact native limits required")


@dataclass(frozen=True, slots=True)
class Policy:
    mode: Literal["fixed", "event", "adaptive"] = "fixed"
    interval: int = 3
    stall_after: int = 6

    def __post_init__(self):
        if self.mode not in {"fixed", "event", "adaptive"} or any(type(v) is not int or v < 1 for v in (self.interval, self.stall_after)):
            raise ValueError("known policy and positive checkpoint intervals required")


@dataclass(frozen=True, slots=True)
class ClockReading:
    elapsed_ns: int
    remaining_ns: int
    phase: Coordinate | None = None


class _ClockInvalid(Exception):
    pass


class _Clock:
    def __init__(self, now, budget, radix):
        if not callable(now) or (radix is not None and type(radix) is not MixedRadix):
            raise ValueError("explicit monotonic source and optional exact radix required")
        self.now, self.budget, self.radix = now, budget, radix
        self.start = self.previous = now()
        if type(self.start) is not int:
            raise ValueError("monotonic nanosecond clock must return exact integers")
        self.last = ClockReading(0, budget, radix.unflatten(0) if radix else None)

    def read(self):
        current = self.now()
        if type(current) is not int or current < self.previous:
            raise _ClockInvalid("monotonic source regressed or became noninteger")
        self.previous = current
        elapsed = current - self.start
        phase = self.radix.unflatten(elapsed) if self.radix else None
        if phase is not None:
            # Same budget computed through lossless coordinate representation.
            # Neither encoding changes available time or the semantic proof.
            elapsed = self.radix.flatten(phase)
        self.last = ClockReading(elapsed, self.budget-elapsed, phase)
        return self.last


@dataclass(frozen=True, slots=True)
class Checkpoint:
    step: int
    reason: str
    before: ClockReading
    after: ClockReading
    model_version: str
    native_status: str
    eligible: bool
    operations: int
    solver_calls: int
    settled: tuple[completion.Atom, ...]
    blocking: tuple
    progress: Literal["initial", "changed", "unchanged"]
    complete: bool


@dataclass(frozen=True, slots=True)
class Deliberation:
    status: Literal["ready", "unsatisfied", "unknown", "ambiguous", "conflict", "exhausted", "conditional"]
    termination: str
    projection: tuple[completion.Atom, ...] | None
    clock: ClockReading
    steps: int
    work_operations: int
    native_operations: int
    solver_calls: int
    checkpoints: tuple[Checkpoint, ...]
    last_completion: completion.Completion | None
    model: completion.Model
    goal: completion.Goal
    history: tuple[completion.Model, ...]
    policy: Policy
    limits: ClockLimits

    @property
    def operations(self):
        return self.work_operations + self.native_operations

    @property
    def question(self):
        # Diagnostic native hypothesis separator only, not a user prompt or
        # a claim that it is observable by some external sensor.
        checked = self.last_completion
        return (checked.question if checked is not None and checked.applies_to(self.model, self.goal)
                and self.status not in {"ready", "unsatisfied"} else None)


def _scope_signature(model, relevant):
    # Use the previous native goal scope, not a second inference engine.
    # New/changed producer for a relevant quantity changes this signature,
    # so new transitive dependency has to be inspected at the next check.
    return (model.scope, model.closed, model.closure_source,
            tuple(o.data() for o in model.observations if o.what in relevant and o.kind == "observed"),
            tuple(f.data() for f in model.formulas if f.gives in relevant),
            tuple(d.data() for d in model.domains if d.what in relevant))


def deliberate(initial: completion.Model, goal: completion.Goal, work: Iterable[Work],
               limits: ClockLimits, policy: Policy = Policy(), *, now: Callable[[], int] = monotonic_ns,
               radix: MixedRadix | None = None) -> Deliberation:
    """Check native goal readiness at budgeted cooperative checkpoints.

    Fixed: every interval completed work units; event: any model version
    change; adaptive: relevant-signature change or a stall review after
    stall_after units. All check initially and before finishing a changed
    snapshot. Identical versions need not be recomputed under any policy.
    Only a before-deadline, matching *native* complete result in a declared
    closed model may stop early. The user of this adapter must not claim a
    closed snapshot while material input remains unaccounted for. No policy
    learns a progress percentage or cancellation boundary inside a callback.
    """
    if type(initial) is not completion.Model or type(goal) is not completion.Goal or type(limits) is not ClockLimits or type(policy) is not Policy:
        raise ValueError("exact native model, goal, clock limits and policy required")
    clock = _Clock(now, limits.budget_ns, radix)
    current = initial
    history = [initial]
    checks = []
    steps = used = native_ops = calls = checked_step = 0
    last = None
    last_version = None
    signature = None
    status, termination, projection = "exhausted", "budget", None

    def remaining_ops():
        return limits.max_operations-used-native_ops

    def remaining_calls():
        return limits.max_solver_calls-calls

    def stop_reason(stamp):
        if stamp.remaining_ns <= 0:
            return "budget"
        if thinking.was_stopped() or not thinking.goes_on():
            return "native_deadline"
        return None

    def checkpoint(reason):
        nonlocal last, last_version, checked_step, native_ops, calls, signature
        nonlocal status, termination, projection
        before = clock.read()
        if (stopped := stop_reason(before)) is not None:
            termination = stopped
            return False
        version = current.version
        # A receipt is reusable within one run only for the exact immutable
        # version and goal; this doesn't cache an answer for new input.
        if last_version == version and last is not None:
            return True
        if remaining_ops() <= 0 or remaining_calls() <= 0:
            termination = "operations" if remaining_ops() <= 0 else "solver_calls"
            return False
        caps = replace(limits.native_limits,
                       max_operations=min(limits.native_limits.max_operations, remaining_ops()),
                       max_solver_calls=min(limits.native_limits.max_solver_calls, remaining_calls()))
        if (stopped := stop_reason(clock.read())) is not None:
            termination = stopped
            return False
        checked = completion.complete(current, goal, caps)
        cert = checked.certificate
        native_ops += cert.operations
        calls += cert.solver_calls
        # Include final proof/version/frontier validation in the elapsed guard.
        # Even a native ready object computed too late cannot be an answer.
        matching = checked.applies_to(current, goal) and cert.model_version == version
        blocking = tuple(sorted({q for w in checked.worlds for q in w.blocking},
                                key=lambda q:(q.kind,q.owner,q.unit,q.step)))
        prior = (last.status, last.settled, tuple(q for w in last.worlds for q in w.blocking)) if last else None
        progress = "initial" if prior is None else "changed" if (
            checked.status != prior[0] or checked.settled != prior[1] or set(blocking) != set(prior[2])) else "unchanged"
        proof_ready = (checked.status in {"ready", "unsatisfied"} and checked.projection is not None
                       and cert.model_relative_complete and cert.complete_enumeration and current.closed and matching)
        next_signature = (_scope_signature(current, frozenset(cert.relevant))
                          if cert.complete_enumeration else None)
        after = clock.read()
        stopped = stop_reason(after)
        eligible = stopped is None and matching and remaining_ops() >= 0 and remaining_calls() >= 0
        checks.append(Checkpoint(steps, reason, before, after, version, checked.status, eligible,
                                 cert.operations, cert.solver_calls, checked.settled, blocking, progress,
                                 cert.model_relative_complete))
        if not eligible:
            termination = stopped or ("operations" if remaining_ops() < 0 else (
                "solver_calls" if remaining_calls() < 0 else "version"))
            return False
        last, last_version, checked_step, signature = checked, version, steps, next_signature
        if proof_ready:
            status, termination, projection = checked.status, "goal", checked.projection
            return False
        return True

    def finish(reason):
        nonlocal status, termination
        termination = reason
        if not checkpoint("final:" + reason):
            return
        # Final status represents the checked model, but interruption leaving
        # more cooperative work available isn't equivalent to proving ignorance.
        termination = reason
        if reason == "work_end" and last is not None and last_version == current.version:
            status = last.status if last.status not in {"ready", "unsatisfied"} else "unknown"

    with thinking.of_a_turn():
        try:
            if checkpoint("initial"):
                stream = iter(work)
                while True:
                    held = clock.read()
                    if (stopped := stop_reason(held)) is not None:
                        termination = stopped
                        break
                    if held.remaining_ns <= limits.reserve_ns:
                        finish("reserve")
                        break
                    if steps >= limits.max_steps:
                        finish("steps")
                        break
                    if remaining_ops() <= 0 or remaining_calls() <= 0:
                        finish("operations" if remaining_ops() <= 0 else "solver_calls")
                        break
                    try:
                        unit = next(stream)
                    except StopIteration:
                        finish("work_end")
                        break
                    if type(unit) is not Work:
                        raise ValueError("cooperative Work records required")
                    # Iterator production itself may have consumed time. A
                    # callback whose declared fuel does not fit never starts.
                    held = clock.read()
                    if (stopped := stop_reason(held)) is not None:
                        termination = stopped
                        break
                    if held.remaining_ns <= limits.reserve_ns:
                        finish("reserve")
                        break
                    if unit.operations > remaining_ops():
                        finish("operations")
                        break
                    used += unit.operations
                    current = unit.run()
                    if type(current) is not completion.Model:
                        raise ValueError("work must return an exact native Model")
                    history.append(current)
                    steps += 1
                    if (stopped := stop_reason(clock.read())) is not None:
                        termination = stopped
                        break
                    version = current.version
                    changed = last_version != version
                    reason = None
                    if policy.mode == "fixed" and steps-checked_step >= policy.interval and changed:
                        reason = "fixed"
                    elif policy.mode == "event" and changed:
                        reason = "event"
                    elif policy.mode == "adaptive" and changed:
                        if signature is None or last is None or _scope_signature(current, frozenset(last.certificate.relevant)) != signature:
                            reason = "relevant_change"
                        elif steps-checked_step >= policy.stall_after:
                            reason = "stall_review"
                    if reason is not None and not checkpoint(reason):
                        break
            # Guard the final semantic receipt/status once more after all
            # result selection and bookkeeping within this computation.
            if (stopped := stop_reason(clock.read())) is not None:
                status, termination, projection = "exhausted", stopped, None
        except _ClockInvalid:
            status, termination, projection = "exhausted", "clock_invalid", None
    # No post-deadline proof is accepted. The last eligible native result and
    # all reached snapshots remain inspectable, not re-labelled as a current
    # successful answer if the run exhausted.
    return Deliberation(status, termination, projection, clock.last, steps, used, native_ops, calls,
                        tuple(checks), last, current, goal, tuple(history), policy, limits)
