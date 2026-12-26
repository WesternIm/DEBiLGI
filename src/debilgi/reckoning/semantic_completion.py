"""Offline goal-relative completion over a *declared* finite native Table model.

Not a language parser, induction engine, world-closure oracle or delivery gate.
A closure source names a supplied scope assumption; it does not prove that the
real world has no other possibilities. Native Tree executes every formula and
Table supplies the proofs. This layer checks whether the whole ordered goal is
invariant over the accounted alternatives, retaining unresolved work.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import prod
from typing import Literal
import json

from debilgi.language import thinking
from debilgi.reckoning.heaps import Tree, WAYS
from debilgi.reckoning.quantities import Fact, GuardBlock, Quantity, Rule, Table, guard_truth

# Exact native heaps: never feed arbitrary numeric encodings, negatives or floats.
_AST_LIMIT = 256


def _value(value) -> Fraction:
    if type(value) not in (int, Fraction) or value < 0:
        raise ValueError("completion prototype uses exact nonnegative quantities")
    value = Fraction(value)
    if max(value.numerator.bit_length(), value.denominator.bit_length()) > 1024:
        raise ValueError("input quantity exceeds offline prototype bound")
    return value


def _heap(value) -> Fraction:
    value = _value(value)
    if value.denominator != 1:
        raise ValueError("native Tree uses exact integer heaps")
    return value


def _q(what: Quantity) -> tuple:
    if (type(what) is not Quantity or any(type(s) is not str or not s for s in
                                         (what.kind, what.owner, what.unit))
            or type(what.step) is not int):
        raise ValueError("exact native Quantity key required")
    return what.kind, what.owner, what.unit, what.step


def _text(value: str) -> str:
    if type(value) is not str or not value:
        raise ValueError("nonempty source/scope/port identity required")
    return value


def _digest(tag: str, value) -> str:
    body = json.dumps((tag, value), ensure_ascii=False, separators=(",", ":"))
    return sha256(body.encode()).hexdigest()


def _tree_data(tree: Tree) -> tuple[tuple, frozenset[str], int, int]:
    """Ordered, exact AST with registered native Way identities, not finite-probe equivalence."""
    nodes = 0
    ports: set[str] = set()
    operations = 0

    def visit(node):
        nonlocal nodes, operations
        nodes += 1
        if nodes > _AST_LIMIT or type(node) is not Tree:
            raise ValueError("unsupported or excessive Tree")
        if node.way is None:
            if node.left is not None or node.right is not None:
                raise ValueError("malformed leaf")
            name = _text(node.name)
            if name.isdigit():
                # Tree itself interprets a digit leaf as a literal.
                literal = int(name)
                _heap(literal)
                return "literal", str(literal)
            ports.add(name)
            return "port", name
        if node.name or node.left is None or node.right is None:
            raise ValueError("malformed binary Tree")
        index = next((i for i, way in enumerate(WAYS) if node.way is way), None)
        if index is None:
            raise ValueError("unregistered Way; opaque functions have no completion contract")
        operations += 1
        return "way", index, visit(node.left), visit(node.right)

    data = visit(tree)
    return data, frozenset(ports), nodes, operations


@dataclass(frozen=True, slots=True)
class Observation:
    what: Quantity
    value: Fraction
    source: str
    origin: str
    kind: Literal["observed", "hypothesis", "simulated", "derived"] = "observed"

    def __post_init__(self):
        _q(self.what)
        object.__setattr__(self, "value", _value(self.value))
        _text(self.source)
        _text(self.origin)
        if self.kind not in {"observed", "hypothesis", "simulated", "derived"}:
            raise ValueError("unknown observation kind")

    def data(self):
        return _q(self.what), str(self.value), self.source, self.origin, self.kind


@dataclass(frozen=True, slots=True)
class Formula:
    gives: Quantity
    tree: Tree
    ports: tuple[tuple[str, Quantity], ...]
    source: str
    guards: tuple[Quantity, ...] = ()

    def __post_init__(self):
        _q(self.gives)
        _text(self.source)
        object.__setattr__(self, "ports", tuple(tuple(pair) for pair in self.ports))
        object.__setattr__(self, "guards", tuple(dict.fromkeys(self.guards)))
        _, names, _, _ = _tree_data(self.tree)
        mapped = set()
        for name, what in self.ports:
            if _text(name).isdigit() or name in mapped:
                raise ValueError("ports must be distinct named parameters, not literals")
            mapped.add(name)
            _q(what)
        if mapped != names:
            raise ValueError("exact Tree port signature required")
        for guard in self.guards:
            _q(guard)

    @property
    def needs(self) -> tuple[Quantity, ...]:
        return tuple(dict.fromkeys((*[q for _, q in self.ports], *self.guards)))

    def data(self):
        tree, _, _, _ = _tree_data(self.tree)
        return _q(self.gives), tree, tuple((n, _q(q)) for n, q in self.ports), self.source, tuple(map(_q, self.guards))

    @property
    def rule_id(self) -> str:
        return "formula:" + _digest("native-heap-tree-v1", self.data())

    def native(self, fuel: _Fuel, unsupported: set[str]) -> Rule:
        # Exact same native Tree executes all ports in order; Table interprets
        # the declared conjunction of guards. No copied arithmetic interpreter.
        needs = self.needs
        _, _, _, operations = _tree_data(self.tree)

        def compute(*values):
            fuel.operation(operations + 1)  # one invocation plus actual AST ways upper bound
            by_key = dict(zip(needs, values, strict=True))
            # A Fraction can be a direct Table fact; it is not silently rounded
            # into the native heap algebra. Unsupported bindings yield no result.
            if any(by_key[key].denominator != 1 for _, key in self.ports):
                unsupported.add(self.rule_id)
                return None
            result = self.tree({name: int(by_key[key]) for name, key in self.ports})
            return Fraction(result) if result is not None else None

        return Rule(needs, self.gives, self.rule_id, compute, self.guards)


@dataclass(frozen=True, slots=True)
class Domain:
    """Caller-supplied scalar alternatives; model product is an explicit scope assumption."""
    what: Quantity
    values: tuple[Fraction, ...]
    closed: bool
    source: str

    def __post_init__(self):
        _q(self.what)
        _text(self.source)
        if type(self.closed) is not bool:
            raise ValueError("domain closure must be explicit")
        object.__setattr__(self, "values", tuple(dict.fromkeys(_value(v) for v in self.values)))

    def data(self):
        return _q(self.what), tuple(map(str, self.values)), self.closed, self.source


@dataclass(frozen=True, slots=True)
class Model:
    scope: str
    observations: tuple[Observation, ...] = ()
    formulas: tuple[Formula, ...] = ()
    domains: tuple[Domain, ...] = ()
    closed: bool = False
    closure_source: str = ""

    def __post_init__(self):
        _text(self.scope)
        if type(self.closed) is not bool or (self.closed and not self.closure_source):
            raise ValueError("a closed catalog requires an explicit supplied closure source")
        if type(self.closure_source) is not str:
            raise ValueError("closure source must be text")
        for field, expected in (("observations", Observation), ("formulas", Formula), ("domains", Domain)):
            seq = tuple(getattr(self, field))
            if any(type(x) is not expected for x in seq):
                raise ValueError("unsupported model record")
            object.__setattr__(self, field, seq)
        if len({d.what for d in self.domains}) != len(self.domains):
            raise ValueError("one explicit domain per Quantity; correlation not inferred")
        by_source = {}
        for obs in self.observations:
            # One evidence reference cannot be relabelled. A root may contain
            # several distinct observations; exact duplicates stay one witness.
            if obs.source in by_source and by_source[obs.source] != obs:
                raise ValueError("same source refers to conflicting/relabelled observation")
            by_source[obs.source] = obs
        if any(f.rule_id in by_source for f in self.formulas):
            raise ValueError("observation and formula source identities collide")
        if any(o.source.startswith("hypothesis:") for o in self.observations):
            raise ValueError("hypothesis namespace is reserved")

    @property
    def version(self) -> str:
        return _digest("completion-model-v1", (self.scope, self.closed, self.closure_source,
                                               tuple(o.data() for o in self.observations),
                                               tuple(f.data() for f in self.formulas),
                                               tuple(d.data() for d in self.domains)))


@dataclass(frozen=True, slots=True)
class Requirement:
    what: Quantity
    equals: Fraction | None = None

    def __post_init__(self):
        _q(self.what)
        if self.equals is not None:
            object.__setattr__(self, "equals", _value(self.equals))

    def data(self):
        return _q(self.what), None if self.equals is None else str(self.equals)


@dataclass(frozen=True, slots=True)
class Goal:
    requirements: tuple[Requirement, ...]

    def __post_init__(self):
        seq = tuple(self.requirements)
        if not seq or any(type(r) is not Requirement for r in seq):
            raise ValueError("completion requires a nonempty ordered goal")
        object.__setattr__(self, "requirements", seq)

    @property
    def version(self) -> str:
        return _digest("completion-goal-v1", tuple(r.data() for r in self.requirements))


@dataclass(frozen=True, slots=True)
class Limits:
    max_worlds: int = 256
    max_solver_calls: int = 1024
    max_operations: int = 65536
    max_nodes: int = 256
    max_rules: int = 256

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.max_worlds, self.max_solver_calls,
                                                    self.max_operations, self.max_nodes, self.max_rules)):
            raise ValueError("nonnegative integer resource limits required")


class _Exhausted(Exception):
    pass


@dataclass(slots=True)
class _Fuel:
    limits: Limits
    calls: int = 0
    operations: int = 0

    def operation(self, cost: int = 1):
        if self.operations + cost > self.limits.max_operations or not thinking.goes_on():
            raise _Exhausted
        self.operations += cost

    def solve(self, table, what):
        if self.calls >= self.limits.max_solver_calls or not thinking.goes_on():
            raise _Exhausted
        self.calls += 1
        result = table.solve(what)
        if result.exhausted:
            raise _Exhausted
        return result


Atom = Fraction | bool | None


@dataclass(frozen=True, slots=True)
class Assignment:
    what: Quantity
    value: Fraction
    source: str
    domain_source: str


@dataclass(frozen=True, slots=True)
class World:
    assumptions: tuple[Assignment, ...]
    projection: tuple[Atom, ...]
    facts: tuple[Fact, ...] = ()
    unresolved: tuple[Quantity, ...] = ()
    missing: tuple[Quantity, ...] = ()
    guard_blocks: tuple[GuardBlock, ...] = ()
    conflict: bool = False
    exhausted: bool = False
    # Quantities may be closed yet unavailable (all formula routes are known
    # undefined/false); that is not an observed numeric zero or false fact.
    unavailable: tuple[Quantity, ...] = ()
    blocking: tuple[Quantity, ...] = ()
    unsupported: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Question:
    what: Quantity
    values: tuple[Fraction, ...]
    reason: Literal["separates_projection", "missing_observation"]
    separates: int = 0
    witness_pairs: int = 0


@dataclass(frozen=True, slots=True)
class Residual:
    observations: tuple[Observation, ...]
    formulas: tuple[Formula, ...]
    domains: tuple[Domain, ...]


@dataclass(frozen=True, slots=True)
class Certificate:
    model_version: str
    goal_version: str
    scope: str
    closure_source: str
    catalog_closed: bool
    relevant: tuple[Quantity, ...]
    disabled_rules: tuple[tuple[str, Quantity, tuple[str, ...]], ...]
    domain_sources: tuple[tuple[Quantity, str, bool], ...]
    open_domains: tuple[Quantity, ...]
    expected_worlds: int
    enumerated_worlds: int
    attempted_worlds: int
    complete_enumeration: bool
    model_relative_complete: bool
    solver_calls: int
    operations: int
    observed_origins: tuple[str, ...]
    # Goal-relative exact equivalence classes, not probability weights. Only
    # fully evaluated supported projections enter this partition.
    projection_classes: tuple[tuple[tuple[Atom, ...], int], ...] = ()
    conflict_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Completion:
    status: Literal["ready", "unsatisfied", "unknown", "ambiguous", "conflict", "exhausted", "conditional"]
    projection: tuple[Atom, ...] | None
    conditional_projection: tuple[Atom, ...] | None
    settled: tuple[Atom, ...]
    certificate: Certificate
    worlds: tuple[World, ...]
    question: Question | None
    residual: Residual
    # Keep the exact original immutable model and ordered goal alongside the
    # native proof records. A source or observation isn't lost just because
    # Table returns only one representative proof or stops at first conflict.
    model: Model
    goal: Goal

    def applies_to(self, model: Model, goal: Goal) -> bool:
        """Pure version check, not authentication or a persistent truth-maintenance system."""
        return model.version == self.certificate.model_version and goal.version == self.certificate.goal_version


def _ordered(values):
    return tuple(sorted(set(values), key=_q))


def _scope(model, goal, fuel):
    given = defaultdict(list)
    rules = defaultdict(list)
    domains = {}
    for d in model.domains:
        fuel.operation()
        domains[d.what] = d
    for obs in model.observations:
        fuel.operation()
        if obs.kind == "observed":
            given[obs.what].append(obs)
    for formula in model.formulas:
        fuel.operation()
        rules[formula.gives].append(formula)

    def directly_false(guard):
        # Prune only a proved *direct* false guard, with no competing producers.
        # If its supplied closed domain disagrees, keep it relevant to expose conflict.
        observations = given.get(guard, ())
        domain = domains.get(guard)
        if rules.get(guard):
            return False
        if observations:
            return (all(guard_truth(o.value) is False for o in observations)
                    and (domain is None or not domain.closed or Fraction(0) in domain.values))
        # One possible value in an explicitly closed supplied domain also
        # accounts for falsity *within that model*, not as an observation.
        return domain is not None and domain.closed and domain.values == (Fraction(0),)

    todo = [r.what for r in reversed(goal.requirements)]
    seen = set()
    selected = []
    disabled = []
    while todo:
        fuel.operation()
        what = todo.pop()
        if what in seen:
            continue
        if len(seen) >= fuel.limits.max_nodes:
            raise _Exhausted
        seen.add(what)
        for formula in rules.get(what, ()):
            fuel.operation()
            if len(selected) + len(disabled) >= fuel.limits.max_rules:
                raise _Exhausted
            false = next((g for g in formula.guards if directly_false(g)), None)
            if false is not None:
                disabled.append((formula, false))
                todo.append(false)
            else:
                selected.append(formula)
                todo.extend(reversed(formula.needs))
    return seen, tuple(selected), tuple(disabled), given, domains


def _closed_routes(relevant, formulas, facts, disabled, unsupported, fuel):
    """Fixed point of completely accounted routes, not another evaluator.

    Native Table can return a value even with a potentially applicable missing
    alternative. Do not treat that as an invariant. Every alternative must be
    evaluated by native Table, definitely blocked by a *closed* false guard,
    or depend on a closed-unavailable input. Cycles not settled by this proof
    stay unresolved (conservative; no vacuous proof from a cycle).
    """
    by_key = defaultdict(list)
    disabled_by_key = defaultdict(list)
    for f in formulas:
        by_key[f.gives].append(f)
    for f, guard in disabled:
        disabled_by_key[f.gives].append(guard)
    closed: set[Quantity] = set()
    # Leaf values directly observed/assumed or a native literal evaluated by Table.
    # A leaf with no value is a missing observation, never closed absence.
    order = _ordered(relevant)
    while True:
        changed = False
        for q in order:
            fuel.operation()
            if q in closed:
                continue
            rules = by_key.get(q, ())
            blocked = disabled_by_key.get(q, ())
            if not rules and not blocked:
                if q in facts:
                    closed.add(q)
                    changed = True
                continue
            if any(g not in closed or g not in facts or guard_truth(facts[g].value) is not False
                   for g in blocked):
                continue
            accounted = True
            for f in rules:
                fuel.operation()
                # In a conjunction, one proved false guard suffices. A missing
                # other guard/operand cannot change this particular route.
                if any(g in closed and g in facts and guard_truth(facts[g].value) is False
                       for g in f.guards):
                    continue
                if any(k in closed and k not in facts for k in f.needs):
                    continue  # all support for this input has been accounted, no value can fire rule
                if f.rule_id in unsupported:
                    # Out-of-domain arithmetic is not a mathematical proof of
                    # undefinedness; there could be another supported operation.
                    accounted = False
                    break
                if not all(k in closed and k in facts for k in f.needs):
                    accounted = False
                    break
                if any(guard_truth(facts[g].value) is not True for g in f.guards):
                    # Invalid guard values are unknown, not false or complete.
                    accounted = False
                    break
            if accounted:
                closed.add(q)
                changed = True
        if not changed:
            return closed


def _blocking_frontier(goal, formulas, facts, closed, fuel):
    """Only unresolved live obligations, not every missing leaf in the Table."""
    by_key = defaultdict(list)
    for f in formulas:
        by_key[f.gives].append(f)
    todo = [r.what for r in goal.requirements if r.what not in closed]
    seen = set()
    missing = set()
    while todo:
        fuel.operation()
        q = todo.pop()
        if q in seen or q in closed:
            continue
        seen.add(q)
        routes = by_key.get(q, ())
        if not routes:
            if q not in facts:
                missing.add(q)
            continue
        for f in routes:
            fuel.operation()
            if any(g in closed and g in facts and guard_truth(facts[g].value) is False for g in f.guards):
                continue
            if any(n in closed and n not in facts for n in f.needs):
                continue
            for g in f.guards:
                if g in closed and g in facts and guard_truth(facts[g].value) is None:
                    missing.add(g)  # invalid guard must be clarified, not called false
            todo.extend(n for n in f.needs if n not in closed)
    return _ordered(missing)


def _evaluate_world(model, goal, relevant, formulas, disabled, given, assignments, fuel):
    table = Table()
    facts: dict[Quantity, Fact] = {}
    missing = set()
    guard_blocks = set()
    conflict = False
    exhausted = False
    projection: tuple[Atom, ...] = (None,) * len(goal.requirements)
    closed = set()
    blocking = ()
    unsupported: set[str] = set()
    try:
        for q in _ordered(relevant):
            for obs in dict.fromkeys(given.get(q, ())):
                fuel.operation()
                table.tell(q, obs.value, obs.source)
        for row in assignments:
            fuel.operation()
            table.tell(row.what, row.value, row.source)
        # Static disabled formulas remain exact records, but cannot fire in
        # this model. Their direct false guard is a separate native fact.
        for f in formulas:
            fuel.operation()
            rule = f.native(fuel, unsupported)
            if not rule.needs:
                # Native Table prohibits zero-needs offers. A provided literal
                # Tree is evaluated natively and named as a formula, not an observation.
                value = rule.compute()
                if value is not None:
                    table.tell(rule.gives, value, rule.how)
            else:
                table.offer(rule)
        # Solve every required distinct port; repeated goal predicates reuse
        # its actual native proof inside this invocation, never across requests.
        # Also inspect the direct false witnesses of disabled branches, which
        # are no longer reachable from the pruned native Table.
        targets = tuple(dict.fromkeys((*[r.what for r in goal.requirements], *[g for _, g in disabled])))
        for target in targets:
            result = fuel.solve(table, target)
            missing.update(result.missing)
            guard_blocks.update(result.guard_blocks)
            for q, fact in result.facts.items():
                if q in facts and facts[q].value != fact.value:
                    conflict = True
                facts.setdefault(q, fact)
            if result.conflict or conflict:
                conflict = True
                break
        if not conflict:
            closed = _closed_routes(relevant, formulas, facts, disabled, unsupported, fuel)
            projection = tuple((facts[r.what].value if r.equals is None else facts[r.what].value == r.equals)
                               if r.what in closed and r.what in facts else None for r in goal.requirements)
            blocking = _blocking_frontier(goal, formulas, facts, closed, fuel)
    except _Exhausted:
        exhausted = True
    return World(assignments, projection, tuple(facts.values()), _ordered(relevant - closed),
                 _ordered(missing), tuple(sorted(guard_blocks, key=lambda b: (_q(b.gives), b.how,
                                                                             _q(b.guard), b.status))),
                 conflict, exhausted, _ordered(closed - set(facts)), blocking, tuple(sorted(unsupported)))


def _question(worlds, open_or_missing, fuel):
    """One witness-based separating observation, not an acquired policy or probability."""
    complete_worlds = [w for w in worlds if not (w.conflict or w.exhausted) and all(v is not None for v in w.projection)]
    best = None
    # Count pairs of different *goal projections* separated by observing q.
    # Bound pair work by shared fuel, and don't claim optimality if cut off.
    keys = _ordered(a.what for w in complete_worlds for a in w.assumptions)
    rows = [(dict((a.what, a.value) for a in w.assumptions), w.projection) for w in complete_worlds]
    for q in keys:
        separated = total = 0
        values = set()
        try:
            for i, (a, ap) in enumerate(rows):
                values.add(a[q])
                for j in range(i):
                    b, bp = rows[j]
                    fuel.operation()
                    if ap != bp:
                        total += 1
                        separated += a[q] != b[q]
        except _Exhausted:
            break
        if separated and (best is None or separated > best.separates):
            best = Question(q, tuple(sorted(values)), "separates_projection", separated, total)
    if best is not None:
        return best
    return next((Question(q, (), "missing_observation") for q in _ordered(open_or_missing)), None)


def complete(model: Model, goal: Goal, limits: Limits = Limits()) -> Completion:
    """Check goal-relative completion within the supplied finite model.

    Under exhaustion, no vacuous or prefix-agreement certificate is issued.
    A model closure assertion is an explicit prerequisite, not self-proving.
    """
    if type(model) is not Model or type(goal) is not Goal or type(limits) is not Limits:
        raise ValueError("exact completion model, goal and limits types required")
    fuel = _Fuel(limits)
    worlds = []
    relevant: set[Quantity] = set()
    formulas = disabled = ()
    given = {}
    domains = {}
    selected_domains = []
    open_domains = []
    expected = 0
    exhausted = False
    conflicts = []
    missing = set()
    # Existing thinking clock is shared across all native calls. In offline
    # invocation without one, use its normal scope; never reset per world.
    with thinking.of_a_turn():
        try:
            relevant, formulas, disabled, given, domains = _scope(model, goal, fuel)
            for q in _ordered(relevant):
                fuel.operation()
                observed = {o.value for o in given.get(q, ())}
                if len(observed) > 1:
                    conflicts.append("contradictory observations:" + repr(_q(q)))
                domain = domains.get(q)
                if domain is None:
                    continue
                if observed:
                    if domain.closed and not observed <= set(domain.values):
                        conflicts.append("observed value violates closed domain:" + repr(_q(q)))
                    # Actual observations restrict the supplied potential alternatives;
                    # they are not re-labelled as independent hypothetical evidence.
                    continue
                if not domain.closed:
                    open_domains.append(q)
                if not domain.values:
                    if domain.closed:
                        conflicts.append("empty closed domain:" + repr(_q(q)))
                    else:
                        missing.add(q)
                else:
                    selected_domains.append(domain)
            expected = prod(len(d.values) for d in selected_domains) if not conflicts else 0
            if not conflicts:
                for values in product(*(d.values for d in selected_domains)):
                    if len(worlds) >= limits.max_worlds or not thinking.goes_on():
                        exhausted = True
                        break
                    assignments = tuple(Assignment(d.what, v, "hypothesis:" + _digest("domain-assumption-v1",
                                                                                       (d.data(), str(v))), d.source)
                                        for d, v in zip(selected_domains, values, strict=True))
                    world = _evaluate_world(model, goal, relevant, formulas, disabled, given, assignments, fuel)
                    worlds.append(world)
                    missing.update(world.missing)
                    if world.exhausted:
                        exhausted = True
                        break
                    if world.conflict:
                        # Do not silently discard an inconsistent native proof as a
                        # 'bad hypothesis' without a provided independent constraint system.
                        conflicts.append("native Table reports conflicting reachable proofs")
                        break
        except _Exhausted:
            exhausted = True
        enumerated_count = sum(not (w.exhausted or w.conflict) for w in worlds)
        enumerated = not exhausted and not conflicts and expected > 0 and enumerated_count == expected
        model_closed = enumerated and model.closed and not open_domains
        model_complete = model_closed and all(all(x is not None for x in w.projection) for w in worlds)
        stable = tuple((worlds[0].projection[i] if enumerated and worlds[0].projection[i] is not None
                        and all(w.projection[i] == worlds[0].projection[i] for w in worlds) else None)
                       for i in range(len(goal.requirements)))
        all_stable = all(x is not None for x in stable)
        projection = conditional = None
        if conflicts:
            status = "conflict"
        elif exhausted:
            status = "exhausted"
        elif all_stable and model_closed:
            projection = stable
            status = "unsatisfied" if any(r.equals is not None and x is False
                                          for r, x in zip(goal.requirements, projection, strict=True)) else "ready"
        elif all_stable:
            status, conditional = "conditional", stable
        elif len({w.projection for w in worlds if all(v is not None for v in w.projection)}) > 1:
            status = "ambiguous"
        else:
            status = "unknown"
        # The missing frontier is relevant only where an unresolved route can
        # affect the answer. Don't offer a question for a closed result.
        blocking = set().union(*(set(w.blocking) for w in worlds)) if worlds else set()
        # Incomplete support with no supplied open alternatives is a request
        # for the missing live leaf, not for any irrelevant native missing key.
        if status == "conditional":
            # A finite open sample may agree without proving agreement beyond
            # that sample. An actual observation of a relevant open quantity
            # can fix it; it does not establish global catalog closure.
            blocking.update(open_domains)
        question = (_question(worlds, blocking & relevant, fuel)
                    if status in {"unknown", "ambiguous", "conditional", "exhausted"} else None)
    enabled_ids = {f.rule_id for f in formulas}
    # Preserve raw non-observed records even when they discuss relevant keys;
    # preserving them is not admitting them as observations.
    residual = Residual(tuple(o for o in model.observations if o.what not in relevant or o.kind != "observed"),
                        tuple(f for f in model.formulas if f.rule_id not in enabled_ids),
                        tuple(d for d in model.domains if d.what not in relevant))
    active_sources = {fact.source for w in worlds for fact in w.facts}
    classes = Counter(w.projection for w in worlds if not (w.conflict or w.exhausted)
                      and all(v is not None for v in w.projection))
    certificate = Certificate(model.version, goal.version, model.scope, model.closure_source, model.closed,
                              _ordered(relevant), tuple((f.rule_id, g, tuple(dict.fromkeys(
                                  [o.source for o in given[g]] or ["domain:" + domains[g].source])))
                                                        for f, g in disabled),
                              tuple((d.what, d.source, d.closed) for d in model.domains if d.what in relevant),
                              _ordered(open_domains), expected, enumerated_count, len(worlds), enumerated, model_complete,
                              fuel.calls, fuel.operations,
                              tuple(dict.fromkeys(o.origin for o in model.observations if o.kind == "observed"
                                                  and o.source in active_sources)), tuple(classes.items()), tuple(conflicts))
    return Completion(status, projection, conditional, stable if model_closed else (None,) * len(stable),
                      certificate, tuple(worlds), question, residual, model, goal)
