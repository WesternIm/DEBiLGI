"""Offline exact model/goal completion. All model semantics are supplied fixtures."""
from dataclasses import replace
from fractions import Fraction

import pytest

from debilgi.language import thinking
from debilgi.reckoning.heaps import Tree, Way, WAYS
from debilgi.reckoning.quantities import Quantity, Table
from debilgi.reckoning.semantic_completion import (
    Completion, Domain, Formula, Goal, Limits, Model, Observation, Requirement, complete,
)


def q(name, step=0):
    return Quantity("opaque-kind", name, "opaque-unit", step)


def observed(key, value, source=None, origin=None, kind="observed"):
    return Observation(key, value, source or "event:" + key.owner, origin or "root:" + key.owner, kind)


def binary(out, a, b, way=0, source="rule", guards=()):
    return Formula(out, Tree(way=WAYS[way], left=Tree("p"), right=Tree("q")),
                   (("p", a), ("q", b)), source, guards)


def identity(out, a, source="copy", guards=()):
    return Formula(out, Tree("x"), (("x", a),), source, guards)


def model(*, observations=(), formulas=(), domains=(), closed=True):
    return Model("supplied finite experiment", observations, formulas, domains, closed,
                 "declared candidate catalog" if closed else "")


def goal(*items):
    return Goal(tuple(it if isinstance(it, Requirement) else Requirement(it) for it in items))


def test_actual_native_tree_table_proof_order_and_residual(monkeypatch):
    a, b, c, answer, residual = map(q, ("a", "b", "c", "answer", "later"))
    f = binary(c, a, b, 1, "ordered subtract")
    g = binary(answer, c, b, 2, "ordered multiply")
    raw = observed(residual, 9, kind="simulated")
    m = model(observations=(observed(a, 7), observed(b, 3), raw), formulas=(f, g),
              domains=(Domain(residual, tuple(range(100)), False, "open later"),))
    calls = []
    old = Table.solve
    def solve(self, target):
        calls.append(target)
        return old(self, target)
    monkeypatch.setattr(Table, "solve", solve)
    result = complete(m, goal(answer, Requirement(c, 4), answer), Limits(max_worlds=1))
    assert result.status == "ready" and result.projection == (Fraction(12), True, Fraction(12))
    assert result.certificate.expected_worlds == result.certificate.enumerated_worlds == 1
    assert result.certificate.model_relative_complete
    assert calls == [answer, c]  # repeated goal slot reuses its local proof
    assert result.residual.observations == (raw,)
    assert result.residual.domains == m.domains
    native = {f.what: f for f in result.worlds[0].facts}
    assert native[answer].grounds == (c, b) and native[c].grounds == (a, b)
    assert native[c].source == f.rule_id and native[a].source == "event:a"
    assert result.certificate.observed_origins == ("root:a", "root:b")
    assert result.model is m and result.goal.requirements[0].what == answer


def test_invariant_projection_vs_value_and_false_distinct_from_absence():
    x, y = q("x"), q("y")
    m = model(formulas=(identity(y, x),), domains=(Domain(x, (1, 2, 2, 3), True, "finite support"),))
    value = complete(m, goal(y))
    assert value.status == "ambiguous" and value.projection is None
    assert value.question.what == x and value.question.separates == 3
    false = complete(m, goal(Requirement(y, 7)))
    assert false.status == "unsatisfied" and false.projection == (False,)
    assert false.certificate.expected_worlds == 3 and false.certificate.model_relative_complete
    mixed = complete(m, goal(Requirement(y, 2)))
    assert mixed.status == "ambiguous" and mixed.question.separates == 2
    absent = complete(model(), goal(Requirement(y, 0)))
    assert absent.status == "unknown" and absent.projection is None
    assert absent.question.what == y and not absent.certificate.model_relative_complete


def test_invariant_alias_formula_generalizes_on_declared_domains():
    x, y, z = map(q, "xyz")
    f = binary(y, x, x, 1, "same exact repeated quantity")
    m = model(formulas=(f,), domains=(Domain(x, (1, 7, 12), True, "all x"),
                                     Domain(z, (0, 1, 2), False, "unrelated open")))
    r = complete(m, goal(y, Requirement(y, 0)))
    assert r.status == "ready" and r.projection == (Fraction(0), True)
    assert len(r.worlds) == 3 and r.certificate.open_domains == ()
    assert r.certificate.observed_origins == ()  # domain assumptions aren't observations
    assert all(w.assumptions[0].domain_source == "all x" for w in r.worlds)
    assert r.residual.domains == (m.domains[1],)


@pytest.mark.parametrize("closed_catalog,closed_domain", [(False, True), (True, False), (False, False)])
def test_agreement_open_scope_is_only_conditional(closed_catalog, closed_domain):
    x, y = q("x"), q("out")
    m = model(formulas=(binary(y, x, x, 1),), domains=(Domain(x, (1, 3), closed_domain, "sample"),),
              closed=closed_catalog)
    r = complete(m, goal(y))
    assert r.status == "conditional" and r.conditional_projection == (Fraction(0),)
    assert r.projection is None and r.certificate.complete_enumeration
    assert not r.certificate.model_relative_complete


@pytest.mark.parametrize("limits", [Limits(max_worlds=0), Limits(max_worlds=2), Limits(max_solver_calls=1),
                                    Limits(max_operations=2), Limits(max_nodes=1), Limits(max_rules=0)])
def test_prefix_agreement_or_budget_exhaustion_never_ready(limits):
    x, y = q("x"), q("y")
    m = model(formulas=(binary(y, x, x, 1),), domains=(Domain(x, (1, 2, 3), True, "all"),))
    r = complete(m, goal(y), limits)
    assert r.status == "exhausted" and r.projection is None and r.conditional_projection is None
    assert not r.certificate.complete_enumeration and not r.certificate.model_relative_complete
    assert r.certificate.solver_calls <= limits.max_solver_calls
    assert r.certificate.operations <= limits.max_operations


def test_native_table_answer_with_unfinished_alternative_is_not_completion():
    x, y, other = map(q, "xyz")
    m = model(observations=(observed(y, 3), observed(other, 9)), formulas=(identity(y, x),))
    r = complete(m, goal(y, other))
    assert r.status == "unknown" and r.projection is None
    assert r.settled == (None, Fraction(9))
    assert r.question.what == x and r.worlds[0].blocking == (x,)
    assert any(f.what == y and f.value == 3 for f in r.worlds[0].facts)
    assert not r.certificate.model_relative_complete


@pytest.mark.parametrize("domain_guard", [False, True])
def test_false_guard_prunes_unneeded_open_block_and_retains_raw_sources(domain_guard):
    x, y, guard, other_guard = map(q, ("x", "y", "g", "other-g"))
    f = identity(y, x, guards=(other_guard, guard))
    facts = (observed(y, 17),) if domain_guard else (observed(y, 17), observed(guard, 0))
    domains = (Domain(x, tuple(range(100)), False, "open x"),)
    if domain_guard:
        domains += (Domain(guard, (0,), True, "known scope guard"),)
    m = model(observations=facts, formulas=(f,), domains=domains)
    r = complete(m, goal(y), Limits(max_worlds=1))
    assert r.status == "ready" and r.projection == (Fraction(17),)
    assert r.certificate.expected_worlds == 1 and r.certificate.relevant == (guard, y)
    assert r.certificate.disabled_rules[0][:2] == (f.rule_id, guard)
    assert r.residual.formulas == (f,) and r.residual.domains == (domains[0],)


@pytest.mark.parametrize("guard_value", [None, 2])
def test_missing_or_invalid_guard_is_not_false(guard_value):
    x, y, g = map(q, "xyg")
    facts = (observed(x, 2), observed(y, 4))
    if guard_value is not None:
        facts += (observed(g, guard_value),)
    r = complete(model(observations=facts, formulas=(identity(y, x, guards=(g,)),)), goal(y))
    assert r.status == "unknown" and r.projection is None
    assert r.question.what == g and not r.certificate.disabled_rules
    assert any(b.guard == g and b.status in {"missing", "unknown"} for b in r.worlds[0].guard_blocks)


def test_relevant_observed_conflict_never_discarded_unrelated_is_residual():
    x, y = q("x"), q("y")
    one, two = observed(x, 1, "e1", "root"), observed(x, 2, "e2", "root")
    m = model(observations=(one, two, observed(y, 5)))
    r = complete(m, goal(x))
    assert r.status == "conflict" and r.projection is None and r.model.observations[:2] == (one, two)
    assert not r.certificate.complete_enumeration and r.certificate.conflict_reasons
    other = complete(m, goal(y))
    assert other.status == "ready" and other.residual.observations == (one, two)


def test_native_derived_conflict_not_pruned_as_infeasible_hypothesis():
    x, y = q("x"), q("y")
    m = model(observations=(observed(y, 1),), formulas=(identity(y, x),),
              domains=(Domain(x, (1, 2), True, "possible x"),))
    r = complete(m, goal(y))
    assert r.status == "conflict" and r.projection is None
    assert r.certificate.expected_worlds == 2 and r.certificate.enumerated_worlds == 1
    assert r.certificate.attempted_worlds == 2 and r.worlds[-1].conflict


def test_new_observation_restricts_alternatives_and_invalidates_old_receipt():
    x, y = q("x"), q("y")
    d = Domain(x, (1, 2), True, "all x")
    m = model(formulas=(identity(y, x),), domains=(d,))
    g = goal(y)
    first = complete(m, g)
    new = replace(m, observations=(observed(x, 2, "new", "fresh"),))
    assert not first.applies_to(new, g) and first.applies_to(m, g)
    assert not first.applies_to(m, goal(Requirement(y, 2)))
    after = complete(new, g)
    assert after.status == "ready" and after.projection == (Fraction(2),)
    assert after.worlds[0].assumptions == () and after.certificate.observed_origins == ("fresh",)
    out_of_domain = complete(replace(m, observations=(observed(x, 3),)), g)
    assert out_of_domain.status == "conflict"
    assert m.observations == () and len(first.worlds) == 2


def test_empty_domain_and_cycle_and_nonobserved_not_vacuous():
    x, y = q("x"), q("y")
    assert complete(model(domains=(Domain(x, (), True, "empty"),)), goal(x)).status == "conflict"
    assert complete(model(domains=(Domain(x, (), False, "unknown"),)), goal(x)).status == "unknown"
    ungrounded = model(observations=(observed(x, 5, kind="simulated"), observed(y, 5, kind="derived")),
                       formulas=(identity(x, y), identity(y, x)))
    r = complete(ungrounded, goal(x))
    assert r.status == "unknown" and r.residual.observations == ungrounded.observations
    assert not r.certificate.observed_origins and not r.worlds[0].facts
    with pytest.raises(ValueError): Goal(())


def test_exact_rational_observation_but_out_of_heap_formula_is_unsupported():
    x, y, z = map(q, "xyz")
    f = identity(y, x)
    m = model(observations=(observed(x, Fraction(1, 2)), observed(y, 2)), formulas=(f,))
    direct = complete(m, goal(x))
    assert direct.status == "ready" and direct.projection == (Fraction(1, 2),)
    r = complete(m, goal(y))
    assert r.status == "unknown" and r.worlds[0].unsupported == (f.rule_id,)
    assert y not in r.worlds[0].unavailable
    # Native integer division can be *mathematically undefined*, a different result.
    div = binary(z, x, y, 3)
    m = model(observations=(observed(x, 3), observed(y, 2)), formulas=(div,))
    r = complete(m, goal(z))
    assert r.status == "unknown" and r.worlds[0].unavailable == (z,)
    assert not r.worlds[0].unsupported and r.question is None


def test_source_reference_cannot_be_relabelled_and_no_finite_probe_equivalence():
    x, y = q("x"), q("y")
    with pytest.raises(ValueError):
        model(observations=(observed(x, 1, "source", "root"), observed(y, 1, "source", "root")))
    with pytest.raises(ValueError):
        Formula(y, Tree(way=Way(lambda a, b: a+b, "more"), left=Tree("x"), right=Tree("x")),
                (("x", x),), "opaque")
    a = observed(x, 2, "a", "same acquisition")
    b = observed(x, 2, "b", "same acquisition")
    m = model(observations=(a, a, b), formulas=(identity(y, x),))
    r = complete(m, goal(y))
    assert r.status == "ready" and r.certificate.observed_origins == ("same acquisition",)
    assert r.model.observations == (a, a, b)


def test_shared_native_thinking_budget_not_reset(monkeypatch):
    x = q("x")
    m = model(observations=(observed(x, 1),))
    with thinking.of_a_turn(0):
        r = complete(m, goal(x))
        assert r.status == "exhausted" and r.certificate.solver_calls == 0


def test_exact_native_acquired_tree_can_be_used_but_its_model_scope_is_supplied():
    from debilgi.reckoning.heaps import find

    # Native acquisition from distinct observations, not the requested test
    # answer. Separate held examples check it; this is not proof of all domains.
    discovery = [({"p": 9, "q": 2}, 7), ({"p": 5, "q": 4}, 1), ({"p": 8, "q": 3}, 5)]
    learned = find(discovery, 2)
    assert learned is not None
    verification = [({"p": 17, "q": 6}, 11), ({"p": 19, "q": 7}, 12)]
    assert all(learned(inputs) == out for inputs, out in verification)
    a, b, c = map(q, "abc")
    formula = Formula(c, learned, (("p", a), ("q", b)), "native find; independently checked in fixture")
    m = model(observations=(observed(a, 25), observed(b, 11)), formulas=(formula,))
    r = complete(m, goal(c, Requirement(c, 14)))
    assert r.status == "ready" and r.projection == (Fraction(14), True)
    assert r.certificate.projection_classes == (((Fraction(14), True), 1),)
    # A checked acquired Tree is not independent evidence of catalog closure.
    conditional = complete(replace(m, closed=False, closure_source=""), goal(c))
    assert conditional.status == "conditional" and conditional.projection is None
