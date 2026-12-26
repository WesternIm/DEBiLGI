"""Explicit, conjunctive proof prerequisites through the native reckoning routes."""

from fractions import Fraction

import pytest

from debilgi import config
from debilgi.language import thinking
from debilgi.reckoning import on_table, providers
from debilgi.reckoning.quantities import GuardBlock, Quantity, Rule, Table
from debilgi.reckoning.relations import Kind, Lesson, Relation, relation

F = Fraction
ABSENT = object()
A, B = (Quantity(k, "item", "см") for k in ("a", "b"))
G, H = (Quantity(k, "item", "") for k in ("g", "h"))


def learned(guard=("g", "h"), source="grid"):
    link = relation(("a", "b"), [(F(n), F(n * 3)) for n in (2, 5, 7)], guard, source)
    assert link is not None
    return link


def lesson_with(link):
    return Lesson(
        kinds={
            "a": Kind("см", "numbers", "", "шаг"),
            "b": Kind("см", "numbers", "", "размах"),
            "g": Kind("", "numbers", "trait", "условие"),
            "h": Kind("", "numbers", "trait", "признак"),
        },
        relations=[link],
    )


def table_for(rule, given, number, guards):
    table = Table()
    table.offer(rule)
    table.tell(given, F(number), "input")
    for quantity, value in guards:
        if value is not ABSENT:
            table.tell(quantity, value, "guard observation")
    return table


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("order", [(G, H), (H, G)])
@pytest.mark.parametrize(
    ("values", "status"),
    [
        ((F(1), F(1)), (None, None)),
        ((True, 1), (None, None)),
        ((F(0), F(1)), ("false", None)),
        ((F(1), F(0)), (None, "false")),
        ((False, False), ("false", "false")),
        ((F(-1), F(1)), ("unknown", None)),
        ((F(1), F(2)), (None, "unknown")),
        ((F(1, 2), F(1)), ("unknown", None)),
        ((F(1), 1.0), (None, "unknown")),
        (("1", F(1)), ("unknown", None)),
        ((None, F(1)), ("unknown", None)),
        ((ABSENT, F(1)), ("missing", None)),
        ((F(1), ABSENT), (None, "missing")),
        ((F(0), ABSENT), ("false", "missing")),
    ],
)
def test_every_conjunct_has_its_own_evidence(reverse, order, values, status):
    given, goal = (B, A) if reverse else (A, B)
    number, expected = (12, 4) if reverse else (4, 12)
    rule = next(r for r in learned().rules((A, B), order) if r.gives == goal)
    t = table_for(rule, given, number, zip((G, H), values, strict=True))
    result = t.solve(goal)
    assert not result.conflict and not result.exhausted
    assert {(b.guard, b.status) for b in result.guard_blocks} == {
        (key, state) for key, state in zip((G, H), status, strict=True) if state
    }
    assert rule.guards == order
    assert rule.needs == (given, *order)
    if any(status):
        assert result.answer is None
        assert goal not in result.facts
    else:
        assert result.answer.value == expected
        assert result.answer.grounds == (given, *order)


@pytest.mark.parametrize("guard", [F(0), F(-1), F(2), F(1, 2), None, 1.0, "1"])
def test_compute_helper_itself_does_not_run_with_bad_guard(guard):
    def unexpected(*args):
        pytest.fail(f"arithmetic ran with an invalid guard: {args}")

    link = Relation(("a", "b"), ("g", "h"), "spy", (unexpected, unexpected))
    for r in link.rules((A, B), (G, H)):
        assert r.compute(F(4), guard, F(1)) is None
        assert r.compute(F(4), F(1), guard) is None
        # Missing or extra argument is not a completed proof either.
        assert r.compute(F(4), F(1)) is None
        assert r.compute(F(4), F(1), F(1), F(1)) is None


def test_explicit_unguarded_algebra_helper_and_nonbinary_number_are_unchanged():
    link = learned("g")
    rule = next(r for r in link.rules((A, B)) if r.gives == B)
    t = table_for(rule, A, 4, ())
    assert not rule.guards
    assert t.solve(B).answer.value == 12

    # A normal Rule can still use -1/2 without treating it as a guard.
    t = Table()
    t.offer(Rule((A,), B, "numeric", lambda n: n * 2))
    t.tell(A, F(-1, 2), "numeric evidence")
    assert t.solve(B).answer.value == -1


def test_optional_metadata_is_enforced_by_table_even_for_other_producers():
    t = Table()
    t.tell(A, F(4), "given")
    t.tell(G, F(2), "not binary")
    t.offer(Rule((A, G), B, "declared guard", lambda *_: pytest.fail("guard ignored"), (G,)))
    result = t.solve(B)
    assert not result.answer
    assert result.guard_blocks == (GuardBlock(B, "declared guard", G, "unknown"),)

    invalid = Table()
    invalid.offer(Rule((A,), B, "malformed", lambda n: n, guards=(G,)))
    with pytest.raises(ValueError, match="guard must be a prerequisite"):
        invalid.solve(B)


@pytest.mark.parametrize("vals", [(F(1), F(0)), (F(0), F(1))])
def test_conflicting_guard_never_gives_answer_in_either_order(vals):
    r = next(r for r in learned().rules((A, B), (G, H)) if r.gives == B)
    t = table_for(r, A, 4, [(H, F(1)), (G, vals[0]), (G, vals[1])])
    result = t.solve(B)
    assert result.conflict
    assert not result.exhausted
    assert result.answer is None


@pytest.mark.parametrize("value", [F(1), F(0)])
def test_duplicate_guard_key_and_duplicate_facts_are_idempotent(value):
    link = learned(("g", "h", "g"))
    assert link.guard_kinds == ("g", "h")
    r = next(r for r in link.rules((A, B), (G, G, H)) if r.gives == B)
    assert r.needs == (A, G, H)
    t = table_for(r, A, 4, [(G, value), (H, F(1)), (G, value)])
    result = t.solve(B)
    assert not result.conflict
    if value:
        assert result.answer.value == 12
        assert result.answer.grounds == (A, G, H)
    else:
        assert result.answer is None
        assert result.guard_blocks == (GuardBlock(B, "grid", G, "false"),)


def test_guard_requires_independent_proof_not_a_cycle():
    r = next(r for r in learned().rules((A, B), (G, H)) if r.gives == B)
    t = table_for(r, A, 4, [(G, F(1))])
    t.offer(Rule((B,), H, "circular condition", lambda _: F(1)))
    result = t.solve(B)
    assert result.answer is None
    assert result.guard_blocks == (GuardBlock(B, "grid", H, "unknown"),)

    witness = Quantity("witness", "item", "")
    t.offer(Rule((witness,), H, "independent condition", lambda n: n))
    t.tell(witness, F(1), "another observation")
    result = t.solve(B)
    assert result.answer.value == 12
    assert result.answer.grounds == (A, G, H)
    assert result.facts[H].grounds == (witness,)


def test_blocked_alternative_is_not_global_false():
    t = Table()
    r = next(r for r in learned().rules((A, B), (G, H)) if r.gives == B)
    t.offer(r)
    t.offer(Rule((A,), B, "independent route", lambda n: n * 3))
    t.tell(A, F(4), "given")
    t.tell(G, F(0), "observed false")
    t.tell(H, F(1), "observed true")
    result = t.solve(B)
    assert result.answer.value == 12
    assert result.answer.source == "independent route"
    assert result.answer.grounds == (A,)
    assert result.guard_blocks == (GuardBlock(B, "grid", G, "false"),)
    assert not result.conflict


def test_exhaustion_is_distinct_from_missing_false_unknown_and_conflict():
    r = next(r for r in learned().rules((A, B), (G, H)) if r.gives == B)
    t = table_for(r, A, 4, [(G, F(1)), (H, F(1))])
    with thinking.of_a_turn(-1) as turn:
        result = t.solve(B)
        assert turn.stopped
    assert result.exhausted
    assert not result.conflict
    assert not result.answer
    assert not result.guard_blocks
    assert t.solve(B).answer.value == 12


def test_lesson_bind_and_related_keep_all_declared_guards():
    known = lesson_with(learned(("g", "h", "g")))
    assert known.guard_kinds(known.relations[0]) == ("g", "h")
    assert on_table._related("b", known) == {"a", "b", "g", "h"}
    t = Table()
    known.bind(t, "item", {}, {})
    t.tell(A, F(4), "given")
    t.tell(G, F(1), "first")
    assert not t.solve(B).answer
    assert GuardBlock(B, "grid", H, "missing") in t.solve(B).guard_blocks
    t.tell(H, F(1), "second")
    assert t.solve(B).answer.grounds == (A, G, H)


@pytest.mark.parametrize("guard", ["g", ("g", "h")])
def test_live_provider_binds_declarations(monkeypatch, guard):
    known = lesson_with(learned(guard))
    monkeypatch.setattr(on_table, "lesson", lambda: known)
    t = Table()
    t.provide(providers.plane)
    t.tell(A, F(4), "given")
    t.tell(G, F(1), "first")
    r = t.solve(B)
    if isinstance(guard, tuple):
        assert r.answer is None
        assert GuardBlock(B, "grid", H, "missing") in r.guard_blocks
        t.tell(H, F(1), "second")
    r = t.solve(B)
    assert r.answer.value == 12
    assert r.answer.grounds == ((A, G, H) if isinstance(guard, tuple) else (A, G))


@pytest.mark.parametrize("guard", [("g", "undeclared"), ("g", ""), "undeclared"])
def test_invalid_declaration_never_silently_drops_a_guard(monkeypatch, guard):
    known = lesson_with(learned(guard))
    with pytest.raises(ValueError, match="declared kinds"):
        known.bind(Table(), "item", {}, {})
    with pytest.raises(ValueError, match="declared kinds"):
        on_table._related("a", known)
    monkeypatch.setattr(on_table, "lesson", lambda: known)
    with pytest.raises(ValueError, match="declared kinds"):
        tuple(providers.plane(B))


def test_real_story_path_still_requires_square_and_keeps_correct_answer(monkeypatch):
    for flag in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    assert "250 см³" in on_table.answered(
        "Основание коробки квадратное. Периметр основания 20 см. Высота 10 см. Какой объём?"
    )
    assert "не знаю" in on_table.answered("Периметр основания 20 см. Высота 10 см. Какой объём?")


@pytest.mark.parametrize("floating_first", [False, True])
@pytest.mark.parametrize("value", [0, 1])
def test_equivalent_invalid_numeric_value_cannot_hide_independent_typed_guard(
    floating_first, value
):
    r = next(r for r in learned().rules((A, B), (G, H)) if r.gives == B)
    typed = (G, F(value))
    invalid = (G, float(value))
    facts = [invalid, typed] if floating_first else [typed, invalid]
    t = table_for(r, A, 4, [(H, F(1)), *facts])
    result = t.solve(B)
    assert not result.conflict
    assert type(result.facts[G].value) is F
    if value:
        assert result.answer.value == 12
        assert not result.guard_blocks
    else:
        assert result.answer is None
        assert result.guard_blocks == (GuardBlock(B, "grid", G, "false"),)


def test_later_derived_typed_guard_wakes_previously_blocked_offer_once():
    calls = []

    def forward(x):
        calls.append(x)
        return x * 3

    link = Relation(("a", "b"), ("g", "h"), "grid", (lambda n: n / 3, forward))
    r = next(r for r in link.rules((A, B), (G, H)) if r.gives == B)
    t = table_for(r, A, 4, [(G, 1.0), (H, F(1))])
    witness = Quantity("typed witness", "item", "")
    t.offer(Rule((witness,), G, "typed proof", lambda n: n))
    t.tell(witness, F(1), "independent observation")
    result = t.solve(B)
    assert result.answer.value == 12
    assert result.facts[G].grounds == (witness,)
    assert calls == [F(4)]


@pytest.mark.parametrize("value", [F(0), F(-1), F(2), F(1, 2), F(1)])
def test_actual_plane_provider_needs_binary_square_evidence(monkeypatch, value):
    for flag in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    t = Table()
    t.provide(providers.plane)
    side = Quantity("side", "box", "см")
    square = Quantity("square", "box", "")
    area = Quantity("area", "box", "см²")
    t.tell(side, F(7), "measured length")
    t.tell(square, value, "observed property")
    result = t.solve(area)
    if value == F(1):
        assert result.answer.value == 49
        assert result.answer.grounds == (side, square)
    else:
        assert result.answer is None
        assert (
            GuardBlock(area, "grid", square, "false" if value == 0 else "unknown")
            in result.guard_blocks
        )


@pytest.mark.parametrize("second", [F(0), F(2), ABSENT, F(1)])
def test_on_table_solver_preserves_multi_guard_proof(monkeypatch, second):
    for flag in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    known = lesson_with(learned())
    readings = [
        on_table.Reading("given", "a", "item", F(4), "см"),
        on_table.Reading("first", "g", "item", F(1)),
    ]
    if second is not ABSENT:
        readings.append(on_table.Reading("second", "h", "item", second))
    answer = on_table._solve(
        readings,
        ("b", "размах", [("item", False)], "см", False),
        known,
        "Какой размах?",
        (),
    )
    if second == F(1):
        assert "= 12 см." in answer
    else:
        assert "не знаю" in answer


def test_exhausted_during_last_failed_computation_is_not_unknown(monkeypatch):
    running = True

    def compute(_):
        nonlocal running
        running = False
        return None

    monkeypatch.setattr(thinking, "goes_on", lambda: running)
    t = Table()
    t.tell(A, F(4), "given")
    t.offer(Rule((A,), B, "stops during computation", compute))
    result = t.solve(B)
    assert result.exhausted
    assert not result.answer
    assert not result.conflict
