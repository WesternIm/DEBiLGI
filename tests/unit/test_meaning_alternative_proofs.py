"""Regressions for surviving alternative meanings after a disputed premise.

The opaque fixtures deliberately exercise infer_meanings directly, independent of
morphology or role discovery. The final test exercises the existing text reader
and planner as separate entry points.
"""

from dataclasses import asdict
from itertools import permutations
import json


from debilgi.language.productive_nlg import ClauseThought, ConceptArgument, ConceptLexeme, SemanticDependency
from debilgi.language.semantic_graph import (
    MeaningRecord,
    extract_meanings,
    infer_meanings,
    meaning_from_data,
    proposition_key,
)


def _thought(predicate, *, negated=False, kind="statement", evidence=()):
    arg = ConceptArgument(ConceptLexeme("opaque-node", "opaque-node", "noun", entity_kind="name"))
    return ClauseThought(
        ConceptLexeme(predicate, predicate, "verb"),
        (SemanticDependency("subject", arg),),
        clause_kind=kind,
        negated=negated,
        evidence=evidence,
    )


def _fact(name, predicate=None, *, negated=False, kind="statement"):
    return MeaningRecord(
        name,
        "event-" + name,
        "",
        "fact",
        (),
        (_thought(predicate or name, negated=negated, kind=kind),),
        ("claim-" + name,),
    )


def _rule(name, premises, conclusion, *, negated=False, kind="rule"):
    return MeaningRecord(
        name,
        "event-" + name,
        "",
        kind,
        tuple(_thought(p) for p in premises),
        (_thought(conclusion, negated=negated),),
    )


def _by_key(records, **kwargs):
    result = infer_meanings(tuple(records), **kwargs)
    keys = [proposition_key(p.thought) for p in result]
    assert len(keys) == len(set(keys)), "public API returns one representative per proposition"
    return dict(zip(keys, result, strict=True))


def _get(proofs, predicate, *, negated=False):
    return proofs.get(proposition_key(_thought(predicate, negated=negated)))


def _late_conflict():
    return (
        _fact("A"),
        _fact("B"),
        _fact("Z"),
        _fact("U"),
        _rule("late-1", ("Z",), "negator"),
        _rule("late-2", ("negator",), "A", negated=True),
        _rule("descendant", ("X",), "Y"),
    )


def test_late_conflict_or_rule_order_keeps_surviving_alternative_and_descendant_sources():
    a = _rule("from-A", ("A",), "X")
    b = _rule("from-B", ("B",), "X")
    for alternative_order in permutations((a, b)):
        found = _by_key((*alternative_order, *_late_conflict()))
        assert not _get(found, "A") and not _get(found, "A", negated=True)
        assert _get(found, "B") and _get(found, "U")
        x = _get(found, "X")
        y = _get(found, "Y")
        assert x is not None, "the still valid B -> X witness must survive"
        assert y is not None, "X -> Y must use the repaired witness"
        assert x.source_event_ids == ("event-B", "event-from-B")
        assert x.rule_ids == ("from-B",)
        assert x.premise_keys == (proposition_key(_thought("B")),)
        assert x.claim_ids == ("claim-B",)
        assert x.thought.evidence == x.source_event_ids
        assert y.source_event_ids == ("event-B", "event-from-B", "event-descendant")
        assert y.rule_ids == ("from-B", "descendant")
        assert y.claim_ids == ("claim-B",)
        assert y.premise_keys == (proposition_key(_thought("X")),)
        assert y.thought.evidence == y.source_event_ids
        assert _get(found, "U").source_event_ids == ("event-U",)


def test_late_conflict_and_missing_premise_require_every_conjunct():
    rule = _rule("both", ("A", "B"), "X")
    found = _by_key((rule, *_late_conflict()))
    assert not _get(found, "X") and not _get(found, "Y")
    assert _get(found, "B") and _get(found, "U")
    assert not _get(_by_key((rule, _fact("B"))), "X")
    assert _get(_by_key((rule, _fact("A"), _fact("B"))), "X")


def test_explicit_initial_conflict_skips_both_signs_but_not_alternative():
    facts = (_fact("A"), _fact("not-A", "A", negated=True), _fact("B"))
    rules = (_rule("from-A", ("A",), "X"), _rule("from-B", ("B",), "X"))
    found = _by_key((*rules, *facts))
    assert not _get(found, "A") and not _get(found, "A", negated=True)
    assert _get(found, "X").source_event_ids == ("event-B", "event-from-B")


def test_late_conflicts_on_both_alternatives_leave_no_witness():
    rules = (
        _rule("from-A", ("A",), "X"),
        _rule("from-B", ("B",), "X"),
        _rule("late-B-1", ("Z",), "negator-b"),
        _rule("late-B-2", ("negator-b",), "B", negated=True),
    )
    found = _by_key((*rules, *_late_conflict()))
    assert not _get(found, "X") and not _get(found, "Y")
    assert not _get(found, "A") and not _get(found, "A", negated=True)
    assert not _get(found, "B") and not _get(found, "B", negated=True)
    assert _get(found, "U")


def test_repair_via_a_longer_chain_rebuilds_provenance_and_and_child():
    found = _by_key((
        _rule("from-A", ("A",), "X"),
        _rule("via-B", ("B",), "intermediate"),
        _rule("via-intermediate", ("intermediate",), "X"),
        _rule("and-child", ("X", "U"), "W"),
        *_late_conflict(),
    ))
    x, y, w = (_get(found, name) for name in ("X", "Y", "W"))
    assert x and y and w
    assert x.source_event_ids == ("event-B", "event-via-B", "event-via-intermediate")
    assert x.rule_ids == ("via-B", "via-intermediate")
    assert x.claim_ids == ("claim-B",)
    assert y.rule_ids == ("via-B", "via-intermediate", "descendant")
    assert w.source_event_ids == (*x.source_event_ids, "event-U", "event-and-child")
    assert w.claim_ids == ("claim-B", "claim-U")
    assert w.premise_keys == (proposition_key(_thought("X")), proposition_key(_thought("U")))


def test_seedless_cycle_does_not_survive_late_retraction_and_does_not_invent_proof():
    cycle = (_rule("x-to-y", ("X",), "Y"), _rule("y-to-x", ("Y",), "X"))
    assert infer_meanings(cycle) == ()
    found = _by_key((*cycle, _rule("from-A", ("A",), "X"), *_late_conflict()))
    assert not _get(found, "X") and not _get(found, "Y")
    assert _get(found, "U")


def test_direct_observation_and_independent_seeded_cycle_keep_seed_provenance():
    rules = (
        _rule("from-A", ("A",), "X"),
        _rule("x-to-y", ("X",), "Y"),
        _rule("y-to-x", ("Y",), "X"),
    )
    found = _by_key((*rules, _fact("direct-X", "X"), *_late_conflict()))
    x, y = _get(found, "X"), _get(found, "Y")
    assert x and y
    assert x.source_event_ids == ("event-direct-X",)
    assert not x.rule_ids and not x.premise_keys
    assert "event-direct-X" in y.source_event_ids
    assert "event-A" not in y.source_event_ids and "event-from-A" not in y.source_event_ids


def test_skeptical_conflict_scope_is_frozen_even_if_a_conflicting_derivation_is_removed():
    # A is revoked after it produced not-B. This intentionally keeps the existing
    # conservative disputed-key policy: do not pronounce B true merely because one
    # derivation of a contradiction is subsequently withdrawn in this bounded call.
    found = _by_key((
        _rule("from-A-not-B", ("A",), "B", negated=True),
        _rule("from-B", ("B",), "X"),
        *_late_conflict(),
    ))
    assert not _get(found, "B") and not _get(found, "B", negated=True)
    assert not _get(found, "X") and not _get(found, "Y")
    assert _get(found, "U")


def test_refuted_content_and_hypothetical_alternative_do_not_become_observed_support():
    from_a = _rule("from-A", ("A",), "X")
    alternate = _rule("from-S", ("S",), "X")
    invalid_alt = _rule("refuted-S", ("S",), "X", kind="refuted")
    no_assumption = (from_a, alternate, invalid_alt, _fact("content-S", "S", kind="content"), *_late_conflict())
    assert not _get(_by_key(no_assumption), "X")
    assumed = _thought("S", evidence=("hypothesis:current-turn",))
    found = _by_key(no_assumption, assumptions=(assumed,))
    x = _get(found, "X")
    assert x is not None
    assert x.source_event_ids == ("hypothesis:current-turn", "event-from-S")
    assert x.rule_ids == ("from-S",)
    assert not x.claim_ids
    assert not _get(_by_key(no_assumption), "X"), "assumptions must not persist between calls"


def test_serialize_reload_preserves_repaired_evidence_without_new_schema():
    records = (_rule("from-A", ("A",), "X"), _rule("from-B", ("B",), "X"), *_late_conflict())
    decoded = tuple(meaning_from_data(json.loads(json.dumps(asdict(record)))) for record in records)
    assert decoded == records
    assert _by_key(decoded) == _by_key(records)
    assert _get(_by_key(decoded), "Y").rule_ids == ("from-B", "descendant")


def test_replay_does_not_invent_conclusion_outside_first_pass_round_limit():
    # A short losing witness creates X during the first pass. A longer surviving
    # chain would take six rounds; replay must not silently exceed the old limit.
    starts = (
        _rule("from-A", ("A",), "X"),
        _rule("chain-b-1", ("B",), "b1"),
        _rule("chain-b-2", ("b1",), "b2"),
        _rule("chain-b-3", ("b2",), "b3"),
        _rule("chain-b-4", ("b3",), "b4"),
        _rule("chain-b-5", ("b4",), "b5"),
        _rule("chain-b-6", ("b5",), "X"),
    )
    found = _by_key((*starts, *_late_conflict()))
    assert _get(found, "b5")
    assert not _get(found, "X") and not _get(found, "Y")
    assert _get(found, "U")


def test_text_reader_recovers_an_independently_supported_predicate_after_late_conflict():
    examples = (
        ("rule-a", "Если робот заряжен, робот может двигаться."),
        ("rule-b", "Если робот свободен, робот может двигаться."),
        ("a", "Робот заряжен."),
        ("b", "Робот свободен."),
        ("z", "Робот сломан."),
        ("late", "Если робот сломан, робот не заряжен."),
    )
    records = []
    for event, text in examples:
        extracted = extract_meanings(text, event)
        assert extracted, text
        records.extend(extracted)
    found = infer_meanings(tuple(records))
    movement = next((p for p in found if p.thought.predicate.lemma == "мочь" and not p.thought.negated), None)
    assert movement is not None
    assert set(movement.source_event_ids) == {"rule-b", "b"}

    # The normal planner has another learned-relations entry point. Preserve that
    # path and its source selection, rather than only checking helper fixtures.
    from debilgi.language.communication import ResponseComposer
    from debilgi.language.generative_planner import plan_from_evidence
    from debilgi.language.planning import ReplyContext
    from debilgi.language.structured_utterance import analyze_structured_utterance

    prompt = "Робот может двигаться?"
    planner = plan_from_evidence(ReplyContext(prompt=prompt, meaning_records=tuple(records)))
    composer = ResponseComposer(analyze_structured_utterance(prompt))
    rendered = tuple(surface.text for p in planner.proposals for surface in composer.compose(p.plan))
    assert "Робот может двигаться." in rendered
