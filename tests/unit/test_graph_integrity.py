"""Relational identity and proof-local dispute custody (native entry points)."""
from dataclasses import replace

import pytest

from debilgi.language import ends, stands
from debilgi.language.canonical_claims import argument_ref
from debilgi.language.productive_nlg import (
    ClauseThought, ConceptArgument, ConceptLexeme, SemanticDependency,
)
from debilgi.language.proposition_memory import learned_rules
from debilgi.language.semantic_graph import (
    LearnedRule, MeaningRecord, infer_meanings, induce_rules, matches_proposition,
    moves_on_records, proposition_key, read_thoughts,
)
from debilgi.reckoning.temporal_coordinate import (
    Evidence, Instant, TimedStand, relation_at,
)


@pytest.fixture
def rules_on(monkeypatch):
    for flag in ("LANGUAGE", "INFERENCE", "RULES"):
        monkeypatch.setenv("DEBILGI_THOUGHT_" + flag, "1")


@pytest.fixture
def scene_on(rules_on, monkeypatch):
    for flag in ("PARTS", "BEING", "APPLY", "SCENE"):
        monkeypatch.setenv("DEBILGI_THOUGHT_" + flag, "1")


def read(line):
    (thought,) = read_thoughts(line, perspective="other")
    return thought


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("owner,should_answer", (("Иры", True), ("Олега", False)))
def test_native_scene_reuses_only_the_same_owned_object(scene_on, owner, should_answer, reverse):
    facts = (read("Жетон в сумке Иры."), read(f"Сумка {owner} в шкафу."))
    if reverse:
        facts = facts[::-1]
    question = read("Жетон в шкафу?")
    got = moves_on_records(question, facts, single=frozenset())
    # The ordinary responder may repeat an observed different location as
    # a correction; distinguish that restatement from a proof of the actual
    # queried relation. Neither sign of that relation is established by
    # a disconnected chain.
    settled = tuple(t for kind,t in got if kind == "answer" and "guess" not in t.evidence
                    and proposition_key(t,signed=False)==proposition_key(question,signed=False))
    if should_answer:
        assert len(settled)==1 and not settled[0].negated
    else:
        assert not settled


def arg(word, ref=None, *, post=(), prep=None, variable=False, modifiers=()):
    return ConceptArgument(
        ConceptLexeme(word, word, "noun", entity_kind="semantic_variable" if variable else None,
                      participant_ref=ref), preposition=prep,
        grammatical_case="prepositional" if prep else None,
        postmodifiers=tuple(ConceptLexeme(w,w,"noun") for w in post),
        modifiers=tuple(ConceptLexeme(w,w,"noun") for w in modifiers),
    )


def located(a, b):
    return ClauseThought(ConceptLexeme("быть","быть","verb"),
        (SemanticDependency("subject",a),SemanticDependency("location",b)),
        predicate_class="copular",confidence=.95)


def stand(a, b):
    return stands.stand_of(located(a, b))[0]


def test_exact_scene_names_are_not_delimiter_encodings_or_orderless_postmodifiers():
    basket = arg("корзина", post=("а|б", "в"))
    other = arg("корзина", post=("а", "б|в"))
    reversed_basket = arg("корзина", post=("в", "а|б"))
    plain = arg("корзина а|б в")
    a, b, c, d = (stands._name(x) for x in (basket, other, reversed_basket, plain))
    assert len({a,b,c,d}) == 4
    assert a == stands._name(replace(basket,preposition="в",grammatical_case="prepositional"))
    assert stands.name_words(a) == ("корзина","а|б","в")
    assert ends._named(("корзина","а|б","в"), [a,b]) == [a]


@pytest.mark.parametrize("same", (False,True))
@pytest.mark.parametrize("reverse", (False, True))
def test_scene_and_temporal_adapter_keep_exact_refs(same, reverse):
    t = Instant(12)
    key, cabinet = arg("жетон"), arg("шкаф",prep="в")
    a = arg("сумка","bag/💠:α",prep="в")
    # Same bound identity may be mentioned by a different name and case.
    b = arg("корзина","bag/💠:α" if same else "bag/💠:β")
    x,y = stand(key,a),stand(b,cabinet)
    goal = stand(key,cabinet)
    way = goal.way
    L = stands.Lesson((stands.Step(((way,0,1,True),(way,1,2,True)),(way,0,2,True)),),{})
    actual = (x,y) if not reverse else (y,x)
    assert (goal in L.follows(actual)) == same
    records = tuple(TimedStand(s,t,Evidence(f"s{i}",f"root{i}",t))
                    for i,s in enumerate(actual))
    result = relation_at(records,goal,t,t,L,closed=True,closure_source="declared-finite")
    assert (result.status == "ready") == same
    if same:
        assert set(result.proof)==set(records)
    else:
        assert not result.proof


def atom(pred, a, *, neg=False):
    return ClauseThought(ConceptLexeme(pred,pred,"verb"),
                         (SemanticDependency("subject",a),),negated=neg,confidence=.95)


def fact(id, thought):
    return MeaningRecord(id,"src:"+id,"","fact",(),(thought,),("claim:"+id,))


def implication(id, premises, conclusion):
    return MeaningRecord(id,"src:"+id,"","condition",tuple(premises),(conclusion,))


def test_bound_proof_keeps_ids_and_rejects_unknown_or_foreign_instance():
    a,b=arg("узел","wire:α"),arg("узел","wire:β")
    pa,pb=atom("проверить",a),atom("проверить",b)
    qa,ua=atom("подтвердить",a),atom("завершить",a)
    ra,ru=implication("r1",(pa,),qa),implication("r2",(qa,),ua)
    assert proposition_key(pa)==proposition_key(pb)  # persistent lexical key unchanged
    # Votes/operation witnesses must not be merged for two exact instances.
    assert LearnedRule((pa,),qa).key != LearnedRule((pb,),qa).key
    assert not matches_proposition(pa,pb)
    assert not matches_proposition(pa,atom("проверить",arg("узел")))
    for incoming in ((fact("B",pb),ra,ru),(ru,ra,fact("B",pb))):
        assert {p.thought for p in infer_meanings(incoming)}=={pb}
    # Negative observation on B is not a dispute about A.
    all_proofs=infer_meanings((fact("A",pa),fact("not-B",replace(pb,negated=True)),ra,ru))
    found={p.thought.predicate.lemma:p for p in all_proofs if not p.thought.negated}
    assert found["завершить"].source_event_ids==("src:A","src:r1","src:r2")
    assert found["завершить"].claim_ids==("claim:A",)
    both=infer_meanings((fact("A",pa),fact("B",pb),ra,ru))
    assert {argument_ref(p.thought.dependencies[0].argument) for p in both
            if p.thought.predicate.lemma=="проверить"}=={"wire:α","wire:β"}
    assert not any(p.thought.predicate.lemma=="завершить" for p in infer_meanings((
        fact("A",pa),fact("not-A",replace(pa,negated=True)),ra,ru)))


def test_repeated_variable_exact_identity_can_join_same_ref_but_not_equal_lexical_name():
    a=arg("узел","wire:α")
    x=arg("@x",variable=True)
    pattern=implication("join",(atom("включить",x),atom("проверить",x)),atom("завершить",x))
    for other,allowed in ((arg("узел","wire:β"),False),
                          (arg("узел"),False),(arg("датчик","wire:α"),True)):
        result=infer_meanings((fact("first",atom("включить",a)),
                               fact("second",atom("проверить",other)),pattern))
        got=[p for p in result if p.thought.predicate.lemma=="завершить"]
        assert bool(got)==allowed
        if got:
            assert got[0].source_event_ids==("src:first","src:second","src:join")
            assert argument_ref(got[0].thought.dependencies[0].argument)=="wire:α"


def learn(cases):
    rows=[]
    for i,(name,antecedent,conclusion) in enumerate(cases):
        for rule,names in induce_rules(read(f"{name} {conclusion}."),(read(f"{name} {antecedent}."),)):
            rows.append(dict(rule=rule,names=names,actor_id=i+1,
                observed_at=f"2026-12-{i+10:02}T13:00:00+00:00",source_event_id=f"e{i}",
                source="test",observation_kind="observed", observation_root_id=f"root{i}",
                polarity=1))
    return learned_rules(rows)


def certain(moves, predicate):
    return [t for kind,t in moves if kind=="answer" and t.predicate.lemma==predicate
            and not t.negated and "guess" not in t.evidence]


def test_confirmed_learned_rule_disputed_antecedent_and_clean_alternative(rules_on):
    examples=[(n,"играет в шахматы","пишет стихи") for n in ("Егор","Матвей","Филипп")]
    primary=learn(examples)
    alternative=learn([(n,"рисует картины","пишет стихи") for n in ("Кирилл","Павел","Семён")])
    assert len(primary)==len(alternative)==1 and primary[0].confirmed and alternative[0].confirmed
    p=read("Герман играет в шахматы.")
    anti=replace(p,negated=True)
    c=read("Герман рисует картины.")
    q=read("Герман пишет стихи?")
    assert certain(moves_on_records(q,(p,),rules=primary),"писать")
    assert not certain(moves_on_records(q,(anti,),rules=primary),"писать")
    for disputed in ((p,anti),(anti,p)):
        assert not certain(moves_on_records(q,disputed,rules=primary),"писать")
        for rules in ((*primary,*alternative),(*alternative,*primary)):
            (answer,)=certain(moves_on_records(q,(*disputed,c),rules=rules),"писать")
            assert f"answer_on:{proposition_key(c)!r}" in answer.evidence
            assert f"answer_on:{proposition_key(p)!r}" not in answer.evidence
    # Explicit chronology policy is applied upstream, not blindly treated as a
    # contradiction by the proof engine; a contrary guess is not a refutation.
    assert certain(moves_on_records(q,(anti,p),rules=primary,single=frozenset()),"писать")
    assert certain(moves_on_records(q,(p,replace(anti,evidence=("guess",))),rules=primary),"писать")


def test_disputed_rule_chain_does_not_create_descendant_and_clean_path_has_custody(rules_on):
    a=arg("деталь", "part:1")
    p,c,q,d=(atom(s,a) for s in ("измерить","осмотреть","одобрить","принять"))
    anti=replace(p,negated=True)
    rules=(
        LearnedRule((p,),q,confirmed=True,support=3),
        LearnedRule((q,),d,confirmed=True,support=3),
    )
    asked=replace(d,clause_kind="question")
    assert not certain(moves_on_records(asked,(p,anti),rules=rules),"принять")
    for route in ((*rules,LearnedRule((c,),q,confirmed=True,support=3)),
                  (LearnedRule((c,),q,confirmed=True,support=3),*rules)):
        (got,)=certain(moves_on_records(asked,(p,anti,c),rules=route),"принять")
        assert f"answer_on:{proposition_key(c)!r}" in got.evidence
        assert f"answer_on:{proposition_key(p)!r}" not in got.evidence
