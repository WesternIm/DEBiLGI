"""Exact offline temporal coordinate and native state-history controls."""
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from fractions import Fraction
from zoneinfo import ZoneInfo

import pytest

from debilgi.language import stands, thinking
from debilgi.reckoning import grid, rounds, shares
from debilgi.reckoning.temporal_coordinate import (
    Before, CivilTime, Coordinate, Correction, Evidence, Instant, Interval, Limits,
    MixedRadix, Motion, NamedCycle, Occurrence, Pose, StateFact, StateKey,
    TemporalGoal, TemporalModel, TimedEvent, TimedStand, civil_day, query,
    relation_at, resolve_civil, shift_civil_days, shift_civil_months,
)


def T(n): return Instant(n)

def evidence(source, observed=100, recorded=None, kind="observed", origin=None):
    return Evidence(source, origin or "root:"+source, T(observed), None if recorded is None else T(recorded), kind)


def fact(key, value, validity, source="seed", *, persistent=False, observed=100, recorded=None, kind="observed"):
    return StateFact(key,value,validity,evidence(source,observed,recorded,kind),persistent)


def event(event_id, when, *motions, observed=100, recorded=None, kind="observed", source=None):
    occurrence = when if isinstance(when,Occurrence) else Occurrence((when,))
    return TimedEvent(event_id, occurrence,tuple(motions), evidence(source or "evt:"+event_id,observed,recorded,kind))


def model(facts=(),events=(),orders=(),corrections=(),closed=True):
    return TemporalModel("supplied temporal scope",facts,events,orders,corrections,closed,"declared finite event catalog" if closed else "")


def ask(m, key, at, snapshot=100, limits=Limits()):
    keys = (key,) if isinstance(key,StateKey) else key
    return query(m,TemporalGoal(keys,T(at),T(snapshot)),limits)


@pytest.mark.parametrize("bases", [(24,60,60),(7,13),(11,),(1,1,3),(2,3,5,7)])
def test_generic_signed_mixed_radix_exact_roundtrip(bases):
    radix=MixedRadix(bases)
    for ticks in (-100000000,-radix.period-1,-radix.period,-1,0,radix.period-1,radix.period,123456789):
        c=radix.unflatten(ticks)
        assert radix.flatten(c)==ticks and all(0<=d<b for d,b in zip(c.phase,bases,strict=True))
        after=radix.shift(c,-17)
        assert radix.difference(c,after)==-17
        assert radix.shift(after,17)==c
    with pytest.raises(ValueError): radix.flatten(Coordinate(0,bases))


def test_cycle_from_actual_native_rows_opaque_closed_and_borrow():
    native=rounds.Rows(after={"opaque-a":"opaque-b","opaque-b":"opaque-c","opaque-c":"opaque-a"})
    cycle=NamedCycle.from_rows(native,"opaque-a")
    assert cycle.names==("opaque-a","opaque-b","opaque-c")
    assert cycle.at(Coordinate(-1,(2,)))=="opaque-c"
    assert NamedCycle.from_rows(rounds.Rows(after={**native.after,"extra":"opaque-b"}),"opaque-a") is None


def test_almaty_fold_roundtrip_exact_25h_and_offset_resolution():
    civil=CivilTime(datetime(2024,2,29,23,30),"Asia/Almaty")
    r=resolve_civil(civil)
    assert r.status=="ambiguous"
    assert [i.to_datetime() for i in r.instants]==[datetime(2024,2,29,17,30,tzinfo=UTC),datetime(2024,2,29,18,30,tzinfo=UTC)]
    assert r.instants[0].difference(r.instants[1])==3_600_000_000
    assert resolve_civil(replace(civil,offset=timedelta(hours=6))).instants==(r.instants[0],)
    assert resolve_civil(replace(civil,fold=1)).instants==(r.instants[1],)
    assert resolve_civil(replace(civil,offset=timedelta(hours=7))).status=="conflict"
    assert civil_day(date(2024,2,29),"Asia/Almaty").interval.ticks==25*3_600_000_000
    a=civil.local.replace(tzinfo=ZoneInfo(civil.zone),fold=0)
    b=civil.local.replace(tzinfo=ZoneInfo(civil.zone),fold=1)
    assert a==b  # Python same-zone comparison trap, our Instant identity distinct
    assert Instant.from_datetime(a)!=Instant.from_datetime(b)


def test_dst_gap_invalid_aware_datetime_and_missing_zone_fail_closed():
    civil=CivilTime(datetime(2024,3,10,2,30),"America/New_York")
    assert resolve_civil(civil).status=="gap"
    with pytest.raises(ValueError): Instant.from_datetime(civil.local.replace(tzinfo=ZoneInfo(civil.zone)))
    normal=datetime(2024,3,10,12,tzinfo=ZoneInfo(civil.zone)).replace(fold=1)
    with pytest.raises(ValueError): Instant.from_datetime(normal)
    assert resolve_civil(CivilTime(civil.local)).status=="unknown"
    assert resolve_civil(CivilTime(civil.local,offset=timedelta(hours=2))).status=="exact"
    assert civil_day(date(2024,3,10),civil.zone).interval.ticks==23*3_600_000_000
    assert civil_day(date(2024,11,3),civil.zone).interval.ticks==25*3_600_000_000
    assert civil_day(date(2011,12,30),"Pacific/Apia").status=="unknown"


def test_calendar_phase_vs_elapsed_day_and_variable_month():
    c=CivilTime(datetime(2024,3,9,12),"America/New_York")
    a=resolve_civil(c).instants[0];b=shift_civil_days(c,1).instants[0]
    assert a.difference(b)==23*3_600_000_000
    c=CivilTime(datetime(2024,1,31,12),"UTC")
    assert shift_civil_months(c,1).status=="unknown"
    shifted=shift_civil_months(c,1,clamp=True)
    assert shifted.civil.local==datetime(2024,2,29,12)
    assert shift_civil_months(CivilTime(datetime(2023,12,11,3),"UTC"),1).civil.local==datetime(2024,1,11,3)


def test_half_open_interval_point_and_relation_intersection():
    a,b=Interval(T(1),T(4)),Interval(T(4),T(6))
    assert a.contains(T(1)) and not a.contains(T(4)) and not a.intersects(b)
    assert a.intersection(Interval(T(3),T(5)))==Interval(T(3),T(4))
    with pytest.raises(ValueError):Interval(T(1),T(1))
    k=StateKey("thing","state")
    point=model((fact(k,"A",T(5)),))
    assert ask(point,k,5).projection==("A",)
    assert ask(point,k,6).status=="unknown"
    window=model((fact(k,"A",a),))
    assert ask(window,k,3).projection==("A",) and ask(window,k,4).status=="unknown"


def test_public_almaty_fold_history_and_correction_observation():
    # Explicit public dev example; independent holdout uses other cases.
    early,late=resolve_civil(CivilTime(datetime(2024,2,29,23,30),"Asia/Almaty")).instants
    h=lambda n:Instant.from_datetime(datetime(2024,2,29,n,tzinfo=UTC))
    k=StateKey("object","location")
    seed=StateFact(k,"A",h(16),Evidence("source-a","root-a",h(16)),True)
    moving=TimedEvent("move",Occurrence((early,late)),(Motion(k,"set","B"),),Evidence("move-source","root-move",h(20)))
    m=model((seed,),(moving,))
    g=lambda n:TemporalGoal((k,),h(n),h(20))
    assert query(m,g(17)).projection==("A",)
    middle=query(m,g(18)); assert middle.status=="ambiguous" and middle.question.event_id=="move"
    assert middle.question.alternatives==(early,late) and not middle.question.actionable
    assert query(m,g(19)).projection==("B",)
    # Independent clarification later establishes the offset by correcting this occurrence.
    corrected=replace(moving,occurrence=Occurrence((early,)),evidence=Evidence("corrected","new-root",h(21)))
    revised=replace(m,events=(moving,corrected),corrections=(Correction(Evidence("withdraw","correction-root",h(21)),("move-source",)),))
    assert query(revised,g(18)).status=="ambiguous"  # observer did not yet have correction
    after=query(revised,TemporalGoal((k,),h(18),h(22)))
    assert after.projection==("B",) and not middle.applies_to(revised,g(18))
    assert moving in revised.events and "move-source" in after.certificate.retracted_sources


def test_late_older_narration_not_present_overwrite_and_snapshot():
    k=StateKey("thing","state")
    seed=fact(k,"A",T(1),persistent=True,observed=1)
    later=event("later",T(8),Motion(k,"set","C"),observed=8)
    older=event("older",T(4),Motion(k,"set","B"),observed=9,recorded=12)
    m=model((seed,),(later,older))
    assert ask(m,k,10,12).projection==("C",)
    assert ask(m,k,6,10).projection==("A",) # late history not yet recorded at snapshot
    assert ask(m,k,6,12).projection==("B",)
    assert ask(m,k,13,12).status=="unknown" # actual query in future


def test_actual_vs_nonactual_and_no_implicit_forecast_execution():
    k=StateKey("thing","state")
    seed=fact(k,"A",T(1),persistent=True,observed=1)
    planned=event("planned",T(3),Motion(k,"set","B"),observed=2,kind="planned")
    quoted=event("quoted",T(3),Motion(k,"set","C"),kind="quoted")
    m=model((seed,),(planned,quoted))
    r=ask(m,k,5)
    assert r.projection==("A",) and r.residual.events==(planned,quoted)
    actual_future=event("impossible",T(10),Motion(k,"set","B"),observed=2)
    assert ask(model((seed,),(actual_future,)),k,5).status=="conflict"


def test_partial_order_and_same_time_noncommutative_native_rotation(monkeypatch):
    k=StateKey("thing","pose")
    seed=fact(k,Pose((0,0),(0,1)),T(0),persistent=True,observed=0)
    turn=event("turn",T(2),Motion(k,"turn",1))
    move=event("move",T(2),Motion(k,"forward",3))
    calls=[];old=grid._turned
    def rotated(cell,n):calls.append((cell,n));return old(cell,n)
    monkeypatch.setattr(grid,"_turned",rotated)
    r=ask(model((seed,),(turn,move)),k,2)
    assert r.status=="ambiguous" and {w.projection[0].cell for w in r.worlds}=={(-3,0),(0,3)}
    assert r.question.reason=="relative_order" and calls
    # Strict earlier cannot hold when both actual timestamps exactly match.
    assert ask(model((seed,),(turn,move),(Before("turn","move","strict"),)),k,2).status=="conflict"
    uncertain=replace(move,occurrence=Occurrence((Interval(T(2),T(4)),)))
    r=ask(model((seed,),(turn,uncertain),(Before("turn","move","strict"),)),k,4)
    assert r.projection==(Pose((-3,0),(-1,0)),)


def test_commuting_signed_native_motion_same_projection_under_partial_order(monkeypatch):
    k=StateKey("thing","amount")
    seed=fact(k,Fraction(1,2),T(0),persistent=True,observed=0)
    a=event("a",Occurrence(unbounded=True),Motion(k,"add",Fraction(-3,2)),observed=5)
    b=event("b",Occurrence((Interval(T(1),T(4)),)),Motion(k,"add",2),observed=5)
    r=ask(model((seed,),(a,b),(Before("a","b","given-order"),)),k,6)
    # a may precede the seed, so without a bound its contribution may be lost.
    assert r.status=="ambiguous"
    a=replace(a,occurrence=Occurrence((Interval(T(1),T(4)),)))
    r=ask(model((seed,),(a,b)),k,6)
    assert r.projection==(Fraction(1),) and len(r.worlds)==2 and r.certificate.native_operations>=4
    assert shares.SIGN_WAYS[0](Fraction(1,2),Fraction(-3,2))==-1


def test_exact_point_at_query_includes_event_and_uncertain_window_not_state_interval():
    k=StateKey("thing","state")
    seed=fact(k,"A",T(0),persistent=True,observed=0)
    a=event("a",T(5),Motion(k,"set","B"))
    assert ask(model((seed,),(a,)),k,5).projection==("B",)
    uncertain=replace(a,occurrence=Occurrence((Interval(T(3),T(7)),)))
    assert ask(model((seed,),(uncertain,)),k,3).status=="ambiguous"
    assert ask(model((seed,),(uncertain,)),k,7).projection==("B",)


def test_duplicate_event_upper_bound_earliest_independent_of_source_order():
    k=StateKey("thing","state")
    seed=fact(k,"A",T(0),persistent=True,observed=0)
    domain=Occurrence((Interval(T(5),T(15)),))
    early=event("same",domain,Motion(k,"set","B"),observed=6,source="early")
    late=event("same",domain,Motion(k,"set","B"),observed=11,source="late")
    for events in ((early,late),(late,early)):
        r=ask(model((seed,),events),k,8)
        assert r.projection==("B",) and len(r.worlds)==1
        assert "early" in r.worlds[0].proofs[0][1] and late in r.model.events


def test_duplicate_persistent_anchor_not_separate_motion_and_conflicting_seed():
    k=StateKey("thing","state")
    s=fact(k,"A",T(1),persistent=True,observed=3,source="s1")
    s2=replace(s,evidence=evidence("s2",observed=2))
    r=ask(model((s,s2)),k,5)
    assert r.projection==("A",) and len(r.worlds[0].sequence)==1
    assert ask(model((s,replace(s2,value="B"))),k,5).status=="conflict"


def test_direct_observed_slice_can_reject_incompatible_order_not_erase_raw():
    k=StateKey("thing","state")
    seed=fact(k,"A",T(0),persistent=True,observed=0)
    u=event("a",Occurrence((Interval(T(3),T(7)),)),Motion(k,"set","B"))
    direct=fact(k,"A",T(5),source="at-five")
    r=ask(model((seed,direct),(u,)),k,5)
    assert r.projection==("A",) and r.certificate.rejected_worlds==1 and len(r.worlds)==2
    assert any(w.rejected and "at-five" in w.conflict_sources for w in r.worlds)
    # Two independent conflicting observations cannot be majority-selected.
    bad=fact(k,"C",T(5),source="other-at-five")
    assert ask(model((seed,direct,bad),(u,)),k,5).status=="conflict"


def test_irrelevant_events_and_open_catalog_and_missing_order_fail_closed():
    k,other=StateKey("a","state"),StateKey("b","state")
    seed=fact(k,"A",T(0),persistent=True,observed=0)
    many=tuple(event(str(i),Occurrence(unbounded=True),Motion(other,"set","noise")) for i in range(20))
    m=model((seed,),many)
    r=ask(m,k,5,limits=Limits(max_events=1,max_orders=1))
    assert r.projection==("A",) and len(r.residual.events)==20
    open_m=replace(m,closed=False,closure_source="")
    assert ask(open_m,k,5).status=="conditional"
    e=event("move",T(2),Motion(k,"set","B"))
    r=ask(model((seed,),(e,),(Before("absent","move","order"),)),k,5)
    assert r.status=="unknown" and r.certificate.unaccounted_orders==("order",)


@pytest.mark.parametrize("limits",[Limits(max_orders=0),Limits(max_orders=1),Limits(max_operations=1),Limits(max_events=1),Limits(max_nodes=1)])
def test_budget_prefix_agreement_never_certifies(limits):
    k=StateKey("thing","amount")
    seed=fact(k,0,T(0),persistent=True,observed=0)
    a=event("a",Interval(T(1),T(4)),Motion(k,"add",1))
    b=event("b",Interval(T(1),T(4)),Motion(k,"add",1))
    r=ask(model((seed,),(a,b)),k,6,limits=limits)
    assert r.status=="exhausted" and r.projection is None
    assert not r.certificate.complete_enumeration and r.certificate.operations<=limits.max_operations


def test_native_stands_only_co_temporal_overlapping_relation_facts():
    way=stands.Way("opaque","role","contains")
    a=TimedStand(stands.Stand(way,"A","B"),Interval(T(1),T(4)),evidence("ab"))
    b=TimedStand(stands.Stand(way,"B","C"),Interval(T(4),T(8)),evidence("bc"))
    step=stands.Step(((way,0,1,True),(way,1,2,True)),(way,0,2,True))
    native=stands.Lesson((step,),{})
    goal=stands.Stand(way,"A","C")
    disjoint=relation_at((a,b),goal,T(3),T(100),native,closed=True,closure_source="finite lesson")
    assert disjoint.status=="unknown"
    overlap=replace(b,validity=Interval(T(3),T(8)))
    r=relation_at((a,overlap),goal,T(3),T(100),native,closed=True,closure_source="finite lesson")
    assert r.status=="ready" and {v.evidence.source for v in r.proof}=={"ab","bc"}
    assert relation_at((a,overlap),goal,T(4),T(100),native,closed=True,closure_source="finite lesson").status=="unknown"
    assert relation_at((a,overlap),goal,T(3),T(100),native,closed=True).status=="conditional"


def test_native_clock_route_uses_explicit_event_reference_and_zone_when_enabled(monkeypatch):
    from debilgi import config
    from debilgi.language.generative_planner import _in_time
    from debilgi.reckoning import hours, measures
    now=datetime(2024,2,29,17,30,tzinfo=UTC)
    seen=[]
    def clock(now=None,*,zone=None):
        seen.append((now,zone));return ("explicit clock",)
    monkeypatch.setattr(config,"thought_time_enabled",lambda:True)
    monkeypatch.setattr(rounds,"by_the_clock",clock)
    monkeypatch.setattr(measures,"answered",lambda asked,before: before[0] if before else None)
    monkeypatch.setattr(rounds,"answered",lambda *_:None)
    monkeypatch.setattr(hours,"answered",lambda *_:None)
    assert _in_time("question",[],clock_at=now,calendar_zone="Asia/Almaty",anchored_clock=True)=="explicit clock"
    assert seen[-1]==(now,"Asia/Almaty")
    assert _in_time("question",[],clock_at=now,anchored_clock=True) is None
    assert len(seen)==1
    assert _in_time("question",[])=="explicit clock" and seen[-1]==(None,None)
    monkeypatch.delenv("DEBILGI_TEMPORAL_COORDINATE",raising=False)
    monkeypatch.setenv("DEBILGI_THOUGHT","all")
    assert not config.temporal_coordinate_enabled()
    monkeypatch.setenv("DEBILGI_TEMPORAL_COORDINATE","1")
    assert config.temporal_coordinate_enabled()


def test_native_relation_slice_rejects_reused_raw_source_and_unbound_rule():
    way=stands.Way("opaque","role","relation")
    a=TimedStand(stands.Stand(way,"A","B"),T(1),evidence("same-source"))
    b=replace(a,stand=stands.Stand(way,"B","C"))
    goal=stands.Stand(way,"A","C")
    step=stands.Step(((way,0,1,True),(way,1,2,True)),(way,0,2,True))
    assert relation_at((a,b),goal,T(1),T(100),stands.Lesson((step,),{})).status=="conflict"
    invalid=stands.Step(((way,0,1,True),(way,2,3,True)),(way,0,3,True))
    b=replace(b,evidence=evidence("b"))
    assert relation_at((a,b),goal,T(1),T(100),stands.Lesson((invalid,),{})).status=="unknown"
    invalid=stands.Step(((way,0,1,True),),(way,0,3,True))
    assert relation_at((a,b),goal,T(1),T(100),stands.Lesson((invalid,),{})).status=="unknown"


def test_explicit_native_clock_rejects_naive_replay_anchor():
    assert rounds.by_the_clock(datetime(2024,2,29,23,30),zone="Asia/Almaty")==()


@pytest.mark.parametrize("validity", [T(10), Interval(T(9), T(12))])
def test_future_start_actual_state_is_inadmissible_even_if_recorded_later(validity):
    k=StateKey("o","slot")
    bad=fact(k,"future",validity,observed=0,recorded=20)
    r=ask(model((bad,)),k,10,snapshot=20)
    assert r.status=="conflict" and r.projection is None
    assert r.model.facts==(bad,) and r.residual.facts==(bad,)
    assert r.certificate.reasons==("actual state starts after observation:seed",)
    assert not r.certificate.complete_enumeration and r.certificate.observed_origins==()


def test_earlier_or_ongoing_asserted_state_validity_and_independent_scope():
    k,other=StateKey("o","slot"),StateKey("other","slot")
    for observed in (10,11):
        f=fact(k,"known",T(10),observed=observed,recorded=20)
        assert ask(model((f,)),k,10,snapshot=19).status=="unknown"
        assert ask(model((f,)),k,10,snapshot=20).projection==("known",)
    # Explicit already-started validity, not independently observed future.
    ongoing=fact(k,"known",Interval(T(0),T(12)),observed=1,recorded=20)
    assert ask(model((ongoing,)),k,10,snapshot=20).projection==("known",)
    invalid_other=fact(other,"future",T(10),source="other-future",observed=0,recorded=20)
    unrelated_time=fact(k,"future",T(15),source="later-inadmissible",observed=0,recorded=20)
    reported=fact(k,"not-observed",T(10),source="report",observed=0,recorded=20,kind="reported")
    hypothetical=replace(reported,evidence=evidence("hyp",observed=0,recorded=20,kind="hypothesis"))
    r=ask(model((ongoing,invalid_other,unrelated_time,reported,hypothetical)),k,10,snapshot=20)
    assert r.projection==("known",) and r.residual.facts==(invalid_other,unrelated_time,reported,hypothetical)
    invalid_anchor=replace(unrelated_time,persistent=True)
    r=ask(model((ongoing,invalid_anchor,)),k,16,snapshot=20)
    assert r.status=="conflict" and invalid_anchor in r.residual.facts


def test_relation_slice_quarantines_future_start_actual_and_preserves_independent_proof():
    w=stands.Way("opaque","role","edge")
    goal=stands.Stand(w,"a","b")
    lesson=stands.Lesson((),{})
    for validity in (T(10), Interval(T(9),T(12))):
        bad=TimedStand(goal,validity,evidence("future",observed=0,recorded=20))
        r=relation_at((bad,),goal,T(10),T(20),lesson,closed=True,closure_source="scope")
        assert r.status=="unknown" and not r.proof and not r.active and r.residual==(bad,)
        assert r.invalid_sources==("future",)
        good=TimedStand(goal,T(10),evidence("actual",observed=10,recorded=20))
        r=relation_at((bad,good),goal,T(10),T(20),lesson,closed=True,closure_source="scope")
        assert r.status=="ready" and r.proof==(good,) and r.residual==(bad,)
    ongoing=TimedStand(goal,Interval(T(0),T(12)),evidence("ongoing",observed=0,recorded=20))
    assert relation_at((ongoing,),goal,T(10),T(20),lesson,closed=True,closure_source="scope").status=="ready"
    forecast=replace(ongoing,validity=T(10),evidence=evidence("forecast",observed=0,recorded=20,kind="planned"))
    r=relation_at((forecast,),goal,T(10),T(20),lesson,closed=True,closure_source="scope")
    assert r.status=="unknown" and not r.invalid_sources and r.residual==(forecast,)


def _relation_custody_fixture():
    w=stands.Way("opaque","role","edge")
    u=stands.Way("opaque","role","other-a")
    v=stands.Way("opaque","role","other-b")
    trans=stands.Step(((w,0,1,True),(w,1,2,True)),(w,0,2,True))
    to_w=stands.Step(((u,0,1,True),),(w,0,1,True))
    not_w=stands.Step(((v,0,1,True),),(w,0,1,False))
    def row(way,a,b,s,so=True):
        return TimedStand(stands.Stand(way,a,b,so),T(5),evidence(s))
    def ask_rel(rows,goal,steps):
        return relation_at(tuple(rows),goal,T(5),T(100),stands.Lesson(tuple(steps),{}),closed=True,closure_source="supplied scope")
    return w,u,v,trans,to_w,not_w,row,ask_rel


def test_relation_disputed_raw_premise_withheld_and_clean_alternative_replayed():
    w,_,_,trans,_,_,row,ask_rel=_relation_custody_fixture()
    ab,not_ab,bc=row(w,"a","b","ab"),row(w,"a","b","not_ab",False),row(w,"b","c","bc")
    goal=stands.Stand(w,"a","c")
    for rows in ((ab,not_ab,bc),(bc,not_ab,ab)):
        r=ask_rel(rows,goal,(trans,))
        assert r.status=="unknown" and not r.proof and r.active==rows
        assert set(r.disputed)=={ab.stand,not_ab.stand}
        direct=ask_rel(rows,ab.stand,(trans,))
        assert direct.status=="conflict" and {ab,not_ab}<=set(direct.proof)
    ad,dc=row(w,"a","d","ad"),row(w,"d","c","dc")
    for rows in ((ab,not_ab,bc,ad,dc),(ad,dc,bc,not_ab,ab)):
        r=ask_rel(rows,goal,(trans,))
        assert r.status=="ready" and set(r.proof)=={ad,dc}
    # An unrelated disputed relation must not block a clean inferred path.
    ef,fg=row(w,"e","f","ef"),row(w,"f","g","fg")
    r=ask_rel((ab,not_ab,ef,fg),stands.Stand(w,"e","g"),(trans,))
    assert r.status=="ready" and set(r.proof)=={ef,fg}


def test_relation_disputed_derived_intermediate_not_hidden_by_raw_provenance():
    w,u,v,trans,to_w,not_w,row,ask_rel=_relation_custody_fixture()
    ua,vb,bc=row(u,"a","b","ua"),row(v,"a","b","vb"),row(w,"b","c","bc")
    goal=stands.Stand(w,"a","c")
    steps=(to_w,not_w,trans)
    r=ask_rel((ua,vb,bc),goal,steps)
    assert r.status=="unknown" and not r.proof
    assert set(r.disputed)=={stands.Stand(w,"a","b"),stands.Stand(w,"a","b",False)}
    # Both raw premises for the derived contradiction are individually
    # admissible, but cannot certify a result through the disputed intermediate.
    ad,dc=row(w,"a","d","ad"),row(w,"d","c","dc")
    r=ask_rel((ua,vb,bc,ad,dc),goal,steps)
    assert r.status=="ready" and set(r.proof)=={ad,dc}
    direct=row(w,"x","y","direct")
    r=ask_rel((ua,vb,bc,direct),direct.stand,steps)
    assert r.status=="ready" and r.proof==(direct,)


def test_relation_disputed_premise_cannot_establish_negative_and_budget_is_shared(monkeypatch):
    w,u,_,trans,_,_,row,ask_rel=_relation_custody_fixture()
    ab,not_ab,bc=row(w,"a","b","ab"),row(w,"a","b","not_ab",False),row(w,"b","c","bc")
    negative=stands.Step(((w,0,1,True),(w,1,2,True)),(u,0,2,False))
    goal=stands.Stand(u,"a","c")
    assert ask_rel((ab,not_ab,bc),goal,(negative,)).status=="unknown"
    ad,dc=row(w,"a","d","ad"),row(w,"d","c","dc")
    assert ask_rel((ab,not_ab,bc,ad,dc),goal,(negative,)).status=="unsatisfied"
    # Expiry after first actual native closure cannot be reset by a replay.
    calls=[];original=stands.Lesson.follows
    def counted(self,told):
        calls.append(True);return original(self,told)
    monkeypatch.setattr(stands.Lesson,"follows",counted)
    monkeypatch.setattr(thinking,"goes_on",lambda:len(calls)<1)
    r=ask_rel((ab,not_ab,bc,ad,dc),stands.Stand(w,"a","c"),(trans,))
    assert r.status=="exhausted" and not r.proof and len(calls)==1


@pytest.mark.parametrize("reflexive", [False,True])
def test_relation_rejects_unsupported_repeated_variable_premise_before_native_join(monkeypatch,reflexive):
    r=stands.Way("opaque","role","test-r")
    u=stands.Way("opaque","role","test-u")
    h=stands.Way("opaque","role","test-h")
    a=TimedStand(stands.Stand(r,"q" if reflexive else "p","q"),T(5),evidence("r"))
    b=TimedStand(stands.Stand(u,"q","z"),T(5),evidence("u"))
    unsupported=stands.Step(((r,0,0,True),(u,0,1,True)),(h,0,1,True))
    # Native join silently overwrote x on nonreflexive R(p,q); even a real
    # reflexive fact cannot authorize an unsupported external rule schema.
    def must_not_run(*_):pytest.fail("unsupported rule reached native closure")
    monkeypatch.setattr(stands.Lesson,"follows",must_not_run)
    result=relation_at((a,b),stands.Stand(h,"q","z"),T(5),T(100),stands.Lesson((unsupported,),{}),
                       closed=True,closure_source="finite supplied lesson")
    assert result.status=="unknown" and not result.proof and result.active==(a,b) and not result.residual
    assert result.unsupported_rules==(unsupported,)


@pytest.mark.parametrize("last", [False,True])
def test_relation_rejects_unsupported_repeated_variable_conclusion_including_last(last):
    w=stands.Way("opaque","role","test-r")
    h=stands.Way("opaque","role","test-h")
    a=TimedStand(stands.Stand(w,"p","q"),T(5),evidence("r"))
    invalid=stands.Step(((w,0,1,True),),(h,0,0,True),last=last)
    result=relation_at((a,),stands.Stand(h,"p","p"),T(5),T(100),stands.Lesson((invalid,),{}),
                       closed=True,closure_source="finite supplied lesson")
    assert result.status=="unknown" and not result.proof and result.active==(a,)
    assert result.unsupported_rules==(invalid,)


def test_relation_explicit_reflexive_fact_and_distinct_variable_native_rule_still_supported():
    w=stands.Way("opaque","role","test-r")
    u=stands.Way("opaque","role","test-u")
    h=stands.Way("opaque","role","test-h")
    a=TimedStand(stands.Stand(w,"p","q"),T(5),evidence("r"))
    b=TimedStand(stands.Stand(u,"q","z"),T(5),evidence("u"))
    reflexive=TimedStand(stands.Stand(h,"x","x"),T(5),evidence("direct"))
    good=stands.Step(((w,0,1,True),(u,1,2,True)),(h,0,2,True))
    valid_lesson=stands.Lesson((good,),{})
    def ask_rel(goal,lesson):return relation_at((a,b,reflexive),goal,T(5),T(100),lesson,
                                                 closed=True,closure_source="finite supplied lesson")
    direct=ask_rel(reflexive.stand,valid_lesson)
    assert direct.status=="ready" and direct.proof==(reflexive,) and not direct.unsupported_rules
    derived=ask_rel(stands.Stand(h,"p","z"),valid_lesson)
    assert derived.status=="ready" and set(derived.proof)=={a,b}
    bad=stands.Step(((w,0,0,True),(u,0,1,True)),(h,0,1,True))
    # Whole-lesson validity remains required for closed results; unrelated
    # direct records are retained, not treated as proof of model completeness.
    blocked=ask_rel(reflexive.stand,stands.Lesson((bad,good),{}))
    assert blocked.status=="unknown" and not blocked.proof and blocked.active==(a,b,reflexive)
    assert blocked.unsupported_rules==(bad,)
