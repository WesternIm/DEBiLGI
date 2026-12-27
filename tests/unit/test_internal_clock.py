"""Independent development controls for exact clocks and native semantic checks."""
from dataclasses import replace
from datetime import UTC, datetime
from fractions import Fraction

import pytest

from debilgi.language import thinking
from debilgi.reckoning import semantic_completion as sc
from debilgi.reckoning.heaps import Tree, WAYS
from debilgi.reckoning.internal_clock import ClockLimits, Policy, TimePair, Work, compare_time, deliberate
from debilgi.reckoning.quantities import Quantity, Table
from debilgi.reckoning.temporal_coordinate import CivilTime, Instant, MixedRadix, resolve_civil


def q(name):return Quantity("opaque",name,"unit")
def obs(k,v,s=None,kind="observed"):return sc.Observation(k,v,s or "event:"+k.owner,"root:"+(s or k.owner),kind)
def model(rows=(),formulas=(),domains=(),closed=False):return sc.Model("finite experiment",rows,formulas,domains,closed,"declared complete snapshot" if closed else "")
def goal(*keys):return sc.Goal(tuple(k if isinstance(k,sc.Requirement) else sc.Requirement(k) for k in keys))


class Fake:
    def __init__(self,start=0):self.n=start;self.executed=0
    def now(self):return self.n
    def work(self,m,elapsed=1,operations=1):
        def advance():
            self.n+=elapsed;self.executed+=1;return m
        return Work(operations,advance)


def fixed_world(pairs,fields,**kwargs):return compare_time(pairs,fields,closed=True,closure_source="provided finite pairs",**kwargs)


@pytest.mark.parametrize("bases",[(24,60,60),(7,13),(1,1,3),(2,3,5,7)])
def test_scalar_and_radix_world_time_same_exact_order_signed_elapsed_deadline(bases):
    radix=MixedRadix(bases)
    fields=("elapsed","order","within_limit","remaining")
    for a,b,limit in ((-100,-100,0),(-2,7,9),(7,-2,9),(radix.period-1,radix.period+1,1),(444444,555555,111111)):
        scalar=fixed_world((TimePair(a,b,"pair"),),fields,limit=limit)
        phase=fixed_world((TimePair(radix.unflatten(a),radix.unflatten(b),"pair"),),fields,limit=limit,radix=radix)
        assert scalar.status==phase.status=="ready" and scalar.projection==phase.projection
        assert phase.projection==(b-a,"earlier" if b<a else "later" if b>a else "equal",0<=b-a<=limit,limit-(b-a))
        assert phase.operations==scalar.operations==1


def test_world_projection_material_ambiguity_vs_invariant_deadline_and_open_scope():
    pairs=(TimePair(1,4,"a"),TimePair(10,15,"b"))
    assert fixed_world(pairs,("elapsed",)).status=="ambiguous"
    r=fixed_world(pairs,("within_limit",),limit=5)
    assert r.status=="ready" and r.projection==(True,) and r.complete and len(r.worlds)==2
    assert fixed_world(pairs,("within_limit",),limit=4).status=="ambiguous"
    r=compare_time(pairs,("order",))
    assert r.status=="conditional" and r.conditional_projection==("later",) and r.projection is None
    r=fixed_world(pairs,("order",),max_combinations=1)
    assert r.status=="exhausted" and not r.complete and r.projection is None
    assert fixed_world((),("elapsed",)).status=="unknown"


def test_civil_fold_real_utc_elapsed_independent_vs_coupled_and_gap():
    end=CivilTime(datetime(2024,2,29,23,30),"Asia/Almaty")
    start=Instant.from_datetime(datetime(2024,2,29,17,0,tzinfo=UTC))
    p=TimePair(start,end,"clock")
    r=fixed_world((p,),("elapsed",))
    assert r.status=="ambiguous" and {w.projection for w in r.worlds}=={(1_800_000_000,),(5_400_000_000,)}
    r=fixed_world((p,),("within_limit",),limit=7_200_000_000)
    assert r.projection==(True,)
    # Explicit paired alternative offsets preserve identity and do not create
    # spurious cross-pairs across two correlated fold choices.
    options=resolve_civil(end).instants
    pairs=tuple(TimePair(t.shift(-60_000_000),t, str(i)) for i,t in enumerate(options))
    assert fixed_world(pairs,("elapsed",)).projection==(60_000_000,)
    gap=CivilTime(datetime(2024,3,10,2,30),"America/New_York")
    r=fixed_world((TimePair(start,gap,"missing"),p),("order",))
    assert r.status=="unknown" and r.unresolved==(("missing","gap"),) and not r.complete
    with pytest.raises(ValueError):fixed_world((TimePair(0,end,"mixed"),),("elapsed",))
    with pytest.raises(ValueError):fixed_world((TimePair(0,1,"x"),),("within_limit",),limit=-1)


def test_actual_native_tree_table_ready_proof_and_irrelevant_residual_no_extra_work(monkeypatch):
    a,b,out,later=map(q,("a","b","out","later"))
    f=sc.Formula(out,Tree(way=WAYS[0],left=Tree("a"),right=Tree("b")),(("a",a),("b",b)),"native")
    raw=obs(later,999,kind="simulated")
    m=model((obs(a,2),obs(b,5),raw),(f,),(sc.Domain(later,(1,2),False,"later"),),True)
    g=goal(out)
    fake=Fake()
    called=[];native=Table.solve
    def spy(self,target):called.append(target);return native(self,target)
    monkeypatch.setattr(Table,"solve",spy)
    r=deliberate(m,g,(fake.work(m),),ClockLimits(100,1000),now=fake.now)
    assert r.status=="ready" and r.projection==(Fraction(7),) and r.termination=="goal"
    assert r.steps==0 and fake.executed==0 and out in called
    assert r.last_completion.applies_to(m,g) and r.last_completion.certificate.model_relative_complete
    assert r.last_completion.residual.observations==(raw,) and r.last_completion.residual.domains==m.domains
    assert r.checkpoints[0].eligible and r.checkpoints[0].complete


@pytest.mark.parametrize("policy",[Policy("fixed",2),Policy("event"),Policy("adaptive",stall_after=3)])
def test_scalar_and_spiral_same_internal_decision_and_cost(policy):
    a,b=q("a"),q("b"); g=goal(a)
    empty=model(); changed=model((obs(b,2),)); final=model((obs(a,7),obs(b,2)),closed=True)
    def run(radix):
        fake=Fake(12345)
        return deliberate(empty,g,(fake.work(changed,19),fake.work(final,23)),ClockLimits(100,1000),policy,now=fake.now,radix=radix)
    scalar=run(None); spiral=run(MixedRadix((2,7,13)))
    assert (scalar.status,scalar.projection,scalar.termination,scalar.operations,scalar.solver_calls,scalar.steps)==(
        spiral.status,spiral.projection,spiral.termination,spiral.operations,spiral.solver_calls,spiral.steps)
    assert spiral.status=="ready" and spiral.clock.elapsed_ns==scalar.clock.elapsed_ns==42
    assert scalar.clock.phase is None and MixedRadix((2,7,13)).flatten(spiral.clock.phase)==42
    assert [(x.reason,x.operations,x.progress,x.eligible) for x in scalar.checkpoints]==[(x.reason,x.operations,x.progress,x.eligible) for x in spiral.checkpoints]


def test_event_adaptive_fixed_equal_evidence_but_different_usefulness():
    a=q("a");g=goal(a);initial=model()
    irrelevant=tuple(obs(q("noise"+str(i)),i) for i in range(5))
    frames=tuple(model(irrelevant[:i]) for i in range(1,6))+(model((*irrelevant,obs(a,11)),closed=True),)
    def run(policy,cap=10000):
        c=Fake();return deliberate(initial,g,tuple(c.work(m) for m in frames),ClockLimits(100,cap),policy,now=c.now)
    adaptive=run(Policy("adaptive",stall_after=10)); fixed=run(Policy("fixed",interval=1));event=run(Policy("event"))
    assert adaptive.projection==fixed.projection==event.projection==(Fraction(11),)
    assert len(adaptive.checkpoints)==2 and len(fixed.checkpoints)==len(event.checkpoints)==7
    assert adaptive.operations<fixed.operations==event.operations
    assert adaptive.history==fixed.history and adaptive.model==fixed.model
    # Same predetermined held task and cap; no change of evidence or formula.
    cap=adaptive.operations
    assert run(Policy("adaptive",stall_after=10),cap).status=="ready"
    assert run(Policy("fixed",interval=1),cap).status=="exhausted"


def test_adaptive_can_lose_if_every_revision_material_and_dense():
    keys=tuple(q(str(i)) for i in range(5));g=goal(*keys); initial=model()
    rows=tuple(obs(k,i) for i,k in enumerate(keys))
    frames=tuple(model(rows[:i],closed=i==5) for i in range(1,6))
    def run(policy):
        c=Fake();return deliberate(initial,g,tuple(c.work(m) for m in frames),ClockLimits(100,10000),policy,now=c.now)
    adaptive=run(Policy("adaptive"));fixed=run(Policy("fixed",interval=5))
    assert adaptive.projection==fixed.projection==tuple(map(Fraction,range(5)))
    assert len(adaptive.checkpoints)==6 and len(fixed.checkpoints)==2 and adaptive.operations>fixed.operations


def test_stall_signals_are_not_percentage_and_no_ready_without_scope():
    a=q("a");g=goal(a);initial=model()
    frames=tuple(model((obs(q("noise"+str(i)),i),)) for i in range(4))
    c=Fake();r=deliberate(initial,g,tuple(c.work(m) for m in frames),ClockLimits(100,1000),Policy("adaptive",stall_after=2),now=c.now)
    assert r.status=="unknown" and r.termination=="work_end" and r.projection is None
    assert [x.reason for x in r.checkpoints]==["initial","stall_review","stall_review"]
    assert [x.progress for x in r.checkpoints]==["initial","unchanged","unchanged"]
    assert r.last_completion.applies_to(r.model,g) and r.question.what==a


def test_semantic_material_vs_immaterial_ambiguity_and_unsatisfied_not_unknown():
    x=q("x");m=model(domains=(sc.Domain(x,(1,2),True,"finite alternatives"),),closed=True)
    c=Fake()
    ambiguous=deliberate(m,goal(x),(),ClockLimits(100,10000),now=c.now)
    assert ambiguous.status=="ambiguous" and ambiguous.projection is None and ambiguous.question.what==x
    c=Fake();negative=deliberate(m,goal(sc.Requirement(x,77)),(),ClockLimits(100,10000),now=c.now)
    assert negative.status=="unsatisfied" and negative.projection==(False,) and negative.termination=="goal"
    c=Fake();conditional=deliberate(model((obs(x,1),)),goal(x),(),ClockLimits(100,10000),now=c.now)
    assert conditional.status=="conditional" and conditional.projection is None
    c=Fake();contradictory=deliberate(model((obs(x,1,"a"),obs(x,2,"b")),closed=True),goal(x),(),ClockLimits(100,10000),now=c.now)
    assert contradictory.status=="conflict" and contradictory.projection is None


@pytest.mark.parametrize("elapsed",[100,101])
def test_strict_internal_deadline_and_late_model_not_native_proof(elapsed):
    a=q("a");g=goal(a);final=model((obs(a,9),),closed=True); c=Fake()
    r=deliberate(model(),g,(c.work(final,elapsed),),ClockLimits(100,999),Policy("event"),now=c.now)
    assert r.status=="exhausted" and r.termination=="budget" and r.projection is None
    assert r.clock.remaining_ns==100-elapsed and len(r.checkpoints)==1
    assert r.model==final and r.last_completion.model!=final


def test_late_native_receipt_never_ready_even_when_native_proof_complete(monkeypatch):
    a=q("a");g=goal(a);m=model((obs(a,9),),closed=True);c=Fake()
    original=sc.complete
    def slow(*args,**kwargs):
        result=original(*args,**kwargs);c.n+=100;return result
    monkeypatch.setattr(sc,"complete",slow)
    r=deliberate(m,g,(),ClockLimits(100,1000),now=c.now)
    assert r.status=="exhausted" and r.termination=="budget" and r.projection is None
    assert r.checkpoints[0].native_status=="ready" and not r.checkpoints[0].eligible
    assert r.last_completion is None and r.model==m


def test_zero_negative_clock_limits_fuel_step_reserve_and_outer_native_deadline():
    a=q("a");g=goal(a);empty=model();m=model((obs(a,7),),closed=True)
    for ns in (0,):
        c=Fake();r=deliberate(m,g,(c.work(m),),ClockLimits(ns,100),now=c.now)
        assert r.status=="exhausted" and not r.checkpoints and not c.executed
    with pytest.raises(ValueError):ClockLimits(-1,100)
    with pytest.raises(ValueError):ClockLimits(100,-1)
    with pytest.raises(ValueError):ClockLimits(100,100,reserve_ns=101)
    c=Fake();r=deliberate(empty,g,(c.work(m,operations=100),),ClockLimits(100,10),now=c.now)
    assert r.status=="exhausted" and r.termination=="operations" and not c.executed and r.operations<=10
    c=Fake();r=deliberate(empty,g,(c.work(m),),ClockLimits(100,1000,max_steps=0),now=c.now)
    assert r.termination=="steps" and not c.executed
    c=Fake();r=deliberate(empty,g,(c.work(m),),ClockLimits(100,1000,reserve_ns=100),now=c.now)
    assert r.termination=="reserve" and r.status=="exhausted" and not c.executed
    with thinking.of_a_turn(0) as held:
        c=Fake();r=deliberate(m,g,(),ClockLimits(100,1000),now=c.now)
        assert r.termination=="native_deadline" and held.stopped and r.projection is None
    c=Fake();r=deliberate(m,g,(),ClockLimits(100,1000,native_limits=sc.Limits(max_worlds=0)),now=c.now)
    assert r.status=="exhausted" and r.projection is None


def test_bad_monotonic_and_shared_native_solver_call_cap():
    a=q("a");g=goal(a);empty=model();m=model((obs(a,7),),closed=True)
    c=Fake(12);r=deliberate(empty,g,(c.work(m,-1),),ClockLimits(100,1000),Policy("event"),now=c.now)
    assert r.termination=="clock_invalid" and r.status=="exhausted" and r.projection is None
    c=Fake();r=deliberate(empty,g,(c.work(m),),ClockLimits(100,1000,max_solver_calls=1),now=c.now)
    assert r.termination=="solver_calls" and r.status=="exhausted" and r.solver_calls==1 and not c.executed


def test_new_relevant_producer_changes_adaptive_scope_and_prior_receipt_not_reusable():
    a,b=q("a"),q("b");g=goal(a);empty=model(); f=sc.Formula(a,Tree("x"),(("x",b),),"new producer")
    frame1=model(formulas=(f,));frame2=model((obs(b,4),),(f,),closed=True)
    c=Fake();r=deliberate(empty,g,(c.work(frame1),c.work(frame2)),ClockLimits(100,1000),Policy("adaptive"),now=c.now)
    assert r.status=="ready" and r.projection==(Fraction(4),) and len(r.checkpoints)==3
    assert r.checkpoints[1].reason==r.checkpoints[2].reason=="relevant_change"
    assert not r.last_completion.applies_to(frame1,g)
    assert r.history==(empty,frame1,frame2)
