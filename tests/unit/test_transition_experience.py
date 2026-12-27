from dataclasses import replace

from debilgi.play.experience import Coordinate, Experience
from debilgi.play.palette import Action, ActionSpec, Batch, Grid, Observer

A=Action(41); B=Action(90)
LEGAL=(ActionSpec(A.id),ActionSpec(B.id))
G1=Grid(((0,1,2),(2,0,1),(1,1,0)))
G2=Grid(((2,1,1),(0,2,0),(1,0,2)))
G3=Grid(((1,0,2),(2,2,0),(1,2,1)))


def batch(i,g,session='s',status='NOT_FINISHED',levels=0,frames=None,legal=LEGAL):
    return Batch(session,i,(g,) if frames is None else frames,legal,status,levels,8)


def transform(g):
    # Independent literal expected operation; no call to candidate Formula.
    p={0:2,1:0,2:1}
    return Grid(tuple(tuple(p[x] for x in row[::-1]) for row in g.rows))


def start(e,o,g,session='s',continuation=False):
    assert e.begin(o,batch(0,g,session),world='world',continuation=continuation)=='ready'


def trial(e,o,g,h,*,action=A,session='s',continuation=False):
    start(e,o,g,session,continuation)
    assert e.record(o,action,batch(1,h,session))=='observed'
    return e.observe(o)


def test_composed_geometry_and_palette_acquired_and_heldout_novel_exact():
    e=Experience('world');o=Observer()
    assert trial(e,o,G1,transform(G1))==1
    first=e.predict(G3,A)
    assert first.status in {'hypothesis','ambiguous'} and not any(c.verification for c in first.candidates)
    assert trial(e,o,G2,transform(G2),continuation=True)==1
    p=e.predict(G3,A)
    assert p.status=='validated' and p.grid==transform(G3)
    assert len(e.evidence)==2 and len(p.sources)==2
    c=next(c for c in p.candidates if c.status=='validated' and c.formula.coordinate.kind=='flip_x')
    assert c.formula.palette==((0,2),(1,0),(2,1)) and c.formula.colors==(0,1,2)
    assert c.discovery.attempt==1 and c.verification[0].attempt==2
    assert len(c.verification)==1 and p.grid is not e.evidence[0].after
    # Repeated prediction does not manufacture observations or consume training work.
    used=e.model_work
    assert e.predict(G3,A)==p and e.observe(o)==0 and len(e.evidence)==2 and e.model_work==used
    foreign=Grid(((0,1,9),(2,0,0),(1,2,2)))
    assert e.predict(foreign,A).status=='unknown' and e.predict(foreign,A).grid is None
    assert e.predict(G3,A,levels_completed=1).status=='unknown'
    assert e.predict(G3,Action(41,0,0)).status=='unknown'


def test_repetition_not_novel_validation_and_multiframe_one_sample():
    e=Experience('world');o=Observer()
    start(e,o,G1)
    raw=batch(1,transform(G1),frames=(G2,G3,transform(G1)))
    assert e.record(o,A,raw)=='observed' and e.observe(o)==1
    assert e.evidence[0].transition.response is raw
    assert len(e.evidence[0].transition.adjacent)==3
    assert trial(e,o,G1,transform(G1),continuation=True)==1
    p=e.predict(G1,A)
    assert p.status=='hypothesis'
    assert all(not c.verification for c in p.candidates)
    assert any(c.repeats for c in p.candidates)
    assert e.learn_goal(o)==0 and e.goal_labels==0 and e.goal_unknown==2


def test_contradictory_input_revises_local_context_not_other_action():
    e=Experience('world',max_resets=8);o=Observer()
    trial(e,o,G1,transform(G1));trial(e,o,G2,transform(G2),continuation=True)
    trial(e,o,G1,G1,action=B,continuation=True);trial(e,o,G2,G2,action=B,continuation=True)
    assert e.predict(G3,A).status=='validated' and e.predict(G3,B).grid==G3
    old=e.predict(G3,A)
    trial(e,o,G1,G1,continuation=True)
    p=e.predict(G1,A)
    assert p.status=='ambiguous' and set(p.observed_conflicts)=={G1,transform(G1)} and p.grid is None
    assert any(c.refuted for c in p.candidates) and p.version>old.version
    assert e.predict(G3,B).status=='validated' and e.predict(G3,B).grid==G3
    assert len(e.evidence)==5


def test_novel_counterexample_quarantines_and_does_not_overwrite_prior_sources():
    e=Experience('world');o=Observer()
    trial(e,o,G1,transform(G1));trial(e,o,G2,transform(G2),continuation=True)
    # Different input, different result to all previously validated rules.
    trial(e,o,G3,G3,continuation=True)
    p=e.predict(G3,A)
    assert p.status=='quarantined' and p.grid is None
    assert p.candidates and all(c.refuted for c in p.candidates)
    assert len(e.evidence)==3 and e.evidence[0].after==transform(G1)


def test_explicit_world_reset_namespace_and_attempt_limits():
    e=Experience('world',max_actions=2,max_frames=10,max_resets=1);o=Observer()
    trial(e,o,G1,transform(G1))
    assert e.begin(o,batch(0,G1),world='other',continuation=True)=='different_world'
    assert e.begin(o,batch(0,G1),world='world')=='unconfirmed_continuation'
    # Another object's epoch 1 cannot mint a duplicate receipt namespace.
    assert e.begin(Observer(),batch(0,G2),world='world',continuation=True)=='duplicate_epoch'
    trial(e,o,G2,transform(G2),continuation=True)
    assert len(e.history)==1 and e.history[0].initial.frames==(G1,)
    assert e.actions_used==2 and e.resets_used==1 and e.frames_used==4
    assert e.can_begin(world='world',continuation=True)=='budget'
    assert e.admit(o,A)=='budget' and e.choose(o) is None
    assert Experience('other').predict(G3,A).status=='unknown'


def test_missing_and_bad_public_metadata_never_train_dynamics_or_goals():
    e=Experience('world');o=Observer();start(e,o,G1)
    assert e.missing(o,A)=='unobserved' and e.actions_used==1
    assert e.observe(o)==0 and e.learn_goal(o)==0 and not e.evidence
    start(e,o,G2,continuation=True)
    bad=replace(batch(1,G3,status='WIN'),win_levels=None)
    assert e.record(o,A,bad)=='invalid_response' and o.unaccepted_batch is bad
    assert e.observe(o)==0 and e.learn_goal(o)==0 and e.goal_labels==0
    assert e.actions_used==2 and e.history[0].attempts[0].status=='unobserved'
    assert e.predict(G3,A).status=='unknown'


def test_model_work_and_record_exhaustion_not_false_certificate():
    o=Observer(); e=Experience('world',max_work=1)
    trial(e,o,G1,transform(G1))
    assert e.model_exhausted and e.model_work==0 and e.predict(G3,A).status=='exhausted'
    o=Observer(); e=Experience('world',max_records=1)
    trial(e,o,G1,transform(G1));trial(e,o,G2,transform(G2),continuation=True)
    assert len(e.evidence)==1 and e.model_exhausted and e.predict(G3,A).status=='exhausted'
    assert o.transitions[0].response.frames==(transform(G2),)


def test_total_frame_budget_preserves_raw_overflow_and_reset_receipt():
    e=Experience('world',max_frames=2);o=Observer();start(e,o,G1)
    bad=batch(1,G3,frames=(G2,G3))
    assert e.record(o,A,bad)=='frame_budget' and o.unaccepted_batch is bad and e.actions_used==1
    assert e.frames_used==1 and e.observe(o)==0 and not e.evidence
    e2=Experience('world',max_frames=1);o2=Observer();raw=batch(0,G1,frames=(G1,G2))
    assert e2.begin(o2,raw,world='world')=='frame_budget'
    assert e2.history[-1].initial is raw and e2.frames_used==0
    assert e2.can_begin(world='world',continuation=True)=='budget'


def test_modes_restart_rng_continuity_goal_separation_matched_no_consult():
    es=[Experience('world',seed=29) for _ in range(2)];os=[Observer(),Observer()]
    modes=('restart_safe','learn_only')
    for episode,g in enumerate((G1,G2,G3)):
        chosen=[]
        for e,o,mode in zip(es,os,modes,strict=True):
            start(e,o,g,continuation=bool(episode))
            action=e.choose(o,mode=mode);chosen.append(action)
            assert e.last_decision.mode==mode and all(p.status=='not_consulted' for p in e.last_decision.proposals)
            assert e.record(o,action,batch(1,transform(g)))=='observed'
            if mode=='learn_only':e.observe(o)
            assert e.learn_goal(o)==0
        assert chosen[0]==chosen[1]
    assert not es[0].evidence and len(es[1].evidence)==3 and es[0].goal_labels==es[1].goal_labels==0
    # Explicit goal signal is retained separately and deduplicated across reset.
    e=Experience('world');o=Observer();start(e,o,G1)
    assert e.record(o,A,batch(1,G2,levels=1))=='observed'
    assert e.learn_goal(o)==1 and e.learn_goal(o)==0 and not e.evidence
    start(e,o,G2,continuation=True)
    assert e.goal_labels==1 and e.habits.nodes and not e.evidence


def test_consult_uses_model_projection_and_prediction_cap_fallback():
    e=Experience('world');o=Observer()
    trial(e,o,G1,transform(G1));trial(e,o,G2,transform(G2),continuation=True)
    start(e,o,G1,continuation=True)
    assert e.choose(o,mode='consult')==B  # unexplored opaque action, not a claimed success
    d=e.last_decision
    assert d.reason=='coverage_uncertainty' and len(d.proposals)==2
    pa=next(p for p in d.proposals if p.action==A)
    assert pa.prediction.status=='validated' and pa.prediction.grid==transform(G1)
    assert e.goal_labels==0
    # Same supplied model with compute cap zero does not consult an incomplete prefix.
    tiny=Experience('world',max_prediction_work=0);oo=Observer()
    trial(tiny,oo,G1,transform(G1));start(tiny,oo,G2,continuation=True)
    assert tiny.choose(oo,mode='consult') in (A,B)
    assert tiny.last_decision.reason=='prediction_budget' and tiny.last_decision.prediction_work==0


def test_generic_rectangular_transform_and_palette_no_numeric_order_assumption():
    a=Grid(((15,4,7),(3,7,4)))
    assert Coordinate('rot90').apply(a).rows==((3,15),(7,4),(4,7))
    assert Coordinate('cyclic_shift',1,-1).apply(a).rows==((4,3,7),(7,15,4))
    assert Coordinate('anti_transpose').apply(a).rows==((4,7),(7,4),(3,15))
