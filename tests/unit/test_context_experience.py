from dataclasses import replace

from debilgi.play.context_experience import ContextExperience, LocalPatch
from debilgi.play.experience import Source
from debilgi.play.palette import Action, ActionSpec, Batch, Grid, Observer

CLICK=67; A=Action(41); B=Action(90)
CL=(ActionSpec(CLICK,True),)
NORMAL=(ActionSpec(A.id),ActionSpec(B.id))


def batch(i,g,*,available=NORMAL,session='s',frames=None):
    return Batch(session,i,(g,) if frames is None else frames,available,"NOT_FINISHED",0,9)


def learn(e,o,g,h,action=A,*,available=NORMAL):
    assert e.begin(o,batch(0,g,available=available),world='world',continuation=e._attempt_number>0)=='ready'
    assert e.record(o,action,batch(1,h,available=available))=='observed'
    assert e.observe(o)==1


def edit(grid,x,y,v):
    rows=[list(r) for r in grid.rows];rows[y][x]=v
    return Grid(tuple(tuple(r) for r in rows))


def board(x,y,s,salt=0):
    rows=[[0]*5 for _ in range(4)]
    rows[0][0]=7;rows[3][4]=7
    if salt:rows[3][salt]=7
    rows[y][x]=s
    return Grid(tuple(tuple(r) for r in rows))


def relative_examples():
    return [(board(x,y,s,k),Action(CLICK,x,y),s) for s,x,y,k in (
        (5,0,1,0),(6,0,2,1),(5,2,1,1),(6,2,2,0),(5,1,2,2),(6,1,1,3))]


def test_relative_patch_is_parameterized_not_answer_cache_and_guard_contrast():
    arms={m:(ContextExperience('world',context_mode=m,max_resets=20),Observer()) for m in ('exact','overpool','relational')}
    for g,a,s in relative_examples():
        h=edit(g,a.x+1,a.y,2 if s==5 else 3)
        for e,o in arms.values():learn(e,o,g,h,a,available=CL)
    g=board(3,2,5,1);a=Action(CLICK,3,2);target=edit(g,4,2,2)
    p=arms['relational'][0].predict(g,a)
    assert arms['exact'][0].predict(g,a).status=='unknown'
    assert arms['overpool'][0].predict(g,a).grid is None
    good=[c for c in p.candidates if c.guard.feature=='click_symbol' and c.guard.value==5 and c.status=='validated'
          and isinstance(c.formula,LocalPatch) and c.formula.anchor=='click']
    assert good and good[0].formula.edits==((1,0,0,2),)
    assert good[0].distinctions and good[0].contrast and good[0].verification
    assert good[0].formula.apply(g,a)==target
    assert target in p.alternatives
    assert all(c.discovery not in c.verification for c in good)
    # A provider-defined false guard must not rewrite an unexpected old cell.
    assert good[0].formula.apply(edit(g,4,2,7),a) is None
    assert good[0].formula.apply(g,Action(CLICK,4,2)) is None


def test_click_parameter_transfer_and_whole_grid_projected_input_repeat():
    e=ContextExperience('world',context_mode='overpool',radius=0);o=Observer()
    g=Grid(((0,0,0),(0,0,0),(0,0,0)))
    one,two=Action(CLICK,0,0),Action(CLICK,1,1)
    learn(e,o,g,edit(g,0,0,1),one,available=CL)
    learn(e,o,g,edit(g,1,1,1),two,available=CL)
    p=e.predict(g,Action(CLICK,2,2))
    assert p.model_status=='validated' and p.status=='extrapolation' and p.forecast_grid==edit(g,2,2,1) and p.grid is None
    c=next(c for c in p.candidates if isinstance(c.formula,LocalPatch) and c.formula.anchor=='click')
    assert c.verification and c.distinctions
    # Same exact projected input/event alias repetition does not grow verification.
    learn(e,o,g,edit(g,1,1,1),two,available=CL)
    c2=next(other for other in e.predict(g,Action(CLICK,2,2)).candidates if other.formula==c.formula)
    assert len(c2.verification)==len(c.verification) and c2.repeats


def test_repeated_grid_different_click_does_not_validate_whole_grid_formula():
    e=ContextExperience('world',context_mode='overpool',radius=0);o=Observer()
    g=Grid(((0,1,2),(1,0,1),(2,1,0)))
    for x in (0,1,2):learn(e,o,g,g,Action(CLICK,x,0),available=CL)
    p=e.predict(g,Action(CLICK,0,1))
    assert p.status=='hypothesis' and not p.grid
    assert p.candidates and all(not c.verification and c.repeats for c in p.candidates)
    assert e.discriminating_observations==0


def test_disagreement_selects_actual_separating_observation_and_no_extra_evidence():
    e=ContextExperience('world',context_mode='overpool',radius=0);o=Observer()
    symmetric=Grid(((0,1,0),(2,0,2),(1,2,1)))
    novel=Grid(((0,1,2),(2,0,1),(1,1,0)))
    learn(e,o,symmetric,symmetric)
    assert e.begin(o,batch(0,novel),world='world',continuation=True)=='ready'
    p=e.predict(novel,A)
    assert p.disagreement_pairs>0 and p.status=='ambiguous'
    assert e.choose(o,mode='discriminate')==A
    d=e.last_decision;assert d.reason=='disagreement'
    assert next(q for q in d.proposals if q.action==A).prediction.alternatives==p.alternatives
    assert len(e.evidence)==1
    assert e.record(o,A,batch(1,novel))=='observed' and e.observe(o)==1
    q=e.predict(novel,A)
    assert q.disagreement_pairs==0 and e.discriminating_observations==1
    assert any(c.distinctions for c in q.candidates) and len(e.evidence)==2
    assert e.learn_goal(o)==0 and e.goal_labels==0


def test_undefined_is_not_disagreement_and_novelty_not_a_discriminator():
    e=ContextExperience('world',context_mode='overpool');o=Observer()
    assert e.begin(o,batch(0,Grid(((0,0),(0,0)))),world='world')=='ready'
    a=e.choose(o,mode='discriminate');assert a in (A,B)
    assert e.last_decision.reason=='no_disagreement_native' and all(p.disagreement_pairs==0 for p in e.last_decision.proposals)
    assert e.evidence==()


def test_prior_guard_is_actual_source_and_reset_does_not_inherit_chronology():
    e=ContextExperience('world',context_mode='relational');o=Observer();g=Grid(((0,1),(1,0)))
    assert e.begin(o,batch(0,g),world='world')=='ready'
    changed=edit(g,0,0,1)
    assert e.record(o,B,batch(1,changed))=='observed' and e.observe(o)==1
    s=e.evidence[-1].source
    assert e.record(o,A,batch(2,g))=='observed' and e.observe(o)==1
    r=e.evidence[-1]
    assert r.prior==s and any(k.feature=='prior_change' and k.value==('changed_cells',1) for k in r.guards)
    assert e.predict(changed,A,prior_source=replace(s,world='foreign')).status=='unknown'
    assert e.predict(g,A,prior_source=s).status=='unknown'
    assert e.predict(changed,A,prior_source=s).prior_source==s
    assert e.begin(o,batch(0,changed),world='world',continuation=True)=='ready'
    assert e.record(o,A,batch(1,g))=='observed' and e.observe(o)==1
    assert e.evidence[-1].prior is None and not any(k.feature.startswith('prior_') for k in e.evidence[-1].guards)


def test_conflict_and_raw_preservation_local_action_not_automatic_relearn():
    e=ContextExperience('world',context_mode='overpool',max_resets=8);o=Observer()
    g=Grid(((0,1),(2,0)));h=edit(g,0,0,2)
    learn(e,o,g,h);learn(e,o,g,g,B);learn(e,o,g,g)
    p=e.predict(g,A)
    assert p.status=='ambiguous' and set(p.observed_conflicts)=={g,h}
    assert e.predict(g,B).status!='ambiguous'
    assert len(e.evidence)==3 and len(e.history)==2 and e.evidence[0].after==h and e.evidence[2].after==g
    assert e.observe(o)==0 and e.model_work<=e.max_work


def test_budget_atomic_no_preferred_prefix_and_exact_matched_sampling():
    g=Grid(((0,1,2),(2,1,0)))
    e=ContextExperience('world',max_work=1);o=Observer();learn(e,o,g,g)
    assert e.predict(g,A).status=='exhausted' and len(e.evidence)==1 and e.model_work<=1
    e=ContextExperience('world',context_mode='overpool',max_prediction_work=0);o=Observer();learn(e,o,g,g)
    assert e.begin(o,batch(0,g),world='world',continuation=True)=='ready'
    assert e.choose(o,mode='discriminate') in (A,B) and e.last_decision.reason=='prediction_budget'
    assert e.last_decision.prediction_work==0
    xs=[ContextExperience('world',seed=5,context_mode='relational') for _ in range(2)]
    os=[Observer(),Observer()]
    for x,z in zip(xs,os,strict=True):assert x.begin(z,batch(0,g,available=CL),world='world')=='ready'
    p=xs[0].choose(os[0],mode='restart_safe');q=xs[1].choose(os[1],mode='learn_only')
    assert p==q and [(r.action,r.native_score) for r in xs[0].last_decision.proposals]==[(r.action,r.native_score) for r in xs[1].last_decision.proposals]
    assert len(xs[0].last_decision.proposals)==4 and not xs[0].evidence and not xs[1].evidence


def test_discovery_undefined_outside_not_counted_as_guard_contrast():
    e=ContextExperience('world',context_mode='relational',max_resets=8);o=Observer()
    for x,y,s in ((0,1,5),(2,1,5),(0,2,6),(2,2,6)):
        g=board(x,y,s);a=Action(CLICK,x,y)
        # Different old clicked symbol makes same proposed old-value patch undefined outside.
        learn(e,o,g,edit(g,x,y,2 if s==5 else 3),a,available=CL)
    p=e.predict(board(3,2,5),Action(CLICK,3,2))
    cs=[c for c in p.candidates if c.guard.feature=='click_symbol' and c.guard.value==5 and isinstance(c.formula,LocalPatch) and c.formula.anchor=='click']
    assert cs and all(not c.contrast for c in cs)
    assert all(c.status!='validated' for c in cs)


def test_pre_dispatch_prediction_cap_retains_discarded_prefix_and_no_bias():
    # One bounded model projection can fit, the complete decision cannot.
    models=[ContextExperience('world',seed=97,context_mode='overpool',max_prediction_work=30) for _ in range(2)]
    obs=[Observer(),Observer()]
    g=Grid(((0,1),(2,0)));h=Grid(((2,0),(1,0)))
    for e,o in zip(models,obs,strict=True):
        learn(e,o,g,h);learn(e,o,g,g,B,available=NORMAL)
        assert e.begin(o,batch(0,g),world='world',continuation=True)=='ready'
    a=models[0].choose(obs[0],mode='learn_only');b=models[1].choose(obs[1],mode='discriminate')
    assert a==b and models[1].last_decision.reason=='prediction_budget'
    assert models[1].last_decision.prediction_work<=models[1].max_prediction_work
    assert all(p.prediction is None for p in models[1].last_decision.proposals)
    assert [(p.action,p.native_score) for p in models[0].last_decision.proposals]==[(p.action,p.native_score) for p in models[1].last_decision.proposals]


def test_other_shape_level_world_and_new_patch_palette_are_not_inferred():
    e=ContextExperience('world',context_mode='overpool');o=Observer()
    g=Grid(((0,0,0),(0,0,0)));learn(e,o,g,edit(g,0,0,1),Action(CLICK,0,0),available=CL)
    learn(e,o,g,edit(g,1,0,1),Action(CLICK,1,0),available=CL)
    assert e.predict(g,Action(CLICK,2,0)).forecast_grid==edit(g,2,0,1) and e.predict(g,Action(CLICK,2,0)).grid is None
    assert e.predict(Grid(((0,0),(0,0))),Action(CLICK,0,1)).status=='unknown'
    assert e.predict(g,Action(CLICK,2,0),levels_completed=3).status=='unknown'
    assert e.predict(edit(g,2,0,9),Action(CLICK,2,0)).grid is None
    assert e.begin(o,batch(0,g),world='other',continuation=True)=='different_world'
    assert ContextExperience('other').predict(g,Action(CLICK,2,0)).status=='unknown'
