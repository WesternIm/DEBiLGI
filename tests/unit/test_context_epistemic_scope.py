"""Independent invented countermodels, not hidden benchmark cases."""
from dataclasses import replace

from debilgi.play.context_experience import ContextExperience, LocalPatch
from debilgi.play.palette import Action, ActionSpec, Batch, Grid, Observer

A=Action(82); B=Action(19); CLICK=77
LEGAL=(ActionSpec(A.id),ActionSpec(B.id)); CLICKS=(ActionSpec(CLICK,True),)
D=Grid(((0,1,0),(2,0,1),(1,2,1)))
V=Grid(((0,2,1),(1,1,2),(0,1,2)))
H=Grid(((0,1,2),(2,1,0),(2,0,1)))


def edit(g,x,y,v):
    rows=[list(r) for r in g.rows];rows[y][x]=v
    return Grid(tuple(tuple(r) for r in rows))


def batch(i,g,legal=LEGAL,session='s'):
    return Batch(session,i,(g,),legal,'NOT_FINISHED',0,7)


def trial(e,o,g,out,action=A,legal=LEGAL):
    assert e.begin(o,batch(0,g,legal),world='world',continuation=o.epoch>0)=='ready'
    assert e.record(o,action,batch(1,out,legal))=='observed'
    assert e.observe(o)==1


def exact_learner(**kw):
    e=ContextExperience('world',context_mode='exact',max_resets=8,**kw);o=Observer()
    trial(e,o,D,edit(D,0,0,3));trial(e,o,V,edit(V,0,0,3))
    return e,o


def test_indistinguishable_discovery_verification_different_hidden_h_same_forecast_not_truth():
    e,o=exact_learner()
    # Two hypothetical environments are identical on all actually supplied D/V.
    # They may disagree on H because an omitted variable changes the operation.
    h_world_one=edit(H,0,0,3);h_world_two=edit(H,0,0,4)
    p=e.predict(H,A)
    assert p.model_status=='validated' and p.status=='extrapolation'
    assert p.forecast_grid==h_world_one and p.forecast_grid!=h_world_two
    assert p.grid is None and p.conditional_grid is None and p.asserted_grid is None
    assert p.receipt.scope=='historical_and_finite_model_only' and p.receipt.forecast==p.forecast_grid
    assert not p.receipt.observed and not any(c.exact_projected_verification for c in p.receipt.supports)
    assert p.receipt.snapshot_sources==tuple(r.source for r in e.evidence) and e.scope_current(p.receipt)
    assert len(e.evidence)==2  # countermodel construction/inference creates no data


def test_exact_verified_historical_support_is_not_guaranteed_future_and_raw_observation_retrievable():
    e,o=exact_learner()
    p=e.predict(V,A)
    assert p.status=='supported_conditional' and p.model_status=='validated'
    assert p.grid==p.forecast_grid==edit(V,0,0,3) and p.asserted_grid is None
    assert p.receipt.scope=='historical_and_finite_model_only' and p.receipt.prior_scope=='no_prior_reference_supplied'
    witness=p.receipt.observed[0]
    assert witness.prior_relation=='historical_initial' and e.observed(witness.source).after==p.grid
    assert any(witness.source in c.exact_raw_verification for c in p.receipt.supports)
    assert all(set(c.exact_raw_verification)<=set(c.exact_projected_verification)<=set(c.verification) for c in p.receipt.supports)
    # An actual different outcome at the same public input refutes sufficiency.
    trial(e,o,V,edit(V,0,0,4));now=e.predict(V,A)
    assert not e.scope_current(p.receipt) and now.status=='ambiguous' and now.asserted_grid is None
    assert set(now.observed_conflicts)=={edit(V,0,0,3),edit(V,0,0,4)}
    assert e.observed(witness.source).after==edit(V,0,0,3) and len(e.evidence)==3


def test_whole_grid_same_projected_v_changed_click_raw_input_not_exact_scope():
    e=ContextExperience('world',context_mode='overpool',radius=0,max_patch_cells=0);o=Observer()
    symmetric=Grid(((0,1,0),(2,0,2),(1,2,1)))
    v=Grid(((0,1,2),(2,0,1),(1,1,0)))
    flip=lambda g:Grid(tuple(row[::-1] for row in g.rows))
    a,b=Action(CLICK,0,0),Action(CLICK,1,1)
    trial(e,o,symmetric,flip(symmetric),a,CLICKS);trial(e,o,v,flip(v),b,CLICKS)
    exact=e.predict(v,b);projected=e.predict(v,Action(CLICK,2,2))
    assert exact.status=='supported_conditional' and exact.forecast_grid==flip(v)
    assert projected.status=='projected_support' and projected.model_status=='validated'
    assert projected.forecast_grid==exact.forecast_grid and projected.grid is None and projected.asserted_grid is None
    assert not projected.receipt.observed and any(c.exact_projected_verification for c in projected.receipt.supports)
    assert all(not c.exact_raw_verification for c in projected.receipt.supports)


def test_scope_budget_never_promotes_and_does_not_alter_forecasts_or_scoring():
    x,ox=exact_learner(max_scope_work=0,seed=17);y,oy=exact_learner(seed=17)
    px=x.predict(V,A);py=y.predict(V,A)
    assert px.status=='scope_unknown' and px.receipt is None and px.scope_work==0
    assert py.status=='supported_conditional' and px.model_status==py.model_status=='validated'
    assert px.forecast_grid==py.forecast_grid and px.work==py.work and px.disagreement_pairs==py.disagreement_pairs
    assert px.grid is None and px.asserted_grid is None and py.asserted_grid is None
    for e,o in ((x,ox),(y,oy)):assert e.begin(o,batch(0,H),world='world',continuation=True)=='ready'
    for mode in ('coverage','discriminate'):
        assert x.choose(ox,mode=mode)==y.choose(oy,mode=mode)
        a,b=x.last_decision,y.last_decision
        assert a.reason==b.reason and a.prediction_work==b.prediction_work
        assert [(p.action,p.native_score,p.information_priority,p.disagreement_pairs,p.prediction.model_status,p.prediction.forecast_grid) for p in a.proposals]==[(p.action,p.native_score,p.information_priority,p.disagreement_pairs,p.prediction.model_status,p.prediction.forecast_grid) for p in b.proposals]
        assert a.scope_work==0 and b.scope_work>0


def test_same_projected_v_prior_source_unbound_is_not_exact_raw_receipt():
    e=ContextExperience('world',context_mode='overpool',max_resets=8);o=Observer()
    trial(e,o,D,edit(D,0,0,3))
    assert e.begin(o,batch(0,D),world='world',continuation=True)=='ready'
    assert e.record(o,B,batch(1,V))=='observed' and e.observe(o)==1
    prior=e.evidence[-1].source
    assert e.record(o,A,batch(2,edit(V,0,0,3)))=='observed' and e.observe(o)==1
    p=e.predict(V,A)
    assert p.model_status=='validated' and p.status=='projected_support' and p.grid is None
    assert p.receipt.observed[0].prior==prior and p.receipt.observed[0].prior_relation=='prior_unbound'
    q=e.predict(V,A,prior_source=prior)
    assert q.status=='supported_conditional' and q.receipt.prior_scope=='actual_reference_supplied' and q.asserted_grid is None
    assert not e.scope_current(replace(q.receipt,world='other'))
    bad=e.predict(V,A,prior_source=replace(prior,world='other'))
    assert bad.status=='projected_support' and bad.receipt.prior_scope=='unverified_reference_ignored' and bad.grid is None
