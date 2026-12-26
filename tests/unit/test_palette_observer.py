"""Neutral synthetic raw observation/action boundary, no real game/oracle."""
import random
from dataclasses import replace

import pytest

from debilgi.play.habits import Habits
from debilgi.play.palette import (
    Action, ActionSpec, Batch, Grid, CellChange, Observer, NativePolicy,
    components, random_action,
)


def grid(*rows):return Grid(tuple(tuple(row) for row in rows))
A=grid((0,1,0),(0,0,1))
B=grid((0,0,0),(0,0,1))
C=grid((0,0,1),(0,0,1))
D=grid((0,1,0),(1,0,0))
LEGAL=(ActionSpec(41),ActionSpec(27,True))


def batch(i,frames=(A,),*,session="episode",available=LEGAL,status="NOT_FINISHED",levels=0,echo=None,elapsed=None):
    return Batch(session,i,frames,available,status,levels,5,echo,elapsed)


def test_grid_exact_palette_coordinates_and_explicit_action_schema():
    rows=[[15,0],[3,15]];g=Grid(rows);rows[0][0]=0
    assert g.rows==((15,0),(3,15)) and g.width==g.height==2
    for bad in ((),((),),((0,),(0,1)),((True,),),((16,),),((-1,),),((1.0,),),((0,)*65,)):
        with pytest.raises((ValueError,TypeError)):Grid(bad)
    with pytest.raises(ValueError):Action(3,0,None)
    with pytest.raises(ValueError):ActionSpec(2,1)
    with pytest.raises(ValueError):Batch("s",0,(g,),(ActionSpec(3),ActionSpec(3,True)))


def test_lossless_multi_frame_one_action_adjacent_and_net_exact_coordinate_order():
    obs=Observer()
    start=batch(0,(A,A),elapsed=19)
    assert obs.begin(start)=="ready" and obs.frame_count==2 and obs.attempted_actions==0
    assert obs.initial_deltas[0].changes==()
    act=Action(41);reply=batch(1,(B,B,C),echo=act,elapsed=777)
    assert obs.admit(act)=="allowed" and obs.attempted_actions==0
    assert obs.record(act,reply)=="observed"
    assert obs.current==reply and obs.attempted_actions==1 and obs.frame_count==5
    t,=obs.transitions
    assert t.before is start and t.response is reply and t.response.host_elapsed_ns==777
    assert [d.changes for d in t.adjacent]==[(CellChange(1,0,1,0),),(),(CellChange(2,0,0,1),)]
    assert t.net.changes==(CellChange(1,0,1,0),CellChange(2,0,0,1))
    assert t.net.before_ref.action_index==0 and t.net.before_ref.frame_index==1
    assert t.net.after_ref.action_index==1 and t.net.after_ref.frame_index==2
    assert all(d.after_ref.action_index==1 for d in t.adjacent)
    assert t.outcome=="unknown"  # pixel change is NOT a positive reward
    assert obs.attempts[0].status=="observed"


def test_illegal_terminal_and_caps_do_not_dispatch_or_mutate():
    obs=Observer(max_actions=1,max_frames=5); assert obs.begin(batch(0))=="ready"
    for bad in (Action(99),Action(41,0,0),Action(27),Action(27,3,0),Action(27,0,2),Action(27,-1,0)):
        assert obs.admit(bad)=="illegal" and obs.record(bad,batch(1))=="illegal"
        assert obs.attempted_actions==0 and obs.current.action_index==0 and not obs.transitions
    action=Action(27,2,1);assert obs.record(action,batch(1,(C,),echo=action))=="observed"
    assert obs.admit(Action(41))=="budget" and obs.missing(Action(41))=="budget"
    assert obs.attempted_actions==1 and obs.frame_count==2
    obs.begin(batch(0,status="WIN",levels=5))
    assert obs.admit(Action(41))=="terminal" and random_action(obs,random.Random(3)) is None
    obs.begin(batch(0,status="GAME_OVER"))
    assert obs.admit(Action(41))=="terminal"


@pytest.mark.parametrize("case",["none","empty","echo","session","index","progress","overflow"])
def test_dispatched_unobserved_or_inconsistent_response_counts_once_blocks_and_preserves_raw(case):
    obs=Observer(max_frames=2);old=batch(0,levels=1);obs.begin(old); act=Action(41)
    reply=None
    if case=="none":expected="unobserved";actual=obs.missing(act)
    else:
        reply={"empty":batch(1,(),levels=1),"echo":batch(1,echo=Action(27,0,0),levels=1),
               "session":batch(1,session="foreign",levels=1),"index":batch(9,levels=1),
               "progress":batch(1,levels=0),"overflow":batch(1,(A,B),levels=1)}[case]
        expected="missing_frames" if case=="empty" else "frame_budget" if case=="overflow" else "invalid_response"
        actual=obs.record(act,reply)
    assert actual==expected and obs.attempted_actions==1 and obs.frame_count==1
    assert obs.current is old and obs.uncertain and obs.unaccepted_batch is reply and not obs.transitions
    assert obs.attempts[-1].response is reply and obs.admit(act)=="unknown"
    assert obs.missing(act)=="unknown" and obs.attempted_actions==1


def test_reset_new_epoch_does_not_reuse_track_or_history_and_metadata_only_reset():
    obs=Observer();obs.begin(batch(0));prev=obs.epoch;obs.record(Action(41),batch(1,(C,)))
    before=obs.transitions[0].source
    assert obs.begin(batch(0,()))=="missing_frames" and obs.uncertain and obs.current is None and obs.initial.frames==()
    assert not obs.transitions and obs.attempted_actions==obs.frame_count==0
    assert obs.begin(batch(0,(A,)))=="ready" and obs.epoch>prev and not obs.transitions
    assert obs.outcomes(A,Action(41)).status=="unknown"
    obs.record(Action(41),batch(1,(C,)))
    assert obs.transitions[0].source!=before and obs.transitions[0].source.action_index==before.action_index


def test_shape_mismatch_is_unknown_delta_not_unchanged_and_retains_frames():
    obs=Observer();obs.begin(batch(0));different=grid((0,1),(0,1))
    assert obs.record(Action(41),batch(1,(different,)))=="observed"
    t=obs.transitions[0]
    assert t.net.changes is None and t.adjacent[0].changes is None and t.response.frames==(different,)


def test_observed_outcomes_preserve_conflict_and_intermediate_vs_net():
    obs=Observer();obs.begin(batch(0));act=Action(41)
    obs.record(act,batch(1,(B,C)))
    obs.record(act,batch(2,(A,)))
    obs.record(act,batch(3,(C,)))  # different trace, same final/net
    summary=obs.outcomes(A,act)
    assert summary.status=="ambiguous" and summary.net_status=="observed_consistent" and len(summary.alternatives)==2
    obs.record(act,batch(4,(A,)))
    obs.record(act,batch(5,(D,)))  # same visible input/action, different final
    summary=obs.outcomes(A,act)
    assert summary.status==summary.net_status=="ambiguous" and len(summary.alternatives)==3
    assert {a.frames[-1] for a in summary.alternatives}=={C,D}
    assert {r.action_index for a in summary.alternatives for r in a.sources}=={1,3,5}


def test_all_components_are_hypotheses_lossless_equal_color_including_background_and_cap():
    g=grid((7,2,7),(7,2,7))
    answer=components(g)
    assert answer.status=="hypotheses" and len(answer.hypotheses)==3
    assert {c.color for c in answer.hypotheses}=={2,7}
    assert sum(len(c.cells) for c in answer.hypotheses)==g.width*g.height
    assert [c.cells for c in answer.hypotheses if c.color==7]==[((0,0),(0,1)),((2,0),(2,1))]
    seen=[c.seen(g) for c in answer.hypotheses]
    assert seen[0].look==seen[2].look and seen[0].look!=seen[1].look and len(seen[0].look)==16
    assert components(g,2).status=="exhausted" and not components(g,2).hypotheses
    recolored=grid((1,15,1),(1,15,1))
    assert [c.cells for c in components(recolored).components]==[c.cells for c in answer.components]


def test_seeded_random_legal_and_coordinate_exact_no_order_semantics():
    obs=Observer();obs.begin(batch(0));rng=random.Random(3)
    choices=[random_action(obs,rng) for _ in range(40)]
    assert all(obs.admit(a)=="allowed" for a in choices)
    assert {a.id for a in choices}=={41,27} and obs.attempted_actions==0
    obs.begin(batch(0,available=tuple(reversed(LEGAL))))
    rng=random.Random(3);assert [random_action(obs,rng) for _ in range(40)]==choices


def test_native_habits_uses_only_public_explicit_observed_outcome_and_epoch_reset(monkeypatch):
    obs=Observer();obs.begin(batch(0));policy=NativePolicy(8);act=Action(41)
    calls=[];old=Habits.hope
    def actual(self,sight,kind,deed,dice=None):calls.append(deed);return old(self,sight,kind,deed,dice)
    monkeypatch.setattr(Habits,"hope",actual)
    proposed=policy.choose(obs,random.Random(8))
    assert obs.admit(proposed)=="allowed" and set(calls)=={"27","41"} and policy.learned_outcomes==0
    obs.record(act,batch(1,(B,C),echo=act));assert policy.learn(obs)==0 and policy.unlabelled_outcomes==1 and not policy.habits.nodes
    obs.record(act,batch(2,(A,),levels=1,echo=act));assert policy.learn(obs)==1 and policy.learned_outcomes==1
    assert policy.learn(obs)==0 and policy.learned_outcomes==1  # same observed action not counted twice
    assert policy.habits.hope("playing","levels:0","41")>policy.habits.hope("playing","levels:0","27")
    obs.record(Action(27,0,0),batch(3,(C,),status="GAME_OVER",levels=1));assert policy.learn(obs)==1
    assert policy.learned_outcomes==2 and policy.choose(obs) is None
    obs.begin(batch(0));assert policy.learn(obs)==0 and policy.learned_outcomes==0 and not policy.habits.nodes
    fresh=Observer();fresh.begin(batch(0))
    assert policy.choose(fresh,random.Random(8)) is not None and not policy.habits.nodes


def test_policy_does_not_learn_from_unobserved_dispatch_and_win_uses_actual_status():
    obs=Observer();p=NativePolicy();obs.begin(batch(0));obs.missing(Action(41));assert p.learn(obs)==0 and p.choose(obs) is None
    obs.begin(batch(0));obs.record(Action(41),batch(1,(A,),status="WIN",levels=5))
    assert p.learn(obs)==1 and obs.transitions[-1].outcome=="win"  # no pixel-change proxy required


def test_contradictory_public_win_metadata_never_becomes_native_reward():
    obs=Observer();p=NativePolicy();obs.begin(batch(0));bad=batch(1,(A,),levels=1,status="WIN")
    assert obs.record(Action(41),bad)=="invalid_response" and obs.unaccepted_batch is bad
    assert obs.uncertain and obs.attempted_actions==1 and not obs.transitions
    assert p.learn(obs)==0 and not p.habits.nodes
    assert obs.begin(batch(0,status="WIN",levels=1))=="invalid_reset"


def test_epoch_threshold_omission_does_not_permit_false_win_or_rewrite():
    obs=Observer();p=NativePolicy();initial=replace(batch(0),win_levels=2)
    assert obs.begin(initial)=="ready" and obs.known_win_levels==2
    false_win=replace(batch(1,status="WIN",levels=0),win_levels=None)
    assert obs.record(Action(41),false_win)=="invalid_response"
    assert obs.unaccepted_batch is false_win and false_win.win_levels is None
    assert obs.current is initial and obs.known_win_levels==2 and obs.attempted_actions==1
    assert p.learn(obs)==0 and not p.habits.nodes
    obs.begin(initial);omitted=replace(batch(1),win_levels=None)
    assert obs.record(Action(41),omitted)=="observed" and obs.current.win_levels is None
    assert obs.known_win_levels==2
    contradicted=replace(batch(2,status="WIN",levels=1),win_levels=1)
    assert obs.record(Action(41),contradicted)=="invalid_response" and obs.unaccepted_batch is contradicted
    assert obs.known_win_levels==2 and obs.attempted_actions==2 and p.learn(obs)==0


def test_existing_threshold_allows_valid_omission_and_new_epoch_clears_raw_custody():
    obs=Observer();p=NativePolicy()
    obs.begin(replace(batch(0),win_levels=2))
    progress=replace(batch(1,levels=1),win_levels=None)
    win=replace(batch(2,levels=2,status="WIN"),win_levels=None)
    assert obs.record(Action(41),progress)=="observed" and obs.current.win_levels is None
    assert obs.record(Action(41),win)=="observed" and obs.current.win_levels is None
    assert obs.known_win_levels==2 and p.learn(obs)==2
    assert obs.begin(replace(batch(0),win_levels=None))=="ready" and obs.known_win_levels is None
    new=replace(batch(1,levels=1),win_levels=3)
    assert obs.record(Action(41),new)=="observed" and obs.known_win_levels==3
    omitted=replace(batch(2,levels=2),win_levels=None)
    assert obs.record(Action(41),omitted)=="observed" and obs.known_win_levels==3
    assert obs.current.win_levels is None and p.learn(obs)==2  # fresh epoch feedback only
