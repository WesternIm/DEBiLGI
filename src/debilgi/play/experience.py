"""Bounded offline action experience over the *public* palette observer.

A model is an inspectable conditional hypothesis of a next visible grid, not
an object identity, hidden transition oracle, causal proof or goal reward.
The finite coordinate operations below are supplied engineering primitives;
which operation and palette substitution fit actual observations is acquired.
World identity and restart continuity are trusted, explicit host metadata.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from typing import Literal

from debilgi.play.habits import Habits
from debilgi.play.palette import (Action, Attempt, Batch, FrameRef, Grid, Observer,
                                  Transition, _action, _integer, _legal)


@dataclass(frozen=True, slots=True)
class Source:
    world: str
    attempt: int
    frame: FrameRef


@dataclass(frozen=True, slots=True)
class Coordinate:
    kind: str
    dx: int = 0
    dy: int = 0

    def apply(self, grid: Grid) -> Grid:
        rows = grid.rows
        if self.kind == "identity":
            return grid
        if self.kind == "flip_x":
            return Grid(tuple(row[::-1] for row in rows))
        if self.kind == "flip_y":
            return Grid(rows[::-1])
        if self.kind == "rot180":
            return Grid(tuple(row[::-1] for row in rows[::-1]))
        if self.kind in {"transpose", "rot90", "rot270", "anti_transpose"}:
            out = tuple(zip(*rows, strict=True))
            if self.kind in {"rot90", "anti_transpose"}:
                out = tuple(row[::-1] for row in out)
            if self.kind in {"rot270", "anti_transpose"}:
                out = out[::-1]
            return Grid(out)
        if self.kind == "cyclic_shift":
            # One supplied exact mathematical permutation, never assumed to be
            # a physical displacement or a boundary condition of the world.
            w, h = grid.width, grid.height
            return Grid(tuple(tuple(rows[(y-self.dy) % h][(x-self.dx) % w]
                                    for x in range(w)) for y in range(h)))
        raise ValueError("Unknown coordinate primitive")


@dataclass(frozen=True, slots=True)
class Formula:
    coordinate: Coordinate
    palette: tuple[tuple[int, int], ...] | None  # None: supplied identity on guarded domain
    colors: tuple[int, ...]  # observed discovery alphabet; no extrapolation to new IDs

    def apply(self, grid: Grid) -> Grid | None:
        if any(v not in self.colors for row in grid.rows for v in row):
            return None
        moved = self.coordinate.apply(grid)
        if self.palette is None:
            return moved
        rule = dict(self.palette)
        if any(v not in rule for row in moved.rows for v in row):
            return None  # partial function; never invent an unfamiliar mapping
        return Grid(tuple(tuple(rule[v] for v in row) for row in moved.rows))


def _infer(coordinate: Coordinate, before: Grid, after: Grid) -> Formula | None:
    moved = coordinate.apply(before)
    if (moved.width, moved.height) != (after.width, after.height):
        return None
    choices: dict[int, int] = {}
    for ra, rb in zip(moved.rows, after.rows, strict=True):
        for a, b in zip(ra, rb, strict=True):
            if a in choices and choices[a] != b:
                return None
            choices[a] = b
    # Identity is an explicitly supplied operator hypothesis, not an inferred
    # numeric relationship between palette IDs. Its support is finite too.
    return Formula(coordinate, None if all(a == b for a,b in choices.items()) else tuple(sorted(choices.items())),
                   tuple(sorted(choices)))


def _coordinates(radius: int) -> tuple[Coordinate, ...]:
    return (*(Coordinate(k) for k in ("identity", "flip_x", "flip_y", "rot180",
                                     "transpose", "rot90", "rot270", "anti_transpose")),
            *(Coordinate("cyclic_shift", x, y) for y in range(-radius,radius+1)
              for x in range(-radius,radius+1) if x or y))


@dataclass(frozen=True, slots=True)
class Candidate:
    formula: Formula
    discovery: Source
    verification: tuple[Source, ...] = ()
    repeats: tuple[Source, ...] = ()
    unresolved: tuple[Source, ...] = ()
    refuted: tuple[Source, ...] = ()

    @property
    def status(self) -> str:
        return "refuted" if self.refuted else "validated" if self.verification else "hypothesis"


@dataclass(frozen=True, slots=True)
class Context:
    action: Action  # opaque ID and exact optional coordinates; no click generalization
    levels_completed: int
    shape: tuple[int, int]

    @classmethod
    def of(cls, grid: Grid, action: Action, level: int):
        return cls(action, level, (grid.width,grid.height))


@dataclass(frozen=True, slots=True)
class Evidence:
    source: Source
    context: Context
    before: Grid
    after: Grid
    transition: Transition


@dataclass(slots=True)
class _Model:
    records: list[Evidence] = field(default_factory=list)
    candidates: tuple[Candidate, ...] = ()
    exhausted: bool = False
    disputed: bool = False


@dataclass(frozen=True, slots=True)
class Prediction:
    status: Literal["unknown", "hypothesis", "validated", "ambiguous", "conditional", "quarantined", "exhausted"]
    alternatives: tuple[Grid, ...] = ()
    candidates: tuple[Candidate, ...] = ()
    sources: tuple[Source, ...] = ()
    version: int = 0
    observed_conflicts: tuple[Grid, ...] = ()  # raw competing observations, not predicted alternatives
    work: int = 0  # charged cells in bounded candidate evaluation, not elapsed time

    @property
    def grid(self) -> Grid | None:
        return self.alternatives[0] if self.status in {"validated", "hypothesis"} and len(self.alternatives)==1 else None


@dataclass(frozen=True, slots=True)
class AttemptHistory:
    number: int
    initial: Batch | None
    attempts: tuple[Attempt, ...]
    transitions: tuple[Transition, ...]
    frames: int


@dataclass(frozen=True, slots=True)
class Proposal:
    action: Action
    status: str
    alternatives: int
    observations: int
    novel: bool | None
    information_priority: tuple[int, int, int, int, int]
    native_score: float
    prediction: Prediction | None = None  # inspect the exact pre-dispatch model projection


@dataclass(frozen=True, slots=True)
class Decision:
    mode: str
    chosen: Action | None
    proposals: tuple[Proposal, ...]
    reason: str
    prediction_work: int = 0


class Experience:
    """An explicit *same-world* scope separate from ephemeral Observer epochs.

    Use can_begin/admit before actual host reset/dispatch, begin/record/missing
    afterwards. Host must supply genuine session IDs, world continuity, raw
    public batches and global wall-time deadline. No authentication of host or
    statistical independence from source IDs, no reset inference from pixels.
    Accepted model observations are replayed at most once. Invalid, missing,
    over-budget responses remain raw attempts, not transitions/goal outcomes.
    """
    def __init__(self, world: str, seed: int=0, *, max_actions: int=128, max_frames: int=512,
                 max_resets: int=4, max_records: int=128, radius: int=1, max_work: int=2_000_000,
                 max_prediction_work: int=131_072):
        if type(world) is not str or not world:
            raise ValueError("Explicit world identity required")
        self._world = world
        for v, k in ((max_actions,"actions"),(max_frames,"frames"),(max_resets,"resets"),
                     (max_records,"records"),(max_work,"work"),(max_prediction_work,"prediction work"),(radius,"radius")):
            _integer(v,k)
        if radius > 4:
            raise ValueError("Bounded supplied coordinate vocabulary: radius <= 4")
        self.max_actions,self.max_frames,self.max_resets = max_actions,max_frames,max_resets
        self.max_records,self.max_work,self.max_prediction_work = max_records,max_work,max_prediction_work
        self.coordinates = _coordinates(radius)
        self._rng=random.Random(seed)
        self.habits=Habits()
        self._observer: Observer | None=None
        self._epoch: int | None=None
        self._attempt_number=0
        self._epochs:set[tuple[str,int]]=set()
        self._history:list[AttemptHistory]=[]
        self._evidence:list[Evidence]=[]
        self._models:dict[Context,_Model]={}
        self._model_seen:set[Source]=set()
        self._goal_seen:set[Source]=set()
        self.model_work=0
        self.goal_labels=0
        self.goal_unknown=0
        self.model_exhausted=False
        self._reset_blocked=False
        self.last_decision:Decision | None=None

    @property
    def world(self): return self._world
    @property
    def history(self): return tuple(self._history)
    @property
    def evidence(self): return tuple(self._evidence)
    @property
    def resets_used(self): return max(0,self._attempt_number-1)
    @property
    def actions_used(self):
        return sum(len(a.attempts) for a in self._history)+(self._observer.attempted_actions if self._observer else 0)
    @property
    def frames_used(self):
        return sum(a.frames for a in self._history)+(self._observer.frame_count if self._observer else 0)

    def _active(self, observer: Observer) -> bool:
        return observer is self._observer and observer.epoch==self._epoch

    def can_begin(self, *, world: str, continuation: bool=False) -> str:
        if type(continuation) is not bool:
            return "unconfirmed_continuation"
        if world!=self.world:
            return "different_world"
        if bool(self._attempt_number)!=continuation:
            return "unconfirmed_continuation"
        if self._observer is not None and not self._active(self._observer):
            return "unbound_epoch"
        if self._attempt_number and (self.resets_used>=self.max_resets or self.actions_used>=self.max_actions):
            return "budget"
        if self._reset_blocked or self.frames_used>=self.max_frames:
            return "budget"
        return "allowed"

    def begin(self, observer: Observer, initial: Batch, *, world: str, continuation: bool=False) -> str:
        status=self.can_begin(world=world,continuation=continuation)
        if status!="allowed": return status
        if type(observer) is not Observer or type(initial) is not Batch:
            raise ValueError("Native Observer and exact public Batch required")
        epoch=(initial.session,observer.epoch+1)
        if epoch in self._epochs:
            return "duplicate_epoch"  # raw FrameRef namespace must not be reused
        overflow=self.frames_used+len(initial.frames)>self.max_frames
        if self._observer is not None:
            self._goal_learning(self._observer)
            old=self._observer
            self._history.append(AttemptHistory(self._attempt_number,old.initial,old.attempts,old.transitions,old.frame_count))
        self._attempt_number+=1
        self._epochs.add(epoch)
        if overflow:
            # One actual reset was received over the global processing cap.
            # Preserve its raw initial batch without processing any frames.
            self._history.append(AttemptHistory(self._attempt_number,initial,(),(),0))
            self._observer=self._epoch=None
            self._reset_blocked=True
            self.last_decision=None
            return "frame_budget"
        self._observer=observer
        answer=observer.begin(initial)
        self._epoch=observer.epoch
        self.last_decision=None
        return answer

    def admit(self, observer: Observer, action: Action) -> str:
        if not self._active(observer): return "unbound_epoch"
        if self.actions_used>=self.max_actions or self.frames_used>=self.max_frames:
            return "budget"
        return observer.admit(action)

    def record(self, observer: Observer, action: Action, batch: Batch) -> str:
        status=self.admit(observer,action)
        if status!="allowed": return status
        if type(batch) is not Batch: raise ValueError("Typed actual response required")
        if self.frames_used+len(batch.frames)>self.max_frames:
            # Reuse the native fail-closed receipt path, keep all raw frames and
            # count this dispatched action once, never process a partial batch.
            return observer._unobserved(action,"frame_budget","Experience-wide frame budget",batch)
        return observer.record(action,batch)

    def missing(self, observer: Observer, action: Action) -> str:
        status=self.admit(observer,action)
        return observer.missing(action) if status=="allowed" else status

    def _source(self, n: int, t: Transition) -> Source:
        return Source(self.world,n,t.source)

    def learn_goal(self, observer: Observer) -> int:
        before=self.goal_labels
        self._goal_learning(observer)
        return self.goal_labels-before

    def _goal_learning(self, observer: Observer) -> None:
        if not self._active(observer) or self.actions_used>self.max_actions or self.frames_used>self.max_frames: return
        for t in observer.transitions:
            source=self._source(self._attempt_number,t)
            if source in self._goal_seen: continue
            self._goal_seen.add(source)
            if t.outcome=="unknown":
                self.goal_unknown+=1
                continue
            self.habits.learn("playing","levels:"+str(t.before.levels_completed),str(t.action.id),
                              t.outcome in {"win","progress"},1.0)
            self.goal_labels+=1

    def _observe_one(self, n: int, t: Transition) -> bool:
        source=self._source(n,t)
        if source in self._model_seen: return False
        before,after=t.before.frames[-1],t.response.frames[-1]
        context=Context.of(before,t.action,t.before.levels_completed)
        if len(self._evidence)>=self.max_records:
            self.model_exhausted=True
            self._model_seen.add(source)
            self._models.setdefault(context,_Model()).exhausted=True
            return False
        e=Evidence(source,context,before,after,t)
        self._model_seen.add(source)
        self._evidence.append(e)
        m=self._models.setdefault(context,_Model())
        already=bool(m.records)
        m.disputed |= any(old.before==before and old.after!=after for old in m.records)
        novel=not any(old.before==before for old in m.records)
        m.records.append(e)
        if m.exhausted: return True
        count=sum(not c.refuted for c in m.candidates) if already else len(self.coordinates)
        work=count*before.width*before.height
        if self.model_work+work>self.max_work:
            m.exhausted=self.model_exhausted=True
            return True  # raw evidence retained; incomplete review cannot certify
        self.model_work+=work
        if not already:
            m.candidates=tuple(Candidate(f,source) for co in self.coordinates
                               if (f:=_infer(co,before,after)) is not None)
            return True
        revised=[]
        for c in m.candidates:
            if c.refuted:
                revised.append(c)
                continue
            got=c.formula.apply(before)
            if got is None:
                revised.append(replace(c,unresolved=(*c.unresolved,source)))
            elif got!=after:
                revised.append(replace(c,refuted=(*c.refuted,source)))
            elif novel:
                # Complete frozen formula predicted an actually observed new
                # input before any update; no map extension on verification.
                revised.append(replace(c,verification=(*c.verification,source)))
            else:
                revised.append(replace(c,repeats=(*c.repeats,source)))
        m.candidates=tuple(revised)
        return True

    def observe(self, observer: Observer) -> int:
        if not self._active(observer): return 0
        if self.actions_used>self.max_actions or self.frames_used>self.max_frames:
            # A caller bypassed the host wrapper; do not train from over-cap receipts.
            self.model_exhausted=True
            return 0
        count=0
        for a in self._history:
            for t in a.transitions: count+=self._observe_one(a.number,t)
        for t in observer.transitions: count+=self._observe_one(self._attempt_number,t)
        return count

    def predict(self, grid: Grid, action: Action, *, levels_completed: int=0) -> Prediction:
        if type(grid) is not Grid or type(action) is not Action:
            raise ValueError("Typed exact grid and opaque action required")
        _integer(levels_completed,"public levels")
        m=self._models.get(Context.of(grid,action,levels_completed))
        if m is None: return Prediction("exhausted" if self.model_exhausted else "unknown")
        src=tuple(e.source for e in m.records)
        active=tuple(c for c in m.candidates if not c.refuted)
        work=len(active)*grid.width*grid.height
        base=dict(candidates=m.candidates,sources=src,version=len(src))
        if m.disputed:
            observed=tuple(dict.fromkeys(e.after for e in m.records if e.before==grid))
            return Prediction("ambiguous",observed_conflicts=observed if len(observed)>1 else (),**base)
        if m.exhausted or work>self.max_prediction_work: return Prediction("exhausted",**base)
        if not active: return Prediction("quarantined" if m.candidates else "unknown",**base)
        predicted=tuple(c.formula.apply(grid) for c in active)
        results=tuple(dict.fromkeys(g for g in predicted if g is not None))
        if len(results)>1: status="ambiguous"
        elif not results: status="unknown"
        elif any(g is None for g in predicted): status="conditional"
        elif any(c.verification for c in active): status="validated"
        else: status="hypothesis"
        return Prediction(status,results,**base,work=work)

    def choose(self, observer: Observer, *, mode: str="consult") -> Action | None:
        if mode not in {"restart_safe","learn_only","consult"}:
            raise ValueError("Unknown comparison arm")
        if not self._active(observer): return None
        if mode!="restart_safe": self.observe(observer)
        self._goal_learning(observer)
        allowed=[]
        for spec in _legal(observer):
            seed=Action(spec.id,0,0) if spec.click else Action(spec.id)
            if self.admit(observer,seed)=="allowed": allowed.append(spec)
        if not allowed:
            self.last_decision=Decision(mode,None,(),"no_legal_action_or_budget")
            return None
        batch=observer.current
        grid=batch.frames[-1]
        proposals=[]
        total_work=0
        sampled=[(_action(spec,grid,self._rng),
                  self.habits.hope("playing","levels:"+str(batch.levels_completed),str(spec.id),self._rng))
                 for spec in allowed]
        consult=mode=="consult"
        if consult:
            candidate_work=sum(sum(not c.refuted for c in m.candidates)*grid.width*grid.height
                               for action,_ in sampled
                               if (m:=self._models.get(Context.of(grid,action,batch.levels_completed))) is not None
                               and not m.exhausted and not m.disputed)
            consult=candidate_work<=self.max_prediction_work
        known={g for e in self._evidence for g in (e.before,e.after)} if consult else set()
        for action,native in sampled:
            if consult:
                m=self._models.get(Context.of(grid,action,batch.levels_completed))
                p=self.predict(grid,action,levels_completed=batch.levels_completed)
                total_work+=p.work
                count=len(m.records) if m else 0
                novel=not any(e.before==grid for e in m.records) if m else True
                # Coverage/uncertainty heuristic, not entropy or goal value.
                # Prefer acquiring discriminating/novel input coverage, then
                # other unknown projections, then fewer actual observations.
                priority=(int(novel),int(any(g not in known for g in p.alternatives)),
                          max(0,len(p.alternatives)-1),int(p.status!="validated"),-count)
                proposals.append(Proposal(action,p.status,len(p.alternatives),count,novel,priority,native,p))
            else:
                proposals.append(Proposal(action,"not_consulted",0,0,None,(0,0,0,0,0),native))
        selected=max(proposals,key=lambda p:(p.information_priority,p.native_score))
        self.last_decision=Decision(mode,selected.action,tuple(proposals),"coverage_uncertainty" if consult else "prediction_budget" if mode=="consult" else "native_habits",total_work)
        return selected.action
