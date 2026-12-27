"""Offline experiment: acquire conditional visible transitions and try discriminators.

The bounded feature/operation grammar is supplied, not acquired from nothing.
Exact pixels, action IDs, public level and world/attempt custody stay native.
No goal, hidden identity, simulator, reward for pixel changes, or game rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections import Counter
from typing import Hashable

from debilgi.play.experience import (Context, Evidence, Experience, Formula, Source,
                                     _infer)
from debilgi.play.palette import Action, Grid, Observer, Transition, _integer, _legal


class _Limit(Exception):
    pass


@dataclass(slots=True)
class _Work:
    limit: int
    used: int=0
    extraction: int=0

    def spend(self, amount: int, *, feature: bool=False):
        if self.used+amount>self.limit:
            raise _Limit
        self.used+=amount
        if feature: self.extraction+=amount


@dataclass(frozen=True, slots=True)
class LocalPatch:
    """Learned sparse exact edit: fixed origin or parameterized click anchor.

    Each old value is an exact precondition; other cells are copied by this
    candidate, which is checked against the *entire* actual final frame.
    """
    anchor: str
    edits: tuple[tuple[int,int,int,int], ...]  # ordered dx,dy,old,new

    def __post_init__(self):
        object.__setattr__(self,"edits",tuple(tuple(e) for e in self.edits))
        if self.anchor not in {"origin","click"} or any(
            len(e)!=4 or any(type(v) is not int for v in e) or not 0<=e[2]<16 or not 0<=e[3]<16
            or e[2]==e[3] for e in self.edits
        ) or len({e[:2] for e in self.edits})!=len(self.edits):
            raise ValueError("Exact ordered, noncontradictory local edits required")

    def apply(self, grid: Grid, action: Action) -> Grid | None:
        if self.anchor=="click":
            if action.x is None or not (0<=action.x<grid.width and 0<=action.y<grid.height):return None
            x,y=action.x,action.y
        else:
            x=y=0
        for dx,dy,old,_ in self.edits:
            a,b=x+dx,y+dy
            if not (0<=a<grid.width and 0<=b<grid.height) or grid.rows[b][a]!=old:return None
        rows=[list(row) for row in grid.rows]
        for dx,dy,_,new in self.edits:rows[y+dy][x+dx]=new
        return Grid(tuple(tuple(row) for row in rows))


Operation=Formula | LocalPatch


@dataclass(frozen=True, slots=True)
class Guard:
    feature: str
    value: Hashable


@dataclass(frozen=True, slots=True)
class Base:
    action_id: int
    click: bool
    level: int
    shape: tuple[int,int]

    @classmethod
    def of(cls,grid,action,level):return cls(action.id,action.x is not None,level,(grid.width,grid.height))


@dataclass(frozen=True, slots=True)
class ContextEvidence(Evidence):
    base: Base
    guards: tuple[Guard,...]
    prior: Source | None=None


@dataclass(frozen=True, slots=True)
class Distinction:
    source: Source
    rivals: tuple[Operation,...]  # complete rival projections differed from actual output


@dataclass(frozen=True, slots=True)
class ContextCandidate:
    """Finite observational model evidence, including local refutations.

    status is NOT a guaranteed next state, even when validated on V.
    """
    guard: Guard
    formula: Operation
    discovery: Source
    initial_options: int
    verification: tuple[Source,...]=()
    distinctions: tuple[Distinction,...]=()
    repeats: tuple[Source,...]=()
    unresolved: tuple[Source,...]=()
    refuted: tuple[Source,...]=()
    contrast: tuple[Source,...]=()

    @property
    def status(self):
        if self.refuted:return "refuted"
        if not self.verification:return "hypothesis"
        if self.initial_options>1 and not self.distinctions:return "agreement"
        if self.guard.feature not in {"all","exact"} and not self.contrast:return "unverified_guard"
        return "validated"


@dataclass(frozen=True, slots=True)
class _Bucket:
    records: tuple[ContextEvidence,...]
    candidates: tuple[ContextCandidate,...]


@dataclass(frozen=True, slots=True)
class ObservedWitness:
    source: Source
    after: Grid
    prior: Source | None
    prior_relation: str  # exact known reference, no-prior match, or different/unbound


@dataclass(frozen=True, slots=True)
class CandidateSupport:
    guard: Guard
    formula: Operation
    discovery: Source
    verification: tuple[Source,...]
    distinction_sources: tuple[Source,...]
    contrast: tuple[Source,...]
    exact_projected_verification: tuple[Source,...]
    exact_raw_verification: tuple[Source,...]


@dataclass(frozen=True, slots=True)
class ScopeReceipt:
    """Historical support for a finite, supplied model, never world closure.

    Even exact raw inputs and prior references may omit latent variables. A
    receipt describes admitted observations, not sufficient causal conditions
    or permission to assert the next actual state. The exact query is bound.
    """
    world: str
    context_mode: str
    base: Base
    version: int
    snapshot_sources: tuple[Source,...]
    grid: Grid
    action: Action
    prior_source: Source | None
    guards: tuple[Guard,...]
    model_status: str
    forecast: Grid | None
    observed: tuple[ObservedWitness,...]
    supports: tuple[CandidateSupport,...]
    prior_scope: str
    # There is intentionally no externally asserted deterministic world result.
    scope: str="historical_and_finite_model_only"


@dataclass(frozen=True, slots=True)
class ContextPrediction:
    status: str
    alternatives: tuple[Grid,...]=()
    candidates: tuple[ContextCandidate,...]=()
    sources: tuple[Source,...]=()
    version: int=0
    observed_conflicts: tuple[Grid,...]=()
    work: int=0
    extraction_work: int=0
    disagreement_pairs: int=0  # unordered pairs of DISTINCT defined output classes
    defined_hypotheses: int=0
    guards: tuple[Guard,...]=()
    unseen_guards: tuple[Guard,...]=()
    unresolved_hypotheses: int=0
    prior_source: Source | None=None
    model_status: str=""  # exact pre-scope finite-model classification
    receipt: ScopeReceipt | None=None
    scope_work: int=0

    def __post_init__(self):
        if not self.model_status:object.__setattr__(self,"model_status",self.status)

    @property
    def forecast_grid(self):
        """Any unique computed alternative, irrespective of its uncertainty.

        This is the value to score as a *forecast* in independent tests, even
        where historically unsupported or contradicted. Never an assertion.
        """
        return self.alternatives[0] if len(self.alternatives)==1 else None

    @property
    def conditional_grid(self):
        return self.forecast_grid if self.status=="supported_conditional" else None

    @property
    def grid(self):
        """Compatibility alias: only exact historically supported conditional.

        For forecasts use forecast_grid. Neither property guarantees the next
        actual response. All finite models can omit a latent variable.
        """
        return self.conditional_grid

    @property
    def asserted_grid(self):return None


@dataclass(frozen=True, slots=True)
class ContextProposal:
    action: Action
    status: str
    alternatives: int
    observations: int
    novel: bool | None
    information_priority: tuple[int,...]
    native_score: float
    prediction: ContextPrediction | None=None
    disagreement_pairs: int=0


@dataclass(frozen=True, slots=True)
class ContextDecision:
    mode: str
    chosen: Action | None
    proposals: tuple[ContextProposal,...]
    reason: str
    prediction_work: int=0
    extraction_work: int=0
    reviewed_prefix: tuple[ContextProposal,...]=()  # discarded for selection on budget
    scope_work: int=0  # separate bounded evidence receipt, never selection fuel


class ContextExperience(Experience):
    """Same native observer/custody; comparative context grammar + active query.

    exact: literal optional coordinates; overpool: no click context; relational:
    finite supplied descriptors, with actual outside contrast needed to validate
    a data-dependent guard (undefined does not count as contrast). Internally a
    model remains scoped to exact action ID, click-vs-not, level, input shape.
    No cross-world pooling, no unobserved temporal inference.
    """
    def __init__(self,world: str,seed: int=0,*,context_mode: str="relational",click_samples: int=4,
                 max_patch_cells: int=16,max_proposals: int=96,max_scope_work: int=131_072,**kwargs):
        super().__init__(world,seed,**kwargs)
        if context_mode not in {"exact","overpool","relational"}:raise ValueError("Unknown context arm")
        for n,v in (("click samples",click_samples),("patch size",max_patch_cells),("proposals",max_proposals),("scope work",max_scope_work)):
            _integer(v,n)
        if not click_samples or not max_proposals or max_patch_cells>64:raise ValueError("Bounded positive sampling / patch <=64")
        self.context_mode=context_mode
        self.click_samples,self.max_patch_cells,self.max_proposals=click_samples,max_patch_cells,max_proposals
        self.max_scope_work=max_scope_work
        self._groups: dict[tuple[Base,Guard],_Bucket]={}
        self._by_base: dict[Base,list[ContextEvidence]]={}
        self._by_source: dict[Source,ContextEvidence]={}
        self._last_by_attempt: dict[int,ContextEvidence]={}
        self._exhausted_bases:set[Base]=set()
        self.extraction_work=0
        self.discriminating_observations=0
        self.guard_contrasts=0

    @staticmethod
    def _pattern(grid,x,y,work):
        # Ordered 3x3 equality partition, canonical names are first occurrence;
        # -1 denotes an absent neighbour, not a palette symbol.
        values={};out=[]
        work.spend(9,feature=True)
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                a,b=x+dx,y+dy
                if not (0<=a<grid.width and 0<=b<grid.height):out.append(-1);continue
                v=grid.rows[b][a]
                out.append(values.setdefault(v,len(values)))
        return tuple(out)

    def _guards(self,grid,action,prior: ContextEvidence | None,work: _Work):
        work.spend(1,feature=True)
        if self.context_mode=="exact":return (Guard("exact",(action.x,action.y)),)
        if self.context_mode=="overpool":return (Guard("all",()),)
        guards=[Guard("all",())]
        work.spend(grid.width*grid.height,feature=True)
        counts=Counter(v for row in grid.rows for v in row)
        guards.extend((Guard("palette_cardinality",len(counts)),Guard("palette_multiplicity",tuple(sorted(counts.values())))))
        if action.x is not None:
            x,y=action.x,action.y
            if not (0<=x<grid.width and 0<=y<grid.height):return ()
            guards.extend((Guard("click_symbol",grid.rows[y][x]),
                           Guard("click_equality",self._pattern(grid,x,y,work)),
                           Guard("click_boundary",(x==0,x==grid.width-1,y==0,y==grid.height-1))))
            work.spend(3,feature=True)
        if prior is not None:
            work.spend(2,feature=True)
            changes=prior.transition.net.changes
            guards.extend((Guard("prior_change",("incompatible_shape",) if changes is None else ("changed_cells",len(changes))),
                           Guard("prior_action",(prior.transition.action.id,prior.transition.action.x is not None))))
        return tuple(guards)

    @staticmethod
    def _projected(formula,e):
        # Whole-grid transforms and origin patches have no click parameter.
        # Relative patch binds exact grid plus its actual new anchor.
        return (e.before,e.transition.action.x,e.transition.action.y) if isinstance(formula,LocalPatch) and formula.anchor=="click" else (e.before,)

    @staticmethod
    def _apply(formula,e: ContextEvidence,work: _Work,cache):
        key=formula,e.source
        if key not in cache:
            # Charge full grid projection/equality, even for sparse edits; the
            # patch also pays offset and old-value checks. Reuse only within
            # this one actual scoring transaction, no answer cache persists.
            cells=e.before.width*e.before.height+e.after.width*e.after.height
            work.spend(cells+(len(formula.edits) if isinstance(formula,LocalPatch) else 0))
            cache[key]=formula.apply(e.before,e.transition.action) if isinstance(formula,LocalPatch) else formula.apply(e.before)
        return cache[key]

    def _infer_all(self,e: ContextEvidence,work: _Work):
        candidates=[]
        cells=e.before.width*e.before.height+e.after.width*e.after.height
        for co in self.coordinates:
            work.spend(cells)
            if (f:=_infer(co,e.before,e.after)) is not None:candidates.append(f)
        changes=e.transition.net.changes
        # Native delta is exact. A large patch is unsupported, rather than
        # silently slicing a complete observation into a convenient answer.
        work.spend(1)
        if changes is not None and 0<len(changes)<=self.max_patch_cells:
            anchors=[("origin",0,0)]
            if e.transition.action.x is not None:anchors.append(("click",e.transition.action.x,e.transition.action.y))
            for name,x,y in anchors:
                work.spend(cells+2*len(changes))
                f=LocalPatch(name,tuple((p.x-x,p.y-y,p.old,p.new) for p in changes))
                if f.apply(e.before,e.transition.action)==e.after:candidates.append(f)
        return tuple(dict.fromkeys(candidates))  # exact structural duplicates only

    def _update_bucket(self,b,e,work,cache):
        work.spend(len(b.candidates))
        live=tuple(c for c in b.candidates if not c.refuted)
        predictions={c.formula:self._apply(c.formula,e,work,cache) for c in live}
        actual=e.after
        wrong=tuple(f for f,g in predictions.items() if g is not None and g!=actual)
        revised=[]
        for c in b.candidates:
            if c.refuted:revised.append(c);continue
            got=predictions[c.formula]
            if got is None:revised.append(replace(c,unresolved=(*c.unresolved,e.source)));continue
            if got!=actual:revised.append(replace(c,refuted=(*c.refuted,e.source)));continue
            # Exact projected-input novelty, not a fresh event ID or a new
            # click for a formula whose input does not depend on that click.
            work.spend(len(b.records)*e.before.width*e.before.height)
            novel=all(self._projected(c.formula,old)!=self._projected(c.formula,e) for old in b.records)
            if not novel:revised.append(replace(c,repeats=(*c.repeats,e.source)));continue
            distinct=(*c.distinctions,Distinction(e.source,wrong)) if wrong else c.distinctions
            revised.append(replace(c,verification=(*c.verification,e.source),distinctions=distinct))
        return _Bucket((*b.records,e),tuple(revised))

    def _observe_one(self,n:int,t:Transition)->bool:
        source=self._source(n,t)
        if source in self._model_seen:return False
        self._model_seen.add(source)
        before,after=t.before.frames[-1],t.response.frames[-1]
        base=Base.of(before,t.action,t.before.levels_completed)
        prior=self._last_by_attempt.get(n)
        if prior is not None and prior.transition.response is not t.before:prior=None
        if len(self._evidence)>=self.max_records:
            self.model_exhausted=True;self._exhausted_bases.add(base)
            return False  # immutable native history still retains this receipt
        work=_Work(max(0,self.max_work-self.model_work))
        try:
            guards=self._guards(before,t.action,prior,work)
        except _Limit:
            guards=()
            self.model_exhausted=True;self._exhausted_bases.add(base)
        e=ContextEvidence(source,Context.of(before,t.action,t.before.levels_completed),before,after,t,base,guards,prior.source if prior else None)
        self._evidence.append(e);self._by_source[source]=e;self._last_by_attempt[n]=e
        old_rows=tuple(self._by_base.setdefault(base,[]))
        self._by_base[base].append(e)
        # One atomic model update per base. If budget expires, retain raw and
        # mark this base exhausted; never publish a prefix as a complete set.
        try:
            if base in self._exhausted_bases:return True
            work.spend(len(self._groups))
            updates={k:b for k,b in self._groups.items() if k[0]==base}
            cache={};initial=None
            for g in guards:
                work.spend(1)
                key=base,g;b=updates.get(key)
                if b is None:
                    if initial is None:initial=self._infer_all(e,work)
                    updates[key]=_Bucket((e,),tuple(ContextCandidate(g,f,source,len(initial)) for f in initial))
                else:
                    updates[key]=self._update_bucket(b,e,work,cache)
            # A proposed nontrivial guard is not an acquired condition just
            # because it subdivides samples. Need a defined counterprediction
            # for a different observed value of THAT feature in the same base.
            if self.context_mode=="relational":
                for key,b in tuple(updates.items()):
                    g=key[1]
                    if g.feature=="all":continue
                    cs=[]
                    work.spend(len(b.candidates))
                    for c in b.candidates:
                        if c.refuted or not c.verification or c.contrast:
                            cs.append(c);continue
                        contrast=()
                        for other in (*old_rows,e):
                            work.spend(1+len(other.guards))
                            if not any(h.feature==g.feature and h.value!=g.value for h in other.guards):continue
                            got=self._apply(c.formula,other,work,cache)
                            if got is not None and got!=other.after:
                                contrast=(other.source,);break
                        cs.append(replace(c,contrast=contrast) if contrast else c)
                    updates[key]=_Bucket(b.records,tuple(cs))
            # Count actual distinguishing observations once across overlapping
            # guard families, not as independent votes for each candidate.
            work.spend(sum(len(b.candidates) for b in updates.values()))
            if any(any(d.source==source for d in c.distinctions) for b in updates.values() for c in b.candidates):
                self.discriminating_observations+=1
            self.guard_contrasts+=sum(1 for k,b in updates.items() for c in b.candidates if c.contrast
                                      and not any(old.formula==c.formula and old.contrast for old in self._groups.get(k,_Bucket((),())).candidates))
            self._groups.update(updates)
        except _Limit:
            self.model_exhausted=True;self._exhausted_bases.add(base)
        finally:
            self.model_work+=work.used;self.extraction_work+=work.extraction
        return True

    def _valid_prior(self,grid,level,source):
        if source is None:return None
        p=self._by_source.get(source)
        if p is None or p.after!=grid or p.transition.response.levels_completed!=level:return None
        return p  # actual source, caller explicitly chooses historical context

    def observed(self,source:Source)->ContextEvidence|None:
        """The admitted immutable actual observation, not an imagined result."""
        return self._by_source.get(source)

    def scope_current(self,receipt:ScopeReceipt)->bool:
        """Check snapshot freshness within this trusted experience, not truth.

        Even a confirming new observation invalidates the old snapshot. Source
        IDs are host-supplied custody, not cryptographic source authentication.
        """
        if type(receipt) is not ScopeReceipt or receipt.world!=self.world or receipt.context_mode!=self.context_mode:
            return False
        if receipt.base!=Base.of(receipt.grid,receipt.action,receipt.base.level) or receipt.base in self._exhausted_bases:return False
        rows=self._by_base.get(receipt.base,())
        return len(rows)==receipt.version and tuple(e.source for e in rows)==receipt.snapshot_sources

    def _scoped(self,p,grid,action,base,prior_source,rows,scope_work):
        # Keep the original bounded grammar result and decision ranking intact.
        # Receipt review is a separate bounded measurement, never hidden work
        # that reorders model evaluations or resets the prediction budget.
        start=scope_work.used
        cells=grid.width*grid.height
        def raw_prior(e):
            if prior_source is None:
                return "historical_initial" if e.prior is None and e.transition.before.action_index==0 else "prior_unbound"
            return "same_actual_reference" if e.prior==prior_source else "different_actual_reference"
        try:
            observed=[]
            for e in rows:
                scope_work.spend(cells+1)
                if e.before==grid and e.transition.action==action:
                    observed.append(ObservedWitness(e.source,e.after,e.prior,raw_prior(e)))
            verified=[]
            for c in p.candidates:
                scope_work.spend(1)
                if c.status!="validated":continue
                # Formula-level support may ignore actual action coordinates;
                # exact raw support is narrower. Both refer only to observed V.
                projected=(grid,action.x,action.y) if isinstance(c.formula,LocalPatch) and c.formula.anchor=="click" else (grid,)
                exact=[];raw=[]
                for v in c.verification:
                    scope_work.spend(2*cells+1)
                    e=self._by_source.get(v)
                    if e is None or c.guard not in e.guards or self._projected(c.formula,e)!=projected:
                        continue
                    if p.forecast_grid is None or e.after!=p.forecast_grid:continue
                    exact.append(v)
                    if e.before==grid and e.transition.action==action and raw_prior(e) in {"historical_initial","same_actual_reference"}:
                        raw.append(v)
                verified.append(CandidateSupport(c.guard,c.formula,c.discovery,c.verification,
                                                  tuple(d.source for d in c.distinctions),c.contrast,
                                                  tuple(exact),tuple(raw)))
            scope_work.spend(len(rows)+len(verified)+(cells+1 if prior_source is not None else 0))
            prior_scope=("no_prior_reference_supplied" if prior_source is None else
                         "actual_reference_supplied" if self._valid_prior(grid,base.level,prior_source) is not None
                         else "unverified_reference_ignored")
            receipt=ScopeReceipt(self.world,self.context_mode,base,p.version,tuple(e.source for e in rows),
                                 grid,action,prior_source,p.guards,p.model_status,p.forecast_grid,
                                 tuple(observed),tuple(verified),
                                 prior_scope)
        except _Limit:
            # No completed scope evidence, never promote a partially checked V.
            # The same tentative forecast is still available for scoring.
            return replace(p,status="scope_unknown" if p.model_status=="validated" else p.status,
                           scope_work=scope_work.used-start)
        status=p.status
        if p.model_status=="validated":
            status=("supported_conditional" if any(v.exact_raw_verification for v in verified)
                    else "projected_support" if any(v.exact_projected_verification for v in verified)
                    else "extrapolation")
        return replace(p,status=status,receipt=receipt,scope_work=scope_work.used-start)

    def _predict(self,grid,action,level,prior_source,work,scope_work):
        start=work.used;start_extract=work.extraction
        base=Base.of(grid,action,level)
        rows=self._by_base.get(base,())
        if base in self._exhausted_bases:return ContextPrediction("exhausted",version=len(rows),sources=tuple(e.source for e in rows))
        if not rows:return ContextPrediction("unknown")
        prior=self._valid_prior(grid,level,prior_source) if self.context_mode=="relational" else None
        if self.context_mode=="relational" and prior_source is not None and prior is None:return ContextPrediction("unknown")
        try:
            guards=self._guards(grid,action,prior,work)
            work.spend(len(guards))
            buckets=[self._groups[base,g] for g in guards if (base,g) in self._groups]
            unseen=tuple(g for g in guards if (base,g) not in self._groups)
            candidates=tuple(c for b in buckets for c in b.candidates)
            src=tuple(dict.fromkeys(e.source for b in buckets for e in b.records))
            work.spend(len(candidates))
            active=tuple(dict.fromkeys(c.formula for c in candidates if not c.refuted))
            results={}
            for f in active:
                work.spend(2*grid.width*grid.height+(len(f.edits) if isinstance(f,LocalPatch) else 0))
                results[f]=f.apply(grid,action) if isinstance(f,LocalPatch) else f.apply(grid)
            alternatives=tuple(dict.fromkeys(g for g in results.values() if g is not None))
            # Retain raw exact collisions; without the explicitly observed
            # prior context, same visible input/action may have different exits.
            work.spend(len(rows)*(grid.width*grid.height+len(guards)))
            prior_guards=tuple(g for g in guards if g.feature.startswith("prior_"))
            observed=tuple(dict.fromkeys(e.after for e in rows if e.before==grid and e.transition.action==action
                                         and (prior is None or all(g in e.guards for g in prior_guards))))
            if len(observed)>1:status="ambiguous"
            elif len(alternatives)>1:status="ambiguous"
            elif not alternatives:status="quarantined" if candidates and not active else "unknown"
            elif any(g is None for g in results.values()):status="conditional"
            elif any(c.status=="validated" for c in candidates):status="validated"
            elif any(c.verification and not c.refuted for c in candidates):status="agreement"
            else:status="hypothesis"
            # When outputs differ, it is a real discriminator *in this finite
            # model*. No independent probability given duplicate formula paths.
            pair_count=len(alternatives)*(len(alternatives)-1)//2
            prediction=ContextPrediction(status,alternatives,candidates,src,len(rows),observed if len(observed)>1 else (),
                                         work.used-start,work.extraction-start_extract,pair_count,
                                         sum(v is not None for v in results.values()),guards,unseen,
                                         sum(v is None for v in results.values()),prior_source)
            return self._scoped(prediction,grid,action,base,prior_source,rows,scope_work)
        except _Limit:
            return ContextPrediction("exhausted",version=len(rows),sources=tuple(e.source for e in rows),work=work.used-start,
                                     extraction_work=work.extraction-start_extract,prior_source=prior_source)

    def predict(self,grid:Grid,action:Action,*,levels_completed:int=0,prior_source:Source|None=None)->ContextPrediction:
        if type(grid) is not Grid or type(action) is not Action:raise ValueError("Exact public grid/action required")
        _integer(levels_completed,"levels")
        return self._predict(grid,action,levels_completed,prior_source,_Work(self.max_prediction_work),_Work(self.max_scope_work))

    def choose(self,observer:Observer,*,mode:str="discriminate")->Action|None:
        if mode not in {"restart_safe","learn_only","coverage","discriminate"}:raise ValueError("Unknown decision arm")
        if not self._active(observer):return None
        if mode!="restart_safe":self.observe(observer)
        self.learn_goal(observer)
        allowed=[]
        for spec in _legal(observer):
            probe=Action(spec.id,0,0) if spec.click else Action(spec.id)
            if self.admit(observer,probe)=="allowed":allowed.append(spec)
        if not allowed:
            self.last_decision=ContextDecision(mode,None,(),"no_legal_action_or_budget");return None
        batch=observer.current;grid=batch.frames[-1];level=batch.levels_completed
        sampled=[]
        option_count=sum(min(self.click_samples,grid.width*grid.height) if spec.click else 1 for spec in allowed)
        over_options=option_count>self.max_proposals
        # Same RNG and options in all new arms; one native draw per opaque
        # legal ID, random coordinates shared by all arms (no click semantics).
        for spec in allowed:
            score=self.habits.hope("playing","levels:"+str(level),str(spec.id),self._rng)
            if spec.click:
                for i in self._rng.sample(range(grid.width*grid.height),min(1 if over_options else self.click_samples,grid.width*grid.height)):
                    sampled.append((Action(spec.id,i%grid.width,i//grid.width),score))
            else:sampled.append((Action(spec.id),score))
        consult=mode in {"coverage","discriminate"} and not over_options
        prior=(self._source(self._attempt_number,observer.transitions[-1]) if observer.transitions else None)
        meter=_Work(self.max_prediction_work);scope_meter=_Work(self.max_scope_work);proposals=[];exhausted=False
        if consult:
            for action,score in sampled:
                p=self._predict(grid,action,level,prior,meter,scope_meter)
                exhausted |= p.model_status=="exhausted"
                rows=self._by_base.get(Base.of(grid,action,level),())
                try:
                    meter.spend(len(rows)*grid.width*grid.height)
                except _Limit:
                    exhausted=True;break
                novel=not any(e.before==grid and e.transition.action==action for e in rows)
                if mode=="coverage":priority=(int(novel),p.disagreement_pairs,int(p.model_status!="validated"),-len(rows))
                else:priority=(p.disagreement_pairs,)  # no novelty proxy
                proposals.append(ContextProposal(action,p.status,len(p.alternatives),len(rows),novel,priority,score,p,p.disagreement_pairs))
        discarded=tuple(proposals) if exhausted else ()
        if not consult or exhausted:
            # No selection from partial forecast prefix. Report actual charged
            # work even when all model ranks discarded; no stale receipt.
            proposals=[ContextProposal(action,"not_consulted",0,0,None,(0,),score) for action,score in sampled]
            reason="prediction_budget" if exhausted or over_options and mode in {"coverage","discriminate"} else "native_habits"
        elif mode=="discriminate" and not any(p.disagreement_pairs for p in proposals):
            reason="no_disagreement_native"
        else:reason="disagreement" if mode=="discriminate" else "coverage"
        selected=max(proposals,key=lambda p:(p.native_score,) if reason in {"native_habits","prediction_budget","no_disagreement_native"} else (p.information_priority,p.native_score))
        self.last_decision=ContextDecision(mode,selected.action,tuple(proposals),reason,meter.used,meter.extraction,discarded,scope_meter.used)
        return selected.action
