"""Offline experimental native investigation of partial canvas translations.

No known object, ROI, identity, velocity in the physical world, or supplied
answer. Zero-padded raw RGB correlation supplies bounded *proposals* only.
Exact signed Tree arithmetic and whole-lattice L1 evidence determine D-only
hypotheses and a sealed prospective source-window request. No V refitting.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from fractions import Fraction
from operator import mul
from time import monotonic

import numpy as np

from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualAdmission, VisualFrameRef, VisualScope
from debilgi.cognition.visual_research import ObservationRequest
from debilgi.play.media import VideoEvidence, VideoLimits
from debilgi.reckoning import heaps, shares
from debilgi.reckoning.grid import Cell
from debilgi.reckoning.temporal_coordinate import MixedRadix, Coordinate

_MUL=next(w for w in shares.SIGN_WAYS if w.quick is mul)
_RATE=heaps.Tree(way=_MUL,left=heaps.Tree("rate"),right=heaps.Tree("delta"))
VERSION="bounded-partial-canvas-translation-v1"


@dataclass(frozen=True,slots=True)
class MotionLimits:
    # Provided resource/search bounds, not thresholds learnt from a scene.
    max_pairs:int=7
    max_fft_grid_cells:int=1_048_576
    max_fft_points:int=32_000_000
    peaks_per_pair:int=4
    max_models:int=16
    max_rivals:int=4
    max_exact_cells:int=40_000_000

    def __post_init__(self):
        caps=(7,1_048_576,32_000_000,4,16,4,40_000_000)
        if any(type(v) is not int or not 0<v<=maximum for v,maximum in zip(
                (self.max_pairs,self.max_fft_grid_cells,self.max_fft_points,self.peaks_per_pair,
                 self.max_models,self.max_rivals,self.max_exact_cells),caps,strict=True)):
            raise ValueError("Explicit bounded motion investigation limits required")


@dataclass(frozen=True,slots=True)
class Work:
    pairs:int=0
    fft_pairs:int=0
    fft_points:int=0
    proposed_shifts:int=0
    model_pool:int=0
    evaluated_models:int=0
    exact_cells:int=0
    tree_evaluations:int=0
    stopped:str|None=None


class _Stop(Exception):pass


class _Meter:
    def __init__(self,deadline,limits):
        self.deadline=deadline;self.limits=limits
        self.n={k:0 for k in Work.__dataclass_fields__ if k!="stopped"};self.stopped=None
    def check(self):
        if monotonic()>=self.deadline or self.stopped:
            self.stopped=self.stopped or "deadline";raise _Stop
    def take(self,key,count=1,cap=None):
        self.check()
        if cap is not None and self.n[key]+count>cap:
            self.stopped=key;raise _Stop
        self.n[key]+=count
    def snap(self):return Work(**self.n,stopped=self.stopped)


@dataclass(frozen=True,slots=True)
class Pair:
    first:VisualFrameRef
    second:VisualFrameRef
    first_time:Fraction|None
    second_time:Fraction|None
    delta_seconds:Fraction|None
    radix:tuple[int,...]|None
    first_coordinate:Coordinate|None
    second_coordinate:Coordinate|None
    tick_delta:int|None
    identity_full_l1:int
    canvas_cells:int


@dataclass(frozen=True,slots=True)
class ShiftProposal:
    first_ref:str
    second_ref:str
    displacement:Cell
    rank:int
    approximate_correlation:float


@dataclass(frozen=True,slots=True)
class Formula:
    clock:str  # adjacent index or declared presentation seconds, NOT physical time
    rate_x:Fraction
    rate_y:Fraction
    expression:str="(rate_x*delta, rate_y*delta); exact native signed Tree"

    def __post_init__(self):
        if (self.clock not in {"index","presentation_seconds"} or
                type(self.rate_x) is not Fraction or type(self.rate_y) is not Fraction):
            raise ValueError("Exact relative canvas coordinate hypothesis required")
        if self.clock=="index" and (self.rate_x.denominator!=1 or self.rate_y.denominator!=1):
            raise ValueError("Index-step displacement requires exact integer cells")
        if not self.rate_x and not self.rate_y:raise ValueError("Identity is a separate baseline")

    def displacement(self,pair:Pair,meter:_Meter)->tuple[Cell|None,str]:
        delta=Fraction(pair.second.index-pair.first.index) if self.clock=="index" else pair.delta_seconds
        if delta is None or delta<=0:return None,"unknown_time"
        meter.take("tree_evaluations",2)
        x=Fraction(_RATE({"rate":self.rate_x,"delta":delta}))
        y=Fraction(_RATE({"rate":self.rate_y,"delta":delta}))
        if x.denominator!=1 or y.denominator!=1:return None,"fractional_cell"
        return (int(x),int(y)),"defined"


@dataclass(frozen=True,slots=True)
class PairScore:
    first_ref:str
    second_ref:str
    status:str
    displacement:Cell|None
    overlap_cells:int
    missing_cells:int
    overlap_l1:int|None
    equal_cells:int|None
    identity_overlap_l1:int|None
    identity_full_l1:int
    worst_case_l1:int|None
    gain:int|None


@dataclass(frozen=True,slots=True)
class Assessment:
    formula:Formula
    scores:tuple[PairScore,...]
    complete:bool
    total_gain:int|None
    wins:int
    losses:int
    status:str
    proposal_pair_support:int=0


@dataclass(frozen=True,slots=True)
class Study:
    scope:VisualScope
    source_sha256:str
    status:str
    reason:str
    discovery_references:tuple[VisualFrameRef,...]
    discovery_pairs:tuple[Pair,...]
    proposals:tuple[ShiftProposal,...]
    discovery_candidates:tuple[Assessment,...]
    sealed:tuple[Formula,...]=()
    sealed_at:float|None=None
    request:ObservationRequest|None=None
    extension_status:str|None=None
    extension_reason:str|None=None
    extension_received_at:float|None=None
    validation_references:tuple[VisualFrameRef,...]=()
    validation_pairs:tuple[Pair,...]=()
    validation_candidates:tuple[Assessment,...]=()
    survivors:tuple[Formula,...]=()
    extension_new_references:int=0
    extension_reused_references:int=0
    work:Work=Work()
    # Approximate proposal grammar is bounded, no completeness claim.
    vocabulary:str=VERSION


@dataclass
class _Job:
    current:Study
    meter:_Meter
    representation:tuple


def _representation(e):
    return (e.source_size,e.container,e.codec,e.decoder,e.stream_index,e.width,e.height,e.gif_sequence)


def _arrays(memory,scope,refs,limits):
    if not 3<=len(refs)<=limits.max_pairs+1:return None
    first=refs[0];canonical={r.ref_id:r for r in memory.references(scope)}
    arrays=[]
    for i,r in enumerate(refs):
        if (canonical.get(r.ref_id)!=r or r.scope!=scope or r.source_sha256!=first.source_sha256 or
                r.decoder!=first.decoder or r.stream_index!=first.stream_index or
                r.width!=first.width or r.height!=first.height or r.index!=first.index+i):
            return None
        frame=memory.frame(scope,r.ref_id)
        if frame is None or frame.sha256!=r.rgb_sha256 or frame.index!=r.index:return None
        arrays.append(np.frombuffer(frame.rgb,dtype=np.uint8).reshape(r.height,r.width,3))
    return arrays


def _pair_times(first,second):
    t1,t2=first.timestamp,second.timestamp
    from debilgi.config import temporal_coordinate_enabled
    compatible=True
    if temporal_coordinate_enabled():
        measured=first.temporal_reference.difference(second.temporal_reference)
        compatible=measured is not None
        delta=measured if compatible and measured>0 else None
    else:
        delta=None if t1 is None or t2 is None or t2<=t1 else t2-t1
    radix=c1=c2=dticks=None
    if (compatible and first.pts is not None and second.pts is not None and first.time_base is not None and
            first.time_base==second.time_base):
        # Native supplied tick-coordinate representation, not a learned cycle.
        spiral=MixedRadix((first.time_base.denominator,))
        c1=spiral.unflatten(first.pts);c2=spiral.unflatten(second.pts)
        dticks=spiral.difference(c1,c2);radix=spiral.radices
        if delta is not None and dticks*first.time_base!=delta:raise ValueError("Native tick difference mismatch")
    return t1,t2,delta,radix,c1,c2,dticks


def _l1(a,b):
    return int(np.abs(a.astype(np.int16)-b.astype(np.int16)).sum(dtype=np.int64))


def _pairs(refs,arrays,meter):
    pairs=[]
    for i in range(len(refs)-1):
        f,s=refs[i:i+2];n=f.width*f.height
        meter.take("pairs")
        meter.take("exact_cells",n,meter.limits.max_exact_cells)
        identity=_l1(arrays[i],arrays[i+1])
        pairs.append(Pair(f,s,*_pair_times(f,s),identity,n))
    return tuple(pairs)


def _proposals(pair,a,b,meter):
    """Linear (not cyclic) RGB cross-correlation proposals.

    Each lag's approximate ranking may omit actual transformations; exact
    support and all retained costs are measured afterwards on raw pixels.
    """
    h,w,_=a.shape
    ph,pw=1<<(2*h-2).bit_length(),1<<(2*w-2).bit_length()
    grid=ph*pw
    if grid>meter.limits.max_fft_grid_cells:
        meter.stopped="fft_grid";raise _Stop
    # Two three-component transforms and one summed inverse. Count padded
    # lattice points; not a claim of exact machine instructions/RSS.
    meter.take("fft_points",7*grid,meter.limits.max_fft_points)
    meter.take("fft_pairs")
    x=a.astype(np.float64);y=b.astype(np.float64)
    x-=x.mean(axis=(0,1));y-=y.mean(axis=(0,1))
    fa=np.fft.rfftn(x,s=(ph,pw),axes=(0,1))
    fb=np.fft.rfftn(y,s=(ph,pw),axes=(0,1))
    # conj(A)*B yields forward lag: first pixel p maps to second p+d.
    score=np.fft.irfftn(np.sum(np.conjugate(fa)*fb,axis=2),s=(ph,pw),axes=(0,1))
    ys=np.arange(1-h,h);xs=np.arange(1-w,w)
    valid=score[np.ix_(ys%ph,xs%pw)].ravel().copy()
    valid[(h-1)*len(xs)+w-1]=-np.inf  # identity always evaluated exactly below
    meter.check()
    out=[]
    for rank in range(1,meter.limits.peaks_per_pair+1):
        at=int(np.argmax(valid));value=float(valid[at])
        if not np.isfinite(value):break
        j,i=divmod(at,len(xs));shift=(int(xs[i]),int(ys[j]))
        out.append(ShiftProposal(pair.first.ref_id,pair.second.ref_id,shift,rank,value))
        valid[at]=-np.inf
        meter.take("proposed_shifts")
    return tuple(out)


def _models(pairs,proposals,meter):
    pair_map={(p.first.ref_id,p.second.ref_id):p for p in pairs}
    votes={}
    for q in proposals:
        p=pair_map[q.first_ref,q.second_ref];x,y=map(Fraction,q.displacement)
        forms=[Formula("index",x,y)]
        if p.delta_seconds is not None:
            forms.append(Formula("presentation_seconds",x/p.delta_seconds,y/p.delta_seconds))
        for f in forms:
            seen=votes.setdefault(f,{})
            seen[p.first.ref_id]=min(seen.get(p.first.ref_id,q.rank),q.rank)
    meter.take("model_pool",len(votes))
    # Evidence-only recurrence/rank preselection before expensive exact scores.
    # Approximate/capped family, ties in exact final D gain remain alternatives.
    return tuple(sorted(votes,key=lambda f:(-len(votes[f]),sum(votes[f].values()),
                         f.clock,f.rate_x,f.rate_y))[:meter.limits.max_models]),votes


def _score(formula,pair,a,b,meter):
    shift,status=formula.displacement(pair,meter)
    n=pair.canvas_cells
    if shift is None:
        return PairScore(pair.first.ref_id,pair.second.ref_id,status,None,0,n,None,None,None,
                         pair.identity_full_l1,None,None)
    dx,dy=shift;h,w,_=a.shape
    x0,x1=max(0,-dx),min(w,w-dx);y0,y1=max(0,-dy),min(h,h-dy)
    if x1<=x0 or y1<=y0:
        return PairScore(pair.first.ref_id,pair.second.ref_id,"empty_overlap",shift,0,n,None,None,None,
                         pair.identity_full_l1,None,None)
    # Partial translation, no wrap/inpainting. Target coverage loss is charged
    # as worst possible RGB L1 (765 for each uncovered correspondence).
    # Both source and target unobserved sides have this same area, no hidden
    # border fill. Same-target identity support also measured explicitly.
    k=(x1-x0)*(y1-y0);missing=n-k
    meter.take("exact_cells",3*k,meter.limits.max_exact_cells)
    before=a[y0:y1,x0:x1]
    target=b[y0+dy:y1+dy,x0+dx:x1+dx]
    oldsame=a[y0+dy:y1+dy,x0+dx:x1+dx]
    loss=_l1(before,target);same=int(np.all(before==target,axis=2).sum())
    id_overlap=_l1(oldsame,target)
    worst=loss+765*missing
    meter.check()
    return PairScore(pair.first.ref_id,pair.second.ref_id,"scored",shift,k,missing,loss,same,id_overlap,
                     pair.identity_full_l1,worst,pair.identity_full_l1-worst)


def _assessment(formula,pairs,arrays,meter,support=0):
    scores=[]
    for i,p in enumerate(pairs):scores.append(_score(formula,p,arrays[i],arrays[i+1],meter))
    complete=bool(scores) and all(s.status=="scored" for s in scores)
    wins=sum(s.gain is not None and s.gain>0 for s in scores)
    losses=sum(s.gain is not None and s.gain<0 for s in scores)
    gain=sum(s.gain for s in scores) if complete else None
    status="partial" if not complete else "gain" if gain>0 and wins>=2 and wins>losses else "rejected"
    meter.take("evaluated_models")
    return Assessment(formula,tuple(scores),complete,gain,wins,losses,status,support)


class MotionResearch:
    """Existing CognitiveCore-owned bounded offline source investigation.

    Raw D/V origins of one source are distinct observations, not independent
    physical worlds. This family cannot certify objects, occlusion, camera
    identity, universal laws, or exhaustively searched transformations.
    """
    def __init__(self,limits:MotionLimits=MotionLimits(),max_records:int=16):
        if type(limits) is not MotionLimits or type(max_records) is not int or not 1<=max_records<=16:
            raise ValueError("Bounded native motion ledger required")
        self.limits=limits;self.max_records=max_records
        self._jobs=OrderedDict()

    def snapshot(self,scope):return tuple(j.current for (s,_),j in self._jobs.items() if s==scope)

    def begin(self,memory:SpatialObservationMemory,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
              sensor_limits:VideoLimits,*,deadline:float):
        key=(scope,evidence.source_sha256)
        if key in self._jobs:return None
        if (admission.status not in {"admitted","partial_raw"} or admission.scope!=scope or
                admission.source_sha256!=evidence.source_sha256 or
                admission.new_references!=len(admission.references) or admission.reused_references or not admission.references):
            return None
        refs=admission.references
        if (evidence.status not in {"sampled","complete"} or len(refs)!=len(evidence.frames) or
                any(r.index!=evidence.start_index+i or r.source_sha256!=evidence.source_sha256 or
                    r.decoder!=evidence.decoder or r.stream_index!=evidence.stream_index or
                    r.rgb_sha256!=f.sha256 or r.width!=f.width or r.height!=f.height or
                    r.index!=f.index or r.pts!=f.pts or r.time_base!=f.time_base or r.gif_info!=f.gif_info or
                    r.gif_sequence!=evidence.gif_sequence
                    for i,(r,f) in enumerate(zip(refs,evidence.frames,strict=True)))):
            return None
        meter=_Meter(deadline,self.limits)
        arrays=_arrays(memory,scope,refs,self.limits)
        if arrays is None:
            if monotonic()>=deadline:meter.stopped="deadline"
            result=Study(scope,evidence.source_sha256,"exhausted" if meter.stopped else "insufficient_observations",
                         "shared motion deadline" if meter.stopped else
                         "Need three or more actual consecutive resident raw frames within the pair cap",
                         refs,(),(),(),work=meter.snap())
            while len(self._jobs)>=self.max_records:self._jobs.popitem(last=False)
            self._jobs[key]=_Job(result,meter,_representation(evidence))
            return result
        pairs=();proposals=[];records=[];sealed=();request=None;sealed_at=None
        status="no_supported_hypothesis";why="bounded actual D canvas registration did not improve robust identity"
        try:
            pairs=_pairs(refs,arrays,meter)
            for i,p in enumerate(pairs):proposals.extend(_proposals(p,arrays[i],arrays[i+1],meter))
            models,votes=_models(pairs,proposals,meter)
            for formula in models:records.append(_assessment(formula,pairs,arrays,meter,len(votes[formula])))
            eligible=[c for c in records if c.status=="gain"]
            if eligible:
                gain=max(c.total_gain for c in eligible)
                tied=tuple(c.formula for c in eligible if c.total_gain==gain)
                if len(tied)>self.limits.max_rivals:
                    status="ambiguous_candidates";why="bounded exact D gains tied beyond prospective validation capacity"
                else:
                    sealed=tied;sealed_at=monotonic()
                    start=evidence.start_index+len(evidence.frames)
                    count=min(sensor_limits.max_frames,sensor_limits.max_rgb_bytes//(3*evidence.width*evidence.height),
                              self.limits.max_pairs+1)
                    if evidence.gif_sequence is not None:
                        count=min(count,evidence.gif_window_capacity or 0,evidence.gif_sequence.frame_count-start)
                    status="no_new_origin";why="native D hypothesis has no sufficient untouched continuation"
                    already=any(r.source_sha256==evidence.source_sha256 and r.stream_index==evidence.stream_index
                         and r.decoder==evidence.decoder and start<=r.index<start+count for r in memory.references(scope))
                    # Worst-case remaining exact-cell costs of baseline and
                    # complete candidate scores on prospective V adjacent pairs.
                    need=(count-1)*evidence.width*evidence.height*(1+3*len(sealed))
                    if not evidence.end_reached and count>=3 and not already:
                        if meter.n["exact_cells"]+need>self.limits.max_exact_cells:
                            status="validation_budget";why="remaining shared exact-cell budget cannot verify sealed rivals"
                        else:
                            meter.check()
                            request=ObservationRequest(evidence.source_sha256,start,count,
                                  "new raw adjacent-frame origins needed to test sealed partial canvas translations",monotonic())
                            status="requested";why=request.reason
        except _Stop:
            status="exhausted";why=f"shared motion budget: {meter.stopped}"
        if monotonic()>=deadline:
            meter.stopped=meter.stopped or "deadline"
            status="exhausted";why=f"shared motion budget: {meter.stopped}";request=None
        result=Study(scope,evidence.source_sha256,status,why,refs,pairs,tuple(proposals),tuple(records),
                    sealed,sealed_at,request,work=meter.snap())
        while len(self._jobs)>=self.max_records:self._jobs.popitem(last=False)
        self._jobs[key]=_Job(result,meter,_representation(evidence))
        return result

    def finish(self,memory:SpatialObservationMemory,study:Study,evidence:VideoEvidence,*,admit):
        job=self._jobs.get((study.scope,study.source_sha256))
        if (job is None or job.current is not study or study.status!="requested" or study.request is None or not study.sealed):
            raise ValueError("Only outstanding current native motion request can be fulfilled")
        request=study.request;meter=job.meter;received=monotonic()
        status="unknown";reason="No complete independent new raw motion-validation window"
        refs=();pairs=();records=[];survivors=();new=reused=0
        if received>=meter.deadline:meter.stopped=meter.stopped or "deadline"
        if (evidence.source_sha256!=request.source_sha256 or evidence.start_index!=request.start_index or
                len(evidence.frames)>request.maximum_frames):
            reason="Sensor response did not match sealed motion request"
        elif meter.stopped or not evidence.frames:
            status="exhausted" if meter.stopped or evidence.status=="timeout" else "unknown"
            reason="No actual sensor extension inside shared deadline"
        elif _representation(evidence)!=job.representation:
            reason="Sensor response changed the sealed raw representation"
        else:
            admission=admit(study.scope,evidence,deadline=meter.deadline)
            refs=admission.references;new=admission.new_references;reused=admission.reused_references
            prior={r.ref_id for r in study.discovery_references}
            arrays=_arrays(memory,study.scope,refs,self.limits)
            if (len(refs)==request.maximum_frames and new==len(refs) and not reused and
                    not prior.intersection(r.ref_id for r in refs) and arrays is not None):
                try:
                    pairs=_pairs(refs,arrays,meter)
                    for formula in study.sealed:records.append(_assessment(formula,pairs,arrays,meter))
                    meter.check()
                    gains=tuple(c.formula for c in records if c.status=="gain")
                    if any(not c.complete for c in records):
                        status="unknown";reason="Partial time/cell/coverage prevents complete rival comparison"
                    else:
                        survivors=gains
                        if len(survivors)>1:
                            status="ambiguous_gain";reason="Several sealed relative canvas hypotheses improved actual V; not a unique physical relation"
                        elif len(survivors)==1:
                            status="conditional_gain";reason="A sealed canvas hypothesis improved these new actual source pairs; not object identity or a universal law"
                        else:
                            status="residual_rejected";reason="No sealed canvas hypothesis improved robust identity on actual V"
                except _Stop:
                    status="exhausted";reason=f"shared motion validation budget: {meter.stopped}"
            elif meter.stopped or monotonic()>=meter.deadline:
                meter.stopped=meter.stopped or "deadline";status="exhausted";reason="Admission exhausted shared motion deadline"
            else:
                reason="Prospective motion window short, previously observed, or raw bytes unavailable"
        result=replace(study,status=status,reason=reason,extension_status=evidence.status,
                       extension_reason=evidence.reason,extension_received_at=received,
                       validation_references=refs,validation_pairs=pairs,validation_candidates=tuple(records),
                       survivors=survivors,extension_new_references=new,extension_reused_references=reused,
                       work=meter.snap())
        job.current=result
        return result
