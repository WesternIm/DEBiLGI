"""Exact first-stage spatial inquiry on actual admitted D frames only.

The supplied summed-area/greedy marginal-mass policy is not learned attention,
a semantic finder, a segmentation, or a motion/forecast claim. Raw references
remain owned by SpatialObservationMemory; Q are views, never observations.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isqrt
from fractions import Fraction
from time import monotonic

import numpy as np

from debilgi.cognition.visual_motion import _arrays, _Stop
from debilgi.cognition.visual_square import (
    Square, SquareLimits, Region, Pair, Work, _Meter, _matches, _pairs, _regions,
)

from debilgi.cognition.visual_moving_square import _sides
from debilgi.cognition.spatial_memory import VisualScope, VisualFrameRef

VERSION="bounded-exact-temporal-overview-v1"
ROW_CHUNK_CELLS=262_144


@dataclass(frozen=True,slots=True)
class OverviewWork:
    temporal_cells:int=0
    hash_cells:int=0
    aggregate_cells:int=0
    integral_cells:int=0
    candidate_positions:int=0
    residual_cells:int=0
    pair_lookup_cells:int=0
    total_units:int=0
    stopped:str|None=None


class _Budget:
    def __init__(self,deadline,limit,previous=None):
        self.deadline=deadline;self.limit=limit
        self.count={k:0 for k in OverviewWork.__dataclass_fields__ if k!="stopped"}
        self.stopped=None
        if previous:
            for k in self.count:self.count[k]=getattr(previous,k)
    def check(self):
        if self.stopped or monotonic()>=self.deadline:
            self.stopped=self.stopped or "deadline"
            raise _Stop
    def take(self,key,n):
        self.check()
        if self.count["total_units"]+n>self.limit:
            self.stopped="overview_units"
            raise _Stop
        self.count[key]+=n;self.count["total_units"]+=n
    def snapshot(self):return OverviewWork(**self.count,stopped=self.stopped)


@dataclass(frozen=True,slots=True)
class Measurement:
    # Full-frame exact measured temporal mass across all D ordered pairs.
    first_ref:str
    second_ref:str
    l1_sum:int
    changed_cells:int
    rgb_l1_sha256:str  # row-major little-endian u16 actual per-cell L1


@dataclass(frozen=True,slots=True)
class Alternative:
    slot:int
    side:int
    placements:int
    square:Square
    marginal_mass:int
    equal_best_placements:int
    # Only exact maxima from all valid placements at this side; no
    # independent proof from tied/overlapping positions.
    pareto:bool|None=None


@dataclass(frozen=True,slots=True)
class Inquiry:
    square:Square
    pair_l1:tuple[int,...]
    strongest_pair_index:int
    tied_strongest_pairs:tuple[int,...]
    total_mass:int
    marginal_mass:int
    new_area:int
    selected_slot:int


@dataclass(frozen=True,slots=True)
class Portfolio:
    name:str
    status:str
    area_budget:int
    slots:int
    selected:tuple[Inquiry,...]
    alternatives:tuple[Alternative,...]
    offered_sides:tuple[tuple[int,...],...]
    sum_area:int
    union_area:int
    union_mass:int
    per_pair_union_mass:tuple[int,...]
    area_fraction:Fraction
    change_fraction:Fraction|None
    work:OverviewWork


@dataclass(frozen=True,slots=True)
class Study:
    scope:VisualScope
    source_sha256:str
    status:str
    reason:str
    discovery_references:tuple[VisualFrameRef,...]
    discovery_pairs:tuple[Pair,...]
    sides:tuple[int,...]
    regions:tuple[Region,...]
    baseline_work:Work
    width:int
    height:int
    measurements:tuple[Measurement,...]=()
    atlas_sha256:str|None=None  # row-major little-endian int64 aggregate
    total_mass:int|None=None
    atlas_work:OverviewWork=OverviewWork()
    baseline:Portfolio|None=None
    placement:Portfolio|None=None
    adaptive:Portfolio|None=None
    # All arms operate on exact same D only; never requests continuation.
    vocabulary:str=VERSION


def _atlas(arrays,pairs,meter):
    h,w,_=arrays[0].shape;N=h*w
    all_maps=[];measured=[]
    mass=np.zeros((h,w),dtype=np.int64)
    for pair,a,b in zip(pairs,arrays[:-1],arrays[1:],strict=True):
        meter.take("temporal_cells",N)
        # all channels exact unsigned range [0,765]
        delta=np.abs(a.astype(np.int16)-b.astype(np.int16)).sum(axis=2,dtype=np.uint16)
        meter.take("hash_cells",N)
        digest=sha256(delta.astype("<u2",copy=False).tobytes(order="C")).hexdigest()
        meter.take("aggregate_cells",N)
        mass+=delta
        measured.append(Measurement(pair.first.ref_id,pair.second.ref_id,int(delta.sum(dtype=np.int64)),
                                    int(np.count_nonzero(delta)),digest))
        all_maps.append(delta)
    meter.take("hash_cells",N)
    digest=sha256(mass.astype("<i8",copy=False).tobytes(order="C")).hexdigest()
    meter.check()
    return mass,tuple(all_maps),tuple(measured),digest


def _integral(mass,meter):
    h,w=mass.shape
    meter.take("integral_cells",2*h*w)
    # padded exact 64-bit inclusion/exclusion; maximum mass <=7*765*N.
    table=np.zeros((h+1,w+1),dtype=np.int64)
    np.cumsum(mass,axis=0,dtype=np.int64,out=table[1:,1:])
    np.cumsum(table[1:,1:],axis=1,dtype=np.int64,out=table[1:,1:])
    meter.check()
    return table


def _best(table,side,slot,meter):
    h,w=table.shape[0]-1,table.shape[1]-1
    nx,ny=w-side+1,h-side+1
    if nx<1 or ny<1:raise ValueError("unavailable side")
    best=-1;best_xy=None;ties=0
    rows=max(1,ROW_CHUNK_CELLS//nx)
    for y in range(0,ny,rows):
        end=min(y+rows,ny)
        meter.take("candidate_positions",(end-y)*nx)
        values=table[y+side:end+side,side:]-table[y:end,side:]-table[y+side:end+side,:nx]+table[y:end,:nx]
        top=int(values.max())
        if top>=best:
            equal=values==top
            count=int(np.count_nonzero(equal))
            # exact Square comparison order: x then y then side. No arbitrary
            # row-major preference hidden across the bounded row chunks.
            x=int(np.argmax(equal.any(axis=0)))
            here=(x,y+int(np.argmax(equal[:,x])))
            if top>best:
                best,best_xy,ties=top,here,count
            else:
                ties+=count;best_xy=min(best_xy,here)
        meter.check()
    return Alternative(slot,side,nx*ny,Square(*best_xy,side),best,ties)


def _view(a,q):
    return a[q.y:q.y+q.side,q.x:q.x+q.side]


def _inquire(q,slot,mass,maps,covered,meter):
    meter.take("pair_lookup_cells",q.cells*len(maps))
    values=tuple(int(_view(m,q).sum(dtype=np.int64)) for m in maps)
    meter.take("residual_cells",q.cells)
    used=_view(covered,q);amount=_view(mass,q)
    new=int(np.count_nonzero(~used))
    gain=int(amount.sum(where=~used,dtype=np.int64))
    used[:]=True
    meter.check()
    top=max(values)
    ties=tuple(i for i,v in enumerate(values) if v==top)
    return Inquiry(q,values,ties[0],ties,sum(values),gain,new,slot)


def _sides_for_allocation(max_side,old_sides,area,slots):
    # Data-independent allocation vocabulary derived only from exact observed
    # geometry and remaining old selected area; reserve smallest old side area
    # per remaining slot. Smaller alternatives expose
    # measured mass/area tradeoff; no claim that mass-monotone choice learns scale.
    reserve=min(old_sides)**2*(slots-1)
    cap=min(max_side,isqrt(max(0,area-reserve)))
    if cap<1:return ()
    vals={cap};s=cap
    while s>1:
        s=max(1,s//2);vals.add(s)
    vals.update(s for s in old_sides if s<=cap)
    return tuple(sorted(vals,reverse=True))


def _portfolio(name,mass,maps,baseline,deadline,limit,atlas_work):
    # Each alternative arm charged the shared atlas cost plus its own exact
    # scans/queries/metadata. Not same operations as legacy raw L1 counter.
    meter=_Budget(deadline,limit,atlas_work)
    h,w=mass.shape;N=h*w;total=int(mass.sum(dtype=np.int64))
    selected=[];alternatives=[];offered=[];covered=np.zeros((h,w),bool)
    slots=len(baseline);budget=sum(q.cells for q in baseline)
    status="complete"
    try:
        for slot in range(slots):
            if name=="fixed":
                q=baseline[slot]
            else:
                if name=="placement":
                    sides=(baseline[slot].side,)
                else:
                    left=budget-sum(r.square.cells for r in selected)
                    sides=_sides_for_allocation(min(h,w),tuple(q.side for q in baseline),left,slots-slot)
                offered.append(sides)
                if not sides:
                    status="area_exhausted";break
                meter.take("residual_cells",N)
                residual=np.where(covered,0,mass)
                table=_integral(residual,meter)
                local=[]
                start=len(alternatives)
                for side in sides:
                    one=_best(table,side,slot,meter)
                    local.append(one);alternatives.append(one)
                for k,r in enumerate(local,start):
                    nd=not any((v.side<=r.side and v.marginal_mass>=r.marginal_mass and
                                (v.side<r.side or v.marginal_mass>r.marginal_mass)) for v in local)
                    alternatives[k]=replace(r,pareto=nd)
                chosen=min(local,key=lambda r:(-r.marginal_mass,r.side,r.square))
                # Same-side placement retains original count/area even if
                # marginal zero: report redundancy, not evidence. Adaptive
                # has no reason to assign remaining zero-mass slots.
                if name=="adaptive" and chosen.marginal_mass==0:
                    status="no_remaining_variation";break
                q=chosen.square
            inquiry=_inquire(q,slot,mass,maps,covered,meter)
            if name!="fixed" and inquiry.marginal_mass!=chosen.marginal_mass:
                raise ValueError("Marginal integral/actual support mismatch")
            selected.append(inquiry)
        meter.check()
        meter.take("pair_lookup_cells",N*len(maps))
        unions=tuple(int(m.sum(where=covered,dtype=np.int64)) for m in maps)
        meter.take("residual_cells",N)
        if (sum(unions)!=sum(r.marginal_mass for r in selected) or
                int(np.count_nonzero(covered))!=sum(r.new_area for r in selected)):
            raise ValueError("Observed union conservation mismatch")
        meter.check()
    except _Stop:
        status="exhausted";unions=()
    union=sum(r.new_area for r in selected);gain=sum(r.marginal_mass for r in selected)
    return Portfolio(name,status,budget,slots,tuple(selected),tuple(alternatives),tuple(offered),
                     sum(r.square.cells for r in selected),union,gain,unions,Fraction(union,N),
                     Fraction(gain,total) if total else None,meter.snapshot())


class AdaptiveOverviewResearch:
    def __init__(self,limits=SquareLimits(),max_records=16):
        if type(limits) is not SquareLimits or type(max_records) is not int or not 0<max_records<=16:
            raise ValueError("bounded overview ledger")
        self.limits=limits;self.max_records=max_records;self._jobs=OrderedDict()
    def snapshot(self,scope):
        return tuple(v for (s,_),v in self._jobs.items() if s==scope)
    def begin(self,memory,scope,evidence,admission,sensor_limits,*,deadline):
        key=scope,evidence.source_sha256
        if key in self._jobs or not _matches(scope,evidence,admission):return None
        refs=admission.references;bm=_Meter(deadline,self.limits);regs=[];pairs=sides=()
        meter=_Budget(deadline,self.limits.max_exact_cells)
        measured=();digest=None;total=None;fixed=placement=adaptive=None
        status,reason="insufficient_observations","Need resident ordered adjacent D frames"
        arrays=_arrays(memory,scope,refs,self.limits)
        if arrays is not None:
            try:
                pairs=_pairs(refs,bm)
                sides=_sides(evidence.width,evidence.height,len(pairs),self.limits)
                if not sides:
                    status,reason="budget_geometry","No old feasible geometry; comparable area unavailable"
                else:
                    _regions(evidence.width,evidence.height,sides,pairs,arrays,bm,regs)
                    baseline=tuple(r.square for r in regs if r.selected)
                    mass,maps,measured,digest=_atlas(arrays,pairs,meter)
                    total=int(mass.sum(dtype=np.int64));meter.check()
                    snapshot=meter.snapshot()
                    # Same exact selected legacy squares and slot area. All
                    # experiments below operate on one atlas of the same D.
                    fixed=_portfolio("fixed",mass,maps,baseline,deadline,self.limits.max_exact_cells,snapshot)
                    placement=_portfolio("placement",mass,maps,baseline,deadline,self.limits.max_exact_cells,snapshot)
                    adaptive=_portfolio("adaptive",mass,maps,baseline,deadline,self.limits.max_exact_cells,snapshot)
                    status,reason=("exhausted","Overview arm incomplete") if any(p.status=="exhausted" for p in (fixed,placement,adaptive)) else (
                        ("no_variation","No positive legacy area; no selection claim") if not baseline or not total else
                        ("compared","Exact observed temporal-mass square portfolios, not object detection"))
            except _Stop:
                status,reason="exhausted",f"ROI-only budget: {bm.stopped or meter.stopped}"
        r=Study(scope,evidence.source_sha256,status,reason,refs,pairs,sides,tuple(regs),bm.snap(),
                evidence.width,evidence.height,measured,digest,total,meter.snapshot(),fixed,placement,adaptive)
        while len(self._jobs)>=self.max_records:self._jobs.popitem(last=False)
        self._jobs[key]=r
        return r
