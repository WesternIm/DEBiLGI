"""Exact lattice region hypotheses over actual scoped raw observations.

Connectivity, edge metric, bounded hierarchy and geometry are provided
mathematical instruments. A region is a grouping hypothesis, not a known
object. Transforms are imagined coordinate maps, never sensory evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from fractions import Fraction
from hashlib import sha256
from math import lcm
import json
import re
from time import monotonic

import numpy as np

from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualFrameRef, VisualScope, VisualAdmission
from debilgi.reckoning.grid import _turned, COUNTS

VERSION="exact-lattice-structure-v1"
RELATIVE_VERSION="relative-boundary-structure-v1"
Run=tuple[int,int,int]  # local y, inclusive x, exclusive x


def _hash(x):
    return sha256(json.dumps(x,separators=(",",":"),sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True,slots=True)
class Limits:
    pixels:int=1_000_000
    levels:int=6
    union_passes:int=96
    candidates:int=40
    per_band:int=2
    runs:int=24_000
    transform_cells:int=4_000_000
    transform_count:int=320
    comparisons:int=72
    interval_steps:int=300_000
    memory_regions:int=160
    memory_runs:int=120_000
    memory_sources:int=64
    pair_proposals:int=100_000
    import_transform_cells:int=64_000_000
    # One actual frame at a time, preserving current raw sensor refs for the
    # others; no claim of exhaustive video perception or motion.
    frames_per_receipt:int=1


@dataclass(frozen=True,slots=True)
class Work:
    raw_pixels:int=0
    raw_edges:int=0
    levels:int=0
    union_passes:int=0
    edge_work:int=0
    candidate_masks:int=0
    eligible_components:int=0  # occurrences at sampled partitions, not distinct masks
    pool_covered_cells:int=0  # exact union before band ranking; no ground truth
    materialized_unique:int=0
    materialized_repeat:int=0
    materialized_over_runs:int=0
    relative_merges:int=0
    relative_pair_visits:int=0
    relative_sort_items:int=0
    relative_pointer_cells:int=0
    relative_committed_merges:int=0
    relative_changed_pairs:int=0
    relative_untouched_pairs:int=0
    relative_incremental_contracts:int=0
    relative_full_contracts:int=0
    relative_touch_aggregations:int=0
    relative_parent_materializations:int=0
    relative_group_cells:int=0
    relative_group_sort_items:int=0
    relative_fingerprint_cells:int=0
    relative_cost_seconds:float=0.0
    relative_reciprocal_seconds:float=0.0
    relative_contract_seconds:float=0.0
    relative_parent_seconds:float=0.0
    relative_conservation_seconds:float=0.0
    relative_sample_seconds:float=0.0
    retained_runs:int=0
    native_count_cells:int=0
    transform_count:int=0
    transform_cells:int=0
    pair_proposals:int=0
    comparisons:int=0
    interval_steps:int=0
    stopped:str|None=None


class _Stop(Exception):pass


class _Meter:
    def __init__(self,deadline,limits):
        self.deadline=deadline;self.limits=limits
        self.n={k:0 for k in Work.__dataclass_fields__ if k!="stopped"};self.stopped=None
    def check(self):
        if monotonic()>=self.deadline or self.stopped:
            self.stopped=self.stopped or "deadline";raise _Stop
    def add(self,k,n=1,cap=None):
        self.check()
        if cap is not None and self.n[k]+n>cap:
            self.stopped=k;raise _Stop
        self.n[k]+=n
    def snap(self):
        return Work(**self.n,stopped=self.stopped)


@dataclass(frozen=True,slots=True)
class Mask:
    width:int
    height:int
    runs:tuple[Run,...]
    area:int
    shape_sha256:str

    def __post_init__(self):
        if (type(self.width) is not int or type(self.height) is not int or self.width<1 or self.height<1
                or type(self.area) is not int or self.area<1 or type(self.runs) is not tuple or not self.runs):
            raise ValueError("Exact nonempty bounded mask")
        last=(-1,-1,-1);n=0
        for item in self.runs:
            if type(item) is not tuple or len(item)!=3 or any(type(x) is not int for x in item):
                raise ValueError("Canonical integer mask runs required")
            y,a,b=item
            if not(0<=y<self.height and 0<=a<b<=self.width) or y<last[0] or y==last[0] and a<=last[2]:
                raise ValueError("Nonoverlapping canonical mask runs required")
            n+=b-a;last=item
        if (n!=self.area or min(a for _,a,_ in self.runs)!=0 or max(b for _,_,b in self.runs)!=self.width
                or self.runs[0][0]!=0 or self.runs[-1][0]!=self.height-1
                or self.shape_sha256!=_hash((self.width,self.height,self.runs))):
            raise ValueError("Exact mask extent/cell count/digest required")

    def figure(self):
        # Existing native grid.Figure exact coordinate carrier, not compressed
        # descriptors. Materialization optional; stored form is row runs.
        return frozenset((x,y) for y,a,b in self.runs for x in range(a,b))

    @property
    def density(self):return Fraction(self.area,self.width*self.height)


def _mask(width,height,runs):
    runs=tuple(runs)
    return Mask(width,height,runs,sum(b-a for _,a,b in runs),_hash((width,height,runs)))


def _local_mask(flat,w):
    ys=flat//w;xs=flat%w
    x0,x1=int(xs.min()),int(xs.max())+1;y0,y1=int(ys.min()),int(ys.max())+1
    breaks=np.flatnonzero((np.diff(flat)!=1)|(np.diff(ys)!=0))+1
    starts=np.r_[0,breaks];ends=np.r_[breaks-1,len(flat)-1]
    return (x0,y0),_mask(x1-x0,y1-y0,((int(ys[s])-y0,int(xs[s])-x0,int(xs[e])-x0+1)
                                      for s,e in zip(starts,ends,strict=True)))


@dataclass(frozen=True,slots=True)
class Source:
    frame_ref:str
    source_sha256:str
    source_size:int
    decoder:str
    stream_index:int
    frame_index:int
    width:int
    height:int
    frame_rgb_sha256:str
    pts:int|None
    time_base:str|None


def _source(ref:VisualFrameRef):
    return Source(ref.ref_id,ref.source_sha256,ref.source_size,ref.decoder,ref.stream_index,ref.index,
                  ref.width,ref.height,ref.rgb_sha256,ref.pts,str(ref.time_base) if ref.time_base is not None else None)


@dataclass(frozen=True,slots=True)
class RelativeBoundary:
    """Exact edge statistics of a sampled connected partition, not object evidence.

    weakest_boundary_* describes one actual adjacent region with minimal
    upward-rounded contact mean (ties by deterministic graph edge order).
    """
    round_index:int
    interior_sum:int
    interior_contacts:int
    boundary_contacts:int
    weakest_boundary_sum:int
    weakest_boundary_contacts:int
    weakest_neighbor_root:int
    boundary_min:int
    margin:int
    min_required_scale:int

    def __post_init__(self):
        vals=tuple(getattr(self,k) for k in self.__dataclass_fields__)
        if any(type(x) is not int for x in vals):
            raise ValueError("Exact relative edge statistics required")
        if (self.round_index<0 or self.interior_contacts<0 or
                not 0<=self.interior_sum<=765*self.interior_contacts or
                not 0<self.weakest_boundary_contacts<=self.boundary_contacts or
                not 0<=self.weakest_boundary_sum<=765*self.weakest_boundary_contacts or
                self.weakest_neighbor_root<0 or not 0<=self.boundary_min<=765 or
                self.min_required_scale<0 or self.margin!=
                ((self.weakest_boundary_sum+self.weakest_boundary_contacts-1)//self.weakest_boundary_contacts-
                 self.interior_sum//max(1,self.interior_contacts))):
            raise ValueError("Invalid relative boundary ledger")


@dataclass(frozen=True,slots=True)
class Region:
    region_id:str
    source:Source
    origin:tuple[int,int]
    mask:Mask
    threshold:int|None
    outgoing_min:int
    persistence:int|None
    selected_rgb_sha256:str
    touches_frame:bool
    epistemic:str="observed_grouping_hypothesis"
    native_counts:tuple[tuple[str,int],...]=()
    relative:RelativeBoundary|None=None
    # Exact selected raw cell identity is source + origin + mask. The original
    # RGB residual lives in the raw sensor store, never inferred by this mask.


@dataclass(frozen=True,slots=True)
class Level:
    threshold:int
    components:int
    nontrivial:int
    joined_edges:int


@dataclass(frozen=True,slots=True)
class RelativeLevel:
    round_index:int
    components:int
    nontrivial:int
    joined_edges:int
    boundary_contacts:int
    adjacent_pairs:int
    total_merges:int
    lowest_need:int|None
    highest_last_merge_need:int|None
    interior_sum:int
    boundary_sum:int
    threshold:None=None  # no absolute edge threshold in this family
    partition_sha256:str|None=None  # canonical observed membership, not semantics
    contact_sha256:str|None=None  # canonical contacts and exact per-root statistics


@dataclass(frozen=True,slots=True)
class Transform:
    region_id:str
    quarters:int
    reflected:bool
    width:int
    height:int
    shape_sha256:str
    scale_x:str
    scale_y:str
    # Continuous normalization to a unit chart is an exact rational coordinate
    # map of occupied cell rectangles, NOT interpolated RGB or a new sensor.
    epistemic:str="imagined"


@dataclass(frozen=True,slots=True)
class Pattern:
    region:Region
    transforms:tuple[Transform,...]


@dataclass(frozen=True,slots=True)
class Comparison:
    prior_region_id:str
    current_region_id:str
    prior_source_sha256:str
    current_source_sha256:str
    quarters:int
    reflected:bool
    iou:Fraction
    prior_coverage:Fraction
    current_coverage:Fraction
    scale_x:Fraction
    scale_y:Fraction
    uniform:bool
    exact_mask:bool
    status:str  # geometric correspondence, never instance/class identity
    independent_source:bool  # distinct source and raw RGB digest; not iid worlds


@dataclass(frozen=True,slots=True)
class Study:
    scope:VisualScope
    source_sha256:str
    frame_ref:str
    status:str
    reason:str
    levels:tuple[Level|RelativeLevel,...]
    patterns:tuple[Pattern,...]
    comparisons:tuple[Comparison,...]
    covered_cells:int
    overlap_cells:int
    raw_cells:int
    prior_regions:int
    memory_regions:int
    memory_evictions:int
    work:Work
    elapsed:float
    comparison_complete:bool
    # Semantic object/identity claim deliberately absent.
    vocabulary:str=VERSION
    relative_engine:str="original"


def _edges(rgb,w,h,meter):
    meter.add("raw_pixels",w*h,meter.limits.pixels)
    values=np.frombuffer(rgb,dtype=np.uint8).reshape(h,w,3).astype(np.int16)
    ix=np.arange(w*h,dtype=np.int32).reshape(h,w)
    u=np.concatenate((ix[:,:-1].ravel(),ix[:-1,:].ravel()))
    v=np.concatenate((ix[:,1:].ravel(),ix[1:,:].ravel()))
    weights=np.concatenate((np.abs(values[:,1:]-values[:,:-1]).sum(axis=2,dtype=np.int16).ravel(),
                            np.abs(values[1:]-values[:-1]).sum(axis=2,dtype=np.int16).ravel()))
    meter.add("raw_edges",len(weights))
    return u,v,weights


def _levels(weights,maximum):
    if not len(weights):return (0,)
    hist=np.bincount(weights,minlength=766);cumulative=np.cumsum(hist)
    # Finite exploration schedule; values themselves are observed rank points,
    # not designated palette/color boundaries. Include native exact equality.
    fractions=(Fraction(1,8),Fraction(1,4),Fraction(1,2),Fraction(3,4),Fraction(7,8))
    levels={0}
    for q in fractions[:max(0,maximum-1)]:
        n=max(1,(len(weights)*q.numerator+q.denominator-1)//q.denominator)
        levels.add(int(np.searchsorted(cumulative,n)))
    return tuple(sorted(levels))


def _connected(parent,u,v,meter):
    """Exact monotone union via vectorized hooking and pointer shortening.
    A hook joins roots of an actual edge; strictly decreasing IDs rule out
    artificial cycles. Return only when all admitted edges have common roots.
    """
    while True:
        meter.add("union_passes",1,meter.limits.union_passes)
        meter.add("edge_work",len(u))
        a=parent[u];b=parent[v];different=a!=b
        if not np.any(different):return parent
        hi=np.maximum(a[different],b[different]);lo=np.minimum(a[different],b[different])
        np.minimum.at(parent,hi,lo)
        while True:
            meter.check()
            p=parent[parent]
            if np.array_equal(p,parent):break
            parent=p


def _regions(frame,ref,meter):
    u,v,weights=_edges(frame.rgb,frame.width,frame.height,meter);n=frame.width*frame.height
    parent=np.arange(n,dtype=np.int32);levels=[];bands={}
    raw=np.frombuffer(frame.rgb,dtype=np.uint8).reshape(n,3)
    pool=np.zeros(n,dtype=bool);materialized=set()
    try:
        for threshold in _levels(weights,meter.limits.levels):
            meter.check()
            active=weights<=threshold
            parent=_connected(parent,u[active],v[active],meter)
            counts=np.bincount(parent,minlength=n)
            roots=np.flatnonzero((counts>=2)&(counts<n))
            level=Level(threshold,int(np.count_nonzero(counts)),len(roots),int(active.sum()))
            meter.add("levels",1,meter.limits.levels)
            levels.append(level)
            meter.n["eligible_components"]+=len(roots)
            pool|=(counts[parent]>=2)&(counts[parent]<n)
            meter.n["pool_covered_cells"]=int(pool.sum())
            # Exact outgoing edge gap is a data-derived survival margin. Not
            # proof of a physical boundary: chains and occlusion may misgroup.
            a=parent[u];b=parent[v];cross=a!=b
            outside=np.full(n,766,dtype=np.int16)
            np.minimum.at(outside,a[cross],weights[cross]);np.minimum.at(outside,b[cross],weights[cross])
            meter.add("edge_work",len(weights))
            for band in range(1,n.bit_length()):
                meter.check()
                in_band=roots[(counts[roots]>=(1<<band))&(counts[roots]<(2<<band))]
                if not len(in_band):continue
                gaps=outside[in_band]-threshold
                ix=np.lexsort((in_band,-counts[in_band],-gaps))[:meter.limits.per_band]
                for root in in_band[ix]:
                    margin=int(outside[root])-threshold;area=int(counts[root])
                    old=bands.get(band,[])
                    rank=(margin,area)
                    if len(old)>=meter.limits.per_band and rank<=min((r.persistence,r.mask.area) for r in old):continue
                    meter.add("candidate_masks")
                    flat=np.flatnonzero(parent==root)
                    origin,mask=_local_mask(flat,frame.width)
                    ident=_hash((ref.ref_id,origin,mask.shape_sha256))
                    meter.n["materialized_repeat" if ident in materialized else "materialized_unique"]+=1
                    materialized.add(ident)
                    if len(mask.runs)>meter.limits.runs:
                        meter.n["materialized_over_runs"]+=1;continue
                    x,y=origin
                    native=()
                    if mask.area<=2048:  # bounded direct reuse of native Figure/COUNTS
                        meter.add("native_count_cells",mask.area)
                        figure=mask.figure()
                        native=tuple((name,fn(figure)) for name,fn in COUNTS.items())
                        if dict(native)["cells"]!=mask.area:raise ValueError("native exact Figure count mismatch")
                    r=Region(ident,_source(ref),origin,mask,threshold,int(outside[root]),margin,
                             sha256(raw[flat].tobytes()).hexdigest(),
                             x==0 or y==0 or x+mask.width==frame.width or y+mask.height==frame.height,
                             native_counts=native)
                    # Duplicated geometry across hierarchy levels not another
                    # independent vote. Preserve strongest observed margin.
                    combined={p.region_id:p for p in old}
                    if ident not in combined or rank>(combined[ident].persistence,combined[ident].mask.area):
                        combined[ident]=r
                    bands[band]=sorted(combined.values(),key=lambda z:(-z.persistence,-z.mask.area,z.region_id))[:meter.limits.per_band]
    except _Stop:
        pass
    retained=[];run_count=0
    # Resource allocation across sizes, not a semantic size/background rule.
    for band in sorted(bands):
        for r in bands[band]:
            if len(retained)>=meter.limits.candidates or run_count+len(r.mask.runs)>meter.limits.runs:continue
            retained.append(r);run_count+=len(r.mask.runs)
    meter.n["retained_runs"]=run_count
    covered=np.zeros(n,dtype=np.uint8);total=0
    for r in retained:
        x,y=r.origin;total+=r.mask.area
        for dy,a,b in r.mask.runs:
            covered[(y+dy)*frame.width+x+a:(y+dy)*frame.width+x+b]=1
    coverage=int(covered.sum())
    return tuple(levels),tuple(retained),coverage,total-coverage


def _render(mask:Mask,quarters:int,reflected:bool):
    """Exact D4 coordinate bijection, with native grid._turned axis convention.
    Array implementation avoids materializing every large Figure tuple.
    """
    arr=np.zeros((mask.height,mask.width),dtype=bool)
    for y,a,b in mask.runs:arr[y,a:b]=True
    if reflected:arr=arr[:,::-1]  # x -> -x; normalize chart origin
    # Native (x,y)->(-y,x) is clockwise in displayed y-down coordinates.
    axis=_turned((1,0),quarters)
    turn={(1,0):0,(0,1):1,(-1,0):2,(0,-1):3}[axis]
    arr=np.rot90(arr,-turn)
    _,out=_local_mask(np.flatnonzero(arr.ravel()),arr.shape[1])
    return out


def _transforms(region,meter):
    out=[];m=region.mask
    # Each member is a supplied exact geometric map; normalized chart is the
    # rational scale x/width,y/height. Identity/inverse for membership, no RGB.
    for q in range(4):
        for reflection in (False,True):
            if (meter.n["transform_cells"]+m.width*m.height>meter.limits.transform_cells
                    or meter.n["transform_count"]>=meter.limits.transform_count):return tuple(out)
            meter.add("transform_cells",m.width*m.height)
            meter.add("transform_count")
            shape=_render(m,q,reflection)
            meter.check()
            if shape.area!=m.area:raise ValueError("D4 exact cell identity violated")
            out.append(Transform(region.region_id,q,reflection,shape.width,shape.height,shape.shape_sha256,
                                 str(Fraction(1,shape.width)),str(Fraction(1,shape.height))))
    return tuple(out)


def _rows(mask):
    rows=[[] for _ in range(mask.height)]
    for y,a,b in mask.runs:rows[y].append((a,b))
    return rows


def _rational_overlap(a:Mask,b:Mask,meter):
    """Exact continuous cell-area comparison after rational axis scaling.
    Common integer chart via LCM, no raster interpolation or approximate color.
    """
    W=lcm(a.width,b.width);H=lcm(a.height,b.height)
    ax,bx=W//a.width,W//b.width;ay,by=H//a.height,H//b.height
    ar,br=_rows(a),_rows(b);i=j=inter=0
    while i<a.height and j<b.height:
        meter.add("interval_steps",1,meter.limits.interval_steps)
        thickness=min((i+1)*ay,(j+1)*by)-max(i*ay,j*by)
        aa,bb=ar[i],br[j];k=l=0
        while k<len(aa) and l<len(bb):
            meter.add("interval_steps",1,meter.limits.interval_steps)
            x0,x1=aa[k];z0,z1=bb[l]
            shared=min(x1*ax,z1*bx)-max(x0*ax,z0*bx)
            if shared>0:inter+=thickness*shared
            rightA=x1*ax;rightB=z1*bx
            if rightA<=rightB:k+=1
            if rightB<=rightA:l+=1
        ya=(i+1)*ay;yb=(j+1)*by
        if ya<=yb:i+=1
        if yb<=ya:j+=1
    A=a.area*ax*ay;B=b.area*bx*by
    return Fraction(inter,A+B-inter),Fraction(inter,A),Fraction(inter,B)


def _compare(current,prior,meter):
    """Search suggestions are geometry hypotheses; no semantic merging.
    Cheap observed density/aspect bounds rank a bounded comparison portfolio.
    All tried/omitted propositions counted and alternative matches retained.
    """
    proposals=[]
    for now in current:
        choices=[]
        for old in prior:
            if old.region.source.source_sha256==now.source.source_sha256 or old.region.source.frame_rgb_sha256==now.source.frame_rgb_sha256:
                continue
            for spec in old.transforms:
                meter.add("pair_proposals",1,meter.limits.pair_proposals)
                a,b=old.region.mask.density,now.mask.density
                extentA=Fraction(spec.width,spec.height);extentB=Fraction(now.mask.width,now.mask.height)
                exact=(spec.shape_sha256==now.mask.shape_sha256)
                bound=min(a,b)/max(a,b)
                aspect=min(extentA,extentB)/max(extentA,extentB)
                # All exact shape candidates prioritized; remaining choices by
                # actual geometric bound and relative aspect, not visual labels.
                choices.append((exact,bound,aspect,old,spec))
        choices.sort(key=lambda x:(not x[0],-x[1],-x[2],x[3].region.region_id,x[4].quarters,x[4].reflected))
        proposals.append((now,choices))
    out=[];complete=True
    # Fair across current candidate regions; at most a few proposals per region
    # under one shared cap. No claim of exhaustive match search under truncation.
    try:
        for rank in range(max((len(c) for _,c in proposals),default=0)):
            for now,choices in proposals:
                if rank>=len(choices):continue
                if meter.n["comparisons"]>=meter.limits.comparisons:return tuple(out),False
                exact,_,_,old,spec=choices[rank]
                meter.add("comparisons")
                sx=Fraction(now.mask.width,spec.width);sy=Fraction(now.mask.height,spec.height)
                if meter.n["transform_cells"]+old.region.mask.width*old.region.mask.height>meter.limits.transform_cells:
                    return tuple(out),False
                meter.add("transform_cells",old.region.mask.width*old.region.mask.height)
                meter.add("transform_count",1,meter.limits.transform_count)
                transformed=_render(old.region.mask,spec.quarters,spec.reflected)
                if transformed.shape_sha256!=spec.shape_sha256:raise ValueError("imagined shape digest mismatch")
                exact=transformed==now.mask  # digest is search key, not equality proof
                if exact:
                    iou=ca=cb=Fraction(1)
                else:
                    iou,ca,cb=_rational_overlap(transformed,now.mask,meter)
                status=("exact_same_chart" if exact else "exact_scaled_geometry" if iou==1 else "partial_geometry")
                out.append(Comparison(old.region.region_id,now.region_id,old.region.source.source_sha256,
                                      now.source.source_sha256,spec.quarters,spec.reflected,iou,ca,cb,sx,sy,
                                      sx==sy,exact,status,True))
    except _Stop:
        complete=False
    return tuple(out),complete


class StructureMemory:
    """Existing CognitiveCore-owned bounded structural records, no raw RGB.
    ConceptWeb is a lexical graph; no invented word/node/physical object fact.
    """
    def __init__(self,limits:Limits=Limits()):
        self.limits=limits;self._patterns={};self._studies={};self._sources={};self._evictions={}
    def patterns(self,scope):return tuple(self._patterns.get(scope,()))
    def snapshot(self,scope):return tuple(self._studies.get(scope,()))
    def observe(self,scope:VisualScope,admission:VisualAdmission,memory:SpatialObservationMemory,*,deadline:float,
                partition:str="global",relative_engine:str="original"):
        if partition not in {"global","relative"}:raise ValueError("Unknown structural partition family")
        if relative_engine not in {"original","incremental"}:raise ValueError("Unknown relative implementation")
        if partition!="relative" and relative_engine!="original":raise ValueError("Relative implementation requires relative partition")
        t0=monotonic();meter=_Meter(deadline,self.limits)
        if (type(scope) is not VisualScope or type(admission) is not VisualAdmission or admission.scope!=scope
                or admission.status not in {"admitted","partial_raw"} or not admission.references):
            return None
        canonical={r.ref_id:r for r in memory.references(scope)}
        if any(r.source_sha256!=admission.source_sha256 or canonical.get(r.ref_id)!=r for r in admission.references):
            return None
        prior=self.patterns(scope);processed=self._sources.setdefault(scope,set())
        ref=next((r for r in admission.references if r.ref_id not in processed and memory.frame(scope,r.ref_id) is not None),None)
        if ref is None or len(processed)>=self.limits.memory_sources:return None
        frame=memory.frame(scope,ref.ref_id);levels=();regions=();coverage=overlap=0;comparisons=();complete=False;patterns=[]
        try:
            if partition=="global":
                levels,regions,coverage,overlap=_regions(frame,ref,meter)
            else:
                from debilgi.cognition.relative_regions import relative_regions
                levels,regions,coverage,overlap=relative_regions(frame,ref,meter,engine=relative_engine)
            # Compare only against prior independently acquired source receipts.
            if not meter.stopped:
                try:comparisons,complete=_compare(regions,prior,meter)
                except _Stop:pass
            # Generate internal candidate transformations AFTER comparison and
            # before any future source; they never call the actual sensor.
            for r in sorted(regions,key=lambda z:(z.mask.width*z.mask.height,z.region_id)):
                imagined=()
                if not meter.stopped:
                    try:imagined=_transforms(r,meter)
                    except _Stop:pass
                patterns.append(Pattern(r,imagined))
        except _Stop:
            pass
        # Exact geometry remains even when raw bytes are later evicted; no
        # reconstructability of original RGB is claimed by this geometry store.
        stored=list(prior)+patterns;evicted=0
        while len(stored)>self.limits.memory_regions or sum(len(p.region.mask.runs) for p in stored)>self.limits.memory_runs:
            stored.pop(0);evicted+=1
        self._patterns[scope]=stored;processed.add(ref.ref_id)
        self._evictions[scope]=self._evictions.get(scope,0)+evicted
        if monotonic()>=deadline:
            meter.stopped=meter.stopped or "deadline";complete=False
        study=Study(scope,ref.source_sha256,ref.ref_id,"exhausted" if meter.stopped else "hypotheses",
                    meter.stopped or "observed raw grouping hypotheses and imagined geometry; no object identity",
                    levels,tuple(patterns),comparisons,coverage,overlap,ref.width*ref.height,len(prior),len(stored),
                    self._evictions[scope],meter.snap(),monotonic()-t0,complete,
                    vocabulary=VERSION if partition=="global" else RELATIVE_VERSION,relative_engine=relative_engine)
        self._studies.setdefault(scope,[]).append(study)
        # Keep only current receipt with its full candidates; memory is bounded
        # separately. No unbounded duplication of old raw mask ledgers.
        self._studies[scope]=self._studies[scope][-1:]
        return study

    def export(self,scope:VisualScope)->bytes:
        patterns=[asdict(p) for p in self.patterns(scope)]
        relative=any(p["region"]["relative"] is not None for p in patterns)
        # Preserve exact legacy global-only archive schema and replay.
        for p in patterns:
            if p["region"]["relative"] is None:del p["region"]["relative"]
        data={"version":RELATIVE_VERSION if relative else VERSION,"scope":asdict(scope),"patterns":patterns,
              "observed_refs":sorted(self._sources.get(scope,set()))}
        return json.dumps({"data":data,"sha256":_hash(data)},sort_keys=True,separators=(",",":")).encode()

    def import_snapshot(self,scope:VisualScope,encoded:bytes):
        """Trusted offline structural-only archive, no raw file access.
        Validate structure/digest/scope; integrity is not source authentication.
        """
        if type(encoded) is not bytes or len(encoded)>16*1024*1024:raise ValueError("Bounded structural snapshot required")
        if self.patterns(scope) or self._sources.get(scope):raise ValueError("Import into empty structural scope only")
        doc=json.loads(encoded);data=doc["data"]
        if doc["sha256"]!=_hash(data) or data["version"] not in {VERSION,RELATIVE_VERSION} or data["scope"]!=asdict(scope):
            raise ValueError("Structural archive digest/version/scope mismatch")
        refs=data["observed_refs"]
        if (len(refs)>self.limits.memory_sources or len(refs)!=len(set(refs)) or
                any(type(x) is not str or not re.fullmatch(r"[0-9a-f]{64}",x) for x in refs)):
            raise ValueError("Structural source cap")
        patterns=[];runs=0;ids=set();replay_cells=0
        if len(data["patterns"])>self.limits.memory_regions:raise ValueError("Structural region cap")
        for p in data["patterns"]:
            r=p["region"];m=r["mask"];source=Source(**r["source"])
            identity=(scope.guild_id,scope.channel_id,scope.actor_id,source.source_sha256,
                      source.stream_index,source.decoder,source.frame_index)
            observed_id=sha256(json.dumps(("visual-frame-v1",identity),separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
            if (type(source.width) is not int or type(source.height) is not int or
                    source.width<1 or source.height<1 or source.width*source.height>self.limits.pixels
                    or source.frame_ref!=observed_id
                    or any(type(x) is not str or not re.fullmatch(r"[0-9a-f]{64}",x)
                           for x in (source.source_sha256,source.frame_rgb_sha256,r["selected_rgb_sha256"]))
                    or len(m["runs"])>self.limits.runs or len(p["transforms"])>8):
                raise ValueError("Invalid archive bounds")
            mask=Mask(m["width"],m["height"],tuple(tuple(x) for x in m["runs"]),m["area"],m["shape_sha256"])
            relative=RelativeBoundary(**r["relative"]) if r.get("relative") is not None else None
            if relative is not None and (data["version"]!=RELATIVE_VERSION or
                    r["threshold"] is not None or r["persistence"] is not None or
                    relative.boundary_min!=r["outgoing_min"] or relative.interior_contacts>2*mask.area or
                    relative.boundary_contacts>4*mask.area or relative.weakest_neighbor_root>=source.width*source.height):
                raise ValueError("Relative archive evidence mismatch")
            if relative is None and (r["threshold"] is None or r["persistence"] is None):
                raise ValueError("Global region lacks its threshold ledger")
            region=Region(**{**r,"origin":tuple(r["origin"]),"mask":mask,"source":source,"relative":relative,
                             "native_counts":tuple(tuple(z) for z in r.get("native_counts",()))})
            x,y=region.origin
            if (any(type(z) is not int for z in region.origin) or region.region_id in ids or source.frame_ref not in refs or
                    region.region_id!=_hash((source.frame_ref,region.origin,mask.shape_sha256)) or
                    x<0 or y<0 or x+mask.width>source.width or y+mask.height>source.height or
                    source.width*source.height>self.limits.pixels or region.epistemic!="observed_grouping_hypothesis"):
                raise ValueError("Invalid scoped region archive")
            specs=[]
            for spec in p["transforms"]:
                t=Transform(**spec)
                if (t.region_id!=region.region_id or type(t.quarters) is not int or not 0<=t.quarters<4
                        or type(t.reflected) is not bool or t.epistemic!="imagined"):
                    raise ValueError("Invalid imagined geometry archive")
                replay_cells+=mask.width*mask.height
                if replay_cells>self.limits.import_transform_cells:raise ValueError("Structural replay cap")
                transformed=_render(mask,t.quarters,t.reflected)
                if (transformed.shape_sha256!=t.shape_sha256 or transformed.width!=t.width or transformed.height!=t.height
                        or t.scale_x!=str(Fraction(1,t.width)) or t.scale_y!=str(Fraction(1,t.height))):
                    raise ValueError("Imagined map replay mismatch")
                specs.append(t)
            runs+=len(mask.runs);ids.add(region.region_id);patterns.append(Pattern(region,tuple(specs)))
            if len(patterns)>self.limits.memory_regions or runs>self.limits.memory_runs or len(specs)>8:
                raise ValueError("Structural archive resource cap")
        self._patterns[scope]=patterns;self._sources[scope]=set(refs)
        return len(patterns)
