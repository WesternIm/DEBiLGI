"""Acquire a conditional boundary-choice method from observed D comparisons.

Supplied selector expressions are hypotheses. No ground-truth foreground,
fixed winning score, learned rule from scratch, or predicted future pixels.
A sealed method can be tested on genuinely new observations without refit.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from time import monotonic
import numpy as np

from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualAdmission, VisualScope, VisualFrameRef
from debilgi.cognition.visual_color_square import (
    ColorResearch, Study as ColorStudy, Profile, ColorWork, _Collector,
    _Meter as ColorMeter, _ColorStop, _profile, MAX_CAPTURE_CELLS, MAX_VIEW_CELLS,
)
from debilgi.cognition.visual_fill_square import FillWork, _FillMeter, _cost_chart, _levels
from debilgi.cognition.visual_motion import _Stop, _arrays, _representation
from debilgi.cognition.visual_square import Square, Work, _matches
from debilgi.cognition.structural_vision import Region as MaskRegion, _local_mask, _hash, _source
from debilgi.cognition.visual_stable_fill import View, _geometry, _iou
from debilgi.cognition.visual_research import ObservationRequest
from debilgi.play.media import VideoEvidence, VideoLimits

VERSION="conditional-boundary-selector-acquisition-v1"
MAX_METHOD_CELLS=4_000_000
MAX_METHOD_MASKS=96
MAX_METHOD_COMPARISONS=64
MAX_FRONTIER=4
BASELINE="gap"


@dataclass(frozen=True,slots=True)
class Rule:
    name:str
    quantity:str
    location:str  # at eligible threshold or use next measured increment
    expression:str


# Provided transparent finite vocabulary; the active method is not supplied.
RULES=(
    Rule("gap","numeric_gap","at","argmax(next_cost-current_cost)"),
    Rule("area_at","increment_area","at","argmax(increment_cells(t))"),
    Rule("area_before","increment_area","before","argmax(increment_cells(next(t)))"),
    Rule("new_color_at","introduced_colors","at","argmax(introduced_colors(t))"),
    Rule("new_color_before","introduced_colors","before","argmax(introduced_colors(next(t)))"),
    Rule("temporal_excess","cumulative_excess","at","argmax(cumulative_L1*N-cumulative_cells*total_L1)"),
    Rule("contrast_before","mean_drop","before","argmax(-change_contrast_to_prior(next(t)))"),
)


@dataclass(frozen=True,slots=True)
class MethodWork:
    rule_evaluations:int=0
    offered_levels:int=0
    masks:int=0
    mask_scan_cells:int=0
    geometry_cells:int=0
    selected_hash_cells:int=0
    comparisons:int=0
    stopped:str|None=None


class _MethodStop(Exception):pass


class _Meter:
    def __init__(self,square,prior=None):
        self.square=square
        self.n={k:getattr(prior,k) if prior is not None else 0 for k in MethodWork.__dataclass_fields__ if k!="stopped"}
        self.stopped=None
    def check(self):
        self.square.check()
    def add(self,k,n=1,cap=None):
        self.check()
        if cap is not None and self.n[k]+n>cap:
            self.stopped=k;raise _MethodStop
        self.n[k]+=n
    def geom(self,n):
        if self.n["geometry_cells"]+self.n["mask_scan_cells"]+n>MAX_METHOD_CELLS:
            self.stopped="method_cells";raise _MethodStop
        self.add("geometry_cells",n)
    def scan(self,n):
        if self.n["geometry_cells"]+self.n["mask_scan_cells"]+n>MAX_METHOD_CELLS:
            self.stopped="method_cells";raise _MethodStop
        self.add("mask_scan_cells",n)
    def snap(self):
        return MethodWork(**self.n,stopped=self.stopped or self.square.stopped)


@dataclass(frozen=True,slots=True)
class MaskEvidence:
    frame:VisualFrameRef
    counterpart_ref:VisualFrameRef
    square:Square
    threshold:int
    region:MaskRegion
    cost_sha256:str
    touches_square:bool
    foreground_edges:int
    background_edges:int
    boundary_edges:int
    changed_cells:int
    total_change:int
    captured_change:int
    area_fraction:Fraction
    captured_fraction:Fraction|None
    temporal_excess:Fraction|None


@dataclass(frozen=True,slots=True)
class Choice:
    slot:int
    frame_ref:str
    rule:str
    offered_levels:int
    best_value:Fraction|None
    tied_levels:tuple[int,...]
    mask_index:int|None
    status:str


@dataclass(frozen=True,slots=True)
class PairEvidence:
    slot:int
    square:Square
    first_ref:str
    second_ref:str
    content_pair:tuple[str,str]
    rule:str
    source_choice:int|None
    target_choice:int|None
    mask_intersection:int|None
    mask_iou:Fraction|None
    boundary_intersection:int|None
    boundary_iou:Fraction|None
    min_captured_fraction:Fraction|None
    min_temporal_excess:Fraction|None
    positive_recurrence:bool
    status:str


@dataclass(frozen=True,slots=True)
class Assessment:
    rule:str
    offered_slots:int
    scored_slots:tuple[int,...]
    positive_slots:tuple[int,...]
    distinct_positive_ref_pairs:int
    distinct_positive_content_pairs:int
    baseline_common_slots:tuple[int,...]
    eligible:bool
    dominates:tuple[str,...]=()


@dataclass(frozen=True,slots=True)
class Seal:
    # Fixed Q and seed from D; rules/eligibility and objective are frozen
    # supplied expressions, never selected from held-out values.
    square:Square
    seed_global:tuple[int,int]
    discovery_slot:int
    rules:tuple[Rule,...]
    start_index:int
    count:int
    sealed_at:float


@dataclass(frozen=True,slots=True)
class ValidationResult:
    rule:str
    scored_slots:tuple[int,...]
    positive_slots:tuple[int,...]
    comparable_slots:tuple[int,...]
    shape_or_boundary_strict:bool
    no_worse_all:bool
    status:str


@dataclass(frozen=True,slots=True)
class Study:
    color:ColorStudy
    scope:VisualScope
    source_sha256:str
    status:str
    reason:str
    rules:tuple[Rule,...]
    expected_slots:int
    choices:tuple[Choice,...]
    masks:tuple[MaskEvidence,...]
    evidence:tuple[PairEvidence,...]
    assessments:tuple[Assessment,...]
    frontier:tuple[str,...]
    seal:Seal|None=None
    request:ObservationRequest|None=None
    extension_status:str|None=None
    extension_reason:str|None=None
    extension_received_at:float|None=None
    validation_references:tuple[VisualFrameRef,...]=()
    validation_profiles:tuple[Profile,...]=()
    validation_choices:tuple[Choice,...]=()
    validation_masks:tuple[MaskEvidence,...]=()
    validation_evidence:tuple[PairEvidence,...]=()
    validation_results:tuple[ValidationResult,...]=()
    survivors:tuple[str,...]=()
    extension_new_references:int=0
    extension_reused_references:int=0
    validation_expected_slots:int=0
    work:Work=Work()
    method_work:MethodWork=MethodWork()
    extension_fill_work:FillWork|None=None
    extension_color_work:ColorWork|None=None
    vocabulary:str=VERSION


def _rank(rule,p):
    levels=p.levels
    # Same offered proper non-seed thresholds for every method. This
    # baseline is ONE alternative gap slot, not the full original top3.
    offered=[]
    N=p.square.cells;T=levels[-1].cumulative_change_sum
    for i,cur in enumerate(levels[:-1]):
        if cur.value==0:continue
        nxt=levels[i+1]
        chosen=cur if rule.location=="at" else nxt
        if rule.quantity=="numeric_gap":
            value=cur.gap
        elif rule.quantity=="increment_area":
            value=chosen.increment_cells
        elif rule.quantity=="introduced_colors":
            value=chosen.introduced_colors
        elif rule.quantity=="cumulative_excess":
            value=cur.cumulative_change_sum*N-cur.cumulative_cells*T
        elif rule.quantity=="mean_drop":
            d=chosen.change_contrast_to_prior
            value=None if d is None else -d
        else:raise ValueError("Unknown supplied boundary quantity")
        if value is not None:offered.append((Fraction(value),cur.value))
    if not offered:return 0,None,()
    best=max(v for v,_ in offered)
    return len(offered),best,tuple(t for v,t in offered if v==best)


def _materialize(p,rgb,cost,changes,threshold,meter):
    q=p.square;N=q.cells
    meter.add("masks",cap=MAX_METHOD_MASKS)
    meter.scan(N)
    flat=np.flatnonzero(cost<=threshold)
    if not 0<len(flat)<N:raise ValueError("Selector must be proper attained level")
    local,mask=_local_mask(flat,q.side)
    origin=q.x+local[0],q.y+local[1]
    level=next(r for r in p.levels if r.value==threshold)
    if mask.area!=level.cumulative_cells:raise ValueError("Mask/profile area mismatch")
    selected=rgb.reshape(-1,3)[flat]
    meter.square.take("hash_cells",mask.area)
    meter.add("selected_hash_cells",mask.area)
    digest=sha256(selected.tobytes(order="C")).hexdigest()
    ox,oy=origin
    region=MaskRegion(_hash((p.frame.ref_id,origin,mask.shape_sha256)),_source(p.frame),
                      origin,mask,threshold,level.next_level,level.gap,digest,
                      ox==0 or oy==0 or ox+mask.width==p.frame.width or oy+mask.height==p.frame.height,
                      epistemic="conditional_selector_mask_hypothesis")
    view=View(p.frame,q,p.seed_global,threshold,mask.area,region,"conditional_mask",p.crop_rgb_sha256,p.cost_sha256)
    geom=_geometry(view,meter)
    temporal=changes.reshape(N)[flat]
    captured=int(temporal.sum(dtype=np.int64));changed=int(np.count_nonzero(temporal))
    total=int(changes.sum(dtype=np.int64))
    if captured!=level.cumulative_change_sum or changed!=level.cumulative_changed_cells:
        raise ValueError("Actual mask temporal mass differs from profile")
    area=Fraction(mask.area,N)
    mass=Fraction(captured,total) if total else None
    local_x,local_y=local
    touches=local_x==0 or local_y==0 or local_x+mask.width==q.side or local_y+mask.height==q.side
    return MaskEvidence(p.frame,p.counterpart_ref,q,threshold,region,p.cost_sha256,touches,
                        geom.foreground_edges,geom.background_edges,len(geom.boundary),
                        changed,total,captured,area,mass,None if mass is None else mass-area),geom


def _choice(slot,p,rgb,cost,changes,rule,meter,choices,masks,cache):
    meter.add("rule_evaluations")
    offered,best,ties=_rank(rule,p)
    meter.add("offered_levels",offered)
    index=None;geom=None
    status="no_offered_level" if not ties else "ambiguous_tie" if len(ties)>1 else "selected"
    if len(ties)==1:
        t=ties[0]
        if t not in cache:
            mask,geom=_materialize(p,rgb,cost,changes,t,meter)
            index=len(masks);masks.append(mask);cache[t]=(index,geom)
        index,geom=cache[t]
    ci=len(choices)
    choices.append(Choice(slot,p.frame.ref_id,rule.name,offered,best,ties,index,status))
    return ci,index,geom


def _empty(slot,q,a,b,rule,status,ci=None,cj=None):
    return PairEvidence(slot,q,a.ref_id,b.ref_id,(a.rgb_sha256,b.rgb_sha256),rule,ci,cj,
                        None,None,None,None,None,None,False,status)


def _pair(slot,left,right,rules,meter,choices,masks,rows):
    p,a,cost_a,changes_a=left
    r,b,cost_b,changes_b=right
    if p.square!=r.square or p.frame!=r.counterpart_ref or r.frame!=p.counterpart_ref:
        raise ValueError("Method pair must use exact reciprocal actual anchor origin")
    q=p.square
    ca={};cb={}
    for rule in rules:
        i,mi,ga=_choice(slot,p,a,cost_a,changes_a,rule,meter,choices,masks,ca)
        j,mj,gb=_choice(slot,r,b,cost_b,changes_b,rule,meter,choices,masks,cb)
        if mi is None or mj is None:
            rows.append(_empty(slot,q,p.frame,r.frame,rule.name,"unresolved_choice",i,j));continue
        aa,bb=masks[mi],masks[mj]
        meter.add("comparisons",cap=MAX_METHOD_COMPARISONS)
        meter.geom(len(ga.cells)+len(gb.cells)+len(ga.boundary)+len(gb.boundary))
        if p.frame.rgb_sha256==r.frame.rgb_sha256 or aa.total_change==0 or bb.total_change==0:
            rows.append(_empty(slot,q,p.frame,r.frame,rule.name,"duplicate_or_no_change",i,j));continue
        inter,siou=_iou(ga.cells,gb.cells);bi,biou=_iou(ga.boundary,gb.boundary)
        mass=min(aa.captured_fraction,bb.captured_fraction)
        excess=min(aa.temporal_excess,bb.temporal_excess)
        proper=all((aa.foreground_edges,aa.background_edges,aa.boundary_edges,
                    bb.foreground_edges,bb.background_edges,bb.boundary_edges))
        positive=bool(proper and siou and biou and mass>0)
        rows.append(PairEvidence(slot,q,p.frame.ref_id,r.frame.ref_id,
                    (p.frame.rgb_sha256,r.frame.rgb_sha256),rule.name,i,j,inter,siou,bi,biou,mass,excess,
                    positive,"scored" if proper else "non_discriminating"))


def _score(r):
    return r.mask_iou,r.boundary_iou,r.min_captured_fraction,r.min_temporal_excess


def _assess(rules,rows,expected):
    by={r.name:{x.slot:x for x in rows if x.rule==r.name and x.status=="scored"} for r in rules}
    result=[]
    for rule in rules:
        scored=by[rule.name];positive=[x for x in scored.values() if x.positive_recurrence]
        ref_pairs={(x.first_ref,x.second_ref) for x in positive}
        # Reverse replay is not independent recurrence for this stationary
        # proxy; canonical content pair eliminates duplicate/reverse votes.
        content_pairs={tuple(sorted(x.content_pair)) for x in positive}
        eligible=len(ref_pairs)>=2 and len(content_pairs)>=2
        domin=[]
        for other in rules:
            if other.name==rule.name:continue
            rival=by[other.name]
            if not rival or not set(rival)<=set(scored):continue
            if not all(all(a>=b for a,b in zip(_score(scored[k]),_score(v),strict=True)) for k,v in rival.items()):
                continue
            geometry_strict=any(scored[k].mask_iou>v.mask_iou or scored[k].boundary_iou>v.boundary_iou
                                for k,v in rival.items())
            if geometry_strict or set(scored)>set(rival):
                domin.append(other.name)
        result.append(Assessment(rule.name,expected,tuple(scored),tuple(x.slot for x in positive),
                     len(ref_pairs),len(content_pairs),tuple(k for k in scored if k in by.get(BASELINE,{})),
                     eligible,tuple(domin)))
    eligible=[x for x in result if x.eligible]
    frontier=tuple(x.rule for x in eligible if not any(x.rule in y.dominates for y in eligible))
    return tuple(result),frontier


def _validation(rules,rows):
    # No new selection or fit; only evaluate the presealed rules.
    scored={r.name:{x.slot:x for x in rows if x.rule==r.name and x.status=="scored"} for r in rules}
    baseline=scored[BASELINE]
    out=[];survivors=[]
    for r in rules:
        m=scored[r.name];positive=tuple(k for k,x in m.items() if x.positive_recurrence)
        comparable=tuple(k for k in m if k in baseline)
        strict=no_worse=False
        content_pairs={tuple(sorted(x.content_pair)) for x in m.values()}
        if len(m)==2 and len(content_pairs)!=2:
            status="unresolved_duplicate_pairs"
        elif len(m)!=2 or len(positive)!=2:
            status="unresolved" if len(m)!=2 else "recurrence_refuted"
        elif r.name==BASELINE:
            status="baseline_recurrence"
        elif len(comparable)!=2:
            status="recurrence_baseline_unavailable"
        else:
            no_worse=all(all(a>=b for a,b in zip(_score(m[k]),_score(baseline[k]),strict=True)) for k in comparable)
            strict=any(m[k].mask_iou>baseline[k].mask_iou or m[k].boundary_iou>baseline[k].boundary_iou for k in comparable)
            status="relative_proxy_gain" if no_worse and strict else "recurrence_without_relative_gain"
            if status=="relative_proxy_gain":survivors.append(r.name)
        out.append(ValidationResult(r.name,tuple(m),positive,comparable,strict,no_worse,status))
    return tuple(out),tuple(survivors)


@dataclass(frozen=True,slots=True)
class _FrozenInput:
    frame:VisualFrameRef
    counterpart_ref:VisualFrameRef
    square:Square
    pair_index:int
    seed_global:tuple[int,int]
    seed_rgb:tuple[int,int,int]
    crop_rgb_sha256:str
    cost_sha256:str
    levels:tuple


class BoundaryResearch(ColorResearch):
    def begin(self,memory:SpatialObservationMemory,scope:VisualScope,evidence:VideoEvidence,
              admission:VisualAdmission,sensor_limits:VideoLimits,*,deadline:float):
        captured=[]
        color=super().begin(memory,scope,evidence,admission,sensor_limits,deadline=deadline,
                           profile_capture=lambda p,f,rgb,cost,changes:captured.append((p,rgb,cost,changes)))
        if color is None:return None
        job=self._jobs[(scope,evidence.source_sha256)]
        meter=_Meter(job.meter);choices=[];masks=[];rows=[];assessments=();frontier=()
        seal=request=None
        selected=[r for r in color.fill.regions if r.selected]
        status,reason="no_acquired_method","No supplied selector with repeated discriminating actual recurrence"
        try:
            meter.check()
            for slot,region in enumerate(selected):
                views=[v for v in captured if v[0].square==region.square]
                if len(views)!=2:continue
                _pair(slot,*views,RULES,meter,choices,masks,rows)
            assessments,frontier=_assess(RULES,rows,len(selected))
            if color.status!="profiled_unresolved" or len(captured)!=2*len(selected):
                status,reason="incomplete_discovery_profiles","Partial color discovery cannot seal a complete method portfolio"
            elif len(frontier)>MAX_FRONTIER:
                status,reason="ambiguous_methods","Nondominated methods exceed continuation capacity"
            elif any(r!=BASELINE for r in frontier):
                # Fixed Q allocation from original observed variation
                # among actual slots shared by all selected rules and
                # baseline. Never infer a new region from V.
                names=set(frontier)|{BASELINE}
                common=[i for i in range(len(selected)) if all(any(x.slot==i and x.rule==name and x.status=="scored"
                                                                for x in rows) for name in names)]
                status,reason="no_comparable_forecast","No sufficiently supported common D square with baseline"
                if common:
                    highest=max(selected[i].mean_change for i in common)
                    tied=[i for i in common if selected[i].mean_change==highest]
                    if len(tied)!=1:
                        status,reason="ambiguous_square","Equal observed variation among continuation squares"
                    else:
                        i=tied[0];q=selected[i].square
                        p=next(v[0] for v in captured if v[0].square==q)
                        N=q.cells;rules=tuple(r for r in RULES if r.name in names)
                        start=color.fill.discovery_references[-1].index+1
                        source_count=(evidence.gif_sequence.frame_count-start if evidence.gif_sequence else 3)
                        capacity=min(sensor_limits.max_frames,sensor_limits.max_rgb_bytes//(3*evidence.width*evidence.height))
                        if evidence.gif_sequence is not None:capacity=min(capacity,evidence.gif_window_capacity or 0)
                        old_work=color.fill.fill_work
                        left=self.limits.max_exact_cells-meter.square.n["exact_cells"]
                        graph_left=self.fill_limits.max_graph_steps-old_work.graph_steps
                        # Conservative declared 3 new charts, 4 paired
                        # profiles; no V-affected horizon/threshold tuning.
                        cells_left=MAX_METHOD_CELLS-meter.n["geometry_cells"]-meter.n["mask_scan_cells"]
                        already=any(r.source_sha256==evidence.source_sha256 and
                                    r.stream_index==evidence.stream_index and r.decoder==evidence.decoder and
                                    start<=r.index<start+3 for r in memory.references(scope))
                        if (source_count>=3 and capacity>=3 and not evidence.end_reached and not already and
                            N<=MAX_VIEW_CELLS and 4*N<=MAX_CAPTURE_CELLS and
                            left>=(45+4*len(rules))*N and graph_left>=24*N+3 and
                            cells_left>=36*len(rules)*N and
                            meter.n["masks"]+4*len(rules)<=MAX_METHOD_MASKS and
                            meter.n["comparisons"]+2*len(rules)<=MAX_METHOD_COMPARISONS):
                            meter.check()
                            seal=Seal(q,p.seed_global,i,rules,start,3,monotonic())
                            request=ObservationRequest(evidence.source_sha256,start,3,
                                "new actual frames for fixed conditional boundary selectors and common square",monotonic())
                            status,reason="requested",request.reason
                        else:
                            status,reason="no_new_origin","Source or conservative shared/experimental budget cannot cover 3 new frames"
        except (_Stop,_MethodStop):
            status,reason="exhausted",f"Boundary method budget: {meter.stopped or job.meter.stopped}"
        if monotonic()>=deadline:
            job.meter.stopped=job.meter.stopped or "deadline"
            status,reason,request="exhausted",f"Boundary method budget: {job.meter.stopped}",None
        result=Study(color,scope,evidence.source_sha256,status,reason,RULES,len(selected),tuple(choices),tuple(masks),tuple(rows),
                     assessments,frontier,seal,request,work=job.meter.snap(),method_work=meter.snap())
        job.current=result
        return result

    def finish(self,memory:SpatialObservationMemory,study:Study,evidence:VideoEvidence,*,admit):
        job=self._jobs.get((study.scope,study.source_sha256))
        if job is None or job.current is not study or study.status!="requested" or study.request is None or study.seal is None:
            raise ValueError("Outstanding boundary selector receipt required")
        seal=study.seal;request=study.request;received=monotonic()
        meter=_Meter(job.meter,study.method_work)
        f_meter=_FillMeter(job.meter,self.fill_limits)
        f_meter.n.update({k:getattr(study.color.fill.fill_work,k) for k in FillWork.__dataclass_fields__ if k!="stopped"})
        # Additional V color profile payload has its own same-size bounded
        # meter; D retained profile payload is not overwritten.
        c_meter=ColorMeter(job.meter,_Collector())
        refs=();new=reused=0;profiles=[];choices=[];masks=[];rows=[];results=();survivors=()
        status,reason="unknown","No complete untouched V selector window"
        if received>=job.meter.deadline:job.meter.stopped=job.meter.stopped or "deadline"
        if evidence.source_sha256!=request.source_sha256 or evidence.start_index!=request.start_index or len(evidence.frames)>3:
            reason="Sensor response did not match sealed selector window"
        elif job.meter.stopped or not evidence.frames:
            status="exhausted" if job.meter.stopped or evidence.status=="timeout" else "unknown"
            reason="No actual continuation within deadline"
        elif _representation(evidence)!=job.representation:
            reason="Raw representation changed"
        else:
            receipt=admit(study.scope,evidence,deadline=job.meter.deadline)
            refs,new,reused=receipt.references,receipt.new_references,receipt.reused_references
            prior=study.color.fill.discovery_references
            arrays=_arrays(memory,study.scope,refs,self.limits)
            if (len(refs)==3 and _matches(study.scope,evidence,receipt) and
                    not {r.ref_id for r in prior}.intersection(r.ref_id for r in refs) and arrays is not None):
                q=seal.square;N=q.cells;sx,sy=seal.seed_global;x,y=sx-q.x,sy-q.y
                old_hashes={r.rgb_sha256 for r in prior}
                try:
                    charts={}
                    for slot in range(2):
                        a,b=refs[slot:slot+2]
                        # Held-out indices can repeat old RGB or each other;
                        # such replay cannot confirm a new method.
                        if (a.rgb_sha256 in old_hashes or b.rgb_sha256 in old_hashes or
                                a.rgb_sha256==b.rgb_sha256):
                            for rule in seal.rules:rows.append(_empty(slot,q,a,b,rule.name,"duplicate_future_content"))
                            continue
                        va,vb=q.view(arrays[slot]),q.view(arrays[slot+1])
                        f_meter.distance("temporal_cells",N)
                        changes=np.abs(va.astype(np.int16)-vb.astype(np.int16)).sum(axis=2,dtype=np.int16)
                        pair=[]
                        for frame,counterpart,rgb in ((a,b,va),(b,a,vb)):
                            if frame.ref_id not in charts:
                                crop_hash=f_meter.digest("crop_hash_cells",N,rgb)
                                cost=_cost_chart(rgb,(x,y),f_meter)
                                cost_hash=f_meter.digest("map_hash_cells",N,cost)
                                charts[frame.ref_id]=(cost,crop_hash,cost_hash,_levels(cost,f_meter))
                            cost,crop_hash,cost_hash,levels=charts[frame.ref_id]
                            f=_FrozenInput(frame,counterpart,q,a.index,seal.seed_global,
                                           tuple(int(k) for k in rgb[y,x]),crop_hash,cost_hash,levels)
                            c_meter.add("captured_views");c_meter.add("captured_cells",N)
                            p=_profile(f,rgb,cost,changes,c_meter)
                            profiles.append(p);pair.append((p,rgb,cost,changes))
                        _pair(slot,*pair,seal.rules,meter,choices,masks,rows)
                    results,survivors=_validation(seal.rules,rows)
                    unresolved=any(v.status.startswith("unresolved") or v.status=="recurrence_baseline_unavailable" for v in results)
                    status=("gain_with_unresolved_rivals" if survivors and unresolved else
                            "ambiguous_relative_gain" if len(survivors)>1 else
                            "conditional_relative_gain" if survivors else
                            "unresolved_validation" if unresolved else "no_validated_relative_gain")
                    reason="Fixed selector rules evaluated on wholly-new actual pairs, not pixel predictions or semantic truth"
                except (_Stop,_MethodStop,_ColorStop):
                    status,reason,survivors="exhausted",f"Boundary V budget: {meter.stopped or c_meter.stopped or job.meter.stopped}",()
            else:
                reason="Short, repeated, inconsistent or missing actual V origins"
        if monotonic()>=job.meter.deadline:
            job.meter.stopped=job.meter.stopped or "deadline"
            status,reason,survivors="exhausted",f"Boundary V budget: {job.meter.stopped}",()
        result=replace(study,status=status,reason=reason,extension_status=evidence.status,
                       extension_reason=evidence.reason,extension_received_at=received,
                       validation_references=refs,validation_profiles=tuple(profiles),validation_choices=tuple(choices),
                       validation_masks=tuple(masks),validation_evidence=tuple(rows),validation_results=results,
                       survivors=survivors,extension_new_references=new,extension_reused_references=reused,
                       validation_expected_slots=2,work=job.meter.snap(),method_work=meter.snap(),
                       extension_fill_work=f_meter.snap(),extension_color_work=c_meter.snap())
        job.current=result
        return result
