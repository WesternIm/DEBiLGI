"""Bounded comparisons of competing observed square-fill boundaries.

Observed anchor comparisons are retrospective. A later native request can
test a fixed condition, without selecting another target threshold. No
semantic object, tracker, invented pixels or clipped comparison.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from time import monotonic
from hashlib import sha256

import numpy as np

from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualAdmission, VisualFrameRef, VisualScope
from debilgi.cognition.structural_vision import Region as MaskRegion, _hash, _local_mask, _source
from debilgi.cognition.visual_fill_square import FillResearch, Study as FillStudy, FillWork, _FillMeter, _cost_chart
from debilgi.cognition.visual_motion import _Stop, _arrays, _l1, _representation
from debilgi.cognition.visual_research import ObservationRequest
from debilgi.cognition.visual_square import Pair, Square, Work, _matches, _pairs
from debilgi.play.media import VideoEvidence, VideoLimits
from debilgi.reckoning.grid import Cell, Figure, COUNTS

VERSION = "observed-conditional-boundary-comparison-v1"
_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True, slots=True)
class StabilityWork:
    comparisons: int = 0
    geometry_cells: int = 0
    appearance_cells: int = 0
    appearance_hash_cells: int = 0
    frozen_views: int = 0
    stopped: str | None = None


class _StabilityMeter:
    # Computational limits on the new tool, in addition to all inherited
    # square/fill/deadline caps. Never a color or area acceptance threshold.
    MAX_COMPARISONS = 200
    MAX_GEOMETRY_CELLS = 4_000_000

    def __init__(self, fill, previous=None):
        self.fill = fill
        self.square = fill.square
        self.n = {k: getattr(previous, k) if previous is not None else 0
                  for k in StabilityWork.__dataclass_fields__ if k != "stopped"}

    def add(self, key, amount=1, cap=None):
        self.square.check()
        if cap is not None and self.n[key]+amount > cap:
            self.square.stopped = key
            raise _Stop
        self.n[key] += amount

    def geom(self, n):
        self.add("geometry_cells", n, self.MAX_GEOMETRY_CELLS)

    def snap(self):
        return StabilityWork(**self.n, stopped=self.square.stopped)


@dataclass(frozen=True, slots=True)
class View:
    frame: VisualFrameRef
    square: Square
    seed: Cell  # absolute source coordinate
    threshold: int
    area: int
    region: MaskRegion | None
    status: str
    crop_rgb_sha256: str | None = None
    cost_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class Geometry:
    cells: Figure
    boundary: frozenset[tuple[int, int, int, int]]  # directed actual interior crossing
    foreground_edges: int
    background_edges: int


@dataclass(frozen=True, slots=True)
class Comparison:
    square: Square
    source_ref: str
    target_ref: str
    source_region_id: str
    target_region_id: str
    source_threshold: int
    target_threshold: int
    shift: Cell
    source_area: int
    target_area: int
    source_foreground_edges: int
    target_foreground_edges: int
    source_background_edges: int
    target_background_edges: int
    source_boundary_edges: int
    target_boundary_edges: int
    source_outside_square: int
    target_inverse_outside_square: int
    source_outside_frame: int
    target_inverse_outside_frame: int
    source_boundary_outside_square: int
    target_inverse_boundary_outside_square: int
    identity_intersection: int
    identity_iou: Fraction
    identity_boundary_intersection: int
    identity_boundary_iou: Fraction | None
    identity_geometry_status: str  # descriptive; no prospective identity claim
    moved_intersection: int | None
    moved_iou: Fraction | None
    moved_boundary_intersection: int | None
    moved_boundary_iou: Fraction | None
    shape_gain: Fraction | None
    boundary_gain: Fraction | None
    support_cells: int
    support_sha256: str | None
    appearance_rgb_sha256: tuple[str, ...]  # source, target, same source coords in target, same target coords in source
    correspondence_l1: int | None
    identity_source_l1: int | None
    identity_target_l1: int | None
    appearance_gain: int | None
    normalized_appearance_gain: Fraction | None
    status: str


@dataclass(frozen=True, slots=True)
class Hypothesis:
    square: Square
    shift: Cell
    anchor_pair_index: int
    anchor_comparison_indices: tuple[int, ...]  # equivalent future condition evidence, not independent votes
    origin: View  # independently derived target view on second observed anchor frame
    anchor_selected_at: float


@dataclass(frozen=True, slots=True)
class PlanPoint:
    index: int
    seed: Cell
    in_square: bool


@dataclass(frozen=True, slots=True)
class Follow:
    hypothesis: Hypothesis
    expected_pairs: int
    views: tuple[View, ...]
    comparisons: tuple[Comparison, ...]
    pair_statuses: tuple[str, ...]  # exact ordered expected-pair status incl missing geometry
    status: str


@dataclass(frozen=True, slots=True)
class Study:
    fill: FillStudy
    scope: VisualScope
    source_sha256: str
    status: str
    reason: str
    anchor_comparisons: tuple[Comparison, ...]
    frontier_indices: tuple[int, ...]
    frontier_conditions: int
    discovery_follows: tuple[Follow, ...]
    sealed: tuple[Hypothesis, ...] = ()
    sealed_at: float | None = None
    planned_paths: tuple[tuple[PlanPoint, ...], ...] = ()
    planned_new_count: int = 0
    request: ObservationRequest | None = None
    extension_status: str | None = None
    extension_reason: str | None = None
    extension_received_at: float | None = None
    validation_references: tuple[VisualFrameRef, ...] = ()
    validation_follows: tuple[Follow, ...] = ()
    survivors: tuple[Hypothesis, ...] = ()
    extension_new_references: int = 0
    extension_reused_references: int = 0
    work: Work = Work()
    fill_work: FillWork = FillWork()
    stability_work: StabilityWork = StabilityWork()
    vocabulary: str = VERSION


def _inside(q, point):
    x, y = point
    return q.x <= x < q.x+q.side and q.y <= y < q.y+q.side


def _frame_inside(frame, point):
    x, y = point
    return 0 <= x < frame.width and 0 <= y < frame.height


def _view(f, r):
    return View(f.frame, f.square, f.seed_global, r.threshold, r.region.mask.area,
                r.region, "conditional_mask", f.crop_rgb_sha256, f.cost_sha256)


def _geometry(view, meter):
    r, q = view.region, view.square
    if r is None:
        raise ValueError("No conditional mask geometry")
    meter.geom(r.mask.area)
    ox, oy = r.origin
    cells = frozenset((ox+x, oy+y) for x, y in r.mask.figure())
    if len(cells) != view.area or any(not _inside(q, p) for p in cells):
        raise ValueError("Invalid absolute native Figure")
    meter.geom(4*len(cells))
    fg = sum((x+dx, y+dy) in cells for x, y in cells for dx, dy in ((1, 0), (0, 1)))
    boundary = frozenset((x, y, dx, dy) for x, y in cells for dx, dy in _DIRECTIONS
                         if _inside(q, (x+dx,y+dy)) and (x+dx,y+dy) not in cells)
    bg = 2*q.side*(q.side-1)-fg-len(boundary)
    if bg < 0:
        raise ValueError("Invalid interior edge partition")
    return Geometry(cells, boundary, fg, bg)


def _move(points, dx, dy):
    return frozenset((x+dx, y+dy) for x,y in points)


def _move_edges(edges, dx, dy):
    return frozenset((x+dx,y+dy,u,v) for x,y,u,v in edges)


def _edge_inside(q, e):
    x,y,dx,dy=e
    return _inside(q,(x,y)) and _inside(q,(x+dx,y+dy))


def _iou(a,b):
    n = len(a & b)
    d = len(a)+len(b)-n
    return n, Fraction(n,d) if d else None


def _compare(a, b, ga, gb, dx, dy, raw_a, raw_b, meter):
    if a.square != b.square or b.frame.index != a.frame.index+1:
        raise ValueError("Adjacent actual views of same square required")
    q = a.square
    meter.add("comparisons", cap=meter.MAX_COMPARISONS)
    meter.geom(3*(len(ga.cells)+len(gb.cells)+len(ga.boundary)+len(gb.boundary)))
    moved, reverse = _move(ga.cells, dx,dy), _move(gb.cells,-dx,-dy)
    edges, redges = _move_edges(ga.boundary,dx,dy), _move_edges(gb.boundary,-dx,-dy)
    out_a = sum(not _inside(q,p) for p in moved)
    out_b = sum(not _inside(q,p) for p in reverse)
    frame_a = sum(not _frame_inside(b.frame,p) for p in moved)
    frame_b = sum(not _frame_inside(a.frame,p) for p in reverse)
    bound_a = sum(not _edge_inside(q,e) for e in edges)
    bound_b = sum(not _edge_inside(q,e) for e in redges)
    ident, ident_iou = _iou(ga.cells,gb.cells)
    ident_b, ident_biou = _iou(ga.boundary,gb.boundary)
    discriminating=all((ga.foreground_edges,gb.foreground_edges,ga.background_edges,gb.background_edges,
                        len(ga.boundary),len(gb.boundary)))
    stationary=("stationary_exact_geometry" if discriminating and ident_iou==1 and ident_biou==1
                else "stationary_not_exact" if discriminating else "non_discriminating")
    inter=miou=bi=bmiou=sg=bg=None
    support=0
    sig=m=bs=bd=gain=normalized=None
    rgb_hashes=()
    status="partial_support"
    if not any((out_a,out_b,bound_a,bound_b)):
        inter, miou = _iou(moved,gb.cells)
        bi, bmiou = _iou(edges,gb.boundary)
        sg = miou-ident_iou
        bg = None if bmiou is None or ident_biou is None else bmiou-ident_biou
        status="non_discriminating"
        if discriminating:
            # Source boundary endpoints AND inverse-shifted target boundary
            # endpoints; never choose only the favorable intersection.
            support_set=set()
            for x,y,u,v in ga.boundary | redges:
                support_set.add((x,y));support_set.add((x+u,y+v))
            support=len(support_set)
            meter.geom(support)
            coords=sorted(support_set,key=lambda p:(p[1],p[0]))
            sig=_hash(coords)
            xs=np.asarray([x for x,y in coords],dtype=np.intp)
            ys=np.asarray([y for x,y in coords],dtype=np.intp)
            x2=xs+dx;y2=ys+dy
            if any(not _inside(q,p) or not _inside(q,(p[0]+dx,p[1]+dy)) for p in coords):
                raise ValueError("Reciprocal complete boundary must support all color comparisons")
            meter.square.take("l1_cells", 3*support)
            meter.add("appearance_cells", 3*support)
            s=raw_a[ys,xs];t=raw_b[y2,x2]
            si=raw_b[ys,xs];ti=raw_a[y2,x2]
            m=_l1(s,t);bs=_l1(s,si);bd=_l1(ti,t)
            meter.square.take("hash_cells",4*support)
            meter.add("appearance_hash_cells",4*support)
            rgb_hashes=tuple(sha256(v.tobytes(order="C")).hexdigest() for v in (s,t,si,ti))
            gain=min(bs,bd)-m
            normalized=Fraction(gain,support)
            status="gain" if sg>0 and bg is not None and bg>0 and gain>0 else "rejected"
            if a.frame.rgb_sha256==b.frame.rgb_sha256:
                status="duplicate_observation"
    return Comparison(q,a.frame.ref_id,b.frame.ref_id,a.region.region_id,b.region.region_id,
                      a.threshold,b.threshold,(dx,dy),a.area,b.area,
                      ga.foreground_edges,gb.foreground_edges,ga.background_edges,gb.background_edges,
                      len(ga.boundary),len(gb.boundary),
                      out_a,out_b,frame_a,frame_b,bound_a,bound_b,ident,ident_iou,ident_b,ident_biou,stationary,
                      inter,miou,bi,bmiou,sg,bg,support,sig,rgb_hashes,m,bs,bd,gain,normalized,status)


def _frontier(rows):
    good=[i for i,r in enumerate(rows) if r.status=="gain"]
    def score(i):
        r=rows[i]
        return (r.shape_gain,r.boundary_gain,r.normalized_appearance_gain,r.moved_boundary_intersection)
    # Partial order, not arbitrary tie breaking or comparing raw IoU alone.
    frontier=[]
    for i in good:
        a=score(i)
        if not any(j!=i and all(x>=y for x,y in zip(score(j),a,strict=True)) and
                   any(x>y for x,y in zip(score(j),a,strict=True)) for j in good):
            frontier.append(i)
    return tuple(frontier)


def _point(h,index):
    j=index-h.origin.frame.index
    q=h.square;dx,dy=h.shift;x,y=h.origin.seed
    s=(x+j*dx,y+j*dy)
    return PlanPoint(index,s,_inside(q,s))


def _fixed_view(h, point, frame, raw, meter):
    q=h.square
    threshold=h.origin.threshold
    if point.index!=frame.index:
        raise ValueError("Frozen seed chart index mismatch")
    meter.add("frozen_views")
    if not point.in_square:
        return View(frame,q,point.seed,threshold,0,None,"seed_outside_square")
    rgb=q.view(raw);x,y=point.seed
    f=meter.fill
    crop_hash=f.digest("crop_hash_cells",q.cells,rgb)
    cost=_cost_chart(rgb,(x-q.x,y-q.y),f)
    cost_hash=f.digest("map_hash_cells",q.cells,cost)
    f.add("mask_scan_cells",q.cells)
    flat=np.flatnonzero(cost<=threshold)
    area=len(flat)
    if area==q.cells:
        return View(frame,q,point.seed,threshold,area,None,"full_square",crop_hash,cost_hash)
    if not area:
        raise ValueError("Seed at effective cost zero must belong")
    local,mask=_local_mask(flat,q.side)
    f.add("retained_runs",len(mask.runs),f.limits.max_runs)
    origin=(q.x+local[0],q.y+local[1])
    outside=cost[cost>threshold]
    outgoing=int(outside.min())
    counts=()
    if f.n["figure_cells"]+area<=f.limits.max_figure_cells:
        f.add("figure_cells",area)
        figure=mask.figure()
        counts=tuple((name,fn(figure)) for name,fn in COUNTS.items())
    digest=f.digest("selected_hash_cells",area,rgb.reshape(-1,3)[flat])
    ox,oy=origin
    region=MaskRegion(_hash((frame.ref_id,origin,mask.shape_sha256)),_source(frame),
                      origin,mask,threshold,outgoing,outgoing-threshold,digest,
                      ox==0 or oy==0 or ox+mask.width==frame.width or oy+mask.height==frame.height,
                      epistemic="observed_frozen_seed_condition_hypothesis",native_counts=counts)
    f.add("masks")
    return View(frame,q,point.seed,threshold,area,region,"conditional_mask",crop_hash,cost_hash)


def _follow(h, initial, refs, arrays, points, meter):
    if len(arrays)!=len(refs)+1 or len(points)!=len(refs):
        raise ValueError("Frozen follow does not match actual origins")
    views=[];rows=[];statuses=[]
    previous=initial
    ga=_geometry(initial,meter)
    for i,(r,p) in enumerate(zip(refs,points,strict=True)):
        v=_fixed_view(h,p,r,arrays[i+1],meter)
        views.append(v)
        gb=_geometry(v,meter) if v.region is not None else None
        if ga is None or gb is None:
            statuses.append("missing_geometry")
        else:
            row=_compare(previous,v,ga,gb,*h.shift,arrays[i],arrays[i+1],meter)
            rows.append(row)
            statuses.append(row.status)
        previous=v;ga=gb
    status=("insufficient_support" if not refs else "gain" if all(s=="gain" for s in statuses)
            else "refuted" if "rejected" in statuses else "unresolved")
    return Follow(h,len(refs),tuple(views),tuple(rows),tuple(statuses),status)


class StableFillResearch(FillResearch):
    """Use previous fill receipt without changing its selection or masks."""
    def _meters(self, square_meter, old_fill, old_stability=None):
        f=_FillMeter(square_meter,self.fill_limits)
        f.n.update({k:getattr(old_fill,k) for k in FillWork.__dataclass_fields__ if k!="stopped"})
        return _StabilityMeter(f,old_stability)

    def begin(self,memory:SpatialObservationMemory,scope:VisualScope,evidence:VideoEvidence,
              admission:VisualAdmission,sensor_limits:VideoLimits,*,deadline:float):
        fill=super().begin(memory,scope,evidence,admission,sensor_limits,deadline=deadline)
        if fill is None:return None
        job=self._jobs[(scope,evidence.source_sha256)]
        meter=self._meters(job.meter,fill.fill_work)
        refs=fill.discovery_references
        arrays=_arrays(memory,scope,refs,self.limits)
        rows=[];hypotheses=[];follows=[];frontier=();sealed=();plans=()
        request=sealed_at=None
        count=0;frontier_conditions=0
        status,reason="no_supported_relation","No reciprocal, discriminating anchor boundary with strict gains"
        try:
            meter.square.check()
            if arrays is not None and fill.status=="conditional_masks":
                for reg in fill.regions:
                    if not reg.selected:continue
                    views=[f for f in fill.fills if f.square==reg.square]
                    if len(views)!=2:continue
                    a,b=views
                    k=a.pair_index
                    if b.pair_index!=k or (a.frame,b.frame)!=(refs[k],refs[k+1]):
                        raise ValueError("Smart fill anchor pair mismatch")
                    av=[_view(a,r) for r in a.rivals]
                    bv=[_view(b,r) for r in b.rivals]
                    ga=[_geometry(v,meter) for v in av]
                    gb=[_geometry(v,meter) for v in bv]
                    offsets=[p.score.displacement for p in fill.proposals if p.selected and
                             p.hypothesis.square==reg.square and p.pair_index==k]
                    for va,g_a in zip(av,ga,strict=True):
                        for vb,g_b in zip(bv,gb,strict=True):
                            for shift in offsets:
                                row=_compare(va,vb,g_a,g_b,*shift,arrays[k],arrays[k+1],meter)
                                rows.append(row)
                                hypotheses.append(Hypothesis(reg.square,shift,k,(len(rows)-1,),vb,0.0))
                frontier=_frontier(rows)
                # Different A rivals can license exactly the same B
                # condition; retain all row evidence but count only one
                # continuation for that exact condition.
                grouped={}
                for i in frontier:
                    h=hypotheses[i]
                    key=(h.square,h.shift,h.anchor_pair_index,h.origin.frame.ref_id,
                         h.origin.region.region_id,h.origin.seed,h.origin.threshold)
                    if key in grouped:
                        previous=grouped[key]
                        grouped[key]=replace(previous,anchor_comparison_indices=previous.anchor_comparison_indices+(i,))
                    else:
                        grouped[key]=h
                frontier_conditions=len(grouped)
                if frontier_conditions>self.limits.max_rivals:
                    status,reason="ambiguous_anchor","Nondominated distinct conditions exceed continuation capacity"
                elif grouped:
                    # Anchor choices committed before scoring the already
                    # observed suffix. This still is retrospective D only.
                    chosen=tuple(replace(h,anchor_selected_at=monotonic()) for h in grouped.values())
                    finals=[]
                    for h in chosen:
                        k=h.anchor_pair_index+1
                        suffix=refs[k+1:]
                        points=tuple(_point(h,r.index) for r in suffix)
                        follow=_follow(h,h.origin,suffix,arrays[k:],points,meter)
                        follows.append(follow)
                        if follow.status=="gain" and follow.comparisons and len(follow.comparisons)==len(suffix):
                            finals.append(h)
                    status,reason="no_repeated_relation","No anchor hypothesis retained strict gains through full observed D suffix"
                    if finals:
                        sealed=tuple(finals)
                        start=refs[-1].index+1
                        count=min(sensor_limits.max_frames,sensor_limits.max_rgb_bytes//(3*evidence.width*evidence.height),self.limits.max_pairs)
                        if evidence.gif_sequence is not None:
                            count=min(count,evidence.gif_window_capacity or 0,evidence.gif_sequence.frame_count-start)
                        # Conservative per-frame reservation from geometry
                        # and inherited caps, never from future target pixels.
                        area=sum(h.square.cells for h in sealed)
                        run_bound=sum(h.square.side*((h.square.side+1)//2) for h in sealed)
                        work_left=self.limits.max_exact_cells-meter.square.n["exact_cells"]
                        graph_left=self.fill_limits.max_graph_steps-meter.fill.n["graph_steps"]
                        geom_left=meter.MAX_GEOMETRY_CELLS-meter.n["geometry_cells"]-5*area
                        runs_left=self.fill_limits.max_runs-meter.fill.n["retained_runs"]
                        compares_left=meter.MAX_COMPARISONS-meter.n["comparisons"]
                        count=min(count,work_left//(13*area),
                                  graph_left//(8*area+len(sealed)),geom_left//(24*area),
                                  runs_left//run_bound,compares_left//len(sealed))
                        count=max(0,count)
                        # Full offered target sequence, not selected after
                        # looking at pixels. A seed outside Q blocks request.
                        plans=tuple(tuple(_point(h,j) for j in range(start,start+count)) for h in sealed)
                        sealed_at=monotonic()
                        already=any(r.source_sha256==evidence.source_sha256 and
                                    r.stream_index==evidence.stream_index and r.decoder==evidence.decoder and
                                    start<=r.index<start+count for r in memory.references(scope))
                        status,reason="no_new_origin","No sufficient untouched continuation"
                        if any(not p.in_square for plan in plans for p in plan):
                            status,reason="seed_outside_square","Frozen future seed exits observed square"
                        elif count>=3 and not evidence.end_reached and not already:
                            meter.square.check()
                            request=ObservationRequest(evidence.source_sha256,start,count,
                                "new actual origins for frozen seed/threshold/shift and boundary relation",monotonic())
                            status,reason="requested",request.reason
            elif fill.status=="exhausted":
                status,reason="exhausted",fill.reason
            else:
                status,reason="insufficient_fill","No complete discriminating fill views"
        except _Stop:
            status,reason="exhausted",f"Shared stability budget: {meter.square.stopped}"
        if monotonic()>=deadline:
            meter.square.stopped=meter.square.stopped or "deadline"
            status,reason,request="exhausted",f"Shared stability budget: {meter.square.stopped}",None
        result=Study(fill,scope,evidence.source_sha256,status,reason,tuple(rows),frontier,frontier_conditions,tuple(follows),
                     sealed,sealed_at,plans,count,request,work=meter.square.snap(),
                     fill_work=meter.fill.snap(),stability_work=meter.snap())
        job.current=result
        return result

    def finish(self,memory:SpatialObservationMemory,study:Study,evidence:VideoEvidence,*,admit):
        job=self._jobs.get((study.scope,study.source_sha256))
        if job is None or job.current is not study or study.status!="requested" or study.request is None:
            raise ValueError("Outstanding exact stability receipt required")
        received=monotonic();request=study.request
        meter=self._meters(job.meter,study.fill_work,study.stability_work)
        status,reason="unknown","No complete untouched stability window"
        refs=();records=[];survivors=();new=reused=0
        if received>=meter.square.deadline:
            meter.square.stopped=meter.square.stopped or "deadline"
        if evidence.source_sha256!=request.source_sha256 or evidence.start_index!=request.start_index or len(evidence.frames)>request.maximum_frames:
            reason="Sensor response did not match sealed stability request"
        elif meter.square.stopped or not evidence.frames:
            status="exhausted" if meter.square.stopped or evidence.status=="timeout" else "unknown"
            reason="No actual continuation within shared deadline"
        elif _representation(evidence)!=job.representation:
            reason="Raw representation changed"
        else:
            receipt=admit(study.scope,evidence,deadline=meter.square.deadline)
            refs,new,reused=receipt.references,receipt.new_references,receipt.reused_references
            prior=study.fill.discovery_references
            arrays=_arrays(memory,study.scope,(prior[-1],)+refs,self.limits)
            if (len(refs)==request.maximum_frames and _matches(study.scope,evidence,receipt) and
                    not {r.ref_id for r in prior}.intersection(r.ref_id for r in refs) and arrays is not None):
                try:
                    for h,plan in zip(study.sealed,study.planned_paths,strict=True):
                        initial=next(f.views[-1] for f in study.discovery_follows if f.hypothesis==h)
                        result=_follow(h,initial,refs,arrays,plan,meter)
                        records.append(result)
                    survivors=tuple(r.hypothesis for r in records if r.status=="gain" and
                                    len(r.comparisons)==len(refs) and len(r.comparisons[1:])>=2)
                    unresolved=any(r.status not in {"gain","refuted"} for r in records)
                    if survivors:
                        status=("gain_with_unresolved_rivals" if unresolved else
                                "ambiguous_gain" if len(survivors)>1 else "conditional_gain")
                    else:
                        status="unresolved_validation" if unresolved else "residual_rejected"
                    reason="Frozen V condition evaluated; unresolved support distinct from measured refutation; bridge disclosed"
                except _Stop:
                    status,reason,survivors="exhausted",f"Shared stability budget: {meter.square.stopped}",()
            else:
                reason="Window short, reused, inconsistent or raw bridge unavailable"
        if monotonic()>=meter.square.deadline:
            meter.square.stopped=meter.square.stopped or "deadline"
            status,reason,survivors="exhausted",f"Shared stability budget: {meter.square.stopped}",()
        result=replace(study,status=status,reason=reason,extension_status=evidence.status,
                       extension_reason=evidence.reason,extension_received_at=received,
                       validation_references=refs,validation_follows=tuple(records),survivors=survivors,
                       extension_new_references=new,extension_reused_references=reused,
                       work=meter.square.snap(),fill_work=meter.fill.snap(),stability_work=meter.snap())
        job.current=result
        return result
