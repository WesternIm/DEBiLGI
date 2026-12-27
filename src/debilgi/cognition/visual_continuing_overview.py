"""Bounded, source-ordered native observation agenda over actual frames.

A supplied traversal policy, not learned attention, prediction, semantic
recognition, object continuity, or a general stop proof. Only observations
and adjacent measured pair descriptors; raw custody remains in memory.
"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import sha256
from time import monotonic

import numpy as np

from debilgi.cognition.spatial_memory import VisualScope, VisualFrameRef, VisualAdmission
from debilgi.cognition.visual_motion import _pair_times, _representation
from debilgi.cognition.visual_square import Pair, _matches
from debilgi.cognition.visual_research import ObservationRequest
from debilgi.play.media import RGBFrame, VideoEvidence, VideoLimits

VERSION="finite-source-continuing-observation-v1"


@dataclass(frozen=True,slots=True)
class ContinuationLimits:
    # Scan and subsequent hash each count N lattice cells; not FLOPs.
    max_pair_units:int=40_000_000
    max_windows:int=64
    def __post_init__(self):
        if (type(self.max_pair_units) is not int or not 0<self.max_pair_units<=80_000_000 or
                type(self.max_windows) is not int or not 0<self.max_windows<=64):
            raise ValueError("bounded observation research limits")


@dataclass(frozen=True,slots=True)
class Work:
    l1_cells:int=0
    hash_cells:int=0
    # Exact logical operator units, not CPU or distinct pixels.
    pair_units:int=0
    measured_pairs:int=0
    missing_pairs:int=0
    sealed_requests:int=0
    windows:int=0


@dataclass(frozen=True,slots=True)
class Transition:
    pair:Pair
    bridge:bool
    status:str
    identical_rgb:bool
    l1_sum:int|None=None
    changed_cells:int|None=None
    l1_sha256:str|None=None  # little-endian u16 actual full-frame per-cell L1


@dataclass(frozen=True,slots=True)
class Window:
    request:ObservationRequest|None
    received_at:float
    source_sha256:str
    start_index:int
    sensor_status:str
    sensor_reason:str
    end_reached:bool
    returned_indices:tuple[int,...]
    returned_rgb_sha256:tuple[str,...]
    returned_rgb_bytes:int
    admission:VisualAdmission|None
    bridge_raw_available_before:bool|None
    bridge_raw_bytes:int
    status:str
    reason:str


@dataclass(frozen=True,slots=True)
class Study:
    scope:VisualScope
    source_sha256:str
    status:str
    reason:str
    references:tuple[VisualFrameRef,...]
    transitions:tuple[Transition,...]
    windows:tuple[Window,...]
    work:Work
    limits:ContinuationLimits
    request:ObservationRequest|None=None
    observed_eof:bool=False  # first validated stream EOF only if outer residual exists
    # Coverage of encoded/declared source slots only, not scene truth.
    coverage_complete:bool=False
    # Only populated for a first stream separated from uninterpreted outer bytes.
    stream_coverage_complete:bool|None=None
    vocabulary:str=VERSION


@dataclass
class _Job:
    current:Study
    deadline:float
    sensor_limits:VideoLimits
    representation:tuple
    source_size:int
    gif_capacity:int|None


def _raw(memory,scope,ref):
    f=memory.frame(scope,ref.ref_id)
    return f if _exact(ref,f) else None


def _exact(ref,f):
    return (type(f) is RGBFrame and (f.index,f.width,f.height,f.sha256,f.pts,f.time_base,f.gif_info)==
            (ref.index,ref.width,ref.height,ref.rgb_sha256,ref.pts,ref.time_base,ref.gif_info))


def _pair(a,b,fa,fb,bridge,work,limits,deadline):
    pair=Pair(a,b,*_pair_times(a,b))
    same=a.rgb_sha256==b.rgb_sha256
    def missing(status,w=work):
        return Transition(pair,bridge,status,same),replace(w,missing_pairs=w.missing_pairs+1)
    if not _exact(a,fa) or not _exact(b,fb):
        return missing("raw_unavailable")
    if (a.source_sha256,a.decoder,a.stream_index,a.width,a.height,a.index+1)!=(
            b.source_sha256,b.decoder,b.stream_index,b.width,b.height,b.index):
        return missing("nonadjacent_or_changed_representation")
    n=a.width*a.height
    if monotonic()>=deadline:return missing("deadline")
    if work.pair_units+2*n>limits.max_pair_units:return missing("pair_budget")
    # Charge actual scan, then charge hash; if deadline intervenes, preserve
    # the completed scan cost without certifying a partial measurement.
    work=replace(work,l1_cells=work.l1_cells+n,pair_units=work.pair_units+n)
    av=np.frombuffer(fa.rgb,dtype=np.uint8).reshape(a.height,a.width,3)
    bv=np.frombuffer(fb.rgb,dtype=np.uint8).reshape(b.height,b.width,3)
    delta=np.abs(av.astype(np.int16)-bv.astype(np.int16)).sum(axis=2,dtype=np.uint16)
    if monotonic()>=deadline:return missing("deadline",work)
    work=replace(work,hash_cells=work.hash_cells+n,pair_units=work.pair_units+n)
    digest=sha256(delta.astype("<u2",copy=False).tobytes(order="C")).hexdigest()
    total=int(delta.sum(dtype=np.int64));changed=int(np.count_nonzero(delta))
    if monotonic()>=deadline:return missing("deadline",work)
    return Transition(pair,bridge,"measured",same,total,changed,digest),replace(work,measured_pairs=work.measured_pairs+1)


def _window(request,received,e,admission,bridge,status,reason):
    return Window(request,received,e.source_sha256,e.start_index,e.status,e.reason,e.end_reached,
                  tuple(f.index for f in e.frames),tuple(f.sha256 for f in e.frames),e.rgb_bytes,admission,
                  None if request is None else bridge is not None,len(bridge.rgb) if bridge else 0,status,reason)


def _chain(memory,scope,old,refs,bridge_raw,work,limits,deadline):
    transitions=[]
    prev=old[-1] if old else None
    prev_raw=bridge_raw
    for i,ref in enumerate(refs):
        f=_raw(memory,scope,ref)
        if prev is not None:
            t,work=_pair(prev,ref,prev_raw,f,bool(old and i==0),work,limits,deadline)
            transitions.append(t)
        prev,prev_raw=ref,f
    return tuple(transitions),work


class ContinuingOverviewResearch:
    def __init__(self,limits:ContinuationLimits=ContinuationLimits(),max_records:int=16):
        if type(limits) is not ContinuationLimits or type(max_records) is not int or not 0<max_records<=16:
            raise ValueError("bounded continuation ledger required")
        self.limits=limits;self.max_records=max_records;self._jobs=OrderedDict()

    def snapshot(self,scope):
        return tuple(j.current for (s,_),j in self._jobs.items() if s==scope)

    def _next(self,memory,job,s):
        if s.observed_eof:
            all_slots=bool(s.references) and all(r.index==i for i,r in enumerate(s.references))
            complete=all_slots and len(s.transitions)==len(s.references)-1 and s.work.missing_pairs==0
            seq=s.references[-1].gif_sequence if s.references else None
            boundary=seq.source_boundary if seq is not None else None
            if boundary is not None:
                complete=complete and len(s.references)==seq.frame_count
                # Exact first-stream slots and measured edges can be covered,
                # without declaring the outer immutable source interpreted.
                return replace(s,status="stream_complete_with_outer_residual" if complete else "eof_with_unresolved",
                               reason="Verified first GIF stream EOF; outer source remainder uninterpreted" if complete else
                               "Verified first GIF stream EOF but adjacent coverage unresolved; outer source remainder uninterpreted",
                               request=None,coverage_complete=False,stream_coverage_complete=complete)
            return replace(s,status="coverage_complete" if complete else "eof_with_unresolved",
                           reason="Actual encoded/declared source EOF, consecutive slots and measured edges" if complete else
                           "Actual EOF but at least one frame/edge is unresolved",request=None,coverage_complete=complete)
        if monotonic()>=job.deadline:
            return replace(s,status="exhausted",reason="shared deadline",request=None)
        if s.work.windows>=s.limits.max_windows:
            return replace(s,status="exhausted",reason="window safety cap",request=None)
        last=s.references[-1]
        n=last.width*last.height
        # Capacity is derived from actual geometry and host sensor caps,
        # not source length/target occurrence. GIF RGBA uses existing cap.
        rgb_bytes=n*(4 if last.container=="gif" else 3)
        capacity=min(job.sensor_limits.max_frames,job.sensor_limits.max_rgb_bytes//rgb_bytes,
                     memory.max_references-memory.stats.references,
                     (s.limits.max_pair_units-s.work.pair_units)//(2*n))
        if job.gif_capacity is not None:capacity=min(capacity,job.gif_capacity)
        if capacity<1:
            return replace(s,status="exhausted",reason="remaining reference, sensor or pair-unit capacity",request=None)
        start=last.index+1
        if start>100_000:return replace(s,status="exhausted",reason="native decoder index cap",request=None)
        request=ObservationRequest(s.source_sha256,start,capacity,
            "next actual adjacent observations; finite-source coverage remains open",monotonic())
        return replace(s,status="requested",reason=request.reason,request=request,
                       work=replace(s.work,sealed_requests=s.work.sealed_requests+1))

    def begin(self,memory,scope,evidence,admission,sensor_limits,*,deadline):
        key=scope,evidence.source_sha256
        boundary=evidence.gif_sequence.source_boundary if evidence.gif_sequence is not None else None
        if (key in self._jobs or evidence.start_index!=0 or not _matches(scope,evidence,admission) or
                len(evidence.frames)>sensor_limits.max_frames or evidence.rgb_bytes>sensor_limits.max_rgb_bytes or
                type(evidence.end_reached) is not bool or evidence.complete!=(evidence.end_reached and boundary is None)):
            return None
        received=monotonic()
        refs=admission.references
        work=Work(windows=1)
        ts,work=_chain(memory,scope,(),refs,None,work,self.limits,deadline)
        s=Study(scope,evidence.source_sha256,"observed","Initial actual ordered prefix",refs,ts,
                (_window(None,received,evidence,admission,None,"admitted","Actual initial source prefix"),),work,self.limits,
                observed_eof=evidence.end_reached,stream_coverage_complete=False if boundary is not None else None)
        job=_Job(s,deadline,sensor_limits,_representation(evidence),evidence.source_size,evidence.gif_window_capacity)
        s=self._next(memory,job,s);job.current=s
        # Never evict pending work to replace with a new job; preserve
        # existing owner semantics within bounded receipt storage.
        if len(self._jobs)>=self.max_records:
            old=next((k for k,v in self._jobs.items() if v.current.request is None),None)
            if old is None:return None
            self._jobs.pop(old)
        self._jobs[key]=job
        return s

    def finish(self,memory,study,evidence,*,admit):
        job=self._jobs.get((study.scope,study.source_sha256))
        if job is None or job.current is not study or study.status!="requested" or study.request is None:
            raise ValueError("Outstanding actual native continuation receipt required")
        request=study.request;received=monotonic();work=replace(study.work,windows=study.work.windows+1)
        prev=study.references[-1]
        bridge=_raw(memory,study.scope,prev)  # retain one actual resident frame across admission only
        def terminal(status,reason,admission=None):
            r=replace(study,status=status,reason=reason,request=None,work=work,
                      windows=study.windows+(_window(request,received,evidence,admission,bridge,status,reason),))
            job.current=r;return r
        if received>=job.deadline:
            return terminal("exhausted","shared deadline after actual sensor request")
        if (evidence.source_sha256!=request.source_sha256 or evidence.source_size!=job.source_size or
                evidence.start_index!=request.start_index or request.start_index!=prev.index+1 or
                len(evidence.frames)>request.maximum_frames or evidence.rgb_bytes>job.sensor_limits.max_rgb_bytes):
            return terminal("refused","actual response conflicts with sealed source/window")
        if not evidence.frames:
            # MOV can return an explicit empty EOF on a full final batch.
            # GIF normally reports exact end in the final nonempty receipt.
            if (evidence.status=="empty_window" and evidence.end_reached is True and evidence.complete is False and
                (prev.gif_sequence is None or prev.gif_sequence.source_boundary is None) and (
                _representation(evidence)==job.representation or
                (evidence.container==prev.container=="gif" and evidence.gif_sequence==prev.gif_sequence and
                 evidence.gif_sequence is not None and evidence.gif_sequence.source_boundary is None and
                 evidence.start_index==evidence.gif_sequence.frame_count and
                 evidence.width==prev.width and evidence.height==prev.height and evidence.stream_index==prev.stream_index))):
                r=replace(study,request=None,work=work,observed_eof=True,
                          windows=study.windows+(_window(request,received,evidence,None,bridge,"eof","Actual explicit empty EOF"),))
                r=self._next(memory,job,r);job.current=r;return r
            return terminal("exhausted" if evidence.status in ("timeout","exhausted") else "unresolved",
                            f"No admitted next origin: {evidence.status}")
        if (evidence.status!="sampled" or evidence.complete or type(evidence.end_reached) is not bool or
                _representation(evidence)!=job.representation or
                any(f.index!=request.start_index+i or f.width!=prev.width or f.height!=prev.height
                    for i,f in enumerate(evidence.frames))):
            return terminal("refused","incompatible or nonconsecutive actual raw representation")
        # Repeated content at different indices is allowed. Repeated origin,
        # even outside this study, does not count as fresh observation.
        known={r.index for r in memory.references(study.scope) if
               (r.source_sha256,r.decoder,r.stream_index)==(prev.source_sha256,prev.decoder,prev.stream_index)}
        if any(f.index in known for f in evidence.frames):
            return terminal("refused","origin already present in native scoped memory")
        receipt=admit(study.scope,evidence,deadline=job.deadline)
        if not _matches(study.scope,evidence,receipt):
            return terminal("exhausted" if receipt.status in ("exhausted","reference_budget") else "refused",
                            f"Actual continuation admission {receipt.status}: {receipt.reason}",receipt)
        refs=receipt.references
        ts,work=_chain(memory,study.scope,study.references,refs,bridge,work,study.limits,job.deadline)
        r=replace(study,status="observed",reason="Actual adjacent continuation",request=None,
                  references=study.references+refs,transitions=study.transitions+ts,work=work,
                  observed_eof=evidence.end_reached,
                  windows=study.windows+(_window(request,received,evidence,receipt,bridge,"admitted","Actual next origins"),))
        r=self._next(memory,job,r);job.current=r;return r
