"""Sensor adapter for the generic native ordered-observation agenda.

It supplies raw coordinate metadata and scoped exact reads, never selected
pixels, descriptions, precomputed features, rules, target labels or video
objects. A pending request is an exact source continuation, not a prediction.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from time import monotonic

from debilgi.cognition import research
from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualAdmission, VisualFrameRef, VisualScope
from debilgi.play.media import VideoEvidence, VideoLimits


@dataclass(frozen=True, slots=True)
class ObservationRequest:
    source_sha256: str
    start_index: int
    maximum_frames: int
    reason: str
    requested_at: float


@dataclass(frozen=True, slots=True)
class Study:
    scope: VisualScope
    source_sha256: str
    status: str
    reason: str
    discovery: research.Discovery
    plan: research.Plan | None = None
    request: ObservationRequest | None = None
    extension_status: str | None = None
    extension_reason: str | None = None
    extension_received_at: float | None = None
    extension_references: tuple[VisualFrameRef, ...] = ()
    validation: research.Validation | None = None
    work: research.Work | None = None
    discovery_new_references: int = 0
    discovery_reused_references: int = 0
    extension_new_references: int = 0
    extension_reused_references: int = 0


@dataclass
class _Job:
    current: Study
    meter: research.Meter
    representation: tuple  # only metadata; never retain raw video frames here


def _representation(e:VideoEvidence) -> tuple:
    return (e.source_size,e.decoder,e.stream_index,e.width,e.height,e.codec,e.container,e.gif_sequence)


def _domain(memory: SpatialObservationMemory, scope: VisualScope, refs: tuple[VisualFrameRef, ...]):
    if not refs:
        return None
    first=refs[0]
    if not all(r.scope==scope and r.source_sha256==first.source_sha256 and r.decoder==first.decoder
               and r.stream_index==first.stream_index and r.width==first.width and r.height==first.height
               and r.index==first.index+i for i,r in enumerate(refs)):
        return None
    identity=sha256(repr(("raw-byte-lattice-v1",scope,first.source_sha256,first.decoder,first.stream_index,
                         first.width,first.height)).encode()).hexdigest()
    axes=(research.Axis("index",first.index,len(refs)),
          research.Axis("y",0,first.height),research.Axis("x",0,first.width),
          research.Axis("component",0,3))
    by_index={r.index:r for r in refs}
    def read(coords):
        index,y,x,component=coords
        ref=by_index.get(index)
        if ref is None:
            return None
        frame=memory.frame(scope,ref.ref_id)
        if frame is None:
            return None
        # A direct exact sensory read. No reduction, chosen feature or semantics.
        value=frame.rgb[(y*frame.width+x)*3+component]
        return research.Sample(coords,value,ref.ref_id)
    return research.Domain(identity,axes,frozenset(r.ref_id for r in refs),read,255)


class VisualResearch:
    """Bounded in-process study records owned by CognitiveCore.
    No durable concepts/graph facts; the same observed source is not new
    independent confirmation. Pending jobs never survive their shared deadline.
    """
    def __init__(self, *, max_records:int=16):
        if type(max_records) is not int or max_records<1:
            raise ValueError("Positive bound on study records required")
        self.max_records=max_records
        self._jobs: OrderedDict[tuple[VisualScope,str],_Job]=OrderedDict()

    def snapshot(self, scope:VisualScope) -> tuple[Study, ...]:
        return tuple(j.current for (s,_),j in self._jobs.items() if s==scope)

    def begin(self,memory:SpatialObservationMemory,scope:VisualScope,evidence:VideoEvidence,
              admission:VisualAdmission,limits:VideoLimits,*,deadline:float,
              allocation_policy:str="adaptive") -> Study | None:
        keys=(scope,evidence.source_sha256)
        prior=self._jobs.get(keys)
        if prior is not None:
            # A reread of the same source cannot manufacture independent evidence
            # or reissue the previous pending request through a new caller.
            return None
        if admission.new_references<1 or admission.scope!=scope or admission.source_sha256!=evidence.source_sha256:
            return None
        domain=_domain(memory,scope,admission.references)
        if domain is None:
            return None
        meter=research.Meter(deadline)
        d=research.discover(domain,meter,allocation_policy=allocation_policy)
        status="no_question";why="bounded native questions did not yield competing varying observations"
        if d.allocation is not None and d.trial is None:
            status="allocation_no_candidate";why=f"no eligible expanded D candidate: {d.allocation.stopped}"
        planned=None;request=None
        if d.trial is not None:
            status="no_new_origin";why="question and alternatives tested; prospective new raw block unavailable"
            if not evidence.end_reached and len(evidence.frames)>0 and meter.stopped is None:
                count=min(limits.max_frames,limits.max_rgb_bytes//(3*evidence.width*evidence.height))
                begin=evidence.start_index+len(evidence.frames)
                if evidence.container=="gif" and evidence.gif_sequence is not None:
                    # Source-described single-pass length and actual RGBA
                    # temporary cap are sensory availability, not a target.
                    # Do not seal a question against imaginary loop frames.
                    count=min(count,evidence.gif_window_capacity or 0,evidence.gif_sequence.frame_count-begin)
                # The sole sensor extension offered here is the next unobserved
                # decoder block; the agenda requests it *only* for an actual
                # selected question with a prospective plan.
                # Disjointness from the D block alone is insufficient: another
                # local observation might already have supplied the offered
                # continuation. Do not count previously observed origins as V.
                already_observed=any(r.source_sha256==evidence.source_sha256
                         and r.stream_index==evidence.stream_index and r.decoder==evidence.decoder
                         and begin<=r.index<begin+count for r in memory.references(scope))
                if already_observed:
                    why="offered continuation contains previously observed raw references"
                elif count:
                    future=(replace(domain.axes[0],start=begin,length=count),*domain.axes[1:])
                    planned=research.plan(d,future,meter)
                if planned is not None and monotonic()<deadline:
                    request=ObservationRequest(evidence.source_sha256,begin,count,
                          "new raw origins needed to test selected native question and rival predictions",monotonic())
                    status="requested";why=request.reason
        if meter.stopped:
            status="exhausted";why=f"shared research budget: {meter.stopped}"
        result=Study(scope,evidence.source_sha256,status,why,d,planned,request,work=meter.snapshot(),
                     discovery_new_references=admission.new_references,
                     discovery_reused_references=admission.reused_references)
        while len(self._jobs)>=self.max_records:
            self._jobs.popitem(last=False)
        self._jobs[keys]=_Job(result,meter,_representation(evidence))
        return result

    def finish(self,memory:SpatialObservationMemory,study:Study,evidence:VideoEvidence,
               *,admit: Callable[...,VisualAdmission]) -> Study:
        job=self._jobs.get((study.scope,study.source_sha256))
        if (job is None or job.current is not study or study.status!="requested"
                or study.request is None or study.plan is None):
            raise ValueError("Only the current native outstanding study request can be fulfilled")
        request=study.request;meter=job.meter
        received=monotonic()
        if received>=meter.deadline:
            meter.stopped=meter.stopped or "deadline"
        if (evidence.source_sha256!=request.source_sha256 or evidence.start_index!=request.start_index
                or len(evidence.frames)>request.maximum_frames):
            result=replace(study,status="unknown",reason="sensor extension did not match sealed request",
                           extension_status=evidence.status,extension_reason=evidence.reason,work=meter.snapshot())
        elif not evidence.frames or monotonic()>=meter.deadline:
            result=replace(study,status="exhausted" if evidence.status=="timeout" or monotonic()>=meter.deadline else "unknown",
                           reason="no new raw block for the sealed question within budget",
                           extension_status=evidence.status,extension_reason=evidence.reason,work=meter.snapshot())
        elif _representation(evidence)!=job.representation:
            result=replace(study,status="unknown",reason="changed raw sensor representation",
                           extension_status=evidence.status,extension_reason=evidence.reason,work=meter.snapshot())
        else:
            admission=admit(study.scope,evidence,deadline=meter.deadline)
            domain=_domain(memory,study.scope,admission.references)
            if (len(admission.references)!=request.maximum_frames
                    or admission.new_references!=len(admission.references)
                    or admission.reused_references!=0 or domain is None):
                # Also guard after the asynchronous decoder request: an origin
                # may have been admitted in the interim. Keep all actual raw
                # observations but do not validate the sealed prospective plan.
                result=replace(study,status="unknown",
                               reason="prospective raw block incomplete or includes previously observed references",
                               extension_status=evidence.status,extension_reason=admission.reason,
                               extension_references=admission.references,work=meter.snapshot(),
                               extension_new_references=admission.new_references,
                               extension_reused_references=admission.reused_references)
            else:
                v=research.validate(study.discovery,study.plan,domain,meter)
                result=replace(study,status=v.residual.status if v.residual is not None else v.status,
                               reason=v.residual.reason if v.residual is not None else v.why,
                               extension_status=evidence.status,
                               extension_reason=evidence.reason,extension_references=admission.references,
                               validation=v,work=meter.snapshot(),
                               extension_new_references=admission.new_references,
                               extension_reused_references=admission.reused_references)
        result=replace(result,extension_received_at=received)
        job.current=result
        return result
