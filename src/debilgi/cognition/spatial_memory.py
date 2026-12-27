"""Bounded raw spatial observations owned by the existing cognitive core.

Only the admitted decoded sensor samples and their provenance. A reference is
not a learned concept, object, semantic proposition, trajectory, or inferred
world state. No pixel nodes, selected features, or autonomous study policy.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction
from time import monotonic
from typing import TYPE_CHECKING

from debilgi.play.media import RGBFrame, VideoEvidence, GifFrameInfo, GifSequence, GifSourceBoundary

if TYPE_CHECKING:
    from debilgi.reckoning.temporal_coordinate import Coordinate, MixedRadix


@dataclass(frozen=True, slots=True)
class VisualScope:
    guild_id: int
    channel_id: int
    actor_id: int

    def __post_init__(self):
        if any(type(v) is not int or v<=0 for v in (self.guild_id,self.channel_id,self.actor_id)):
            raise ValueError("Exact positive observation scope required")


@dataclass(frozen=True, slots=True)
class VisualFrameRef:
    """Small durable-in-scope reference even if its resident RGB is evicted.

    pts/time_base are decoded media ticks, not an inferred physical scene time
    or the wall timestamp at which this real observation reached cognition.
    """
    ref_id: str
    scope: VisualScope
    source_sha256: str
    source_size: int
    container: str
    codec: str | None
    decoder: str
    stream_index: int
    index: int
    width: int
    height: int
    rgb_sha256: str
    pts: int | None
    time_base: Fraction | None
    observed_at: datetime
    gif_info: GifFrameInfo | None = None
    gif_sequence: GifSequence | None = None

    @property
    def timestamp(self) -> Fraction | None:
        return self.pts*self.time_base if self.pts is not None and self.time_base is not None else None

    @property
    def temporal_reference(self):
        from debilgi.reckoning.temporal_coordinate import Instant
        from debilgi.reckoning.temporal_reference import ClockReference, TemporalReference
        clock=None
        if self.pts is not None and self.time_base is not None:
            clock=ClockReference(("media",str(self.scope.guild_id),str(self.scope.channel_id),str(self.scope.actor_id),self.source_sha256,str(self.stream_index),self.decoder),self.time_base)
        return TemporalReference(self.ref_id,clock,self.pts if clock is not None else None,Instant.from_datetime(self.observed_at))

    def on_radix(self,radix:MixedRadix) -> Coordinate | None:
        """Optional existing mathematical tool for *supplied* tick radices.

        The raw tick unit remains time_base. No radix/period is learned or
        chosen by this accessor, no absolute/civil instant is invented.
        """
        from debilgi.reckoning.temporal_coordinate import MixedRadix
        if type(radix) is not MixedRadix:raise ValueError("Native supplied radix required")
        return radix.unflatten(self.pts) if self.pts is not None else None


@dataclass(frozen=True, slots=True)
class VisualSample:
    frame: VisualFrameRef
    x: int
    y: int
    rgb: tuple[int,int,int]

    @property
    def coordinate(self) -> tuple[int,int,Fraction|None]:
        return self.x,self.y,self.frame.timestamp


@dataclass(frozen=True, slots=True)
class VisualAdmission:
    scope: VisualScope
    source_sha256: str
    status: str
    reason: str
    references: tuple[VisualFrameRef,...]=()
    resident: tuple[str,...]=()
    evicted: tuple[str,...]=()  # within this scope; no foreign reference disclosure
    new_references: int=0
    reused_references: int=0
    rehydrated: int=0
    source_complete: bool=False  # decoder's bounded completion, not truth/world closure


@dataclass(frozen=True, slots=True)
class VisualMemoryStats:
    references: int
    resident_frames: int
    resident_bytes: int
    admitted_windows: int
    reused_references: int
    raw_evictions: int
    conflicts: int


class SpatialObservationMemory:
    """Separate exact raw frames and small scoped references, no graph learner.

    Raw frames are referenced, not copied or materialized as pixel nodes. FIFO
    raw eviction is a resource rule, not a judgement of importance. References
    remain bounded and resolvable to absence: refuse new refs at their cap,
    never lie that an evicted raw observation can still be reconstructed. This
    is an in-process trusted observed-source ledger, not a durable DB, cross-
    world equality proof, or authentication of an adversarial host.
    """
    def __init__(self,*,max_raw_bytes:int=32*1024*1024,max_raw_frames:int=64,max_references:int=1024):
        if any(type(v) is not int or v<=0 for v in (max_raw_bytes,max_raw_frames,max_references)):
            raise ValueError("Positive exact visual memory caps required")
        self.max_raw_bytes,self.max_raw_frames,self.max_references=max_raw_bytes,max_raw_frames,max_references
        self._references: dict[str,VisualFrameRef]={}
        self._raw: OrderedDict[str,RGBFrame]=OrderedDict()
        self._raw_bytes=0
        self._windows=self._reused=self._evictions=self._conflicts=0

    @property
    def stats(self) -> VisualMemoryStats:
        return VisualMemoryStats(len(self._references),len(self._raw),self._raw_bytes,self._windows,
                                 self._reused,self._evictions,self._conflicts)

    def references(self,scope:VisualScope) -> tuple[VisualFrameRef,...]:
        if type(scope) is not VisualScope:raise ValueError("Exact visual scope required")
        return tuple(r for r in self._references.values() if r.scope==scope)

    def frame(self,scope:VisualScope,ref_id:str) -> RGBFrame | None:
        if type(scope) is not VisualScope or type(ref_id) is not str:
            raise ValueError("Exact observation scope and reference required")
        reference=self._references.get(ref_id)
        if reference is None or reference.scope!=scope:return None
        return self._raw.get(ref_id)

    def sample(self,scope:VisualScope,ref_id:str,x:int,y:int) -> VisualSample | None:
        f=self.frame(scope,ref_id)
        if f is None:return None
        return VisualSample(self._references[ref_id],x,y,f.pixel(x,y))

    @staticmethod
    def _ref(scope:VisualScope,e:VideoEvidence,f:RGBFrame,observed_at:datetime)->VisualFrameRef:
        identity=(scope.guild_id,scope.channel_id,scope.actor_id,e.source_sha256,e.stream_index,e.decoder,f.index)
        key=hashlib.sha256(json.dumps(("visual-frame-v1",identity),separators=(",",":"),ensure_ascii=False).encode()).hexdigest()
        return VisualFrameRef(key,scope,e.source_sha256,e.source_size,e.container,e.codec,e.decoder,
                              e.stream_index,f.index,f.width,f.height,f.sha256,f.pts,f.time_base,observed_at,
                              f.gif_info,e.gif_sequence)

    def admit(self,scope:VisualScope,evidence:VideoEvidence,*,observed_at:datetime,deadline:float|None=None)->VisualAdmission:
        if type(scope) is not VisualScope or type(evidence) is not VideoEvidence:
            raise ValueError("Exact native scope and video sensor receipt required")
        if type(observed_at) is not datetime or observed_at.tzinfo is None or observed_at.utcoffset() is None:
            raise ValueError("Aware host observation clock required")
        def fail(status,reason):return VisualAdmission(scope,evidence.source_sha256,status,reason,source_complete=evidence.complete)
        def expired():return deadline is not None and monotonic()>=deadline
        if expired():return fail("exhausted","observation admission deadline")
        if (evidence.status not in {"sampled","complete"} or not evidence.frames or
                type(evidence.frames) is not tuple or type(evidence.source_sha256) is not str or
                not re.fullmatch(r"[0-9a-f]{64}",evidence.source_sha256) or
                type(evidence.source_size) is not int or evidence.source_size<=0 or
                type(evidence.decoder) is not str or not evidence.decoder or
                type(evidence.stream_index) is not int or evidence.stream_index<0 or
                type(evidence.start_index) is not int or evidence.start_index<0 or
                type(evidence.complete) is not bool or evidence.complete!=(evidence.status=="complete")):
            return fail("invalid_observation","No coherent actual decoded video receipt")
        if evidence.container=="gif":
            seq=evidence.gif_sequence
            boundary=seq.source_boundary if type(seq) is GifSequence else None
            if (boundary is not None and (type(boundary) is not GifSourceBoundary or
                    boundary.source_sha256!=evidence.source_sha256 or boundary.source_size!=evidence.source_size)):
                return fail("invalid_observation","GIF stream boundary/source custody mismatch")
            if (type(seq) is not GifSequence or type(evidence.gif_window_capacity) is not int or
                    evidence.gif_window_capacity<len(evidence.frames) or
                    seq.logical_width!=evidence.width or seq.logical_height!=evidence.height or
                    evidence.start_index+len(evidence.frames)>seq.frame_count or
                    evidence.end_reached!=(evidence.start_index+len(evidence.frames)==seq.frame_count) or
                    evidence.complete!=(evidence.start_index==0 and evidence.end_reached and boundary is None) or
                    type(evidence.gif_controls) is not tuple or len(evidence.gif_controls)!=len(evidence.frames)):
                return fail("invalid_observation","GIF sequence/window control custody mismatch")
        elif evidence.gif_sequence is not None or evidence.gif_window_capacity is not None or evidence.gif_controls:
            return fail("invalid_observation","GIF source controls on non-GIF observation")
        # Validate the complete receipt before any reference/raw-store update.
        # Trust the immutable native decoder receipt as observation custody; do
        # not make a linguistic statement from its metadata.
        staged=[];new=0;reused=0
        for i,f in enumerate(evidence.frames):
            if expired():return fail("exhausted","observation admission deadline")
            if (type(f) is not RGBFrame or f.index!=evidence.start_index+i or
                    f.width!=evidence.width or f.height!=evidence.height):
                return fail("invalid_observation","Frame order/geometry conflicts with sensor receipt")
            if evidence.container=="gif":
                if type(f.gif_info) is not GifFrameInfo or f.gif_info!=evidence.gif_controls[i]:
                    return fail("invalid_observation","GIF frame/source control mismatch")
            elif f.gif_info is not None:
                return fail("invalid_observation","GIF frame metadata on non-GIF observation")
            ref=self._ref(scope,evidence,f,observed_at);prior=self._references.get(ref.ref_id)
            if prior is not None:
                if replace(ref,observed_at=prior.observed_at)!=prior:
                    self._conflicts+=1
                    return fail("conflicting_observation","Same source/stream/decoder/index has conflicting receipt")
                ref=prior;reused+=1  # repeated access to one source is not fresh independent experience
            else:new+=1
            staged.append((ref,f))
        if len(self._references)+new>self.max_references:
            return fail("reference_budget","Small reference ledger full; preserve earlier provenance")
        refs=dict(self._references);raw=OrderedDict(self._raw);used=self._raw_bytes
        evicted=[];rehydrated=0
        for ref,f in staged:
            if expired():return fail("exhausted","observation admission deadline")
            refs[ref.ref_id]=ref
            if ref.ref_id in raw:continue
            n=len(f.rgb)
            if n>self.max_raw_bytes:continue  # reference still true; raw not resident
            while raw and (len(raw)>=self.max_raw_frames or used+n>self.max_raw_bytes):
                old_id,old=raw.popitem(last=False);used-=len(old.rgb);evicted.append(old_id)
            raw[ref.ref_id]=f;used+=n
            if ref.ref_id in self._references:rehydrated+=1
        all_refs=tuple(r for r,_ in staged);resident=tuple(r.ref_id for r in all_refs if r.ref_id in raw)
        same_scope_evicted=tuple(k for k in evicted if refs[k].scope==scope)
        if expired():return fail("exhausted","observation admission deadline")
        self._references,self._raw,self._raw_bytes=refs,raw,used
        self._windows+=1;self._reused+=reused;self._evictions+=len(evicted)
        return VisualAdmission(scope,evidence.source_sha256,"admitted" if len(resident)==len(all_refs) else "partial_raw",
                               "Actual sensory refs; no acquired meaning or world identity",all_refs,resident,
                               same_scope_evicted,new,reused,rehydrated,evidence.complete)
