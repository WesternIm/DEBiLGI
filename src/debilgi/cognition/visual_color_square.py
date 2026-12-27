"""Exact observed RGB-coordinate profiles inside native selected square views.

The color cube is a reversible storage coordinate, not physical depth or a
semantic distance. The aggregate joint ledger and reconstructible spatial
palette map are separate. Existing mask selection is not changed.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from struct import iter_unpack
from time import monotonic
import zlib

import numpy as np

from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualAdmission, VisualScope, VisualFrameRef
from debilgi.cognition.visual_fill_square import Fill, FillResearch, Study as FillStudy
from debilgi.cognition.visual_motion import _Stop
from debilgi.cognition.visual_square import Square, Work
from debilgi.play.media import VideoEvidence, VideoLimits

VERSION = "observed-rgb-coordinate-square-profile-v1"
MAX_VIEW_CELLS = 262_144
MAX_CAPTURE_CELLS = 1_000_000
MAX_PAYLOAD_BYTES = 8_388_608
MAX_PROFILES = 8
MAX_RETAINED_LEVEL_ROWS = MAX_PROFILES*766
MAX_EXTREMA_ENTRIES = 5*MAX_RETAINED_LEVEL_ROWS
# Little-endian, no implicit alignment; exact canonical sparse rows.
GROUP_DTYPE = np.dtype([("rgb","<u4"),("level","<u2"),("cells","<u4"),
                        ("changed","<u4"),("change_sum","<u8")],align=False)
_GROUP_FORMAT = "<IHIIQ"


def _rgb(code):
    return (int(code)>>16, (int(code)>>8)&255, int(code)&255)


def _decode(payload, expected):
    # Profiles are local measured records. Bound decoding even if a record
    # later arrives damaged, instead of trusting an encoded length.
    reader=zlib.decompressobj()
    value=reader.decompress(payload,expected+1)
    if len(value)!=expected or not reader.eof or reader.unused_data or reader.unconsumed_tail:
        raise ValueError("Invalid exact color table payload")
    return value


@dataclass(frozen=True,slots=True)
class SpatialColorMap:
    side: int
    palette_count: int
    index_width: int
    palette_sha256: str  # canonical sorted u32 RGB codes
    indices_sha256: str  # canonical row-major little-endian palette indices
    rgb_sha256: str
    palette_z: bytes
    indices_z: bytes

    def __post_init__(self):
        if (type(self.side) is not int or self.side<=0 or self.side*self.side>MAX_VIEW_CELLS or
                type(self.palette_count) is not int or not 1<=self.palette_count<=self.side*self.side or
                type(self.index_width) is not int or self.index_width not in (1,2,4) or
                self.palette_count>1<<(8*self.index_width) or
                type(self.palette_z) is not bytes or type(self.indices_z) is not bytes or
                not self.palette_z or not self.indices_z or
                len(self.palette_z)+len(self.indices_z)>MAX_PAYLOAD_BYTES):
            raise ValueError("Invalid bounded exact spatial color chart")

    @property
    def raw_bytes(self):
        return 4*self.palette_count+self.index_width*self.side*self.side

    @property
    def stored_bytes(self):
        return len(self.palette_z)+len(self.indices_z)

    def palette_and_indices(self):
        p=_decode(self.palette_z,4*self.palette_count)
        i=_decode(self.indices_z,self.index_width*self.side*self.side)
        if sha256(p).hexdigest()!=self.palette_sha256 or sha256(i).hexdigest()!=self.indices_sha256:
            raise ValueError("Color coordinate provenance digest mismatch")
        palette=np.frombuffer(p,dtype="<u4")
        indices=np.frombuffer(i,dtype=f"<u{self.index_width}")
        if (np.any(palette>0xffffff) or np.any(palette[1:]<=palette[:-1]) or
                np.any(indices>=len(palette))):
            raise ValueError("Invalid exact color palette/index map")
        if np.any(np.bincount(indices.astype(np.int64),minlength=len(palette))==0):
            raise ValueError("Unused color does not belong to observed palette")
        return palette,indices

    def reconstruct_rgb(self):
        palette,indices=self.palette_and_indices()
        codes=palette[indices]
        rgb=np.empty((len(codes),3),dtype=np.uint8)
        rgb[:,0]=codes>>16;rgb[:,1]=(codes>>8)&255;rgb[:,2]=codes&255
        out=rgb.tobytes(order="C")
        if sha256(out).hexdigest()!=self.rgb_sha256:
            raise ValueError("Spatial color chart does not reconstruct observed RGB")
        return out

    def color_at(self,x:int,y:int):
        if not (type(x) is int and type(y) is int and 0<=x<self.side and 0<=y<self.side):
            raise ValueError("Color coordinate outside local square")
        palette,indices=self.palette_and_indices()
        return _rgb(palette[indices[y*self.side+x]])


@dataclass(frozen=True,slots=True)
class JointColorLedger:
    """Sparse aggregate by exact color coordinate and attained fill cost.

    This table alone cannot reconstruct positions. The spatial map is
    separately reversible for RGB only. Nonretained cost memberships
    require recomputation from the raw crop and original seed/metric;
    the original fill retains its selected masks, level counts and cost SHA.
    """
    rows: int
    raw_sha256: str
    payload_z: bytes

    def __post_init__(self):
        if (type(self.rows) is not int or not 1<=self.rows<=MAX_VIEW_CELLS or
                type(self.payload_z) is not bytes or not self.payload_z or len(self.payload_z)>MAX_PAYLOAD_BYTES):
            raise ValueError("Invalid bounded sparse color table")

    @property
    def raw_bytes(self):
        return self.rows*GROUP_DTYPE.itemsize

    @property
    def stored_bytes(self):
        return len(self.payload_z)

    def groups(self):
        raw=_decode(self.payload_z,self.raw_bytes)
        if sha256(raw).hexdigest()!=self.raw_sha256:
            raise ValueError("Sparse color group digest mismatch")
        previous=(-1,-1)
        for code,level,cells,changed,change_sum in iter_unpack(_GROUP_FORMAT,raw):
            if (code>0xffffff or level>765 or (code,level)<=previous or
                    not 0<cells<=MAX_VIEW_CELLS or not 0<=changed<=cells or
                    not changed<=change_sum<=765*changed):
                raise ValueError("Invalid canonical observed color group")
            previous=(code,level)
            yield _rgb(code),level,cells,changed,change_sum


@dataclass(frozen=True,slots=True)
class LevelProfile:
    value: int
    next_level: int | None
    gap: int | None
    retained: bool  # inherited original mask candidate, not a new choice
    increment_cells: int
    cumulative_cells: int
    increment_distinct_colors: int
    introduced_colors: int
    cumulative_distinct_colors: int
    increment_rgb_min: tuple[int,int,int]
    increment_rgb_max: tuple[int,int,int]
    increment_rgb_sums: tuple[int,int,int]
    increment_changed_cells: int
    increment_change_sum: int
    increment_mean_change: Fraction
    cumulative_changed_cells: int
    cumulative_change_sum: int
    prior_mean_change: Fraction | None
    change_contrast_to_prior: Fraction | None


@dataclass(frozen=True,slots=True)
class Profile:
    frame: VisualFrameRef
    counterpart_ref: VisualFrameRef
    square: Square
    pair_index: int
    seed_global: tuple[int,int]
    seed_rgb: tuple[int,int,int]
    crop_rgb_sha256: str
    cost_sha256: str
    spatial: SpatialColorMap
    aggregate: JointColorLedger
    levels: tuple[LevelProfile,...]
    largest_area_increments: tuple[int,...]
    largest_numeric_gaps: tuple[int,...]
    largest_mean_changes: tuple[int,...]
    largest_change_contrasts: tuple[int,...]
    smallest_change_contrasts: tuple[int,...]
    retained_levels: tuple[int,...]
    stored_payload_bytes: int  # compressed binary tables, not metadata/RSS
    raw_payload_bytes: int
    epistemic: str = "observed_conditional_color_profiles_no_winner"


@dataclass(frozen=True,slots=True)
class ColorWork:
    captured_views: int = 0
    captured_cells: int = 0
    capture_omitted_views: int = 0
    attempted_views: int = 0
    sort_calls: int = 0
    sort_cells: int = 0
    joint_rows: int = 0
    palette_entries: int = 0
    level_rows: int = 0
    hash_units: int = 0
    compression_input_bytes: int = 0
    profiles_completed: int = 0
    retained_payload_bytes: int = 0  # binary payload only; metadata separately bounded
    retained_raw_payload_bytes: int = 0
    retained_level_rows: int = 0
    retained_extrema_entries: int = 0
    stopped: str | None = None


@dataclass(frozen=True,slots=True)
class Study:
    fill: FillStudy
    scope: VisualScope
    source_sha256: str
    status: str
    reason: str
    expected_fill_views: int
    completed_fill_views: int
    profiles: tuple[Profile,...]
    omitted_capture: tuple[tuple[str,Square],...]
    unprofiled_captured: tuple[tuple[str,Square],...]
    work: Work = Work()
    color_work: ColorWork = ColorWork()
    vocabulary: str = VERSION


class _Collector:
    def __init__(self):
        self.views=[]
        self.omitted=[]
        self.cells=0

    def capture(self,fill,rgb,cost,changes):
        n=fill.square.cells
        if n>MAX_VIEW_CELLS or self.cells+n>MAX_CAPTURE_CELLS or len(self.views)>=MAX_PROFILES:
            self.omitted.append((fill.frame.ref_id,fill.square))
            return
        # No new raw observation; these are transient read-only views of
        # the existing completed fill's source and cost/temporal arrays.
        arrays=tuple(a.view() for a in (rgb,cost,changes))
        for a in arrays:a.flags.writeable=False
        self.views.append((fill,*arrays))
        self.cells+=n


class _ColorStop(Exception):pass


class _Meter:
    def __init__(self,square,collector):
        self.square=square
        self.n={k:0 for k in ColorWork.__dataclass_fields__ if k!="stopped"}
        self.n["captured_views"]=len(collector.views)
        self.n["captured_cells"]=collector.cells
        self.n["capture_omitted_views"]=len(collector.omitted)
        self.stopped=None

    def check(self):
        self.square.check()

    def add(self,key,n=1):
        self.n[key]+=n

    def digest(self,raw,units):
        self.square.take("hash_cells",units)
        self.add("hash_units",units)
        result=sha256(raw).hexdigest()
        self.check()
        return result

    def compress(self,raw):
        self.check()
        self.add("compression_input_bytes",len(raw))
        value=zlib.compress(raw,level=1)
        self.check()
        return value

    def reserve(self,stored,raw,levels,extrema):
        if self.n["retained_payload_bytes"]+stored>MAX_PAYLOAD_BYTES:
            self.stopped="payload_bytes"
            raise _ColorStop
        if (self.n["retained_level_rows"]+levels>MAX_RETAINED_LEVEL_ROWS or
                self.n["retained_extrema_entries"]+extrema>MAX_EXTREMA_ENTRIES or
                self.n["profiles_completed"]>=MAX_PROFILES):
            self.stopped="profile_metadata"
            raise _ColorStop
        self.add("retained_payload_bytes",stored)
        self.add("retained_raw_payload_bytes",raw)
        self.add("retained_level_rows",levels)
        self.add("retained_extrema_entries",extrema)

    def snap(self):
        return ColorWork(**self.n,stopped=self.stopped or self.square.stopped)


def _extreme(levels,key,*,minimum=False):
    candidates=[(key(r),r.value) for r in levels if key(r) is not None]
    if not candidates:return ()
    best=(min if minimum else max)(v for v,_ in candidates)
    return tuple(i for v,i in candidates if v==best)


def _profile(f,rgb,cost,changes,meter):
    n=f.square.cells
    if rgb.shape!=(f.square.side,f.square.side,3) or cost.shape!=(n,) or changes.size!=n:
        raise ValueError("Exact observed square chart dimensions required")
    meter.add("attempted_views")
    flat=rgb.reshape(n,3)
    codes=(flat[:,0].astype(np.uint32)<<16)|(flat[:,1].astype(np.uint32)<<8)|flat[:,2].astype(np.uint32)
    # Packed exact coordinate + attained minimax cost. 10 low bits cover
    # the mathematical RGB L1 domain 0..765, not an acceptance threshold.
    if np.any(cost>765) or np.any(changes<0) or np.any(changes>765):
        raise ValueError("Color/fill cost outside exact L1 domain")
    if meter.digest(cost.tobytes(order="C"),n)!=f.cost_sha256:
        raise ValueError("Captured minimax chart changed")
    key=(codes.astype(np.uint64)<<10)|cost.astype(np.uint64)
    meter.check()
    meter.add("sort_calls");meter.add("sort_cells",n)
    order=np.argsort(key,kind="stable")
    sorted_key=key[order]
    joint_start=np.r_[0,np.flatnonzero(sorted_key[1:]!=sorted_key[:-1])+1]
    joint_count=np.diff(np.r_[joint_start,n])
    sorted_codes=sorted_key>>10
    color_start=np.r_[0,np.flatnonzero(sorted_codes[1:]!=sorted_codes[:-1])+1]
    color_count=np.diff(np.r_[color_start,n])
    palette=sorted_codes[color_start].astype("<u4")
    width=1 if len(palette)<=256 else 2 if len(palette)<=65536 else 4
    index_dtype=np.dtype(f"<u{width}")
    indices=np.empty(n,dtype=index_dtype)
    indices[order]=np.repeat(np.arange(len(palette),dtype=index_dtype),color_count)
    d=changes.reshape(n)[order].astype(np.int64)
    groups=np.empty(len(joint_start),dtype=GROUP_DTYPE)
    groups["rgb"]=(sorted_key[joint_start]>>10).astype("<u4")
    groups["level"]=(sorted_key[joint_start]&1023).astype("<u2")
    groups["cells"]=joint_count.astype("<u4")
    groups["changed"]=np.add.reduceat((d>0).astype(np.int64),joint_start).astype("<u4")
    groups["change_sum"]=np.add.reduceat(d,joint_start).astype("<u8")
    meter.add("joint_rows",len(groups));meter.add("palette_entries",len(palette))
    meter.check()
    # Exact integer reductions by attained level, not a repeated pixel
    # scan for every threshold or a floating-point weighted bincount.
    lev=groups["level"]
    cnt=groups["cells"].astype(np.int64)
    delta=groups["change_sum"].astype(np.int64)
    inc=np.zeros(766,dtype=np.int64);chg=np.zeros_like(inc);ds=np.zeros_like(inc)
    distinct=np.zeros_like(inc);introduced=np.zeros_like(inc)
    np.add.at(inc,lev,cnt);np.add.at(chg,lev,groups["changed"].astype(np.int64))
    np.add.at(ds,lev,delta);np.add.at(distinct,lev,1)
    first_color=np.r_[True,groups["rgb"][1:]!=groups["rgb"][:-1]]
    np.add.at(introduced,lev[first_color],1)
    rgb_codes=groups["rgb"]
    channels=np.stack((rgb_codes>>16,(rgb_codes>>8)&255,rgb_codes&255),axis=1).astype(np.int64)
    lo=np.full((766,3),256,dtype=np.int64)
    hi=np.full((766,3),-1,dtype=np.int64)
    sums=np.zeros((766,3),dtype=np.int64)
    for c in range(3):
        np.minimum.at(lo[:,c],lev,channels[:,c])
        np.maximum.at(hi[:,c],lev,channels[:,c])
        np.add.at(sums[:,c],lev,channels[:,c]*cnt)
    levels=[];area=changed=total_delta=colors=0
    for old in f.levels:
        k=old.value;count=int(inc[k])
        if count!=old.count:
            raise ValueError("Color increment differs from actual fill level")
        prior=Fraction(total_delta,area) if area else None
        mean=Fraction(int(ds[k]),count)
        area+=count;changed+=int(chg[k]);total_delta+=int(ds[k]);colors+=int(introduced[k])
        if area!=old.cumulative:
            raise ValueError("Color cumulative membership differs from actual fill")
        levels.append(LevelProfile(k,old.next_level,old.gap,old.retained,count,area,
                         int(distinct[k]),int(introduced[k]),colors,
                         tuple(int(x) for x in lo[k]),tuple(int(x) for x in hi[k]),
                         tuple(int(x) for x in sums[k]),int(chg[k]),int(ds[k]),mean,
                         changed,total_delta,prior,None if prior is None else mean-prior))
    if (area!=n or colors!=len(palette) or total_delta!=int(changes.sum(dtype=np.int64)) or
            changed!=int(np.count_nonzero(changes)) or int(np.count_nonzero(inc))!=len(levels)):
        raise ValueError("Exact sparse color mass/temporal accounting mismatch")
    meter.add("level_rows",len(levels))
    p_raw=palette.tobytes(order="C");i_raw=indices.tobytes(order="C")
    g_raw=groups.tobytes(order="C")
    p_hash=meter.digest(p_raw,len(palette));i_hash=meter.digest(i_raw,n)
    g_hash=meter.digest(g_raw,len(groups))
    spatial=SpatialColorMap(f.square.side,len(palette),width,p_hash,i_hash,f.crop_rgb_sha256,
                            meter.compress(p_raw),meter.compress(i_raw))
    aggregate=JointColorLedger(len(groups),g_hash,meter.compress(g_raw))
    # Roundtrip from *only* the retained palette/index payload; raw pixels
    # remain original evidence. Charge internal validation hashes for both
    # palette/index and reconstructed RGB (canonical record/cell units).
    meter.square.take("hash_cells",len(palette)+2*n)
    meter.add("hash_units",len(palette)+2*n)
    reconstructed=spatial.reconstruct_rgb()
    if reconstructed!=flat.tobytes(order="C"):
        raise ValueError("Exact color chart roundtrip differs from actual crop")
    meter.check()
    stored=spatial.stored_bytes+aggregate.stored_bytes
    raw=spatial.raw_bytes+aggregate.raw_bytes
    levels=tuple(levels)
    extrema=(_extreme(levels,lambda r:r.increment_cells),
             _extreme(levels,lambda r:r.gap),
             _extreme(levels,lambda r:r.increment_mean_change),
             _extreme(levels,lambda r:r.change_contrast_to_prior),
             _extreme(levels,lambda r:r.change_contrast_to_prior,minimum=True))
    meter.check()
    meter.reserve(stored,raw,len(levels),sum(len(v) for v in extrema))
    result=Profile(f.frame,f.counterpart_ref,f.square,f.pair_index,f.seed_global,f.seed_rgb,
                   f.crop_rgb_sha256,f.cost_sha256,spatial,aggregate,levels,
                   *extrema,tuple(r.value for r in levels if r.retained),stored,raw)
    meter.add("profiles_completed")
    return result


class ColorResearch(FillResearch):
    """Same native fill result with separately acquired exact color data."""
    def begin(self,memory:SpatialObservationMemory,scope:VisualScope,evidence:VideoEvidence,
              admission:VisualAdmission,sensor_limits:VideoLimits,*,deadline:float,profile_capture=None):
        collector=_Collector()
        fill=super().begin(memory,scope,evidence,admission,sensor_limits,deadline=deadline,capture=collector.capture)
        if fill is None:return None
        job=self._jobs[(scope,evidence.source_sha256)]
        meter=_Meter(job.meter,collector)
        profiles=[]
        status,reason="profiled_unresolved","Observed competing color/area/temporal levels; no winner or object claim"
        try:
            meter.check()
            for item in collector.views:
                profile=_profile(*item,meter)
                profiles.append(profile)
                if profile_capture is not None:
                    profile_capture(profile,*item)
            if collector.omitted:
                status,reason="partial_capture","Completed some profiles; capture limits left views unresolved"
            elif not profiles:
                status,reason="insufficient_fill","No completed native fill charts to profile"
        except _Stop:
            status,reason="exhausted",f"Shared color budget: {job.meter.stopped}"
        except _ColorStop:
            status,reason="exhausted",f"Color storage budget: {meter.stopped}"
        if monotonic()>=deadline:
            job.meter.stopped=job.meter.stopped or "deadline"
            status,reason="exhausted",f"Shared color budget: {job.meter.stopped}"
        result=Study(fill,scope,evidence.source_sha256,status,reason,
                     2*sum(r.selected for r in fill.regions),len(fill.fills),tuple(profiles),
                     tuple(collector.omitted),tuple((f.frame.ref_id,f.square) for f,*_ in collector.views[len(profiles):]),
                     job.meter.snap(),meter.snap())
        job.current=result
        return result
