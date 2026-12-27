"""Bounded local video sensor, not a perception or semantic learner.

Only real decoded observations: exact RGB24 decoder output, source digest,
frame order and decoder PTS. No resizing, reduced palette, segmentation,
chosen objects, visual features, descriptions, rewards, or inferred motion.
The existing 16-colour Grid contract is deliberately not changed.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from time import monotonic


@dataclass(frozen=True, slots=True)
class VideoLimits:
    max_source_bytes: int = 16 * 1024 * 1024
    max_frame_pixels: int = 2_073_600
    max_rgb_bytes: int = 16 * 1024 * 1024
    max_frames: int = 8

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in (self.max_source_bytes,self.max_frame_pixels,
                                                       self.max_rgb_bytes,self.max_frames)):
            raise ValueError("Positive exact sensor caps required")
        if (self.max_source_bytes>64*1024*1024 or self.max_frame_pixels>4_194_304 or
                self.max_rgb_bytes>64*1024*1024 or self.max_frames>128):
            raise ValueError("Sensor caps exceed bounded local safety limits")


@dataclass(frozen=True, slots=True)
class GifSourceBoundary:
    """Exact first valid GIF stream and uninterpreted outer-source remainder.

    The immutable original source is the identity. The suffix is a reference
    by range and digest, not decoded, classified or internally reconstructed.
    """
    source_sha256:str
    source_size:int
    stream_start:int
    stream_end:int
    stream_sha256:str
    residual_start:int
    residual_end:int
    residual_size:int
    residual_sha256:str
    residual_status:str="uninterpreted"

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.source_size,self.stream_start,self.stream_end,
                                            self.residual_start,self.residual_end,self.residual_size)) or
                not 14<=self.stream_end<self.source_size<=64*1024*1024 or self.stream_start!=0 or
                self.residual_start!=self.stream_end or self.residual_end!=self.source_size or
                self.residual_size!=self.residual_end-self.residual_start or self.residual_status!="uninterpreted" or
                any(type(d) is not str or not re.fullmatch(r"[0-9a-f]{64}",d) for d in
                    (self.source_sha256,self.stream_sha256,self.residual_sha256))):
            raise ValueError("Exact validated GIF stream and uninterpreted source range required")


@dataclass(frozen=True, slots=True)
class GifSequence:
    """Source control metadata, not an assertion of physical event time.

    loop_repeats_raw is the application extension field (0 means its
    infinitely-looped playback instruction), not additional observed frames.
    """
    version:str
    logical_width:int
    logical_height:int
    frame_count:int
    loop_repeats_raw:int|None
    background_index:int|None
    pixel_aspect_byte:int
    declared_delay_sum_cs:int
    declared_duration_cs:int|None
    unresolved_delay_count:int
    source_boundary:GifSourceBoundary|None=None

    def __post_init__(self):
        if (self.version not in {"GIF87a","GIF89a"} or
                any(type(x) is not int or x<=0 for x in (self.logical_width,self.logical_height,self.frame_count)) or
                self.frame_count>100_000 or
                self.source_boundary is not None and type(self.source_boundary) is not GifSourceBoundary or
                self.loop_repeats_raw is not None and (type(self.loop_repeats_raw) is not int or not 0<=self.loop_repeats_raw<=65535) or
                self.background_index is not None and (type(self.background_index) is not int or not 0<=self.background_index<=255) or
                type(self.pixel_aspect_byte) is not int or not 0<=self.pixel_aspect_byte<=255 or
                type(self.declared_delay_sum_cs) is not int or not 0<=self.declared_delay_sum_cs<=65535*self.frame_count or
                type(self.unresolved_delay_count) is not int or not 0<=self.unresolved_delay_count<=self.frame_count or
                (self.declared_duration_cs is None)!=(self.unresolved_delay_count>0) or
                self.declared_duration_cs is not None and (type(self.declared_duration_cs) is not int or
                                                          self.declared_duration_cs!=self.declared_delay_sum_cs)):
            raise ValueError("Exact bounded GIF sequence metadata required")


@dataclass(frozen=True, slots=True)
class GifFrameInfo:
    """Original image/control block and effective decoder timing kept distinct."""
    index:int
    left:int
    top:int
    width:int
    height:int
    interlaced:bool
    local_palette_entries:int
    delay_cs:int|None
    disposal:int|None
    transparent_index:int|None
    waits_for_input:bool
    declared_pts_cs:int|None
    decoder_pts:int|None=None
    decoder_time_base:Fraction|None=None

    def __post_init__(self):
        if (any(type(x) is not int or x<0 for x in (self.index,self.left,self.top)) or
                any(type(x) is not int or x<=0 for x in (self.width,self.height)) or
                type(self.interlaced) is not bool or type(self.waits_for_input) is not bool or
                type(self.local_palette_entries) is not int or self.local_palette_entries not in {0,2,4,8,16,32,64,128,256} or
                self.delay_cs is not None and (type(self.delay_cs) is not int or not 0<=self.delay_cs<=65535) or
                self.disposal is not None and (type(self.disposal) is not int or not 0<=self.disposal<=3) or
                self.transparent_index is not None and (type(self.transparent_index) is not int or not 0<=self.transparent_index<=255) or
                self.declared_pts_cs is not None and (type(self.declared_pts_cs) is not int or self.declared_pts_cs<0) or
                self.decoder_pts is not None and type(self.decoder_pts) is not int or
                self.decoder_time_base is not None and (type(self.decoder_time_base) is not Fraction or self.decoder_time_base<=0)):
            raise ValueError("Exact GIF frame control/time metadata required")


@dataclass(frozen=True, slots=True)
class RGBFrame:
    """One decoder-emitted frame; x/y are exact observed sample positions."""
    index: int
    width: int
    height: int
    rgb: bytes
    pts: int | None
    time_base: Fraction | None
    gif_info: GifFrameInfo | None = None
    sha256: str = field(init=False)

    def __post_init__(self):
        if (type(self.index) is not int or self.index < 0 or type(self.width) is not int
                or type(self.height) is not int or self.width <= 0 or self.height <= 0
                or type(self.rgb) is not bytes or len(self.rgb)!=self.width*self.height*3
                or self.pts is not None and type(self.pts) is not int
                or self.time_base is not None and (type(self.time_base) is not Fraction or self.time_base <= 0)):
            raise ValueError("Exact immutable RGB24 frame and decoder time coordinates required")
        if self.gif_info is not None:
            g=self.gif_info
            if (type(g) is not GifFrameInfo or g.index!=self.index or
                    g.left+g.width>self.width or g.top+g.height>self.height or
                    g.declared_pts_cs is None and (self.pts is not None or self.time_base is not None) or
                    g.declared_pts_cs is not None and (self.timestamp!=Fraction(g.declared_pts_cs,100) or
                        g.decoder_pts is None or g.decoder_time_base is None or
                        g.decoder_pts*g.decoder_time_base!=self.timestamp or
                        self.pts!=g.decoder_pts or self.time_base!=g.decoder_time_base)):
                raise ValueError("GIF canvas/source/decoder time mismatch")
        object.__setattr__(self,"sha256",hashlib.sha256(self.rgb).hexdigest())

    @property
    def timestamp(self) -> Fraction | None:
        return self.pts*self.time_base if self.pts is not None and self.time_base is not None else None

    def pixel(self,x:int,y:int) -> tuple[int,int,int]:
        if type(x) is not int or type(y) is not int or not (0<=x<self.width and 0<=y<self.height):
            raise ValueError("Observed pixel coordinates out of bounds")
        n=3*(y*self.width+x)
        return self.rgb[n],self.rgb[n+1],self.rgb[n+2]


@dataclass(frozen=True, slots=True)
class VideoEvidence:
    """Local sensory receipt, not a claim of understanding video contents."""
    source_sha256: str
    source_size: int
    container: str
    codec: str | None = None
    decoder: str | None = None
    stream_index: int | None = None
    width: int | None = None
    height: int | None = None
    frames: tuple[RGBFrame,...] = ()
    status: str = "unknown"
    reason: str = ""
    complete: bool = False
    start_index: int = 0
    end_reached: bool = False  # validated first GIF stream only if source_boundary exists
    gif_sequence: GifSequence | None = None
    gif_window_capacity: int | None = None  # includes decoded RGBA temporary byte cap
    gif_controls: tuple[GifFrameInfo,...] = ()

    @property
    def rgb_bytes(self) -> int:
        return sum(len(f.rgb) for f in self.frames)


def video_container(header: bytes) -> str | None:
    # Explicit binary container admission rather than interpreting arbitrary
    # files as playlists/scripts. First supported family ISO Base Media (MP4,
    # MOV variants with ftyp). This is decoder plumbing, not semantic content.
    if len(header)>=12 and header[4:8]==b"ftyp" and int.from_bytes(header[:4],"big")>=12:
        return "mov"
    if header[:6] in {b"GIF87a",b"GIF89a"}:
        return "gif"
    return None


# FFmpeg showinfo emits the original per-frame integer PTS and filter time base
# with copyts and passthrough. Never infer an evenly spaced time from frame rate.
_BASE = re.compile(r"config in time_base:\s*(\d+)/(\d+)")
_FRAME = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+|NOPTS|N/A)\b.*?\bfmt:(\S+).*?\bs:(\d+)x(\d+)")


def decode_video(source:bytes,*,deadline:float,limits:VideoLimits=VideoLimits(),
                 start_index:int=0,expected_sha256:str|None=None) -> VideoEvidence:
    """Decode a bounded immutable snapshot already opened by the caller.

    The bytes are *only* the authorized flat local file, never a URL or a path
    taken from the container. A private temp copy allows seekable MP4. Explicit
    mov demuxer, disabled external references, file-only protocol, no shell,
    no audio streams decoded, no autocrop/autorotate/scale/colour clustering.
    GIF dispatch uses its own explicit one-pass logical-canvas decoder and
    source control ledger, with opaque-only RGB admission.
    """
    if type(source) is not bytes or type(start_index) is not int or not 0<=start_index<=100_000:
        raise ValueError("Immutable source and bounded exact decoded-frame index required")
    if expected_sha256 is not None and (type(expected_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}",expected_sha256)):
        raise ValueError("Exact expected source digest required")
    container=video_container(source)
    if container=="gif":
        from debilgi.play.gif_sensor import decode_gif
        return decode_gif(source,deadline=deadline,limits=limits,start_index=start_index,expected_sha256=expected_sha256)
    base=dict(source_sha256=hashlib.sha256(source).hexdigest(),source_size=len(source),container=container or "unknown",start_index=start_index)
    def failure(status,reason,**kw):return VideoEvidence(**base,status=status,reason=reason,**kw)
    if expected_sha256 is not None and expected_sha256!=base["source_sha256"]:
        return failure("source_changed","requested source digest differs from actual immutable file snapshot")
    if container is None:return failure("unsupported","unsupported binary container")
    if len(source)>limits.max_source_bytes:return failure("exhausted","compressed source cap")
    probe=shutil.which("ffprobe");decoder=shutil.which("ffmpeg")
    if not probe or not decoder:return failure("unavailable","local decoder tools not installed")

    def remaining():
        t=deadline-monotonic()
        if t<=0:raise TimeoutError
        return t

    details={}
    try:
        remaining()
        with tempfile.TemporaryDirectory(prefix="debilgi-media-") as directory:
            path=Path(directory)/"input.mp4"
            path.write_bytes(source)
            # Permit only the recognized binary container decoder. mov external
            # track references and absolute aliases explicitly remain disabled.
            common=["-protocol_whitelist","file","-f",container,"-enable_drefs","0","-use_absolute_path","0"]
            probed=subprocess.run([probe,"-v","error","-max_alloc",str(64*1024*1024),*common,
                                   "-select_streams","v:0","-show_entries","stream=index,codec_name,width,height",
                                   "-of","json",str(path)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                  timeout=remaining(),check=False)
            if probed.returncode or len(probed.stdout)>16_384:return failure("decode_error","video stream probe failed")
            streams=json.loads(probed.stdout).get("streams",[])
            if len(streams)!=1:return failure("unsupported","no single selected video stream")
            stream=streams[0];w,h=stream.get("width"),stream.get("height")
            if type(w) is not int or type(h) is not int or w<=0 or h<=0:
                return failure("decode_error","missing exact decoded dimensions")
            details.update(codec=stream.get("codec_name"),stream_index=stream.get("index"),width=w,height=h)
            cells=w*h;frame_bytes=3*cells
            count=min(limits.max_frames,limits.max_rgb_bytes//frame_bytes)
            if cells>limits.max_frame_pixels or count<1:return failure("exhausted","decoded frame cap",**details)
            version=subprocess.run([decoder,"-version"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                                   timeout=remaining(),check=False)
            if version.returncode:return failure("unavailable","decoder version unavailable",**details)
            details["decoder"]=version.stdout.splitlines()[0].decode("utf-8","replace")[:250]
            # Do not resize/reorder frames. Decoder output itself converts the
            # encoded colour space to RGB24; recorded bytes are exact *that*
            # decoding, not a claim about lossless source-camera pixels.
            # Explicit on-demand *decoder sequence* index, not a timestamp
            # approximation or an externally chosen semantically special frame.
            # FFmpeg decodes/skips the preceding frames within the SAME deadline.
            filters=f"select=gte(n\\,{start_index}),format=rgb24,showinfo" if start_index else "format=rgb24,showinfo"
            # The decoder may align its internal coded picture/stride beyond
            # the visible w*h. Bound it by the configured pixel ceiling, not
            # the visible pixel count. The nominal geometry is checked above;
            # the exact emitted geometry, RGB byte count and frame/PTS records
            # are still checked below. This is not a process-wide RSS limit.
            args=[decoder,"-hide_banner","-nostats","-loglevel","info","-nostdin","-xerror","-max_alloc",str(64*1024*1024),
                  "-threads","1","-filter_threads","1","-max_pixels",str(limits.max_frame_pixels),"-copyts","-noautorotate",
                  *common,"-i",str(path),"-map","0:v:0","-an","-sn","-dn","-threads","1",
                  "-vf",filters,"-fps_mode","passthrough","-frames:v",str(count),
                  "-pix_fmt","rgb24","-f","rawvideo","pipe:1"]
            raw=Path(directory)/"raw.rgb";log=Path(directory)/"decoder.log"
            with raw.open("wb") as out,log.open("wb") as trace:
                decoded=subprocess.run(args,stdout=out,stderr=trace,timeout=remaining(),check=False)
            if decoded.returncode:return failure("decode_error","bounded decoder did not finish successfully",**details)
            size=raw.stat().st_size
            if size==0 and start_index:
                return failure("empty_window","decoder ended before requested index",end_reached=True,**details)
            if size<=0 or size>limits.max_rgb_bytes or size%frame_bytes:
                return failure("decode_error","incomplete or inconsistent RGB frame sequence",**details)
            frames_count=size//frame_bytes
            if frames_count>count or log.stat().st_size>1024*1024:
                return failure("decode_error","output/frame metadata cap mismatch",**details)
            rows=[];time_base=None;base_count=0
            for line in log.read_text(encoding="utf-8",errors="replace").splitlines():
                if "Parsed_showinfo" not in line:continue
                if match:=_BASE.search(line):
                    new=Fraction(int(match[1]),int(match[2]));base_count+=1
                    if new<=0 or time_base is not None and new!=time_base:
                        return failure("decode_error","inconsistent decoder time base",**details)
                    time_base=new
                if match:=_FRAME.search(line):
                    i=int(match[1]);pts=None if match[2] in {"NOPTS","N/A"} else int(match[2])
                    if int(match[4])!=w or int(match[5])!=h or match[3]!="rgb24" or i!=len(rows):
                        return failure("decode_error","changing or mismatched decoded frame format/order",**details)
                    rows.append((i,pts,time_base))
            if len(rows)!=frames_count or not base_count:
                return failure("decode_error","decoder frame/PTS record does not match exact RGB output",**details)
            frames=[]
            with raw.open("rb") as f:
                for i,pts,tb in rows:
                    remaining()
                    frame=f.read(frame_bytes)
                    frames.append(RGBFrame(start_index+i,w,h,frame,pts,tb))
                if f.read(1):return failure("decode_error","unexpected extra RGB bytes",**details)
            remaining()
            end_reached=frames_count<count  # reaching cap is conservatively partial
            complete=start_index==0 and end_reached
            reason=("decoder EOF before cap" if complete else "requested window reached decoder EOF" if end_reached
                    else "bounded frame window; further completion not established" if start_index
                    else "bounded frame prefix; completion not established")
            return VideoEvidence(**base,**details,frames=tuple(frames),status="complete" if complete else "sampled",
                                 reason=reason,complete=complete,end_reached=end_reached)
    except (subprocess.TimeoutExpired,TimeoutError):return failure("timeout","sensor deadline exhausted",**details)
    except (OSError,ValueError,KeyError,TypeError,IndexError,ZeroDivisionError):
        return failure("decode_error","local decoder or metadata failure",**details)
