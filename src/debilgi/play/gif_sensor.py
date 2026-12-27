"""Bounded GIF source-control ledger and neutral opaque-canvas sensor.

Recognize the GIF image/control syntax described in GIF89a rather than
choosing visual features or learning from an artificial loop. FFmpeg alone
decodes LZW, palettes, interlace and disposal into full logical RGBA canvases.
Only opaque outputs enter the existing RGB24 cognitive observation carrier.
Raw declared delays are distinguished from decoder-effective timing.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import monotonic

import numpy as np

from debilgi.play.media import GifFrameInfo, GifSequence, RGBFrame, VideoEvidence, VideoLimits, _BASE, _FRAME


class _Unsupported(ValueError):pass
class _Exhausted(ValueError):pass


def _screen(source):
    if len(source)<13 or source[:6] not in {b"GIF87a",b"GIF89a"}:
        raise ValueError("Incomplete or unrecognized GIF logical screen")
    w=int.from_bytes(source[6:8],"little");h=int.from_bytes(source[8:10],"little")
    if w<=0 or h<=0:raise ValueError("Invalid GIF logical screen")
    packed=source[10]
    global_entries=(1<<((packed&7)+1)) if packed&128 else 0
    bg=source[11] if global_entries else None
    if bg is not None and bg>=global_entries:raise ValueError("Invalid GIF background index")
    return w,h,global_entries,bg,source[12]


def _scan(source,*,start,count,remaining,boundary_sink=None):
    """Read every original block descriptor, skip actual compressed payload.

    Keep only the requested bounded control window. Fail on graphics blocks
    (e.g. plain text) that the one-image-per-frame decoder ledger cannot carry.
    This does not decode or infer a feature from the GIF images.
    """
    w,h,global_entries,bg,aspect=_screen(source)
    pos=13+3*global_entries
    if pos>len(source):raise ValueError("Truncated GIF global palette")
    def take(n):
        nonlocal pos
        remaining()
        if pos+n>len(source):raise ValueError("Truncated GIF block")
        out=source[pos:pos+n];pos+=n
        return out
    def byte():return take(1)[0]
    def blocks():
        nonlocal pos
        while True:
            n=byte()
            if not n:return
            if pos+n>len(source):raise ValueError("Truncated GIF data subblock")
            old=pos;pos+=n
            yield old,n
    pending=None;loop=None;frame_count=0;cursor=0;delay_sum=0;unknown=0;controls=[]
    while True:
        tag=byte()
        if tag==0x3b:
            if pending is not None or not frame_count or (boundary_sink is None and pos!=len(source)):
                raise ValueError("Incomplete or trailing GIF graphic sequence")
            # The first grammar-reached top-level trailer ends this stream.
            # Only explicit cursor research permits an uninterpreted outer
            # byte range; never search for a trailer inside compressed data.
            if boundary_sink is not None:boundary_sink.append(pos)
            break
        if tag==0x21:
            extension=byte()
            if extension==0xf9:
                if pending is not None or byte()!=4:raise ValueError("Ambiguous GIF graphic control")
                packed,lo,hi,ti=take(4)
                if byte()!=0:raise ValueError("Invalid GIF graphic control terminator")
                disposal=(packed>>2)&7
                if packed&0xe0 or disposal>3:raise _Unsupported("Reserved GIF graphic-control meaning")
                pending=(lo+256*hi,disposal,ti if packed&1 else None,bool(packed&2))
            elif extension==0xff:
                if byte()!=11:raise ValueError("Invalid GIF application identifier")
                app=take(11)
                if app in {b"NETSCAPE2.0",b"ANIMEXTS1.0"}:
                    # Raw application extension counts, exactly once observed
                    # sequence regardless of the playback repeat instruction.
                    chunks=[]
                    for k,n in blocks():
                        if len(chunks)>=1 or n!=3:raise _Unsupported("Ambiguous GIF loop extension")
                        chunks.append(source[k:k+n])
                    if len(chunks)!=1 or chunks[0][0]!=1:raise _Unsupported("Unknown GIF loop instruction")
                    value=int.from_bytes(chunks[0][1:],"little")
                    if loop is not None and loop!=value:raise _Unsupported("Conflicting GIF loop instructions")
                    loop=value
                else:
                    for _ in blocks():pass
            elif extension==0xfe:
                for _ in blocks():pass  # source comment, not an image
            elif extension==0x01:
                raise _Unsupported("GIF plain-text graphic block has no admitted image-frame representation")
            else:
                raise _Unsupported("Unknown GIF extension")
            continue
        if tag!=0x2c:raise ValueError("Invalid GIF block delimiter")
        descriptor=take(9)
        x,y,fw,fh=(int.from_bytes(descriptor[k:k+2],"little") for k in range(0,8,2))
        flags=descriptor[8]
        if fw<=0 or fh<=0 or x+fw>w or y+fh>h:raise ValueError("GIF image outside logical screen")
        local_entries=(1<<((flags&7)+1)) if flags&128 else 0
        if local_entries:take(3*local_entries)
        elif not global_entries:raise _Unsupported("GIF image without explicit colour table")
        if not 2<=byte()<=8:raise ValueError("Invalid GIF LZW code-size field")
        for _ in blocks():pass
        delay,disposal,transparent,waits=pending if pending is not None else (None,None,None,False)
        pending=None
        if transparent is not None and transparent>=(local_entries or global_entries):
            raise ValueError("GIF transparency index outside its palette")
        if start<=frame_count<start+count:
            controls.append(GifFrameInfo(frame_count,x,y,fw,fh,bool(flags&64),local_entries,delay,disposal,
                                         transparent,waits,cursor))
        frame_count+=1
        if frame_count>100_000:raise _Exhausted("GIF source frame-descriptor cap")
        delay_sum+=delay or 0
        if delay is None or delay==0 or waits:
            unknown+=1;cursor=None
        elif cursor is not None:cursor+=delay
    if frame_count==1 and unknown:
        controls=[replace(q,declared_pts_cs=None) for q in controls]
    sequence=GifSequence(source[:6].decode("ascii"),w,h,frame_count,loop,bg,aspect,
                         delay_sum,None if unknown else delay_sum,unknown)
    remaining()
    return sequence,tuple(controls)


def decode_gif(source:bytes,*,deadline:float,limits:VideoLimits=VideoLimits(),start_index:int=0,
               expected_sha256:str|None=None)->VideoEvidence:
    if type(source) is not bytes or type(start_index) is not int or not 0<=start_index<=100_000:
        raise ValueError("Immutable source and bounded decoder index required")
    if expected_sha256 is not None and (type(expected_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}",expected_sha256)):
        raise ValueError("Exact expected source digest required")
    digest=sha256(source).hexdigest()
    base=dict(source_sha256=digest,source_size=len(source),container="gif",codec="gif",stream_index=0,
              start_index=start_index)
    details={}
    def fail(status,reason,**kw):return VideoEvidence(**base,**details,**kw,status=status,reason=reason)
    def remaining():
        t=deadline-monotonic()
        if t<=0:raise TimeoutError
        return t
    if expected_sha256 is not None and expected_sha256!=digest:
        return fail("source_changed","requested source differs from immutable actual snapshot")
    if len(source)>limits.max_source_bytes:return fail("exhausted","compressed source cap")
    try:
        remaining()
        w,h,_,_,_=_screen(source)
        details.update(width=w,height=h)
        cells=w*h;rgba_bytes=4*cells
        # Count real temporary RGBA decoder bytes, not just retained RGB.
        # No larger allowance than the existing sensor byte and pixel caps.
        capacity=min(limits.max_frames,limits.max_rgb_bytes//rgba_bytes)
        if cells>limits.max_frame_pixels or capacity<1:return fail("exhausted","GIF decoded canvas cap")
        sequence,controls=_scan(source,start=start_index,count=capacity,remaining=remaining)
        details.update(gif_sequence=sequence,gif_window_capacity=capacity,gif_controls=controls)
        if not controls:return fail("empty_window","single encoded GIF pass ended before requested frame",end_reached=True)
        count=len(controls)
        decoder=shutil.which("ffmpeg")
        if not decoder:return fail("unavailable","local decoder not installed")
        version=subprocess.run([decoder,"-version"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                               timeout=remaining(),check=False)
        if version.returncode:return fail("unavailable","decoder version unavailable")
        details["decoder"]=version.stdout.splitlines()[0].decode("utf-8","replace")[:250]
        with tempfile.TemporaryDirectory(prefix="debilgi-gif-") as directory:
            path=Path(directory)/"input.gif";path.write_bytes(source)
            raw=Path(directory)/"raw.rgba";log=Path(directory)/"decoder.log"
            filters=f"select=gte(n\\,{start_index}),format=rgba,showinfo" if start_index else "format=rgba,showinfo"
            # One encoded pass, no replay, frame-rate normalization, physical
            # time assumption, resizing, or synthetic transparency background.
            common=["-protocol_whitelist","file","-f","gif","-ignore_loop","1","-min_delay","0",
                    "-default_delay","0","-max_gif_delay","65535"]
            args=[decoder,"-hide_banner","-nostats","-loglevel","info","-nostdin","-xerror",
                  "-max_alloc",str(64*1024*1024),"-threads","1","-filter_threads","1","-max_pixels",str(limits.max_frame_pixels),
                  "-copyts","-noautorotate",*common,"-i",str(path),"-map","0:v:0","-an","-sn","-dn","-threads","1",
                  "-vf",filters,"-fps_mode","passthrough","-frames:v",str(count),"-pix_fmt","rgba",
                  "-f","rawvideo","pipe:1"]
            with raw.open("wb") as out,log.open("wb") as trace:
                proc=subprocess.run(args,stdout=out,stderr=trace,timeout=remaining(),check=False)
            if proc.returncode:return fail("decode_error","bounded GIF decoder did not finish successfully")
            if raw.stat().st_size!=count*rgba_bytes or raw.stat().st_size>limits.max_rgb_bytes or log.stat().st_size>1024*1024:
                return fail("decode_error","GIF image-descriptor and decoded canvas count/size mismatch")
            rows=[];time_base=None;base_count=0
            for line in log.read_text(encoding="utf-8",errors="replace").splitlines():
                if "Parsed_showinfo" not in line:continue
                if match:=_BASE.search(line):
                    new=Fraction(int(match[1]),int(match[2]));base_count+=1
                    if new<=0 or time_base is not None and new!=time_base:return fail("decode_error","GIF decoder time-base mismatch")
                    time_base=new
                if match:=_FRAME.search(line):
                    i=int(match[1]);pts=None if match[2] in {"NOPTS","N/A"} else int(match[2])
                    if int(match[4])!=w or int(match[5])!=h or match[3]!="rgba" or i!=len(rows):
                        return fail("decode_error","GIF changing canvas format/geometry/order")
                    rows.append((pts,time_base))
            if len(rows)!=count or not base_count:return fail("decode_error","GIF decoded timing/frame count mismatch")
            actual=tuple(replace(q,decoder_pts=pts,decoder_time_base=tb) for q,(pts,tb) in zip(controls,rows,strict=True))
            details["gif_controls"]=actual
            frames=[]
            with raw.open("rb") as f:
                for q in actual:
                    remaining()
                    canvas=f.read(rgba_bytes)
                    if len(canvas)!=rgba_bytes:return fail("decode_error","Incomplete GIF logical RGBA canvas")
                    pixels=np.frombuffer(canvas,dtype=np.uint8).reshape(cells,4)
                    if not np.all(pixels[:,3]==255):
                        return fail("unsupported",f"Decoded GIF canvas {q.index} has nonopaque cells; RGB-only observation unsupported")
                    if q.declared_pts_cs is not None:
                        if (q.decoder_pts is None or q.decoder_time_base is None or
                                q.decoder_pts*q.decoder_time_base!=Fraction(q.declared_pts_cs,100)):
                            return fail("decode_error","Decoder GIF PTS differs from known source-declared relative delay timeline")
                        pts,tb=q.decoder_pts,q.decoder_time_base
                    else:
                        pts=tb=None  # preserve effective decoder ticks in q, not fabricated source time
                    frames.append(RGBFrame(q.index,w,h,pixels[:,:3].tobytes(),pts,tb,gif_info=q))
                if f.read(1):return fail("decode_error","Unexpected extra GIF canvas bytes")
            remaining()
            end=start_index+len(frames)==sequence.frame_count
            complete=start_index==0 and end
            reason=("decoded one whole encoded GIF pass" if complete else "bounded GIF window reaches encoded end" if end
                    else "bounded single-pass GIF window; more source images remain")
            return VideoEvidence(**base,**details,frames=tuple(frames),status="complete" if complete else "sampled",
                                 reason=reason,complete=complete,end_reached=end)
    except _Unsupported as e:return fail("unsupported",str(e))
    except _Exhausted as e:return fail("exhausted",str(e))
    except (subprocess.TimeoutExpired,TimeoutError):return fail("timeout","GIF sensor deadline exhausted")
    except (OSError,ValueError,KeyError,TypeError,IndexError,ZeroDivisionError):return fail("decode_error","Invalid or inconsistent GIF source/decoder metadata")
