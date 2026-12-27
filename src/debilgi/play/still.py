"""Truthful bounded single real RGB PNG observation; never a fabricated video."""
from __future__ import annotations

from hashlib import sha256
import shutil
import subprocess
from time import monotonic
import zlib

from debilgi.play.media import RGBFrame, VideoEvidence, VideoLimits

_SIGNATURE=b"\x89PNG\r\n\x1a\n"


def still_container(header:bytes)->str|None:
    return "png" if header.startswith(_SIGNATURE) else None


def decode_still(source:bytes,*,deadline:float,limits:VideoLimits=VideoLimits(),
                 expected_sha256:str|None=None)->VideoEvidence:
    if type(source) is not bytes:
        raise ValueError("Immutable actual source required")
    digest=sha256(source).hexdigest()
    base=dict(source_sha256=digest,source_size=len(source),container="png",codec="png",stream_index=0)
    def fail(status,reason,**kw):
        return VideoEvidence(**base,**kw,status=status,reason=reason)
    if expected_sha256 is not None and digest!=expected_sha256:
        return fail("source_changed","requested source differs from immutable actual snapshot")
    if len(source)>limits.max_source_bytes:
        return fail("exhausted","compressed source cap")
    if still_container(source) is None:
        return fail("unsupported","not a PNG still receipt")
    def left():
        t=deadline-monotonic()
        if t<=0:raise TimeoutError
        return t
    try:
        # Explicit ordinary PNG, exact RGB8. Reject animated/multiple images,
        # not interpret them as individual captures or invent media time.
        pos=8;wh=None;ended=False
        while pos+12<=len(source):
            left()
            n=int.from_bytes(source[pos:pos+4],"big")
            end=pos+12+n
            if end>len(source):return fail("decode_error","incomplete PNG chunk")
            tag=source[pos+4:pos+8];data=source[pos+8:pos+8+n]
            if zlib.crc32(tag+data)&0xffffffff!=int.from_bytes(source[pos+8+n:end],"big"):
                return fail("decode_error","invalid PNG chunk CRC")
            if pos==8:
                if tag!=b"IHDR" or n!=13:return fail("decode_error","missing PNG header")
                w,h=int.from_bytes(data[:4],"big"),int.from_bytes(data[4:8],"big")
                if data[8:]!=bytes((8,2,0,0,0)):
                    return fail("unsupported","only ordinary noninterlaced RGB8 PNG stills admitted")
                wh=(w,h)
            if tag==b"IHDR" and pos!=8:
                return fail("decode_error","multiple PNG headers")
            if tag==b"tRNS":
                return fail("unsupported","transparent PNG cannot be represented by exact RGB-only observations")
            if tag in {b"acTL",b"fcTL",b"fdAT"}:
                return fail("unsupported","animated PNG is not a single still observation")
            if tag==b"IEND":
                ended=(n==0 and end==len(source));break
            pos=end
        if not ended or wh is None:return fail("decode_error","incomplete single PNG source")
        w,h=wh;details=dict(width=w,height=h)
        if w<1 or h<1 or w*h>limits.max_frame_pixels or 3*w*h>limits.max_rgb_bytes:
            return fail("exhausted","decoded still cap",**details)
        decoder=shutil.which("ffmpeg")
        if not decoder:return fail("unavailable","local decoder not installed",**details)
        version=subprocess.run([decoder,"-version"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                               timeout=left(),check=False)
        if version.returncode:return fail("unavailable","decoder version unavailable",**details)
        details["decoder"]=version.stdout.splitlines()[0].decode("utf-8","replace")[:250]
        proc=subprocess.run([decoder,"-hide_banner","-loglevel","error","-nostdin","-xerror",
                             "-max_alloc",str(64*1024*1024),"-threads","1","-max_pixels",str(limits.max_frame_pixels),
                             "-protocol_whitelist","pipe","-noautorotate","-f","image2pipe","-c:v","png","-i","pipe:0",
                             "-map","0:v:0","-an","-sn","-dn","-threads","1","-frames:v","1",
                             "-pix_fmt","rgb24","-f","rawvideo","pipe:1"],
                            input=source,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=left(),check=False)
        if proc.returncode or len(proc.stdout)!=3*w*h:
            return fail("decode_error","bounded decoded still inconsistent with exact dimensions",**details)
        left()
        frame=RGBFrame(0,w,h,proc.stdout,None,None)
        left()
        return VideoEvidence(**base,**details,frames=(frame,),status="complete",reason="single actual PNG still; no media clock",
                             complete=True,end_reached=True)
    except (TimeoutError,subprocess.TimeoutExpired):
        return fail("timeout","sensor deadline exhausted")
    except (OSError,ValueError,IndexError):
        return fail("decode_error","local still decoder or metadata failure")
