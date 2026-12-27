"""Opt-in local one-pass GIF decoder cursor.

Transport only; no native observations until a requested complete window
passes the existing GIF descriptor, RGB24 opacity and timing checks.
"""
from __future__ import annotations
from collections import deque
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
from threading import Event, Thread
from time import monotonic

import numpy as np

from debilgi.play.media import VideoEvidence, VideoLimits, RGBFrame, GifSourceBoundary, _BASE, _FRAME
from debilgi.play.gif_sensor import _screen, _scan, _Unsupported, _Exhausted

_CHUNK=65536
_LOG_CAP=1024*1024
_ROW_CAP=128


class GifCursor:
    def __init__(self,source:bytes,limits:VideoLimits,deadline:float,*,allow_outer_residual:bool=False):
        if type(source) is not bytes or type(limits) is not VideoLimits or type(allow_outer_residual) is not bool:
            raise ValueError("immutable GIF source and native sensor limits required")
        self.source=source;self.limits=limits;self.deadline=deadline
        self.allow_outer_residual=allow_outer_residual;self.source_boundary=None;self.stream_end=len(source)
        self.digest=sha256(source).hexdigest()
        self.next_index=0;self.sequence=None;self.decoder=None
        self.proc=None;self.directory=None
        self.stdout_eof=False;self.stderr_eof=False
        self.linebuf=bytearray();self.rows=deque();self.row_index=0
        self.time_base=None;self.base_count=0
        self.closed=False;self.broken=False;self.ended=False
        self.abort_event=Event();self.window_log_bytes=0
        self.stats=dict(version_calls=0,decoder_starts=0,descriptor_scans=0,windows_requested=0,
            windows_returned=0,frames_returned=0,raw_bytes_read=0,complete_canvases_read=0,
            rgba_sha256=[],showinfo_rows_read=0,stderr_bytes_read=0,peak_row_queue=0,
            peak_line_bytes=0,peak_raw_frame_bytes=0,peak_window_rgb_bytes=0,
            stdout_pipe_capacity=None,stderr_pipe_capacity=None,source_bytes=len(source),
            temp_source_bytes=0,verified_eof=False,process_killed=False,process_reaped=False,
            process_exit_code=None,temp_removed=False,abort_requested=False,cleanup_pending=False,read_statuses=[])
    def snapshot(self):
        return {k:list(v) if isinstance(v,list) else v for k,v in self.stats.items()}
    def _remaining(self,deadline):
        t=min(deadline,self.deadline)-monotonic()
        if t<=0 or self.abort_event.is_set():raise TimeoutError
        return t
    def abort(self):
        self.abort_event.set();self.stats["abort_requested"]=True
        p=self.proc
        if p is not None and p.poll() is None:
            try:p.kill();self.stats["process_killed"]=True
            except ProcessLookupError:pass
    def close(self):
        if self.closed:return
        self.closed=True
        p=self.proc
        try:
            if p is not None:
                if p.poll() is None:
                    try:p.kill();self.stats["process_killed"]=True
                    except ProcessLookupError:pass
                try:
                    try:
                        self.stats["process_exit_code"]=p.wait(timeout=2)
                        self.stats["process_reaped"]=True
                    except subprocess.TimeoutExpired:
                        # SIGKILL already issued. Pathological OS scheduling
                        # can delay process exit; don't block a client forever.
                        # Explicitly report pending reap and retain this child
                        # in a daemon reaper, never expose another window.
                        self.stats["cleanup_pending"]=True
                        Thread(target=p.wait,daemon=True).start()
                finally:
                    for f in (p.stdout,p.stderr):
                        if f is not None:f.close()
        finally:
            if self.directory is not None:
                self.directory.cleanup()
                self.stats["temp_removed"]=True
            self.rows.clear();self.linebuf.clear()
    def _start(self,deadline):
        self._remaining(deadline)
        decoder=shutil.which("ffmpeg")
        if not decoder:raise FileNotFoundError("local decoder not installed")
        self.stats["version_calls"]+=1
        version=subprocess.run([decoder,"-version"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                               timeout=self._remaining(deadline),check=False)
        if version.returncode:raise FileNotFoundError("decoder version unavailable")
        self.decoder=version.stdout.splitlines()[0].decode("utf-8","replace")[:250]
        self.directory=tempfile.TemporaryDirectory(prefix="debilgi-gif-cursor-")
        path=Path(self.directory.name)/"input.gif"
        # Exact bounded byte view, not re-encoding/rewriting the original.
        path.write_bytes(memoryview(self.source)[:self.stream_end])
        self.stats["temp_source_bytes"]=self.stream_end
        common=["-protocol_whitelist","file","-f","gif","-ignore_loop","1","-min_delay","0",
                "-default_delay","0","-max_gif_delay","65535"]
        args=[decoder,"-hide_banner","-nostats","-loglevel","info","-nostdin","-xerror",
              "-max_alloc",str(64*1024*1024),"-threads","1","-filter_threads","1","-max_pixels",str(self.limits.max_frame_pixels),
              "-copyts","-noautorotate",*common,"-i",str(path),"-map","0:v:0","-an","-sn","-dn","-threads","1",
              "-vf","format=rgba,showinfo","-fps_mode","passthrough","-pix_fmt","rgba","-f","rawvideo","pipe:1"]
        self._remaining(deadline)
        self.proc=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0)
        self.stats["decoder_starts"]+=1
        for f in (self.proc.stdout,self.proc.stderr):os.set_blocking(f.fileno(),False)
        try:
            import fcntl
            self.stats["stdout_pipe_capacity"]=fcntl.fcntl(self.proc.stdout.fileno(),fcntl.F_GETPIPE_SZ)
            self.stats["stderr_pipe_capacity"]=fcntl.fcntl(self.proc.stderr.fileno(),fcntl.F_GETPIPE_SZ)
        except (ImportError,AttributeError,OSError):pass
        self._remaining(deadline)
    def _line(self,raw):
        line=raw.decode("utf-8",errors="replace")
        if "Parsed_showinfo" not in line:return
        if m:=_BASE.search(line):
            new=Fraction(int(m[1]),int(m[2]));self.base_count+=1
            if new<=0 or self.time_base is not None and new!=self.time_base:
                raise ValueError("GIF decoder time-base mismatch")
            self.time_base=new
        if m:=_FRAME.search(line):
            i=int(m[1]);pts=None if m[2] in {"NOPTS","N/A"} else int(m[2])
            if (int(m[4]),int(m[5]),m[3],i)!=(self.sequence.logical_width,self.sequence.logical_height,"rgba",self.row_index):
                raise ValueError("GIF changing canvas format/geometry/order")
            if len(self.rows)>=_ROW_CAP:raise _Exhausted("bounded decoder metadata queue")
            self.rows.append((i,pts,self.time_base));self.row_index+=1
            self.stats["showinfo_rows_read"]+=1
            self.stats["peak_row_queue"]=max(self.stats["peak_row_queue"],len(self.rows))
    def _logs(self,b):
        if not b:
            self.stderr_eof=True
            if self.linebuf:self._line(bytes(self.linebuf));self.linebuf.clear()
            return
        self.window_log_bytes+=len(b);self.stats["stderr_bytes_read"]+=len(b)
        if self.window_log_bytes>_LOG_CAP:raise _Exhausted("bounded decoder log window")
        self.linebuf.extend(b)
        self.stats["peak_line_bytes"]=max(self.stats["peak_line_bytes"],len(self.linebuf))
        if len(self.linebuf)>_LOG_CAP:raise _Exhausted("bounded decoder log line")
        lines=self.linebuf.split(b"\n");self.linebuf=bytearray(lines.pop())
        for line in lines:self._line(line)
    def _ready(self,files,deadline):
        if not files:raise ValueError("decoder streams ended prematurely")
        ready,_,_=select.select(files,[],[],self._remaining(deadline))
        if not ready:raise TimeoutError
        return ready
    def _read_canvas(self,idx,size,deadline):
        p=self.proc;raw=bytearray()
        # Read exactly this requested canvas, never another host RGBA canvas.
        while len(raw)<size or not self.rows:
            files=[]
            if len(raw)<size and not self.stdout_eof:files.append(p.stdout)
            if not self.stderr_eof:files.append(p.stderr)
            for f in self._ready(files,deadline):
                try:b=os.read(f.fileno(),min(_CHUNK,size-len(raw)) if f is p.stdout else _CHUNK)
                except BlockingIOError:continue
                if f is p.stdout:
                    if not b:self.stdout_eof=True
                    raw.extend(b);self.stats["raw_bytes_read"]+=len(b)
                    self.stats["peak_raw_frame_bytes"]=max(self.stats["peak_raw_frame_bytes"],len(raw))
                else:self._logs(b)
            if self.stdout_eof and len(raw)!=size:raise ValueError("short decoded RGBA canvas")
            if self.stderr_eof and not self.rows:raise ValueError("missing decoded timing row")
        n,pts,tb=self.rows.popleft()
        if n!=idx:raise ValueError("decoder row does not match requested global index")
        self.stats["complete_canvases_read"]+=1
        self.stats["rgba_sha256"].append((idx,sha256(raw).hexdigest()))
        self._remaining(deadline)
        return raw,pts,tb
    def _end(self,deadline):
        p=self.proc
        while not self.stdout_eof or not self.stderr_eof:
            files=[f for f,done in ((p.stdout,self.stdout_eof),(p.stderr,self.stderr_eof)) if not done]
            for f in self._ready(files,deadline):
                try:b=os.read(f.fileno(),_CHUNK)
                except BlockingIOError:continue
                if f is p.stdout:
                    self.stats["raw_bytes_read"]+=len(b)
                    if b:raise ValueError("extra decoded canvas bytes")
                    self.stdout_eof=True
                else:self._logs(b)
        code=p.wait(timeout=self._remaining(deadline))
        self.stats["process_exit_code"]=code;self.stats["process_reaped"]=True
        if code!=0 or self.rows or self.row_index!=self.sequence.frame_count or not self.base_count:
            raise ValueError("decoder final exit/count mismatch")
        self.ended=True;self.stats["verified_eof"]=True
    def read(self,*,deadline:float,limits:VideoLimits,start_index:int=0,expected_sha256:str|None=None):
        self.stats["windows_requested"]+=1
        self.window_log_bytes=0
        base=dict(source_sha256=self.digest,source_size=len(self.source),container="gif",codec="gif",stream_index=0,
                  start_index=start_index)
        details={}
        def fail(status,reason,**kw):
            self.broken=True
            self.stats["read_statuses"].append((start_index,status,0))
            self.close()
            return VideoEvidence(**base,**details,**kw,status=status,reason=reason)
        if (self.closed or self.broken or self.ended or type(start_index) is not int or start_index!=self.next_index or
                (start_index and expected_sha256!=self.digest)):
            return fail("source_changed","No current sequential decoder cursor for requested immutable source/index")
        if expected_sha256 is not None and expected_sha256!=self.digest:
            return fail("source_changed","requested source differs from immutable actual snapshot")
        if (type(limits) is not VideoLimits or limits.max_frames>self.limits.max_frames or
                (limits.max_source_bytes,limits.max_frame_pixels,limits.max_rgb_bytes)!=
                (self.limits.max_source_bytes,self.limits.max_frame_pixels,self.limits.max_rgb_bytes)):
            return fail("unsupported","Cursor sensor limits changed")
        if self.stats["windows_requested"]>64:return fail("exhausted","Cursor window safety cap")
        if len(self.source)>limits.max_source_bytes:return fail("exhausted","compressed source cap")
        try:
            self._remaining(deadline)
            w,h,_,_,_=_screen(self.source);details.update(width=w,height=h)
            cells=w*h;rgba_bytes=4*cells;capacity=min(limits.max_frames,limits.max_rgb_bytes//rgba_bytes)
            if cells>limits.max_frame_pixels or capacity<1:return fail("exhausted","GIF decoded canvas cap")
            self.stats["descriptor_scans"]+=1
            boundary=[] if self.allow_outer_residual else None
            sequence,controls=_scan(self.source,start=start_index,count=capacity,remaining=lambda:self._remaining(deadline),
                                    boundary_sink=boundary)
            if boundary is not None:
                end=boundary[0]
                if self.sequence is not None and end!=self.stream_end:
                    return fail("source_changed","GIF stream boundary changed")
                self.stream_end=end
                if end<len(self.source) and self.source_boundary is None:
                    raw=memoryview(self.source)
                    self.source_boundary=GifSourceBoundary(self.digest,len(self.source),0,end,sha256(raw[:end]).hexdigest(),
                                                          end,len(self.source),len(self.source)-end,sha256(raw[end:]).hexdigest())
                sequence=replace(sequence,source_boundary=self.source_boundary)
            details.update(gif_sequence=sequence,gif_window_capacity=capacity,gif_controls=controls)
            if self.sequence is not None and sequence!=self.sequence:return fail("source_changed","GIF descriptor ledger changed")
            self.sequence=sequence
            if not controls:return fail("decode_error","Sequential cursor has no next control before verified decoder EOF")
            if self.proc is None:self._start(deadline)
            details["decoder"]=self.decoder
            frames=[];actual=[];problem=None
            for q in controls:
                raw,pts,tb=self._read_canvas(q.index,rgba_bytes,deadline)
                q=replace(q,decoder_pts=pts,decoder_time_base=tb);actual.append(q)
                pixels=np.frombuffer(raw,dtype=np.uint8).reshape(cells,4)
                if not np.all(pixels[:,3]==255):
                    if problem is None:problem=("unsupported",f"Decoded GIF canvas {q.index} has nonopaque cells; RGB-only observation unsupported")
                elif q.declared_pts_cs is not None and (pts is None or tb is None or pts*tb!=Fraction(q.declared_pts_cs,100)):
                    if problem is None:problem=("decode_error","Decoder GIF PTS differs from known source-declared relative delay timeline")
                elif problem is None:
                    p,t=(pts,tb) if q.declared_pts_cs is not None else (None,None)
                    frames.append(RGBFrame(q.index,w,h,pixels[:,:3].tobytes(),p,t,gif_info=q))
                    self.stats["peak_window_rgb_bytes"]=max(self.stats["peak_window_rgb_bytes"],len(frames)*3*cells)
                del pixels,raw
            details["gif_controls"]=tuple(actual)
            if not self.base_count:return fail("decode_error","GIF decoded timing/frame count mismatch")
            if problem:return fail(*problem)
            end=start_index+len(frames)==sequence.frame_count
            complete=start_index==0 and end and self.source_boundary is None
            if end:self._end(deadline)
            elif self.proc.poll() not in (None,0):
                return fail("decode_error","persistent GIF decoder ended unsuccessfully")
            self._remaining(deadline)
            self.next_index+=len(frames)
            self.stats["windows_returned"]+=1;self.stats["frames_returned"]+=len(frames)
            status="complete" if complete else "sampled"
            self.stats["read_statuses"].append((start_index,status,len(frames)))
            reason=("decoded one whole encoded GIF pass" if complete else "bounded GIF window reaches encoded end" if end
                    else "bounded single-pass GIF window; more source images remain")
            if self.source_boundary is not None:
                reason=("verified first encoded GIF stream EOF; outer source remainder uninterpreted" if end else
                        "bounded first GIF stream window; outer source remainder uninterpreted")
            return VideoEvidence(**base,**details,frames=tuple(frames),status=status,reason=reason,
                                 complete=complete,end_reached=end)
        except _Unsupported as e:return fail("unsupported",str(e))
        except _Exhausted as e:return fail("exhausted",str(e))
        except (subprocess.TimeoutExpired,TimeoutError):return fail("timeout","GIF sensor deadline exhausted")
        except FileNotFoundError as e:return fail("unavailable",str(e))
        except (OSError,ValueError,KeyError,TypeError,IndexError,ZeroDivisionError):return fail("decode_error","Invalid or inconsistent GIF source/decoder metadata")
