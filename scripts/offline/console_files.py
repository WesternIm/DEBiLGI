"""Local console capability. No event handler or batch question dispatches commands."""

from __future__ import annotations

import asyncio
import ntpath
import os
import re
import stat
from collections import Counter
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from time import monotonic

_MAX_TEXT = 4000
_MAX_BYTES = 4 * _MAX_TEXT + 3  # UTF-8 with an optional BOM
_SAMPLE = 4096
VISUAL_RESEARCH_MODES = ("default", "scalar", "structure", "motion", "square", "moving_square", "forward_square", "fill_square", "stable_fill", "color_square", "boundary_choice", "adaptive_overview", "continuing_overview")


def request(line: str) -> str | None:
    command, _, tail = line.strip().partition(" ")
    tail = tail.strip()
    quoted = len(tail) > 1 and tail[0] == tail[-1] == '"'
    name = tail[1:-1] if quoted else tail
    if command == "/file":
        return name
    looks_like_name = PureWindowsPath(name).suffix or "/" in name or "\\" in name
    if not quoted and (" " in name or not looks_like_name or not any(c.isalpha() for c in name)):
        return None
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if any("impr" in form.grammemes for form in DEFAULT_MORPHOLOGY.parse_word(command)):
        return name
    return None


def _validate_name(name: str):
    if (
        not name
        or name in {".", ".."}
        or any(c in name for c in "/\\:\0")
        or name.endswith((".", " "))
        or (
            ntpath.isreserved(name)
            if hasattr(ntpath, "isreserved")
            else PureWindowsPath(name).is_reserved()
        )
    ):
        raise ValueError


def _ordinary(meta):
    return (
        stat.S_ISREG(meta.st_mode)
        and meta.st_nlink == 1
        and not getattr(meta, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


@contextmanager
def _open(inbox: Path, name: str):
    """One flat directory. Refuse links, devices, streams and non-regular files."""
    _validate_name(name)
    if os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
        directory = os.open(inbox, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if not _ordinary(os.stat(name, dir_fd=directory, follow_symlinks=False)):
                raise ValueError
            fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory)
        finally:
            os.close(directory)
    else:
        # On Windows, exclude junctions and verify the opened file's identity.
        root = inbox.lstat()
        if (
            not stat.S_ISDIR(root.st_mode)
            or getattr(root, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError
        path = inbox / name
        original = path.lstat()
        if not _ordinary(original):
            raise ValueError
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        if not os.path.samestat(original, os.fstat(fd)):
            os.close(fd)
            raise ValueError
    try:
        meta = os.fstat(fd)
        if not _ordinary(meta):
            raise ValueError
        yield fd, meta.st_size
    finally:
        os.close(fd)


def _observations(size: int, data: bytes) -> str:
    # Only observations from this bounded sample, without a format guess.
    message = [f"Размер {size} байт.", f"Просмотрено {len(data)} байт."]
    counts = Counter(data[i : i + 4] for i in range(len(data) - 3))
    repeated = [f"{key.hex()} × {n}" for key, n in counts.most_common(3) if n > 1]
    if repeated:
        message.append("Повторы четырёх байтов (hex) " + ", ".join(repeated) + ".")
    runs = re.findall(rb"(?<![0-9])[0-9]{1,18}(?![0-9])", data)
    if runs:
        message.append("Группы цифр ASCII " + ", ".join(x.decode() for x in runs[:8]) + ".")
    return " ".join(message)


async def _cursor_read(cursor,**kw):
    # Keep the worker alive until it can acknowledge cancellation and clean
    # its own process. Abort kills FFmpeg or interrupts bounded source scan.
    task=asyncio.create_task(asyncio.to_thread(cursor.read,**kw))
    try:return await asyncio.shield(task)
    except asyncio.CancelledError as cancelled:
        cursor.abort()
        # A second cancellation still must not race with the worker's
        # cleanup. The worker is bounded by the same absolute deadline.
        while not task.done():
            try:await asyncio.shield(task)
            except asyncio.CancelledError:cursor.abort()
            except Exception:break
        if task.done() and not task.cancelled():task.exception()
        raise cancelled


async def inspect_file(session, name: str, *, video_start:int=0, video_limits=None,
                       expected_video_sha:str|None=None, video_only:bool=False) -> str | None:
    holder=[None]
    if hasattr(session,"last_gif_cursor_stats"):
        session.last_gif_cursor_stats=None
    try:
        return await _inspect_file(session,name,video_start=video_start,video_limits=video_limits,
                                  expected_video_sha=expected_video_sha,video_only=video_only,cursor_holder=holder)
    finally:
        if holder[0] is not None:
            cursor=holder[0]
            cursor.close()
            session.last_gif_cursor_stats=cursor.snapshot()


async def _inspect_file(session, name: str, *, video_start:int=0, video_limits=None,
                        expected_video_sha:str|None=None, video_only:bool=False,cursor_holder) -> str | None:
    from debilgi.language import reading_budget, thinking

    deadline = monotonic() + min(reading_budget.WINDOW, thinking.seconds())
    from debilgi.play.media import VideoLimits, video_container
    from debilgi.play.still import still_container
    if video_limits is None and getattr(session,"visual_research_mode","default")=="continuing_overview":
        video_limits=getattr(session,"continuing_overview_sensor_limits",None)
    limits=video_limits if video_limits is not None else VideoLimits()
    if type(limits) is not VideoLimits or type(video_start) is not int or not 0<=video_start<=100_000:
        raise ValueError("Invalid video sensor budget/index")
    # Only the explicit local /file command can populate this sensor receipt.
    # Another file request never leaves a stale video masquerading as current.
    if hasattr(session, "last_video"):
        session.last_video = None
    if hasattr(session, "last_visual_receipt"):
        session.last_visual_receipt = None
        session.last_visual_scope = None
    if hasattr(session, "last_research"):
        session.last_research = None
    if hasattr(session, "last_structure"):
        session.last_structure = None
    if hasattr(session, "last_motion"):
        session.last_motion = None
    if hasattr(session, "last_square"):
        session.last_square = None
    if hasattr(session, "last_moving_square"):
        session.last_moving_square = None
    if hasattr(session, "last_fill_square"):
        session.last_fill_square = None
    if hasattr(session, "last_stable_fill"):
        session.last_stable_fill = None
    if hasattr(session, "last_color_square"):
        session.last_color_square = None
    if hasattr(session, "last_continuing_overview"):
        session.last_continuing_overview = None
    if hasattr(session, "last_adaptive_overview"):
        session.last_adaptive_overview = None
    if hasattr(session, "last_boundary_choice"):
        session.last_boundary_choice = None
    video_source = None
    is_still=False
    video_note = None
    try:
        with _open(session.path.parent / "входящие", name) as (fd, size):
            before = os.fstat(fd)
            # _open's yielded size and this read's own snapshot must describe
            # the same complete extent. A concurrent grow before this stat
            # would otherwise make a prefix look like the complete source.
            if not _ordinary(before) or before.st_size != size:
                return "Файл изменился до чтения; полный источник не получен."
            data = os.read(fd, size if size <= _MAX_BYTES else _SAMPLE)
            is_still=not video_only and video_start==0 and still_container(data) is not None
            if video_container(data) is not None or is_still:
                if size > limits.max_source_bytes:
                    video_note = "Видеосенсор: исходный файл превышает лимит."
                else:
                    chunks = [data]
                    consumed = len(data)
                    while consumed < size and monotonic() < deadline:
                        part = os.read(fd, min(65536, size-consumed))
                        if not part:
                            break
                        chunks.append(part)
                        consumed += len(part)
                    # Verify the expected extent terminates at EOF, then check
                    # the opened regular file's metadata again. Do not digest
                    # a prefix as a complete encoded source if any check fails.
                    eof = consumed == size and monotonic() < deadline and os.read(fd,1) == b""
                    after = os.fstat(fd)
                    if monotonic() >= deadline:
                        return "Не успел прочитать файл."
                    if (not eof or not _ordinary(after) or not os.path.samestat(before,after) or
                            not (size == before.st_size == after.st_size) or
                            before.st_mtime_ns != after.st_mtime_ns or before.st_ctime_ns != after.st_ctime_ns):
                        video_note = "Видеосенсор: полный неизменный источник не получен."
                    else:
                        video_source = b"".join(chunks)
    except FileNotFoundError:
        return "Не нашёл такого файла."
    except (ValueError, OSError, OverflowError):
        return "Доступен только обычный файл из папки «входящие»."
    if monotonic() >= deadline:
        return "Не успел прочитать файл."
    if video_source is not None:
        from debilgi.play.media import decode_video
        if is_still:
            from debilgi.play.still import decode_still
            evidence=await asyncio.to_thread(decode_still,video_source,deadline=deadline,limits=limits,
                                             expected_sha256=expected_video_sha)
        elif (not video_only and video_start==0 and video_container(video_source)=="gif" and
              getattr(session,"visual_research_mode","default")=="continuing_overview" and
              getattr(session,"continuing_overview_gif_cursor",False) is True):
            from debilgi.play.gif_cursor import GifCursor
            cursor_holder[0]=GifCursor(video_source,limits,deadline,
                                       allow_outer_residual=getattr(session,"continuing_overview_gif_stream_boundary",False) is True)
            evidence=await _cursor_read(cursor_holder[0],deadline=deadline,limits=limits,
                                       start_index=video_start,expected_sha256=expected_video_sha)
        else:
            evidence = await asyncio.to_thread(decode_video, video_source, deadline=deadline,limits=limits,
                                               start_index=video_start,expected_sha256=expected_video_sha)
        if monotonic() >= deadline:
            if hasattr(session, "last_video") and not evidence.frames:
                session.last_video = evidence
            return "Не успел прочитать файл."
        if hasattr(session, "last_video"):
            session.last_video = evidence
        if evidence.frames:
            # Pass actual decoded raw observations to the initialized existing
            # cognitive owner, if present. No externally selected feature or
            # graph proposition; a direct non-running file inspector remains
            # sensor-only. Native intake itself is bounded by this deadline.
            receiver=getattr(session,"observe_video",None)
            admission=receiver(evidence,deadline=deadline) if callable(receiver) else None
            if monotonic()>=deadline:
                return "Не успел прочитать файл."
            # This is a sensor receipt, not a generated interpretation. No
            # selected object, reduced palette, motion or semantic goal.
            first_stream_end=(evidence.end_reached and evidence.gif_sequence is not None and
                              evidence.gif_sequence.source_boundary is not None)
            sample = ("проверенный первый GIF-поток" if first_stream_end else
                      "все доступные кадры" if evidence.complete else
                      f"ограниченное окно с кадра {evidence.start_index}" if evidence.start_index else "ограниченный префикс")
            result=(f"Видеосенсор: {len(evidence.frames)} кадр(ов), {evidence.width}×{evidence.height}, "
                    f"RGB24, {sample}. Декодирование не означает понимание содержания.")
            if evidence.gif_sequence is not None:
                boundary=evidence.gif_sequence.source_boundary
                if boundary is not None:
                    result+=f" GIF: {evidence.gif_sequence.frame_count} описанных кадров первого потока; {boundary.residual_size} байт вне потока не интерпретированы."
                else:
                    result+=f" GIF: {evidence.gif_sequence.frame_count} описанных кадров, один проход без повторов."
            if is_still:
                result=(f"Сенсор: одно изображение {evidence.width}×{evidence.height}, RGB24, без вымышленного времени. "
                        "Декодирование не означает понимание содержания.")
            if admission is not None:
                result+=f" Память наблюдений: {len(admission.resident)} доступных кадров, {len(admission.references)} ссылок; {admission.status}."
            # Explicit offline experiment selector, not learned strategy.
            # Default preserves the established video agenda and adds the new
            # structural instrument for still input. Both share the original
            # sensor deadline; neither runs for explicit external video_window.
            if not video_only and video_start==0 and admission is not None:
                study_deadline=deadline-0.05
                mode=getattr(session,"visual_research_mode","default")
                if mode not in VISUAL_RESEARCH_MODES:
                    raise ValueError("Unknown offline visual research mode")
                if mode=="default":
                    mode="structure" if is_still else "scalar"
                if monotonic()<study_deadline:
                    if mode=="structure":
                        observe=getattr(session,"observe_structure",None)
                        structure=observe(deadline=study_deadline) if callable(observe) else None
                        if structure is not None:
                            result+=f" Гипотезы структуры: {len(structure.patterns)} областей; {structure.status}."
                    elif mode=="motion":
                        if is_still:
                            result+=" Пространственно-временной эксперимент: нужны реальные последовательные кадры."
                        else:
                            begin=getattr(session,"begin_motion_research",None)
                            finish=getattr(session,"finish_motion_research",None)
                            if callable(begin) and callable(finish):
                                motion=begin(evidence,limits,deadline=study_deadline)
                                if motion is not None and motion.request is not None:
                                    request=motion.request
                                    from dataclasses import replace
                                    bounded=replace(limits,max_frames=request.maximum_frames)
                                    extra=await asyncio.to_thread(decode_video,video_source,deadline=study_deadline,limits=bounded,
                                                start_index=request.start_index,expected_sha256=request.source_sha256)
                                    motion=finish(motion,extra)
                                if motion is not None:
                                    result+=f" Гипотезы относительного сдвига полотна: {motion.status}."
                    elif mode=="square":
                        if is_still:
                            result+=" Эксперимент квадратных областей: нужны реальные последовательные кадры."
                        else:
                            begin=getattr(session,"begin_square_research",None)
                            finish=getattr(session,"finish_square_research",None)
                            if callable(begin) and callable(finish):
                                square=begin(evidence,limits,deadline=study_deadline)
                                if square is not None and square.request is not None:
                                    request=square.request
                                    from dataclasses import replace
                                    bounded=replace(limits,max_frames=request.maximum_frames)
                                    extra=await asyncio.to_thread(decode_video,video_source,deadline=study_deadline,limits=bounded,
                                                start_index=request.start_index,expected_sha256=request.source_sha256)
                                    square=finish(square,extra)
                                if square is not None:
                                    result+=f" Гипотезы квадратных областей: {square.status}."
                    elif mode=="continuing_overview":
                        if is_still:
                            result+=" Эксперимент продолжения: нужны реальные последовательные кадры."
                        else:
                            begin=getattr(session,"begin_continuing_overview_research",None)
                            finish=getattr(session,"finish_continuing_overview_research",None)
                            if callable(begin) and callable(finish):
                                overview=begin(evidence,limits,deadline=study_deadline)
                                while overview is not None and overview.request is not None:
                                    request=overview.request
                                    from dataclasses import replace
                                    bounded=replace(limits,max_frames=request.maximum_frames)
                                    if cursor_holder[0] is not None:
                                        extra=await _cursor_read(cursor_holder[0],deadline=study_deadline,limits=bounded,
                                                    start_index=request.start_index,expected_sha256=request.source_sha256)
                                    else:
                                        extra=await asyncio.to_thread(decode_video,video_source,deadline=study_deadline,limits=bounded,
                                                    start_index=request.start_index,expected_sha256=request.source_sha256)
                                    overview=finish(overview,extra)
                                    # Current raw response lives in the native memory; do
                                    # not retain a prior extension while decoding another.
                                    extra=None
                                if overview is not None:
                                    result+=f" Продолжение наблюдения: {len(overview.references)} кадров, {overview.status}."
                    elif mode=="adaptive_overview":
                        if is_still:
                            result+=" Эксперимент обзора: нужны реальные последовательные кадры."
                        else:
                            begin=getattr(session,"begin_adaptive_overview_research",None)
                            overview=begin(evidence,limits,deadline=study_deadline) if callable(begin) else None
                            if overview is not None:
                                result+=f" Пространственный обзор: {overview.status}."
                    elif mode=="boundary_choice":
                        if is_still:
                            result+=" Эксперимент выбора границ: нужны реальные последовательные кадры."
                        else:
                            begin=getattr(session,"begin_boundary_choice_research",None)
                            finish=getattr(session,"finish_boundary_choice_research",None)
                            if callable(begin) and callable(finish):
                                boundary=begin(evidence,limits,deadline=study_deadline)
                                if boundary is not None and boundary.request is not None:
                                    request=boundary.request
                                    from dataclasses import replace
                                    bounded=replace(limits,max_frames=request.maximum_frames)
                                    extra=await asyncio.to_thread(decode_video,video_source,deadline=study_deadline,limits=bounded,
                                                start_index=request.start_index,expected_sha256=request.source_sha256)
                                    boundary=finish(boundary,extra)
                                if boundary is not None:
                                    result+=f" Гипотезы методов выбора границ: {boundary.status}."
                    elif mode=="color_square":
                        if is_still:
                            result+=" Эксперимент цветовых координат: нужны реальные последовательные кадры."
                        else:
                            begin=getattr(session,"begin_color_square_research",None)
                            if callable(begin):
                                color=begin(evidence,limits,deadline=study_deadline)
                                if color is not None:
                                    result+=f" Цветовые структуры квадратных областей: {color.status}."
                    elif mode=="stable_fill":
                        if is_still:
                            result+=" Эксперимент сравнения границ: нужны реальные последовательные кадры."
                        else:
                            begin=getattr(session,"begin_stable_fill_research",None)
                            finish=getattr(session,"finish_stable_fill_research",None)
                            if callable(begin) and callable(finish):
                                stable=begin(evidence,limits,deadline=study_deadline)
                                if stable is not None and stable.request is not None:
                                    request=stable.request
                                    from dataclasses import replace
                                    bounded=replace(limits,max_frames=request.maximum_frames)
                                    extra=await asyncio.to_thread(decode_video,video_source,deadline=study_deadline,limits=bounded,
                                                start_index=request.start_index,expected_sha256=request.source_sha256)
                                    stable=finish(stable,extra)
                                if stable is not None:
                                    result+=f" Гипотезы устойчивых границ: {stable.status}."
                    elif mode=="fill_square":
                        if is_still:
                            result+=" Эксперимент заполнения области: нужны реальные последовательные кадры."
                        else:
                            begin=getattr(session,"begin_fill_square_research",None)
                            if callable(begin):
                                fill=begin(evidence,limits,deadline=study_deadline)
                                if fill is not None:
                                    result+=f" Гипотезы заполнения областей: {fill.status}."
                    elif mode in {"moving_square", "forward_square"}:
                        if is_still:
                            result+=" Эксперимент движущихся квадратов: нужны реальные последовательные кадры."
                        else:
                            begin=getattr(session,"begin_moving_square_research",None)
                            finish=getattr(session,"finish_moving_square_research",None)
                            if callable(begin) and callable(finish):
                                moving=begin(evidence,limits,deadline=study_deadline,forward_only=True) if mode=="forward_square" else begin(evidence,limits,deadline=study_deadline)
                                if moving is not None and moving.request is not None:
                                    request=moving.request
                                    from dataclasses import replace
                                    bounded=replace(limits,max_frames=request.maximum_frames)
                                    extra=await asyncio.to_thread(decode_video,video_source,deadline=study_deadline,limits=bounded,
                                                start_index=request.start_index,expected_sha256=request.source_sha256)
                                    moving=finish(moving,extra)
                                if moving is not None:
                                    result+=f" Гипотезы движущихся квадратов: {moving.status}."
                    elif is_still:
                        result+=" Исследовательская повестка: временной эксперимент не поддерживает одиночное изображение."
                    else:
                        # The previous scalar agenda and its prospective
                        # custody are unchanged. Fulfill only the actual
                        # committed native sensor-extension request.
                        begin=getattr(session,"begin_video_research",None)
                        finish=getattr(session,"finish_video_research",None)
                        if callable(begin) and callable(finish):
                            study=begin(evidence,limits,deadline=study_deadline)
                            if study is not None and study.request is not None:
                                request=study.request
                                extra=await asyncio.to_thread(decode_video,video_source,deadline=study_deadline,limits=limits,
                                                start_index=request.start_index,expected_sha256=request.source_sha256)
                                study=finish(study,extra)
                            if study is not None:
                                result+=f" Исследовательская повестка: {study.status}."
            return result
        video_note = f"Видеосенсор: {evidence.status}; {evidence.reason}."
    if video_note is not None:
        return video_note + " " + _observations(size, data)
    if video_only:
        return "Видеосенсор: неподдерживаемый контейнер. " + _observations(size,data)
    if size == len(data) and size:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeError:
            text = ""
        if (
            text.strip()
            and len(text) <= _MAX_TEXT
            and all(c.isprintable() or c.isspace() for c in text)
            and reading_budget.allowance(reading_budget.with_gaps(text)[0]) > 0
        ):
            # Data, never a second console command. An incomplete file is never asserted.
            try:
                async with asyncio.timeout(max(0, deadline - monotonic())):
                    return await session.say(text.strip(), reply=False)
            except TimeoutError:
                return "Не успел прочитать файл."
    return _observations(size, data)
