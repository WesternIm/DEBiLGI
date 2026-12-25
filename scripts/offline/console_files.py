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


async def inspect_file(session, name: str) -> str | None:
    from debilgi.language import reading_budget, thinking

    deadline = monotonic() + min(reading_budget.WINDOW, thinking.seconds())
    try:
        with _open(session.path.parent / "входящие", name) as (fd, size):
            data = os.read(fd, size if size <= _MAX_BYTES else _SAMPLE)
    except FileNotFoundError:
        return "Не нашёл такого файла."
    except (ValueError, OSError, OverflowError):
        return "Доступен только обычный файл из папки «входящие»."
    if monotonic() >= deadline:
        return "Не успел прочитать файл."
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
