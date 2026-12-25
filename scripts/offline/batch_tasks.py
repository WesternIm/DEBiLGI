"""Run independent offline conversations and score only against supplied references."""

from __future__ import annotations

import asyncio
import os
import re
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from scripts.offline.talks_bench import verdict


def workers() -> int:
    count = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return min(count, 61) if sys.platform == "win32" else count


def rows(path):
    with path.open(encoding="utf-8-sig") as source:
        for n, line in enumerate(source, 1):
            if not line.strip():
                continue
            question, _, expected = line.partition("\t")
            if not question.strip() or "\t" in expected:
                raise ValueError(f"Строка {n} должна содержать задачу и один необязательный эталон")
            yield n, question.strip(), expected.strip()


def normalized(text):
    text = " ".join(text.casefold().split()).rstrip(".!").replace("−", "-")
    return re.sub(r"(?<=\d),(?=\d)", ".", text)


def score(answer, expected, unread=False):
    silent = unread or verdict(answer, "-") == "right"
    if not expected:
        return "без эталона"
    if expected == "-" and silent:
        return "решено"
    if silent:
        return "промолчал"
    actual = normalized(answer)
    final = actual.rsplit("=", 1)[-1].strip()
    target = normalized(expected)
    # Match the final result, never an operand or a substring of another number.
    if target in (actual, final):
        return "решено"
    if re.fullmatch(r"[+-]?\d+(?:[./]\d+)?", target):
        number = re.fullmatch(r"([+-]?\d+(?:[./]\d+)?)(?:\s*[^\W\d_][^\d\s]*)?", final)
        if number and number[1] == target:
            return "решено"
    return "соврал"


async def _answer(question):
    from scripts.offline.seed_harness import OfflineChat

    with tempfile.TemporaryDirectory() as folder:
        async with OfflineChat(Path(folder) / "empty.sqlite3") as chat:
            start = perf_counter()
            answer = await chat.say(question, reply=False)
            return answer or "", chat.last_source == "unread", perf_counter() - start


def _run(row):
    n, question, expected = row
    start = perf_counter()
    try:
        answer, unread, elapsed = asyncio.run(_answer(question))
        status = score(answer, expected, unread)
    except Exception as exc:
        elapsed = perf_counter() - start
        status, answer = "ошибка", f"{type(exc).__name__}: {exc}"
    return n, question, answer, status, elapsed


def run(path, jobs=None):
    start = perf_counter()
    tasks = list(rows(path))
    counts = Counter()
    if tasks:
        with ProcessPoolExecutor(max_workers=min(jobs or workers(), len(tasks))) as pool:
            for n, question, answer, status, seconds in pool.map(_run, tasks):
                text = " ".join(answer.split()) or "—"
                print(f"{n}\t{question}\t{text}\t{status}\t{seconds:.3f} с", flush=True)
                counts[status] += 1
    totals = ", ".join(
        f"{label} {counts[label]}"
        for label in ("решено", "промолчал", "соврал", "без эталона", "ошибка")
    )
    print(f"Всего {len(tasks)}, {totals}, время {perf_counter() - start:.3f} с")
    return int(bool(counts["ошибка"]))
