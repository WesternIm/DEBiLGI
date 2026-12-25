"""Short talks with the whole bot, offline: what was told, what is asked, what must be answered.

    PYTHONPATH=src DEBILGI_THOUGHT=all python scripts/offline/talks_bench.py talks 0 4 > out.tsv

``talks`` or ``depth``: which file of ``talks/``. ``K N``: only every ``N``-th talk from the
``K``-th, to run a few at once. A line of the file is
«kind, told (the lines parted by «|»), asked, wanted», parted by tabs; «-» where the only right
answer is not to know. The first column of what is printed is the verdict; the totals go to stderr.
Two builds are compared by the difference of the two outputs, last column (seconds) aside.
"""

from __future__ import annotations

import asyncio
import importlib.util
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verdict(reply: str, wanted: str) -> str:
    low = reply.casefold()
    silent = not low or "не знаю" in low or low.endswith("?") or " если " in f" {low}"
    if wanted in {"-", "?"}:
        return "right" if silent else "WRONG"
    if silent:
        return "silent"
    if "написал «" in low or "сказал «" in low:
        return "quoted"
    if wanted in {"да", "нет"}:
        no = re.search(r"\b(не|нет)\b", low) is not None
        return "right" if no == (wanted == "нет") else "WRONG"
    return "right" if all(w in low for w in wanted.casefold().split()) else "WRONG"


async def main(name: str = "talks", k: str = "0", n: str = "1") -> None:
    spec = importlib.util.spec_from_file_location("offline_seed_harness", HERE / "seed_harness.py")
    harness = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = harness
    spec.loader.exec_module(harness)
    seen: Counter[str] = Counter()
    lines = (HERE / "talks" / f"{name}.tsv").read_text(encoding="utf-8").splitlines()
    for line in lines[int(k)::int(n)]:
        kind, told, asked, wanted = line.split("\t")
        since = time.monotonic()
        with tempfile.TemporaryDirectory() as folder:
            async with harness.OfflineChat(Path(folder) / "empty.sqlite3") as chat:
                for one in filter(None, map(str.strip, told.split("|"))):
                    await chat.say(one, reply=False)
                reply = (await chat.say(asked, reply=False) or "").replace("\n", " ")
        seen[how := verdict(reply, wanted)] += 1
        print(how, kind, told, asked, reply, wanted, f"{time.monotonic() - since:.1f}",
              sep="\t", flush=True)
    print(dict(seen), file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
