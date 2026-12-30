"""A cheap admission estimate and a cooperative clock for one incoming message.

The observer and reply run in different tasks, often with different Event
instances. Share a deadline by event id, never the individual parser's state.
"""

from __future__ import annotations

import re
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from time import monotonic

from debilgi.language import heard_forms, thinking

# Leave a second of the five-second gateway window for scheduling and delivery.
WINDOW = 4.0
_PARTS = re.compile(r"[^\W\d_]+|\d+|[^\s]")
_MENTION = re.compile(r"<@!?\d{1,20}>")


_RUN_LIMIT = 48
_SIGNS = 120  # so many signs in one message at most are read among words
_HARD = 0.7  # how much such a line takes off the time
_RUN = re.compile(r"\S+")


_LETTERS = re.compile(r"[^\W\d_]+")
_SIGN = re.compile(r"[-+*/^=<>≤≥√∫·×−\\(){}]")


def _reckons(run: str) -> bool:
    """A formula is long and has no spaces, yet it is no noise: short names, and signs between."""
    if "://" in run or not any(c.isdigit() for c in run):
        return False
    names = _LETTERS.findall(re.sub(r"\\[A-Za-z]+", " ", run))
    return max(map(len, names), default=0) <= 6 and 6 * len(_SIGN.findall(run)) >= len(run)


def lacks_a_part(text: str) -> bool:
    """A gap where a formula begins: what is left of it says something else."""
    return bool(re.search(r"(?:^|(?<=[^\W\d_])[:.]?\s+|(?<=[^\W\d_][:.])\s+)…\s+[-(√∫\d]", text))


def with_gaps(text: str) -> tuple[str, int]:
    """Keep sentence boundaries and a single gap for each opaque run.

    Discord can attach the first word directly to the addressing mention.
    If there is no surrounding language, leave the input to the noise guard.
    """
    if len(text) < _RUN_LIMIT:
        return text, 0
    gaps = 0

    def replace_run(match):
        nonlocal gaps
        run = match.group()
        mention = _MENTION.match(run)
        prefix = mention.group() if mention else ""
        body = run[len(prefix) :]
        if len(body) < _RUN_LIMIT or _reckons(body):
            return run
        gaps += 1
        ending = body[-1] if body[-1] in ".!?,;:" else ""
        return prefix + "…" + ending

    projected = _RUN.sub(replace_run, text)
    if not gaps or not any(c.isalpha() for c in projected):
        return text, 0
    return projected, gaps


def readable(payload) -> bool:
    """Apply the same admission check on history and replay as on first sight."""
    return allowance(str(payload.get("content") or "")) > 0


def allowance(text: str) -> float:
    """Estimate ambiguity without running spelling correction or segmentation.

    Unrecognised runs and isolated symbols compete for the same work allowance.
    Familiar words offset punctuation, but cannot hide a single oversized run.
    """
    text = _MENTION.sub(" ", text, count=1)
    if not text.strip():
        return WINDOW
    parts = _PARTS.findall(text)
    longest = max((len(run) for run in text.split() if not _reckons(run)), default=0)
    if longest >= _RUN_LIMIT:
        return 0.0
    if len(parts) < 12 and longest <= 24:
        return WINDOW
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    words = [p for p in parts if p.isalpha()]
    known = {w for w in set(words) if DEFAULT_MORPHOLOGY.knows(w)}
    if len(known) < len(set(words)):
        from debilgi.language import tongues

        if tongues.enabled():
            known.update(
                w
                for w in words
                if any(w.casefold() in vocabulary for vocabulary in tongues._met().values())
            )
    familiar = sum(w in known for w in words)
    # Unknown words still have more structure than punctuation or control bytes.
    noise = len(parts) - len(words) + (len(words) - familiar) / 2
    excess = max(0, noise - familiar)
    # Dense, unbroken strings are particularly expensive to segment.
    # Repetition of even a familiar form creates many interchangeable roles.
    repeats = max(Counter(parts).values(), default=0)
    signs = excess / 24
    if familiar >= 4 and noise <= _SIGNS:
        # («73,04 ± 1,04 (км/с)/Мпк» amid words: a line of measures is no noise, only a hard one)
        signs = min(signs, _HARD)
    pressure = max(signs, (longest - 24) / 24, (repeats - 64) / 128)
    return WINDOW * max(0, 1 - pressure**2)


@heard_forms.one_edition()
def warm_lessons():
    """Pay the one-off cost of shared lessons before serving any turns."""
    from debilgi import config

    if config.thought_shares_enabled():
        from debilgi.reckoning import shares

        shares.lesson()
    if config.thought_tongues_enabled():
        from debilgi.language import tongues

        tongues.lessons()
    if config.thought_scene_enabled():
        from debilgi.language import aftermath

        aftermath.lesson()


class Unread(Exception):
    """Abandon a partial parse without teaching it or retrying it."""


@dataclass
class Budget:
    until: float
    rejected: bool = False
    allow_shared_lessons: bool = False
    too_long: set = field(default_factory=set)  # the lines a careful reading ran out of time on
    words: dict = field(default_factory=dict)  # what each word met in the message may be

    @classmethod
    def start(cls, text):
        now = monotonic()
        duration = min(allowance(text), thinking.seconds())
        return cls(now + duration, duration <= 0, duration == WINDOW)

    def exhausted(self):
        if monotonic() >= self.until:
            self.rejected = True
        return self.rejected


_ACTIVE: ContextVar[Budget | None] = ContextVar("reading_budget", default=None)


@contextmanager
def reading(budget):
    token = _ACTIVE.set(budget)
    try:
        with heard_forms.one_edition():
            yield
    finally:
        _ACTIVE.reset(token)


def running() -> Budget | None:
    return _ACTIVE.get()


@contextmanager
def half_of_it():
    """Half of the time that is left, for what can be done in a shorter way after it."""
    whole = _ACTIVE.get()
    now = monotonic()
    token = _ACTIVE.set(replace(whole, until=now + (whole.until - now) / 2))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def check():
    budget = _ACTIVE.get()
    if budget is not None and budget.exhausted():
        raise Unread


def words() -> dict | None:
    """What was worked out of single words for the message read now."""
    budget = _ACTIVE.get()
    return None if budget is None else budget.words


def _same(text: str) -> str:
    """A line, however it is written: large or small, with the full stop or without."""
    return text.casefold().strip(" .!?…")


@contextmanager
def if_there_is_time(text: str):
    """For what is good to try and can be left out: a quarter of the time that is left at most,
    and no more of it for a line already known to be too long."""
    whole = _ACTIVE.get()
    if whole is None:
        yield
        return
    if _same(text) in whole.too_long:
        token = _ACTIVE.set(replace(whole, until=monotonic()))
    else:
        now = monotonic()
        token = _ACTIVE.set(replace(whole, until=now + (whole.until - now) / 4))
    try:
        yield
    except Unread:
        whole.too_long.add(_same(text))
    finally:
        _ACTIVE.reset(token)
    check()


@contextmanager
def shared_lesson():
    """A fixed lesson reads no user text. Never extend a shortened deadline."""
    budget = _ACTIVE.get()
    if budget is None or not budget.allow_shared_lessons:
        yield
        return
    check()
    start = monotonic()
    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
        budget.until += monotonic() - start
