"""A cheap admission estimate and a cooperative clock for one incoming message.

The observer and reply run in different tasks, often with different Event
instances. Share a deadline by event id, never the individual parser's state.
"""

from __future__ import annotations

import re
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic

from debilgi.language import heard_forms, thinking

# Leave a second of the five-second gateway window for scheduling and delivery.
WINDOW = 4.0
_PARTS = re.compile(r"[^\W\d_]+|\d+|[^\s]")
_MENTION = re.compile(r"<@!?\d{1,20}>")


_RUN_LIMIT = 48
_RUN = re.compile(r"\S+")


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
        if len(body) < _RUN_LIMIT:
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
    longest = max(map(len, text.split()), default=0)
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
    pressure = max(excess / 24, (longest - 24) / 24, (repeats - 64) / 128)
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
    board: object | None = None

    @classmethod
    def start(cls, text):
        now = monotonic()
        duration = min(allowance(text), thinking.seconds())
        from debilgi.config import (thought_board_enabled, thought_board_address_enabled,
                                    thought_board_rebuild_enabled, thought_board_role_enabled,
                                    thought_board_alternatives_enabled)

        board = None
        if thought_board_enabled():
            from debilgi.language.thought_board import ThoughtBoard

            board = ThoughtBoard(text, addressing=thought_board_address_enabled(),
                                 rebuilding=thought_board_rebuild_enabled(),
                                 reviewing=thought_board_role_enabled(),
                                 exploring=thought_board_alternatives_enabled())
        return cls(now + duration, duration <= 0, duration == WINDOW, board)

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


def current_board():
    budget = _ACTIVE.get()
    return budget.board if budget is not None else None


def check():
    budget = _ACTIVE.get()
    if budget is not None and budget.exhausted():
        raise Unread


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
