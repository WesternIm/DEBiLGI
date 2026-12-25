"""The one who plays: watches, keeps in mind what went out of sight, shows a place, learns by it.

It is told no rules.  A place to show is named by how it stands to what was seen ("where the lost
thing went out", "with the one that was beside it then", "the one that looked strange", "the
leftmost"); none of these is known to be the right one, and which of them brings a plus is learned
in :class:`~debilgi.play.habits.Habits` from the bot's own tries.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from debilgi.play.habits import Habits
from debilgi.play.sight import Motion, Seen, Sight, Story

SAME = 0.04  # places nearer than this, in shares of the window, are one place
CHANGES = 0.01  # how often a world is taken to change its ways
WHAT_IF = 0.5  # what a try only thought of weighs beside one made
ODD = 12.0  # bits by which a look must leave its own to be remembered as odd


@dataclass(frozen=True, slots=True)
class Choice:
    x: float
    y: float
    deed: str  # how the place was named
    follow: float  # how sure it is that it followed the thing rightly
    sure: float  # how sure it is of a plus, all told


@dataclass(frozen=True, slots=True)
class Lesson:
    """What the outcome told: ``right``, ``wrong``, ``lost`` (the thing came back elsewhere: I did
    not keep track) or ``gone`` (it came back nowhere: it was taken away)."""

    kind: str
    bits: float  # how unexpected that was


@dataclass(slots=True)
class Player:
    motion: Motion = field(default_factory=Motion)
    habits: Habits = field(default_factory=Habits)
    back: list[float] = field(default_factory=lambda: [1.0, 1.0])  # hidden things: came back, not
    goal: list[float] = field(default_factory=lambda: [1.0, 1.0])  # a plus is for finding it, not
    record: dict[int, list[float]] = field(default_factory=dict)  # followed rightly, wrongly
    doubts: dict[str, float] = field(default_factory=dict)  # that a proven way holds no more
    learning: bool = True
    sight: Sight = field(init=False)
    choice: Choice | None = field(init=False, default=None)
    _before: tuple = field(init=False, default=({}, "", ""))

    def __post_init__(self) -> None:
        self.sight = Sight(self.motion)

    def begin(self) -> None:
        self.motion.learning = self.learning
        self.sight.start()
        self.choice = None

    def watch(self, frame: Iterable[Seen]) -> None:
        self.sight.watch(frame)

    # -- where things stand -----------------------------------------------------------------------
    @staticmethod
    def _places(story: Story) -> dict[str, tuple[float, float]]:
        seen = [t for t in story.things if not t.out]
        hidden = max((t for t in story.things if t.out), key=lambda t: t.out, default=None)
        places: dict[str, tuple[float, float]] = {}
        if hidden is not None and hidden.lost_at is not None:
            places["hidden:there"] = hidden.lost_at
            for word, name in zip(("beside", "second"), hidden.beside, strict=False):
                thing = story.named(name)
                if thing is not None and not thing.out:
                    places[f"hidden:{word}"] = thing.place
        if not seen:
            return places
        odd = max(seen, key=lambda t: t.strange)
        if odd.strange > ODD:
            places["odd"] = odd.place
        places["left"] = min(seen, key=lambda t: t.place[0]).place
        places["right"] = max(seen, key=lambda t: t.place[0]).place
        places["middle"] = min(seen, key=lambda t: math.hypot(
            t.place[0] - 0.5, t.place[1] - 0.5)).place
        places["last"] = max(seen, key=lambda t: t.moved_at).place
        places["most"] = max(seen, key=lambda t: t.travelled).place
        places["least"] = min(seen, key=lambda t: t.travelled).place
        return places

    def _beliefs(self) -> dict[str, list[list[float]]]:
        """For each way to name a place, the places it may mean, each with its share of belief."""
        found: dict[str, list[list[float]]] = {}
        for share, story in self.sight.weighed():
            for deed, (x, y) in self._places(story).items():
                spots = found.setdefault(deed, [])
                for spot in spots:
                    if math.hypot(spot[0] - x, spot[1] - y) < SAME:
                        spot[2] += share
                        break
                else:
                    spots.append([x, y, share])
        return found

    def _here(self, beliefs: dict) -> tuple[str, str]:
        """What there is to see: whether a thing is hidden or was odd, and how the things look."""
        sight = "+".join(k for k, mark in (("hidden", "hidden:there"), ("odd", "odd"))
                         if mark in beliefs) or "plain"
        story = self.sight.weighed()[0][1]
        looks = sorted({tuple(round(v * 4) for v in t.look) for t in story.things if not t.out})
        return sight, "/".join(",".join(map(str, look)) for look in looks)

    def choose(self, dice: random.Random | None = None) -> Choice:
        """The place to show; with ``dice`` it also tries what it is not sure of yet."""
        beliefs = self._beliefs()
        sight, kind = self._here(beliefs)
        best: tuple[float, Choice] | None = None
        for deed, spots in beliefs.items():
            x, y, share = max(spots, key=lambda s: s[2])
            hope = self.habits.hope(sight, kind, deed, dice) * share
            if best is None or hope > best[0]:
                sure = self.habits.hope(sight, kind, deed) * share
                if deed.startswith("hidden"):
                    sure *= self.back[0] / sum(self.back) * self.trust()
                best = (hope, Choice(x, y, deed, share, sure))
        self.choice = best[1] if best else Choice(0.5, 0.5, "", 0.0, 0.0)
        self._before = (beliefs, sight, kind)
        return self.choice

    def trust(self) -> float:
        """How far to believe its own following: by how often it was right after watching with as
        much surprise.  Half of what it knows comes from calmer and wilder scenes near this one."""
        level, right, wrong = self._level(), 3.0, 0.0
        for near, weight in ((level, 1.0), (level - 1, 0.5), (level + 1, 0.5)):
            pair = self.record.get(near, (0.0, 0.0))
            right, wrong = right + weight * pair[0], wrong + weight * pair[1]
        return right / (right + wrong)

    def _level(self) -> int:
        return round(2 * math.log2(1 + self.sight.strain))

    def learn(self, plus: bool, opened: Iterable[Iterable[Seen]] = ()) -> Lesson:
        """The outcome, and what is seen now that everything is open."""
        choice, (beliefs, sight, kind) = self.choice, self._before
        story = self.sight.weighed()[0][1]
        hidden = max((t for t in story.things if t.out), key=lambda t: t.out, default=None)
        opened = tuple(tuple(f) for f in opened)
        came_back, where = True, None
        if hidden is not None and opened:
            where = min((s for s in opened[-1]
                         if math.dist(s.look, hidden.look) < 3 * self.sight.look_spread),
                        key=lambda s: math.dist(s.look, hidden.look), default=None)
            came_back = where is not None
        chance = min(max(choice.sure, 0.01), 0.99)
        bits = -math.log2(chance if plus else 1 - chance)
        about = "right" if plus else "wrong"
        if not came_back:
            bits, about = -math.log2(self.back[1] / sum(self.back)), "gone"
        elif not plus and hidden is not None and choice.deed.startswith("hidden"):
            tried = self.habits.hope(sight, kind, choice.deed)
            about = "lost" if tried > choice.follow or tried > 0.8 else "wrong"
        if self.learning:
            if hidden is not None:
                self.back = [self.back[0] * 0.98 + came_back, self.back[1] * 0.98 + (not came_back)]
            if came_back:  # a thing taken away says nothing against the way it was followed
                self._lessons(plus, where, beliefs, sight, kind)
        return Lesson(about, bits)

    def _lessons(self, plus: bool, where: Seen | None, beliefs: dict, sight: str,
                 kind: str) -> None:
        """What the try says of the way it was made, and of the ways that were not tried.

        A plus here is a minus for whatever named another place; how much such a lesson, only
        thought of, weighs depends on how well the bot knows what the plus is for.  That it learns
        too: ``goal`` counts how often a plus came just when the shown place held the lost thing.
        """
        choice = self.choice
        blame = self._blame(plus, choice, sight, kind)
        found = where is not None and math.hypot(where.x - choice.x, where.y - choice.y) < SAME * 2
        thought = WHAT_IF if plus else 0.0
        if where is not None:
            agree, not_ = self.goal
            sure = max(0.0, 2 * agree / (agree + not_) - 1)
            thought = max(thought, sure)
            proven = self.habits.hope(sight, kind, choice.deed) > 0.9
            if proven and choice.deed.startswith("hidden"):
                # the way is a proven one, so what went wrong or right is the following itself
                pair = self.record.setdefault(self._level(), [0.0, 0.0])
                pair[:] = [pair[0] * 0.98 + found, pair[1] * 0.98 + (not found) * (1 - blame)]
            self.goal = [agree * 0.98 + (found == plus), not_ * 0.98 + (found != plus)]
        if not plus and blame > 0.5:  # what was learned in the world before tells less of this one
            self.habits.fade(sight, kind, blame / 2)
        for deed, spots in beliefs.items():
            here = there = 0.0
            for x, y, share in spots:
                if math.hypot(x - choice.x, y - choice.y) < SAME:
                    here += share
                elif where is not None and math.hypot(where.x - x, where.y - y) < SAME * 2:
                    there += share
            self.habits.learn(sight, kind, deed, plus, here * (1.0 if plus else blame))
            # had I shown the place this names, would it have come out?
            if not plus and where is not None:
                self.habits.learn(sight, kind, deed, True, there * thought * blame)
            self.habits.learn(sight, kind, deed, False, (1 - here - there) * thought
                              * (1.0 if plus else blame))

    def _blame(self, plus: bool, choice: Choice, sight: str, kind: str) -> float:
        """How likely it is that the way itself no longer holds, and not that the eye slipped.

        One miss of a proven way is likelier a slip, above all in a hasty scene; miss after miss
        where the eye was sure means that the world has changed.
        """
        if not choice.deed.startswith("hidden"):
            return 1.0
        eye = min(max(choice.follow * self.trust(), 0.02), 0.98)
        key = f"{sight} {choice.deed}"
        before = max(self.doubts.get(key, 0.0), CHANGES, 1 - self.habits.hope(
            sight, kind, choice.deed) - 0.05)
        holds, changed = (eye, 0.4) if plus else (1 - eye, 0.6)
        after = before * changed / (before * changed + (1 - before) * holds)
        self.doubts[key] = after
        return after

    # -- kept between lives -----------------------------------------------------------------------
    def save(self, path: Path) -> None:
        path.write_text(json.dumps({
            "motion": self.motion.to_dict(), "habits": self.habits.to_dict(), "back": self.back,
            "goal": self.goal, "record": {str(k): v for k, v in self.record.items()},
            "doubts": self.doubts}, ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> Player:
        kept = json.loads(path.read_text())
        return cls(Motion.from_dict(kept["motion"]), Habits.from_dict(kept["habits"]),
                   list(kept["back"]), list(kept["goal"]),
                   {int(k): list(v) for k, v in kept["record"].items()}, dict(kept["doubts"]))
