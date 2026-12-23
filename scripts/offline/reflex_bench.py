"""How quick the bot gets by its own tries. ``python scripts/offline/reflex_bench.py [LIVES]``.

It learns in one setting and is tried in others; the eight measures are those of the plan, written
before the code.  Every life starts from nothing.
"""

from __future__ import annotations

import random
import sys
from concurrent.futures import ProcessPoolExecutor

from debilgi.games.range import Range
from debilgi.play.reflex import Lead, Reflex

RED, GREEN, BLUE, YELLOW = (0.9, 0.1, 0.1), (0.1, 0.9, 0.2), (0.1, 0.2, 0.9), (0.9, 0.9, 0.1)
FLY = {"kind": "fly", "speed": 8.0}


def play(mind: Reflex, trials: int, seed: int, **setting) -> dict:
    """What came of so many trials: hits of good ones, bad ones left alone, presses at nothing,
    moments to a hit, and how sure each press was against whether it hit."""
    game, dice = Range(seed=seed, **setting), random.Random(seed)
    mind.begin()
    out = {"good": 0, "hit": 0, "bad": 0, "left": 0, "times": [], "sure": [], "tens": []}
    waiting = []
    while len(game.log) < trials:
        order = mind.moment(*(frame := game.moment()), dice)
        for felt in frame[1]:
            if felt.landed:
                out["sure"].append((waiting.pop(0), bool(felt.good)))
        if order is not None:
            waiting.append(mind.orders[-1].sure)
            game.press(*order)
    for good, right, moments in game.log:
        kind = ("good", "hit") if good else ("bad", "left")
        out[kind[0]] += 1
        out[kind[1]] += right
        if good and moments is not None:
            out["times"].append(moments)
    out["false"], out["tens"] = game.false, [
        sum(right for _, right, _ in game.log[i:i + 10]) for i in range(0, trials, 10)]
    return out


def share(part: float, whole: float) -> float | None:
    return round(100 * part / whole, 1) if whole else None


def told(many: list[dict]) -> dict:
    def total(name):
        return sum(m[name] for m in many)
    times = [t for m in many for t in m["times"]]
    trials = total("good") + total("bad")
    return {"попал": share(total("hit"), total("good")),
            "не тронул плохое": share(total("left"), total("bad")),
            "мимо на 100": share(total("false"), trials),
            "мигов до нажатия": round(sum(times) / len(times), 1) if times else None}


def tens(many: list[dict]) -> list[float]:
    return [round(sum(m["tens"][i] for m in many) / len(many), 1)
            for i in range(len(many[0]["tens"]))]


def grown(seed: int, trials: int = 100, **setting) -> tuple[Reflex, dict]:
    mind = Reflex()
    return mind, play(mind, trials, seed, **setting)


def life(seed: int) -> dict:
    """All measures in one life each."""
    got: dict[str, dict] = {}
    mind, got["1 свет, с нуля"] = grown(seed)
    got["1 свет, выучил"] = play(mind, 100, seed + 1000)
    colours = [RED, GREEN, BLUE, YELLOW]
    random.Random(seed).shuffle(colours)
    good, bad = tuple(colours[:2]), tuple(colours[2:])
    choice = {"good": good, "bad": bad, "stay": 14, "buttons": 4}
    mind, got["3 выбор, с нуля"] = grown(seed, 150, **choice)
    got["3 выбор, выучил"] = play(mind, 100, seed + 1000, **choice)
    got["6 цвета поменялись"] = play(mind, 200, seed + 2000, **{**choice, "good": bad, "bad": good})

    mind, got["4 летит, с нуля"] = grown(seed, 150, **FLY)
    got["4 летит, выучил"] = play(mind, 100, seed + 1000, **FLY)
    for name, change in {
            "окно 1920×1080": {"window": (1920, 1080)}, "окно 500×400": {"window": (500, 400)},
            "вдвое быстрее": {"speed": 16.0}, "по дуге": {"path": "arc"},
            "волной": {"path": "wave"}, "цель мельче": {"size": 40.0},
            "задержка 9": {"lag": 9}}.items():
        other = Reflex.load(_kept(mind, seed))
        got[f"5 {name}"] = play(other, 100, seed + 3000, **{**FLY, **change})
    for name, blind in {"4 тот же ум, целит туда, где вещь сейчас": _Still,
                        "4 ведёт, но про задержку не знает": _Prompt}.items():
        other = blind()
        play(other, 150, seed, **FLY)
        got[name] = play(other, 100, seed + 1000, **FLY)

    mind, _ = grown(seed, 100, stay=20)
    for stay in (12, 9, 8, 7, 6, 5, 4):
        got[f"7 горит {stay}"] = play(mind, 60, seed + 4000 + stay, stay=stay)
    return got


class _Still(Reflex):
    """Aims at where the thing is now."""

    def __init__(self) -> None:
        super().__init__()
        self.lead = _NoLead()


class _NoLead(Lead):
    def learn(self, path, ahead, size) -> None:
        pass


class _Prompt(Reflex):
    """Leads the thing, by one moment only: does not know that its press is late."""

    def __init__(self) -> None:
        super().__init__()
        self.body = _NoDelay()


def _no_delay():
    from debilgi.play.reflex import Body

    class NoDelay(Body):
        @property
        def delay(self) -> int:
            return 1

    return NoDelay


_NoDelay = _no_delay()


def _kept(mind: Reflex, seed: int):
    import tempfile
    from pathlib import Path

    path = Path(tempfile.gettempdir()) / f"reflex_{seed}.json"
    mind.save(path)
    return path


def main() -> None:
    lives = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    with ProcessPoolExecutor() as pool:
        many = list(pool.map(life, range(1, lives + 1)))
    for name in many[0]:
        here = [m[name] for m in many]
        print(f"{name:45}", told(here), tens(here) if name[0] in "1346" and "выучил" not in name
              or "задержка" in name else "")
    sure = [pair for m in many for name, one in m.items() if name[0] in "457"
            for pair in one["sure"]]
    print("8 уверенность → сколько попало")
    for low in range(0, 10):
        here = [hit for s, hit in sure if low / 10 <= s < (low + 1) / 10 or low == 9 and s == 1]
        if here:
            print(f"  {low * 10}–{low * 10 + 10}%: {share(sum(here), len(here))}% из {len(here)}")


if __name__ == "__main__":
    main()
