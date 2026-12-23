"""Where the words of a language end, when it does not write it: «老师读书».

Nobody gives a list of its words.  They are found from the lesson itself, by two things that hold
for any language: a word comes back, and it comes and goes with one of the things told.  The first
guess is by what is told (every thing told is said by some piece of the line, the one that is met
in the same lines); then the whole lesson is cut again and again, each line by what the others hold
(Gibbs sampling of a Dirichlet process, as in Goldwater et al., 2009, with a word tied to the thing
it says), and several such tries vote.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import pairwise

LONGEST = 12  # signs in a word
TRIES, ROUNDS = 10, 30
_HOT, _COLD, _LAST = 1.0, 0.15, 4  # how freely a try wanders at first and later; rounds of none
_ENDS = 0.5  # how likely a new word is to end at each sign
_NEW = 1.0  # how much a new word is expected
_NOTHING = 0.1  # how often a word says none of the things told
_UNSAID = 0.05  # how likely a thing told is to be said by no piece
_TOLD_MOST = 7  # things told in one line, that are looked at


class Pieces:
    """The words of a language as pieces of its lines, with how often each was met."""

    def __init__(self, words: Counter | None = None, *, whole: bool = False) -> None:
        self.words: Counter = Counter(words)
        self.signs = len({c for word in self.words for c in word}) or 1
        self.total = sum(self.words.values())
        self.whole = whole  # only what is known words from end to end is cut

    @classmethod
    def learn(cls, lines: Sequence[str], told: Sequence[Sequence[str]]) -> Pieces:
        """``lines``: runs of signs with nothing between the words; ``told``: what each says."""
        told = [list(dict.fromkeys(things))[:_TOLD_MOST] for things in told]
        first = _by_what_is_told(lines, told)
        ends = [Counter() for _ in lines]
        for seed in range(TRIES):
            for line, cut in zip(ends, _one_try(lines, told, first, seed), strict=True):
                line.update(_ends(cut))
        cuts = []
        for line, met in zip(lines, ends, strict=True):
            at = [0, *(i for i in range(1, len(line)) if 2 * met[i] > TRIES), len(line)]
            cuts.append([line[a:b] for a, b in pairwise(at)])
        return cls(Counter(word for cut in _said_by_one(cuts, told) for word in cut))

    def cut(self, run: str) -> list[str]:
        """The likeliest words of a run of signs."""
        if run in self.words:
            return [run]
        best: list = [(0.0, [])] + [(-math.inf, [])] * len(run)
        for end in range(1, len(run) + 1):
            for start in range(max(0, end - LONGEST), end):
                word = run[start:end]
                met = self.words[word]
                if not met and self.whole:
                    continue
                likely = (met + _NEW * _new(word, self.signs)) / (self.total + _NEW)
                score = best[start][0] + math.log(likely)
                if score > best[end][0]:
                    best[end] = (score, [*best[start][1], word])
        return best[-1][1] or [run]


def _said_by_one(cuts: list[list[str]], told) -> list[list[str]]:
    """One thing is said by one word: where «了感应» and «感应» say the same, the longer is the
    shorter with another word beside it, if that other word is met by itself too.  What was found
    to stand beside words so («了») is taken off the others it stands at («了分子»)."""
    beside: set[tuple[str, int]] = set()  # (what stands beside, on which side)
    while True:
        lines, things = defaultdict(set), defaultdict(set)
        for i, (cut, said) in enumerate(zip(cuts, told, strict=True)):
            for word in cut:
                lines[word].add(i)
            for thing in said:
                things[thing].add(i)

        says = {word: _likest(at, things) for word, at in lines.items()}
        parted = {}
        for word in lines:
            for at in range(1, len(word)):
                pair = word[:at], word[at:]
                if (thing := says[word]) is None or not any(p in lines for p in pair):
                    continue
                same = [says.get(p) == thing for p in pair]
                if all(p in lines for p in pair) and same.count(True) == 1:
                    parted[word] = pair
                    beside.add((pair[same.index(False)], same.index(False)))
                elif not any(same) and any((p, side) in beside and pair[1 - side] not in lines
                                           for side, p in enumerate(pair)):
                    parted.setdefault(word, pair)
        if not parted:
            return cuts
        cuts = [[p for word in cut for p in parted.get(word, (word,))] for cut in cuts]


def _likest(at: set[int], things: dict[str, set[int]]) -> str | None:
    """What a word met in these lines says: the thing told in most of them and least elsewhere."""
    shares = [(len(at & told) / len(at | told), thing) for thing, told in things.items()
              if 2 * len(at & told) > len(at)]
    return max(shares)[1] if shares else None


def _new(word: str, signs: int) -> float:
    return _ENDS * (1 - _ENDS) ** (len(word) - 1) / signs ** len(word)


def _ends(words: Sequence[str]) -> list[int]:
    out, at = [], 0
    for word in words[:-1]:
        at += len(word)
        out.append(at)
    return out


def _by_what_is_told(lines, told) -> list[list[str]]:
    met, of = defaultdict(set), defaultdict(set)
    for i, (line, things) in enumerate(zip(lines, told, strict=True)):
        for a in range(len(line)):
            for b in range(a + 1, min(len(line), a + LONGEST) + 1):
                met[line[a:b]].add(i)
        for thing in things:
            of[thing].add(i)

    def together(word: str, thing: str) -> float:
        a, b = met[word], of[thing]
        return max(2 * len(a & b) / (len(a) + len(b) + 0.5), 1e-9)

    out = []
    for line, things in zip(lines, told, strict=True):
        # up to each sign: which of the things are said → (how likely, by which pieces)
        best: list[dict[int, tuple[float, tuple[str, ...]]]] = [{} for _ in range(len(line) + 1)]
        best[0][0] = (0.0, ())
        for end in range(1, len(line) + 1):
            for start in range(max(0, end - LONGEST), end):
                word = line[start:end]
                says = [(0, math.log(_NOTHING))] + [
                    (1 << n, math.log(together(word, thing))) for n, thing in enumerate(things)]
                for said, (score, words) in best[start].items():
                    for one, likely in says:
                        if said & one:
                            continue
                        if (said | one) not in best[end] or (
                                best[end][said | one][0] < score + likely):
                            best[end][said | one] = (score + likely, (*words, word))
        out.append(list(max(
            (score + (len(things) - said.bit_count()) * math.log(_UNSAID), words)
            for said, (score, words) in best[-1].items())[1]))
    return out


def _one_try(lines, told, first, seed: int) -> list[list[str]]:
    chance = random.Random(seed)
    signs = len({c for line in lines for c in line})
    said: dict = defaultdict(Counter)  # what is told (or nothing) → its words
    total: Counter = Counter()
    cuts = [[(word, None) for word in words] for words in first]
    for words in first:
        said[None].update(words)
        total[None] += len(words)

    def ways(word: str, things) -> list[tuple[float, str | None]]:
        new = _NEW * _new(word, signs)
        return [((1 - _NOTHING) / len(things) * (said[t][word] + new) / (total[t] + _NEW), t)
                for t in things] + [(_NOTHING * (said[None][word] + new) / (total[None] + _NEW),
                                     None)]

    def draw(shares):
        return chance.choices([what for _, what in shares], [share for share, _ in shares])[0]

    for turn in range(ROUNDS):
        last = turn >= ROUNDS - _LAST
        sharp = 1.0 if last else 1 / max(_COLD, _HOT * (1 - turn / (ROUNDS - _LAST)))
        order = list(range(len(lines)))
        chance.shuffle(order)
        for i in order:
            line, things = lines[i], told[i]
            for word, thing in cuts[i]:
                said[thing][word] -= 1
                total[thing] -= 1
            score, back = [0.0], [[]]
            for end in range(1, len(line) + 1):
                come = [(score[start] + sharp * math.log(sum(
                    share for share, _ in ways(line[start:end], things))), start)
                    for start in range(max(0, end - LONGEST), end)]
                top = max(come)[0]
                score.append(top if last else top + math.log(sum(
                    math.exp(s - top) for s, _ in come)))
                back.append(come)
            cut, end = [], len(line)
            while end:
                top = max(back[end])[0]
                start = max(back[end])[1] if last else draw(
                    [(math.exp(s - top), start) for s, start in back[end]])
                word = line[start:end]
                shares = ways(word, things)
                thing = max(shares, key=lambda way: way[0])[1] if last else draw(shares)
                cut.append((word, thing))
                said[thing][word] += 1
                total[thing] += 1
                end = start
            cuts[i] = cut[::-1]
    return [[word for word, _ in cut] for cut in cuts]
