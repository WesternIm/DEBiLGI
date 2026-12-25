"""A language is a concept the agent makes itself, not a label of the alphabet.

What was heard is taken conversation by conversation: people mostly keep to one language in one
talk. Conversations that share words and letter patterns (with weight on what is particular to
few of them, so names shared by every language count for little) are gathered into nameless
languages, ``LANG_1``, ``LANG_2``… A language's name, if ever, comes later and from people.

Which language a line or a word is in is a guess with its grounds and its strength: the words of
it the agent has met in each language, and the letter patterns of each. A word met in two
languages («a»: English and Portuguese) keeps both guesses until its neighbours choose; a word
never met and with no clear letter pattern is in an unknown language, which is a state of its own,
and the agent asks rather than guesses. The alphabet is one of the patterns, nothing more.

Which way of reading (a dictionary of forms) a language is read with is also found, not given:
the one that knows most of its words. A language no dictionary knows is heard, not read into
roles. No neural model: counts, cosines and a stop rule. Offline for now (the bilingual bench).
"""

from __future__ import annotations

import heapq
import math
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import pairwise

from debilgi.language.same_marks import ON_LETTERS, SIGNS, bare

_WORD = re.compile(rf"(?:[^\W\d_][{ON_LETTERS}]*)+|[{SIGNS}][{SIGNS}{ON_LETTERS}]*", re.U)
# two groups are one language when talks across them are at least this share as alike as talks
# within the looser one (checked at 0.4 and 0.5: the same languages either way)
_ACROSS_LEAST = 0.4
_UNPARTED = 5  # signs
# how much further apart two groups are, in how letters stand by each other in their words, than the
# same words dealt out at random. On real talks: two languages from 0.1, two close ones («es» and
# «pt») 0.05, two halves of one heap below 0.03. At this bound no topic was called a language
# for sure and no foreign line fell into a language that was sure of itself (lines of 7 languages)
_OTHER_LANGUAGE = 0.055
_OTHER_WAY = 0.045  # the same between two close ways of speaking
_DEALS = 24
_BEYOND = 3.0  # and by so many spreads of those deals: of few words any two heaps look different
_SAME_LETTERS = 0.9  # so many of the letters of the smaller group the larger one has to have
# talks less alike than this share nothing at all
_NOTHING_ALIKE = 0.01
# a language is told apart into two parts only where each part holds at least this share of
# its talks (fewer talks are a topic, not a way of speaking) and each part has its own habits:
# words in at least ``_HABIT`` of its talks and in at most ``_RARELY`` of the other part's
_PART_LEAST = 0.1
_HABIT = 0.5
_RARELY = 0.1
# a parting counts only where its habits are more than those of every one of this many random
# partings of the same members into sides of the same sizes (one chance in twenty)
_CHANCE_TRIES = 19
# a line or word is said to be in a language only when that guess holds this much of all
_SURE = 0.6


def words(line: str) -> list[str]:
    """What is on the letters is left out: with it and without it is one language."""
    return [bare(w.casefold()) for w in _WORD.findall(unicodedata.normalize("NFC", line))]


def _grams(word: str) -> list[str]:
    padded = f"<{word}>"
    return [padded[i:i + 3] for i in range(len(padded) - 2)]


def _features(lines) -> Counter:
    found: Counter = Counter()
    for line in lines:
        for word in words(line):
            found["w:" + word] += 1
            for gram in _grams(word):
                found["g:" + gram] += 1
        for run in _unparted(line):
            for sign in run:
                found["s:" + sign] += 1
    return found


def _unparted(line: str) -> list[str]:
    """What stands between two marks with no space in it, longer than most words are: maybe
    several words that are not parted. No whole run comes twice then, and hardly three signs of
    one do, so what such talks share are the signs themselves."""
    pieces = (piece.strip() for piece in re.split(r"[^\w\s]+", line.casefold()))
    return [p for p in pieces if len(p) >= _UNPARTED and _WORD.fullmatch(p)]


def _unit(vector: dict) -> dict:
    size = math.sqrt(sum(v * v for v in vector.values())) or 1.0
    return {k: v / size for k, v in vector.items()}


def _cosine(a: dict, b: dict) -> float:
    return sum(v * b.get(k, 0.0) for k, v in a.items())


@dataclass
class Language:
    """One nameless language: what the agent heard in it."""

    name: str
    conversations: list[int]
    words: Counter = field(default_factory=Counter)
    grams: Counter = field(default_factory=Counter)
    reader: str | None = None
    # the words this part uses in most of its talks and the other part almost never
    marks: tuple[str, ...] = ()
    # dialects or close languages inside it, found the same way, each with its own parts
    parts: Languages | None = None

    @property
    def sure(self) -> bool:
        """Enough was heard of it for another language to show itself, had there been one: two
        random halves of its words differ by clearly less than languages do."""
        heard = sorted(self.words)
        random.Random(0).shuffle(heard)
        half = len(heard) // 2
        return half > 1 and _apartness(
            heard[:half], heard[half:])[1] * _BEYOND < _OTHER_LANGUAGE


@dataclass
class Guess:
    """Which language, how sure (its share of all the evidence) and on what grounds."""

    language: str | None
    strength: float
    grounds: tuple[str, ...]
    others: tuple[tuple[str, float], ...] = ()

    @property
    def known(self) -> bool:
        return self.language is not None


class Languages:
    def __init__(self, languages: list[Language]):
        self.languages = languages
        self._by_name = {lang.name: lang for lang in languages}

    def __getitem__(self, name: str) -> Language:
        return self._by_name[name]

    def path_of_line(self, line: str) -> list[Guess]:
        """The language of a line and, as far as the line tells, its part inside it, and the
        part inside that: the walk stops where the line's words no longer choose."""
        path, here = [self.of_line(line)], self
        while path[-1].known and here[path[-1].language].parts is not None:
            here = here[path[-1].language].parts
            path.append(here.of_line(line))
        return path

    def _gram_share(self, word: str) -> dict[str, float]:
        """How much of the word's letter patterns each language has met, as shares (the
        alphabet is in them: a Latin word's patterns are met in no Cyrillic language)."""
        grams = _grams(word)
        cover = {lang.name: sum(1 for g in grams if lang.grams[g]) / len(grams)
                 for lang in self.languages}
        whole = sum(cover.values())
        return {k: v / whole for k, v in cover.items()} if whole else {}

    def of_word(self, word: str) -> Guess:
        """The languages a word was met in, each with its share; a word never met is in an
        unknown language, with its letters' guesses only to ask about."""
        word = word.casefold()
        met = {lang.name: lang.words[word] for lang in self.languages if lang.words[word]}
        if met:
            whole = sum(met.values())
            ranked = sorted(((n, c / whole) for n, c in met.items()), key=lambda x: -x[1])
            best, share = ranked[0]
            if share >= _SURE:
                return Guess(best, share, (f"met:{best}",), tuple(ranked[1:]))
            # met in several languages: each stays a guess until neighbours choose
            return Guess(None, share, tuple(f"met:{n}" for n, _ in ranked), tuple(ranked))
        shares = sorted(self._gram_share(word).items(), key=lambda x: -x[1])
        # a word heard nowhere is in an unknown language: its letters give only a guess to ask
        return Guess(None, shares[0][1] if shares else 0.0, ("never_met",), tuple(shares))

    def of_line(self, line: str) -> Guess:
        """A line's language: the words of it met in each language, each word counted by how
        much more it is met in one than an even spread would give. Where no word was met at
        all, the line's language is unknown, and its letters give only a guess."""
        votes: Counter = Counter()
        chance = 1 / len(self.languages)
        for word in words(line):
            met = {lang.name: lang.words[word] for lang in self.languages if lang.words[word]}
            whole = sum(met.values())
            for name, count in met.items():
                # a word met about as much everywhere tells nothing: only what it leans
                # beyond an even spread counts
                if count / whole > chance:
                    votes[name] += count / whole - chance
        if not votes:
            letters: Counter = Counter()
            for word in words(line):
                for name, share in self._gram_share(word).items():
                    letters[name] += share
            votes = letters
            grounds = "letters"
        else:
            grounds = "words"
        if not votes:
            return Guess(None, 0.0, ("nothing_heard",))
        whole = sum(votes.values())
        ranked = sorted(((n, v / whole) for n, v in votes.items()), key=lambda x: -x[1])
        best, share = ranked[0]
        if share >= _SURE and grounds == "words":
            return Guess(best, share, (f"{grounds}:{best}",), tuple(ranked[1:]))
        return Guess(None, share, tuple(f"{grounds}:{n}" for n, _ in ranked), tuple(ranked))


def _gather(features: list[Counter], *, stop: bool, rare: bool = True):
    """Groups of alike members (average linkage over features, weighted by how rare they are
    among the members when ``rare``) and the merges that made them, in order."""
    count = len(features)
    spread = Counter(k for f in features for k in f)
    weighted = [{k: c * math.log((1 + count) / spread[k]) if rare else c for k, c in f.items()}
                for f in features]
    groups = {i: [i] for i in range(count)}
    units = [_unit(w) for w in weighted]
    # average linkage: how alike two groups are is the mean of how alike their members
    # are, carried along on each merge (Lance–Williams), so a big group does not swallow
    # everything through its blurred centre. The most alike pair first; ties go to the
    # earliest pair. With ``stop``, two groups are one when members across them are at least
    # ``_ACROSS_LEAST`` as alike as members within the looser of them (a lone member: as alike
    # as its nearest), so the stop needs no number fitted to how much was heard; without it,
    # all that shares anything is gathered, and the merges are the tree to look for seams in.
    alike = {(a, c): _cosine(units[a], units[c]) for a in range(count) for c in range(a + 1, count)}
    nearest = [0.0] * count
    for (a, c), value in alike.items():
        nearest[a] = max(nearest[a], value)
        nearest[c] = max(nearest[c], value)
    within = dict.fromkeys(range(count), 0.0)

    def cohesion(group: int) -> float:
        size = len(groups[group])
        return nearest[group] if size == 1 else within[group] / (size * (size - 1) / 2)

    version = dict.fromkeys(range(count), 0)
    merged: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    queue = [(-value, a, c, 0, 0) for (a, c), value in alike.items()]
    heapq.heapify(queue)
    while queue:
        value, a, c, seen_a, seen_c = heapq.heappop(queue)
        if a not in groups or c not in groups or version[a] != seen_a or version[c] != seen_c:
            continue
        value = -value
        if value < _NOTHING_ALIKE:
            break
        if stop and value < _ACROSS_LEAST * min(cohesion(a), cohesion(c)):
            continue
        size_a, size_c = len(groups[a]), len(groups[c])
        merged.append((tuple(groups[a]), tuple(groups[c])))
        within[a] += within.pop(c) + size_a * size_c * value
        groups[a] += groups.pop(c)
        version[a] += 1
        for other in groups:
            if other == a:
                continue
            with_a = alike.pop((min(a, other), max(a, other)))
            with_c = alike.pop((min(c, other), max(c, other)))
            x, y = min(a, other), max(a, other)
            alike[x, y] = (size_a * with_a + size_c * with_c) / (size_a + size_c)
            heapq.heappush(queue, (-alike[x, y], x, y, version[x], version[y]))
        alike.pop((a, c), None)
    return list(groups.values()), merged


def learn_languages(conversations, readers=None) -> Languages:
    """Nameless languages from what was heard, one conversation (a list of lines) at a time:
    conversations alike enough in words and letters are gathered (average linkage, the most
    alike first, while talks across are about as alike as within, see ``_ACROSS_LEAST``);
    weights are what is particular to few conversations. ``readers``: name → a function
    telling whether that dictionary of forms knows a word; a language is read by the one
    that knows at least half of its words."""
    groups, merged = _gather([_features(c) for c in conversations], stop=True)
    groups = _topics_together(groups, conversations)
    said = [{w for line in c for w in words(line)} for c in conversations]
    tops = sorted(groups, key=lambda m: (-len(m), m[0]))
    return Languages([_language(f"LANG_{index}", members, conversations, said, merged, readers)
                      for index, members in enumerate(tops, 1)])


def _topics_together(groups: list[list[int]], conversations) -> list[list[int]]:
    """Talks of two topics share few words, and a little of each looks like two languages. What
    holds in any topic is how letters stand by each other: where that is no further apart than
    topics are, it is one language, of which there is only more to hear."""
    said = [[w for line in talk for w in words(line)] for talk in conversations]
    apart: list[tuple[list[int], list[str], Counter]] = []

    def further(one, other) -> float:
        apartness, spread = _apartness(one, other)
        return apartness if apartness >= _BEYOND * spread else 0.0

    for group in sorted(groups, key=lambda g: (-sum(len(said[i]) for i in g), g[0])):
        own = [w for i in group for w in said[i]]
        letters = Counter("".join(own))
        near = [(further(own, other), at) for at, (_, other, known) in enumerate(apart)
                if sum(n for c, n in letters.items() if c in known) >= (
                    _SAME_LETTERS * letters.total())] if own else []
        least, at = min(near, default=(1.0, 0))
        if least < _OTHER_LANGUAGE:
            members, words_there, known = apart[at]
            members += group
            words_there += own
            known.update(letters)
        else:
            apart.append((list(group), own, letters))
    return [members for members, _, _ in apart]


def _apartness(one: Iterable[str], other: Iterable[str], once: bool = True
               ) -> tuple[float, float]:
    """How much further apart two heaps of words are than chance puts them, and how far chance
    alone goes. ``once``: every word counts once, since what a topic repeats is no language; two
    ways of speaking one language differ just by what is said often («y» and «e»)."""
    one, other = (sorted(set(one)), sorted(set(other))) if once else (list(one), list(other))
    chance, both, dealt = random.Random(0), one + other, []
    for _ in range(_DEALS):
        chance.shuffle(both)
        dealt.append(_divergence(both[:len(one)], both[len(one):]))
    usual = sum(dealt) / _DEALS
    spread = math.sqrt(sum((d - usual) ** 2 for d in dealt) / _DEALS)
    return _divergence(one, other) - usual, spread


def _divergence(one: list[str], other: list[str]) -> float:
    """How differently letters stand by each other in two heaps of words (Jensen–Shannon, bits)."""
    a, b = (Counter(pair for word in heap for pair in pairwise(f"<{word}>"))
            for heap in (one, other))
    whole_a, whole_b, bits = a.total(), b.total(), 0.0
    for pair in a.keys() | b.keys():
        p, q = a[pair] / whole_a, b[pair] / whole_b
        for share in (p, q):
            if share:
                bits += share * math.log2(2 * share / (p + q)) / 2
    return bits


def _language(name, members, conversations, said, merged, readers, marks=()) -> Language:
    lang = Language(name, sorted(members), marks=tuple(marks))
    for i in members:
        for line in conversations[i]:
            for word in words(line):
                lang.words[word] += 1
                lang.grams.update(_grams(word))
    if readers:
        known = {name: sum(lang.words[w] for w in lang.words if knows(w))
                 for name, knows in readers.items()}
        best, hits = max(known.items(), key=lambda x: x[1])
        if hits >= 0.5 * sum(lang.words.values()):
            lang.reader = best
    split = _seam(members, said, merged)
    if split is not None:
        apartness, spread = _apartness(
            *([w for i in side for line in conversations[i] for w in words(line)]
              for side, _ in split), once=False)
        if apartness < max(_OTHER_WAY, _BEYOND * spread):
            split = None
    if split is not None:
        lang.parts = Languages([
            _language(f"{name}.{k}", part, conversations, said, merged, readers, habits)
            for k, (part, habits) in enumerate(split, 1)])
    return lang


def _habits(side, other, said) -> list[str]:
    """Words in most talks of one side (and more than one: a single talk has no habits) and
    in almost none of the other's."""
    here = Counter(w for i in side for w in said[i])
    there = Counter(w for i in other for w in said[i])
    return sorted((w for w, n in here.items()
                   if n >= max(2, _HABIT * len(side)) and there[w] <= _RARELY * len(other)),
                  key=lambda w: (-here[w], w))


def _seam(members, said, merged, confounds=None):
    """Where a language parts in two ways of speaking: the merge nearest the top of its tree
    whose sides each hold ``_PART_LEAST`` of its talks and each have habits of their own.
    The talks merged above that seam go to the side whose habits they use more, and both
    sides must still have habits of their own after that."""
    inside = set(members)
    for left, right in reversed(merged):
        if not inside.issuperset(left) or not inside.issuperset(right):
            continue
        if min(len(left), len(right)) < _PART_LEAST * len(inside):
            continue
        habits_left = _habits(left, right, said)
        habits_right = _habits(right, left, said)
        if not habits_left or not habits_right:
            continue
        parts = [list(left), list(right)]
        for i in sorted(inside - set(left) - set(right)):
            uses = (len(said[i] & set(habits_left)), len(said[i] & set(habits_right)))
            side = 0 if uses[0] > uses[1] or (uses[0] == uses[1] and len(left) >= len(right)) else 1
            parts[side].append(i)
        parts.sort(key=lambda p: (-len(p), min(p)))
        habits = [_habits(p, parts[1 - k], said) for k, p in enumerate(parts)]
        if all(habits) and _beyond_chance(parts, habits, said, confounds):
            return [(sorted(p), h) for p, h in zip(parts, habits, strict=True)]
    return None


def russian_knows(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return any(r.is_known for r in DEFAULT_MORPHOLOGY.parse_word(word))


def english_knows(word: str) -> bool:
    import lemminflect

    return bool(lemminflect.getAllLemmas(word))


@dataclass(frozen=True)
class Part:
    """One part of a whole that came apart by habits: its members, the features most of them
    have and the other part almost never has, and its own parts."""

    members: tuple[int, ...]
    marks: tuple[str, ...] = ()
    parts: tuple[Part, ...] = ()


def parts_of(said: list, confounds: list | None = None) -> tuple[Part, ...]:
    """How one whole (the uses of one word, the talks of one language…) comes apart, from the
    features each member has. Members that would not gather as one (the same stop that keeps
    two languages apart) are parts, if each has habits of its own: features in most of its
    members and almost none of the others'; members alone go to the part whose habits they
    use. Inside each part, closer parts are looked for the way a language's dialects are.
    ``confounds``: for each member, what must not tell the parts apart (the role a word has in
    each use: a word as a doer and as a place differs in its neighbours by the role alone);
    a parting whose sides have such habits is no parting. No parts: the whole is one."""
    said = [set(s) for s in said]
    confounds = [set(c) for c in confounds] if confounds else None
    # a word has few uses, and among few, how rare a feature is is mostly chance: plain counts
    groups, merged = _gather([Counter(s) for s in said], stop=True, rare=False)
    return _parts(list(range(len(said))), said, merged, groups, confounds)


def _parts(members, said, merged, apart=(), confounds=None) -> tuple[Part, ...]:
    # a piece of fewer than ``_PART_LEAST`` of the whole is a stray, not a way of its own
    pieces = [sorted(g) for g in apart if len(g) >= max(2, _PART_LEAST * len(members))]
    if len(pieces) >= 2:
        rest = [i for g in apart if len(g) < max(2, _PART_LEAST * len(members)) for i in g]
        sides = _assigned(pieces, rest, said, confounds)
        if sides is not None:
            return tuple(_part(side, habits, said, merged, confounds) for side, habits in sides)
    split = _seam(members, said, merged, confounds)
    if split is None:
        return ()
    return tuple(_part(side, habits, said, merged, confounds) for side, habits in split)


def _part(members, habits, said, merged, confounds) -> Part:
    return Part(tuple(members), tuple(habits), _parts(members, said, merged, (), confounds))


def _assigned(pieces, rest, said, confounds=None):
    """Pieces that never merged, each with habits against all the others; members alone go to
    the piece whose habits they use most."""
    everything = [i for p in pieces for i in p] + list(rest)
    habits = [_habits(p, [i for i in everything if i not in set(p)], said) for p in pieces]
    kept = [(p, h) for p, h in zip(pieces, habits, strict=True) if h]
    if len(kept) < 2:
        return None
    sides = [list(p) for p, _ in kept]
    for i in sorted(set(everything) - {m for p in sides for m in p}):
        uses = [len(said[i] & set(h)) for _, h in kept]
        sides[max(range(len(kept)), key=lambda k: (uses[k], len(sides[k])))].append(i)
    out = []
    for k, side in enumerate(sides):
        others = [i for j, s in enumerate(sides) if j != k for i in s]
        out.append((sorted(side), _habits(side, others, said)))
    if not all(h for _, h in out) or not _beyond_chance(
            [side for side, _ in out], [h for _, h in out], said, confounds):
        return None
    return out


def _beyond_chance(sides, habits, said, confounds=None) -> bool:
    """Whether sides have more habits of their own than chance gives: members dealt at random
    into sides of the same sizes, ``_CHANCE_TRIES`` times, must every time (but when the deal
    is the parting itself) have fewer. Where
    every member has much the same features, random sides have habits too, and a parting
    is then no way of its own."""
    if confounds is not None and any(
            _leans(side, [i for j, s in enumerate(sides) if j != k for i in s], confounds)
            for k, side in enumerate(sides)):
        return False  # told apart by what must not tell them apart
    found = sum(len(h) for h in habits)
    members = [i for side in sides for i in side]
    sizes = [len(side) for side in sides]
    real = {frozenset(side) for side in sides}
    rng = random.Random(len(members))
    for _ in range(_CHANCE_TRIES):
        rng.shuffle(members)
        dealt, start = [], 0
        for size in sizes:
            dealt.append(members[start:start + size])
            start += size
        if {frozenset(side) for side in dealt} == real:
            continue  # the parting itself, dealt again
        chance = sum(len(_habits(side, [i for j, s in enumerate(dealt) if j != k for i in s],
                                     said)) for k, side in enumerate(dealt))
        if chance >= found:
            return False
    return True


def _leans(side, other, said) -> bool:
    """Whether a side leans on a feature: it is in most of the side's members and in at most
    half as large a share of the other's."""
    here = Counter(f for i in side for f in said[i])
    there = Counter(f for i in other for f in said[i])
    return any(n >= _HABIT * len(side) and there[f] / len(other) <= n / len(side) / 2
               for f, n in here.items())
