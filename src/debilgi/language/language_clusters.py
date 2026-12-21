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
roles. No neural model: counts, cosines and a merge floor. Offline for now (the bilingual bench).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

_WORD = re.compile(r"[^\W\d_]+", re.U)
# conversations whose profiles are at least this alike are one language (two conversations of
# one language share function words and letter patterns well above it; of two languages, only
# names and chance)
_MERGE_LEAST = 0.2
# a line or word is said to be in a language only when that guess holds this much of all
_SURE = 0.6


def words(line: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(line)]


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
    return found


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
        particular it is to one. Where no word was met at all, the line's language is unknown,
        and its letters give only a guess."""
        votes: Counter = Counter()
        for word in words(line):
            met = {lang.name: lang.words[word] for lang in self.languages if lang.words[word]}
            whole = sum(met.values())
            for name, count in met.items():
                votes[name] += count / whole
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


def learn_languages(conversations, readers=None) -> Languages:
    """Nameless languages from what was heard, one conversation (a list of lines) at a time:
    conversations alike enough in words and letters are gathered (average linkage, the most
    alike first, down to ``_MERGE_LEAST``); weights are what is particular to few
    conversations. ``readers``: name → a function telling whether that dictionary of forms
    knows a word; a language is read by the one that knows at least half of its words."""
    features = [_features(c) for c in conversations]
    count = len(features)
    spread = Counter(k for f in features for k in f)
    weighted = [{k: c * math.log((1 + count) / spread[k]) for k, c in f.items()}
                for f in features]
    groups = {i: [i] for i in range(count)}
    profiles = {i: Counter(weighted[i]) for i in range(count)}
    while len(groups) > 1:
        keys = sorted(groups)
        best = None
        for x, a in enumerate(keys):
            unit_a = _unit(profiles[a])
            for c in keys[x + 1:]:
                alike = _cosine(unit_a, _unit(profiles[c]))
                if best is None or alike > best[0]:
                    best = (alike, a, c)
        if best[0] < _MERGE_LEAST:
            break
        _, a, c = best
        groups[a] += groups.pop(c)
        profiles[a] += profiles.pop(c)
    languages = []
    for index, members in enumerate(sorted(groups.values(), key=lambda m: (-len(m), m[0])), 1):
        lang = Language(f"LANG_{index}", sorted(members))
        for i in members:
            for line in conversations[i]:
                for word in words(line):
                    lang.words[word] += 1
                    lang.grams.update(_grams(word))
        if readers:
            known = {name: sum(lang.words[w] for w in lang.words if knows(w))
                     for name, knows in readers.items()}
            name, hits = max(known.items(), key=lambda x: x[1])
            if hits >= 0.5 * sum(lang.words.values()):
                lang.reader = name
        languages.append(lang)
    return Languages(languages)


def russian_knows(word: str) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return any(r.is_known for r in DEFAULT_MORPHOLOGY.parse_word(word))


def english_knows(word: str) -> bool:
    import lemminflect

    return bool(lemminflect.getAllLemmas(word))
