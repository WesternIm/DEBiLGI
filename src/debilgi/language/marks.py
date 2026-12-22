"""Any language as an interface to the agent's thought: which mark shows which role.

A thought has roles (who, does what, what, to whom, where, from where, with what, about what,
whose), and they are the same in every language. A language only shows them, each in its own way:
Russian by an ending and a preposition, Kazakh by an ending, English by a small word before and by
the place in the line. Here none of these ways is written down. A mark is anything that can be
seen on a word from outside: its last letters, the frequent word before and after it, its place in
the line and beside the doing. Which marks show which role is learned from a few lines whose
meaning the agent already understands, because someone also said them in a language it reads.

Two things are found together, each helping the other (``_match``): which word says which, and
which marks go with which role. After that the marks alone read lines never heard before, with
words never met (``LanguageMarks.roles``). «Not» and time are marks too.

One code for every language: a new one needs lines, not code. No neural model and no dictionary of
the new language: counts, and how far each kind of mark can be trusted, found on lines set aside.
Offline for now, like ``english_reading``: the agent's mouth still speaks Russian only, so nothing
in the live reply path calls this (``scripts/offline/marks_bench.py`` does).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)
from debilgi.language.structured_utterance import SemanticTime, analyze_structured_utterance

# what a word can be in a thought; «small»: it only helps other words (a preposition, «не», «the»)
ROLES = ("doing", "who", "what", "to", "at", "from", "with", "about", "whose", "kind", "how",
         "small")
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?|\d+|[^\w\s]", re.U)
_LETTERS = 3  # the longest ending looked at
_FREQUENT = 60  # how many of the most heard words can be marks for their neighbours
_NOTHING = "∅"  # what a word says when nothing in the other telling matches it
_NOTHING_SHARE = 0.03  # how likely a word is to say nothing, before anything is counted
_ROUNDS = 25
_BLEND = 0.3  # how much one mark weighs against another while words are being matched
_PARTS = 4  # the lesson is cut in so many parts to see how far each kind of mark is to be trusted
_MEANT = 0.3  # how often a word start must say a concept to be taken as its word
_SURE = 0.4  # a word read with less than this is not read, and neither is its line


def words(line: str) -> list[str]:
    return _WORD.findall(line)


def _spoken(token: str) -> bool:
    return token[:1].isalnum()


@dataclass(frozen=True, slots=True)
class Telling:
    """A line the agent understands: each word's concept and its role, and what the line says
    as a whole."""

    words: tuple[tuple[str, str | None], ...]
    negated: bool = False
    tense: str | None = None
    asked: str | None = None


# --- Russian, the language the agent reads already: its own table of marks -----------------

# the role a preposition with a case shows in Russian, and the mark Russian says a role with
_RUSSIAN_SHOWS = {
    ("в", "prepositional"): "at", ("на", "prepositional"): "at", ("у", "genitive"): "at",
    ("в", "accusative"): "to", ("на", "accusative"): "to", ("к", "dative"): "to",
    ("из", "genitive"): "from", ("от", "genitive"): "from", ("с", "genitive"): "from",
    ("с", "instrumental"): "with", ("о", "prepositional"): "about",
    (None, "dative"): "to", (None, "instrumental"): "with", (None, "genitive"): "whose",
}
_RUSSIAN_SAYS = {
    "at": ("в", "prepositional"), "from": ("из", "genitive"), "with": ("с", "instrumental"),
    "about": ("о", "prepositional"),
}
_RUSSIAN_SPELLINGS = {"во": "в", "ко": "к", "со": "с", "ото": "от", "изо": "из", "об": "о",
                      "обо": "о"}
_RUSSIAN_ASKS = {"где": "at", "куда": "to", "откуда": "from", "когда": "how", "как": "how"}
_ASKERS = {*_RUSSIAN_ASKS, "кто", "что"}  # the concepts a question leaves open
_READER_ROLE = {"predicate": "doing", "action_complement": "doing", "subject": "who",
                "direct_object": "what", "indirect_object": "to"}
_PART_ROLE = {"verb": "doing", "adjective": "kind", "participle": "kind", "adverb": "how"}
_ROLE_PART = {role: part for part, role in _PART_ROLE.items() if part != "participle"}
_SMALL_PARTS = {"preposition", "conjunction", "particle", "interjection"}


def telling_in_russian(line: str) -> Telling:
    """A Russian line through the agent's usual reader, its cases put into roles."""
    structure = analyze_structured_utterance(line)
    tokens = structure.tokens
    before = {}
    for clause in structure.clauses:
        for complement in clause.complements:
            for index in complement.object_indices:
                before[index] = tokens[complement.preposition_index].lemma
    said, asked, tense = [], None, None
    for token in tokens:
        if not _spoken(token.surface):
            continue
        features = dict(token.grammatical_features)
        case = features.get("case")
        preposition = before.get(token.index)
        preposition = _RUSSIAN_SPELLINGS.get(preposition, preposition)
        role = _READER_ROLE.get(token.semantic_role)
        if token.lemma in _RUSSIAN_ASKS:
            role = asked = _RUSSIAN_ASKS[token.lemma]
        elif token.lemma in {"кто", "что"} and "?" in line:
            role = _RUSSIAN_SHOWS.get((preposition, case)) or (
                "who" if token.lemma == "кто" else "what")
            asked = role
        elif role is None or preposition is not None:
            if token.part_of_speech in _SMALL_PARTS:
                role = "small"
            elif token.part_of_speech in _PART_ROLE:
                role = _PART_ROLE[token.part_of_speech]
            else:
                role = _RUSSIAN_SHOWS.get((preposition, case))
        if role == "doing" and features.get("tense"):
            tense = features["tense"]
        said.append((token.lemma, role))
    return Telling(tuple(said), any(c.negated for c in structure.clauses), tense, asked)


# --- any language ---------------------------------------------------------------------------


def _endings(word: str) -> list[str]:
    return [word[-size:] for size in range(1, _LETTERS + 1) if len(word) > size + 1]


@dataclass
class _Line:
    tokens: list[str]
    spoken: list[int]
    labels: list[tuple[str, float] | None] = field(default_factory=list)


def _line(text: str) -> _Line:
    tokens = words(text)
    return _Line(tokens, [i for i, t in enumerate(tokens) if _spoken(t)])


def _match(lines: list[_Line], tellings: list[Telling], frequent: set[str]
           ) -> dict:
    """Which word of a line says which word of its telling, found by going round: words that keep
    meeting are likely the same, words with the same marks likely have the same role. Fills each
    line's labels (role, sureness) and returns how strongly each word start says each concept."""
    seen = []
    for line, telling in zip(lines, tellings, strict=True):
        shown = []
        for n, index in enumerate(line.spoken):
            word = line.tokens[index].casefold()
            marks = [("end", e) for e in _endings(word)]
            for name, other in (("prev", n - 1), ("next", n + 1)):
                if 0 <= other < len(line.spoken):
                    near = line.tokens[line.spoken[other]].casefold()
                    marks.append((name, near if near in frequent else "·"))
                else:
                    marks.append((name, "|"))
            marks.append(("lead", _leading(line.tokens, index, frequent)))
            marks.append(("word", word if word in frequent else "·"))
            marks.append(("from_start", min(n, 2)))
            marks.append(("from_end", min(len(line.spoken) - 1 - n, 2)))
            shown.append((_start(word), marks))
        # a word the reader gave no role still takes its match, so nobody else is given it
        seen.append(([(c, r or "?") for c, r in telling.words] + [(_NOTHING, _NOTHING)], shown))
    chance: Counter = Counter(m for _, shown in seen for _, marks in shown for m in marks)
    total = sum(len(shown) for _, shown in seen)
    says: dict = {}
    shows: dict = {}
    found = []
    for turn in range(_ROUNDS):
        pair, concept, mark, role = Counter(), Counter(), Counter(), Counter()
        found = []
        for sources, shown in seen:
            table = np.ones((len(shown), len(sources)))
            table[:, -1] = _NOTHING_SHARE
            if turn:
                for row, (start, marks) in enumerate(shown):
                    for column, (c, r) in enumerate(sources):
                        weight = math.log(says[c, start]) + sum(
                            (_BLEND / 2 if m[0] == "end" else _BLEND) * math.log(shows[r, m])
                            for m in marks)
                        table[row, column] *= math.exp(weight)
            table += 1e-12
            # each word says one thing; what a line says, some word of it says, and about one;
            # a small word of the telling may have no match
            least = np.array([1.0 if r in {"small", "?"} else 0.0 for _, r in sources[:-1]])
            for _ in range(8):
                table /= table.sum(1, keepdims=True)
                table[:, :-1] /= np.maximum(table[:, :-1].sum(0), least)
            table /= table.sum(1, keepdims=True)
            found.append(table)
            for row, (start, marks) in enumerate(shown):
                for column, (c, r) in enumerate(sources):
                    share = table[row, column]
                    pair[c, start] += share
                    concept[c] += share
                    role[r] += share
                    for m in marks:
                        mark[r, m] += share
        says = {k: (v + 0.005) / (concept[k[0]] + 0.05) for k, v in pair.items()}
        shows = {(r, m): ((mark[r, m] + 0.9 * chance[m] / total) / (role[r] + 0.9))
                 / (chance[m] / total) for r in role for m in chance}
    for line, (sources, _), table in zip(lines, seen, found, strict=True):
        line.labels = [None] * len(line.tokens)
        for row, index in enumerate(line.spoken):
            column = int(table[row].argmax())
            role_said, sure = sources[column][1], float(table[row, column])
            if role_said == _NOTHING:
                line.labels[index] = ("small", sure / 2)
            elif role_said != "?":
                line.labels[index] = (role_said, sure)
    return says


def _start(word: str) -> str:
    return word[:4]


def _leading(tokens: list[str], index: int, frequent: set[str]) -> str:
    """The frequent word that opens the run right before this one («in the big» yard: «in»)."""
    lead = ""
    for back in range(index - 1, max(-1, index - 4), -1):
        if tokens[back].casefold() not in frequent:
            break
        lead = tokens[back].casefold()
    return lead


def _common_starts(means: dict[str, str]) -> dict[str, str]:
    """Roots shorter than a word start: what two different starts of one concept share, when no
    other concept's word begins so («жейд», «жеме», both eating: «же»)."""
    found = {}
    for size in (2, 3):
        groups: dict = defaultdict(set)
        for start in means:
            if len(start) > size:
                groups[start[:size]].add(start)
        for root, starts in groups.items():
            if len(starts) > 1 and len({means[s] for s in starts}) == 1 and root not in means:
                found[root] = means[next(iter(starts))]
    return found


class _Cues:
    """What one mark, the surest one present, says of a whole line («not», time): a list of
    marks by how much more often they came with one answer than with any other."""

    def __init__(self, examples: list[tuple[set, str]]):
        counts: dict = defaultdict(Counter)
        answers = Counter(answer for _, answer in examples)
        for marks, answer in examples:
            for m in marks:
                counts[m][answer] += 1
        self.usual = answers.most_common(1)[0][0] if answers else None
        self.cues = {}
        for m, c in counts.items():
            (answer, hits), whole = c.most_common(1)[0], sum(c.values())
            # as a share of all lines with that answer, so a rare answer can have its marks
            lean = math.log((hits / answers[answer] + 0.02)
                            / ((whole - hits) / max(len(examples) - answers[answer], 1) + 0.02))
            if hits >= 2 and lean > 0:
                self.cues[m] = (lean, answer)

    def say(self, marks: set) -> str | None:
        met = [self.cues[m] for m in marks if m in self.cues]
        return max(met)[1] if met else self.usual


class LanguageMarks:
    """One language's table: mark → role, with how far each kind of mark is trusted."""

    KINDS = ("end1", "end2", "end3", "prev", "next", "before", "edge", "place", "word", "start",
             "near_end")

    def __init__(self) -> None:
        self.frequent: set[str] = set()
        self.roles_known: list[str] = []
        # the start of a word → the agent's concept it says
        self.means: dict[str, str] = {}

    # learning

    @classmethod
    def learn(cls, pairs, heard=()) -> LanguageMarks:
        """``pairs``: (a line of the language, what it says as a ``Telling``). ``heard``: more
        lines of it with no meaning told, only to know which words are frequent."""
        self = cls()
        lines = [_line(text) for text, _ in pairs]
        tellings = [t for _, t in pairs]
        counts = Counter(t.casefold() for text in (*heard, *(p[0] for p in pairs))
                         for t in words(text) if _spoken(t))
        self.frequent = {w for w, n in counts.most_common(_FREQUENT) if n > 2}
        says = _match(lines, tellings, self.frequent)
        best: dict = {}
        for (concept, start), strength in says.items():
            if concept != _NOTHING and strength > best.get(start, ("", 0.0))[1]:
                best[start] = (concept, strength)
        self.means = {start: c for start, (c, strength) in best.items() if strength > _MEANT}
        self.means.update(_common_starts(self.means))
        self._fit_all(lines)
        self._fit_whole(lines, tellings)
        return self

    def _fit_all(self, lines: list[_Line]) -> None:
        self.roles_known = sorted({label[0] for line in lines for label in line.labels if label})
        everyone = range(len(lines))
        doings: list = [None] * len(lines)
        for turn in range(3):
            # the first time a word's place beside the doing is not known yet
            rows: list = []
            for part in range(_PARTS):
                self._fit(lines, doings, [n for n in everyone if n % _PARTS != part])
                rows += self._unseen(lines, doings, [n for n in everyone if n % _PARTS == part])
            self._fit(lines, doings, everyone)
            self._trust(rows)
            if turn < 2:
                doings = [self._doings(line.tokens) for line in lines]

    def _marks(self, tokens: list[str], index: int, doings: list[bool] | None) -> dict:
        """Everything seen on one word from outside."""
        word = tokens[index].casefold()
        marks = {f"end{len(e)}": e for e in _endings(word)}
        near = _leading(tokens, index, self.frequent)
        marks["prev"] = near
        last = tokens[index - 1].casefold() if index else "|"
        marks["before"] = last if last in self.frequent or last == "|" else "·"
        after = tokens[index + 1].casefold() if index + 1 < len(tokens) else "|"
        marks["next"] = after if after in self.frequent or not _spoken(after) else "·"
        marks["edge"] = (not index or not _spoken(tokens[index - 1]),
                         index + 1 >= len(tokens) or not _spoken(tokens[index + 1]))
        marks["start"] = _start(word)
        marks["near_end"] = last[-1:]
        if word in self.frequent:
            marks["word"] = word
        if doings is not None:
            left = right = 0
            for step in range(1, 9):
                if not left and index - step >= 0 and doings[index - step]:
                    left = step
                if not right and index + step < len(tokens) and doings[index + step]:
                    right = step
            side = "none" if not left and not right else (
                "after" if left and (not right or left <= right) else "before")
            marks["place"] = (side, min(left or right, 3))
        return marks

    def _fit(self, lines, doings, chosen) -> None:
        self._prior = np.full(len(self.roles_known), 0.01)
        self._seen: dict = {}
        for n in chosen:
            for index, label in enumerate(lines[n].labels):
                if label is None:
                    continue
                role = self.roles_known.index(label[0])
                self._prior[role] += label[1]
                for m in self._marks(lines[n].tokens, index, doings[n]).items():
                    self._seen.setdefault(m, np.zeros(len(self.roles_known)))[role] += label[1]
        self._prior /= self._prior.sum()

    def _says(self, mark) -> np.ndarray:
        """How much more likely each role is where this mark is seen."""
        counts = self._seen.get(mark)
        if counts is None:
            return np.zeros(len(self.roles_known))
        return np.log((counts + 2 * self._prior) / (counts.sum() + 2) / self._prior)

    def _unseen(self, lines, doings, aside) -> list[tuple]:
        """What each kind of mark says of words the counts have not seen, and what they are."""
        rows = []
        for n in aside:
            for index, label in enumerate(lines[n].labels):
                if label is not None:
                    marks = self._marks(lines[n].tokens, index, doings[n])
                    rows.append(([self._says((k, marks[k])) if k in marks
                                  else np.zeros(len(self.roles_known)) for k in self.KINDS],
                                 self.roles_known.index(label[0]), label[1]))
        return rows

    def _trust(self, rows: list[tuple]) -> None:
        """How far each kind of mark is to be believed, from lines the counts have not seen."""
        self._weight = np.full(len(self.KINDS), 0.4)
        self._lean = np.zeros(len(self.roles_known))
        if not rows:
            return
        table = np.array([r[0] for r in rows])
        truth = [r[1] for r in rows]
        sure = np.array([r[2] for r in rows])[:, None]
        moved, moved_lean = np.full(len(self.KINDS), 1e-3), np.full(len(self.roles_known), 1e-3)
        for _ in range(150):
            score = np.log(self._prior) + self._lean + np.einsum("nkr,k->nr", table, self._weight)
            share = np.exp(score - score.max(1, keepdims=True))
            share /= share.sum(1, keepdims=True)
            miss = -share
            miss[np.arange(len(truth)), truth] += 1
            miss *= sure
            step = np.einsum("nkr,nr->k", table, miss) / len(truth) - 1e-3 * self._weight
            lean = miss.mean(0)
            moved += step**2
            moved_lean += lean**2
            self._weight = np.maximum(0, self._weight + 0.1 * step / np.sqrt(moved))
            self._lean = self._lean + 0.1 * lean / np.sqrt(moved_lean)

    def _whole_marks(self, tokens: list[str], doing: int | None) -> tuple[set, set]:
        """The marks «not» and time can sit in: inside and at the end of the doing, and in the
        frequent words of the line."""
        small = {("word", t.casefold()) for t in tokens if t.casefold() in self.frequent}
        if doing is None:
            return small, small
        word = tokens[doing].casefold()
        inside = {("in", word[a:a + size]) for size in (1, 2, 3)
                  for a in range(2, len(word) - size + 1)}
        return small | inside, small | {("end", word[-size:]) for size in (1, 2, 3, 4)
                                        if len(word) > size + 1}

    def _fit_whole(self, lines, tellings) -> None:
        negation, time = [], []
        for line, telling in zip(lines, tellings, strict=True):
            doing = next((i for i, label in enumerate(line.labels)
                          if label and label[0] == "doing"), None)
            inside, end = self._whole_marks(line.tokens, doing)
            negation.append((inside, "not" if telling.negated else "yes"))
            if telling.tense:
                time.append((end, telling.tense))
        self._not, self._time = _Cues(negation), _Cues(time)

    # reading

    def _shares(self, tokens, index, doings) -> np.ndarray:
        score = np.log(self._prior) + self._lean
        marks = self._marks(tokens, index, doings)
        for kind, weight in zip(self.KINDS, self._weight, strict=True):
            if kind in marks:
                score = score + weight * self._says((kind, marks[kind]))
        share = np.exp(score - score.max())
        return share / share.sum()

    def _doings(self, tokens) -> list[bool]:
        place = [False] * len(tokens) if ("place", ("none", 0)) in self._seen else None
        return [_spoken(t) and self.roles_known[int(self._shares(tokens, i, place).argmax())]
                == "doing" for i, t in enumerate(tokens)]

    def roles(self, line: str) -> list[tuple[str, str, float]]:
        """Each word of a line, the role its marks show, and how sure that is."""
        tokens = words(line)
        if not self.roles_known:
            return []
        doings = self._doings(tokens)
        result = []
        for index, token in enumerate(tokens):
            if _spoken(token):
                share = self._shares(tokens, index, doings)
                best = int(share.argmax())
                result.append((token, self.roles_known[best], float(share[best])))
        return result

    def root(self, word: str, role: str) -> str:
        """A word without the ending that shows its role: the longest one met on two words or
        more of the lesson, nearly always with this role."""
        word = word.casefold()
        if role not in self.roles_known:
            return word
        for size in range(_LETTERS, 0, -1):
            counts = self._seen.get((f"end{size}", word[-size:]))
            if counts is not None and len(word) > size + 1 and counts.sum() >= 1.5 and (
                    counts[self.roles_known.index(role)] >= 0.7 * counts.sum()):
                return word[:-size]
        return word

    def read(self, line: str) -> ClauseThought | None:
        """One simple clause as a thought, in the agent's own concepts where the lesson gave
        the word and by the word's own root where it did not. Nothing where a word's role is
        not sure, or the line has no doing or no doer."""
        found = self.roles(line)
        said = [(w, r) for w, r, _ in found if r != "small"]
        doing = self._one_doing([w for w, r in said if r == "doing"])
        once = Counter(r for _, r in said if r not in {"doing", "how", "kind", "whose"})
        if doing is None or once["who"] != 1 or max(once.values()) > 1 or any(
                sure < _SURE for w, r, sure in found if r != "small" and (
                    r != "doing" or w == doing)):
            return None
        tokens = words(line)
        inside, end = self._whole_marks(tokens, tokens.index(doing))
        tense = self._time.say(end)
        has_what = any(r == "what" for _, r in said)
        asking = "?" in tokens
        dependencies, owner, kinds, focus = [], (), [], None
        for word, role in said:
            if role == "doing":
                continue
            lexeme = self._lexeme(word, role)
            if role == "whose":
                owner = (lexeme,)
                continue
            if role == "kind":
                kinds.append(lexeme)
                continue
            asked = asking and lexeme.lemma in _ASKERS
            if asked:
                lexeme = replace(lexeme, surface=lexeme.lemma, part_of_speech=(
                    "adverb" if lexeme.lemma in _RUSSIAN_ASKS else "pronoun"))
            name, argument = _thought_role(role, has_what, lexeme)
            dependencies.append(SemanticDependency(name, replace(
                argument, modifiers=tuple(kinds), postmodifiers=owner)))
            if asked:
                focus = name
            owner, kinds = (), []
        if owner or kinds:
            return None  # a word that belongs to nothing here: the line says more than is read
        verb = self._lexeme(doing, "doing")
        return ClauseThought(
            predicate=replace(verb, features=(("tense", tense),) if tense else ()),
            dependencies=tuple(dependencies), negated=self._not.say(inside) == "not",
            clause_kind="question" if asking else "statement", focus_role=focus,
            confidence=min(sure for _, _, sure in found), semantic_time=SemanticTime(tense=tense))

    def _one_doing(self, doings: list[str]) -> str | None:
        """The word that names the doing, where several stand for it («will buy», «жақсы
        көреді»): the one that is not a frequent helper, or the last of those that say one
        concept together."""
        own = [w for w in doings if w.casefold() not in self.frequent] or doings
        if len({self._lexeme(w, "doing").lemma for w in own}) == 1:
            return own[-1]
        return None

    def _lexeme(self, word: str, role: str) -> ConceptLexeme:
        start = _start(word.casefold())
        lemma = next((self.means[start[:size]] for size in range(len(start), 1, -1)
                      if start[:size] in self.means), None) or self.root(word, role)
        return ConceptLexeme(lemma, word, _ROLE_PART.get(role, "noun"))


def _thought_role(role: str, has_what: bool, lexeme: ConceptLexeme):
    """A role as the agent's thoughts name it, with the mark Russian would say it with."""
    if role == "how":
        return "manner", ConceptArgument(lexeme)
    preposition, case = _RUSSIAN_SAYS.get(role, (None, None))
    if role == "to":  # given to someone, or gone somewhere
        name = "indirect_object" if has_what else "location"
        preposition, case = (None, "dative") if has_what else ("в", "accusative")
    else:
        name = {"who": "subject", "what": "direct_object", "at": "location"}.get(role, "topic")
        case = {"who": "nominative", "what": "accusative"}.get(role, case)
    if lexeme.part_of_speech == "adverb":  # «где» has no case to say its role with
        preposition = case = None
    return name, ConceptArgument(lexeme, preposition=preposition, grammatical_case=case)
