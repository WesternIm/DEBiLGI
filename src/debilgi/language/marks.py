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
In talk it reads what is said in another language (``tongues.py``); the agent's mouth still speaks
Russian only. ``scripts/offline/marks_bench.py`` measures it.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from debilgi.config import thought_apart_enabled
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.pieces import Pieces
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)
from debilgi.language.same_marks import ON_LETTERS, SIGNS, bare, same_marks
from debilgi.language.structured_utterance import SemanticTime, analyze_structured_utterance
from debilgi.language.whole_line import place_in

# what a word can be in a thought; «small»: it only helps other words (a preposition, «не», «the»)
ROLES = ("doing", "who", "what", "to", "at", "from", "with", "about", "whose", "kind", "how",
         "small")
_LETTER = rf"[^\W\d_][{ON_LETTERS}]*"
_WORD = re.compile(rf"(?:{_LETTER})+(?:['’](?:{_LETTER})+)?|\d+"
                   rf"|[{SIGNS}][{SIGNS}{ON_LETTERS}]*|[^\w\s]", re.U)
_SIGN = re.compile(f"[{SIGNS}]")
_LETTERS = 3  # the longest ending looked at
_FREQUENT = 60  # how many of the most heard words can be marks for their neighbours
_NOTHING = "∅"  # what a word says when nothing in the other telling matches it
_NOTHING_SHARE = 0.03  # how likely a word is to say nothing, before anything is counted
_ROUNDS = 25
_BLEND = 0.3  # how much one mark weighs against another while words are being matched
_PARTS = 4  # the lesson is cut in so many parts to see how far each kind of mark is to be trusted
_MEANT = 0.3  # how often a word start must say a concept to be taken as its word
_RUN = 6  # a shorter word is not taken for several written together
_SURE = 0.4  # a word read with less than this is not read, and neither is its line


def words(line: str) -> list[str]:
    return _WORD.findall(same_marks(unicodedata.normalize("NFC", line)))


def _nothing_parts(pairs) -> bool:
    """Whether the lines of a lesson are written with nothing between their words: they tell of
    several things, and most are one run of signs."""
    told = [text for text, t in pairs if len(t.words) > 1]
    single = sum(sum(_spoken(w) for w in words(text)) == 1 for text in told)
    return 2 * single > len(told)


def _spoken(token: str) -> bool:
    return token[:1].isalnum() or bool(_SIGN.match(token))


@dataclass(frozen=True, slots=True)
class Telling:
    """A line the agent understands: each word's concept and its role, and what the line says
    as a whole."""

    words: tuple[tuple[str, str | None], ...]
    negated: bool = False
    tense: str | None = None
    asked: str | None = None
    state: bool = False  # its «doing» is no act: it is what someone is («ты добрый»)


@dataclass(frozen=True, slots=True)
class Clause:
    """One doing and the words that take part in it, each with its role, whatever the language."""

    doing: str
    said: tuple[tuple[str, str], ...]
    negated: bool = False
    tense: str | None = None
    asking: bool = False
    sure: float = 1.0
    state: bool = False  # the doing is what someone is («ты добрый», «ты добрый человек»)
    kinds: tuple[str, ...] = ()  # of a state: what stands before it («добрый» человек)
    act: str | None = None  # the concept done, where the same word also names what someone is


# --- Russian, the language the agent reads already: its own table of marks -----------------

# the role a preposition with a case shows in Russian, and the mark Russian says a role with
_RUSSIAN_SHOWS = {
    ("в", "prepositional"): "at", ("на", "prepositional"): "at", ("у", "genitive"): "at",
    ("по", "dative"): "at", ("по", "prepositional"): "at",  # («земле» looks the same in both)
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
_BEING = "being"  # inside the table: what someone is; outside it is a doing like any other
_VERBAL = ("doing", _BEING)
# what one doing has at most one of; the doer first
_ONCE = ("who", "what", "to", "at", "from", "with", "about")
_NOBODY = 0.1
_SHOWS = 0.2  # an ending on fewer of the words of a role than this does not show the role
_CERTAIN = 0.9  # a match of a word and a concept surer than this is a sense the word has
_OFTEN, _STEADY = 3, 0.5  # met so often and with one meaning in so few of the times: a helper
_AGAIN = 1.5  # ... unless one meaning came back: then it has several («жақсы»)
_HELPER = 3  # how many times more often than a doing its helper is heard
# the concepts a question leaves open, and the role each asks
OPENINGS = {**_RUSSIAN_ASKS, "кто": "who", "что": "what"}
_READER_ROLE = {"predicate": "doing", "action_complement": "doing", "subject": "who",
                "direct_object": "what", "indirect_object": "to"}
_PART_ROLE = {"verb": "doing", "adjective": "kind", "participle": "kind", "adverb": "how"}
_ROLE_PART = {role: part for part, role in _PART_ROLE.items() if part != "participle"}
_SMALL_PARTS = {"preposition", "conjunction", "particle", "interjection"}


def telling_in_russian(line: str) -> Telling:
    """A Russian line through the agent's usual reader, its cases put into roles."""
    return told_words(line)[0]


def told_words(line: str) -> tuple[Telling, tuple]:
    """``telling_in_russian`` and the word of the line behind each of its words."""
    structure = analyze_structured_utterance(line, whole=True)
    tokens = structure.tokens
    before = {}
    for clause in structure.clauses:
        for complement in clause.complements:
            for index in complement.object_indices:
                before[index] = tokens[complement.preposition_index].lemma
    said, nominative, asked, tense = [], [], None, None
    for token in tokens:
        if not _spoken(token.surface):
            continue
        features = dict(token.grammatical_features)
        case = features.get("case")
        preposition = before.get(token.index)
        if preposition is None and token.index and token.part_of_speech == "pronoun" and tokens[
                token.index - 1].part_of_speech == "preposition":
            preposition = tokens[token.index - 1].lemma  # «у кого»: the reader leaves it bare
        preposition = _RUSSIAN_SPELLINGS.get(preposition, preposition)
        if preposition is not None and case == "nominative":
            # a preposition asks for no nominative: the word is another case of the same form
            # («пришёл в Отюкен»), or stands by itself («у кого живёт Маша»)
            if token.index and tokens[token.index - 1].part_of_speech == "preposition":
                case = "accusative"
            else:
                preposition = None
        role = _READER_ROLE.get(token.semantic_role)
        if token.lemma in _RUSSIAN_ASKS:
            role = asked = _RUSSIAN_ASKS[token.lemma]
        elif token.lemma in {"кто", "что"} and "?" in line:
            role = "what" if (preposition, case) == (None, "accusative") else (
                _RUSSIAN_SHOWS.get((preposition, case)) or (
                    "who" if token.lemma == "кто" else "what"))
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
        place = place_in(DEFAULT_MORPHOLOGY.parse_word(token.surface)) if (
            token.part_of_speech == "adverb") else None
        said.append((place, "at") if place else (token.lemma, role))
        nominative.append(case == "nominative")
    state = not any(role == "doing" for _, role in said) and _find_state(said, nominative)
    return (Telling(tuple(said), any(c.negated for c in structure.clauses), tense, asked, state),
            tuple(t for t in tokens if _spoken(t.surface)))


def _find_state(said: list[tuple[str, str | None]], nominative: list[bool]) -> bool:
    """A Russian line with no verb says what someone is by two words in the nominative: puts the
    first noun as «who» and the last word as the doing, in place."""
    named = [i for i, (_, role) in enumerate(said) if role in {None, "who"} and nominative[i]]
    # («этот нож тупой»: the last word may read as another case, but it has no noun to describe)
    last = len(said) - 1
    while last > 0 and said[last][1] in {"how", "small"}:
        last -= 1  # («он не дорогой особо»)
    if not named or named[0] >= last or not (
            said[last][1] == "kind" or nominative[last] and said[last][1] in {None, "who"}):
        return False
    said[named[0]] = (said[named[0]][0], "who")
    said[last] = (said[last][0], "doing")
    return all(role is not None for _, role in said)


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


def _match(lines: list[_Line], tellings: list[Telling], frequent: set[str], forms: _Forms
           ) -> list[tuple[int, int, str, float]]:
    """Which word of a line says which word of its telling, found by going round: words that keep
    meeting are likely the same, words with the same marks likely have the same role. Fills each
    line's labels (role, sureness) and returns what each word said: (line, place, concept,
    sureness)."""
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
            shown.append((forms.family[word], marks))
        # a word the reader gave no role still takes its match, so nobody else is given it
        seen.append(([(c, r or "?") for c, r in telling.words] + [(_NOTHING, _NOTHING)], shown))
    chance: Counter = Counter(m for _, shown in seen for _, marks in shown for m in marks)
    total = sum(len(shown) for _, shown in seen)
    says: dict = {}
    shows: dict = {}
    found = []
    for turn in range(_ROUNDS):
        pair, concept, mark, role = Counter(), Counter(), Counter(), Counter()
        form: Counter = Counter()
        found = []
        for sources, shown in seen:
            table = np.ones((len(shown), len(sources)))
            table[:, -1] = _NOTHING_SHARE
            if turn:
                for row, (start, marks) in enumerate(shown):
                    for column, (c, r) in enumerate(sources):
                        shown_by = shows[r]
                        weight = says[c, start] + sum([shown_by[m] for m in marks])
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
                    form[start] += share
                    role[r] += share
                    for m in marks:
                        mark[r, m] += share
        # a word says one concept as much as a concept has one word, so both sides are asked
        says = {(c, f): math.log(
            (v + 0.005) / (concept[c] + 0.05) * (v + 0.005) / (form[f] + 0.05))
                for (c, f), v in pair.items()}
        shows = {r: {m: (_BLEND / 2 if m[0] == "end" else _BLEND) * math.log(
            ((mark[r, m] + 0.9 * chance[m] / total) / (role[r] + 0.9)) / (chance[m] / total))
            for m in chance} for r in role}
    said = []
    for n, (line, (sources, _), table) in enumerate(zip(lines, seen, found, strict=True)):
        line.labels = [None] * len(line.tokens)
        for row, index in enumerate(line.spoken):
            column = int(table[row].argmax())
            role_said, sure = sources[column][1], float(table[row, column])
            if role_said == _NOTHING:
                line.labels[index] = ("small", sure / 2)
            elif role_said != "?":
                line.labels[index] = (role_said, sure)
            if role_said != _NOTHING:
                said.append((n, index, sources[column][0], sure))
    return said


def _alike(one: str, other: str) -> int:
    """How many first letters are the same."""
    return next((n for n, (a, b) in enumerate(zip(one, other, strict=False)) if a != b),
                min(len(one), len(other)))


def _untangled(lines: list[_Line], tellings: list[Telling],
               found: list[tuple[int, int, str, float]], helpers: set[str]
               ) -> list[tuple[int, int, str, float]]:
    """What each word said, after a line where a word said what another word of it nearly always
    says is set right: the concept is left to that word («who»), and the one that is now without
    any is given what nobody else in the line says («write»)."""
    votes: dict = defaultdict(Counter)
    for n, at, concept, sure in found:
        votes[lines[n].tokens[at].casefold()][concept] += sure
    own = {form: c.most_common(1)[0][0] for form, c in votes.items()
           if form not in helpers and c.most_common(1)[0][1] > _AGAIN
           and 2 * c.most_common(1)[0][1] > c.total()}
    said: dict = defaultdict(dict)
    for n, at, concept, sure in found:
        if lines[n].tokens[at].casefold() not in helpers:
            said[n][at] = (concept, sure)
    for n, line in enumerate(lines):
        mine, roles = said[n], dict(tellings[n].words)
        free = []
        for at, (concept, sure) in sorted(mine.items()):
            if own.get(line.tokens[at].casefold()) == concept:
                continue
            owner = next((i for i in line.spoken if i != at and own.get(
                line.tokens[i].casefold()) == concept), None)
            if owner is not None:
                mine[owner] = (concept, sure)
                line.labels[owner] = (roles.get(concept) or "small", sure)
                del mine[at]
                free.append(at)
        told = {c for c, _ in mine.values()}
        left = [c for c, r in tellings[n].words if r not in {None, "small"} and c not in told]
        for at in free:
            line.labels[at] = None
            if len(free) == len(left) == 1:
                mine[at] = (left[0], 1.0)
                line.labels[at] = (roles[left[0]], 1.0)
    return [(n, at, concept, sure)
            for n, words_said in said.items() for at, (concept, sure) in words_said.items()]


def _start(word: str) -> str:
    return word[:4]


class _Forms:
    """Which forms are one word: they begin alike, and what is left of each is nothing or an
    ending of this language («нан», «нанды»; «ішеді», «іштік»). Endings are not given: what many
    different words end with is one."""

    def __init__(self, forms, heard=()) -> None:
        forms = sorted(set(forms))
        known = {*forms, *heard}
        ends: Counter = Counter(form[-size:] for form in known for size in range(1, 5)
                                if len(form) > size + 1)
        least = max(3, len(known) // 200)
        self._ends = {end for end, n in ends.items() if n >= least} | {""}
        # an ending met on a word that was also met without it: it surely is one
        self._joined = {form[len(word):] for form in known for word in (
            form[:-size] for size in range(1, 5)) if len(word) > 1 and word in known} | {""}
        parent = {form: form for form in forms}

        def top(form: str) -> str:
            while parent[form] != form:
                form = parent[form]
            return form

        for form in forms:
            nearest = max(((self.shared(form, other), other) for other in forms
                           if other != form), default=(0, ""))
            if nearest[0]:
                parent[top(form)] = top(nearest[1])
        self.family = {form: top(form) for form in forms}

    def _ending(self, rest: str) -> bool:
        return rest in self._ends or any(
            rest[:cut] in self._ends and rest[cut:] in self._ends for cut in range(1, len(rest)))

    def shared(self, one: str, other: str, *, short: bool = False) -> int:
        """How many first letters two forms of one word share; 0 where they are two words.
        ``short``: two letters are enough, where something else says the words are alike."""
        size = 0
        for a, b in zip(one, other, strict=False):
            if a != b:
                break
            size += 1
        rests = one[size:], other[size:]
        # a short beginning is a word when it is said so by itself («үй», «үйде»), or when what
        # follows it is more than one letter in both («көр-ді», «көр-еді», not «бал-а», «бал-ық»)
        if size < 2 or not short and all(rests) and (
                size == 2 or size == 3 and min(map(len, rests)) < 2):
            return 0
        if size == 2 and not short and not all(rest in self._joined for rest in rests):
            return 0  # («an» is no beginning of «anna», nor «to» of «tom»)
        return size if all(self._ending(rest) for rest in rests) else 0


def _leading(tokens: list[str], index: int, frequent: set[str]) -> str:
    """The frequent word that opens the run right before this one («in the big» yard: «in»)."""
    lead = ""
    for back in range(index - 1, max(-1, index - 4), -1):
        if tokens[back].casefold() not in frequent:
            break
        lead = tokens[back].casefold()
    return lead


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
            if hits >= (_OFTEN if m[0] == "begins" else 2) and lean > 0:
                self.cues[m] = (lean, answer)

    def strongest(self, marks: set) -> str | None:
        """By the one mark that says most: «not» is said once, and all else of the line is as in
        any other."""
        met = [self.cues[m] for m in marks if m in self.cues]
        return max(met)[1] if met else self.usual

    def say(self, marks: set) -> str | None:
        met: Counter = Counter()
        for m in marks:
            if m in self.cues:
                lean, answer = self.cues[m]
                met[answer] += lean
        return max(met, key=met.get) if met else self.usual


class LanguageMarks:
    """One language's table: mark → role, with how far each kind of mark is trusted."""

    KINDS = ("end1", "end2", "end3", "prev", "next", "before", "edge", "place", "word", "start",
             "near_end")

    def __init__(self) -> None:
        self.frequent: set[str] = set()
        self.heard: Counter = Counter()  # how often each word was met
        self._bare: dict[str, list[str]] = {}  # with nothing on the letters → as it was met
        self.letters: frozenset[str] = frozenset()  # what those words are written with
        self.pieces = Pieces(whole=True)  # the words it is cut into where nothing parts them
        self.roles_known: list[str] = []
        # a form met in the lesson → the agent's concept it says
        self.means: dict[str, str] = {}
        # the same form → every concept the lesson surely said with it («көреді»: sees, watches)
        self._senses: dict[str, set[str]] = {}
        self.helpers: set[str] = set()  # words of the lesson with no meaning of their own
        self._deeds: set[str] = set()  # the concepts told as a doing
        self._nobody = _NOBODY
        self._not: _Cues | None = None
        self._denies: set[str] = set()  # the concept that turns a line round («не»)
        self._by_word = False  # it is always a word that turns it
        self._little: set[str] = set()  # the concepts that only help others («не»)
        self.states: set[str] = set()  # those of them that are no acts
        self._describe: set[str] = set()  # what is only said of others («добрый»), no thing itself
        self.openings: dict[str, str] = OPENINGS
        # a word that asks → the roles it was met asking for in the lesson
        self._asks: dict[str, set[str]] = {}
        self._takes: Counter = Counter()  # (doing, role) → how often the lesson told them together

    def words(self, line: str) -> list[str]:
        """The words of a line, also of one that is written with nothing between them."""
        said = [self._as_met(word) for word in words(line)]
        if not thought_apart_enabled():
            return said
        out: list[str] = []
        for run in said:
            small = run.casefold()
            if not run[0].isalpha() or small in self.heard or len(small) != len(run) or (
                    self.pieces.whole and len(run) < _RUN):
                out.append(run)
                continue
            at = 0
            for piece in self.pieces.cut(small):
                out.append(run[at:at + len(piece)])
                at += len(piece)
        return out

    def _as_met(self, word: str) -> str:
        """«بِسْمِ» and «بسم»: a word met only with other signs on its letters, or with none, is
        heard as it was met, where all it was met as say one thing."""
        small = word.casefold()
        if small in self.heard or not (met := self._bare.get(bare(small))):
            return word
        if len(met) > 1 and len({self.concept(one) for one in met}) > 1:
            return word
        return max(met, key=lambda one: (self.heard[one], one))

    # learning

    @classmethod
    def learn(cls, pairs, heard=(), *, openings=None) -> LanguageMarks:
        """``pairs``: (a line of the language, what it says as a ``Telling``). ``heard``: more
        lines of it with no meaning told, only to know which words are frequent. ``openings``:
        the concepts of the tellings a question leaves open, where they are not Russian words."""
        self = cls()
        self.openings = OPENINGS if openings is None else openings
        # a line with no doing («имя девочки Айгуль») is not a scene this reader can read yet
        pairs = [(text, t) for text, t in pairs if any(r == "doing" for _, r in t.words)]
        if thought_apart_enabled() and _nothing_parts(pairs):
            runs = [(run.casefold(), [c for c, _ in t.words]) for text, t in pairs
                    for run in words(text) if run[0].isalpha()]
            self.pieces = Pieces.learn([run for run, _ in runs], [told for _, told in runs])
            pairs = [(" ".join(self.words(text)), t) for text, t in pairs]
            heard = [" ".join(self.words(text)) for text in heard]
        lines = [_line(text) for text, _ in pairs]
        tellings = [t for _, t in pairs]
        counts = Counter(t.casefold() for text in (*heard, *(p[0] for p in pairs))
                         for t in words(text) if _spoken(t))
        self.heard = counts
        if not self.pieces.words:
            self.pieces = Pieces(counts, whole=True)
        self.letters = frozenset(c for w in counts for c in w)
        self.frequent = {w for w, n in counts.most_common(_FREQUENT) if n > 2}
        self.forms = _Forms((t.casefold() for line in lines for t in line.tokens if _spoken(t)),
                            counts)
        self._meanings(lines, tellings)
        for line in lines:
            line.labels[:] = [("small", 1.0) if t.casefold() in self.helpers else label
                              for t, label in zip(line.tokens, line.labels, strict=True)]
        for line, telling in zip(lines, tellings, strict=True):
            if telling.state:  # being something is marked otherwise than doing it
                line.labels[:] = [label and (_BEING if label[0] == "doing" else label[0], label[1])
                                  for label in line.labels]
        # what most lines that deny hold and no other does is «not» itself
        denied = [{c for c, _ in t.words} for t in tellings if t.negated]
        self._denies = {c for c, n in Counter(c for told in denied for c in told).items()
                        if 2 * n > len(denied)} - {
            c for t in tellings if not t.negated for c, _ in t.words}
        # where each line that denies holds a word that says it, nothing else says it: that one
        # doing was mostly denied in the lesson is chance
        self._by_word = bool(denied) and all(
            any(self.means.get(w.casefold()) in self._denies for w in line.tokens)
            for line, t in zip(lines, tellings, strict=True) if t.negated)
        self._deeds = {c for t in tellings for c, role in t.words if role == "doing"}
        said_small = {c for t in tellings for c, role in t.words if role == "small"}
        self._little = said_small - {c for t in tellings for c, role in t.words
                                     if role != "small"}
        self.states = {c for t in tellings if t.state for c, role in t.words if role == "doing"}
        self._describe = (self.states | {c for t in tellings for c, role in t.words
                                         if role == "kind"}) - {
            c for t in tellings for c, role in t.words if role in _ONCE or role == "whose"}
        asked: dict = defaultdict(set)
        for line in lines:
            for token, label in zip(line.tokens, line.labels, strict=True):
                if label and self.means.get(token.casefold()) in self.openings:
                    asked[token.casefold()].add(label[0])
        self._asks = dict(asked)
        # how rare such a line is, the lesson shows: of a hundred lines with a doer, a new one
        # hardly has none
        without = sum(all(role != "who" for _, role in t.words) for t in tellings)
        self._nobody = min(_NOBODY, (without + 1) / (len(tellings) + 2))
        self._takes = Counter((deed, role) for telling in tellings for deed, own in telling.words
                              if own == "doing" for _, role in telling.words)
        self._fit_all(lines)
        self._fit_whole(lines, tellings)
        for word in counts:
            self._bare.setdefault(bare(word), []).append(word)
        return self

    def _meanings(self, lines, tellings) -> None:
        """What each word of the lesson means, and the words with no meaning of their own: met
        with a new one in every line, they only help the others («does», «сатып» of «сатып
        алды»)."""
        met = Counter(t.casefold() for line in lines for t in line.tokens if _spoken(t))

        def counted(found) -> dict:
            votes: dict = defaultdict(Counter)
            for n, at, concept, sure in found:
                votes[lines[n].tokens[at].casefold()][concept] += sure
            return votes

        found = _match(lines, tellings, self.frequent, self.forms)
        for form, concepts in counted(found).items():
            best = concepts.most_common(1)[0][1]
            if met[form] >= _OFTEN and best < _STEADY * met[form] and best < max(
                    _AGAIN, _STEADY / 2 * met[form]):
                self.helpers.add(form)
        found = _untangled(lines, tellings, found, self.helpers)
        surely: dict = defaultdict(set)
        for n, at, concept, sure in found:
            if sure > _CERTAIN:
                surely[lines[n].tokens[at].casefold()].add(concept)
        for form, concepts in counted(found).items():
            concept, best = concepts.most_common(1)[0]
            if best > _MEANT * concepts.total():
                self.means[form] = concept
                self._senses[form] = surely[form] | {concept}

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
        if word in self.frequent or word in self.helpers:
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
        self._met = np.zeros(len(self.roles_known))  # how many words had each role
        self._seen: dict = {}
        for n in chosen:
            for index, label in enumerate(lines[n].labels):
                if label is None:
                    continue
                role = self.roles_known.index(label[0])
                self._prior[role] += label[1]
                self._met[role] += label[1]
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

    def _whole_marks(self, tokens: list[str], doing: int | None, state: bool = False
                     ) -> tuple[set, set]:
        """The marks «not» and time can sit in: inside and at the end of the doing, and in the
        frequent words of the line."""
        own = {t.casefold() for t in tokens if (said := self.means.get(t.casefold()))
               and said not in self._little and t.casefold() not in self.helpers}
        # a word with a sense of its own («milk») says neither, however often it was denied
        small = {("word", t.casefold()) for t in tokens
                 if (t.casefold() in self.frequent or t.casefold() in self.helpers)
                 and t.casefold() not in own}
        # a helper keeps its sense in another form («değil», «değilsin»)
        small |= {("word", helper) for t in tokens for helper in self.helpers
                  if self._helping(t) and self.forms.shared(t.casefold(), helper) > 2}
        if doing is None:
            return small, small
        word = tokens[doing].casefold()
        # «not» may be a word of its own («емес», «değil»): any word met only in such lines is
        begins = {("begins", t.casefold()[:4]) for t in tokens
                  if len(t) > 2 and t.casefold() not in own}
        # ... and in the doing itself, where it is one: what someone is holds no «not» in it
        inside = set() if state else {("in", word[a:a + size]) for size in (1, 2, 3)
                                      for a in range(2, len(word) - size + 1)}
        return small | inside | begins, small | {("end", word[-size:]) for size in (1, 2, 3, 4)
                                        if len(word) > size + 1}

    def _fit_whole(self, lines, tellings) -> None:
        negation, time = [], []
        turned: dict = defaultdict(set)  # a doing's form → whether it was denied where it was met
        timed: dict = defaultdict(set)  # … → the times it was told in
        for line, telling in zip(lines, tellings, strict=True):
            doing = next((i for i, label in enumerate(line.labels)
                          if label and label[0] in _VERBAL), None)
            inside, end = self._whole_marks(line.tokens, doing, telling.state)
            negation.append((inside, "not" if telling.negated else "yes"))
            if telling.tense:
                time.append((end, telling.tense))
            # a doing may be told by two words («сатып алды»), and either may be the one read as it
            for token, label in zip(line.tokens, line.labels, strict=True):
                if label and label[0] in _VERBAL and not telling.state:  # (a state holds no «not»)
                    turned[token.casefold()].add(telling.negated)
                    if telling.tense:
                        timed[token.casefold()].add(telling.tense)
        self._not, self._time = _Cues(negation), _Cues(time)
        self._turned = {form: next(iter(ways)) for form, ways in turned.items() if len(ways) == 1}
        self._timed = {form: next(iter(times)) for form, times in timed.items() if len(times) == 1}
        self._put_in = self._what_turns()

    def _what_turns(self) -> set[tuple[str, str]]:
        """What stands in a denied doing where a plain one has something else, or nothing, seen
        on two forms of one doing that are otherwise alike («жеді», «жемеді»: «ме» for nothing;
        «тапты», «таппады»: «пад» for «т»)."""
        found = set()
        for form, denied in self._turned.items():
            for plain, other in self._turned.items():
                if not denied or other or self.means.get(plain) is None or (
                        self.means.get(form) != self.means[plain]):
                    continue
                alike = _alike(form, plain)
                left, right = form[alike:], plain[alike:]
                after = _alike(left[::-1], right[::-1])
                cut, instead = left[:len(left) - after], right[:len(right) - after]
                if alike > 1 and after and 0 < len(cut) <= _LETTERS + 1:
                    found.add((cut, instead))
        return found

    def _is_turned(self, doing: str, marks: set) -> bool:
        """Whether a doing is denied: as its form was met; or as a met one with what turns it put
        in or taken out; or by the mark that says most."""
        word = doing.casefold()
        if word in self._turned:
            return self._turned[word]
        for cut, instead in self._put_in:
            for at in range(2, len(word)):
                for here, there, denied in ((cut, instead, False), (instead, cut, True)):
                    if word.startswith(here, at) and self._turned.get(
                            word[:at] + there + word[at + len(here):]) is denied:
                        return not denied
        if self._put_in:  # a letter beside it says nothing by itself
            marks = {m for m in marks if m[0] != "in" or any(m[1] in cut
                                                             for cut, _ in self._put_in)}
        return self._not.strongest(marks) == "not"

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
        found = [_spoken(t) and self.roles_known[int(self._shares(tokens, i, place).argmax())]
                 in _VERBAL for i, t in enumerate(tokens)]
        # places are counted from the doing itself, not from its helper («does the cat eat»)
        doings = [t for t, yes in zip(tokens, found, strict=True) if yes]
        return [yes and not self._helps(t, doings) for t, yes in zip(tokens, found, strict=True)]

    def roles(self, line: str) -> list[tuple[str, str, float]]:
        """Each word of a line, the role its marks show, and how sure that is."""
        tokens = self.words(line)
        if not self.roles_known:
            return []
        doings = self._doings(tokens)
        deeds = {self.concept(t) for t, yes in zip(tokens, doings, strict=True) if yes}
        result, shares = [], []
        for index, token in enumerate(tokens):
            if _spoken(token):
                share = self._shares(tokens, index, doings)
                asked = self._asks.get(token.casefold()) if "?" in tokens else None
                if asked:
                    # a word that asks keeps asking for what it was met asking for: its place
                    # in the line, which a question turns round, says nothing against that
                    # and of several such, for what this doing takes («live» a place it is in)
                    share = share * [(role in asked) * (0.2 + max(
                        (self._takes[deed, role] for deed in deeds), default=0))
                        for role in self.roles_known]
                    share = share / share.sum()
                if self._only_denies(token):
                    share = share * [0.0 if role in _VERBAL else 1.0 for role in self.roles_known]
                    share = share / share.sum() if share.sum() else self._shares(
                        tokens, index, doings)
                shares.append(share)
                result.append(token)
        agreed = self._agreed(shares)
        if _BEING in self.roles_known:
            being, doing = (self.roles_known.index(r) for r in (_BEING, "doing"))
            top = max(agreed, key=lambda share: share[doing] + share[being], default=None)
            if top is not None and top[being] > top[doing] and {"who", "what"} <= set(
                    self.roles_known):
                # to be something is done to nothing: «кітап жаман» is said of the book
                who, what = self.roles_known.index("who"), self.roles_known.index("what")
                for share in agreed:
                    share[who], share[what] = share[who] + share[what], 0.0
            for share in agreed:
                share[doing], share[being] = share[doing] + share[being], 0.0
        return [(token, self.roles_known[int(share.argmax())], float(share.max()))
                for token, share in zip(result, agreed, strict=True)]

    def _agreed(self, shares: list[np.ndarray]) -> list[np.ndarray]:
        """The roles of a line's words weighed together: a doing has one doer, one thing done
        to, one place…, so a word whose own marks say little is told by what is left."""
        bits = [1 << _ONCE.index(role) if role in _ONCE else 0 for role in self.roles_known]
        size = 1 << len(_ONCE)

        def step(state: np.ndarray, share: np.ndarray, back: bool) -> np.ndarray:
            after = np.zeros(size)
            for bit, chance in zip(bits, share, strict=True):
                for held in range(size):
                    if not held & bit:
                        if back:
                            after[held] += chance * state[held | bit]
                        else:
                            after[held | bit] += chance * state[held]
            return after

        start = np.zeros(size)
        start[0] = 1.0
        ahead = [start]
        for share in shares:
            ahead.append(step(ahead[-1], share, False))
        # a line nobody does anything in is rare
        behind = np.array([1.0 if held & 1 else self._nobody for held in range(size)])
        result: list = []
        for share, before in zip(reversed(shares), reversed(ahead[:-1]), strict=True):
            both = np.array([chance * sum(before[held] * behind[held | bit]
                                          for held in range(size) if not held & bit)
                             for bit, chance in zip(bits, share, strict=True)])
            if not both.sum():
                return shares
            result.append(both / both.sum())
            behind = step(behind, share, True)
        return result[::-1]

    def concept(self, word: str, role: str | None = None) -> str | None:
        """The agent's concept a word says: its own, or that of the lesson's form nearest to it,
        where all forms as near say the same. As a doing it says its sense that is a doing."""
        word = word.casefold()
        concept = self.means.get(word) or self._nearest(word, self.means)
        if concept is None and role == "doing":
            # among the doings alone a shorter beginning is enough («же-ді», «же-йді»)
            concept = self._nearest(word, {form: said for form, said in self.means.items()
                                           if said in self._deeds}, short=True)
        if concept is None:
            # a word that asks is short and takes the endings of what it asks for («не», «нені»)
            asks = {self.means[form] for form in self._asks if form in self.means
                    and word.startswith(form) and len(word) - len(form) in {1, 2}
                    and self.forms._ending(word[len(form):])}
            concept = next(iter(asks)) if len(asks) == 1 else None
        if role == "doing" and concept is not None and concept not in self._deeds:
            deeds = self.senses(word) & self._deeds
            # («sell» is nearer to «seller», but what is done is «sold»)
            return next(iter(deeds)) if len(deeds) == 1 else self._nearest(word, {
                form: said for form, said in self.means.items() if said in self._deeds
            }, short=True) or concept
        return concept

    def _nearest(self, word: str, means: dict[str, str], *, short: bool = False) -> str | None:
        near: dict = defaultdict(set)
        for form, said in means.items():
            near[self.forms.shared(word, form, short=short)].add(said)
        near.pop(0, None)
        best = near.get(max(near, default=0), ())
        return next(iter(best)) if len(best) == 1 else None

    def senses(self, word: str) -> set[str]:
        """Every concept the lesson said with this word in any of its forms: one word of a
        language may stand for two of another."""
        word = word.casefold()
        found = set(self._senses.get(word, ()))
        for form, senses in self._senses.items():
            if self.forms.shared(word, form):
                found |= senses
        return found

    def root(self, word: str, role: str) -> str:
        """A word without the ending that shows its role: the longest one met on two words or
        more of the lesson, nearly always with this role, and on no small part of the words
        that had it: a letter a few of them happen to end with («Данияр») shows nothing."""
        word = word.casefold()
        if role not in self.roles_known:
            return word
        for size in range(_LETTERS, 0, -1):
            counts = self._seen.get((f"end{size}", word[-size:]))
            at = self.roles_known.index(role)
            if counts is not None and len(word) > size + 1 and counts.sum() >= 1.5 and (
                    0.7 * counts.sum() <= counts[at] >= _SHOWS * self._met[at]):
                return word[:-size].rstrip("'’")
        return word

    def foreign(self, word: str) -> bool:
        """Written mostly in letters this language was never met in."""
        spoken = [c for c in word.casefold() if c.isalpha()]
        return 2 * sum(c in self.letters for c in spoken) < len(spoken)

    def clause(self, line: str) -> Clause | None:
        """One simple clause taken apart: the doing and what takes part in it. Nothing where a
        word's role is not sure, or the line has no doing or no doer, or half of it or more is
        written in other letters: a name may be («Марат Minecraft ойнайды»), a line is not."""
        spoken = [w for w in self.words(line) if _spoken(w)]
        if 2 * sum(self.foreign(w) for w in spoken) >= max(len(spoken), 1):
            return None
        found = self.described(line)
        said = [(w, r) for w, r, _ in found if r != "small"]
        doings = [w for w, r in said if r == "doing"]
        doing = self._one_doing(doings)
        if doing is None or any(sure < _SURE for w, r, sure in found if r != "small" and (
                r != "doing" or w == doing)):
            return None
        tokens = self.words(line)
        state, act = self.concept(doing, "doing") in self.states, None
        if state and any(r in {"what", "to", "from"} for _, r in said):
            # to be something is done to nothing: «what does mother cook» is no «mother is a cook»
            acts = self.senses(doing) & self._deeds - self.states
            act = next(iter(acts)) if len(acts) == 1 else None
            state = act is None
        inside, end = self._whole_marks(tokens, tokens.index(doing), state)
        said, kinds = apart(said, doing, state)
        return whole_clause(Clause(
            doing, said, state=state, kinds=kinds, act=act,
            # a word matched to «not» itself says it, however few the lines it was met in
            negated=not self._by_word and (
                self._not.strongest(inside) == "not" if state
                else self._is_turned(doing, inside)) or any(
                w != doing and self.concept(w) in self._denies for w in spoken),
            tense=None if state else self._timed.get(doing.casefold()) or self._time.say(end),
            asking="?" in tokens, sure=min(sure for _, _, sure in found)))

    def _only_denies(self, word: str) -> bool:
        """Whether a word is there to say «not» and says no more («емессің»)."""
        return self._not is not None and len(word) > 2 and self._not.cues.get(
            ("begins", word.casefold()[:4]), (0, ""))[1] == "not" and self.concept(word) is None

    def _helping(self, word: str) -> bool:
        """A helper of the lesson, or another form of one («емес», «емессің»)."""
        word = word.casefold()
        return word in self.helpers or self.concept(word) in self._little or (
            word not in self.means) and any(
            self.forms.shared(word, helper) > 2 for helper in self.helpers)

    def described(self, line: str) -> list[tuple[str, str, float]]:
        """``roles``, and the words that only describe others by what stands after them: before
        the name of a thing they are its kind («добрый врач»), and last in a line where nothing
        is done they are what someone is («врач добрый», «ол ақымақ емес»)."""
        found = [(word, "small", sure) if self._helping(word) else (word, role, sure)
                 for word, role, sure in self.roles(line)]
        known = [self.concept(word, role) for word, role, _ in found]
        done = any(role == "doing" and concept in self._deeds - self.states
                   for (_, role, _), concept in zip(found, known, strict=True))
        after = None  # what stands after a word: «thing», «doing», or nothing yet
        for at in range(len(found) - 1, -1, -1):
            (word, role, sure), concept = found[at], known[at]
            if concept in self._describe:
                if after == "thing":
                    found[at] = (word, "kind", max(sure, _SURE))
                    continue
                if after is None and not done:
                    found = [(w, "small" if r == "doing" else r, s) for w, r, s in found]
                    found[at] = (word, "doing", max(sure, _SURE))
                    after = "doing"
                    continue
            if role != "small":
                # a thing someone is said to be is described like any other («добрый человек»)
                after = "doing" if role == "doing" and concept not in self.states else "thing"
        return found

    def read(self, line: str) -> ClauseThought | None:
        """A simple clause as a thought, in the agent's own concepts where the lesson gave the
        word and by the word's own root where it did not."""
        clause = self.clause(line)
        return clause and scene(clause, self._lexeme, self.openings)

    def _one_doing(self, doings: list[str]) -> str | None:
        """The word that names the doing, where several stand for it («will buy», «жақсы
        көреді»): the one that is not a frequent helper, or the last of those that say one
        concept together."""
        own = [w for w in doings if not self._helps(w, doings)]
        if len({self._lexeme(w, "doing").lemma for w in own}) == 1:
            return own[-1]
        return None

    def _helps(self, word: str, doings: list[str]) -> bool:
        """A word beside a doing that is heard far more often than the doing only helps it."""
        if word.casefold() in self.helpers:
            return True
        if self.concept(word) in self._deeds:
            return False
        rarest = min(self.heard.get(w.casefold(), 0) for w in doings)
        return self.heard.get(word.casefold(), 0) > _HELPER * (rarest + 1)

    def _lexeme(self, word: str, role: str) -> ConceptLexeme:
        lemma = self.concept(word, role) or self.root(word, role)
        return ConceptLexeme(lemma, word, _ROLE_PART.get(role, "noun"))


def apart(said, doing: str, state: bool) -> tuple[tuple, tuple]:
    """What takes part in a doing, and the kinds that stand right before a state."""
    at = [w for w, _ in said].index(doing)
    first = at
    while state and first and said[first - 1][1] == "kind":
        first -= 1
    return (tuple((w, r) for w, r in (*said[:first], *said[at:]) if r != "doing"),
            tuple(w for w, _ in said[first:at]))


def whole_clause(clause: Clause) -> Clause | None:
    """The clause, unless it has no doer or two things in one place."""
    held = Counter(role for _, role in clause.said if role in _ONCE)
    return clause if held["who"] == 1 and max(held.values()) == 1 else None


def scene(clause: Clause, lexeme_of, openings: dict[str, str], place=None
          ) -> ClauseThought | None:
    """A doing and what takes part in it as one thought; the same for every language, Russian
    too. ``lexeme_of(word, role)``: the concept a word says; ``openings``: the concepts a
    question leaves open («где», «кто»); ``place(role, has_what, lexeme)``: how a role is named
    in the thought."""
    place = place or _thought_role
    has_what = any(role == "what" for _, role in clause.said)
    dependencies, owner, kinds, focus = [], (), [], None
    for word, role in clause.said:
        lexeme = lexeme_of(word, role)
        if role == "whose":
            owner = (lexeme,)
            continue
        if role == "kind":
            kinds.append(lexeme)
            continue
        opened = clause.asking and lexeme.lemma in openings
        if opened:
            lexeme = replace(lexeme, surface=lexeme.lemma, part_of_speech=(
                "pronoun" if openings[lexeme.lemma] in {"who", "what"} else "adverb"))
        name, argument = place(role, has_what, lexeme)
        dependencies.append(SemanticDependency(name, replace(
            argument, modifiers=tuple(kinds), postmodifiers=owner)))
        if opened:
            focus = name
        owner, kinds = (), []
    if owner or kinds:
        return None  # a word that belongs to nothing here: the line says more than is read
    done = lexeme_of(clause.doing, "doing")
    if clause.act:
        done = replace(done, lemma=clause.act)
    return ClauseThought(
        predicate=replace(done, features=(
            ("tense", clause.tense),) if clause.tense else ()),
        dependencies=tuple(dependencies), negated=clause.negated,
        clause_kind="question" if clause.asking else "statement", focus_role=focus,
        confidence=clause.sure, semantic_time=SemanticTime(tense=clause.tense))


THINGS = frozenset({"who", "what", "to", "at", "from", "with", "about"})


def falls(
    parts: Sequence[tuple[str | None, bool | None]], state: bool, negated: bool,
) -> tuple[tuple[int, int | None, bool], ...]:
    """On what each word of a clause falls, by the roles alone, so in any language: ``parts`` are
    (role, whether it is someone living; ``None``: not known) in the order said; the answer is
    (the word, what it falls on or ``None`` for the one it is said to, whether «not» turns it
    round).

    What someone is said to be falls on them; what stands before a thing falls on that thing; a
    word that names someone living falls on them; alone in its clause it falls on the hearer."""
    if len(parts) == 1:
        return ((0, None, negated),) if parts[0][1] is not False else ()
    found: dict[int, tuple[int, int | None, bool]] = {}
    who = next((i for i, (role, _) in enumerate(parts) if role == "who"), None)
    said = next((i for i, (role, _) in enumerate(parts) if role == "doing"), None)
    if state and who is not None and said is not None:
        described = said - 1
        while described > who and parts[described][0] == "kind":
            found[described] = (described, who, negated)  # («ты тупой человек»)
            described -= 1
        found[said] = (said, who, negated)
    for i, (role, living) in enumerate(parts):
        if i in found:
            continue
        if role == "kind":
            on = next((j for j in range(i + 1, len(parts)) if parts[j][0] != "kind"), None)
            if on is not None and parts[on][0] in THINGS | {"whose"}:
                found[i] = (i, on, False)
        elif role == "as":  # «назвал меня дебилом»: called so is the one it was done to
            on = next((j for j, (r, _) in enumerate(parts) if r == "what"), None)
            if on is not None:
                found[i] = (i, on, negated)
        elif role != "doing" and living:
            found[i] = (i, i, False)
    return tuple(found[i] for i in sorted(found))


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
