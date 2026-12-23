"""One web of concepts for all languages: a concept is a node of its own, a word only its name.

«Кошка», «мысық», «cat» and «kedi» are four names of one node. The node has no language: it is
known by what was said of it, so what was told in one language answers a question put in
another, also when neither of the two is Russian and when the node has no Russian name at all.

How a word comes to its node:

- from a lesson: a line of the new language beside a line of any language the web reads already
  (Russian through the agent's own reader, any other through its learned marks);
- by sound: a word nobody explained («Aydos» after «Айдос»); a word that is no name is only
  likely the same then. Which letters of one language
  stand for which of another is learned from the names both have for the same nodes, so there is
  no table of letters here;
- else it gets a node of its own, and stays an unknown word with what was said of it.

Everything lives in memory: nothing is written to the base, and the live chat does not use it.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace

from debilgi.language.marks import (
    OPENINGS,
    Clause,
    LanguageMarks,
    Telling,
    _spoken,
    _thought_role,
    apart,
    falls,
    scene,
    telling_in_russian,
    told_words,
    whole_clause,
    words,
)
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument, ConceptLexeme

RUSSIAN = "ru"
# a word is taken for a known name when it sounds like it this well (the mean log chance of its
# letters), and better than like any other by the margin
_SOUNDS = -1.0
_AHEAD = 0.3
_SAME = 4  # how much likelier a letter is to begin as itself
_NAME_LETTERS = 4  # a shorter word sounds like too many others


class Sounds:
    """Which letters of one language stand for which of another, learned from words that name one
    thing in both. Most such words are not alike at all; those the letters found so far make
    alike teach the next round, so the few names («Лена» / «Lena») teach and the rest drop out."""

    _STEPS = ((1, 1), (1, 0), (0, 1), (1, 2), (2, 1))

    def __init__(self, pairs: Iterable[tuple[str, str]], rounds: int = 12) -> None:
        pairs = sorted({(a, b) for a, b in pairs if len(a) > 2 and len(b) > 2})
        self.stands: dict[tuple[str, str], float] = {}
        self.itself = 0.0  # how often a letter both write stands for itself
        if not pairs:
            return
        # at first only the place in the word is known: names begin and end together, and a
        # letter both languages write rather stands for itself
        near, whole = Counter(), Counter()
        for a, b in pairs:
            for i, x in enumerate(a):
                for j, y in enumerate(b):
                    weight = math.exp(-6 * abs((i + 0.5) / len(a) - (j + 0.5) / len(b)))
                    near[x, y] += weight * (_SAME if x == y else 1)
                    whole[x] += weight
        self.stands = {(x, y): min(n / whole[x], 1.0) for (x, y), n in near.items()}
        for _ in range(rounds):
            alike = sorted((self._walk(a, b) for a, b in pairs), key=lambda w: -w[0])
            seen, whole = Counter(), Counter()
            for _, path in alike[:max(6, len(pairs) // 5)]:
                for x, y in path:
                    seen[x, y] += 1
                    whole[x] += 1
            self.stands = {(x, y): (n + 0.1) / (whole[x] + 1) for (x, y), n in seen.items()}
        letters = {y for _, y in self.stands}
        both = [x for x in {x for x, _ in self.stands} if len(x) == 1 and x in letters]
        if both:
            self.itself = sum(self.stands.get((x, x), 0.0) for x in both) / len(both)

    def _walk(self, a: str, b: str) -> tuple[float, list[tuple[str, str]]]:
        """The likeliest way to say ``a`` as ``b``, letter by letter, and how likely it is."""
        best = {(0, 0): (0.0, None)}
        for i in range(len(a) + 1):
            for j in range(len(b) + 1):
                for di, dj in self._STEPS:
                    before = best.get((i - di, j - dj))
                    if before is None:
                        continue
                    step = (a[i - di:i], b[j - dj:j])
                    unseen = 0.004 if not di * dj else 0.002 if di + dj == 2 else 0.0005
                    if step[0] == step[1]:
                        unseen = max(unseen, self.itself)
                    score = before[0] + math.log(self.stands.get(step, unseen))
                    if (i, j) not in best or score > best[i, j][0]:
                        best[i, j] = (score, step)
        path, i, j = [], len(a), len(b)
        while i or j:
            step = best[i, j][1]
            path.append(step)
            i, j = i - len(step[0]), j - len(step[1])
        return best[len(a), len(b)][0] / max(len(a), len(b), 1), path[::-1]

    def alike(self, a: str, b: str) -> float:
        return self._walk(a, b)[0] if self.stands else -math.inf


@dataclass(frozen=True, slots=True)
class Said:
    """A line put into the web: what it says, and where it came from."""

    thought: ClauseThought
    language: str
    line: str
    senses: dict[str, frozenset[str]]  # each node of it → every node its word there may name
    state: bool = False  # it says what someone is, not what they do
    kinds: tuple[ConceptLexeme, ...] = ()  # ... with what describes that («добрый» человек)
    # a word of it that is no name was taken for a known one by its sound, or most are unknown
    doubt: bool = False


@dataclass(frozen=True, slots=True)
class Landing:
    """One word with a sign and what it is said about."""

    node: str
    sign: float
    on: str  # addressee | speaker | person | thing | unknown
    whom: str | None  # its node; ``None`` for who talks


class ConceptWeb:
    """The nodes, their names in each language, and what was said of them."""

    def __init__(self) -> None:
        self.readers: dict[str, LanguageMarks] = {}
        self.names: dict[str, dict[str, Counter]] = {}  # node → language → its words there
        self.told: list[Said] = []
        self.openings: dict[str, str] = {}  # the nodes a question leaves open → what each asks
        self._nodes: dict[tuple[str, str], str] = {}  # (language, word) → node
        self._sounds: dict[tuple[str, str], Sounds] = {}
        self._by_sound: set[tuple[str, str]] = set()  # (language, word) known by sound alone
        self.signs: dict[str, float] = {}  # node → how good or bad it is to be called so
        self.persons: dict[str, str] = {}  # the nodes of who talks («addressee», «speaker»)
        self.alive: dict[str, bool] = {}  # node → whether it is someone, where that was told
        self._plain: set[str] = set()  # the nodes met with a small first letter: no names
        self._made = 0
        # how Russian told them: (doing or any, node, role) → (preposition, case); (node, role) →
        # one or many
        self._by: dict = defaultdict(Counter)
        self._number: dict = defaultdict(Counter)

    # nodes and their names

    def node(self, language: str, word: str) -> str | None:
        return self._nodes.get((language, word.casefold()))

    def _new(self) -> str:
        self._made += 1
        node = f"c{self._made}"
        self.names[node] = {}
        return node

    def name(self, node: str, language: str, word: str) -> None:
        """One more word for a node."""
        word = word.casefold()
        self._nodes.setdefault((language, word), node)
        self.names[node].setdefault(language, Counter())[word] += 1

    def word(self, node: str, language: str) -> str | None:
        """How a node is called in a language: its shortest word there, the one with the least
        put on its end; ``None`` where the language has no word for it yet."""
        heard = self.names.get(node, {}).get(language)
        return min(heard, key=lambda w: (len(w), -heard[w], w)) if heard else None

    def _sound(self, language: str, other: str) -> Sounds:
        if (language, other) not in self._sounds:
            self._sounds[language, other] = Sounds(
                (self.word(node, language), self.word(node, other))
                for node, names in self.names.items()
                if language in names and other in names and node not in self.openings)
        return self._sounds[language, other]

    def _heard_as(self, language: str, forms: set[str]) -> str | None:
        """The node whose name in another language sounds like this word, if one does and no
        other nearly as well."""
        scores = {}
        for node, names in self.names.items():
            if language in names or node in self.openings:
                continue  # it has a word of its own here
            scores[node] = max((self._sound(other, language).alike(self.word(node, other), form)
                                for other in names for form in forms
                                if len(form) >= _NAME_LETTERS), default=-math.inf)
        best = sorted(scores, key=scores.get, reverse=True)[:2]
        if not best or scores[best[0]] < _SOUNDS or (
                len(best) > 1 and scores[best[0]] - scores[best[1]] < _AHEAD):
            return None
        return best[0]

    def _of(self, language: str, word: str, role: str) -> str:
        """The node a word names; a new one where nothing says which."""
        reader = self.readers.get(language)
        node = reader.concept(word, role) if reader else None
        root = reader.root(word, role) if reader else word.casefold()
        node = node or self.node(language, root) or self.node(language, word)
        if node is None:
            node = self._heard_as(language, {root, word.casefold()})
            if node is None:
                node = self._new()
            elif word[:1].islower() or node in self._plain:
                # «магазин» is no «magazine»: only names keep both the sound and the meaning. A
                # script with no capitals does not say which it is, so nothing speaks against
                self._by_sound.add((language, root))
            self.name(node, language, root)
        return node

    # languages

    def learn_language(self, language: str, pairs: Iterable[tuple[str, str]],
                       teacher: str = RUSSIAN, heard: Iterable[str] = ()) -> None:
        """``pairs``: a line of the new language and the same said in ``teacher``, a language
        the web reads already; ``heard``: lines of the new language with nothing told."""
        pairs = list(pairs)
        lesson = [(line, telling) for line, known in pairs
                  if (telling := self._telling(known, teacher)) is not None]
        for _, known in pairs:
            self._note_plain(known, teacher)
        reader = LanguageMarks.learn(lesson, heard, openings=self.openings)
        for form, node in reader.means.items():
            self.name(node, language, form)
        self.readers[language] = reader
        self._sounds.clear()

    def forget_language(self, language: str) -> None:
        """Take every word of a language away; the nodes stay, with what was said of them."""
        for names in self.names.values():
            names.pop(language, None)
        self._nodes = {key: node for key, node in self._nodes.items() if key[0] != language}
        self._by_sound = {known for known in self._by_sound if known[0] != language}
        self.readers.pop(language, None)
        self._sounds.clear()

    def _telling(self, line: str, language: str) -> Telling | None:
        """What a line says, in nodes: what a lesson of another language starts from."""
        if language == RUSSIAN:
            told, tokens = told_words(line)
            telling = Telling(tuple(
                (self._russian(lemma, role), role) for lemma, role in told.words),
                told.negated, told.tense, told.asked, told.state)
            self._note_said(telling, tokens)
            return telling
        clause = self._clause(line, language)
        if clause is None:
            return None
        asked = None
        said = [(self._of(language, clause.doing, "doing"), "doing")]
        for word, role in clause.said:
            node = self._of(language, word, role)
            said.append((node, role))
            if clause.asking and node in self.openings:
                asked = role
        return Telling(tuple(said), clause.negated, clause.tense, asked, clause.state)

    def _note_said(self, told: Telling, tokens) -> None:
        """How Russian said it: «идёт по земле», «притесняет людей». The bare role («at») and the
        bare lemma («человек») do not hold that, and it is for the mouth to say it so again."""
        deed = next((node for node, role in told.words if role == "doing"), None)
        small = None
        for (node, role), token in zip(told.words, tokens, strict=True):
            if token.part_of_speech == "preposition":
                small = token.lemma
            if token.part_of_speech != "noun":
                continue
            shape = dict(token.grammatical_features)
            if shape.get("number"):
                self._number[node, role][shape["number"]] += 1
            if small and shape.get("case") not in {None, "nominative"}:
                for of in (deed, None):
                    self._by[of, node, role][small, shape["case"]] += 1
            small = None

    def _as_said(self, deed: str, node: str, role: str) -> tuple[str, str] | None:
        """The preposition and the case it was told with, best of all in the same doing."""
        for of in (deed, None):
            told = self._by.get((of, node, role), Counter()) + self._by.get(
                (of, node, None), Counter())
            if told:
                return max(sorted(told), key=told.get)
        return None

    def _place_as_said(self, clause: Clause):
        nodes = {self.word(node, RUSSIAN): node for node, _ in clause.said}

        def place(role: str, has_what: bool, lexeme: ConceptLexeme):
            name, argument = _thought_role(role, has_what, lexeme)
            node = nodes.get(lexeme.lemma)
            if node and argument.preposition and (how := self._as_said(clause.doing, node, role)):
                argument = replace(argument, preposition=how[0], grammatical_case=how[1])
            return name, argument

        return place

    def _many(self, node: str, role: str) -> bool:
        told = self._number.get((node, role)) or sum(
            (n for (one, _), n in self._number.items() if one == node), Counter())
        return told["plural"] > told["singular"]

    def _russian(self, lemma: str, role: str | None) -> str:
        known = self.node(RUSSIAN, lemma)
        node = known or self._of(RUSSIAN, lemma, role or "small")
        if known is None:
            if lemma in OPENINGS:
                self.openings[node] = OPENINGS[lemma]
            if lemma in _TALKERS:
                self.persons[node] = _TALKERS[lemma]
            alive = _alive_in_russian(lemma)
            if alive is not None:
                self.alive.setdefault(node, alive)
        return node

    # what a word does to whoever it is said about

    def weigh(self, language: str, sign_of) -> None:
        """Give the nodes the signs their words have in one language (``sign_of(word)`` → sign
        or ``None``): the words of every other language for them then weigh the same."""
        for node, names in self.names.items():
            signs = [sign for word in names.get(language, ()) if (sign := sign_of(word))]
            if signs:
                self.signs[node] = sum(signs) / len(signs)

    def someone(self, node: str) -> bool | None:
        """Whether a node is someone, not something: told so, or else a name, or else by its
        doings: those that someone does or those that things do. ``None``: nothing says."""
        if node in self.alive:
            return self.alive[node]
        if node not in self._plain:
            return True
        does = {s.thought.predicate.lemma for s in self.told for d in s.thought.dependencies
                if d.role == "subject" and d.argument.head.lemma == node}
        votes = [self.alive[other] for s in self.told if s.thought.predicate.lemma in does
                 for d in s.thought.dependencies
                 if d.role == "subject" and (other := d.argument.head.lemma) in self.alive]
        return sum(votes) * 2 > len(votes) if votes else None

    def landings(self, line: str, language: str) -> tuple[Landing, ...]:
        """Each word of a line that has a sign, and on whom it lands: what someone is said to be
        lands on them, what describes a thing on the thing («тупой нож»), and a word alone on
        the one it is said to. «Not» turns what someone is round."""
        reader = self.readers.get(language)
        said = self.read(line, language)
        state = said is not None and said.state
        parts = [(self._russian(word, role) if reader is None
                  else self._of(language, word, role), role) for word, role in (
            (word, role or "small") for word, role in (
                telling_in_russian(line).words if reader is None
                else ((word, role) for word, role, _ in reader.described(line))))
            if role != "small"]
        if state:
            # (what the line says someone is was settled by reading the whole of it)
            inside = {d.argument.head.lemma for d in said.thought.dependencies
                      if d.role == "subject"}
            parts = [(word, "doing" if word == said.thought.predicate.lemma else
                      "who" if word in inside else role) for word, role in parts]
        found = []
        for at, on, turn in falls(
                [(role, None if len(parts) == 1 else word not in self.persons
                  and self.someone(word)) for word, role in parts],
                state, state and said.thought.negated):
            word, whom = parts[at][0], None if on is None else parts[on][0]
            sign = self.signs.get(word)
            if not sign:
                continue
            someone = whom and self.someone(whom)
            where = "addressee" if whom is None else self.persons.get(whom) or (
                "unknown" if someone is None else "person" if someone else "thing")
            found.append(Landing(word, -sign if turn else sign, where,
                                 None if whom is None or whom in self.persons else whom))
        return tuple(found)

    # reading

    def _note_plain(self, line: str, language: str) -> None:
        """Which of the words of a line, all known by now, are no names."""
        reader = self.readers.get(language)
        spoken = [w for w in (reader.words if reader else words)(line) if _spoken(w)]
        said = ([lemma for lemma, _ in telling_in_russian(line).words]
                if language == RUSSIAN else spoken)
        for word, name in zip(spoken, said, strict=False):
            node = (reader and reader.concept(name)) or self.node(language, name)
            if node and word[:1].islower():
                self._plain.add(node)

    def _clause(self, line: str, language: str) -> Clause | None:
        if language != RUSSIAN:
            reader = self.readers.get(language)
            return reader.clause(line) if reader else None
        told = telling_in_russian(line)
        said = [(lemma, role) for lemma, role in told.words if role != "small"]
        doings = [lemma for lemma, role in said if role == "doing"]
        if len(doings) != 1 or any(role is None for _, role in said):
            return None
        parts, kinds = apart(said, doings[0], told.state)
        return whole_clause(Clause(doings[0], parts, told.negated, told.tense, "?" in words(line),
                                   state=told.state, kinds=kinds))

    def read(self, line: str, language: str) -> Said | None:
        """A line as a thought made of nodes and roles, with no language in it."""
        clause = self._clause(line, language)
        if clause is None or not self._understood(clause, language):
            return None

        reader, senses = self.readers.get(language), {}
        strangers = reader is not None and self._mostly_strange(line, language, reader)

        def lexeme(word: str, role: str) -> ConceptLexeme:
            node = (self._russian(word, role) if reader is None
                    else self._of(language, word, role))
            senses[node] = frozenset({node} | (reader.senses(word) if reader else set()))
            return ConceptLexeme(node, node, _PART.get(role, "noun"))

        thought = scene(clause, lexeme, self.openings, _place)
        self._note_plain(line, language)
        kinds = tuple(lexeme(word, "kind") for word in clause.kinds)
        return thought and Said(thought, language, line, senses, clause.state, kinds, any(
            word in self.names[node].get(language, ()) for node in senses
            for spoken, word in self._by_sound if spoken == language)
            or strangers)

    def _understood(self, clause: Clause, language: str) -> bool:
        """The place of its words alone makes no thought of a line: what is done has to be a word
        known in this language. A line of another language looks like one with every word
        strange («Kýr drekkr vatn» told as Turkish)."""
        reader = self.readers.get(language)
        return reader is None or reader.concept(clause.doing, "doing") is not None or (
            self.node(language, clause.doing) is not None)

    def _mostly_strange(self, line: str, language: str, reader) -> bool:
        """More than half of a line is no word of the language, no name written as one and has no
        ending the language marks a place with: one known word does not make it that language's,
        so what it tells is only likely."""
        parts = reader.described(line)
        written = {w.casefold() for w in reader.words(line) if w[:1].isupper()}
        strange = [w for w, role, _ in parts if role != "small" and w.casefold() not in written
                   and not reader.heard[w.casefold()] and reader.concept(w) is None
                   and self.node(language, w) is None
                   and reader.root(w, role) == w.casefold()]
        return 2 * len(strange) > len(parts)

    def tell(self, line: str, language: str) -> Said | None:
        """Take a line as said; nothing where it is not read."""
        said = self.read(line, language)
        if said is not None and said.thought.clause_kind != "question":
            self.told.append(said)
        return said

    # thinking

    def ask(self, line: str, language: str) -> Answer | None:
        """A question answered from what was told, in whatever language it was told."""
        from debilgi.language.semantic_graph import install_binding, moves_on_records

        asked = self.read(line, language)
        if asked is None or asked.thought.clause_kind != "question":
            return None
        sure = () if asked.doubt else tuple(s.thought for s in self.told if not s.doubt)
        before = install_binding(_Nodes())
        try:
            for guess, facts in ((False, sure), (True, tuple(s.thought for s in self.told)), (
                    # a word of one language may stand for two nodes, and the fact or the
                    # question took the other one
                    True, tuple(bent for s in self.told if (bent := _bent(s, asked))))):
                made = next((thought for kind, thought in moves_on_records(asked.thought, facts)
                             if kind == "answer"), None)
                if made is not None:
                    return Answer(made, next((
                        d.argument.head.lemma for d in made.dependencies
                        if d.role == asked.thought.focus_role), None), guess)
        finally:
            install_binding(before)
        return None

    def say(self, answer: Answer, language: str) -> str | None:
        """An answer in a language: a whole phrase in Russian, which the agent can speak, where
        it has every word of it; else the word asked for, as it was heard there or, where it
        never was, in any language that has it. Yes and no have no word yet: ``None``."""
        from debilgi.language.productive_nlg import realize_thought

        thought = answer.thought
        if language == RUSSIAN and not any(
                d.argument.modifiers or d.argument.postmodifiers for d in thought.dependencies):
            roles = {name: role for role, name in _PLACE.items()}
            clause = Clause(thought.predicate.lemma, tuple(
                (d.argument.head.lemma, roles.get(d.role, d.role)) for d in thought.dependencies),
                thought.negated, thought.semantic_time.tense)
            if all(self.word(node, RUSSIAN) for node in (
                    clause.doing, *(node for node, _ in clause.said))):
                said = realize_thought(scene(clause, lambda node, role: ConceptLexeme(
                    word := self.word(node, RUSSIAN), word, part := _PART.get(role, "noun"),
                    (("number", "plural"),) if part == "noun" and self._many(node, role) else (),
                    ), {}, self._place_as_said(clause)))
                if said:
                    return said[0].text
        if answer.node is None:
            return None
        return self.word(answer.node, language) or next(
            (self.word(answer.node, other) for other in self.names[answer.node]), None)


def _bent(said: Said, asked: Said) -> ClauseThought | None:
    """What was told, with each word that may name what the question names in that place taken
    so; ``None`` where that changes nothing."""
    wanted = {d.role: d.argument.head for d in asked.thought.dependencies
              if d.role != asked.thought.focus_role}

    def taken(own: ConceptLexeme, other: ConceptLexeme | None) -> ConceptLexeme:
        if other is None or not said.senses.get(own.lemma, frozenset()) & (
                asked.senses.get(other.lemma, frozenset())):
            return own
        return replace(own, lemma=other.lemma, surface=other.surface)

    fact = said.thought
    bent = replace(fact, predicate=taken(fact.predicate, asked.thought.predicate),
                   dependencies=tuple(replace(d, argument=replace(d.argument, head=taken(
                       d.argument.head, wanted.get(d.role)))) for d in fact.dependencies))
    return None if bent == fact else bent


@dataclass(frozen=True, slots=True)
class Answer:
    thought: ClauseThought
    node: str | None  # what fills the asked place; ``None`` for yes and no
    guess: bool = False  # it rests on a word of two senses, or one known by its sound alone


class _Nodes:
    """Between thinking and the web: a node is only itself, and says no inner primitive."""

    def same_family(self, a: str, b: str) -> bool:
        return a == b

    def kindred(self, a: str, b: str) -> bool:
        return False

    def means(self, concept: str, primitive: str) -> bool:
        return False


# who talks, in the language the first lesson starts from; the nodes then carry it to the others
_TALKERS = {"ты": "addressee", "вы": "addressee", "я": "speaker", "мы": "speaker"}


def _alive_in_russian(lemma: str) -> bool | None:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    reading = DEFAULT_MORPHOLOGY.best(lemma)
    if reading is None or reading.part_of_speech != "noun":
        return True if lemma in {"он", "она", "они", "кто"} else None
    readings = [r for r in DEFAULT_MORPHOLOGY.parse_word(lemma) if r.part_of_speech == "noun"
                and r.lemma == reading.lemma and r.case == "nominative" and r.number == "singular"
                and r.score >= reading.score / 2]
    alive = {"anim" in r.grammemes for r in readings or [reading]}
    # «каган» stands in the dictionary both as someone and as a thing: its doings tell
    return alive.pop() if len(alive) == 1 else None


_PART = {"doing": "verb", "kind": "adjective", "how": "adverb"}
_PLACE = {"who": "subject", "what": "direct_object", "how": "manner"}


def _place(role: str, has_what: bool, lexeme: ConceptLexeme) -> tuple[str, ConceptArgument]:
    """A role named as itself: no preposition and no case of any language."""
    return _PLACE.get(role, role), ConceptArgument(lexeme)


__all__ = ["RUSSIAN", "Answer", "ConceptWeb", "Said", "Sounds"]
