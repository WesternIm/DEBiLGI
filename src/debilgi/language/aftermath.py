"""What a doing leaves behind it (``DEBILGI_THOUGHT_APPLY``): «Мария пошла в сад» → «Мария в саду».

Nothing about moving or taking is written here. A lesson of small told cases gives lines and what is
so after them; which of the things in the line comes where in what follows, and with which small
word, is seen from the cases. A way of telling (the same places filled in the same forms) that goes
one way with every doing it was met with is taken to go so with a new one, as a guess. Where it goes
differently with different doings («посмотрел в окно» leaves no one in the window), each is known
by its own cases only. With no lesson nothing follows.
"""

from __future__ import annotations

import os
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from debilgi.language import morphology, thinking
from debilgi.language.function_words import SAYS_WHERE
from debilgi.language.morphology import DEFAULT_MORPHOLOGY, RussianMorphology
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    SemanticDependency,
    serves_as_heard,
)

ENV_LESSON = "DEBILGI_AFTERMATH_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_LIKE = 0.5  # so near in use, by a trial that left each known doing out in turn
_ENOUGH = 3  # so many different doings that all go one way speak for a new one
# they may stand by any doing and are looked at only where a case hangs on them
_BESIDES = frozenset({"manner", "time", "frequency", "degree", "topic", "indirect_object"})
_NOTHING = None
_OPEN = object()
FOLLOWS = "follows"
ALONG = "along"  # it is there only because the one who has it is


# The fixed who_saw lesson repeatedly realizes the same intermediate forms.
# Reuse ONLY those deterministic primitive operations inside that invocation;
# no user response, scene, proof, observer state or parsed reading is retained.
_INFLECT_IMPL = RussianMorphology.inflect
_CHANGED_IMPL = RussianMorphology._changed_like_known_ones
_NORMALIZE_IMPL = morphology.normalize_word
# Only this native initialized analyzer and its original configuration were
# reviewed as deterministic. Another instance of the same class may contain
# stateful custom units or overridden lexeme/inflection methods.
_TRUSTED_ANALYZER = DEFAULT_MORPHOLOGY._analyzer
_ANALYZER_TYPE = type(_TRUSTED_ANALYZER)
_ANALYZER_PARSE = getattr(_ANALYZER_TYPE, "parse", None)
_ANALYZER_KNOWS = getattr(_ANALYZER_TYPE, "word_is_known", None)
_ANALYZER_INFLECT = getattr(_ANALYZER_TYPE, "_inflect", None)
_ANALYZER_LEXEME = getattr(_ANALYZER_TYPE, "get_lexeme", None)
_TRUSTED_ANALYZER_PARTS = (() if _TRUSTED_ANALYZER is None else
    (_TRUSTED_ANALYZER.dictionary, _TRUSTED_ANALYZER.prob_estimator,
     _TRUSTED_ANALYZER.char_substitutes, _TRUSTED_ANALYZER._result_type, _TRUSTED_ANALYZER.TagClass))
_TRUSTED_ANALYZER_UNITS = () if _TRUSTED_ANALYZER is None else tuple(_TRUSTED_ANALYZER._units)
_MAX_LESSON_FORMS = 4096


class _LessonInflections:
    def __init__(self):
        self.kept = {}
        self.state = None
        self.requests = self.hits = self.misses = self.bypasses = self.invalidations = 0
        self.peak_entries = 0
        self.active = True

    @staticmethod
    def _state():
        from debilgi.config import thought_loose_enabled, thought_whole_line_enabled

        morpher = DEFAULT_MORPHOLOGY
        # Unexpected replacement/monkeypatch/custom analyzer is not covered by
        # the inspected pure implementation. Do its real work, never memoize.
        if (type(morpher) is not RussianMorphology
                or getattr(morpher.inflect, "__func__", None) is not _INFLECT_IMPL
                or getattr(morpher._changed_like_known_ones, "__func__", None) is not _CHANGED_IMPL
                or morphology.normalize_word is not _NORMALIZE_IMPL):
            return None
        analyzer = morpher._analyzer
        if analyzer is not None and (
                analyzer is not _TRUSTED_ANALYZER or type(analyzer) is not _ANALYZER_TYPE
                or getattr(analyzer.parse, "__func__", None) is not _ANALYZER_PARSE
                or getattr(analyzer.word_is_known, "__func__", None) is not _ANALYZER_KNOWS
                or getattr(analyzer._inflect, "__func__", None) is not _ANALYZER_INFLECT
                or getattr(analyzer.get_lexeme, "__func__", None) is not _ANALYZER_LEXEME):
            return None
        # The analyzer itself is a shared read-only dictionary in DEBiLGI.
        # Also retain identities of its implementation parts and ordered units
        # so a replacement/reconfiguration within one lesson is not a hit.
        parts = () if analyzer is None else (analyzer.dictionary, analyzer.prob_estimator,
                                             analyzer.char_substitutes, analyzer._result_type, analyzer.TagClass)
        units = () if analyzer is None else tuple(analyzer._units)
        if analyzer is not None and (
                len(parts) != len(_TRUSTED_ANALYZER_PARTS)
                or any(a is not b for a,b in zip(parts, _TRUSTED_ANALYZER_PARTS))
                or len(units) != len(_TRUSTED_ANALYZER_UNITS)
                or any(a[0] is not b[0] or a[1] != b[1] for a,b in zip(units, _TRUSTED_ANALYZER_UNITS))):
            return None
        return (morpher, analyzer, (thought_loose_enabled(), thought_whole_line_enabled()),
                parts, units)

    @staticmethod
    def _same_state(one, other):
        return (one is not None and other is not None and one[0] is other[0]
                and one[1] is other[1] and one[2] == other[2]
                and len(one[3]) == len(other[3])
                and all(a is b for a, b in zip(one[3], other[3]))
                and len(one[4]) == len(other[4])
                and all(a[0] is b[0] and a[1] == b[1] for a, b in zip(one[4], other[4])))

    @staticmethod
    def _key(word, features):
        if type(word) is not str or any(type(k) is not str or type(v) is not str
                                      for k, v in features.items()):
            return None
        # Preserve raw spelling, case, and submitted argument order; include
        # the actually selected grammar-map entries, even if those mutable
        # dictionaries are modified by a test or caller during the lesson.
        translations = tuple((morphology.CASE_GRAMMEMES if k == "case" else
                              morphology.FEATURE_GRAMMEMES).get(v.casefold(), v.casefold())
                             for k, v in features.items())
        if any(type(x) is not str for x in translations):
            return None
        return word, tuple(features.items()), translations

    def _reset(self, current):
        if self.state is not None or self.kept:
            self.invalidations += 1
        self.kept.clear()
        self.state = current

    def inflect(self, word, **features):
        self.requests += 1
        # A context copied while learning may outlive its parent. It must not
        # revive the cleared cache, even though native learning is synchronous.
        if not self.active:
            self.bypasses += 1
            return DEFAULT_MORPHOLOGY.inflect(word, **features)
        current = self._state()
        if current is None:
            self.bypasses += 1
            self._reset(None)
            return DEFAULT_MORPHOLOGY.inflect(word, **features)
        key = self._key(word, features)
        if key is None:
            self.bypasses += 1
            self._reset(None)
            return DEFAULT_MORPHOLOGY.inflect(word, **features)
        if not self._same_state(self.state, current):
            self._reset(current)
        if key in self.kept:
            self.hits += 1
            return self.kept[key]
        self.misses += 1
        value = current[0].inflect(word, **features)
        # A changed effective flag, analyzer, implementation, or grammar entry
        # during a computation must not publish an obsolete memo entry.
        after = self._state()
        after_key = self._key(word, features) if self._same_state(current, after) else None
        if not self.active:
            self._reset(None)
        elif not self._same_state(current, after) or key != after_key:
            self._reset(after)
        elif (value is None or type(value) is str) and len(self.kept) < _MAX_LESSON_FORMS:
            self.kept[key] = value
            self.peak_entries = max(self.peak_entries, len(self.kept))
        return value


_LESSON_INFLECTIONS: ContextVar[_LessonInflections | None] = ContextVar(
    "aftermath_lesson_inflections", default=None)


@contextmanager
def _lesson_inflections():
    """Private computation scope of one immutable developer-lesson learning run."""
    memo = _LessonInflections()
    token = _LESSON_INFLECTIONS.set(memo)
    try:
        yield memo
    finally:
        _LESSON_INFLECTIONS.reset(token)
        # Diagnostics may be inspected after learning, but not cached data.
        memo.active = False
        memo.kept.clear()
        memo.state = None


def _inflect(word: str, **features: str) -> str | None:
    memo = _LESSON_INFLECTIONS.get()
    return (DEFAULT_MORPHOLOGY.inflect(word, **features) if memo is None else
            memo.inflect(word, **features))


@dataclass(frozen=True)
class Place:
    """One place of what follows: which thing of the line stands there, and in what form."""

    role: str
    of: str | None  # the role it had in the line; ``None``: a word of its own («дома»)
    preposition: str | None = None  # ``=``: the one it was said with
    case: str | None = None
    word: ConceptArgument | None = field(default=None, compare=False)
    lemma: str = ""


@dataclass(frozen=True)
class After:
    """What follows: a state with its places, or (``undoes``) that what was so is so no more."""

    places: tuple[Place, ...] = ()
    negated: bool = False
    undoes: str | None = None  # the role in the line of whatever it was so of
    maybe: bool = False  # it went so in some cases only: what was so is not known any more
    like: ClauseThought | None = field(default=None, compare=False)


def _case(argument: ConceptArgument) -> str | None:
    return argument.grammatical_case or dict(argument.head.features).get("case")


def _one_word(one: ConceptArgument, other: ConceptArgument) -> bool:
    """«в парк» and «в парке» are of one word, though each alone may be read as another."""
    if one.head.lemma == other.head.lemma:
        return True
    may = [{r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(a.head.surface.casefold())
            if r.part_of_speech == "noun"} for a in (one, other)]
    return bool(may[0] & may[1])


def _said_of(thought: ClauseThought) -> dict[str, ConceptArgument]:
    return {d.role: d.argument for d in thought.dependencies}


def _when(thought: ClauseThought) -> tuple:
    of = dict(thought.predicate.features)
    return of.get("tense"), of.get("aspect")


def _is_state(thought: ClauseThought) -> bool:
    return (thought.predicate.lemma == "быть" and thought.clause_kind == "statement"
            and dict(thought.predicate.features).get("tense", "present") == "present")


def _seen(doing: ClauseThought, state: ClauseThought, before, static=frozenset()
          ) -> tuple[tuple, After] | None:
    """How ``state`` comes of ``doing`` in one case, and the way of telling it comes of."""
    from debilgi.language.semantic_graph import proposition_key

    had, places, hangs_on = _said_of(doing), [], {}
    if state.negated and any(proposition_key(replace(state, negated=False)) == proposition_key(b)
                             for b in before):
        thing = _said_of(state).get("subject")
        of = next((r for r, a in had.items() if thing and _one_word(a, thing)), None)
        return None if of is None else (_way(doing, {}, static), After(undoes=of, negated=True))
    for role, argument in _said_of(state).items():
        of = next((r for r, a in had.items() if _one_word(a, argument)), None)
        if of is None:
            places.append(Place(role, None, word=argument, lemma=argument.head.lemma))
            continue
        same = had[of].preposition == argument.preposition is not None
        stands = same and _case(had[of]) == _case(argument)  # («у подъезда», «в саду»)
        places.append(Place(role, of, "=" if same else argument.preposition,
                            "=" if stands else _case(argument)))
        if had[of].preposition and not stands and (
                not same or _case(argument) != "prepositional"):
            hangs_on[of] = had[of].preposition  # («под стол» → «под столом», not «в стол»)
        elif of in _BESIDES:
            hangs_on[of] = ""
    if any(p.of is None for p in places):  # («домой» → «дома»: it hangs on the very word)
        hangs_on |= {r: a.head.lemma for r, a in had.items()
                     if r != "subject" and r not in {p.of for p in places}}
    return _way(doing, hangs_on, static), After(tuple(sorted(places, key=lambda p: p.role)),
                                        state.negated, like=state)


def _way(doing: ClauseThought, hangs_on: dict[str, str], static=frozenset()) -> tuple:
    """A way of telling: the time of it and its places, with what it hangs on named. A place told
    as things stand somewhere (``static``: «в саду», «у реки», «под столом») is one way."""
    return (_when(doing), tuple(sorted(
        (role, hangs_on.get(role), "there" if role == "location" and (
            a.preposition, _case(a)) in static else _case(a) if (
                a.preposition or role in hangs_on) else None)
        for role, a in _said_of(doing).items() if role not in _BESIDES or role in hangs_on)))


def _ways(doing: ClauseThought, static=frozenset()) -> list[tuple]:
    """Every way of telling a line may be of, the one that hangs on most first."""
    found = [{}]
    for role, a in _said_of(doing).items():
        if role != "subject":
            found += [{**f, role: on} for f in found for on in {
                a.preposition or "", a.head.lemma, *([""] if role in _BESIDES else [])}]
    ways = [_way(doing, f, static) for f in sorted(found, key=len, reverse=True)]
    if "location" in _said_of(doing) and "direct_object" in _said_of(doing):
        # «нашла ключ в саду»: where it was done may be told besides
        ways += _ways(replace(doing, dependencies=tuple(
            d for d in doing.dependencies if d.role != "location")), static)
    return list(dict.fromkeys(ways))


def _in_each_form(doing: ClauseThought) -> list[ClauseThought]:
    """The doing, and as it is when a place whose form is of several cases («зашёл в кафе», «пошла
    в поле») stands in another of them."""
    place = _said_of(doing).get("location")
    if place is None or not place.preposition:
        return [doing]
    lemma, own = place.head.lemma, _case(place)
    others = dict.fromkeys(
        c for r in DEFAULT_MORPHOLOGY.parse_word(place.head.surface.casefold())
        if r.lemma == lemma and (c := r.features().get("case")) in {"accusative", "prepositional"}
        and c != own)
    return [doing, *(replace(doing, dependencies=tuple(
        replace(d, argument=replace(place, grammatical_case=case)) if d.role == "location" else d
        for d in doing.dependencies)) for case in others)]


@dataclass(frozen=True)
class Lesson:
    known: dict  # way of telling → doing → what follows
    shared: dict  # way of telling → what follows whatever the doing, where all went one way
    # ties by which a thing is where another is («мяч у Пети», «Петя в саду»: the ball too)
    along: frozenset = frozenset()
    static: frozenset = frozenset()  # («в», prepositional), («у», genitive): where things stand

    def after(self, doing: ClauseThought, alike=None) -> tuple[After | None, bool] | None:
        """What follows of a doing (``None`` in it: nothing does), and whether that is only a
        guess; ``None`` where no such doing was met."""
        guess = None
        for way in dict.fromkeys(
                w for told in _in_each_form(doing) for w in _ways(told, self.static)):
            by = self.known.get(way)
            if by is None:
                continue
            if doing.predicate.lemma in by:
                follows = by[doing.predicate.lemma]
                return follows, False
            if guess is None and (all_so := self.shared.get(way)) is not None:
                guess = all_so
            if guess is None and alike is not None:
                near = {follows for verb, follows in by.items()
                        if alike(doing.predicate.lemma, verb)}
                guess = near.pop() if len(near) == 1 else None
            if guess is None and (near := _by_use(doing.predicate.lemma, by)) is not None:
                guess = near
        return None if guess is None else (guess, True)

    def stays(self, doing: ClauseThought) -> bool:
        """Whether one was met to be where one was after such a doing as well."""
        return self.known.get(_way(doing, {}, self.static), {}).get(
            doing.predicate.lemma, _OPEN) is _NOTHING

    def puts(self, verb: str) -> bool:
        """Whether what it is done to was met to be at the place told with it afterwards."""
        return any(isinstance(f := by.get(verb), After) and not f.negated and (
            {p.of for p in f.places} == {"direct_object", "location"})
                   for by in self.known.values())


def _by_use(verb: str, known: dict) -> After | None:
    """What is left behind by the two doings people use most like this one, where they agree:
    «поехала в парк» stands among the words «уехала» and «пошла» do."""
    from debilgi.language.heard_forms import company_path

    try:
        used = _used(company_path(), company_path().stat().st_mtime_ns)
    except OSError:
        return None  # no book of what words keep company with
    if verb not in used:
        return None
    near = sorted(((float(used[verb] @ used[other]), other) for other in known
                   if other in used), reverse=True)[:2]
    follows = {known[other] for _, other in near}
    return next(iter(follows)) if (
        len(near) == 2 and sum(n for n, _ in near) / 2 >= _LIKE and len(follows) == 1) else None


@lru_cache(maxsize=2)
def _used(path: Path, _changed: int) -> dict:
    """A doing → the company it keeps in all its forms."""
    from debilgi.language.heard_forms import Company

    company, forms = Company.load(path), defaultdict(list)
    for at, word in enumerate(company.words):
        read = DEFAULT_MORPHOLOGY.best(word)
        if read is not None and read.part_of_speech == "verb":
            forms[read.lemma].append(at)
    found = {verb: company.vectors[at].sum(0) for verb, at in forms.items()}
    return {verb: vector / (float(vector @ vector) ** 0.5 + 1e-9)
            for verb, vector in found.items()}


def learn(cases) -> Lesson:
    """``cases``: (the thoughts of a story, the state asked of, whether it is so after it)."""
    met: dict = defaultdict(lambda: defaultdict(set))
    static = frozenset((a.preposition, _case(a)) for _, state, so in cases if so
                       for role, a in _said_of(state).items()
                       if role == "location" and a.preposition) | frozenset(SAYS_WHERE.items())
    for story, state, so in cases:
        *before, doing = story
        if _tells_of(doing, state) and (
                seen := _seen(doing, state, before, static)) is not None:
            way, follows = seen
            met[way][doing.predicate.lemma].add(follows if so else _NOTHING)
    known = {way: {verb: one for verb, f in by.items() if (one := _agreed(f)) is not _OPEN}
             for way, by in met.items()}
    shared = {}
    for way, by in known.items():
        every = {None if f and f.maybe else f for f in by.values()}
        if len(every) == 1 and len(by) >= _ENOUGH and None not in every:
            shared[way] = next(iter(every))
    found = Lesson(known, shared, static=static)
    ties: dict = defaultdict(set)
    for story, state, so in cases:
        for tie in _gone_along(story, state, found):
            ties[tie].add(so)
    return replace(found, along=frozenset(t for t, went in ties.items() if went == {True}))


def _agreed(found: set):
    """What the cases of one doing told one way come to."""
    if len(found) == 1:
        return next(iter(found))
    ends = found - {_NOTHING}
    # («пошла к двери» and is still at home, «пошла к реке» and is not)
    return replace(*ends, maybe=True) if len(ends) == 1 and next(iter(ends)).undoes else _OPEN


def _tells_of(doing: ClauseThought, state: ClauseThought) -> bool:
    thing = _said_of(state).get("subject")
    return thing is not None and any(_one_word(a, thing) for a in _said_of(doing).values())


def _gone_along(story, state: ClauseThought, known: Lesson) -> list[tuple]:
    """By what tie the thing of ``state`` got its place from another: it is not of the last line,
    it was tied to one that has that very place."""
    thing, place = _parts(state)
    if state.negated or place is None or _tells_of(story[-1], state):
        return []
    stood = [t for t in lived_through(tuple(story), known=known)
             if _whereabouts(t) and not t.negated]
    return [_tie(t) for t in stood if _one_word(_parts(t)[0], thing) for other in stood
            if _one_word(_parts(t)[1], _parts(other)[0])
            and _one_word(_parts(other)[1], place)
            and _parts(other)[1].preposition == place.preposition]


def _parts(state: ClauseThought) -> tuple:
    """(the thing, its place or keeper) of a state."""
    had = _said_of(state)
    return had.get("subject"), next((a for r, a in had.items() if r != "subject"), None)


def _tie(state: ClauseThought) -> tuple:
    return next((r, a.preposition) for r, a in _said_of(state).items() if r != "subject")


def lesson() -> Lesson | None:
    raw = os.environ.get(ENV_LESSON, "").strip()
    path = Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "aftermath.txt"
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> Lesson:
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.unread_parts import sentences_of

    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        story, after = line.split("|")
        so = not after.startswith("?")
        told = [read_thoughts(s, perspective="other") for s in sentences_of(story)]
        state = [replace(t, negated=True) if after.startswith("!") else t
                 for t in read_thoughts(after.lstrip("?! "), perspective="other")]
        if len(state) == 1 and _is_state(state[0]) and all(len(t) == 1 for t in told):
            cases.append(([t for (t,) in told], state[0], so))
    return learn(cases)


def tentative(t: ClauseThought) -> bool:
    return not {"guess", "hypothesis", "imagined", "assumption"}.isdisjoint(t.evidence)


def asserted(t: ClauseThought) -> bool:
    """Eligible to update the shared scene. Signed denials can retract, never add."""
    return (t.clause_kind == "statement"
            and not tentative(t)
            and not any(d.role in {"condition", "unread"} for d in t.dependencies))


def lived_through(facts: tuple[ClauseThought, ...], alike=None,
                  known: Lesson | None = None) -> tuple[ClauseThought, ...]:
    """The facts, in the order told, each doing with what is so after it."""
    from debilgi.language.semantic_graph import proposition_key

    known = known or lesson()
    if known is None:
        return facts
    out: list[ClauseThought] = []
    for fact in facts:
        if not asserted(fact):
            out.append(fact)  # retain the claim for scoped reasoning
            continue
        if _whereabouts(fact) and not fact.negated:  # what is told outweighs what followed
            out = [t for t in out if _whereabouts(t) != _whereabouts(fact)
                   or FOLLOWS not in t.evidence]
        out.append(fact)
        if _whereabouts(fact):  # «Соня взяла книгу. Соня в саду.»: and the book with her
            out = _with_those_along(out, known, (FOLLOWS, "rule:applied"))
        if (fact.clause_kind != "statement" or fact.negated or fact.predicate.lemma == "быть"
                or "guess" in fact.evidence or any(
                    d.role in {"condition", "unread"} for d in fact.dependencies)
                or (found := known.after(fact, alike)) is None and not _done_to(fact, out)):
            continue
        told = fact
        if (found is None or found[1]) and known.puts(fact.predicate.lemma) and (
                (had := _said_of(fact)).keys() >= {"subject", "direct_object"}
                and "location" not in had):
            # «Лена оставила книгу»: where it was done is not told, so it was where she was; and
            # «поставила чашку» leaves it somewhere, but no more with her
            told, found = _done_here(fact, out, known)
            if found is None:
                out = [t for t in out if _whereabouts(t) != had["direct_object"].head.lemma]
                continue
        after, guess = found or (_NOTHING, True)
        if after is _NOTHING:
            if guess:  # what such a doing leaves is not known: what was so of it may be no more
                out = [replace(t, evidence=(*t.evidence, "guess")) if t is not fact
                       and "guess" not in t.evidence and _done_to(fact, (t,)) else t for t in out]
            continue
        marks = (FOLLOWS, "rule:applied", *(("guess",) if guess else ()),
                 f"answer_on:{proposition_key(fact)!r}")
        if after.undoes:
            thing = _said_of(fact).get(after.undoes)
            stood = {}
            ties = {_tie(t)[0] for t in out[:-1] if thing and _whereabouts(t) == thing.head.lemma
                    and not t.negated}
            for t in out[:-1]:
                if ALONG in t.evidence and len(ties) > 1 and _whereabouts(t) == thing.head.lemma:
                    out[out.index(t)] = replace(t, evidence=(*dict.fromkeys(  # left there, maybe
                        (*t.evidence, "guess")),))
                    continue
                if thing and _whereabouts(t) == thing.head.lemma:
                    stood[proposition_key(replace(t, negated=False))] = t
            if after.maybe:
                out = [t for t in out if t not in stood.values()]
                stood = {}
            out += [replace(t, negated=True, evidence=marks) for t in stood.values()
                    if not t.negated]
        elif (state := _made(after, told)) is not None:
            if not state.negated and (thing := _whereabouts(state)) and not (
                    known.stays(fact)):  # («подошёл к окну»: and is in the same room)
                out = [t for t in out if _whereabouts(t) != thing or t.negated]
            out.append(replace(state, evidence=marks if guess or not _is_a_way(state) else (
                *marks[:2], "guess", *marks[2:]), confidence=fact.confidence))
        out = _with_those_along(out, known, marks)
    return tuple(out)


def _is_a_way(state: ClauseThought) -> bool:
    """«Антон пошёл на восток»: which way is told, and whether he is there yet is not."""
    from debilgi.config import thought_scene_enabled

    if not thought_scene_enabled():
        return False
    from debilgi.reckoning import grid

    known = grid.lesson()
    return known is not None and any(d.role == "location" and d.argument.head.lemma in known.way
                                     for d in state.dependencies)


def _done_here(doing: ClauseThought, states, known: Lesson) -> tuple:
    """The doing with the place its doer is known to be at, and what follows of it so told."""
    doer = _said_of(doing)["subject"].head.lemma
    current = None
    for t in states:
        if asserted(t) and _whereabouts(t) == doer and _tie(t)[0] == "location":
            if not t.negated:
                current = t
            elif current and _parts(current)[1] == _parts(t)[1]:
                current = None
    here = _parts(current)[1] if current else None
    if here is None:
        return doing, None
    told = replace(doing, dependencies=(*doing.dependencies, SemanticDependency("location", here)))
    found = known.after(told if here.preposition else replace(told, dependencies=(  # «дома»
        *doing.dependencies, SemanticDependency("location", replace(
            here, preposition="в", grammatical_case="prepositional")))))
    return told, None if found is None or found[1] or found[0] is _NOTHING else (found[0], True)


def _done_to(doing: ClauseThought, states) -> bool:
    """Whether it was done to a thing whose place or keeper is known."""
    had = _said_of(doing).get("direct_object")
    return had is not None and any(_whereabouts(t) == had.head.lemma for t in states)


def _with_those_along(facts: list[ClauseThought], known: Lesson, marks) -> list[ClauseThought]:
    """What is tied to a thing goes where the thing went: the ball is where the one is who has it.
    The place it came to so stays its own when the tie is no more."""
    from debilgi.language.semantic_graph import proposition_key

    stood: dict = {}
    for t in facts:
        if asserted(t) and _whereabouts(t):
            at = (_whereabouts(t), _tie(t)[0])
            if not t.negated:
                stood[at] = t
            elif at in stood and proposition_key(stood[at]) == proposition_key(
                    replace(t, negated=False)):
                del stood[at]
    for (thing, role), state in list(stood.items()):
        if _tie(state) not in known.along:
            continue
        with_whom = stood.get((_parts(state)[1].head.lemma, "location"))
        had = stood.get((thing, "location"))
        if with_whom is None and had is not None and ALONG in had.evidence:
            facts = [t for t in facts if t is not had]  # it went from there with the one who has it
        if with_whom is None or role == "location" or had is not None and (
                _parts(had)[1] == _parts(with_whom)[1]):
            continue
        facts = [t for t in facts if t is not had]
        facts.append(replace(with_whom, dependencies=tuple(
            replace(d, argument=_parts(state)[0]) if d.role == "subject" else d
            for d in with_whom.dependencies), evidence=tuple(dict.fromkeys((
                *marks, ALONG, *(m for t in (state, with_whom) for m in _rests_on(t)),
                # («у Маши кот»: he is hers, which is not to say that he is with her)
                *(() if FOLLOWS in state.evidence else ("guess",)))))))
    return facts


def _rests_on(state: ClauseThought) -> list[str]:
    """The records a state is known by: those it follows from, or the one that told it."""
    from debilgi.language.semantic_graph import proposition_key

    if FOLLOWS not in state.evidence:
        return [f"answer_on:{proposition_key(state)!r}"]
    return [m for m in state.evidence if m == "guess" or m.startswith("answer_on:")]


def _whereabouts(thought: ClauseThought) -> str | None:
    """The thing a thought tells the place or the keeper of."""
    had = _said_of(thought)
    thing = had.get("subject")
    return thing.head.lemma if thing and _is_state(thought) and set(had) in (
        {"subject", "location"}, {"subject", "topic"}) else None


def _made(after: After, fact: ClauseThought) -> ClauseThought | None:
    had, places = _said_of(fact), []
    for place in after.places:
        if place.of is None:
            places.append(SemanticDependency(place.role, place.word))
            continue
        thing = had.get(place.of)
        if thing is None or thing.head.part_of_speech not in {
                "noun", "proper_noun", "pronoun"} and thing.preposition is not None:
            return None
        places.append(SemanticDependency(place.role, _put(thing, place)))
    return replace(after.like, dependencies=tuple(places), negated=after.negated,
                   source_event_id=fact.source_event_id)


def _put(thing: ConceptArgument, place: Place) -> ConceptArgument:
    """The thing in the form of the place it takes («в сад» → «в саду»)."""
    if thing.head.part_of_speech == "adverb":
        return thing  # «дома»
    of = dict(thing.head.features)
    number = of.get("number") or "singular"
    if place.case == "=":
        return thing
    case = place.case or "nominative"

    preposition = thing.preposition if place.preposition == "=" else place.preposition
    if of.get("elided") and preposition:  # («Книгу забрали.»: now it is said, «у кого-то»)
        number = "singular"
        thing = replace(thing, head=replace(thing.head, features=(("number", number),)))

    def form(word):
        if case == "nominative" and serves_as_heard(word, case, number):
            return replace(word, features=tuple(sorted(
                {**dict(word.features), "case": case}.items())))
        said = _inflect(
            word.lemma, case=case, number=number, **(
                {"gender": of["gender"]} if word is not thing.head and number == "singular"
                and of.get("gender") else {}))
        if case == "prepositional" and preposition in {"в", "во", "на"}:  # «в саду», not «в саде»
            other = _inflect(word.lemma, case="dative", number=number)
            may = [r for r in DEFAULT_MORPHOLOGY.parse_word(other or "") if r.lemma == word.lemma]
            here = [r.score for r in may if "loc2" in r.grammemes]
            if here and max(here) >= max(r.score for r in may):  # yet «на столе», not «на столу»
                said = other
        return replace(word, surface=said or word.surface, features=tuple(sorted(
            {**dict(word.features), "case": case}.items())))

    return replace(
        thing, preposition=preposition, grammatical_case=case, head=form(thing.head),
        modifiers=tuple(form(m) if m.part_of_speech in {"adjective", "participle"} else m
                        for m in thing.modifiers))
