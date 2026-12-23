"""Things that change together: «чем больше масса, тем больше сила» (``DEBILGI_THOUGHT_SCALES``).

Such a line tells that one thing hangs on another, and which way: kept as «сила зависит от массы»
with how it does in the place of the manner. When the one is then told to have become more, the
other is taken to have become what was told, through as many such links as were told; when it has
become less, the other way round. That nothing else changed meanwhile is not known, so what is
taken so is a guess; and two causes that pull apart leave nothing to say.

Which way a quality goes is only its own: «выше» against «выше» turned round. Of two qualities
only «больше» and «меньше» are known to be each other's reverse (``scales``), and a verb means a
change of a quality when its root is that quality's («уменьшиться», «потеплеть»).
"""

from __future__ import annotations

from dataclasses import replace

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)
from debilgi.language.scales import _WAY, COMPARATIVE, _Line, _parts, _who, _written_large

HOW = "together"  # the mark of the manner in which one hangs on another
TOGETHER = "rule:together"
_BECOME = "стать"
_MUCH = ("amount", "true")
_SAID = {1: ("большой", "больше"), -1: ("маленький", "меньше")}


# --- reading ---------------------------------------------------------------------------------

def read_together(line, perspective: str = "user") -> tuple[ClauseThought, ...]:
    """«Чем больше масса, тем больше сила», «Масса стала больше (меньше)», «Что стало с током?»:
    a line that says only this, or ``()``."""
    from debilgi.language.structured_utterance import analyze_structured_utterance

    text = (line if isinstance(line, str) else line.text).casefold()
    if not ("чем" in text and "тем" in text or "ста" in text) or len(text) > 160:
        return ()
    structure = analyze_structured_utterance(line) if isinstance(line, str) else line
    large = _written_large(structure)
    found = []
    for tokens, asked in _parts(structure.tokens):
        clause = _Line(tokens, perspective, asked, structure, large)
        thought = _hangs(clause) or _became(clause)
        if thought is None:
            return ()
        found.append(thought)
    return tuple(found)


def _hangs(line: _Line) -> ClauseThought | None:
    words = [line.word(i) for i in range(len(line.tokens))]
    if line.asked or words[:1] != ["чем"] or words.count("чем") != 1 or words.count("тем") != 1:
        return None
    cut = words.index("тем")
    first = _half(line, 1, cut - (words[cut - 1] == ","))
    second = _half(line, cut + 1, len(words))
    if first is None or second is None or _who(first[0]) == _who(second[0]):
        return None
    (on, quality, first_doing), (what, other, doing) = first, second
    how = ConceptArgument(ConceptLexeme(
        f"{quality.surface}/{other.surface}", f"{quality.surface}/{other.surface}", "adverb",
        ((HOW, f"{quality.lemma}/{other.lemma}"), *((("doing", doing),) if doing else ()), *(
            (("first_doing", first_doing),) if first_doing else ()))))
    return line.told(
        ConceptLexeme("зависеть", "зависит", "verb", (("tense", "present"),)),
        (SemanticDependency("subject", what), SemanticDependency(
            "topic", replace(on, preposition="от", grammatical_case="genitive")),
         SemanticDependency("manner", how)), kind="lexical")


def _half(line: _Line, start: int, end: int):
    """«больше масса», «быстрее идёт реакция», «ток меньше» → (thing, quality, doing)."""
    thing = quality = doing = None
    i = start
    while i < end:
        verb = line.reading(i, lambda r: r.part_of_speech == "verb" and "VERB" in r.grammemes)
        if quality is None and (quality := line.compared(i)) is not None:
            i += 1
        elif thing is None and (found := _amount_of(line, i, quality) or line.thing(
                i, "nominative")) is not None and found[1] <= end:
            thing, i = found
        elif doing is None and verb is not None:
            doing, i = line.word(i), i + 1
        else:
            return None
    if thing is None or quality is None or thing.head.part_of_speech != "noun":
        return None
    return thing, quality, doing


def _amount_of(line: _Line, i: int, quality):
    """«больше света», «снега стало больше»: how much of it there is grows, not the thing."""
    found = line.thing(i, "genitive") if quality is not None and quality.lemma in _WAY else None
    return found and (replace(found[0], grammatical_case="nominative", head=replace(
        found[0].head, features=(*found[0].head.features, _MUCH))), found[1])


def _agrees(line: _Line, found) -> bool:
    """«Снега стало больше» is not said of «снега» in the plural."""
    of = dict(found[0].head.features)
    return any(r.lemma == _BECOME and (r.number in {None, of.get("number")}) and (
        r.number == "plural" or not r.gender or of.get("gender") in {None, r.gender})
        for i in range(found[1], len(line.tokens)) for r in line.readings[i])


def _became(line: _Line) -> ClauseThought | None:
    """«Масса (не) стала больше», «Стала ли сила больше?», «Что стало с током?»"""
    asks = line.asked and line.word(0) == "что"
    if asks:
        verb = line.reading(1, lambda r: r.lemma == _BECOME and "VERB" in r.grammemes)
        with_what = line.thing(3, "instrumental") if line.word(2) in {"с", "со"} else None
        if verb is None or with_what is None or with_what[1] != len(line.tokens):
            return None
        return replace(line.told(line.lexeme(1, verb), (
            SemanticDependency("subject", ConceptArgument(ConceptLexeme(
                "что", "что", "pronoun", (("case", "nominative"),)),
                grammatical_case="nominative")),
            SemanticDependency("topic", replace(with_what[0], preposition="с"))),
            kind="lexical"), focus_role="subject")
    # «(Не) стала ли сила больше?»: what is asked about stands first, the rest as in telling
    negated = line.asked and line.word(0) == "не"
    turned = line.asked and line.word(negated + 1) == "ли"
    start, doing = (negated + 2, int(negated)) if turned else (0, None)
    found = line.thing(start, "nominative")
    if found is None or not (turned or _agrees(line, found)):
        found = _amount_of(line, start, line.compared(len(line.tokens) - 1))
    if found is None:
        return None
    thing, i = found
    if doing is None:
        negated = line.word(i) == "не"
        doing = i + negated
        i = doing + 1
    verb = line.reading(doing, lambda r: r.lemma == _BECOME and "VERB" in r.grammemes)
    if verb is None or line.compared(i) is None or i + 1 != len(line.tokens):
        return None
    return line.told(line.lexeme(doing, verb), (
        SemanticDependency("subject", thing), SemanticDependency(
            "predicate_complement", ConceptArgument(line.compared(i),
                                                    grammatical_case="nominative"))), negated)


# --- what follows ----------------------------------------------------------------------------

def _places(thought: ClauseThought) -> dict:
    return {d.role: d.argument for d in thought.dependencies}


def _turned(quality: str) -> tuple[str, int]:
    """«меньше» is «больше» turned round."""
    way = _WAY.get(quality, 1)
    return ("большой", way) if quality in _WAY else (quality, way)


def _link(thought: ClauseThought):
    """(on what, its quality, what, its quality, one way or turned round, the words for the two
    last) of a line «чем … тем»."""
    held = _places(thought)
    how = held.get("manner")
    told = dict(how.head.features).get(HOW) if how is not None else None
    if (told is None or thought.negated or thought.clause_kind != "statement"
            or not {"subject", "topic"} <= set(held)):
        return None
    (one, way), (other, back) = (_turned(q) for q in told.split("/"))
    return _who(held["topic"]), one, _who(held["subject"]), other, way * back, (
        held["subject"], how.head.surface.split("/")[1])


def _change(thought: ClauseThought):
    """(what, quality, which way) of a thing told or asked to have become more or less so."""
    held = _places(thought)
    if "subject" not in held:
        return None
    what = held.get("predicate_complement")
    if thought.predicate.lemma == _BECOME and set(held) == {"subject", "predicate_complement"} and (
            COMPARATIVE in what.head.features):
        return (_who(held["subject"]), *_turned(what.head.lemma))
    if set(held) == {"subject"} and (quality := _quality_of(thought.predicate.lemma)):
        return (_who(held["subject"]), *_turned(quality))
    return None


def changes(thought: ClauseThought) -> bool:
    """Whether it tells that a thing became more or less, and nothing else."""
    told = _change(thought)
    return told is not None and told[1] == "большой"


_BEFORE = ("у", "по", "с", "о", "за", "раз", "рас", "вы", "")
_AFTER = ("иться", "еть", "аться", "ать")  # what becomes so itself, not what makes another so


def _quality_of(verb: str) -> str | None:
    """The quality a verb tells a change of, by their common root: «уменьшиться» is to become
    «меньше», «потеплеть» «теплее»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    for before in _BEFORE:
        for after in _AFTER:
            if not (verb.startswith(before) and verb.endswith(after)):
                continue
            root = verb[len(before):len(verb) - len(after)]
            if len(root) < 4 or root.endswith(("ов", "ев")):  # («рисовать»: no quality of rice)
                continue
            for form in (root + "е", root + "ее"):  # «меньше», «теплее», «больше»
                for r in DEFAULT_MORPHOLOGY.parse_word(form):
                    if r.is_known and "COMP" in r.grammemes and r.corrected_form is None:
                        return r.lemma
            # «увеличиться»: «велик», which is «большой» in its short form
            if root.endswith("ч") and any(
                    r.lemma in {"великий", "большой"} and "ADJS" in r.grammemes
                    for r in DEFAULT_MORPHOLOGY.parse_word(root[:-1] + "к")):
                return "большой"
    return None


def follows(question: ClauseThought, facts) -> ClauseThought | None:
    """What has become of the thing asked of: as it was told, else, as a guess, by what hangs on
    what and what was told to have changed; or ``None``."""
    from debilgi.language.semantic_graph import proposition_key

    if question.clause_kind != "question":
        return None
    held = _places(question)
    open_ = question.focus_role == "subject" and question.predicate.lemma == _BECOME and (
        held.get("topic") is not None and held["topic"].preposition == "с")
    asked = None if open_ else _change(question)
    if not open_ and (asked is None or question.focus_role is not None):
        return None
    wanted = _who(held["topic"]) if open_ else asked[0]
    links = [(link, f) for f in facts if (link := _link(f)) is not None]
    now: dict = {}
    for f in facts:  # the later word of the same thing stands
        if f.clause_kind == "statement" and (told := _change(f)) is not None:
            if f.negated:
                now.pop(told[:2], None)
            else:
                now[told[:2]] = (told[2], (f,), f)
    told_itself = {k for k in now if k[0] == wanted}
    if told_itself:
        if not open_ or len(told_itself) > 1:
            return None  # what was told of it needs no such way round
        _, used, source = now[told_itself.pop()]
        return replace(source, evidence=(f"answer_on:{proposition_key(source)!r}",))
    reached, frontier = dict(now), list(now)
    apart: set = set()
    names = {}
    while frontier:
        at = frontier.pop(0)
        way, used, source = reached[at]
        for (on, one, what, other, turn, name), f in links:
            to = (what, other)
            if (on, one) != at or f in used:
                continue
            names[to] = name
            if to in now:
                continue
            if to in reached:
                if reached[to][0] != way * turn:
                    apart.add(to)
                continue
            reached[to] = (way * turn, (*used, f), source)
            frontier.append(to)
    fit = [k for k in reached if k[0] == wanted and k not in now and (
        open_ or k[1] == asked[1])]
    if len(fit) != 1 or apart:
        return None
    (_, quality), (way, used, source) = fit[0], reached[fit[0]]
    return _made(question, *names[fit[0]], quality, way, used, source, asked)


def _made(question, name, word, quality, way, used, source, asked) -> ClauseThought:
    from debilgi.language.semantic_graph import proposition_key

    evidence = (TOGETHER, "guess", *(f"answer_on:{proposition_key(f)!r}" for f in used))
    confidence = round(min(f.confidence for f in used) * 0.5, 3)
    if asked is not None and asked[2] == way:
        return replace(question, clause_kind="statement", focus_role=None, negated=False,
                       response_polarity=None, evidence=evidence, confidence=confidence)
    lemma, word = _SAID[way] if quality == "большой" else (quality, word)
    tense = dict(source.predicate.features).get("tense", "past")
    predicate = question.predicate if question.predicate.lemma == _BECOME else ConceptLexeme(
        _BECOME, _BECOME, "verb", (("tense", tense),))
    return replace(
        question, clause_kind="statement", focus_role=None, response_polarity=None,
        negated=way < 0 and quality != "большой", predicate=predicate, predicate_class="copular",
        dependencies=(
            SemanticDependency("subject", replace(name, preposition=None,
                                                  grammatical_case="nominative")),
            SemanticDependency("predicate_complement", ConceptArgument(
                ConceptLexeme(lemma, word, "adjective", (COMPARATIVE,)),
                grammatical_case="nominative"))),
        evidence=evidence, confidence=confidence)


# --- said ------------------------------------------------------------------------------------

def said(thought: ClauseThought) -> str | None:
    """«Чем больше масса, тем больше сила», «Ток стал меньше» without the closing mark, or
    ``None`` when it is another thought."""
    from debilgi.config import thought_scales_enabled
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.productive_nlg import realize_argument

    if not thought_scales_enabled():
        return None
    held = _places(thought)

    def named(argument) -> str:
        much = _MUCH in argument.head.features
        return realize_argument(
            replace(argument, preposition=None, grammatical_case=(
                "genitive" if much else "nominative")),
            role="topic" if much else "subject")

    if thought.predicate.lemma == "зависеть" and set(held) == {"subject", "topic", "manner"} and (
            HOW in dict(held["manner"].head.features)):
        one, other = held["manner"].head.surface.split("/")
        of = dict(held["manner"].head.features)
        return " ".join(w for w in (
            "чем", one, of.get("first_doing"), named(held["topic"]) + ",", "тем", other,
            of.get("doing"), named(held["subject"])) if w)
    if thought.predicate.lemma == _BECOME and set(held) == {"subject", "predicate_complement"} and (
            COMPARATIVE in held["predicate_complement"].head.features):
        thing, quality = held["subject"], held["predicate_complement"].head
        of = dict(thing.head.features)
        tense = dict(thought.predicate.features).get("tense", "past")
        if _MUCH in thing.head.features:
            of = {}  # «света стало больше»
        many = of.get("number") == "plural"
        verb = DEFAULT_MORPHOLOGY.inflect(
            _BECOME, tense=tense, number="plural" if many else "singular",
            **({"person": "third"} if tense == "future" else {} if many else {
                "gender": of.get("gender") or "neuter"}))
        return " ".join((named(thing), *(("не",) if thought.negated else ()), verb,
                         quality.surface)) if verb else None
    return None


def says_it(thought: ClauseThought, text: str) -> bool:
    """The words read back are the very thought («Чем больше масса, тем больше сила.»)."""
    from debilgi.language.semantic_graph import proposition_key

    if said(thought) is None:
        return False
    heard = read_together(text.split(", ", 1)[1] if "guess" in thought.evidence and ", " in text
                          else text, "self")
    return len(heard) == 1 and heard[0].clause_kind == thought.clause_kind and (
        proposition_key(heard[0]) == proposition_key(thought))
