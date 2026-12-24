"""Of what kind a quality is («Какого цвета Карлуша?»): «серый» is a colour because people say
«серого цвета». Which qualities go with which kind is learned from talk and kept in the book of
forms (``HeardForms.kinds``); no list of colours or sizes is written here."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import lru_cache
from itertools import pairwise

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ConceptArgument, SemanticDependency

KIND = "of_kind"
_ASKED, _MORE, _SURE = 2, 5.0, 4.0  # times a kind was asked of; how far above chance, how surely
_WORDS = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*|[^\w\s]")
_ENDS = re.compile(r"(?:[оеы]й|[иы]й|[ая]я|[оеиы]е|[ое]го|[ое]му|[иы]м|[ое]м|[уюя]ю|[иы]х|[иы]ми)$")


@lru_cache(maxsize=200_000)
def _first(word: str):
    return DEFAULT_MORPHOLOGY.best(word)


def learn_kinds(lines: Iterable[Sequence[str]]) -> dict[str, list[str]]:
    """Kind → the qualities said of it more often than chance would have it («красного цвета»),
    for the kinds that people ask of («какого цвета»)."""
    asked, with_it, ever = Counter(), defaultdict(Counter), Counter()
    for line in lines:
        for one, other in pairwise(line):
            if len(one) < 4 or len(other) < 3 or not _ENDS.search(one):
                continue
            quality = _first(one)
            if quality is None or quality.part_of_speech != "adjective" and (
                    quality.lemma != "какой"):
                continue
            thing = _first(other)
            if thing is None or thing.part_of_speech != "noun" or not thing.is_known:
                continue
            if quality.lemma == "какой":
                asked[thing.lemma] += 1
            else:
                with_it[thing.lemma][quality.lemma] += 1
                ever[quality.lemma] += 1
    every, found = sum(ever.values()), {}
    for kind, times in asked.items():
        said = with_it[kind]
        here = sum(said.values())
        those = {q: n * math.log(n * every / (here * ever[q])) for q, n in said.items()
                 if n * every > _MORE * here * ever[q]}
        those = {q: sure for q, sure in those.items() if sure > _SURE}
        if times >= _ASKED and those:
            found[kind] = sorted(those, key=lambda q: (-those[q], q))
    return dict(sorted(found.items()))


def qualities_of(kind: str) -> frozenset[str]:
    from debilgi.language.heard_forms import heard

    book = heard()
    return frozenset(book.kinds.get(kind, ())) if book is not None else frozenset()


def _genitive(first: str, second: str) -> tuple[str, str] | None:
    """(quality, kind) of «серого цвета», «какого роста»."""
    for one in DEFAULT_MORPHOLOGY.parse_word(first):
        for other in DEFAULT_MORPHOLOGY.parse_word(second):
            if other.part_of_speech == "noun" and other.is_known and one.case == other.case == (
                    "genitive") and one.number == other.number == "singular" and (
                    one.gender in {None, other.gender}) and (
                    one.part_of_speech == "adjective" or one.lemma == "какой"):
                return one.lemma, other.lemma
    return None


def kind_asked(words: Sequence[str]) -> str | None:
    """«какого цвета» → «цвет», of the kinds people are known to ask of."""
    for one, other in pairwise(words):
        if one.casefold().startswith("как") and (
                found := _genitive(one.casefold(), other.casefold())) is not None and (
                found[0] == "какой" and qualities_of(found[1])):
            return found[1]
    return None


def _of(words: Sequence[str], first: int = 0) -> dict[str, str]:
    """Gender or number that a quality takes beside the thing named last («у Оли сумка»).
    ``first``: which of the words opens the line, and has a capital anyway."""
    for i, word in reversed(list(enumerate(words))):
        name = word[:1].isupper() and i != first  # («Кеша»: no «кеши»)
        here = [r for r in DEFAULT_MORPHOLOGY.parse_word(word.casefold())
                if r.part_of_speech == "noun" and r.case == "nominative" and r.is_known
                and (not name or r.grammemes & {"Name", "Surn", "Geox"})]
        if here:
            return {"number": "plural"} if here[0].number == "plural" else {
                "number": "singular", "gender": here[0].gender or "masculine"}
    return {"number": "singular",
            "gender": "feminine" if words[-1].endswith(("а", "я")) else "masculine"}


def read(line: str, read_rest) -> tuple:
    """«Какого цвета Мурка?» asks what she is like, of one kind of quality; «Мурка серого цвета»
    says what she is like."""
    words = _WORDS.findall(line)
    end = words.pop() if words and words[-1] in ".!?" else "."
    if not 3 <= len(words) <= 5 or not all(w[0].isalpha() for w in words):
        return ()
    if words[0].casefold().startswith("как"):
        found, thing = _genitive(*map(str.casefold, words[:2])), words[2:]
    else:
        found, thing = _genitive(*map(str.casefold, words[-2:])), words[:-2]
    if found is None:
        return ()
    quality, kind = found
    asks = quality == "какой"
    if asks != (thing == words[2:]) or not asks and quality not in qualities_of(kind):
        return ()
    form = DEFAULT_MORPHOLOGY.inflect(quality, case="nominative", **_of(thing, -1 if asks else 0))
    if not form:
        return ()
    rest = " ".join(thing)
    thoughts = read_rest(f"{form.capitalize()} {rest}?" if asks else f"{rest} {form}{end}")
    if len(thoughts) != 1 or thoughts[0].predicate_class != "copular":
        return ()
    if not asks:
        return thoughts
    marked = tuple(replace(d, argument=replace(d.argument, head=replace(
        d.argument.head, features=(*d.argument.head.features, (KIND, kind)))))
        if d.argument.head.lemma == "какой" else d for d in thoughts[0].dependencies)
    return (replace(thoughts[0], dependencies=marked),) if marked != (
        thoughts[0].dependencies) else ()


def asked_of(question) -> str | None:
    """The kind a question asks a quality of."""
    return next((dict(d.argument.head.features).get(KIND) for d in question.dependencies
                 if d.role == question.focus_role), None)


def fits(question, told) -> bool:
    """Whether what was told may answer: a quality of the kind asked of, where one is."""
    kind = asked_of(question)
    return kind is None or any(
        d.role == question.focus_role and d.argument.head.lemma in qualities_of(kind)
        for d in told.dependencies)


def as_named(question, facts):
    """«Какая Кеша?» of one told of as a he: a name nobody knows is asked of in the gender it
    was told in."""
    at = next((i for i, d in enumerate(question.dependencies) if d.role == "subject"), None)
    if at is None or question.predicate_class != "copular":
        return question
    thing = question.dependencies[at].argument
    told = next((d.argument.head for f in facts for d in f.dependencies
                 if d.role == "subject" and d.argument.head.lemma == thing.head.lemma), None)
    if told is None or thing.head.part_of_speech != "noun" or any(
            r.is_known and r.case == "nominative" and r.number == "singular"
            for r in DEFAULT_MORPHOLOGY.parse_word(thing.head.surface.casefold())):
        return question
    gender = dict(told.features).get("gender")
    if not gender or gender == dict(thing.head.features).get("gender"):
        return question
    head = replace(thing.head, features=tuple(sorted({
        **dict(thing.head.features), "gender": gender}.items())))
    return replace(question, dependencies=tuple(
        replace(d, argument=replace(thing, head=head)) if i == at else d
        for i, d in enumerate(question.dependencies)))


def told_beside(question, facts) -> tuple:
    """«У Оли зелёная сумка», asked what the bag is like: the quality told beside a thing in
    another thought, as a thought of its own."""
    from debilgi.language.aftermath import FOLLOWS
    from debilgi.language.semantic_graph import proposition_key

    thing = next((d.argument for d in question.dependencies if d.role == "subject"), None)
    if thing is None or question.focus_role != "predicate_complement" or not any(
            d.role == question.focus_role and d.argument.head.lemma == "какой"
            for d in question.dependencies):
        return ()
    found = []
    for fact in facts:
        if fact.clause_kind != "statement" or fact.negated:
            continue
        for told in fact.dependencies:
            if told.argument.head.lemma != thing.head.lemma or "indefinite" in fact.evidence:
                continue
            for quality in told.argument.modifiers:
                if quality.part_of_speech not in {"adjective", "participle"}:
                    continue
                rest = tuple(d for d in fact.dependencies if d.role == "topic") if (
                    told.role == "subject" and fact.predicate.lemma == "быть") else ()
                found.append(replace(
                    question, clause_kind="statement", focus_role=None, dependencies=(
                        SemanticDependency("subject", replace(thing, modifiers=tuple(
                            m for m in told.argument.modifiers if m.part_of_speech == "pronoun"))),
                        SemanticDependency("predicate_complement", ConceptArgument(
                            quality, grammatical_case="nominative")), *rest),
                    evidence=(FOLLOWS, "rule:applied", f"answer_on:{proposition_key(fact)!r}"),
                    confidence=fact.confidence))
    return tuple(found)


def likeness(question, answers: dict) -> dict:
    """«Какая Мурка?»: what she is like comes before what she is."""
    if not any(d.role == question.focus_role == "predicate_complement"
               and d.argument.head.lemma == "какой" for d in question.dependencies):
        return answers
    return {k: v for k, v in answers.items() if any(
        d.role == question.focus_role and d.argument.head.part_of_speech in {
            "adjective", "participle"} for d in v[0].dependencies)} or answers
