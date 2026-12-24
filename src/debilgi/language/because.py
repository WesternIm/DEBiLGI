"""What may have brought about a thing no cause was told of, put as a question.

«Телефон упал. Телефон не работает.» tells two things, and not that one brought the other. In a
game the agent finds out by doing (``play/causes.py``); in talk it can only ask. So what came
before, and was of the same one, is a hunch of where to look: «Может, потому что телефон упал?» It
is never said as a cause until the person has said yes.

Of two things that came before, the one asked of is what went before such a thing more often with
others («Оля промокла. Оля заболела.»), and less often without it. Where nothing of that is known,
or both did as often, both are named, and the person says which."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, replace

from debilgi.language.productive_nlg import ClauseThought

_TOLD = "they_told:"
_OR = "or_because:"  # the other thing that may have been it, as data
NOT = "no_cause"  # the kind of a record: they said it was not that
MARK = "because"  # the mark of a thought put as what may have been the cause
_THINGS = frozenset({"noun", "pronoun", "proper_noun"})
_SAID = "Может, потому что "
_OR_SAID = " или потому что "


def of(thought: ClauseThought) -> set[str]:
    """Who and what it is told of («у Димы заболел живот»: of Дима and of his stomach)."""
    return {w.lemma for d in thought.dependencies if d.role not in {"manner", "time", "unread"}
            for w in (d.argument.head, *d.argument.postmodifiers) if w.part_of_speech in _THINGS}


def words_of(line: str) -> set[str]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY, deictic_counterpart

    lemmas = {r.lemma for w in line.replace(".", " ").replace(",", " ").split()
              for r in DEFAULT_MORPHOLOGY.parse_word(w.casefold())}
    return lemmas | {deictic_counterpart(x) or x for x in lemmas}


def _came_about(thought: ClauseThought) -> bool:
    """Something that happened, or how one was; no habit and no kind («Дима любит рыбу»)."""
    does = dict(thought.predicate.features)
    if thought.clause_kind != "statement" or any(
            d.role in {"condition", "cause", "content"} for d in thought.dependencies):
        return False
    if thought.predicate.lemma == "быть":
        return any(d.role == "predicate_complement" and d.argument.head.part_of_speech in {
            "adjective", "participle", "adverb"} for d in thought.dependencies)
    return does.get("tense") == "past"


def _alike(one: ClauseThought, other: ClauseThought) -> bool:
    return (one.predicate.lemma, one.negated) == (other.predicate.lemma, other.negated) and (
        one.predicate.lemma != "быть" or _how(one) == _how(other))


def _how(thought: ClauseThought) -> set[str]:
    return {d.argument.head.lemma for d in thought.dependencies
            if d.role == "predicate_complement"}


def hunch(question: ClauseThought, told: Sequence[ClauseThought],
          causes: Iterable[tuple[ClauseThought, ClauseThought]],
          denied: Iterable[tuple[ClauseThought, ClauseThought]] = ()
          ) -> tuple[ClauseThought, ...]:
    """What to ask of: a thing told before it of the same one. First the one people have already
    named as the cause of such a thing; then the one that went before such a thing more often
    with others; two of them where neither did. ``told`` stands in the order it was told in;
    ``causes`` holds what brought what about, by people's own words, ``denied`` what did not."""
    from debilgi.language.semantic_graph import _answered_by

    if question.focus_role != "cause":
        return ()
    what = replace(question, focus_role=None, dependencies=tuple(
        d for d in question.dependencies if d.role != "cause"))
    at = next((i for i in reversed(range(len(told))) if _answered_by(
        what, told[i]) is not None and told[i].negated == what.negated), None)
    if at is None:
        return ()
    whose = of(told[at])
    before = [t for t in reversed(told[:at]) if _came_about(t) and whose & of(t)
              and not _alike(t, told[at])]
    not_it = [cause for cause, effect in denied
              if _alike(effect, told[at]) and of(effect) & whose]
    before = [t for t in before if not any(_alike(t, c) and of(t) & of(c) for c in not_it)]
    known = [cause for cause, effect in causes if _alike(effect, told[at])]
    if (named := next((t for t in before if any(_alike(t, c) for c in known)), None)) is not None:
        return (named,)
    went = [_went_before(t, told[at], told, whose) for t in before]
    likely = [t for t, often in zip(before, went, strict=True) if often == max(went)]
    return tuple(reversed(likely[:2]))


def _went_before(one: ClauseThought, effect: ClauseThought, told: Sequence[ClauseThought],
                 whose: set[str]) -> float:
    """How often such a thing was told of others before such an ``effect``, of all the times it
    was told of them; an even chance where it never was."""
    times = followed = 0
    for i, t in enumerate(told):
        if _same_event(t, one) and not whose & of(t):
            times += 1
            followed += any(_alike(x, effect) and of(x) & of(t) for x in told[i + 1:])
    return (followed + 1) / (times + 2)


def _same_event(one: ClauseThought, other: ClauseThought) -> bool:
    """«Дима съел грибы», «Женя съел грибы», and not «Женя съел суп»."""
    done_to = [{d.argument.head.lemma for d in t.dependencies if d.role == "direct_object"}
               for t in (one, other)]
    return _alike(one, other) and done_to[0] == done_to[1]


def asks(thoughts: Sequence[ClauseThought], lines: Sequence[str]) -> ClauseThought:
    """``lines``: how they told each, for it to be the cause when they say so."""
    first, *other = thoughts
    return replace(first, clause_kind="question", focus_role=None, evidence=(
        *first.evidence, MARK, *(_TOLD + line for line in lines),
        *(_OR + json.dumps(asdict(t), ensure_ascii=False, sort_keys=True) for t in other)))


def the_other(thought: ClauseThought) -> ClauseThought | None:
    """The second of the two things asked of."""
    from debilgi.language.dialogue_obligations import thought_from_data

    return next((thought_from_data(json.loads(e[len(_OR):]))
                 for e in thought.evidence if e.startswith(_OR)), None)


def as_they_told(evidence: Iterable[str]) -> tuple[str, ...]:
    """«Потому что телефон упал.», of each that was asked of so."""
    from debilgi.language.set_in import _a_name

    lines = [e[len(_TOLD):].strip(" .!") for e in evidence if e.startswith(_TOLD)]
    return tuple(f"Потому что {x if _a_name(x.split()[0]) else x[:1].casefold() + x[1:]}."
                 for x in lines if x)


def picked(text: str, reasons: Sequence[str]) -> str:
    """Which of two reasons a short answer names («Промокла», «Из-за супа»)."""
    said = words_of(text)
    each = [words_of(r.removeprefix("Потому что ")) for r in reasons]
    own = [w - set().union(*(o for o in each if o is not w)) for w in each]
    fits = [r for r, w in zip(reasons, own, strict=True) if w & said]
    return fits[0] if len(fits) == 1 else ""


def asked_in(metadata: Mapping) -> bool:
    """Whether a reply ends in asking of the cause."""
    plan = metadata.get("message_plan")
    return isinstance(plan, Mapping) and MARK in (
        (plan.get("follow_up") or {}).get("evidence") or ())


def denies(text: str, reason: str) -> bool:
    """«Нет, не упал.» of «потому что упал»."""
    return ("не" in _plain(text)) != ("не" in _plain(reason))


def _plain(line: str) -> list[str]:
    return line.casefold().replace(".", " ").replace(",", " ").split()


def bare(thought: ClauseThought) -> ClauseThought | None:
    """The thing itself, of a thought that asks whether it was the cause."""
    return replace(thought, clause_kind="statement", evidence=tuple(
        e for e in thought.evidence if e != MARK and not e.startswith((_TOLD, _OR)))) if (
            MARK in thought.evidence) else None


def said(*each: tuple[str, bool]) -> str:
    """«Телефон упал.» → «Может, потому что телефон упал?». With each, whether it opens with a
    name."""
    return _SAID + _OR_SAID.join(
        (w := words.rstrip(" .!?…"))[:1 if named else 0] + (
            w[1:] if named else w[:1].casefold() + w[1:]) for words, named in each) + "?"


def unsaid(text: str) -> str:
    """The thing itself, of the words that ask of it as of the cause."""
    if not text.startswith(_SAID):
        return text
    rest = text[len(_SAID):].split(_OR_SAID)[0].rstrip(" ?")
    return rest[:1].upper() + rest[1:] + "."
