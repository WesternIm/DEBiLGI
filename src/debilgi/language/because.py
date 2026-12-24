"""What may have brought about a thing no cause was told of, put as a question.

«Телефон упал. Телефон не работает.» tells two things, and not that one brought the other. In a
game the agent finds out by doing (``play/causes.py``); in talk it can only ask. So what came
before, and was of the same one, is a hunch of where to look: «Может, потому что телефон упал?» It
is never said as a cause until the person has said yes."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace

from debilgi.language.productive_nlg import ClauseThought

_TOLD = "they_told:"
NOT = "no_cause"  # the kind of a record: they said it was not that
MARK = "because"  # the mark of a thought put as what may have been the cause
_THINGS = frozenset({"noun", "pronoun", "proper_noun"})
_SAID = "Может, потому что "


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
          denied: Iterable[tuple[ClauseThought, ClauseThought]] = ()) -> ClauseThought | None:
    """What to ask of: the last thing told before it of the same one, or the one people have
    already named as the cause of such a thing. ``told`` stands in the order it was told in;
    ``causes`` holds what brought what about, by people's own words, ``denied`` what did not."""
    from debilgi.language.semantic_graph import _answered_by

    if question.focus_role != "cause":
        return None
    what = replace(question, focus_role=None, dependencies=tuple(
        d for d in question.dependencies if d.role != "cause"))
    at = next((i for i in reversed(range(len(told))) if _answered_by(
        what, told[i]) is not None and told[i].negated == what.negated), None)
    if at is None:
        return None
    whose = of(told[at])
    before = [t for t in reversed(told[:at]) if _came_about(t) and whose & of(t)
              and not _alike(t, told[at])]
    not_it = [cause for cause, effect in denied
              if _alike(effect, told[at]) and of(effect) & whose]
    before = [t for t in before if not any(_alike(t, c) and of(t) & of(c) for c in not_it)]
    if not before:
        return None
    known = [cause for cause, effect in causes if _alike(effect, told[at])]
    return next((t for t in before if any(_alike(t, c) for c in known)), before[0])


def asks(thought: ClauseThought, line: str) -> ClauseThought:
    """``line``: how they told it, for it to be the cause when they say yes."""
    return replace(thought, clause_kind="question", focus_role=None,
                   evidence=(*thought.evidence, MARK, _TOLD + line))


def as_they_told(evidence: Iterable[str]) -> str:
    """«Потому что телефон упал.», of what was asked of so."""
    from debilgi.language.set_in import _a_name

    line = next((e[len(_TOLD):] for e in evidence if e.startswith(_TOLD)), "").strip(" .!")
    if line and not _a_name(line.split()[0]):
        line = line[:1].casefold() + line[1:]
    return f"Потому что {line}." if line else ""


def asked_in(metadata: Mapping) -> bool:
    """Whether a reply ends in asking of the cause."""
    plan = metadata.get("message_plan")
    return isinstance(plan, Mapping) and MARK in (
        (plan.get("follow_up") or {}).get("evidence") or ())


def bare(thought: ClauseThought) -> ClauseThought | None:
    """The thing itself, of a thought that asks whether it was the cause."""
    return replace(thought, clause_kind="statement", evidence=tuple(
        e for e in thought.evidence if e != MARK and not e.startswith(_TOLD))) if (
            MARK in thought.evidence) else None


def said(words: str, named: bool) -> str:
    """«Телефон упал.» → «Может, потому что телефон упал?»"""
    words = words.rstrip(" .!?…")
    return _SAID + (words if named else words[:1].casefold() + words[1:]) + "?"


def unsaid(text: str) -> str:
    """The thing itself, of the words that ask of it as of the cause."""
    if not text.startswith(_SAID):
        return text
    rest = text[len(_SAID):].rstrip(" ?")
    return rest[:1].upper() + rest[1:] + "."
