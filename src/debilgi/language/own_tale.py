"""A tale of his own, made only of what he understood in those he read.

What he read is a row of events; where two tales have the same doing by someone alive, he may
step from the one into the other and go on from there. Those of the second tale are played by
those already in his own, kind for kind, so that one who began goes on to the end. Each line
knows why it stands there: what came before it in what he read."""

import random
from dataclasses import dataclass, replace
from functools import lru_cache


@lru_cache(maxsize=4096)
def _in_words(thought):
    from debilgi.language.productive_nlg import realize_thought

    return realize_thought(thought)


@dataclass(frozen=True)
class Event:
    tale: str
    at: int
    thought: object
    who: object  # (the doer as last named)
    tied: tuple = ()  # (the words that tie another doing to this one, that doing, its line)


@dataclass(frozen=True)
class Line:
    text: str
    event: Event
    stepped: bool  # (from another tale into this one)
    those: frozenset = frozenset()  # (who and what is in it)
    last: bool = False  # (the tale it is of ends with it)


def _features(argument) -> tuple:
    of = dict(argument.head.features)
    return of.get("animacy"), of.get("gender"), of.get("number")


def events(tale: str, told) -> list[Event]:
    """What happened, each with its doer; what was not understood to the end is left out."""
    found, seen = [], []
    for one in told:
        bound = {at: (other, words) for at, other, words in one.ties}
        row = {}
        for at, thought in enumerate(one.thoughts):
            who = next((d.argument for d in thought.dependencies if d.role == "subject"), None)
            if who is None or thought.clause_kind != "statement" or any(
                    d.role == "unread" for d in thought.dependencies) or (
                    {"guess", "loose"} & set(thought.evidence)):
                continue
            if who.head.part_of_speech == "pronoun":
                of = dict(who.head.features)
                who = next((one for one in reversed(seen) if of.get("person") in {None, "third"}
                            and all(dict(one.head.features).get(k) == of.get(k)
                                    for k in ("gender", "number") if of.get(k))), None)
                if who is None:
                    continue
            elif who.head.part_of_speech in {"noun", "proper_noun"}:
                seen = [*seen, who][-6:]
            else:
                continue
            row[at] = Event(tale, 0, thought, who)
        for at, (other, words) in bound.items():
            if at in row and other in row and at != other and not row[at].tied:
                row[other] = replace(row[other], tied=(words, row.pop(at), one.line))
        found += row.values()
    return [replace(event, at=at) for at, event in enumerate(found)]


def best(tales: dict, *, seed: int = 0, drafts: int = 300, before=()) -> list[Line]:
    """Of many drafts, the one that holds together: it comes to an end some tale read came to, it
    is of more than one tale, and its lines are of those already in it, the last one too.
    ``before`` are tales of his told already: one that is half the same is not told again."""
    old = [{line.text for line in one} for one in before]
    def worth(lines: list[Line]) -> float:
        if not 6 <= len(lines) <= 22 or len({line.event.tale for line in lines}) < 2 or not (
                lines[-1].last) or any(
                2 * sum(line.text in one for line in lines) > len(lines) for one in old):
            return 0.0
        seen: set = set()
        known = 0
        for line in lines:
            known += bool(seen & line.those)
            seen |= line.those
        often = max(sorted(seen), key=lambda one: sum(one in line.those for line in lines))
        hero = sum(often in line.those for line in lines) / len(lines)
        return known / len(lines) * (0.5 + hero) * (1.5 if often in lines[-1].those else 1.0) * (
            1.5 if often in lines[0].those | lines[1].those else 1.0)

    each = [compose(tales, seed=seed * drafts + draft, most=40) for draft in range(drafts)]
    return max(each, key=worth) if any(map(worth, each)) else []


def compose(tales: dict, *, seed: int = 0, most: int = 14) -> list[Line]:
    """``tales`` are the events of each tale read, by its name."""
    from debilgi.language.told_text import joined

    chance = random.Random(seed)
    tales = {name: row for name, row in tales.items() if row}
    if not tales:
        return []
    name = chance.choice(sorted(tales))
    at, cast, told, stepped = 0, {}, [], False
    used = set()
    often = chance.choice((0.1, 0.3, 0.5))  # (how lightly he steps over, this time)
    while len(told) < most and at < len(tales[name]):
        event = tales[name][at]
        used.add((name, at))
        played = _played(event, cast)
        said = _in_words(played)
        if said:
            text = said[0].text
            if event.tied and (why := _in_words(_played(event.tied[1], cast))):
                text = joined(why[0].text, event.tied[0], text, event.tied[2])
            if text not in {line.text for line in told}:
                told.append(Line(text, event, stepped, frozenset(
                    d.argument.head.lemma for d in played.dependencies
                    if d.argument.head.part_of_speech in {"noun", "proper_noun"}),
                    at == len(tales[name]) - 1))
        stepped = False
        ways = [(other, other_at + 1) for other, row in sorted(tales.items()) if other != name
                for other_at, one in enumerate(row[:-1])
                if one.thought.predicate.lemma == event.thought.predicate.lemma
                and _features(one.who)[0] == _features(event.who)[0] == "animate"
                and (other, other_at + 1) not in used]
        if ways and chance.random() < often:
            other, at = chance.choice(ways)
            _hand_over(cast, event, tales[other][at - 1])
            name, stepped = other, True
        else:
            at += 1
    return told


def _key(event_tale: str, argument) -> tuple:
    return event_tale, argument.head.lemma


def _hand_over(cast: dict, was: Event, now: Event) -> None:
    """The one who did it in his tale does it on in the other."""
    cast[_key(now.tale, now.who)] = cast.get(_key(was.tale, was.who), was.who)


def _played(event: Event, cast: dict):
    """The thought with those who play in his own tale."""
    def played(dependency):
        argument = event.who if dependency.role == "subject" else dependency.argument
        other = cast.get(_key(event.tale, argument))
        if other is None or _features(other)[1:] != _features(argument)[1:]:
            return replace(dependency, argument=argument)
        return replace(dependency, argument=replace(
            other, preposition=argument.preposition, grammatical_case=argument.grammatical_case))

    return replace(event.thought, dependencies=tuple(
        played(d) for d in event.thought.dependencies))
