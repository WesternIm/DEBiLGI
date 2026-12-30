"""Project simple user assertions into contrasts relative to the question's open role."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from debilgi import config
from debilgi.language import frames, thinking
from debilgi.language.discernment import Observation, Review, discover, review
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.semantic_graph import read_thoughts
from debilgi.reckoning.measures import _lines, lemma


@dataclass(frozen=True)
class Reading:
    fact: Observation
    who: str
    predicate: str
    surface: str
    speaker: bool


@dataclass(frozen=True)
class Reflection:
    text: str
    reason: str
    basis: Review
    proposed: str | None = None


@lru_cache
def _forms():
    return dict(
        line.split("|", 1)
        for line in _lines(
            Path(__file__).resolve().parents[3] / "scripts/offline/lessons/reflection.txt"
        )
    )


def _read(line, *, question=False):
    thoughts = read_thoughts(line)
    if len(thoughts) != 1:
        return None
    t = thoughts[0]
    if t.clause_kind != ("question" if question else "statement") or t.focus_role == "subject":
        return None
    parts = {d.role: d.argument for d in t.dependencies}
    if (
        len(parts) != len(t.dependencies)
        or "subject" not in parts
        or any(a.modifiers or a.postmodifiers for a in parts.values())
    ):
        return None
    subject = parts.pop("subject").head
    speaker = (
        subject.part_of_speech == "pronoun"
        and dict(t.predicate.features).get("person") == "first"
        and dict(t.predicate.features).get("number") == "singular"
    )
    if (not speaker and subject.part_of_speech != "noun") or len(parts) > 1:
        return None
    pred = t.predicate
    features = dict(pred.features)
    if features.get("mood") in ("imperative", "conditional") or any(
        scope.operator != "negation" for scope in t.scopes
    ):
        return None
    if question and t.negated:
        return None
    if parts:
        role, arg = parts.popitem()
        if t.negated or (question and t.focus_role != role):
            return None
        aspect = (pred.lemma, role, features.get("tense", ""))
        value = arg.head.lemma
        text = " ".join(filter(None, (arg.preposition, arg.head.surface)))
    else:
        if t.focus_role:
            return None
        aspect = (pred.lemma, "", features.get("tense", ""))
        value = str(not t.negated)
        text = ""
    fact = Observation(subject.lemma, "/".join(aspect), value, line)
    surface = next(
        (w for w in frames._WORD.findall(line) if w.casefold() == subject.surface.casefold()),
        subject.surface,
    )
    return Reading(fact, surface, pred.surface, text, speaker)


def _alternatives(items, forms):
    unique = list(dict.fromkeys(items))
    if len(unique) == 1:
        return unique[0]
    return forms["alternatives"].format(", ".join(unique[:-1]), unique[-1])


def _express(query, examples, result, forms):
    who = query.who[:1].upper() + query.who[1:]
    evidence = set(result.evidence)
    relevant = [r for r in examples if r.fact in evidence]
    if not relevant:
        return None
    reason = forms["grounds"].format(" ".join(dict.fromkeys(r.fact.source for r in relevant)))
    if result.conflict and not config.thought_wonder_enabled():
        return None
    if result.conflict:
        if len(result.conflict) == 1:
            return Reflection(forms["conflict"], reason, result)
        cases = [next(r.who for r in relevant if r.fact.case == c) for c in result.conflict]
        return Reflection(forms["distinction"].format(*cases), reason, result)
    if result.guess is not None:
        example = next(
            r
            for r in relevant
            if r.fact.aspect == query.fact.aspect and r.fact.value == result.guess
        )
        answer = example.surface or forms[result.guess]
        return Reflection(forms["guess"].format(answer), reason, result)
    if not config.thought_wonder_enabled():
        return None
    if result.ask:
        cases = {c for v in result.views if result.ask in v.missing for c in v.compatible}
        options = [r for r in relevant if r.fact.aspect == result.ask and r.fact.case in cases]
        prompt = (
            forms["check"]
            .format(who, options[0].predicate, _alternatives([r.surface for r in options], forms))
            .replace(" ?", "?")
        )
        return Reflection(prompt, reason, result)
    if result.uncovered:
        return Reflection(forms["uncovered"], reason, result)
    if len({v.outcomes for v in result.views}) > 1:
        labels = [
            r.predicate for r in relevant if any(r.fact.aspect in v.aspects for v in result.views)
        ]
        return Reflection(forms["criterion"].format(_alternatives(labels, forms)), reason, result)
    return None


def _propose(examples, forms):
    speaker = next((r for r in reversed(examples) if r.speaker), None)
    if not speaker or not config.thought_wonder_enabled():
        return None
    possible = discover((r.fact for r in examples), speaker.fact.case)
    options = {}
    for aspect, result in possible.items():
        if result.guess is None:
            continue
        surfaces = [r.surface for r in examples if r.fact.aspect == aspect and r.surface]
        if len(set(surfaces)) > 1:
            options[aspect] = _alternatives(surfaces, forms)
    if not options:
        return None
    if len(options) > 1:
        evidence = tuple(dict.fromkeys(f for a in options for f in possible[a].evidence))
        reason = forms["grounds"].format(" ".join(dict.fromkeys(f.source for f in evidence)))
        return Reflection(
            forms["goals"].format(_alternatives(options.values(), forms)),
            reason,
            Review(evidence=evidence),
        )
    goal, description = next(iter(options.items()))
    result = possible[goal]
    reason = forms["grounds"].format(" ".join(dict.fromkeys(f.source for f in result.evidence)))
    return Reflection(forms["confirm"].format(description), reason, result, goal)


def _may_differ(query, asked, told):
    """Whether what is asked of was told at least twice, each time otherwise: with fewer such
    lines nothing can be drawn from how they differ, and the rest need not be read again. The
    lines with that doing in them are read first: they are few, and all told may be many."""
    doing = query.fact.aspect.split("/", 1)[0]

    def has(line):
        return any(doing in {r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(w)}
                   for w in dict.fromkeys(frames._WORD.findall(line.casefold())))

    if not has(asked):
        return True  # (no word of the question says it: it may be unsaid in the others too)
    values = set()
    for line in filter(has, told):
        if not thinking.goes_on():
            return False
        if (reading := _read(line)) and reading.fact.aspect == query.fact.aspect:
            values.add(reading.fact.value)
            if len(values) > 1:
                return True
    return False


def consider(asked, before=()):
    if not config.thought_frames_enabled() or not config.thought_language_enabled():
        return None
    if not asked.strip().endswith("?") or asked.count("?") != 1:
        return None
    *inside, last = frames._SENTENCES.split(asked.strip())
    if not before and not inside:
        return None
    query = _read(last, question=True)
    if not (held := frames.lesson()):
        return None
    broad = frames._asked(last)[1] in held[0].requests if not query else False
    if not query and not broad:
        return None
    told = [line for turn in (*before, *inside) for line in frames._SENTENCES.split(turn.strip())
            if line and "?" not in line]
    if query and not _may_differ(query, last, told):
        return None
    examples = []
    priority = None
    for line in told:
        if not thinking.goes_on():
            return None
        if word := held[0].matters(line):
            priority = word
            continue
        if reading := _read(line):
            examples.append(reading)
    try:
        forms = _forms()
    except OSError:
        return None
    if broad:
        return _propose(examples, forms) if not priority else None
    goal = query.fact.aspect
    if len({r.fact.value for r in examples if r.fact.aspect == goal}) < 2:
        return None
    require = frozenset(
        r.fact.aspect for r in examples if priority and lemma(priority)[0] == lemma(r.predicate)[0]
    )
    if priority and not require:
        return None
    result = review((r.fact for r in examples), query.fact.case, goal, require=require)
    if not result.evidence or result.stopped:
        return None
    return _express(query, examples, result, forms)


def resume(reply, before, delivered):
    """Resume only our actual pending question and only on an answer to its open role."""
    if (
        not delivered
        or not delivered.endswith("?")
        or not before
        or "?" in reply
        or not before[-1].strip().endswith("?")
    ):
        return None
    original = before[-1]
    earlier = consider(original, before[:-1])
    if not earlier or earlier.text != delivered:
        return None
    if earlier.proposed:
        forms = _forms()
        if reply.strip().rstrip(".!").casefold() != forms["True"]:
            return None
        choice = next(
            f
            for f in earlier.basis.evidence
            if f.aspect == earlier.proposed and f.value == earlier.basis.guess
        )
        reading = _read(choice.source)
        if not reading:
            return None
        return Reflection(forms["guess"].format(reading.surface), earlier.reason, earlier.basis)
    answer = _read(reply)
    *inside, last = frames._SENTENCES.split(original.strip())
    query = _read(last, question=True)
    if not earlier.basis.ask:
        if not earlier.basis.views or not frames.lesson()[0].matters(reply):
            return None
        return consider(last, (*before[:-1], *inside, reply))
    if (
        not answer
        or not query
        or answer.fact.case != query.fact.case
        or answer.fact.aspect != earlier.basis.ask
    ):
        return None
    return consider(last, (*before[:-1], *inside, reply))


def grounds(lines, delivered):
    """Explain only a result reproducible from the same turns and actually delivered."""
    if not lines:
        return None
    previous = consider(lines[-1], lines[:-1])
    if not previous and len(lines) > 1 and (old := consider(lines[-2], lines[:-2])):
        previous = resume(lines[-1], lines[:-1], old.text)
    return previous.reason if previous and previous.text == delivered else None
