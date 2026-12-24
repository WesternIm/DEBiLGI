"""What the agent knows of its own last word: how it came to it, and how often that way was right
(``DEBILGI_THOUGHT_SURPRISE`` with ``DEBILGI_THOUGHT_PARTS``).

An answer carries the marks of the way it was found: remembered as it was told, by a rule, by what
follows from a doing, carried over from what is alike, by the feeling of a word, reckoned. Every
such answer is an expectation. What the person says of it later confirms it or refutes it, and the
agent's own record of each way says how far that way may be relied on with this person. It is the
agent's answers that are counted, never how many told a fact: a fact is not made true by it.

«Ты уверен?», «Почему ты так думаешь?», «Откуда ты знаешь?» name nothing but the agent and a word
that holds a thought, with the thought left out: it is the one just said. Which words hold a
thought («думаю, что …») is counted in how people talk (``HeardForms.holding``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace

_THAT = frozenset({"что", "чтобы"})
_SAID, _SHARE = 15, 0.06  # so often, and so great a part of the times the word was said
_POINTS_BACK = frozenset({"это", "так", "то"})
SURE, WHY = "sure", "why"

ASKED = "asked"  # not an answer: the question it put after one
UNKNOWN = "unknown"  # nor this: what it said it does not know
TOLD, RULE, FOLLOWS, CARRIED, FELT, RECKONED, SUPPOSED = (
    "told", "rule", "follows", "carried", "felt", "reckoned", "supposed")


def learn_holding(lines: Iterable[Sequence[str]]) -> list[str]:
    """The words after which people tell a thought («думаю, что …», «уверен, что …»)."""
    before: Counter = Counter()
    said: Counter = Counter()
    for line in lines:
        said.update(line)
        for word, mark, that in zip(line, line[1:], line[2:], strict=False):
            if mark == "," and that in _THAT and word[0].isalpha():
                before[word] += 1
    lemmas = {w: found for w in said if w[0].isalpha() and (w in before or said[w] > 2)
              and (found := _holder(w))}
    held, all_said = Counter(), Counter()
    for word, lemma in lemmas.items():
        held[lemma] += before[word]
        all_said[lemma] += said[word]
    return sorted(w for w, n in held.items() if n >= _SAID and n >= _SHARE * all_said[w])


def _holder(word: str) -> str | None:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return next((r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(word)
                 # («уверен» is of someone, «главное, что …» is of the thing told)
                 if r.part_of_speech == "verb" or "ADJS" in r.grammemes), None)


def way_of(evidence: Iterable[str], grounds: Iterable[str] = ()) -> str | None:
    """By which way an answer was found, from the marks it carries, or the kinds of its
    ``grounds``; ``None``: it is no answer from what was told."""
    marks = tuple(map(str, evidence))
    if kept := next((m[len("way:"):] for m in marks if m.startswith("way:")), None):
        return kept  # said more or less surely than such answers are, it came the same way
    if {"rule:applied", "guess"} <= set(marks):
        return FOLLOWS  # so it mostly goes: where one went, there one is
    for way, mark in ((SUPPOSED, "supposed_from:"), (CARRIED, "carried_from:"),
                      (FELT, "felt_from:"), (RECKONED, "reckoned"), (RECKONED, "written:"),
                      (RULE, "rule:applied"), (TOLD, "answer_on:"),
                      (TOLD, "premise:")):
        if any(m.startswith(mark) if mark.endswith(":") else m == mark for m in marks):
            return way
    return TOLD if "canonical_claim" in set(grounds) else None


def holds_a_thought(question) -> bool:
    """The agent («я») with a word a thought is told after: «ты уверен», «ты думаешь»."""
    from debilgi.language.heard_forms import heard

    book, said = heard(), {d.role: d.argument.head.lemma for d in question.dependencies}
    word = said.get("predicate_complement") if question.predicate.lemma == "быть" else (
        question.predicate.lemma)
    return book is not None and word in book.holding and said.get("subject") == "я"


def asked_of_it(text: str) -> str | None:
    """Whether a turn asks how sure the agent is of its last word (``SURE``), or how it came to it
    (``WHY``), and names nothing else."""
    from debilgi.language.heard_forms import heard
    from debilgi.language.semantic_graph import read_thoughts

    if text.strip().endswith("?") and len(text.split()) <= 2 and yes_or_no(
            text.replace("?", "")) and not text.casefold().startswith(("да", "ага", "угу")):
        return SURE  # «Точно?», «А правда?»
    book = heard()
    if book is None or not book.holding or "?" not in text:
        return None
    asked = read_thoughts(text, perspective="user")
    if len(asked) != 1 or asked[0].clause_kind != "question" or not holds_a_thought(asked[0]):
        return None
    asked, said = asked[0], {d.role: d.argument for d in asked[0].dependencies}
    del said["subject"]
    if asked.predicate.lemma == "быть":
        del said["predicate_complement"]
    if asked.focus_role not in {None, "cause", "location", "manner", "topic"}:
        return None  # «Что ты думаешь?» asks for a thought, not of one
    said.pop(asked.focus_role, None)
    if (how := said.get("manner")) is not None and how.head.part_of_speech == "adverb":
        del said["manner"]  # «А ты точно уверен?»
    if any(a.head.lemma not in _POINTS_BACK or a.modifiers for a in said.values()):
        return None  # it names a matter of its own
    return SURE if asked.focus_role is None else WHY


def is_sure(way: str, guess: bool, record) -> bool:
    """What was told, reckoned or came by a rule is held for so, and a guess is not; until the
    record of that way says otherwise. ``record``: way → (came so, did not, not known)."""
    right, wrong, _ = dict(record).get(way, (0, 0, 0))
    trust = (right + 1) / (right + wrong + 2)
    if guess:
        # (what is only supposed is never said for a fact, however often it came so)
        return way != SUPPOSED and right + wrong >= 8 and trust >= 0.85
    return right + wrong < 3 or trust >= 0.7


def as_sure(claim, way: str, record, hedge: str | None):
    """The answer said as surely as its way has earned: with a word of doubt where that way was
    often wrong, and a guess plainly where such guesses hold. What was told is said as told."""
    guess = "guess" in claim.evidence
    if claim.clause_kind != "statement" or way == TOLD or is_sure(way, guess, record) != guess:
        return claim
    if guess:
        return replace(claim, evidence=(*(e for e in claim.evidence if e != "guess"
                                          and not str(e).startswith("hedge:")), f"way:{way}"))
    return claim if hedge is None else replace(
        claim, evidence=(*claim.evidence, "guess", f"hedge:{hedge}", f"way:{way}"))


def not_worth_saying(claim, record) -> bool:
    """An answer by a way that was wrong with this person most of the times it was looked at."""
    way = way_of(claim.evidence)
    right, wrong, _ = dict(record).get(way, (0, 0, 0))
    return way not in {TOLD, RECKONED} and right + wrong >= 3 and (
        right + 1) / (right + wrong + 2) < 1 / 3


def yes_or_no(text: str) -> bool | None:
    """Whether a turn right after an answer says it is so («Да», «Верно, …») or that it is not
    («Нет», «Неправда», «Нет, Петя дома»); ``None``: it says neither."""
    from debilgi.language.tokenizer import tokenize
    from debilgi.social.signals import AFFIRMATION

    if "?" in text:
        return None
    words = [w for w in tokenize(text.casefold()) if w.isalpha()]
    if not words:
        return None
    alone = len(words) == 1 or text.casefold().split(words[0], 1)[1].lstrip(" ")[:1] in {
        ",", ".", "!", "\u2014"} or len(words) <= 3 and all(
            w in AFFIRMATION or w in {"нет", "не"} for w in words)
    if words[0] == "нет" and alone:
        return False
    if words[0].startswith("не") and (words[0][2:] in AFFIRMATION or words[0] == "не" and (
            len(words) == 2 and words[1] in AFFIRMATION | {"так"})):
        return False
    return True if words[0] in AFFIRMATION and alone else None


def only_no(text: str) -> bool:
    """«Нет.», «Неправда»: a turn that denies and tells nothing besides."""
    return len(text.split()) <= 2 and yes_or_no(text) is False


def came_out(answers, turns, said, same) -> list[tuple[str, object, bool | None]]:
    """What came of each answer the agent gave: (way, thought, came so). ``answers``: (when,
    channel, way, thought); ``turns``: (when, channel, text) of the person, in order; ``said``:
    (when, thought) of what they told. The turn right after it says yes or no to it; else what
    they told later of the same thing does (``same``: whether two thoughts are of one)."""
    found = []
    for when, channel, way, thought in answers:
        after = next((text for at, where, text in turns if at > when and where == channel), None)
        so = yes_or_no(after) if after is not None else None
        if so is None:
            told = [t.negated == thought.negated for at, t in said
                    if at > when and same(t, thought)]
            so = None if not told else all(told)
        found.append((way, thought, so))
    return found


def tally(outcomes) -> tuple:
    """((way, (came so, did not, not known)), …), by way."""
    counts: dict[str, list[int]] = {}
    for way, _, so in outcomes:
        counts.setdefault(way, [0, 0, 0])[2 if so is None else 0 if so else 1] += 1
    return tuple((way, tuple(n)) for way, n in sorted(counts.items()))
