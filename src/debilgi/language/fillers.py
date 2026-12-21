"""Words people open their lines with for nothing but the talk itself (``DEBILGI_THOUGHT_FILLERS``):
«ну», «типо», «короче», «ого», «блин». The agent takes them up as the people of the server use
them: which words, how often, in what kind of line (an answer to someone's question, a question,
a statement), with a comma after or without, with a capital or without.

Nothing names a word: a word is such a marker when the reader finds it at the start of a line
as a mark of the talk rather than of what is said, and more of the line follows it. Words that
change the claim (a negation, «только», «наверное») and greetings are not taken (see
:func:`for_the_talk`). Feeling words («ого», «блин») are learned apart, by what the reader says
they feel, and the agent says one only when it feels that itself (:func:`with_feeling`). How
often the agent opens its own composed lines with a talk word is how often people open lines of
the same kind with one, and which one is in proportion to their use.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field

from debilgi.language.pragmatics import analyze_pragmatics
from debilgi.language.tokenizer import tokenize

# What the reader says a word does to the claim itself (its truth, scope, certainty) rather than
# to the talk: such a word is not added to a line, since it would change what the line says.
_ON_THE_CLAIM = frozenset({
    "negation", "reinforced_negation", "restriction", "focus", "demonstration_or_focus",
    "unexpected_inclusion", "question_or_doubt", "uncertainty", "emphatic_affirmation",
    "emphatic_rejection",
})


def for_the_talk(cue) -> bool:
    """A word that marks the talk and leaves the claim as it is. A greeting opens a talk, not a
    line, and a feeling word (an interjection: «ого», «эх», «блин») tells a feeling the agent
    does not have in a composed answer; neither is taken."""
    return (cue.category not in {"social_routine", "interjection"}
            and cue.function not in _ON_THE_CLAIM)


@dataclass
class Openers:
    """How people open lines of one kind: lines seen, and per marker how many lines it opened,
    how many with a comma after it, how many with a capital."""

    lines: int = 0
    words: Counter = field(default_factory=Counter)
    people: dict = field(default_factory=dict)
    # feeling words (interjections) people open lines with, by what the reader says they feel:
    # function → word → lines, and word → people
    feelings: dict = field(default_factory=dict)
    feeling_people: dict = field(default_factory=dict)
    commas: Counter = field(default_factory=Counter)
    capitals: Counter = field(default_factory=Counter)


def opener(line: str) -> tuple[str, bool, bool] | None:
    """(the marker, a comma after it, a capital) of a line opened by one, or ``None``."""
    words = [w for w in tokenize(line) if w[:1].isalnum()]
    if len(words) < 2:
        return None
    first = words[0]
    if not any(cue.surface.casefold() == first.casefold() and for_the_talk(cue)
               for cue in analyze_pragmatics(line).cues):
        return None
    head = line.lstrip()
    after = head[len(first):len(first) + 1] if head.casefold().startswith(first.casefold()) else ""
    return first.casefold(), after == ",", head[:1].isupper()


def feeling_opener(line: str) -> tuple[str, str, bool, bool] | None:
    """(the feeling word, what the reader says it feels, a comma after it, a capital) of a line
    opened by an interjection that leaves the claim as it is, or ``None``."""
    words = [w for w in tokenize(line) if w[:1].isalnum()]
    if len(words) < 2:
        return None
    first = words[0]
    cue = next((c for c in analyze_pragmatics(line).cues
                if c.surface.casefold() == first.casefold() and c.category == "interjection"
                and c.function not in _ON_THE_CLAIM), None)
    if cue is None:
        return None
    head = line.lstrip()
    after = head[len(first):len(first) + 1] if head.casefold().startswith(first.casefold()) else ""
    return first.casefold(), cue.function, after == ",", head[:1].isupper()


def learn_openers(lines) -> dict[str, Openers]:
    """``lines``: (text, kind) or (text, kind, person) of people's lines; kind is "answer",
    "question" or "statement". Returns kind → :class:`Openers`."""
    learned: dict[str, Openers] = {}
    for text, kind, *who in lines:
        seen = learned.setdefault(kind, Openers())
        seen.lines += 1
        felt = feeling_opener(text)
        if felt is not None:
            word, function, comma, capital = felt
            seen.feelings.setdefault(function, Counter())[word] += 1
            seen.commas[word] += comma
            seen.capitals[word] += capital
            if who:
                seen.feeling_people.setdefault(word, set()).add(who[0])
            continue
        found = opener(text)
        if found is None:
            continue
        word, comma, capital = found
        seen.words[word] += 1
        if who:
            seen.people.setdefault(word, set()).add(who[0])
        seen.commas[word] += comma
        seen.capitals[word] += capital
    return learned


def _point(key: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12)


def with_opener(text: str, kind: str, learned: dict[str, Openers], key: str) -> str:
    """``text`` opened with a marker as people open lines of ``kind``: as often as they do, with
    the word they use in proportion to their use (picked by ``key``, so the same turn is said
    the same way), its comma and capital as they mostly write it. A line that already opens with
    one, or no lines of that kind seen: as it is."""
    seen = learned.get(kind)
    if not seen or not seen.lines or opener(text) is not None:
        return text
    # One person's habit is theirs: a word is taken up once two people open lines with it
    # (lines read without who said them count as one voice each).
    words = {w: n for w, n in seen.words.items() if len(seen.people.get(w, ())) != 1}
    if not words:
        return text
    total = sum(words.values())
    if _point(key, "open") >= total / seen.lines:
        return text
    point, running = _point(key, "word") * total, 0
    word = next(w for w, count in sorted(words.items(), key=lambda i: (-i[1], i[0]))
                if (running := running + count) > point)
    count = seen.words[word]
    comma = seen.commas[word] * 2 > count
    capital = seen.capitals[word] * 2 > count
    rest = text.lstrip()
    first = rest.split(" ", 1)[0]
    if first[:1].isupper() and not _named(first):
        rest = rest[:1].lower() + rest[1:]
    marker = word[:1].upper() + word[1:] if capital else word
    return f"{marker}{',' if comma else ''} {rest}"


def _named(word: str) -> bool:
    """A name keeps its capital wherever it stands."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    readings = DEFAULT_MORPHOLOGY.parse_word(word.strip(",.!?"))
    return bool(readings) and any({"Name", "Surn", "Geox"} & set(r.grammemes) for r in readings)


# The reader's names for what a word feels, by the agent's own feeling they fit.
_FEELS = {"surprise": ("surprise",), "joy": ("joy", "delight"), "annoyance": ("annoyance",),
          "regret": ("regret", "disappointment")}


def with_feeling(text: str, feeling: str, bits: float, learned: dict[str, Openers],
                 key: str) -> str:
    """``text`` opened with a word people open lines with when they feel ``feeling`` (a word the
    reader says they use for it, «ого» for surprise), only when the agent itself feels it: as
    likely as the thing was unexpected (``1 - 2^-bits``: a sure expectation broken almost
    always, a weak one seldom), the word in proportion to people's use, taken up once two people
    use it. No such word among people, or a line opened already: as it is."""
    if bits <= 0 or opener(text) is not None or feeling_opener(text) is not None:
        return text
    counts: Counter = Counter()
    commas: Counter = Counter()
    capitals: Counter = Counter()
    people: dict = {}
    for seen in learned.values():
        for function, words in seen.feelings.items():
            if set(_FEELS.get(feeling, (feeling,))) & set(function.split("_")):
                counts.update(words)
                for word in words:
                    commas[word] += seen.commas[word]
                    capitals[word] += seen.capitals[word]
                    people.setdefault(word, set()).update(seen.feeling_people.get(word, ()))
    counts = Counter({w: n for w, n in counts.items() if len(people.get(w, ())) != 1})
    if not counts or _point(key, "feel") >= 1 - 2 ** -bits:
        return text
    total = sum(counts.values())
    point, running = _point(key, "feeling") * total, 0
    word = next(w for w, count in sorted(counts.items(), key=lambda i: (-i[1], i[0]))
                if (running := running + count) > point)
    comma = commas[word] * 2 > counts[word]
    capital = capitals[word] * 2 > counts[word]
    rest = text.lstrip()
    first = rest.split(" ", 1)[0]
    if first[:1].isupper() and not _named(first):
        rest = rest[:1].lower() + rest[1:]
    marker = word[:1].upper() + word[1:] if capital else word
    return f"{marker}{',' if comma else ''} {rest}"


def own_feeling(said, reply: str, corrected: bool = False) -> tuple[str, float] | None:
    """What the agent itself feels at the person's answer to its own last turn ``said`` (a
    thought of its own, with the confidence it had), as (feeling, bits) for :func:`with_feeling`.

    - Its plain statement put right («нет, …») or answered no: annoyance, as strong as it was
      sure (``-log2(1 - c)``: a sure word put right stings, a loose one hardly).
    - Its guess («наверное, …») or its yes-or-no question answered yes: joy, as strong as it was
      unsure (``-log2(c)``: an unlikely guess that holds pleases most).
    - Its guess answered no: regret, as strong as it was sure.
    Anything else, or a long answer that is no bare yes or no: ``None``."""
    import math

    from debilgi.social.signals import AFFIRMATION, REFUSAL

    if said is None:
        return None
    words = [w for w in tokenize(reply.casefold()) if w.isalpha()]
    if not words:
        return None
    yes = len(words) <= 3 and all(w in AFFIRMATION for w in words)
    no = corrected or (words[0] in REFUSAL and not any(w in AFFIRMATION for w in words)
                       and (len(words) <= 3 or "," in reply[:6]))
    if not (yes or no):
        return None
    if no and len(words) > 3 and not _same_doing(said, reply):
        return None  # a longer no about something else is no answer to its word
    sure = min(max(float(said.confidence or 0.5), 0.01), 0.99)
    guess = said.clause_kind == "question" or any(
        e == "guess" or e.startswith("hedge:") for e in said.evidence)
    if yes and guess:
        return "joy", -math.log2(sure)
    if no and guess and said.clause_kind != "question":
        return "regret", -math.log2(1 - sure)
    if no and not guess and said.clause_kind == "statement":
        return "annoyance", -math.log2(1 - sure)
    return None


def verdict(said, reply: str, corrected: bool = False) -> str | None:
    """How the person's answer took the agent's own last word ``said``: "held" (a bare yes to
    its statement, guess or yes-or-no question), "put_right" (a bare no or «нет, …» to its
    statement or guess), or ``None``."""
    from debilgi.social.signals import AFFIRMATION, REFUSAL

    if said is None:
        return None
    words = [w for w in tokenize(reply.casefold()) if w.isalpha()]
    if not words:
        return None
    yes = len(words) <= 3 and all(w in AFFIRMATION for w in words)
    no = corrected or (words[0] in REFUSAL and not any(w in AFFIRMATION for w in words)
                       and (len(words) <= 3 or "," in reply[:6]))
    if yes:
        return "held"
    if no and len(words) > 3 and not _same_doing(said, reply):
        # «нет, я про другое…»: a longer no puts right only a word of the same doing
        return None
    if no and said.clause_kind == "statement":
        return "put_right"
    return None


def _same_doing(said, reply: str) -> bool:
    """The answer speaks of the doing the agent's word was about (its verb, in any form)."""
    from debilgi.language.structured_utterance import analyze_structured_utterance

    return any(t.lemma == said.predicate.lemma
               for t in analyze_structured_utterance(reply).tokens)


def guessed(thought) -> bool:
    """The thought is said as a guess («наверное, …»)."""
    return "guess" in thought.evidence


def reasoning_kind(thought) -> str:
    """How the agent came to a thought of its own: a guess («наверное, …»), or said as known."""
    return "guess" if guessed(thought) else "known"


def with_record(thought, record: dict, hedge: str | None):
    """(``DEBILGI_THOUGHT_RECORD``) the agent's own statement said as its record with that verb
    bears it out: where its words were put right more often than they held, the statement
    becomes a guess (with the hedge word people use, ``hedge``); where they held more often
    than they were put right, a guess is said plainly. The odds are counted with one held and
    one put right added (``(held + 1) / (held + put_right + 2)``), so a verb it has no record of
    is said as before. A question, a thought of no record, or no hedge word: as it is."""
    if thought.clause_kind != "statement":
        return thought
    held, wrong = record.get(thought.predicate.lemma, (0, 0))
    from debilgi.config import thought_grounds_enabled

    if not held + wrong and thought_grounds_enabled():
        # (grounds) a verb with no record of its own: the record of the way the thought came,
        # how the agent's guesses (or its plain words) fared with this person
        held, wrong = record.get(("kind", reasoning_kind(thought)), (0, 0))
    odds = (held + 1) / (held + wrong + 2)
    mark = f"record:{held}:{wrong}"
    if guessed(thought) and odds > 0.5:
        from dataclasses import replace

        return replace(thought, evidence=(*(e for e in thought.evidence if e != "guess"
                                            and not e.startswith("hedge:")), mark))
    if not guessed(thought) and odds < 0.5 and hedge:
        from dataclasses import replace

        return replace(thought, evidence=(*thought.evidence, "guess", f"hedge:{hedge}", mark))
    return thought
