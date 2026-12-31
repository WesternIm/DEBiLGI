"""The whole line decides how each of its words is read (``DEBILGI_THOUGHT_WHOLE_LINE``).

A form often has several readings: «Петрова» is «of Петров» and a woman's name, «Омеги» is «of
Омега» and a plural. Choosing word by word takes the reading the dictionary holds likelier. Here
the readings of one clause are weighed together, by what holds for a doing in any language: it has
one doer, which agrees with it, and at most one thing done to; a thing after a thing says whose;
two names side by side name one. No word is named, only forms and places.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from debilgi.language import reading_budget

NAMES = frozenset({"Name", "Surn", "Patr"})
_NOMINAL = frozenset({"noun", "pronoun"})
_THING = frozenset({"noun"})
_PLACES = frozenset({"nominative", "accusative"})
_RARELY = 0.2  # so seldom is a word something else that the line may take it for a thing
_ADDING = frozenset({"и", "или", "либо", "да"})
_CUTS = frozenset(",;:—–-()«»\"!?.…")


@dataclass(frozen=True)
class Weights:
    """What a piece of the whole is worth beside the dictionary's own likelihood (0 to 1)."""

    doer: float = 0.6        # a doer that agrees with the doing
    idle: float = 0.6        # a thing that does something to nothing («протёр пол»)
    missed: float = 0.5      # no doer or no thing done to, though a word of a one-doing line
    #                          could be it
    alone: float = 0       # a thing named in a stretch with no doing
    spare: float = 0.6       # a second doer, or one that does not agree
    done_to: float = 0.2     # a thing done to, of a doing that takes one
    extra: float = 0.7       # a thing done to where the doing takes none, or a second one
    whose: float = 0.7       # a thing right after a thing says whose
    lone: float = 0.4        # «whose» with nothing before it
    place: float = 0.3       # the doer comes first and the thing done to after
    living: float = 0.7      # the doer is someone rather than something
    after: float = 0.8       # a thing right after a second doing («хочет купить дом»)
    kept: float = 0.2        # the reading the word had by itself
    joined: float = 0.4      # two things joined by «and» are read alike
    together: float = 0.8    # two names side by side are one name


WEIGHTS = Weights()


def read_together(tokens: Sequence[str], alternatives, chosen,
                  prior: Callable[[int, object], float], governed: Callable[[int], frozenset[str]],
                  weights: Weights = WEIGHTS):
    """``chosen`` (a reading a word) put right clause by clause; ``prior`` says how likely one
    reading of one word is, ``governed`` which cases a preposition before a word asks for."""
    chosen = list(chosen)
    asks = bool(tokens) and tokens[-1] == "?"
    for i, r in enumerate(chosen):
        k = i - 2 if i and tokens[i - 1].casefold() == "не" else i - 1
        if r is None or "impr" not in r.grammemes or k < 0:
            continue
        # «Петя и Оля пришли»: with those who can have done it named right before, it is told of
        # them, and no one is told to send
        if any(o.case == "nominative" and o.part_of_speech in _NOMINAL and (
                o.number == "plural" or k > 1 and tokens[k - 1].casefold() in _ADDING)
               for o in alternatives[k]):
            chosen[i] = next((o for o in alternatives[i] if o.tense == "past"
                              and o.number == "plural"), r)
    for i in range(1, len(chosen)):
        r, before = chosen[i], chosen[i - 1]
        if r is not None and "impr" in r.grammemes and _finite(before) and (
                "impr" not in before.grammemes and "tran" in before.grammemes):
            # «окисляет ртуть»: right after a doing that takes a thing no one is told to do
            chosen[i] = next((o for o in alternatives[i] if o.part_of_speech == "noun"
                              and o.case == "accusative"), r)
    doings = sum(_finite(r) or _undergone(r) for r in chosen)
    for start, end in _clauses(tokens, chosen):
        doing = [i for i in range(start, end) if _finite(chosen[i])]
        if not doing or len(doing) == 1 and chosen[doing[0]].lemma == "быть":
            # «был назначен»: the two are one doing
            doing = [i for i in range(start, end) if _undergone(chosen[i])][:1] or doing
        if len(doing) < 2:
            _read_clause(tokens, alternatives, chosen, prior, governed, weights,
                         start, end, doing[0] if doing else None, asks, doings)
    return tuple(chosen)


def place_in(alternatives) -> str | None:
    """The thing an adverb names as a place: «дома» is where one's «дом» is. Such an adverb still
    has the form that says whose or where from; one of time has another («утром»)."""
    adverb = next((r for r in alternatives if r.part_of_speech == "adverb"), None)
    thing = next((r for r in alternatives if r.part_of_speech == "noun" and r.is_known
                  and r.case == "genitive" and r.number == "singular"), None)
    return thing.lemma if adverb and thing and thing.score > adverb.score else None


def adverb_role(surface: str, dependencies=()) -> str:
    """(``DEBILGI_THOUGHT_WHOLE_LINE``) What an adverb tells of a doing: where, for a place not
    told otherwise («сидит дома»), or else how and when."""
    from debilgi.config import thought_whole_line_enabled
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    placed = thought_whole_line_enabled() and not any(
        d.role == "location" for d in dependencies) and place_in(
        DEFAULT_MORPHOLOGY.parse_word(surface))
    return "location" if placed else "manner"


def _finite(reading) -> bool:
    return (reading is not None and reading.part_of_speech == "verb"
            and "INFN" not in reading.grammemes and bool(reading.number))


def _undergone(reading) -> bool:
    """«назначен», «закрыта»: agrees with its doer as a doing in the past does."""
    return reading is not None and "PRTS" in reading.grammemes and bool(reading.number)


def _clauses(tokens, chosen):
    """Stretches between marks and joining words that hold one doing each; a stretch without a
    doing of its own belongs to no clause."""
    cuts = [0]
    for i, token in enumerate(tokens):
        if token in _CUTS:
            cuts += [i, i + 1]
        elif chosen[i] is not None and chosen[i].part_of_speech == "conjunction" and i:
            left = any(_finite(r) for r in chosen[cuts[-1]:i])
            right = next((j for j in range(i + 1, len(tokens))
                          if tokens[j] in _CUTS or _finite(chosen[j])), None)
            if left and right is not None and _finite(chosen[right]):
                cuts += [i, i + 1]
    cuts.append(len(tokens))
    return [(a, b) for a, b in zip(cuts, cuts[1:], strict=False) if b > a]


def _agrees(reading, doing) -> bool:
    if reading.case != "nominative":
        return False
    if doing is None:
        return True
    if doing.tense == "past" or _undergone(doing):
        return reading.number == doing.number and (
            doing.number == "plural" or not reading.gender or not doing.gender
            or reading.gender == doing.gender or "ms-f" in reading.grammemes)
    if "impr" in doing.grammemes:
        return False
    person = reading.person or "third"
    return reading.number == doing.number and (not doing.person or person == doing.person)


def _read_clause(tokens, alternatives, chosen, likely, governed, w, start, end, at, asks, doings):
    doing = chosen[at] if at is not None else None
    takes = doing is not None and "tran" in doing.grammemes and not _undergone(doing) and not any(
        # «начал плавиться»: what is done to anything belongs to the second doing
        chosen[i] is not None and "INFN" in chosen[i].grammemes for i in range(at + 1, end))
    if doing is not None:
        _stand_for_one(tokens, alternatives, chosen, governed, start, end, at)
    being = doing is None or doing.lemma == "быть"
    at = end if at is None else at
    # a question word stands first whatever it asks for, so places say nothing beside it
    asked = next((i for i in range(start, at) if tokens[i].casefold() in {"что", "кого", "кто"}
                  ), None) if asks else None
    opens = asked is not None and tokens[asked].casefold() != "кто"
    silent = not doings  # nothing said to be done: what the thing is to it stays open
    if silent:
        _short_forms(alternatives, chosen, start, end)
    words, options, held = [], {}, {}
    for i in range(start, end):
        if i == at or chosen[i] is None:
            continue
        nominal = [r for r in alternatives[i] if r.part_of_speech in _NOMINAL and r.case]
        if i > start and chosen[i].part_of_speech == "adjective" and (
                tokens[i - 1].isdigit() or chosen[i - 1] is not None
                and chosen[i - 1].part_of_speech == "number") and (
                counted := [r for r in nominal if r.part_of_speech == "noun" and (
                    r.case == "genitive" and r.is_known)]):
            # «7 пирожков»: so many of a thing, and no thing is said to be of any kind
            chosen[i], nominal = counted[0], counted
        if i > start and (many := tokens[i - 1]).isdigit() and not governed(i - 1) and (
                not many.endswith("1") or many.endswith("11")) and any(
                    r.case == "genitive" for r in nominal):
            nominal = [r for r in nominal if r.case == "genitive"]  # («1207 человек»)
        if any(r.case != "prepositional" for r in nominal) and not governed(i) and not any(
                chosen[k] is not None and chosen[k].part_of_speech == "preposition"
                for k in range(start, i)):
            # that form is never said with no preposition: «отдал школе» is to the school
            nominal = [r for r in nominal if r.case != "prepositional"]
        asking = asks and tokens[i].casefold() == "что" and nominal
        if not nominal or chosen[i].part_of_speech not in _NOMINAL and not asking:
            continue
        words.append(i)
        options[i] = nominal
        held[i] = governed(i)
    if not words:
        return
    free = [i for i in words if not held[i]]
    before = {i: None if i > start and tokens[i - 1].isdigit() and any(
        # «отдала внуку 7 пирожков»: so many of a thing are nobody's by the word before them
        r.case == "genitive" for r in options[i]) else _before(i, start, chosen) for i in words}
    second = {i for i in free if _second_doing(i, start, chosen, at)}
    for i in words:
        # «высокую популярность имеет …»: what describes a thing shows its form
        if i > start and chosen[i - 1] is not None and chosen[i - 1].part_of_speech in {
                "adjective", "participle"} and options[i][0].part_of_speech == "noun":
            shown = {(r.case, r.number) for r in alternatives[i - 1]
                     if r.part_of_speech in {"adjective", "participle"} and r.case}
            fit = [r for r in options[i] if (r.case, r.number) in shown]
            options[i] = fit or options[i]
    for i in words:
        # «Генри Кавендиш»: a name with one form for everything goes by the name beside it
        if i - 1 not in options or not any(NAMES & r.grammemes for r in options[i - 1]):
            continue
        named = [r for r in options[i] if NAMES & r.grammemes or not any(
            o.is_known for o in alternatives[i])]  # a surname no dictionary holds
        if len(named) < len(options[i]):
            # («подарила Анне цветы»: «Цвета» is a name too, but the word is a thing as well, so
            # nothing is thrown out before the whole line has been weighed)
            continue
        shared = {r.case for r in named} & {
            r.case for r in options[i - 1] if NAMES & r.grammemes}
        if shared and any("Fixd" in r.grammemes for r in (*named, *options[i - 1])):
            options[i] = [r for r in named if r.case in shared]
            options[i - 1] = [r for r in options[i - 1]
                              if NAMES & r.grammemes and r.case in shared]

    scores = {}

    def prior(i, r) -> float:
        if scores:
            return scores[i, id(r)][0]
        own = likely(i, r)
        if r.case in _PLACES:
            # one form for who does and what is done to says neither, however often it is which
            twins = [likely(i, o) for o in options[i] if o.case in _PLACES
                     and (o.lemma, o.number) == (r.lemma, r.number)]
            own = sum(twins) / len(twins)
        return own + (w.kept if r is chosen[i] else 0.0)

    def own(i, r) -> float:
        """What a reading is worth that is neither the doer nor the thing done to."""
        if scores:
            return scores[i, id(r)][1]
        score = prior(i, r)
        if held[i]:
            return score + (w.spare if r.case in held[i] else 0.0)
        b = before[i]
        if i in second and r.case == "accusative":
            return score + w.after
        if r.case == "genitive":
            if b is not None and r.part_of_speech in _THING:
                score += w.whose
            elif not silent:
                score -= w.lone
        elif r.case == "nominative" and not being:
            score -= w.spare
        elif r.case == "accusative" and not silent:
            score -= w.extra
        elif r.case == "prepositional":
            score -= w.spare  # nothing before it asks for this form
        return score

    def linked(i, r, read) -> float:
        b = before[i]
        if i - 2 in read and tokens[i - 1].casefold() in _ADDING and not held[i]:
            if read[i - 2].case != r.case:
                return 0.0
            # what is joined to a doer or to a thing done to shares its place
            return w.joined + (prior(i, r) - own(i, r) if r.case in _PLACES else 0.0)
        if b is None or b not in read:
            return 0.0
        other = read[b]
        if NAMES & r.grammemes and NAMES & other.grammemes and b == i - 1:
            if other.case != r.case:
                return -w.together
            # one name of two words is one doer, one thing done to
            return w.together - own(i, r) + prior(i, r)
        return 0.0

    best, best_score = None, None
    # a word that is as often no thing at all («раз», «как») is not made to do something; one
    # that seldom is («соли»), right before the doing, may be
    other = {i: sum(o.score for o in alternatives[i]
                    if o.part_of_speech not in _NOMINAL | {"adjective"})
             / (sum(o.score for o in alternatives[i]) or 1.0) for i in free}
    doers = [(i, r) for i in free for r in options[i] if _agrees(r, doing) and (
        chosen[i].case == "nominative" or other[i] < (_RARELY if i + 1 == at else 1e-9))]
    # «кто», «я», «он» have a form for a doer alone: where one agrees, it is the doer
    sure = [(i, r) for i, r in doers if r.part_of_speech == "pronoun" and len(
        {o.case for o in options[i]}) == 1]
    doers = sure or [None, *doers]
    things = [(i, r) for i in free for r in options[i] if r.case == "accusative"]
    # «заняла 5 часов»: a thing counted stands in the form its number asks for
    things += [(i, r) for i in free for r in options[i] if r.case == "genitive"
               and i > start and tokens[i - 1][:1].isdigit() and not (
                   i - 1 > start and governed(i - 1))]
    # Neither score depends on the hypothesised pair of participants.
    # Reuse them within this clause only. The links still depend on the pair.
    if len(doers) * (1 + len(things)) > 1:
        scores = {(i, id(r)): (prior(i, r), own(i, r)) for i in words for r in options[i]}

    for doer in doers:
        for thing in (None, *things):
            reading_budget.check()
            if doer and thing and doer[0] == thing[0]:
                continue
            read, total = {}, 0.0
            if doer and not thing and takes and "anim" not in doer[1].grammemes and (
                    doer[1].is_known):
                total -= w.idle
            if doings == 1:
                total -= w.missed * ((doer is None and doers[-1] is not None)
                                     + (thing is None and takes and bool(things)))
            for i in words:
                if doer and doer[0] == i:
                    r = doer[1]
                    total += prior(i, r) + (w.doer if doing else w.alone) + (
                        w.place if i < at and i != asked and not opens else 0.0) - (
                        # right after a thing a form that also says whose does say it
                        w.whose + (w.missed if before[i] == i - 1 else 0.0)
                        if before[i] is not None and any(
                            o.case == "genitive" for o in options[i]) else 0.0) + (
                        w.living if "anim" in r.grammemes and r.is_known else 0.0)
                elif thing and thing[0] == i:
                    r = thing[1]
                    total += prior(i, r) + (w.done_to if takes else -w.extra) - (
                        w.whose + w.idle if i < at and before[i] == i - 1 and any(
                            o.case == "genitive" for o in options[i]) else 0.0) + (
                        w.place if i == asked or i > at and not opens else 0.0)
                else:
                    r = max(options[i], key=lambda r: own(i, r) + linked(i, r, read))
                    total += own(i, r)
                total += linked(i, r, read)
                read[i] = r
            if best_score is None or total > best_score + 1e-9:
                best, best_score = read, total
    for i, r in best.items():
        if tokens[i].casefold() != "что" or chosen[i].part_of_speech in _NOMINAL:
            chosen[i] = r
        if doing is not None and not takes and r.case in {"accusative", "genitive"} and (
                i in free and before[i] is None):
            # «сидит дома»: nothing is done to anything, so the word tells how or where
            chosen[i] = next((o for o in alternatives[i] if o.part_of_speech == "adverb"), r)
    _dress(alternatives, chosen, start, end)


def _stand_for_one(tokens, alternatives, chosen, governed, start, end, at) -> None:
    """«Каждый подумал», «все ушли»: a word that describes a thing, with no thing after it, is the
    one who does where the doing has no other."""
    doing = chosen[at]

    def other(i) -> bool:
        if i == at or governed(i) or chosen[i] is None or (
                chosen[i].part_of_speech not in _NOMINAL):
            return False
        named = [r for r in alternatives[i] if r.part_of_speech in _NOMINAL]
        # «каждый получил подарок»: what stands after may as well be what is done to
        return any(_agrees(r, doing) for r in named) and not (
            i > at and "tran" in doing.grammemes and any(r.case == "accusative" for r in named))

    if doing.person in {"first", "second"} or "impr" in doing.grammemes or any(
            other(i) for i in range(start, end)):
        return
    leads = any(chosen[i] is not None and {"INFN", "tran"} <= chosen[i].grammemes
                for i in range(start, end)) and not any(
        r.part_of_speech in _THING and r.case == "accusative"
        for i in range(at + 1, end) if not governed(i) for r in alternatives[i])
    for i in range(start, end):
        if i == at or chosen[i] is None or governed(i) or chosen[i].part_of_speech not in {
                "adjective", "particle"}:
            continue
        one = next((r for r in alternatives[i] if "Apro" in r.grammemes and _agrees(r, doing)
                    and r.lemma not in {"сам", "самый", "такой", "какой", "который", "этот"}), None)
        after = chosen[i + 1] if i + 1 < end else None
        if one is None or leads and one.lemma == "весь" or after is not None and (
                # «надоело всё считать»: it may be what the second doing is done to
                after.part_of_speech not in {"verb", "adverb", "particle", "preposition",
                                             "conjunction", "participle"}
                or not after.is_known or after.surface_form == "равно"
                # «всё ещё спит», «всё же пришёл»
                or one.gender == "neuter" and after.part_of_speech in {"adverb", "particle"}):
            continue
        chosen[i] = replace(one, part_of_speech="pronoun", lemma=(
            tokens[i].casefold() if one.lemma == "весь" else one.lemma))
        return


def _short_forms(alternatives, chosen, start, end) -> None:
    """«Ты прав», «она рада»: with nothing done, a form that may say what the one named is does
    say it, though the same letters are a case of some noun («прав»)."""
    who = next((r for i in range(start, end) for r in (
        chosen[i], *(o for o in alternatives[i] if "Name" in o.grammemes and o.is_known))
        if r is not None and r.case == "nominative" and (
            r.part_of_speech == "pronoun" or "Name" in r.grammemes)), None)
    if who is None:
        return
    for i in range(start, end):
        r = chosen[i]
        if r is None or r.part_of_speech != "noun" or r.case == "nominative":
            continue
        short = next((o for o in alternatives[i] if "ADJS" in o.grammemes
                      and o.number == who.number and (
                          not o.gender or not who.gender or o.gender == who.gender)), None)
        if short is not None:
            chosen[i] = short


def _before(i, start, chosen):
    """The thing the word stands right after, past what describes it."""
    for j in range(i - 1, start - 1, -1):
        r = chosen[j]
        if r is None:
            return None
        if r.part_of_speech in _THING or r.part_of_speech == "number":
            return j
        if r.part_of_speech not in {"adjective", "participle"}:
            return None
    return None


def _second_doing(i, start, chosen, at) -> bool:
    """The word stands after a doing that is not the clause's own and takes a thing."""
    for j in range(i - 1, start - 1, -1):
        r = chosen[j]
        if r is None or j == at:
            return False
        if r.part_of_speech in {"verb", "gerund", "participle"}:
            return "tran" in r.grammemes and "pssv" not in r.grammemes
        if r.part_of_speech not in {"adjective", "adverb"}:
            return False
    return False


def _dress(alternatives, chosen, start, end):
    """What describes a thing goes in the form of the thing."""
    for i in range(start, end - 1):
        if chosen[i] is not None and chosen[i].part_of_speech == "adverb":
            of = next((r for r in chosen[i + 1:end] if r is None or r.part_of_speech not in {
                "adjective", "participle"}), None)
            thing = next((a for a in alternatives[i] if a.part_of_speech == "noun"
                          and a.is_known and a.case == "instrumental"), None)
            if thing and of is not None and of.part_of_speech == "noun" and any(
                    r is not None and _finite(r) for r in chosen[start:i]) and (
                    of.case == "genitive" and of.number == "plural"):
                chosen[i] = thing  # «обладает рядом свойств»: nothing is «near of properties»
    for i in range(end - 2, start - 1, -1):
        r, thing = chosen[i], chosen[i + 1]
        if r is not None and thing is not None and r.part_of_speech == "particle" and (
                thing.part_of_speech == "noun" and thing.number == "plural"):
            # «все дети ушли»
            chosen[i] = r = next((a for a in alternatives[i] if a.lemma == "весь"
                                  and a.case == thing.case and a.number == "plural"), r)
        if r is not None and thing is not None and r.part_of_speech == "noun" == (
                thing.part_of_speech) and r.case != "nominative" and (
                    r.case == thing.case or {r.case, thing.case} == {"genitive", "accusative"}):
            # «из старого кирпича», «двух больных котят»: no old one, a brick that is old
            chosen[i] = r = next((a for a in alternatives[i] if a.part_of_speech == "adjective"
                                  and a.case == thing.case and a.number == thing.number
                                  and (thing.number == "plural" or a.gender == thing.gender)), r)
        if r is not None and thing is not None and r.part_of_speech == "pronoun" and (
                thing.part_of_speech == "adjective") and r.lemma not in {"это", "этот"}:
            # «любая новая книга»: with a thing after it, it says which one and stands for none
            of = next((k for k in range(i + 1, end) if chosen[k] is None or chosen[
                k].part_of_speech != "adjective"), None)
            if of is not None and chosen[of] is not None and (
                    chosen[of].part_of_speech == "noun" and chosen[of].case == thing.case):
                chosen[i] = r = next((a for a in alternatives[i] if (
                    a.part_of_speech, a.case, a.number) == ("adjective", thing.case, thing.number)
                    and (thing.number == "plural" or a.gender == thing.gender)
                    and a.lemma != "этот"), r)
        if (r is None or thing is None or r.part_of_speech not in {"adjective", "participle"}
                or thing.part_of_speech not in {"noun", "adjective", "participle"}
                or not r.case or r.case == thing.case):
            continue
        fit = [a for a in alternatives[i] if a.part_of_speech == r.part_of_speech
               and a.case == thing.case and a.number == thing.number
               and (thing.number == "plural" or not a.gender or not thing.gender
                    or a.gender == thing.gender)]
        if fit:
            chosen[i] = max(fit, key=lambda a: a.score)
