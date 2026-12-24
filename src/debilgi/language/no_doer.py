"""Doings that nobody does: «мне пришлось уйти», «Оле не спится», «в лесу стемнело».

The verb stands in the form of no one, nothing in the line could be who did it, and who it befell
stands in the dative. Which verbs are said so is no list: people say «пришлось» and hardly ever
«он пришёлся» with something to do after it, while «решил», «решила» are said of someone. That is
counted from lines of talk and kept in the book of heard forms.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from math import exp, lgamma, log

from debilgi.language.morphology import DEFAULT_MORPHOLOGY

_DOUBT = 0.5     # what is still to be heard counts so much against it
_MOSTLY = 0.75   # said of no one so often, it may be read so
_HARDLY = 0.85   # and so often, it is hardly ever said of someone
_TIMES, _LUCK = 3, 0.02  # so much oftener with no one than with someone, and hardly by luck
_NEAR = 3        # what there is to do stands so near to it


def _form(reading) -> str:
    """«none»: the form of no one («пришлось»); «may»: one that may be it («придётся»); «one»:
    that of someone; «do»: what is to be done."""
    if "INFN" in reading.grammemes:
        return "do"
    if "VERB" not in reading.grammemes or "impr" in reading.grammemes:
        return ""
    form = reading.features()
    if "Impe" in reading.grammemes or form.get("tense") == "past" and form.get(
            "gender") == "neuter":
        return "none"
    return "may" if form.get("person") == "third" and form.get("number") == "singular" else "one"


def learn(lines: Sequence[Sequence[str]]) -> dict[str, list[int]]:
    """For each verb heard mostly in the form of no one: how often in it and how often in one of
    someone; and where something to do follows, how often in it, in what may be it, in others."""
    known: dict[str, tuple[str, str]] = {}

    def of(word: str) -> tuple[str, str]:
        if word not in known:
            first = next(iter(DEFAULT_MORPHOLOGY.parse_word(word)), None)
            known[word] = ("", "") if first is None else (first.lemma, _form(first))
        return known[word]

    met: dict[str, Counter] = {}
    for line in lines:
        forms = [of(w) for w in line]
        for i, (lemma, form) in enumerate(forms):
            if form in {"", "do"}:
                continue
            counted = met.setdefault(lemma, Counter())
            counted[form] += 1
            for word, (_lemma, next_) in zip(line[i + 1:i + 1 + _NEAR], forms[i + 1:],
                                             strict=False):
                if next_ == "do":
                    counted[form + " do"] += 1
                if next_ or not word[:1].isalnum():
                    break
    found = {lemma: [c[k] for k in ("none", "one", "none do", "may do", "one do")]
             for lemma, c in sorted(met.items()) if lemma != "быть"}
    return {lemma: told for lemma, told in found.items() if _may_be(told, True)}


def _of_what(word: str) -> bool:
    """«врача», «ничего»: said of a thing that is not there, and not of who does something."""
    from debilgi.language.time_spans import _CALENDAR

    readings = DEFAULT_MORPHOLOGY.parse_word(word)
    if any(r.lemma in {"ничто", "никто"} and r.case == "genitive" for r in readings):
        return True
    return bool(readings) and readings[0].part_of_speech in {"noun", "pronoun"} and (
        readings[0].lemma not in {"что", "кто"} | _CALENDAR) and any(
        r.case == "genitive" for r in readings) and all(r.case != "nominative" for r in readings)


def _not_done(line: Sequence[str]):
    """Each «не» with its verb: the verb, its form, and whether what is not there stands near."""
    for i, word in enumerate(line[:-1]):
        if word != "не":
            continue
        first = next(iter(DEFAULT_MORPHOLOGY.parse_word(line[i + 1])), None)
        if first is None or (form := _form(first)) in {"", "do"}:
            continue
        near = named = False
        for way in (range(i - 1, max(-1, i - 1 - _NEAR), -1),
                    range(i + 2, min(len(line), i + 2 + _NEAR))):
            for j in way:
                other = next(iter(DEFAULT_MORPHOLOGY.parse_word(line[j])), None)
                if other is None or not line[j][:1].isalnum() or _form(other):
                    break
                named = named or other.case == "nominative" and not _of_what(line[j]) and (
                    other.part_of_speech in {"noun", "pronoun"})
                near = near or _of_what(line[j]) and not (j and any(
                    r.part_of_speech in {"preposition", "numeral"}
                    for r in DEFAULT_MORPHOLOGY.parse_word(line[j - 1])))
        # («он ничего не скажет»: there someone does it)
        yield first.lemma, form, near and (form == "one" or not named)


def _does_to_none(verb: str) -> bool:
    """«Выйти»: whoever does it does it to nothing, so what is not there is hardly theirs."""
    return all(r.features().get("transitivity") == "intransitive"
               for r in DEFAULT_MORPHOLOGY.parse_word(verb) if r.lemma == verb)


def learn_missing(lines: Sequence[Sequence[str]]) -> list[str]:
    """The verbs that of what is not there tell in the form of no one («врача не оказалось»,
    «ничего не вышло»), and in the form of someone hardly ever («ничего не боюсь»)."""
    met: dict[str, Counter] = {}
    for line in lines:
        if "не" in line:
            for lemma, form, near in _not_done(line):
                met.setdefault(lemma, Counter())["one" if form == "one" else "none", near] += 1

    someone = [sum(told["one", near] for told in met.values()) for near in (True, False)]
    usual = (someone[0] + 1) / (sum(someone) + 2)  # so often it stands by any verb

    def share(told, who: str) -> float:
        return told[who, True] / (told[who, True] + told[who, False] + _DOUBT)

    def by_luck(told) -> float:
        near, size = told["none", True], told["none", True] + told["none", False]
        return 1 - sum(exp(lgamma(size + 1) - lgamma(k + 1) - lgamma(size - k + 1)
                           + k * log(usual) + (size - k) * log(1 - usual)) for k in range(near))

    return sorted(lemma for lemma, told in met.items() if lemma != "быть"
                  and told["none", True] >= 2
                  and share(told, "none") >= _TIMES * share(told, "one")
                  and (_does_to_none(lemma) or by_luck(told) < _LUCK))


def missing_by_someone(line: Sequence[str], verb: str) -> bool:
    """«Врача там не окажусь»: what is not there, with someone who does it by the form alone."""
    from debilgi.language.heard_forms import heard

    book = heard()
    return book is not None and verb in book.of_missing and any(
        lemma == verb and form == "one" and near for lemma, form, near in _not_done(line))


def _share(none: int, one: int) -> float:
    return none / (none + one + _DOUBT)


def _may_be(told: Sequence[int], to_do: bool) -> bool:
    none, one, do_none, do_may, do_one = told
    return _share(none, one) >= _MOSTLY or to_do and _share(do_none + do_may, do_one) >= _MOSTLY


def _told(verb: str) -> Sequence[int] | None:
    """``None``: no one told anything of any verb."""
    from debilgi.language.heard_forms import heard

    book = heard()
    return book.no_ones.get(verb, (0,) * 5) if book is not None and book.no_ones else None


def never_of_one(verb: str, unsaid: bool = False) -> bool:
    """With something to do after it nobody is ever the one who does it («он пришёлся уйти»).
    ``unsaid``: nobody is named, and only the form says that someone does («понадоблюсь»)."""
    _none, _one, do_none, do_may, do_one = _told(verb) or (0,) * 5
    return _share(do_none, do_one) >= _HARDLY or unsaid and not do_one and (
        _share(do_may + do_none, 0) >= _HARDLY)


def of_none(verb, clause, tokens) -> bool:
    """Whether the doing of a clause with nobody for it is nobody's."""
    from debilgi.config import thought_parts_enabled

    if verb is None or not thought_parts_enabled():
        return False
    if verb.part_of_speech != "verb":
        return verb == needed_of_none(clause, tokens)
    form = dict(verb.grammatical_features)
    past = form.get("tense") == "past" and form.get("number") == "singular" and (
        form.get("gender") == "neuter")
    if not (past or "Impe" in verb.grammemes or form.get("person") == "third"
            and form.get("number") == "singular"):
        return False
    to_do = any("INFN" in t.grammemes for t in tokens)
    told = _told(verb.lemma)
    if told is None:  # with no book only the form itself can say so
        return past and to_do and bool(clause.indirect_object_indices)
    # («завтра понесёт книгу»: now or later, one who is not named may do it as well)
    return _may_be(told, to_do) and (past or to_do or "Impe" in verb.grammemes
                                     or _share(*told[:2]) >= _HARDLY)


def needed_of_none(clause, tokens):
    """«Мне надо идти», «здесь нельзя курить»: the word that says of something to do how it is
    with it, where no verb does."""
    from debilgi.config import thought_parts_enabled

    at = clause.predicate_index
    if not thought_parts_enabled() or at is None or tokens[at].part_of_speech != "predicate" or (
            sum("INFN" in t.grammemes for t in tokens) != 1) or (
            clause.subject_indices and what_to_do_it_to(clause, tokens) is None):
        return None
    to_do = next(t.index for t in tokens if "INFN" in t.grammemes)
    if any(not t.surface[:1].isalnum() for t in tokens[min(at, to_do):max(at, to_do)]):
        return None  # «нет, даже перешагнуть»
    if to_do < at and to_do and tokens[to_do - 1].lemma == "не":
        return None  # «заимствование не есть плохо»: it is the doing that is not, and not the need
    return tokens[at]


def done_to_by_none(thing, verb, tokens) -> bool:
    """«Масло класть не понадобится»: the one thing that could be the doer of a verb that nobody
    ever does beside something to do, and that may as well be what that is done to."""
    if verb is None or thing.part_of_speech != "noun" or not never_of_one(
            verb.lemma, True):
        return False
    to_do = [t for t in tokens if "INFN" in t.grammemes]
    return len(to_do) == 1 and any(
        r.features().get("transitivity") == "transitive" for r in DEFAULT_MORPHOLOGY.parse_word(
            to_do[0].surface)) and any(
        r.lemma == thing.lemma and r.case == "accusative"
        for r in DEFAULT_MORPHOLOGY.parse_word(thing.surface))


def what_to_do_it_to(clause, tokens) -> int | None:
    """«Окно можно открыть», «3 билета можно купить»: where nobody does it and nothing after says
    what it is done to, the one thing told before that has no other place."""
    at = clause.predicate_index
    if at is None or clause.direct_object_indices:
        return None
    to_do = [t for t in tokens if "INFN" in t.grammemes]
    if len(to_do) != 1 or not any(
            r.features().get("transitivity") == "transitive"
            for r in DEFAULT_MORPHOLOGY.parse_word(to_do[0].surface)):
        return None
    things = [t for t in tokens if t.part_of_speech in {"noun", "pronoun"} and (
        t.index in clause.subject_indices or t.semantic_role == "unassigned_content")]
    if len(things) != 1 or things[0].index > min(at, to_do[0].index):
        return None
    thing = things[0]
    if any(r.part_of_speech == "adverb" for r in DEFAULT_MORPHOLOGY.parse_word(thing.surface)):
        return None  # «дома нужно убрать»
    so_many = thing.index and tokens[thing.index - 1].part_of_speech == "number"
    return thing.index if so_many or any(
        r.lemma == thing.lemma and r.case == "accusative"
        for r in DEFAULT_MORPHOLOGY.parse_word(thing.surface)) else None


def nobodys(thought) -> bool:
    """A thought of a doing with nobody for it."""
    return thought.predicate.lemma != "быть" and thought.predicate_class != "dialogue_act" and all(
        d.role != "subject" for d in thought.dependencies) and any(
        d.role in {"action_complement", "indirect_object"} for d in thought.dependencies)


# how such a line goes; what is to be done brings its own things after it
_BEFORE, _AFTER = ("cause", "indirect_object", "manner"), ("location", "topic")


def said(thought, whether: bool = False) -> str | None:
    """The words of a thought of nobody's doing, without the mark that closes them. ``whether``: as
    what is not known («можно ли открыть окно»)."""
    from debilgi.config import thought_parts_enabled
    from debilgi.language.productive_nlg import realize_argument

    if not thought_parts_enabled() or not nobodys(thought):
        return None
    held: dict[str, list] = {}
    for d in thought.dependencies:
        held.setdefault(d.role, []).append(d)
    if set(held) - {*_BEFORE, *_AFTER, "action_complement", "direct_object"} or any(
            len(ds) > 1 for role, ds in held.items() if role != "direct_object"):
        return None
    to_do = held.get("action_complement")
    lemma = to_do[0].argument.head.lemma if to_do else thought.predicate.lemma

    def words(role: str) -> list[str]:
        return [realize_argument(d.argument, predicate_lemma=lemma, role=role)
                for d in held.get(role, ())]

    doing = [thought.predicate.surface.casefold()]
    if thought.negated:
        doing.insert(0, "не")
    # («тебе надо идти домой», but «здесь нельзя курить»)
    late = ["manner"] if to_do and "indirect_object" in held else []
    parts = {**{r: words(r) for r in held if r != "action_complement"}, "doing": doing,
             "to do": [to_do[0].argument.head.lemma] if to_do else []}
    order = [*(r for r in _BEFORE if r not in late), "doing", "to do", "direct_object", *late,
             *_AFTER]
    if whether:
        parts["doing"] = [*doing, "ли"]
    if (first := "doing" if whether else thought.focus_role) in parts:
        order = [first, *(r for r in order if r != first)]
    found = [w for r in order for w in parts.get(r, ())]
    return " ".join(found) if all(found) else None



def says_it(thought, text: str) -> bool:
    """The words read back are the very thought («Маше удалось поймать рыбу.»)."""
    from debilgi.config import thought_parts_enabled
    from debilgi.language.semantic_graph import proposition_key, read_thoughts

    if not thought_parts_enabled() or not nobodys(thought):
        return False
    heard = read_thoughts(text.split(", ", 1)[1] if (
        "guess" in thought.evidence or thought.response_polarity is not None) and ", " in text
        else text, perspective="self")
    return len(heard) == 1 and heard[0].clause_kind == thought.clause_kind and (
        proposition_key(heard[0]) == proposition_key(thought))
