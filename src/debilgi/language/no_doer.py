"""Doings that nobody does: «мне пришлось уйти», «Оле не спится», «в лесу стемнело».

The verb stands in the form of no one, nothing in the line could be who did it, and who it befell
stands in the dative. Which verbs are said so is no list: people say «пришлось» and hardly ever
«он пришёлся» with something to do after it, while «решил», «решила» are said of someone. That is
counted from lines of talk and kept in the book of heard forms.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from debilgi.language.morphology import DEFAULT_MORPHOLOGY

_DOUBT = 0.5     # what is still to be heard counts so much against it
_MOSTLY = 0.75   # said of no one so often, it may be read so
_HARDLY = 0.85   # and so often, it is hardly ever said of someone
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
            sum("INFN" in t.grammemes for t in tokens) != 1) or clause.subject_indices:
        return None
    to_do = next(t.index for t in tokens if "INFN" in t.grammemes)
    if any(not t.surface[:1].isalnum() for t in tokens[min(at, to_do):max(at, to_do)]):
        return None  # «нет, даже перешагнуть»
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


def nobodys(thought) -> bool:
    """A thought of a doing with nobody for it."""
    return thought.predicate.lemma != "быть" and thought.predicate_class != "dialogue_act" and all(
        d.role != "subject" for d in thought.dependencies) and any(
        d.role in {"action_complement", "indirect_object"} for d in thought.dependencies)


# how such a line goes; what is to be done brings its own things after it
_BEFORE, _AFTER = ("cause", "indirect_object", "manner"), ("location", "topic")


def said(thought) -> str | None:
    """The words of a thought of nobody's doing, without the mark that closes them."""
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
    if (first := thought.focus_role) in parts:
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
