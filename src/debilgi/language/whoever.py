"""«Кто не работает, тот не ест», «Все, кто спит, молчат», «Глеб любит всех, кто поёт»
(``DEBILGI_THOUGHT_ASKING``).

What is said of whoever does something is a condition with nobody named in it: «Если кто-то спит,
то кто-то молчит». It is read with a name put in the place of whoever that is, and kept with
«кто-то» there. When something is asked, it is told of each one spoken of, and all that is known of
conditions goes on from there: what follows, what cannot be, and what stays open.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace
from functools import partial

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument, ConceptLexeme

ANYONE = "кто-то"
_NAMES = ("Олег", "Игорь", "Антон")  # (one the line does not speak of stands for whoever it is)
_CASES = ("nominative", "accusative", "dative")
_OWN = {"accusative": "себя", "dative": "себе"}
_MOST = 8  # so many are thought of at once
_WHO = r"(?:все|каждый|всякий|любой|те|тот)"
_FORMS = (
    re.compile(rf"(?P<who>{_WHO}),\s+кто\s+(?P<does>[^,]+),\s+(?:тот\s+|те\s+)?(?P<then>.+)", re.I),
    re.compile(r"кто\s+(?P<does>[^,]+),\s+(?P<who>тот|те)\s+(?P<then>.+)", re.I),
)
_OF_THAT = re.compile(r"кто\s+(?P<does>[^,]+),\s+(?P<who>того|тому)\s+(?P<then>.+)", re.I)
_OF_ALL = re.compile(r"(?P<then>.+?)\s+(?P<who>всех|всем|каждого|каждому|тех|тем),\s+"
                     r"кто\s+(?P<does>[^,]+)", re.I)

# («только тех, кто …»: whom he shaves is one of them, and not that he shaves them all)
_ONLY = re.compile(r"(?P<all>(?:всех|всем)\s+(?:тех|тем)?\s*и\s+)?(?<!\w)только\s+(?=т)", re.I)


def read(text: str, reader: Callable[[str], tuple[ClauseThought, ...]]
         ) -> tuple[ClauseThought, ...]:
    if (line := text.strip()).endswith("?"):
        return ()
    line = line.rstrip(".! ")
    name = next((n for n in _NAMES if n[:-1].casefold() not in line.casefold()), None)
    if name is None:
        return ()
    only = _ONLY.search(line)
    both = only is not None and only["all"] is not None
    line = line if only is None else line[:only.start()] + line[only.end():]
    turned = only is not None and not both
    if (said := next((m for form in _FORMS if (m := form.fullmatch(line))), None)) is not None:
        then = _of_one(said["then"], said["who"].casefold() in {"все", "те"})
        then = then and f"{name} {then}"
    elif (said := _OF_ALL.fullmatch(line) or _OF_THAT.fullmatch(line)) is not None:
        case = "dative" if said["who"].casefold() in {
            "всем", "каждому", "тем", "тому"} else "accusative"
        form = DEFAULT_MORPHOLOGY.inflect(name.casefold(), case=case, number="singular")
        then = form and " ".join((said["then"], form.capitalize()) if said.re is _OF_ALL else (
            form.capitalize(), said["then"]))
    else:
        return ()
    if not then:
        return ()
    does, found = f"{name} {said['does']}", []
    for one, other in ((does, then), (then, does)) if both else (
            ((then, does),) if turned else ((does, then),)):
        so = reader(f"Если {one}, то {other}.")
        if len(so) != 1 or not any(d.role == "condition" for d in so[0].dependencies):
            return ()
        found.append(_with(so[0], name.casefold(), ANYONE))
    return tuple(found)


def _of_one(clause: str, many: bool) -> str | None:
    """«молчат» → «молчит»: what is told of all of them, told of one."""
    if not many:
        return clause
    words = clause.split()
    for at, word in enumerate(words):
        r = DEFAULT_MORPHOLOGY.best(word.casefold())
        if r is None or r.part_of_speech not in {"verb", "adjective", "noun", "participle"}:
            continue
        if r.number == "plural" and r.part_of_speech == "verb":
            how = {"tense": r.tense, "number": "singular", **(
                {"gender": "masculine"} if r.tense == "past" else {"person": "third"})}
        elif r.part_of_speech in {"adjective", "noun", "participle"} and at == 0 and (
                plural := next((p for p in DEFAULT_MORPHOLOGY.parse_word(word.casefold()) if (
                    p.case, p.number) == ("nominative", "plural")), None)) is not None:
            r = plural
            how = {"case": "nominative", "number": "singular", **(
                {} if r.part_of_speech == "noun" else {"gender": "masculine"})}
        else:
            return None
        one = DEFAULT_MORPHOLOGY.inflect(r.lemma, **how)
        return one and " ".join((*words[:at], one, *words[at + 1:]))
    return None


def _with(thought: ClauseThought, one: str, other: str) -> ClauseThought:
    """The same told of another one: by name, and in the condition too."""
    lexeme = DEFAULT_MORPHOLOGY.best(other)
    gender = lexeme.gender if lexeme is not None and other != ANYONE else None

    def its(argument: ConceptArgument, role: str) -> ConceptArgument:
        head = argument.head
        if role == "condition":
            said = head.surface
            for case in _CASES:
                form, put = (word if case == "nominative" else DEFAULT_MORPHOLOGY.inflect(
                    word, case=case, number="singular") for word in (one, other))
                if form and put:
                    if (own := _OWN.get(case)) and other != ANYONE and re.search(
                            rf"(?<![\w-]){re.escape(other)}(?![\w-])", said, re.I):
                        put = own  # («если Глеб бреет Глеба» is of himself)
                    elif other != ANYONE:
                        put = put[:1].upper() + put[1:]
                    said = re.sub(
                        rf"(?<![\w-]){re.escape(form)}(?![\w-])((?:\s+не)?)((?:\s+[\w-]+)?)",
                        partial(_put, put, gender if case == "nominative" else None), said,
                        flags=re.I)
            return replace(argument, head=replace(head, surface=said, lemma=said.casefold()))
        if head.lemma != one:
            return argument
        case = argument.grammatical_case or "nominative"
        form = other if case == "nominative" else DEFAULT_MORPHOLOGY.inflect(
            other, case=case, number="singular")
        features = {**dict(head.features), **({"gender": lexeme.gender} if (
            lexeme is not None and lexeme.gender) else {})}
        return replace(argument, head=ConceptLexeme(
            other, form or other, "pronoun" if other == ANYONE else "noun",
            tuple(sorted(features.items()))))

    held = tuple(replace(d, argument=its(d.argument, d.role)) for d in thought.dependencies)
    by = next((d.argument.head.lemma for d in held if d.role == "subject"), None)
    done = thought.predicate
    if gender and by == other and (fit := _agreeing(done.surface, gender)) != done.surface:
        done = replace(done, surface=fit, features=tuple(sorted({
            **dict(done.features), "gender": gender}.items())))
    return replace(thought, predicate=done, dependencies=tuple(
        replace(d, argument=replace(d.argument, head=ConceptLexeme("себя", "себя", "pronoun")))
        if d.role == "direct_object" and d.argument.head.lemma == by else d for d in held))


def _put(name: str, gender: str | None, m: re.Match) -> str:
    return f"{name}{m[1]}" + (f" {_agreeing(m[2].strip(), gender)}" if m[2] else "")


def _agreeing(word: str, gender: str | None) -> str:
    """«сдал» of Оля: «сдала»."""
    r = DEFAULT_MORPHOLOGY.best(word.casefold()) if gender else None
    if r is None or r.part_of_speech != "verb" or (r.tense, r.number) != ("past", "singular"):
        return word
    return DEFAULT_MORPHOLOGY.inflect(
        r.lemma, tense="past", number="singular", gender=gender) or word


def _of_anyone(fact: ClauseThought) -> bool:
    return any(d.role == "condition" and "-то" in d.argument.head.surface
               or d.argument.head.lemma == ANYONE for d in fact.dependencies
               ) and any(d.role == "condition" for d in fact.dependencies)


def told_of_each(question: ClauseThought, facts: tuple[ClauseThought, ...]
                 ) -> tuple[tuple[ClauseThought, ClauseThought], ...]:
    """(what is told of whoever it is, the same told of one spoken of), for each of them."""
    rules = [f for f in facts if _of_anyone(f)]
    if not rules:
        return ()
    names = dict.fromkeys(
        a.head.lemma for t in (question, *facts) if t is question or not _of_anyone(t)
        for d in t.dependencies if d.role in {"subject", "direct_object", "indirect_object"}
        and (a := d.argument).head.part_of_speech == "noun" and not (
            a.modifiers or a.postmodifiers or a.preposition)
        and dict(a.head.features).get("number") != "plural"
        and dict(a.head.features).get("animacy") != "inanimate")
    return tuple((rule, _with(rule, ANYONE, name)) for name in list(names)[:_MOST]
                 for rule in rules)


__all__ = ["ANYONE", "read", "told_of_each"]
