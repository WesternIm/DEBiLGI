"""What a line leaves out because the words beside it say it (``DEBILGI_THOUGHT_PARTS``).

A comma between two clauses is often not written («Света сказала что Игорь уволился»), and the
second of two like clauses says only what is new in it («Дима не купил телефон, а Рома купил»,
«…, а Рома нет»). Both are put back from the line itself before a thought of it is kept.
"""

from __future__ import annotations

import re
from dataclasses import replace

from debilgi.language.productive_nlg import ConceptLexeme

SAID_THROUGH = "said_through"
_TURNS = {"нет": False, "да": True, "тоже": None, "также": None}
# before these words a subordinate one is part of them, or begins the line's own question
_HOLDS_ON = frozenset({"а", "и", "но", "или", "ну", "не", "ни", "то", "тем", "так", "потому", "да",
                       "лишь", "только", "даже", "как", "вот", "кое", "за", "на", "по", "с", "о",
                       "об", "в", "к", "от", "до", "из", "у", "для", "про", "без", "через", "со"})


def with_commas(text: str) -> str:
    """The line with a comma before a subordinate word that stands between two doings, each with
    a form of its own, and has none."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.structured_utterance import _SUBORDINATE_MARKERS

    text = re.sub(r"(?i)^\s*то есть,?\s+(?=\S)", "", text)  # it only leads the line in
    words = list(re.finditer(r"[^\W_]+(?:-[^\W_]+)*", text))
    low = [w.group().casefold() for w in words]
    if len(words) < 4 or not set(low[1:]) & set(_SUBORDINATE_MARKERS):
        return text

    def does(i: int) -> bool:
        first = next(iter(DEFAULT_MORPHOLOGY.parse_word(low[i])), None)
        return first is not None and first.part_of_speech == "verb" and bool(
            first.tense) and first.is_known

    def is_so(i: int) -> bool:
        """«Аня права»: a quality told of someone is as good as a doing."""
        return low[i - 1] not in _HOLDS_ON and any(
            "ADJS" in r.grammemes or "PRTS" in r.grammemes for r in
            DEFAULT_MORPHOLOGY.parse_word(low[i])) and any(
            r.case == "nominative" and r.part_of_speech in {"noun", "pronoun"}
            for r in DEFAULT_MORPHOLOGY.parse_word(low[i - 1]))

    def apart(i: int) -> bool:
        return bool(re.search(r"[,.;:!?()«»\"—–]", text[words[i - 1].end():words[i].start()]))

    put = []
    for i in range(1, len(words) - 1):
        if low[i] not in _SUBORDINATE_MARKERS or apart(i) or low[i - 1] in _HOLDS_ON or (
                low[i] in {"пока", "раз", "хоть", "будто", "словно"}):
            continue
        start = next((k for k in range(i - 1, 0, -1) if apart(k)), 0)
        end = next((k for k in range(i + 1, len(words)) if apart(k)), len(words))
        # the doing before stands close: «сказала что», «знаю что», «ушёл когда»
        if any(does(k) for k in range(max(start, i - 3), i)) and any(
                does(k) or k > i + 1 and is_so(k) for k in range(i + 1, end)):
            put.append(words[i - 1].end())
    for at in reversed(put):
        text = f"{text[:at]},{text[at:]}"
    return text


def said_through(line: str, thoughts, read) -> tuple:
    """The thoughts of a line with what its second clause leaves to the first put back."""
    from debilgi.language.semantic_graph import proposition_key

    thoughts = tuple(thoughts)
    if len(thoughts) == 2:
        one, other = thoughts
        held = {d.role: d for d in one.dependencies}
        own = {d.role: d.argument for d in other.dependencies}
        if (one.clause_kind == other.clause_kind == "statement"
                and one.predicate.lemma == other.predicate.lemma != "быть"
                and set(own) == {"subject"} and "subject" in held and len(held) > 1
                and held["subject"].argument.head.lemma != own["subject"].head.lemma
                and not {"content", "condition", "unread"} & set(held)):
            return one, replace(
                other, evidence=(*other.evidence, SAID_THROUGH), dependencies=(
                    *other.dependencies, *(d for d in one.dependencies if d.role != "subject")))
        return thoughts
    if len(thoughts) != 1 or thoughts[0].clause_kind != "statement" or (
            thoughts[0].predicate_class != "lexical"):
        return thoughts
    told = thoughts[0]
    tail = re.search(r"(?i)[,.;]?\s+(а|и|но|зато)\s+([^,.;:!?]+?)\s+(нет|да|тоже|также)"
                     r"\s*[.!)]*\s*$",
                     line)
    if tail is None:
        return thoughts
    # who it is said of now, read where nothing but them is said
    found = [d.argument for form in ("спит", "спят") for t in read(f"{tail[2]} {form}")
             for d in t.dependencies if len(t.dependencies) == 1 and d.role == "subject"]
    if not found:
        return thoughts
    who = found[0]
    living = dict(who.head.features).get("animacy")
    places = [d for d in told.dependencies if d.role in {"subject", "direct_object"}
              and not d.argument.preposition
              and (d.argument.head.part_of_speech == "pronoun"
                   or dict(d.argument.head.features).get("animacy") == living)]
    if len(places) != 1 or places[0].argument.head.lemma == who.head.lemma:
        return thoughts  # «Петя любит Олю, а Вася нет»: either may be meant
    says = _TURNS[tail[3].casefold()]
    if says is not None and says != told.negated:
        return thoughts  # «купил, а Рома да» sets nothing against what was told
    new = replace(told, negated=told.negated if says is None else not says, evidence=(
        *told.evidence, SAID_THROUGH), dependencies=tuple(
        replace(d, argument=replace(who, grammatical_case=d.argument.grammatical_case))
        if d is places[0] else d for d in told.dependencies))
    return (told, new) if proposition_key(new) != proposition_key(told) else thoughts


def in_degree(line: str, read) -> tuple:
    """«Петя самый умный»: the word that says how far a quality goes is put beside the quality,
    once the line is read without it."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    words = list(re.finditer(r"[^\W\d_]+", line))
    for word, after in zip(words, words[1:], strict=False):
        first = next(iter(DEFAULT_MORPHOLOGY.parse_word(word.group().casefold())), None)
        quality = next(iter(DEFAULT_MORPHOLOGY.parse_word(after.group().casefold())), None)
        if first is None or quality is None or first.lemma != "самый" or (
                quality.part_of_speech not in {"adjective", "participle"}):
            continue
        thoughts = read(line[:word.start()] + line[after.start():])
        said = after.group().casefold()
        if len(thoughts) == 1 and any(
                d.role == "predicate_complement" and d.argument.head.surface.casefold() == said
                for d in thoughts[0].dependencies):
            degree = ConceptLexeme(first.lemma, word.group().casefold(), first.part_of_speech, (
                ("case", first.case), ("gender", first.gender), ("number", first.number)))
            return (replace(thoughts[0], dependencies=tuple(
                replace(d, argument=replace(d.argument, modifiers=(degree, *d.argument.modifiers)))
                if d.role == "predicate_complement" else d for d in thoughts[0].dependencies)),)
    return ()
