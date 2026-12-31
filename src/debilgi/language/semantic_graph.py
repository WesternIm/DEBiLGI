"""Human propositions and scoped implications, independent of reply wording.

Only linguistic operators are built in. Predicates, states and consequences
come from observed messages. Forward chaining requires every premise; it never
uses missing evidence as negation or treats a capability as an actual action.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from os.path import commonprefix

import numpy as np

from debilgi.language.dialogue_obligations import thought_from_data
from debilgi.language.morphology import (
    DEFAULT_MORPHOLOGY,
    deictic_counterpart,
    deictic_person,
    person_cell,
)
from debilgi.language.no_doer import (
    done_to_by_none,
    needed_of_none,
    nobodys,
    of_none,
    what_to_do_it_to,
)
from debilgi.language.own_talk import by_voice
from debilgi.language.productive_nlg import (
    NAMES_IT,
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
    identity_graph,
)
from debilgi.language.read_once import read_once
from debilgi.language.structured_utterance import (
    _SUBORDINATE_MARKERS,
    StructuredUtterance,
    TokenInterpretation,
    analyze_structured_utterance,
)
from debilgi.language.time_spans import TIME, asked_time, of_the_kind, told_apart
from debilgi.language.tokenizer import tokenize

_UNSUPPORTED = {
    "бы",
    "либо",
    "или",
    "возможно",
    "наверное",
    "якобы",
    "вероятно",
    "кажется",
    "только",
    "вряд",
    "почти",
    "едва",
    "разве",
    "если",
    "когда",
}
# The reader's own words that say a thing is not sure (a closed class it already refuses to read
# as a fact); which of them a speaker uses is learned from how people speak.
_EPISTEMIC = frozenset({"возможно", "наверное", "вероятно", "кажется", "видимо", "похоже",
                        "пожалуй", "наверно"})
_RELATIVE = {
    "сейчас",
    "сегодня",
    "вчера",
    "завтра",
    "позавчера",
    "послезавтра",
    "тут",
    "там",
    "здесь",
}
_MODALS = {"мочь", "уметь", "хотеть"}


def _roles_reading() -> bool:
    from debilgi.config import thought_roles_enabled

    return thought_roles_enabled()
_THIRD_PERSON = {"он", "она", "оно", "они"}


@dataclass(frozen=True, slots=True)
class MeaningRecord:
    meaning_id: str
    source_event_id: str
    text: str
    kind: str
    premises: tuple[ClauseThought, ...]
    conclusions: tuple[ClauseThought, ...]
    claim_ids: tuple[str, ...] = ()
    # (``DEBILGI_THOUGHT_KNOWLEDGE``) where it came from: "" — the person said it in so many
    # words; "confirmed" — their yes or no to a guess of the agent's own; and the records it
    # rests on besides their word
    origin: str = ""
    rests_on: tuple[str, ...] = ()
    # (``DEBILGI_THOUGHT_REVISION``) the message it was told in last, and where in it
    told_last: tuple[str, int] | None = None


@dataclass(frozen=True, slots=True)
class MeaningProof:
    thought: ClauseThought
    source_event_ids: tuple[str, ...]
    rule_ids: tuple[str, ...] = ()
    premise_keys: tuple[tuple, ...] = ()
    claim_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MeaningQuery:
    kind: str
    proposition: ClauseThought | None
    assumption: ClauseThought | None = None


@dataclass(frozen=True, slots=True)
class MeaningGoal:
    action: ClauseThought
    evidence_id: str
    weight: float = 1.0


def spread_activation(seeds, edges, *, decay=0.78, threshold=0.025, max_depth=3):
    """Bounded synchronous currents over memory edges; never revisit a node.

    Incoming currents sum, outgoing currents decay at every hop. Cycles cannot
    manufacture evidence. The caller supplies conjunctive rule gates as edges.
    This operation does not materialize inferred claims or training examples.
    """
    frontier = dict(seeds)
    activated = dict(seeds)
    visited = set(seeds)
    for _ in range(max_depth):
        following = {}
        for source, target, weight in edges:
            if source in frontier and target not in visited:
                following[target] = following.get(target, 0.0) + frontier[source] * weight * decay
        frontier = {k: min(1.0, v) for k, v in following.items() if v >= threshold}
        if not frontier:
            break
        activated.update(frontier)
        visited.update(frontier)
    return activated


def _lexeme(
    token: TokenInterpretation, perspective: str, possessive_deixis: bool = False
) -> ConceptLexeme:
    lemma = token.lemma
    surface = token.corrected_form or token.surface
    features = dict(token.grammatical_features)
    if perspective == "user":
        counterpart = deictic_counterpart(
            lemma, possessives=possessive_deixis, inclusive_possessives=False
        )
        if counterpart:
            lemma = surface = counterpart
            cell = person_cell(counterpart)
            if cell and cell[2] == "personal":
                features["person"] = cell[0]
    from debilgi.config import thought_parts_enabled

    if thought_parts_enabled() and "COMP" in token.grammemes and lemma != surface:
        features["degree"] = "comparative"  # «дом больше» is not «дом большой»
    if thought_parts_enabled() and "Supr" in token.grammemes:
        features["degree"] = "superlative"  # «простейший» is not «простой»
    return ConceptLexeme(
        lemma,
        surface,
        token.part_of_speech,
        tuple(features.items()),
        token.entity_kind,
        token.participant.ref if token.participant else None,
    )


def _toward_speaker(personal: str, perspective: str) -> str:
    if perspective != "user":
        return personal
    return deictic_counterpart(personal, possessives=False) or personal


def subject_of(thought: ClauseThought) -> ConceptArgument:
    """Who or what does it; of a thought no one does («Маше скучно»), a place left empty."""
    return next((dep.argument for dep in thought.dependencies if dep.role == "subject"),
                ConceptArgument(ConceptLexeme("", "", "pronoun")))


def with_subject(thought: ClauseThought, subject: ConceptArgument) -> ClauseThought:
    subject = replace(subject, grammatical_case="nominative")
    return replace(
        thought,
        dependencies=tuple(
            replace(dep, argument=subject) if dep.role == "subject" else dep
            for dep in thought.dependencies
        ),
    )


def variable_subject() -> ConceptArgument:
    return ConceptArgument(
        ConceptLexeme("@subject", "@subject", "pronoun", entity_kind="semantic_variable"),
        grammatical_case="nominative",
    )


_ASKED_ADVERB_ROLE = {
    "где": "location", "куда": "location", "откуда": "location",
    "как": "manner", "когда": "manner", "почему": "cause", "зачем": "cause",
}


def _agrees(modifier: ConceptLexeme, head: ConceptLexeme) -> bool:
    """A word that hangs on a noun as its attribute agrees with it in number and gender."""
    mine, its = dict(modifier.features), dict(head.features)
    if mine.get("number") and its.get("number") and mine["number"] != its["number"]:
        return False
    return not (
        mine.get("number", "singular") == "singular" and mine.get("gender")
        and its.get("gender") and mine["gender"] != its["gender"]
    )


def _agreeing(thought: ClauseThought) -> ClauseThought:
    """A copular complement keeps only the attributes that agree with it.

    In «Квас — это напиток» the neuter «это» does not agree with «напиток»: it marks the
    definition, it is not «этот напиток».
    """
    if thought.predicate_class != "copular":
        return thought
    dependencies = []
    for dep in thought.dependencies:
        argument = dep.argument
        if dep.role == "predicate_complement" and argument.head.part_of_speech == "noun":
            kept = tuple(m for m in argument.modifiers if _agrees(m, argument.head))
            if kept != argument.modifiers:
                dep = replace(dep, argument=replace(argument, modifiers=kept))
        dependencies.append(dep)
    return replace(thought, dependencies=tuple(dependencies))


def _agreeing_with(attribute: ConceptLexeme, noun: ConceptLexeme) -> ConceptLexeme:
    """The attribute inflected to the noun's gender and number («что такой квас» → «такой»)."""
    features = dict(noun.features)
    number = features.get("number", "singular")
    wanted = {"case": "nominative", "number": number}
    if number == "singular" and features.get("gender"):
        wanted["gender"] = features["gender"]
    surface = DEFAULT_MORPHOLOGY.inflect(attribute.lemma, **wanted) or attribute.surface
    return replace(attribute, surface=surface)


def _nominal_inquiry(structure: StructuredUtterance, perspective: str) -> ClauseThought | None:
    """«Что такое квас?», «Кто ты?»: a clause with no verb that asks what or who something is.

    The analyzer marks it (``construction="nominal_inquiry"``, implicit «быть»): its subject is
    the thing asked about and the asked word stands as the predicate complement. The thought is
    a copular question with the focus on that complement, the shape of the answer «Квас — это
    напиток».
    """
    clause = structure.clauses[0]
    index = clause.question_target_index
    from debilgi.config import own_word_enabled, thought_whole_line_enabled

    if index is None or len(clause.subject_indices) != 1:
        return None
    asked = structure.tokens[index]
    subject = structure.tokens[clause.subject_indices[0]]
    # («Кто директор Омеги?», «Кто брат Оли?»: whose they are is asked with them, and is no
    # answer to who they are)
    owned = _possessors(structure.tokens, clause) if thought_whole_line_enabled() and (
        asked.lemma == "кто") else {}
    chain = set(owned.get(subject.index, ()))
    if not (chain and chain >= set(clause.predicate_complement_indices)) and (
            clause.construction != "nominal_inquiry" or clause.implicit_predicate != "быть"
            or index not in clause.predicate_complement_indices):
        return None
    words = [t for t in structure.tokens if t.surface[:1].isalnum()]
    # a question by writing, its asked word at an edge of the clause («что такое квас», «ты
    # кто»): «у кого утро, а у кого обед» or «вот в чём дело» ask nothing
    if "?" not in structure.text or not words or asked.index not in {
            words[0].index, words[-1].index}:
        return None
    if asked.lemma not in {"что", "кто"} or subject.part_of_speech not in {"noun", "pronoun"}:
        return None
    if subject.lemma in {"что", "кто", "это"}:
        return None
    if dict(asked.grammatical_features).get("case") not in {None, "nominative"} or dict(
            subject.grammatical_features).get("case") not in {None, "nominative"}:
        return None  # «чем увлекаешься», «ты кем»: another case asks for another role
    after = structure.tokens[index + 1] if index + 1 < len(structure.tokens) else None
    held = {asked.index, subject.index} | ({after.index} if after is not None and (
        after.part_of_speech == "adjective") else set())
    held |= chain
    like = []  # (own word) «Что такое чёрная дыра?», «Кто такие белые медведи?»
    if own_word_enabled():
        at = subject.index - 1
        while at > asked.index and at not in held and structure.tokens[
                at].part_of_speech == "adjective":
            like.insert(0, _lexeme(structure.tokens[at], perspective, True))
            held.add(at)
            at -= 1
    # every other word only opens or links the line («а», «привет»): «кто ты по профессии» or
    # «что за работа» carry more than this reading keeps
    if any(t.index not in held and t.part_of_speech not in {"conjunction", "particle",
                                                             "interjection"}
           for t in words):
        return None
    # «такое» in «что такое» hangs on the asked word and is kept, so the question is said back
    # as it was asked
    attributes = (_lexeme(after, perspective),) if after is not None and (
        after.part_of_speech == "adjective" and after.index != subject.index) else ()
    if asked.lemma == "что" and not attributes:
        return None  # «а ты что?» asks back what the other does, not what a thing is
    # «такое» agrees with the neuter «что» («что такое сосиски»); with «кто» it agrees with the
    # one asked about («кто такая Маша»)
    governor = ConceptLexeme("что", "что", "pronoun", (("gender", "neuter"),
                                                      ("number", "singular"))) if (
        asked.lemma == "что") else _lexeme(subject, perspective, True)
    attributes = tuple(_agreeing_with(a, governor) for a in attributes)
    tense = clause.semantic_time.tense or "present"
    return ClauseThought(
        ConceptLexeme("быть", "быть", "verb", (("tense", tense),)),
        (
            SemanticDependency("subject", ConceptArgument(
                _lexeme(subject, perspective, True), tuple(like), grammatical_case="nominative",
                postmodifiers=_possessor_lexemes(structure.tokens, owned, subject.index))),
            SemanticDependency("predicate_complement", ConceptArgument(
                ConceptLexeme(asked.lemma, asked.lemma, "pronoun",
                              (("case", "nominative"),)),
                postmodifiers=attributes, grammatical_case="nominative")),
        ),
        clause_kind="question",
        focus_role="predicate_complement",
        confidence=clause.confidence,
        evidence=("nominal_inquiry",),
        predicate_class="copular",
        semantic_time=clause.semantic_time,
    )


def read_thought(
    text: str | StructuredUtterance, *, perspective: str = "user", in_verb_line: bool = False
) -> ClauseThought | None:
    """One turn read into one thought, its question kept (``DEBILGI_THOUGHT_LANGUAGE``).

    ``parse_proposition(allow_question=True)`` reads what a question is about and drops that it
    asks: «Чем увлекаешься?» and «Я увлекаюсь.» give one thought. Here a question stays a
    question: a yes/no question is ``clause_kind="question"``; a question with an asked word puts
    that word into the role its answer fills (the role a noun in that case and with that
    preposition takes in a statement), with ``focus_role`` on it, as the agent's own questions
    are built (``assertion_memory``). A question whose asked word has no argument role
    («сколько», «чей») is not read: a thought that loses what is asked is a wrong thought. Off:
    ``None``.
    """
    from debilgi.config import thought_inference_enabled, thought_language_enabled

    if not thought_language_enabled():
        return None
    structure = (
        text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(text)
    )
    thought = parse_proposition(
        structure, perspective=perspective, allow_question=True, tree=True,
        possessive_deixis=True, action_object=True, evaluation=True, language=True,
        possessors=thought_inference_enabled(),
    )
    if thought is None and len(structure.clauses) == 1:
        from debilgi.config import thought_wide_enabled

        if thought_wide_enabled() and (named := _naming(structure, perspective)) is not None:
            return named
        return _nominal_inquiry(structure, perspective)
    from debilgi.config import thought_wide_enabled

    if thought is not None and thought_wide_enabled() and _zero_copula(thought, structure) and (
            in_verb_line or any(t.part_of_speech == "verb" for t in structure.tokens)):
        # (wide) a verbless reading of a part of a line that has a verb is a misreading: such a
        # part is a piece of a longer clause
        return None
    if thought is None or len(structure.clauses) != 1:
        return thought
    thought = _agreeing(thought)
    if thought_inference_enabled() and "?" not in structure.text:
        thought = _had_one(thought)
    clause = structure.clauses[0]
    index = clause.question_target_index
    words = [t for t in structure.tokens if t.surface[:1].isalnum()]
    lead = next((t for t in words if t.part_of_speech not in {"conjunction", "particle",
                                                               "interjection"}), None)
    # Writing marks a question by «?»; without it only an asked word that opens the clause
    # and is not «как» + noun (a likeness: «как раз», «как солнышко») asks.
    asks = "?" in structure.text or (
        clause.clause_kind == "question" and index is not None and lead is not None
        and lead.index == index and not (
            structure.tokens[index].lemma == "как" and index + 1 < len(structure.tokens)
            and structure.tokens[index + 1].part_of_speech == "noun"))
    if not asks:
        return thought
    if index is None:
        return replace(thought, clause_kind="question", focus_role=None)
    token = structure.tokens[index]
    present = next(
        (d.role for d in thought.dependencies if d.argument.head.lemma == token.lemma), None
    )
    if present is None and thought_inference_enabled():
        # (inference) «В каком городе живёт Петя?»: the asked word modifies the thing asked
        # for, so its role is the one asked
        present = next((d.role for d in thought.dependencies
                        if any(m.lemma == token.lemma for m in d.argument.modifiers)), None)
    if present is not None:  # «какая у тебя машина?»: the asked word already has its role
        return replace(thought, clause_kind="question", focus_role=present)
    before = structure.tokens[index - 1] if index else None
    preposition = before.lemma if before is not None and before.part_of_speech == (
        "preposition") else None
    case = dict(token.grammatical_features).get("case")
    roles = {d.role for d in thought.dependencies}
    if token.lemma in _ASKED_ADVERB_ROLE:
        role, case = _ASKED_ADVERB_ROLE[token.lemma], None
    elif token.lemma not in {"что", "кто"}:
        return None
    elif preposition is not None:
        # the role the statement reading gives a noun after this preposition («на врача»,
        # «с другом»), so the question and its answer meet on one role
        from debilgi.language.structured_utterance import _complement_role

        role = "location" if _complement_role(preposition).startswith("location") else "topic"
    elif case == "dative":
        role = "indirect_object"
    elif case in {None, "nominative"} and "subject" not in roles and not (
            nobodys(thought) and token.lemma == "что"):
        role, case = "subject", "nominative"
    else:
        role, case = "direct_object", case or "accusative"
    if role in roles and role not in {"manner", "cause"}:
        return None
    asked = SemanticDependency(role, ConceptArgument(
        ConceptLexeme(token.lemma, token.lemma, "adverb" if case is None else "pronoun"),
        preposition=preposition, grammatical_case=case,
    ))
    return replace(
        thought, clause_kind="question", focus_role=role,
        dependencies=(*thought.dependencies, asked),
    )


def _naming(structure: StructuredUtterance, perspective: str) -> ClauseThought | None:
    """(wide) «Меня зовут Олег», «Брата Оли зовут Петя», «Как тебя зовут?»: the impersonal
    «звать» names the one in the accusative with the other noun. Read as the thought the agent
    keeps a name in: «называться», the named the subject, the name the complement; a question
    with «как» asks for the name. Anything else in the line, and it is not read."""
    tokens = structure.tokens
    clause = structure.clauses[0]
    verbs = [t for t in tokens if t.part_of_speech == "verb"]
    if len(verbs) != 1 or verbs[0].lemma != "звать" or dict(
            verbs[0].grammatical_features).get("number") != "plural":
        return None
    verb = verbs[0]
    owned = _possessors(tokens, clause)
    held = {j for run in owned.values() for j in run}
    nouns = [t for t in tokens if t.part_of_speech in {"noun", "pronoun"} and t.index not in held]
    from debilgi.config import thought_parts_enabled

    parts = thought_parts_enabled()
    asked = parts and "?" in structure.text and any(t.lemma == "как" for t in tokens)
    # (parts) «моего кота зовут Барсик»: whose and whom look alike; asked, it may stand after
    named = [t for t in nouns if (dict(t.grammatical_features).get("case") == "accusative" or (
        parts and t.index < verb.index and "accusative" in _cases(t)))
             and (t.part_of_speech == "pronoun" or t.index < verb.index or asked)]
    if len(named) != 1:
        return None
    who = named[0]
    names = [t for t in nouns if t is not who and t.index > verb.index]
    asked = any(t.lemma == "как" for t in tokens if t.index < who.index or parts) and "?" in (
        structure.text)
    if len(names) != (0 if asked else 1):
        return None
    rest = {verb.index, who.index, *held, *(t.index for t in names)}
    modifiers = [t for t in tokens if t.index < who.index and t.part_of_speech == "adjective"]
    rest.update(t.index for t in modifiers)
    if any(t.index not in rest and t.surface[:1].isalnum() and t.lemma != "как"
           for t in tokens):
        return None
    subject = _lexeme(who, perspective, True)
    subject = replace(subject, features=tuple(
        (k, v) for k, v in subject.features if k != "case") + (("case", "nominative"),))
    if asked:
        name = ConceptLexeme("как", "как", "adverb")
    else:
        token = names[0]
        name = replace(_lexeme(token, perspective, True), features=tuple(
            (k, v) for k, v in token.grammatical_features if k != "case") + (
                ("case", "nominative"),))
    tense = dict(verb.grammatical_features).get("tense") or "present"
    return ClauseThought(
        ConceptLexeme("называться", "называться", "verb", (("tense", tense),)),
        (
            SemanticDependency("subject", ConceptArgument(
                subject, tuple(_lexeme(t, perspective, True) for t in modifiers),
                grammatical_case="nominative",
                postmodifiers=_possessor_lexemes(tokens, owned, who.index))),
            SemanticDependency("predicate_complement", ConceptArgument(
                name, grammatical_case="nominative")),
        ),
        clause_kind="question" if asked else "statement",
        focus_role="predicate_complement" if asked else None,
        predicate_class="copular",
    )


_COMMA_PARTS = re.compile(r"\s*[,;]\s*|\s+[-—–]\s+")


def _clause_texts(structure: StructuredUtterance) -> tuple[str, ...]:
    """The words of each clause as written, its own closing «?» or «!» kept.

    Tokens carry no offsets, so each is found again in the text after the one before it; the
    writing (capitals of a name, «ё») stays as the person wrote it.
    """
    return tuple(_clause_texts_by_index(structure).values())


def _clause_texts_by_index(structure: StructuredUtterance) -> dict[int, str]:
    """``_clause_texts`` by the index of each clause."""
    text, low, cursor, spans = structure.text, structure.text.lower(), 0, []
    for token in structure.tokens:
        found = low.find(token.surface.lower(), cursor) if token.surface else -1
        if found < 0:
            return {}
        spans.append((found, found + len(token.surface)))
        cursor = found + len(token.surface)
    pieces = {}
    for clause in structure.clauses:
        end = clause.token_end
        while end < len(structure.tokens) and not structure.tokens[end].surface[:1].isalnum() \
                and structure.tokens[end].surface[:1] in "?!.…":
            end += 1
        if clause.token_start >= len(spans) or end <= clause.token_start:
            continue
        piece = text[spans[clause.token_start][0]:spans[end - 1][1]].strip(" ,;:-—")
        if piece:
            pieces[clause.clause_index] = piece
    return pieces


def _held_clause(structure, index: int, piece: str, read):
    """(``DEBILGI_THOUGHT_PARTS``) «Кто сказал, что Игорь уволился?»: the «что» that only opens a
    held clause is no part of what is held. It opens it where something stands between it and the
    doing, and the doing takes no thing, has its own, or the question is about who holds it."""
    from debilgi.config import thought_parts_enabled
    from debilgi.language.soundness import _takes

    link = next((k for k in structure.clause_links if k.child_clause_index == index
                 and k.relation == "ccomp"), None)
    opened = re.match(r"(?i)что\s+", piece)
    if link is None or opened is None or not thought_parts_enabled():
        return None
    found = read(piece[opened.end():].rstrip(" ?"))
    if found is None:
        return None
    if any(d.role == "direct_object" for d in found.dependencies) or _takes(
            found.predicate) is False or found.predicate.lemma == "быть":
        return found
    clause, above = (next((c for c in structure.clauses if c.clause_index == i), None)
                     for i in (index, link.parent_clause_index))
    asks = above is not None and any(
        t.lemma in {"кто", "где", "когда", "почему", "зачем"}
        for t in structure.tokens[above.token_start:above.token_end])
    straight = clause is not None and clause.predicate_index is not None and (
        clause.predicate_index <= clause.token_start + 1)
    return found if asks and not straight else None


def embedded_question(text: str) -> str | None:
    """(``DEBILGI_THOUGHT_INTENT``) «Ты помнишь, где я живу?»: a question put to the addressee
    about a question it holds (an interrogative clause under the addressee's own doing) checks
    the addressee on that question, so the question to answer is the held one («где я живу?»).
    What people lead a question in with asks it as well («Подскажи, где …», ``leading_in``).
    ``None`` for any other line."""
    from debilgi.config import thought_heard_enabled
    from debilgi.language.leading_in import led_into

    if thought_heard_enabled() and (inner := led_into(text)) is not None and (
            re.search(r"\d", inner) or any(
                t.clause_kind == "question" and t.focus_role for t in read_thoughts(inner))):
        return inner
    if not text.rstrip().endswith("?"):
        return None
    structure = analyze_structured_utterance(text)
    pieces = _clause_texts_by_index(structure)
    for link in structure.clause_links:
        if link.relation != "ccomp:interrogative" or link.child_clause_index not in pieces:
            continue
        parent = next((c for c in structure.clauses
                       if c.clause_index == link.parent_clause_index), None)
        def second(index) -> bool:
            return dict(structure.tokens[index].grammatical_features).get("person") == "second"

        if parent is None or not (
                any(structure.tokens[i].part_of_speech == "pronoun" and second(i)
                    for i in parent.subject_indices)
                or not parent.subject_indices and parent.predicate_index is not None
                and second(parent.predicate_index)):
            continue
        return pieces[link.child_clause_index].rstrip("?!. ") + "?"
    return None


# (``DEBILGI_THOUGHT_EARS``) how the people of the server being heard use each verb
# (``dialogue_learning.WordIslands``), set around the reading of one turn by the reply service
HEARD_ISLANDS: ContextVar = ContextVar("heard_islands", default=None)


def _verb_takes(islands, verb: str, case: str, animate: bool) -> float:
    """The share of the words people put in ``case`` of ``verb`` that are (in)animate like this
    one; ``-1.0`` when no one was heard to fill that place."""
    alike = total = 0
    for slot, count in islands.fillers.items():
        if (len(slot) < 4 or slot[0] != verb or slot[1] is not None
                or not str(slot[2]).startswith(case)):
            continue
        total += count
        alike += count if bool(slot[3]) == animate else 0
    return alike / total if total else -1.0


def _heard_by_experience(thought: ClauseThought) -> ClauseThought:
    """«Что V N?» with N the same in its doer's and its object's form: the roles go the way the
    people of this server fill the verb (``DEBILGI_THOUGHT_EARS``); otherwise as read."""
    islands = HEARD_ISLANDS.get()
    if islands is None or thought.clause_kind != "question":
        return thought
    roles = {d.role: d for d in thought.dependencies}
    subject, obj = roles.get("subject"), roles.get("direct_object")
    if subject is None or obj is None:
        return thought
    asked = {"что"}
    if subject.argument.head.lemma in asked:
        word, word_role = obj, "direct_object"
    elif obj.argument.head.lemma in asked:
        word, word_role = subject, "subject"
    else:
        return thought
    head = word.argument.head
    if head.part_of_speech != "noun" or word.argument.preposition:
        return thought
    forms = {r.case for r in _morphology().parse_word(head.surface.casefold())
             if r.lemma == head.lemma}
    if not {"nominative", "accusative"} <= forms:
        return thought  # the form of the word settles who is who
    animate = dict(head.features).get("animacy") == "animate"
    as_doer = _verb_takes(islands, thought.predicate.lemma, "nominative", animate)
    as_object = _verb_takes(islands, thought.predicate.lemma, "accusative", animate)
    if as_doer < 0 or as_object < 0 or as_doer == as_object:
        return thought
    wanted = "direct_object" if as_object > as_doer else "subject"
    if wanted == word_role:
        return thought
    swap = {"subject": "direct_object", "direct_object": "subject"}
    return replace(thought, dependencies=tuple(
        replace(d, role=swap[d.role]) if d in (subject, obj) else d
        for d in thought.dependencies),
        focus_role=swap.get(thought.focus_role, thought.focus_role),
        evidence=tuple(dict.fromkeys((*thought.evidence, "heard_by_experience"))))


def _morphology():
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return DEFAULT_MORPHOLOGY


def _in_full(text, *, spelled: bool = True):
    """(``DEBILGI_THOUGHT_HEARD``) The line with the words people write short («тож», «оч»)
    written in full, as the book of real talk has them; ``spelled`` false: only without the words
    said beside it («привет», «ага»)."""
    from debilgi.language.heard_forms import heard

    book = heard()
    if book is None:
        return text
    line = text.text if isinstance(text, StructuredUtterance) else text
    full = book.without_asides(book.put_right(line) if spelled else line) or line
    return text if full == line else analyze_structured_utterance(full) if isinstance(
        text, StructuredUtterance) else full


def _without_slips(text):
    """(``DEBILGI_THOUGHT_HEARD``) The line with slips of the finger put right («кортошку»).
    What people say is known from the book alone: without it «Бильге» would be a slip as well."""
    from debilgi.language.heard_forms import heard
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if heard() is None:
        return text
    line = text.text if isinstance(text, StructuredUtterance) else text

    def right(match):
        meant = DEFAULT_MORPHOLOGY.slip_of(match[0])
        return match[0] if meant is None else (
            meant.capitalize() if match[0][:1].isupper() else meant)
    put = re.sub(r"[^\W\d_]{5,}", right, line)
    return text if put == line else analyze_structured_utterance(put) if isinstance(
        text, StructuredUtterance) else put


def _apart(text):
    """(``DEBILGI_THOUGHT_APART``) The line with words written together set apart."""
    from debilgi.language.run_together import apart
    from debilgi.language.same_marks import without_accents

    line = text.text if isinstance(text, StructuredUtterance) else text
    put = apart(without_accents(line))
    return text if put == line else analyze_structured_utterance(put) if isinstance(
        text, StructuredUtterance) else put


def _with_commas(text):
    from debilgi.language.left_out import with_commas

    line = text.text if isinstance(text, StructuredUtterance) else text
    put = with_commas(line)
    return text if put == line else analyze_structured_utterance(put) if isinstance(
        text, StructuredUtterance) else put


_TO_WHOM: ContextVar[str] = ContextVar("said_to_whom", default="")
_STRICTLY: ContextVar[bool] = ContextVar("read_strictly", default=False)


# How often one line may be tried in one way or another before what is not found is left: a long
# line has thousands of ways through it, and of the lines understood at all 199 of 200 took fewer.
_MOST_TRIES = 300  # for each sentence
_TRIES: ContextVar[list[int] | None] = ContextVar("tries", default=None)


def tired() -> bool:
    """The line being read was tried so often that what is found of a piece of it now is no word
    on the piece itself."""
    return (tries := _TRIES.get()) is not None and tries[0] > tries[1]


@read_once
def read_thoughts(
    text: str | StructuredUtterance, **named) -> tuple[ClauseThought, ...]:
    """A turn read into the thoughts it carries, one per clause (``DEBILGI_THOUGHT_LANGUAGE``).

    People put several things in one line: «Привет! Как дела?», «Я студент, а ты чем
    занимаешься?». ``read_thought`` takes a line only when it is one clause, so such a line gave
    nothing. Here a line that is one thought stays one; otherwise each clause the parser found is
    read on its own words, and a clause that says nothing a thought can hold (a greeting, «а
    ты?») gives nothing. Off: ``()``.

    ``heard`` (Я3) are the thoughts of the other speaker's last turn, in the same view. With them
    an elliptic clause is read on records, not restated as text: «а ты?» is the speaker's own
    last thought turned to the hearer, or the hearer's question put back when that thought
    answered it; a bare «Учителем.» fills the role the hearer's question asked. ``before`` are
    the speaker's own thoughts of an earlier turn, in the same view: «я люблю читать» … «а ты?».

    ``guessed``: one who can bear a guess gets, where nothing sound was read, what the ties of the
    line hold (``from_ties``). Who counts or answers by what was read must know when it was not.
    """
    guessed = named.pop("guessed", False)
    if _TRIES.get() is not None:
        return _read_freely(text, **named)
    if isinstance(text, str):
        from debilgi.config import thought_loose_enabled
        from debilgi.language.pages import unbroken
        from debilgi.language.torn import mended
        text = mended(unbroken(text))
        if (": " in text or text.startswith("«") and "»" in text[1:-1]) and named.get("freely") is not False and thought_loose_enabled():
            from debilgi.language import spoken

            around = {k: v for k, v in named.items() if k != "before"}
            if told := spoken.read(text, lambda line, before: one_told_of(
                    read_thoughts(line, **around), line, before)):
                return told
    said = text.text if isinstance(text, StructuredUtterance) else text
    token = _TRIES.set([0, _MOST_TRIES * max(1, len(re.findall(r"[.!?…]+(?=\s|$)", said)))])
    try:
        said, found = _marked_or_not(text, **named)
        from debilgi.language.unread_parts import of_a_kind

        found = _as_two(said, found, **named) or found
        found = _piece_by_piece(said, found, **named) or found
        found = _with_the_lost(said, found, **named)
        if guessed:
            found = (*found, *_from_ties(said, found, **named))
        line = said.text if isinstance(said, StructuredUtterance) else said
        return tuple(of_a_kind(t, line) for t in found)
    finally:
        _TRIES.reset(token)


def _marked_or_not(text, **named) -> tuple:
    """The line as it was read (with the marks nobody put, or as it is) and its thoughts."""
    put = _as_if_marked(text, **named)
    for said in dict.fromkeys((put, text)) if put else (text,):
        found = one_told_of(_in_time(said, **named), said, named.get("before") or ())
        shaped = _by_shape(said, **named)
        if shaped and (not found or voices_head(said)):
            told = {(t.predicate.lemma, t.dependencies) for t in shaped}
            return said, (*shaped, *(t for t in found if t.predicate.lemma not in {
                one for one, _ in told}))
        past = _with_brackets_aside(said, **named)
        if past and found and {t.predicate.lemma for t in past} - {
                t.predicate.lemma for t in found}:
            found = past  # («Напряжение (рис. 3) растёт»: the brackets hid what it does)
        if isinstance(said, str) and _lame(found, said) and (both := _by_one_of_two(said, **named)):
            found = both
        if found := found or past or _by_number(said, **named) or _by_plain_number(
                said, **named):
            return said, found
    return text, ()


def _from_ties(text, found, **named) -> tuple[ClauseThought, ...]:
    """What the ties of the line hold, where nothing was read or all that was read is doubted:
    understood so far, and told as no fact."""
    from debilgi.config import thought_from_ties_enabled

    if not isinstance(text, str) or named.get("freely") is False or _SHAPING.get() or _LOST.get() or (
            not thought_from_ties_enabled()):
        return ()
    from debilgi.language import from_ties
    from debilgi.language.soundness import sound

    if found and (any(t.clause_kind in {"question", "command"} for t in found)
                  or sound(found, text)):
        return ()
    thoughts = tuple(replace(t, clause_kind="content") for t in from_ties.made(text))
    return tuple(map(turned_thought, thoughts)) if named.get(
        "perspective", "user") == "user" else thoughts


def voices_head(text) -> bool:
    from debilgi.language import voices

    return isinstance(text, str) and voices.head(text.strip()) is not None


_SHAPING = ContextVar("reads the plain lines of a shape", default=False)


def _by_shape(text, **named) -> tuple[ClauseThought, ...]:
    """What the shape of the line tells with no doing named (``by_shape``)."""
    from debilgi.config import thought_shape_enabled

    if not isinstance(text, str) or named.get("freely") is False or _SHAPING.get() or (
            not thought_shape_enabled()) or text.rstrip().endswith("?"):
        return ()
    from debilgi.language import by_shape

    token = _SHAPING.set(True)
    try:
        return by_shape.told(text, lambda line: read_thoughts(
            line, perspective=named.get("perspective", "user")))
    finally:
        _SHAPING.reset(token)


_NUMBERED = re.compile(r"(?<=[^\W\d_]) (\d{1,4})(?= ([^\W\d_]+))")


def _by_number(text, **named) -> tuple[ClauseThought, ...]:
    """«Схема 1 показывает работу насоса»: which one it is stays beside what is told of it."""
    from debilgi.config import thought_loose_enabled

    if not isinstance(text, str) or named.get("freely") is False or not thought_loose_enabled():
        return ()
    held = []

    def aside(match):
        word = DEFAULT_MORPHOLOGY.best(match[2])
        if word is None or word.part_of_speech != "verb" or not word.tense:
            return match[0]  # (nor «24 см», as in «см. ниже»)
        held.append(match[1])
        return ""

    past = _NUMBERED.sub(aside, text)
    if not held or not (found := _in_time(past, **named)):
        return ()
    from debilgi.language.unread_parts import holding

    return (holding(found[0], held), *found[1:])


_SPANNED = re.compile(r"(?<![\w.,-])(\d+)(?:\s?[-–]\s?(\d+)|-[^\W\d_]{1,2})(?=\s+[^\W\d_]{3})")


def _by_plain_number(text, **named) -> tuple[ClauseThought, ...]:
    """«Состоят из 2-3 частей», «из 4-х»: read with the last number alone, told as it was said."""
    from debilgi.config import thought_loose_enabled

    if not isinstance(text, str) or named.get("freely") is False or not thought_loose_enabled():
        return ()
    spans = {m[2] or m[1]: m[0] for m in _SPANNED.finditer(text)}
    if not spans or len(spans) != len(_SPANNED.findall(text)) or any(
            re.search(rf"\b{number}\b", _SPANNED.sub("", text)) for number in spans):
        return ()

    def said(lexeme):
        whole = spans.get(lexeme.surface)
        return lexeme if whole is None else replace(lexeme, lemma=whole, surface=whole)

    def told(argument):
        return replace(argument, head=said(argument.head),
                       modifiers=tuple(map(said, argument.modifiers)),
                       postmodifiers=tuple(map(said, argument.postmodifiers)))

    plain = _SPANNED.sub(lambda m: m[2] or m[1], text)
    return tuple(replace(t, dependencies=tuple(
        replace(d, argument=told(d.argument)) for d in t.dependencies))
        for t in _in_time(plain, **named))


_PAIRED = re.compile(r"(?<![\w-])([^\W\d_]+(?:-[^\W\d_]+)*)( и | или |, )([^\W\d_]+(?:-[^\W\d_]+)*)"
                     r"(?= +[^\W\d_])")


def _by_one_of_two(text, **named) -> tuple[ClauseThought, ...]:
    """«Разработал и изложил теорию», «лавинную и стримерную форму»: two words of one form side
    by side hold one place. The line is read with the last alone, and the other is put to it."""
    from debilgi.config import thought_loose_enabled

    if not isinstance(text, str) or named.get("freely") is False or not thought_loose_enabled():
        return ()
    for pair in _PAIRED.finditer(text):
        one, other = (DEFAULT_MORPHOLOGY.best(pair[k].casefold()) for k in (1, 3))
        if one is None or other is None or one.part_of_speech != other.part_of_speech:
            continue
        rest = text[:pair.start()] + pair[3] + text[pair.end():]
        if one.part_of_speech == "verb" and pair[2] != ", " and one.tense and all(
                getattr(one, k) == getattr(other, k) for k in ("tense", "number", "gender")) and (
                "tran" in one.grammemes and "tran" in other.grammemes):
            found = _in_time(rest, **named)
            first = _in_time(text[:pair.start()] + pair[1] + text[pair.end():], **named)
            does = [next((t for t in read if t.predicate.surface.casefold() == word.casefold()
                          and {"subject", "direct_object"} <= {d.role for d in t.dependencies}),
                         None) for read, word in ((first, pair[1]), (found, pair[3]))]
            if None not in does and len(found) == len(first):
                return (*(t for t in found if t is not does[1]), *does)
        elif one.part_of_speech in {"adjective", "participle"}:
            found = _in_time(rest, **named)
            low = pair[3].casefold()
            both = f"{pair[1]}{pair[2]}{pair[3]}"

            def whole(argument, low=low, both=both):
                return replace(argument, modifiers=tuple(
                    replace(m, lemma=both.casefold(), surface=both, part_of_speech="as_said")
                    if m.surface.casefold() == low else m for m in argument.modifiers))

            if any(m.surface.casefold() == low for t in found for d in t.dependencies
                   for m in d.argument.modifiers) and not any(
                       d.role == "unread" for t in found for d in t.dependencies):
                return tuple(replace(t, dependencies=tuple(replace(
                    d, argument=whole(d.argument)) for d in t.dependencies)) for t in found)
    return ()


def _lame(thoughts, line: str) -> bool:
    """Something of the line was left over, or it was taken for the hearer's doing."""
    return not thoughts or any(
        d.role == "unread" or d.role == "subject" and d.argument.head.lemma == "ты"
        and not re.search(r"(?i)\bты\b", line)
        or d.role == "subject" and len(t.dependencies) == 1 and " и " in line
        or d.argument.head.part_of_speech in {"adjective", "participle"}
        and re.search(rf"(?i)\b{re.escape(d.argument.head.surface)}, ", line)
        for t in thoughts for d in t.dependencies)


def _as_if_marked(text, **named) -> str | None:
    """A line whose writer puts no commas is read as if they stood there."""
    from debilgi.config import thought_loose_enabled
    from debilgi.language import commas

    if not isinstance(text, str) or named.get("freely") is False or not thought_loose_enabled():
        return None
    return commas.put_back(text)


def _as_two(text, found, **named) -> tuple[ClauseThought, ...]:
    """Words were left over: were it two lines with no full stop between, is more of it read?"""
    from debilgi.config import thought_loose_enabled
    from debilgi.language import stops

    if not isinstance(text, str) or named.get("freely") is False or not thought_loose_enabled():
        return ()
    def read(said):
        token = _TRIES.set([0, _MOST_TRIES * 2])
        try:
            return _marked_or_not(said, **named)[1]
        finally:
            _TRIES.reset(token)

    put = stops.parted(text, found, read)
    return read(put) if put else ()


def _piece_by_piece(text, found, **named) -> tuple[ClauseThought, ...]:
    """Words were left over: is more of the line read when each doing is taken by itself?"""
    from debilgi.config import thought_loose_enabled
    from debilgi.language.clauses import taken_apart

    if not isinstance(text, str) or named.get("freely") is False or named.get("heard") or (
            not thought_loose_enabled()):
        return ()

    def read(said):
        token = _TRIES.set([0, _MOST_TRIES])
        try:
            return _marked_or_not(said, **{k: v for k, v in named.items() if k != "before"})[1]
        finally:
            _TRIES.reset(token)

    return taken_apart(text, found, read)


_LOST = ContextVar("looking for the lost doings", default=False)


def _with_the_lost(text, found, **named) -> tuple[ClauseThought, ...]:
    """A doing stands in no thought: the ties of the line tell who hangs on it, and it is read."""
    from debilgi.config import thought_lost_doings_enabled
    from debilgi.language import lost_doings

    if not isinstance(text, str) or _LOST.get() or named.get("freely") is False or (
            named.get("heard") or not thought_lost_doings_enabled()):
        return tuple(found)
    token = _LOST.set(True)
    try:
        return lost_doings.found_again(text, tuple(found), lambda said: read_thoughts(
            said, **{k: v for k, v in named.items() if k != "before"}))
    finally:
        _LOST.reset(token)


_GLUED = re.compile(r"(?<=\S)\[[^\[\]]{1,12}\]")  # («убийства|[20]|»: a mark at a word, no words)
_BRACKETS = re.compile(r"\s*(?:\([^()]*\)|\[[^\[\]]*\])")


def _with_brackets_aside(text, **named) -> tuple[ClauseThought, ...]:
    """«Имя Сальери стало нарицательным[20]»: the line is read past its brackets, and the words
    in them stay with the first thought as not understood."""
    from debilgi.config import thought_loose_enabled

    if not isinstance(text, str) or named.get("freely") is False or not thought_loose_enabled():
        return ()
    bare = _GLUED.sub("", text)
    past, held = bare, []
    for _ in range(3):  # (one within another)
        held += [m[0].strip() for m in _BRACKETS.finditer(past)]
        past = _BRACKETS.sub("", past)
    if past == text or not past.strip():
        return ()
    found = _in_time(past, **named)
    if not found or any(t.clause_kind == "question" for t in found) and held:
        return ()
    from debilgi.language.unread_parts import holding

    if held:
        found = (holding(found[0], held), *found[1:])
    return tuple(replace(t, evidence=(*t.evidence, "brackets_aside")) for t in found)


def _in_time(text, **named) -> tuple[ClauseThought, ...]:
    """The careful reading has half of the time that is left. Where that runs out on a long line,
    each doing of it is still told with those who found their place at it: some of a line is more
    than nothing of it."""
    from debilgi.config import thought_loose_enabled
    from debilgi.language import reading_budget

    budget = reading_budget.running()
    if budget is None or named.get("freely") is False or not thought_loose_enabled():
        return _read_freely(text, **named)
    said = text.text if isinstance(text, StructuredUtterance) else text
    if reading_budget._same(said) not in budget.too_long:
        try:
            with reading_budget.half_of_it():
                return _read_freely(text, **named)
        except reading_budget.Unread:
            reading_budget.check()
            budget.too_long.add(reading_budget._same(said))  # (seen from another side it is as long)
    from debilgi.language import by_places

    perspective = named.get("perspective", "user")
    return by_places.read(said, lambda line: read_thoughts(
        line, perspective=perspective, freely=False), perspective=perspective)


def one_after_another(thoughts, text, before=()) -> tuple[ClauseThought, ...]:
    """What the sentences of a line tell, each read with those told before it."""
    told: list[ClauseThought] = []
    for thought in thoughts:
        told.extend(one_told_of((thought,), text, (*before, *told)))
    return tuple(told)


def one_told_of(thoughts, text, before) -> tuple[ClauseThought, ...]:
    """«Вася пришёл домой. Читает книгу»: one does it and is not named there, so it is the one
    told of last, where the form of the verb lets that one do it. With no such one it stays open."""
    def open_one(t) -> bool:
        who = next((d.argument for d in t.dependencies if d.role == "subject"), None)
        return unnamed_doer(who) and ("number", "singular") in who.head.features

    if not any(map(open_one, thoughts)):
        return thoughts
    line = text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(text)
    told = [i for c in line.clauses for i in c.subject_indices
            if line.tokens[i].part_of_speech in {"noun", "proper_noun"}]
    earlier = [d.argument for t in before for d in t.dependencies if d.role == "subject"
               and d.argument.head.part_of_speech in {"noun", "proper_noun"}]

    def named(t):
        verb = next((k for k in line.tokens if k.lemma == t.predicate.lemma), None)
        if not open_one(t) or verb is None:
            return t
        near = [ConceptArgument(_lexeme(line.tokens[i], "user"), grammatical_case="nominative")
                for i in told if i < verb.index]
        who = next((w for w in reversed((*earlier, *near)) if may_do(w, verb)), None)
        return t if who is None else replace(t, dependencies=tuple(
            replace(d, argument=who) if d.role == "subject" else d for d in t.dependencies),
            evidence=(*t.evidence, "same_doer"))

    return tuple(map(named, thoughts))


def _read_freely(
    text: str | StructuredUtterance, *, perspective: str = "user",
    heard: tuple[ClauseThought, ...] = (), before: tuple[ClauseThought, ...] = (),
    freely: bool = True,
) -> tuple[ClauseThought, ...]:
    from debilgi.config import thought_asking_enabled, thought_loose_enabled

    freely = freely and not _STRICTLY.get() and thought_loose_enabled()
    if freely and isinstance(text, str) and (to := _TO_SOMEONE.match(text)) and (
            _TO_WHOM.get() != to[1]):
        # («@ann последнее явление», «@ann добрый день»: said to them, and not who they are)
        token = _TO_WHOM.set(to[1])
        try:
            found = read_thoughts(text, perspective=perspective, heard=heard, before=before)
        finally:
            _TO_WHOM.reset(token)
        return read_thoughts(to[2], perspective=perspective, heard=heard, before=before) if any(
            t.predicate_class == "copular" for t in found) else found
    if freely and not isinstance(text, StructuredUtterance):
        from debilgi.language import tongues, writing

        if tongues.enabled() and (told := tongues.read(text, perspective)):
            return told
        text, written = writing.names_as_words(writing.plain(text))
        if thought_asking_enabled():
            from debilgi.language.all_and_some import as_told

            text = as_told(text)  # («Не все птицы летают»: some do not)
        if written:  # («Meg@Tr0n»: one name, and kept as it was written)
            return _named_as_written(read_thoughts(
                text, perspective=perspective, heard=heard, before=before), written)
    # (what is told by no guess about any piece of the line goes before what a guess is part of)
    strictly = _STRICTLY.set(True)
    try:
        def read(line) -> tuple[ClauseThought, ...]:
            return _read_turn(
                line, perspective=perspective, heard=heard, before=before, freely=False)

        def in_any_order(line) -> tuple[ClauseThought, ...]:
            from debilgi.language import rearranged

            if isinstance(line, StructuredUtterance):
                return read(line)
            return rearranged.each_quality(line, read) or read(line) or rearranged.read(line, read)

        found = freely and _whoever(text, read) or freely and _either(
            text, read) or freely and _of_new_words(
            text, read) or (in_any_order(text) if freely else read(text)) or (
            freely and _of_a_namesake(text, in_any_order))
    finally:
        _STRICTLY.reset(strictly)
    found = found or freely and _read_turn(
        text, perspective=perspective, heard=heard, before=before, freely=True) or ()
    if not found and freely and isinstance(text, str) and (
            asked := _asked_under(text, perspective, heard, before)):
        return asked
    if not found and freely and isinstance(text, str) and (led := _LED_IN.match(text)):
        # («а что такое любовь?»: the small word only leads in)
        return read_thoughts(led[1], perspective=perspective, heard=heard, before=before)
    if not found and freely and isinstance(text, str) and text.strip() and (
            text.rstrip()[-1].isalnum()):
        # («где кит», «что такое любовь»: it begins with the word that asks, only the mark is not
        # there)
        first = text.split()[0].casefold()
        asked = read_thoughts(text.rstrip() + "?", perspective=perspective, heard=heard,
                              before=before)
        if len(asked) == 1 and asked[0].clause_kind == "question" and any(
                d.argument.head.surface.casefold() == first and (
                    d.role == asked[0].focus_role or d.argument.head.part_of_speech in {
                        "pronoun", "adverb"}) for d in asked[0].dependencies):
            return asked
    return _with_places(_with_pieces(found, text, perspective, freely), text, perspective, freely)


def _with_places(found, text, perspective: str, freely: bool) -> tuple[ClauseThought, ...]:
    """What the doings that no thought of the line tells hold (``language/by_places.py``)."""
    if not found or not freely or not isinstance(text, str) or any(
            t.clause_kind not in {"statement", "content"} for t in found):
        return found
    from debilgi.language import by_places

    # («я» of the line is «ты» of the thought, and both are told)
    told = frozenset(said for t in (*found, *map(turned_thought, found)) for w in (
        t.predicate, *(a for d in t.dependencies for a in (
            d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)))
        for said in (*w.surface.casefold().split(), w.lemma))
    return (*found, *by_places.read(text, lambda line: read_thoughts(
        line, perspective=perspective, freely=False), told, perspective))


_LED_IN = re.compile(r"\s*(?:а|ну|и|так|да|ладно|но),?\s+(\S+\s+\S.*)", re.S | re.I)


_TO_SOMEONE = re.compile(r"((?:RT\s+)?@[\w.\-]+)[:,]?\s+(?![-–—=])(\S.*)", re.S)


def _of_a_namesake(text, read) -> tuple[ClauseThought, ...]:
    """«Лили белая»: the word is a doing too, and the line says nothing with it; so it is read
    of someone with a name that is nothing else, and told of the one it names."""
    if not isinstance(text, str):
        return ()
    for word in re.findall(r"\b[А-ЯЁ][а-яё]+\b", text):
        reads = _morphology().parse_word(word.casefold())
        name = next((r for r in reads if "Name" in r.grammemes and r.case == "nominative"
                     and r.number != "plural"), None)
        if name is None or reads[0].part_of_speech == "noun":
            continue
        other = "Олег" if name.gender == "masculine" else "Анна"
        if other in text:
            continue

        def its(w, word=word, name=name, other=other):
            return replace(w, surface=word.casefold(), lemma=name.lemma) if (
                w.lemma == other.casefold()) else w

        if found := read(re.sub(rf"\b{word}\b", other, text)):
            return tuple(replace(t, dependencies=tuple(replace(d, argument=replace(
                d.argument, head=its(d.argument.head), modifiers=tuple(
                    map(its, d.argument.modifiers)), postmodifiers=tuple(
                    map(its, d.argument.postmodifiers)))) for d in t.dependencies)) for t in found)
    from debilgi.language.own_talk import UNCHANGING, is_taking, new_names, taking, told_of

    # («Тету живёт в горах», told of before as «Тету — рыбак»)
    named = new_names(text) | {w.casefold() for w in re.findall(
        r"\b[А-ЯЁ][а-яё]+\b", text) if w.casefold() in told_of()}
    if named and not is_taking():
        with taking({w: UNCHANGING + w.capitalize() for w in named}):
            return read(text)
    return ()


def _either_or(text: str, perspective: str) -> tuple[str, ...]:
    from debilgi.config import thought_asking_enabled
    from debilgi.language import either

    return either.as_conditions(text, lambda line: read_thoughts(
        line, perspective=perspective)) if thought_asking_enabled() else ()


def _either(text, read) -> tuple[ClauseThought, ...]:
    from debilgi.config import thought_asking_enabled
    from debilgi.language import either

    return () if isinstance(text, StructuredUtterance) or not thought_asking_enabled() else (
        either.read(text, lambda line: _of_new_words(line, read) or read(line)))


def _whoever(text, read) -> tuple[ClauseThought, ...]:
    from debilgi.config import thought_asking_enabled
    from debilgi.language import whoever

    return whoever.read(text, read) if isinstance(text, str) and thought_asking_enabled() else ()


def _of_new_words(text, read) -> tuple[ClauseThought, ...]:
    from debilgi.language import new_words

    return new_words.read(text.text if isinstance(text, StructuredUtterance) else text, read)


@read_once
def _read_turn(text, *, perspective: str, heard, before, freely: bool) -> tuple[ClauseThought, ...]:
    from debilgi.config import own_word_enabled

    text = _apart(text)
    if own_word_enabled():  # («Тимур уехал, чтобы учиться»: read by itself, the end would be lost)
        from debilgi.language import purpose

        if told := purpose.read(
                text.text if isinstance(text, StructuredUtterance) else text,
                lambda rest: _read_full(rest, perspective=perspective, heard=(), before=())):
            return told
    found = _read_full(text, perspective=perspective, heard=heard, before=before)
    if not found and (put := _without_slips(text)) is not text:
        # a word nobody knows may be a word of its own, so the line is read as written first
        found = _read_full(put, perspective=perspective, heard=heard, before=before)
    if own_word_enabled():
        from debilgi.language import by_means, purpose, what_kind, whose
        from debilgi.language.being import asked_what, told_what
        from debilgi.language.productive_nlg import of_what_or_why

        line = text.text if isinstance(text, StructuredUtterance) else text
        if by_means.the_more(line):  # («Чем раньше начнём, тем лучше»: with no tool)
            return tuple(t for t in found if not any(
                d.argument.head.lemma == "что" and d.role == t.focus_role
                and not d.argument.preposition for d in t.dependencies))
        found = purpose.fetched(tuple(map(of_what_or_why, found)))
        found = by_means.placed(found) or _kinds_of_kinds(text, perspective) or what_kind.read(
            line, lambda rest: _read_full(rest, perspective=perspective, heard=(), before=())
        ) or by_means.read(
            line, lambda rest: _read_full(rest, perspective=perspective, heard=(), before=())
        ) or whose.read(
            line, lambda rest: _read_full(rest, perspective=perspective, heard=(), before=())
        ) or by_means.read_we(
            line, lambda rest: _read_full(rest, perspective=perspective, heard=(), before=())
        ) or told_what(line, perspective) or asked_what(
            line, lambda rest: _read_full(rest, perspective=perspective, heard=(), before=()))
        found = tuple(map(whose.focused, as_written(found, line)))
    if not found and freely and not isinstance(text, StructuredUtterance) and not before:
        from debilgi.language import (
            as_usual,
            by_places,
            deeds,
            loose_reading,
            parted,
            rearranged,
            run_together,
            writing,
        )

        def as_it_stands(put: str) -> tuple[ClauseThought, ...]:
            # (a piece is not cut again: its words were set apart with the whole line)
            whole = run_together._CHOOSING.set(True)
            try:
                return read_thoughts(put, perspective=perspective, freely=False)
            finally:
                run_together._CHOOSING.reset(whole)

        def plain(put: str) -> tuple[ClauseThought, ...]:
            return as_it_stands(put) or rearranged.read(put, as_it_stands)

        # («Кит, самое большое животное, живёт в море»: read around what is put in; «кот рыба
        # съел»: its signs weighed, and kept as a guess)
        found = deeds.read(text, plain) or parted.of_a_line(text, plain) or as_usual.read(
            text, plain) or loose_reading.read(text, plain) or tuple(
            replace(t, evidence=(*t.evidence, "guess", loose_reading.LOOSE))
            for t in writing.read_right(text, plain)) or by_places.read(
                text, as_it_stands, perspective=perspective)
    return found


def _with_pieces(found, text, perspective: str, freely: bool) -> tuple[ClauseThought, ...]:
    """(language) What a piece set in by commas tells («Книга, которую я купил, лежит на столе»:
    also «я купил книгу»), beside what the line tells without it."""
    from debilgi.config import thought_language_enabled
    from debilgi.language import nested

    if not (freely and thought_language_enabled() and isinstance(text, str)) or not (
            told := nested.pieces(text)):
        return found
    found = found or read_thoughts(nested.without_pieces(text), perspective=perspective)
    keys = {proposition_key(t) for t in found}
    inner = tuple(t for piece in told for t in read_thoughts(piece, perspective=perspective)
                  if proposition_key(t) not in keys)
    return (*found, *inner)


_FOREIGN = re.compile(r"(?<![^\W_])[A-Za-z][A-Za-z0-9]*(?![^\W_])")
_INSIDE = re.compile(r"(?<=[а-яё,] )[А-ЯЁ][а-яё]+(?![^\W_])")
_SHORT_NAME = re.compile(r"(?<![^\W_])[А-ЯЁ]{2,6}(?![^\W_])")


def _is_short(word: str) -> bool:
    """«ОЗУ», «ВОЗ» are short names; «ПОРНО», «ОН» are only cried out."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    reads = DEFAULT_MORPHOLOGY.parse_word(word.casefold())
    return any("Abbr" in r.grammemes for r in reads) or not any(r.is_known for r in reads)


def as_written(thoughts, line: str) -> tuple[ClauseThought, ...]:
    """«iPhone», «DLL», «ОЗУ» keep the letters they were written in."""
    written = {w.casefold(): w for w in _FOREIGN.findall(line)}
    written.update((w.casefold(), w) for w in _SHORT_NAME.findall(line) if _is_short(w))
    written.update((m[0].casefold(), m[0]) for m in _INSIDE.finditer(line))  # («в Пайто»)
    return _named_as_written(thoughts, written) if written else tuple(thoughts)


def _named_as_written(thoughts, written: dict[str, str]) -> tuple[ClauseThought, ...]:
    def word(w):
        return replace(w, surface=written.get(w.surface.casefold(), w.surface))

    return tuple(replace(t, dependencies=tuple(replace(d, argument=replace(
        d.argument, head=word(d.argument.head), modifiers=tuple(map(word, d.argument.modifiers)),
        postmodifiers=tuple(map(word, d.argument.postmodifiers))))
        for d in t.dependencies)) for t in thoughts)


_KINDS = re.compile(r"\s*(?:(все|некоторые|многие)\s+)?([а-яё]+)\s+(?:([—–-])\s+)?"
                    r"(?:(это)\s+)?(?:(не)\s+)?"
                    r"([а-яё]+)\s*([.!?]*)\s*", re.IGNORECASE)


def _kinds_of_kinds(text, perspective: str) -> tuple[ClauseThought, ...]:
    """(own word) «Утки это птицы», «Утки — птицы», «Все утки птицы»: the form of the second is
    also that of whose the first are («крылья птицы»). They are parted by a dash or «это», or it
    is said of all of them, who are living as those are; then it tells what they are."""
    from debilgi.config import own_word_enabled
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    line = text.text if isinstance(text, StructuredUtterance) else text
    if not own_word_enabled() or (told := _KINDS.fullmatch(line)) is None:
        return ()
    every, one, dash, this, no, what, end = told.groups()
    kinds = [{r.animacy for r in DEFAULT_MORPHOLOGY.parse_word(w.casefold()) if (
        r.part_of_speech, r.case, r.number) == ("noun", "nominative", "plural")}
        for w in (one, what)]
    if not all(kinds) or not (dash or this or every and kinds[0] & kinds[1]):
        return ()
    of = (every or "все").capitalize()
    found = _read_full(f"{of} {one.lower()} — {'не ' if no else ''}{what}{end}",
                       perspective=perspective, heard=(), before=())
    return found if every else tuple(replace(t, dependencies=tuple(replace(d, argument=replace(
        d.argument, modifiers=tuple(m for m in d.argument.modifiers if m.lemma != "весь")))
        for d in t.dependencies)) for t in found)


@read_once
def _read_full(text, *, perspective, heard, before) -> tuple[ClauseThought, ...]:
    if (full := _in_full(text)) is not text:
        # what people mostly write for another word («ток» for «только») may be the word itself:
        # where the line says nothing with the other one, it is read as it is written
        # (and so it is where the other one leaves unsaid what grew: «Ток увеличился?», but not
        # «Ток проснулся»)
        found = _read_line(full, perspective=perspective, heard=heard, before=before)
        if (found and _doer_said(found, full)) or not _of_its_own(
                text := _in_full(text, spelled=False), full):
            return found
        written = _read_line(text, perspective=perspective, heard=heard, before=before)
        from debilgi.language.together import changes

        return written if not found or written and all(
            map(changes, written)) and _doer_said(written, text) else found
    return _read_line(text, perspective=perspective, heard=heard, before=before)


def _doer_said(thoughts, text) -> bool:
    """Whether each of the thoughts has its doer among the words of the line."""
    words = _words_of(text.text if isinstance(text, StructuredUtterance) else text)
    lemmas = words | {r.lemma for w in words for r in _morphology().parse_word(w)}
    turned = {"я": "ты", "ты": "я", "вы": "мы", "мы": "вы"}
    return all({doer, turned.get(doer)} & lemmas for t in thoughts for d in t.dependencies
               if d.role == "subject" and (doer := d.argument.head.lemma))


def _of_its_own(text, full) -> bool:
    """Whether a word the book writes in full is a thing in the dictionary too («ток»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    line, put = (t.text if isinstance(t, StructuredUtterance) else t for t in (text, full))
    return any(r.is_known and r.part_of_speech == "noun" and r.score >= 0.5
               for w in _words_of(line) - _words_of(put)
               for r in DEFAULT_MORPHOLOGY.parse_word(w)[:1])


def _for_how_much(line: str, perspective: str) -> tuple[ClauseThought, ...]:
    """«За сколько Паша купил велосипед?»: what the rest asks, and the price of it."""
    from debilgi.config import thought_parts_enabled

    rest = re.fullmatch(r"(?i)\s*за\s+сколько\s+([^?]+\?)\s*", line)
    if rest is None or not thought_parts_enabled():
        return ()
    asked = read_thoughts(rest[1], perspective=perspective)
    if len(asked) != 1 or asked[0].focus_role is not None or asked[0].clause_kind != "question":
        return ()
    price = ConceptArgument(ConceptLexeme("сколько", "сколько", "adverb"), preposition="за")
    return (replace(asked[0], focus_role="manner", dependencies=(
        *asked[0].dependencies, SemanticDependency("manner", price))),)


def _what_and_why(line: str, perspective: str) -> tuple[ClauseThought, ...]:
    """«Сегодня холодно, поэтому я надел шапку»: what is told and its reason, each read by itself,
    when the reason is one of what is, which has no doing to part it from the other."""
    from debilgi.language.being import state_alone

    whole = re.fullmatch(r"(?i)\s*([^,?«\"]+),\s+(?:(потому\s+что)|(?:и\s+)?поэтому)\s+"
                         r"([^,?«\"]+?)[.!]?\s*", line)
    if whole is None:
        return ()
    sides = [s[:1].upper() + s[1:] + "." for s in (whole[1].strip(), whole[3].strip())]
    why = 1 if whole[2] else 0
    if not (reason := state_alone(sides[why], perspective)) or not (
            told := read_thoughts(sides[1 - why], perspective=perspective)):
        return ()
    return (*told, *reason) if why else (*reason, *told)


def _done_first(rest: str) -> str:
    """«билетов купила Оля?» → «Оля купила пять билетов?»: the order in which it is told."""
    words = rest.rstrip(" ?").split()
    tokens = analyze_structured_utterance(" ".join(words)).tokens
    doing = [i for i, t in enumerate(tokens) if t.part_of_speech == "verb"]
    if len(tokens) != len(words) or len(doing) != 1 or not doing[0] < len(words) - 1:
        return ""
    if doing == [0]:  # («осталось яблок у Пети?», not «стоит хлеб?»)
        if dict(tokens[1].grammatical_features).get("case") != "genitive":
            return ""
        return " ".join(["Пять", words[1], words[0], *words[2:]]) + "?"
    at = doing[0]
    # («… купила Оля на 6 рублей?»: what a preposition brings stays after the doing)
    end = next((i for i in range(at + 1, len(words))
                if tokens[i].part_of_speech == "preposition"), len(words))
    return " ".join([*words[at + 1:end], words[at], "пять", *words[:at], *words[end:]]) + "?"


def _is_number(word: str) -> bool:
    return word.isdigit() or any("NUMR" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(word))


def _for_so_much(rest: str, perspective: str) -> tuple[ClauseThought, ...]:
    """«билетов можно купить на 900 рублей?»: how many it is hangs on the other amount, which is
    kept in the question as it was said, and it is read as one that tells."""
    if not re.search(r"\d", rest):
        return ()
    for put in (f"Пять {rest}", _done_first(rest)):
        told = read_thoughts(f"{put.rstrip(' ?')}.", perspective=perspective) if put else ()
        if len(told) == 1 and any(d.role == "unread" and re.search(
                r"\d", d.argument.head.surface) for d in told[0].dependencies):
            return (replace(told[0], clause_kind="question"),)
    return ()


def _how_many_do(line: str, perspective: str) -> tuple[ClauseThought, ...]:
    """«Сколько котов спит на диване?»: read as «пять котов …», with the number asked of."""
    from debilgi.config import thought_parts_enabled

    rest = re.fullmatch(r"(?i)\s*сколько\s+([^?]+\?)\s*", line)
    if rest is None or not thought_parts_enabled():
        return ()
    asked = _for_so_much(rest[1], perspective) or read_thoughts(
        f"Пять {rest[1]}", perspective=perspective)
    if not asked and (put := _done_first(rest[1])):
        asked = read_thoughts(put, perspective=perspective)  # («Сколько билетов купила Оля?»)
    if not asked and (words := rest[1].rstrip(" ?").split())[2:] and not (
            _is_number(words[-3])):  # («стоят 4 пачки чая?»: it is asked of no tea)
        # («Сколько у Оли осталось шаров?»: the number stands by its thing)
        asked = read_thoughts(" ".join([
            words[0].capitalize(), *words[1:-1], "пять", words[-1]]) + "?", perspective=perspective)
    whole = re.sub(r"(?i)\s*\b(вместе|всего)\b", "", rest[1])
    if len(asked) != 1 and whole != rest[1]:
        asked = read_thoughts(f"Пять {whole}", perspective=perspective)
    if not asked:  # («у Алии и Дамира?»: what is said of two is asked of each)
        told = read_thoughts(f"Пять {whole.rstrip(' ?')}.", perspective=perspective)
        asked = tuple(replace(t, clause_kind="question") for t in told) if len(told) > 1 else ()
    if not asked or any(t.focus_role is not None or t.clause_kind != "question" for t in asked):
        return ()
    if len(asked) == 1 and asked[0].predicate.lemma == "быть":
        return ()  # («сколько у Дани котов» is read as what is)
    how_many, said = ConceptLexeme("сколько", "сколько", "number"), []
    if len(asked) == 1 and (long := next((d for d in asked[0].dependencies if d.role == "time" and (
            d.argument.head.surface.casefold() == " ".join(
                ["пять", rest[1].split()[0].casefold()]))), None)) is not None and not any(
            d.role == "direct_object" for d in asked[0].dependencies):
        # «Сколько часов ехала машина?»: so long, as «ехала 5 часов» tells it
        from debilgi.language.being import _AS_HEARD

        unit = next((r.lemma for r in DEFAULT_MORPHOLOGY.parse_word(rest[1].split()[0])
                     if r.part_of_speech == "noun"), rest[1].split()[0])
        return (replace(asked[0], focus_role="direct_object", dependencies=tuple(
            SemanticDependency("direct_object", ConceptArgument(
                ConceptLexeme(unit, rest[1].split()[0].casefold(), "noun", _AS_HEARD), (how_many,),
                grammatical_case="accusative")) if d is long else d
            for d in asked[0].dependencies)),)
    for one in map(_counted_not_doing, asked):
        counted = next((d.role for d in one.dependencies if d.role in {
            "subject", "direct_object"} and any(
                m.lemma == "пять" for m in d.argument.modifiers)), None)
        if counted is None:
            return ()
        said.append(replace(one, focus_role=counted, dependencies=tuple(
            replace(d, argument=replace(d.argument, modifiers=tuple(
                how_many if m.part_of_speech == "number" else m for m in d.argument.modifiers)))
            if d.role == counted else d for d in one.dependencies)))
    return tuple(said)


def _counted_not_doing(thought: ClauseThought) -> ClauseThought:
    """«Сколько километров проехал поезд?»: so many of a thing take a doing in the neuter or the
    plural, so one who «проехал» is the other."""
    places = {d.role: d.argument for d in thought.dependencies}
    counted, other = places.get("subject"), places.get("direct_object")
    if (counted is None or other is None or other.preposition or not any(
            m.lemma == "пять" for m in counted.modifiers)):
        return thought
    # («сколько граммов весят 3 яблока?»: of two counted things it is asked of the other)
    of_two = any(m.part_of_speech == "number" for m in other.modifiers) and dict(
        counted.head.features).get("animacy") != "animate"
    if not of_two and (dict(thought.predicate.features).get("gender") not in {
            "masculine", "feminine"} or "nominative" not in _cases_of(other)):
        return thought
    turned = {"subject": replace(other, grammatical_case="nominative", head=replace(
        other.head, features=tuple((k, "nominative" if k == "case" else v)
                                   for k, v in other.head.features))),
              "direct_object": replace(counted, grammatical_case="accusative")}
    return replace(thought, dependencies=tuple(replace(
        d, argument=turned[d.role]) if d.role in turned else d for d in thought.dependencies))


def asked_price(turn) -> ClauseThought | None:
    """The price a turn asks («За сколько …?»), as one who is asked retells it."""
    asked = _for_how_much(getattr(turn, "written_prompt", "") or getattr(turn, "prompt", ""),
                          "user")
    return asked[0] if asked else None


def _halves_with_marks(line: str) -> tuple[str, ...]:
    """«Ерлан купил торт за 5000 тенге, а Айша спит» → its two sides, when each does its own doing
    and one holds what is only kept as it was written: read together, that side would be lost."""
    from debilgi.language.unread_parts import without_marks

    halves = tuple(h.strip() for h in re.split(r",\s+(?:а|но)\s+", line.rstrip(" .!")))
    if len(halves) != 2 or "?" in line:
        return ()
    kept = bool(without_marks(line)[1])
    for half in halves:
        structure = analyze_structured_utterance(half)
        words = [t.lemma for t in structure.tokens]
        if any(w in {"если", "когда", "что", "чтобы", "который", "не"} for w in words[:1]) or (
                not any(t.part_of_speech == "verb" for t in structure.tokens)
                or not any(t.semantic_role == "subject" for t in structure.tokens)):
            return ()
        kept = kept or any(t.semantic_role == "unassigned_content" for t in structure.tokens)
    return () if not kept else tuple(h[:1].upper() + h[1:] + "." for h in halves)


def _read_line(text, *, perspective: str, heard, before) -> tuple[ClauseThought, ...]:
    """``read_thoughts`` of a line whose words are written in full."""
    from debilgi.config import thought_parts_enabled

    if not thought_parts_enabled():
        return _read_whole(text, perspective=perspective, heard=heard, before=before)
    line = text.text if isinstance(text, StructuredUtterance) else text
    if asked := asked_time(line):
        # «С какого времени работает завод?» asks «когда» in words of its own
        if when := _read_whole(f"Когда {asked[0]}", perspective=perspective, heard=heard,
                               before=before):
            return tuple(replace(t, dependencies=tuple(replace(d, argument=replace(
                d.argument, head=replace(d.argument.head, surface=asked[1])))
                if d.argument.head.lemma == "когда" else d for d in t.dependencies))
                for t in when)
    thoughts = () if heard or before else _by_sentences(line, perspective)
    thoughts = thoughts or _read_whole(text, perspective=perspective, heard=heard, before=before)
    thoughts = tuple(map(_what_it_does, thoughts))
    if len(thoughts) > 1:
        from debilgi.language.left_out import who_it_was, whose_it_was

        return who_it_was(line, whose_it_was(line, thoughts))
    return thoughts


def _what_it_does(thought: ClauseThought) -> ClauseThought:
    """«3 билета стоят 900 рублей», «сколько стоят 3 билета?»: a form of two verbs («стоять»,
    «стоить»), where one of them is done to nothing and so much of something is told or asked."""
    doing = thought.predicate
    if doing.part_of_speech != "verb" or dict(doing.features).get("transitivity") != (
            "intransitive") or not any(d.role == "direct_object" and any(
                m.part_of_speech == "number" for m in d.argument.modifiers)
                or d.argument.head.lemma == "сколько" for d in thought.dependencies):
        return thought
    held = dict(doing.features)
    other = next((r for r in DEFAULT_MORPHOLOGY.parse_word(doing.surface.casefold())
                  if r.part_of_speech == "verb" and r.lemma != doing.lemma
                  and r.features().get("transitivity") == "transitive"
                  and all(r.features().get(k, held.get(k)) == held.get(k)
                          for k in ("tense", "person", "number", "gender"))), None)
    if other is None:
        return thought
    return replace(thought, predicate=replace(doing, lemma=other.lemma, features=tuple(
        {**held, "transitivity": "transitive",
         **{k: v for k, v in other.features().items() if k == "aspect" and v}}.items())))


def _by_sentences(line: str, perspective: str) -> tuple[ClauseThought, ...]:
    """What each sentence of a line says by itself, where every one of them says something:
    «Вася выше Пети. Коля спит.»"""
    from debilgi.language.unread_parts import sentences_of

    sentences = [s for s in sentences_of(line) if s.strip()]
    if len(sentences) < 2:
        return ()
    found: dict = {}
    for sentence in sentences:
        said = _read_whole(sentence, perspective=perspective, heard=(), before=())
        if not said:
            return ()  # what it leaves out may stand in the others
        found |= {(proposition_key(t), t.clause_kind): t for t in said}
    return tuple(found.values())


def _read_whole(text, *, perspective: str, heard, before) -> tuple[ClauseThought, ...]:
    line = text.text if isinstance(text, StructuredUtterance) else text
    if price := _for_how_much(line, perspective):
        return price
    if counted := _how_many_do(line, perspective):
        return counted
    from debilgi.config import thought_numbers_enabled

    if thought_numbers_enabled():
        from debilgi.language.measured import read_measured

        if found := read_measured(line, lambda plain: read_thoughts(
                plain, perspective=perspective)):
            return found
    from debilgi.config import (
        thought_fragments_enabled,
        thought_parts_enabled,
        thought_scales_enabled,
    )

    if thought_scales_enabled() and thought_parts_enabled():
        from debilgi.language.scales import read_ordered
        from debilgi.language.together import read_together

        if ordered := read_ordered(text, perspective) or read_together(text, perspective):
            return ordered
    from debilgi.config import thought_being_enabled

    if thought_being_enabled() and thought_parts_enabled():
        from debilgi.language.being import read_being

        if being := read_being(text, perspective):
            return being
        from debilgi.language.applied import every_such

        if all_so := every_such(line, perspective):
            return all_so
    if thought_parts_enabled():
        from debilgi.config import thought_conditions_enabled
        from debilgi.language.applied import as_condition
        from debilgi.language.line_core import named_again, unknown_names, with_names

        conditions = thought_conditions_enabled()
        line = text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(text)
        if names := unknown_names(line.text, line):
            return tuple(named_again(t, names) for t in read_thoughts(
                with_names(line.text, names), perspective=perspective, heard=heard,
                before=before))
        text = _with_commas(text)
        if conditions and (put := as_condition(line.text)) != line.text and (
                found := read_thoughts(put, perspective=perspective, heard=heard, before=before)):
            return found
        from debilgi.language.left_out import with_doing, with_things

        said = text.text if isinstance(text, StructuredUtterance) else text
        if (put := with_doing(with_things(said))) != said and (found := read_thoughts(
                put if isinstance(text, str) else analyze_structured_utterance(put),
                perspective=perspective, heard=heard, before=before)):
            return found  # «…, а красный нетоксичен»: with the thing put back
        if not (heard or before) and (both := _what_and_why(said, perspective)):
            return both
        if not (heard or before) and (halves := _halves_with_marks(said)):
            each = [read_thoughts(half, perspective=perspective) for half in halves]
            if all(each):
                return tuple(t for found in each for t in found)
    thoughts = _read_thoughts(text, perspective=perspective, heard=heard, before=before)
    from debilgi.config import (
        thought_conditions_enabled,
        thought_ears_enabled,
    )

    def conditioned(line: str) -> tuple:
        found = _read_thoughts(line, perspective=perspective)
        return _under_conditions(analyze_structured_utterance(line), found, perspective) if (
            found and thought_conditions_enabled()) else found

    if thoughts and thought_fragments_enabled():
        line = text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(
            text)
        thoughts = tuple(t for t in thoughts if not (_implied_past(t, line) and _past_subject_said(
            dict(t.predicate.features).get("gender"), line.tokens)))
    if thoughts and heard and thought_fragments_enabled():
        # (fragments) a past verb without a subject is the speaker's own, unless the turn just
        # heard spoke of someone else it can be about («Сын приехал?» — «Не приезжал»)
        others = [d.argument.head for t in heard for d in t.dependencies if d.role == "subject"
                  and d.argument.head.lemma not in _PEOPLE_IN_TALK
                  and d.argument.head.part_of_speech in {"noun", "pronoun"}]
        thoughts = tuple(t for t in thoughts if not (_implied_past(t, text) and any(
            dict(o.features).get("gender") in {None, dict(t.predicate.features).get("gender")}
            for o in others)))
    sentences = ()
    if thoughts and thought_parts_enabled() and not (heard or before):
        from debilgi.language.unread_parts import sentences_of

        sentences = sentences_of(text.text if isinstance(text, StructuredUtterance) else text)
    if len(sentences) > 1:
        # each sentence on its own: «если» of one says nothing about what another tells
        thoughts = tuple({proposition_key(t): t for line in sentences
                          for t in conditioned(line)}.values())
    elif thoughts and thought_conditions_enabled():
        thoughts = _under_conditions(text if isinstance(text, StructuredUtterance) else
                                     analyze_structured_utterance(text), thoughts, perspective)
    if thought_parts_enabled() and isinstance(text, str) and "№" in text:
        thoughts = ()  # «по накладной № 9 склад …»: the number is no count of what follows it
    if not thoughts and isinstance(text, str) and thought_parts_enabled():
        from debilgi.language.unread_parts import read_in_parts

        thoughts = read_in_parts(text, conditioned, analyze_structured_utterance,
                                 _said_to_speaker, perspective)
    if thoughts and thought_parts_enabled():
        from debilgi.language.left_out import as_told, by_the_same, each_clause, said_through
        from debilgi.language.line_core import of_its_gender, things_not_names
        from debilgi.language.soundness import sound
        from debilgi.language.unread_parts import nothing_lost, of_several, owed

        line = text.text if isinstance(text, StructuredUtterance) else text
        thoughts = tuple(of_its_gender(things_not_names(t, line)) for t in thoughts
                         if not _named_before(t, line))
        # what an answer or «а ты?» says is on the record of the turn before, not in its words
        recalled = tuple(t for t in thoughts if any(e.startswith("ellipsis") for e in t.evidence))
        view = turned_thought if perspective == "user" else None
        aloud = conditioned, analyze_structured_utterance

        def weighed(found) -> tuple:
            return sound(tuple(things_not_names(t, line) for t in found), line, view)

        kept = weighed(t for t in thoughts if t not in recalled) or weighed(
            () if recalled else owed(line, *aloud))
        if not kept and not recalled and isinstance(text, str):
            # what was read speaks against the line: its heart alone may still be told
            from debilgi.language.unread_parts import _each_of_several, read_heart

            def by_heart(said: str) -> tuple:
                return conditioned(said) or read_heart(
                    said, *aloud, _said_to_speaker, perspective)

            kept = each_clause(line, lambda said: read_thoughts(
                said, perspective=perspective)) or weighed(
                _each_of_several(line, *aloud)) or weighed(
                read_heart(line, *aloud, _said_to_speaker, perspective)) or weighed(
                _each_of_several(line, by_heart, analyze_structured_utterance))
        if kept and not recalled and (every := weighed(of_several(line, kept, *aloud))):
            kept = every  # «разводит кур, собак и свиней»: of each on the list
        if not recalled:
            kept = by_the_same(line, said_through(line, kept, conditioned), lambda said: weighed(
                conditioned(said)), lambda said: read_thoughts(said, perspective=perspective))
        kept = tuple(t for t in thoughts if t in recalled or t in kept) + tuple(
            t for t in kept if t not in thoughts)
        if len(kept) > len(thoughts) and not recalled:
            kept = as_told(line, kept)
        if len(sentences) > 1 and not recalled:
            # a sentence that gave nothing beside the others is read as it would be alone
            held = [{w for x in (t.predicate, *(d.argument.head for d in t.dependencies))
                     if x.part_of_speech in {"verb", "noun", "adjective", "participle"}
                     and x.surface.casefold() != "быть" for w in _words_of(x.surface)}
                    for t in kept]
            kept += tuple(t for s in sentences if not any(
                h <= _words_of(s) for h in held) for t in weighed(
                read_thoughts(s, perspective=perspective))
                if proposition_key(t) not in map(proposition_key, kept))
        thoughts = tuple(things_not_names(t, line) for t in nothing_lost(
            kept, line, _said_to_speaker, perspective))
    if thoughts and thought_ears_enabled():
        thoughts = tuple(_heard_by_experience(t) for t in thoughts)
    if not thoughts and thought_being_enabled() and thought_parts_enabled():
        from debilgi.language.unread_parts import sentences_of

        said = sentences_of(text.text if isinstance(text, StructuredUtterance) else text)
        if len(said) > 1:  # «Привет! Оля дома?»
            return tuple(t for s in said for t in read_being(s, perspective))
    return thoughts


def _words_of(text: str) -> frozenset[str]:
    return frozenset(w.casefold() for w in re.findall(r"[\w-]+", text))


CONDITION_ROLE = "condition"
_CONDITIONAL = frozenset(k for k, v in _SUBORDINATE_MARKERS.items() if v == "advcl:condition")
_WHENEVER = frozenset(k for k, v in _SUBORDINATE_MARKERS.items() if v == "advcl:time")


def _asked_under(text: str, perspective: str, heard, before) -> tuple[ClauseThought, ...]:
    """«Если у Пети осталось 4 ящика, сколько ящиков он купил?»: the question whole, and what it
    is asked under kept with it, word for word."""
    line = text.strip()
    if not line.endswith("?") or not re.match(r"(?i)если\s", line):
        return ()
    for comma in reversed([m.start() for m in re.finditer(r",\s", line)]):
        condition, rest = line[:comma], re.sub(r"(?i)^то\s+", "", line[comma + 1:].strip())
        if not _can_be_so(condition) or (said := _said_to_speaker(condition, perspective)) is None:
            continue
        asked = read_thoughts(rest[:1].upper() + rest[1:], perspective=perspective, heard=heard,
                              before=before)
        if len(asked) == 1 and asked[0].clause_kind == "question" and not any(
                d.role == CONDITION_ROLE for d in asked[0].dependencies):
            said = _written_as(said, line)
            node = SemanticDependency(CONDITION_ROLE, ConceptArgument(ConceptLexeme(
                said.casefold(), said[:1].lower() + said[1:], "clause")))
            return (replace(asked[0], dependencies=(*asked[0].dependencies, node)),)
    return ()


def _under_conditions(structure: StructuredUtterance, thoughts, perspective: str) -> tuple:
    """(``DEBILGI_THOUGHT_CONDITIONS``) What a line says only under a condition is marked with it
    and is a content, no fact: «если идёт дождь, Петя сидит дома» does not say he sits at home.
    What the condition itself says is not told as so either. «Когда» with nothing past in the
    line says the same («когда идёт дождь, …»); of something past it tells what was."""
    if any(t.clause_kind == "question" for t in thoughts):
        return thoughts  # a supposition put to the hearer is read by its own reader
    said = [t for t in structure.tokens if t.surface[:1].isalnum()]
    markers = _CONDITIONAL if any(
        dict(t.grammatical_features).get("tense") == "past" for t in said) else (
        _CONDITIONAL | _WHENEVER)
    marker = next((t for t, after in zip(said, [*said[1:], None], strict=True)
                   if t.surface.casefold() in markers and not (
                       after is not None and after.surface.casefold() == "что")), None)
    if marker is None:
        return thoughts
    text, at = structure.text, _token_starts(structure)
    if not at:
        return ()
    start = at[marker.index]
    parent = next((k.parent_clause_index for k in structure.clause_links if k.relation in {
        "advcl:condition", "advcl:time"}), None)
    pieces = _clause_texts_by_index(structure)
    if any(t.index < marker.index and t.part_of_speech not in _LINKING for t in said):
        condition, main = text[start:], text[:start]
    elif parent in pieces and pieces[parent] in text[start:]:
        cut = text.index(pieces[parent], start)
        condition, main = text[start:cut], text[cut:]
    else:
        condition, _, main = text[start:].rpartition(",")
    condition = re.sub(r"[\s,;]+то$", "", condition.strip(" ,;.!…—–-"), flags=re.I)
    if not condition or not main.strip(" ,;.!…—–-"):
        return ()
    if not _can_be_so(condition):
        return thoughts  # «если честно», «если что»: a way of talking, nothing hangs on it
    condition = _said_to_speaker(condition, perspective)
    if condition is None:
        return ()
    under = {proposition_key(t) for t in _read_thoughts(
        main.strip(" ,;—–-"), perspective=perspective)}
    condition = _written_as(condition, structure.text)
    node = SemanticDependency(CONDITION_ROLE, ConceptArgument(ConceptLexeme(
        condition.casefold(), condition[:1].lower() + condition[1:], "clause")))
    return tuple(replace(t, clause_kind="content", dependencies=(*t.dependencies, node))
                 for t in thoughts if proposition_key(t) in under)


def _written_as(said: str, line: str) -> str:
    """The words of ``said`` with the capitals they have inside ``line`` («если Костя придёт»)."""
    names = {w.casefold(): w for w in re.findall(r"(?<=[^\W_])[\s,«\"(-]+([^\W\d_]+)", line)
             if w[:1].isupper()}
    return re.sub(r"[^\W\d_]+", lambda m: names.get(m.group(), m.group()), said)


def _can_be_so(condition: str) -> bool:
    """The words after «если» name something done, a thing, someone or a state («холодно»)."""
    words = [w for w in tokenize(condition)[1:] if w[:1].isalnum() and w.casefold() != "что"]
    readings = [r for w in words for r in _morphology().parse_word(w.casefold())]
    return any({"VERB", "INFN", "NOUN", "NPRO", "PRED", "Prdx", "PRTS", "NUMR"} & r.grammemes
               or "ADJS" in r.grammemes and "neut" not in r.grammemes
               for r in readings) or any(w[:1].isdigit() for w in words)


def _said_to_speaker(text: str, perspective: str) -> str | None:
    """The words of a speaker said back to them («если я найду деньги» — «если ты найдёшь
    деньги»); ``None`` where a word has no form for that."""
    if perspective != "user":
        return text
    structure = analyze_structured_utterance(text)
    starts = _token_starts(structure)
    if not starts:
        return None
    turned, end, before = [], 0, None
    for token in structure.tokens:
        features = dict(token.grammatical_features)
        said = token.surface
        other = {"first": "second", "second": "first"}.get(features.get("person"))
        if token.part_of_speech == "verb" and features.get("mood") == "imperative":
            if before is not None and before.surface[:1].isdigit():
                before = token
                continue  # «120 см»: a number counts it, it asks nothing of anyone
            from debilgi.config import thought_language_enabled

            if not thought_language_enabled():
                return None
            # («Открой файл»: what is asked stays as it was asked, whoever retells it)
        before = token
        if token.part_of_speech == "verb" and other:
            said = DEFAULT_MORPHOLOGY.inflect(token.lemma, person=other, **{
                k: features[k] for k in ("number", "tense") if features.get(k)})
        elif token.part_of_speech != "verb" and (
                counterpart := deictic_counterpart(token.lemma)):
            form = {k: features[k] for k in ("case", "number", "gender") if features.get(k)}
            said = counterpart if token.surface.casefold() == token.lemma else (
                DEFAULT_MORPHOLOGY.inflect(counterpart, **form))
        if said is None:
            return None
        at = starts[token.index]
        turned += [structure.text[end:at], said]
        end = at + len(token.surface)
    said = "".join((*turned, structure.text[end:]))
    # «ко мне», «обо мне» — «к тебе», «о тебе»
    said = re.sub(r"\b(к|с|о|в|от|над|перед)о\s+(?=те?об|теб)", r"\1 ", re.sub(
        r"\bобо\s+(?=теб)", "о ", said))
    return re.sub(r"\bоб?\s+(?=мне\b)", "обо ", re.sub(
        r"\b(к|с|в|от|над|перед)\s+(?=мн)", r"\1о ", said))


_LINKING = frozenset({"conjunction", "particle", "interjection"})


def _token_starts(structure: StructuredUtterance) -> dict[int, int]:
    """Where each token stands in the text."""
    low, cursor, starts = structure.text.lower(), 0, {}
    for token in structure.tokens:
        found = low.find(token.surface.lower(), cursor) if token.surface else -1
        if found < 0:
            return {}
        starts[token.index] = found
        cursor = found + len(token.surface)
    return starts


def conditional(thought: ClauseThought) -> bool:
    return any(d.role == CONDITION_ROLE for d in thought.dependencies)


def _on_condition(question: ClauseThought, told) -> tuple:
    """No fact answers, but something told under a condition does: the answer with every
    condition it was told under («Петя сидит дома, если идёт дождь»)."""
    answers, offered = {}, []
    for fact in told:
        if not conditional(fact):
            continue
        answer = _answered_by(question, replace(fact, clause_kind="statement"))
        if answer is not None:
            offered.append((fact, answer))
        if answer is not None:
            node = next(d for d in fact.dependencies if d.role == CONDITION_ROLE)
            answer = replace(answer, dependencies=(*answer.dependencies, node), evidence=(
                *question.evidence, f"answer_on:{proposition_key(fact)!r}"),
                confidence=round(fact.confidence * 0.9, 3))
            answers.setdefault(proposition_key(answer), answer)
    if len(offered) == len(answers) == 2 and (one := _one_or_other(*offered)) is not None:
        return (("answer", one),)
    return tuple(("answer", a) for a in answers.values())


def _one_or_other(one: tuple, other: tuple) -> ClauseThought | None:
    """«Вася купил хлеб или молоко»: which of the two is not known, and it is told so."""
    (fact, answer), (rival, second) = one, other
    for held, against in ((fact, second), (rival, answer)):
        # (each is told to hold where the other does not)
        under = next(d for d in held.dependencies if d.role == CONDITION_ROLE).argument.head.surface
        words = under.casefold().split()
        if "не" not in words or not {a.argument.head.surface.casefold() for a in (
                against.dependencies) if a.role != CONDITION_ROLE} <= {*words}:
            return None
    apart = [(d, next((e for e in second.dependencies if e.role == d.role), None))
             for d in answer.dependencies if d.role != CONDITION_ROLE]
    apart = [(d, e) for d, e in apart if e is None or (
        e.argument.head.lemma != d.argument.head.lemma)]
    if len(apart) != 1 or apart[0][1] is None or answer.negated != second.negated or (
            answer.predicate.lemma != second.predicate.lemma):
        return None
    mine, theirs = apart[0]
    of = theirs.argument
    told = (ConceptLexeme("или", "или", "conjunction"), *of.modifiers, of.head, *of.postmodifiers)
    if of.preposition:
        told = (told[0], ConceptLexeme(of.preposition, of.preposition, "preposition"), *told[1:])
    return replace(answer, dependencies=tuple(
        replace(d, argument=replace(d.argument, postmodifiers=(*d.argument.postmodifiers, *told)))
        if d is mine else d for d in answer.dependencies if d.role != CONDITION_ROLE), evidence=(
            *answer.evidence, f"answer_on:{proposition_key(rival)!r}"))


def _but_if(answer: ClauseThought, used, told) -> ClauseThought:
    """An answer by one record, with what was told to turn it over: «Петя ходит в школу, но если
    идёт дождь, не ходит»."""
    if len(used) != 1 or conditional(answer):
        return answer
    against = []
    for fact in told:
        if not conditional(fact) or fact.negated == used[0].negated or "either" in fact.evidence:
            continue  # («Захар поёт или Руслан спит» sets no terms for his singing)
        under = next(d for d in fact.dependencies if d.role == CONDITION_ROLE)
        bare = replace(fact, clause_kind="statement", dependencies=tuple(
            d for d in fact.dependencies if d is not under))
        if proposition_key(bare, signed=False) == proposition_key(used[0], signed=False):
            doing = f"{'не ' if fact.negated else ''}{fact.predicate.surface}"
            said = f"{under.argument.head.surface}, {doing}"
            if all(said.casefold() != other.casefold() for _, other, _ in against):
                against.append((under, said, fact))  # (one told line may be kept twice)
    if len(against) != 1 or not used[0].predicate.surface:
        return answer
    under, said, fact = against[0]
    said = f"но {said}"
    return replace(answer, dependencies=(*answer.dependencies, replace(
        under, argument=replace(under.argument, head=replace(
            under.argument.head, surface=said, lemma=said.casefold())))), evidence=(
                *answer.evidence, f"answer_on:{proposition_key(fact)!r}"))


_PEOPLE_IN_TALK = frozenset({"я", "ты", "мы", "вы"})


def _implied_past(thought: ClauseThought, text) -> bool:
    """The subject of the thought was taken from its past verb, not said."""
    subject = _subject_lemma(thought)
    if subject not in {"я", "ты"} or dict(thought.predicate.features).get("tense") != "past":
        return False
    structure = text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(
        text)
    return not any(t.lemma in _PEOPLE_IN_TALK for t in structure.tokens)


def _read_thoughts(
    text: str | StructuredUtterance, *, perspective: str = "user",
    heard: tuple[ClauseThought, ...] = (), before: tuple[ClauseThought, ...] = (),
) -> tuple[ClauseThought, ...]:
    from debilgi.config import thought_language_enabled, thought_rules_enabled

    if not thought_language_enabled():
        return ()
    if (tries := _TRIES.get()) is not None:
        tries[0] += 1
        if tired():
            return ()
    if thought_rules_enabled() and isinstance(text, str) and (unsure := _guess_read(text)):
        # (rules) «Наверное, сын Кати живёт в Омске»: what is said is a guess, and stays one
        word, rest = unsure
        return tuple(replace(t, evidence=(*t.evidence, "guess", f"hedge:{word}"))
                     for t in read_thoughts(rest[:1].upper() + rest[1:], perspective=perspective,
                                            heard=heard, before=before))
    structure = (
        text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(text)
    )
    whole = read_thought(structure, perspective=perspective)
    if whole is not None and len(structure.clauses) <= 1 and not _returns(structure.text):
        return (whole,)
    from debilgi.config import thought_beliefs_enabled

    if thought_beliefs_enabled() and len(structure.clauses) > 1:
        # (beliefs) a clause that holds another («Вася думает, что …»): the held one is a
        # thought of its own, the holder's content, not a fact
        from debilgi.language.held_thoughts import nest

        in_verb_line = any(t.part_of_speech == "verb" for t in structure.tokens)
        by_clause = {}
        for index, piece in _clause_texts_by_index(structure).items():
            found = _held_clause(structure, index, piece, lambda line: read_thought(
                line, perspective=perspective, in_verb_line=in_verb_line)) or read_thought(
                    piece, perspective=perspective, in_verb_line=in_verb_line)
            if found is not None:
                by_clause[index] = found
        nested = nest(structure, by_clause)
        if nested is not None:
            return nested
    pieces = _clause_texts(structure) if len(structure.clauses) > 1 else (structure.text,)
    thoughts: list[ClauseThought] = []
    _read_pieces(pieces, thoughts, perspective, heard, before,
                 any(t.part_of_speech == "verb" for t in structure.tokens))
    if not thoughts and whole is not None:
        thoughts.append(whole)
    if not thoughts:
        from debilgi.config import thought_wide_enabled

        if thought_wide_enabled():
            thoughts.extend(_coordinated(structure, perspective) or _apposed(
                structure, perspective))
    return tuple(thoughts)


def _read_pieces(pieces, thoughts, perspective, heard, before, in_verb_line) -> None:
    """Each clause of a line, and the parts between its commas, read as thoughts."""

    def add(found: ClauseThought | None) -> None:
        if found is not None and found not in thoughts:
            thoughts.append(found)

    def counted_or_had(chunk: str) -> tuple:
        from debilgi.config import thought_being_enabled, thought_parts_enabled

        if not thought_parts_enabled() or not re.search(r"\d", chunk):
            return ()
        from debilgi.language.being import read_being
        from debilgi.language.unread_parts import _read_sentence

        said, found = re.sub(r"(?i)^\s*(?:а|и|но)\s+", "", chunk.strip(" ,.!")), ()
        if thought_being_enabled() and re.match(r"(?i)у\s", said):
            found = read_being(said, perspective)

        def one(line: str) -> tuple:
            return () if (t := read_thought(line, perspective=perspective)) is None else (t,)

        if not found and re.search(r"\d$", said):
            # («он отдал Оле 2»: the number stays by its word)
            found = _read_sentence(
                said, one, analyze_structured_utterance, _said_to_speaker, perspective)
        return found if len(found) == 1 else ()

    for piece in pieces:
        thought = read_thought(piece, perspective=perspective,
                               in_verb_line=in_verb_line) if len(pieces) > 1 else None
        if thought is not None:
            add(thought)
            continue
        # A clause the parser did not split («Я Катя, как тебя зовут?», «я юрист, работаю в
        # школе») is tried part by part between its commas; a part without its own subject takes
        # the person from its verb, as a lone clause does. A part that is elliptic («а ты?»,
        # «Учителем») is read on the thoughts before it and the hearer's (Я3).
        chunks = [c for c in _COMMA_PARTS.split(piece) if c.strip(" ,;:-—–")] or [piece]
        for chunk in chunks:
            part = read_thought(chunk, perspective=perspective,
                                in_verb_line=in_verb_line) if len(chunks) > 1 else None
            if part is None and len(chunks) + len(pieces) > 2 and counted_or_had(chunk):
                # («У Пети было 5 яблок, он отдал 2»: it only says what is, beside a doing)
                add(counted_or_had(chunk)[0])
                continue
            add(part if part is not None else _elliptic(chunk, (*before, *thoughts), heard,
                                                       perspective))


def _case_of(token) -> str | None:
    return dict(token.grammatical_features).get("case")


def _apposed(structure: StructuredUtterance, perspective: str) -> tuple:
    """(wide) «Мой друг Петя живёт в Туле»: a noun put right before a name in the same case
    says who the name is. Two thoughts: the line with the name alone («Петя живёт в Туле»), and
    the name is that noun («Петя — мой друг»), when the line with the name alone is a thought."""
    from debilgi.config import thought_whole_line_enabled

    if len(structure.clauses) != 1:
        return ()
    tokens, whole = structure.tokens, thought_whole_line_enabled()
    for left, right in zip(tokens, tokens[1:], strict=False):
        if left.part_of_speech != "noun" or right.part_of_speech != "noun" or (
                left.entity_kind or _readings_all(left.lemma, {"Name", "Surn", "Patr"})):
            continue
        if not any({"Name", "Surn", "Patr"} & set(r.grammemes)
                   for r in DEFAULT_MORPHOLOGY.parse_word(right.lemma)):
            continue
        if not (_forms(left) & _forms(right)):
            continue  # a noun and a name in apposition agree in case and number
        if whole and any({"Name", "Surn"} & set(r.grammemes) and "Fixd" in r.grammemes
                         for r in DEFAULT_MORPHOLOGY.parse_word(left.lemma)):
            continue  # «Генри Кавендиш» is one name, whatever else «генри» may be
        if whole and _case_of(right) == "genitive" != _case_of(left):
            continue  # «брата Оли»: whose brother, not a brother called so
        start = left.index
        while start > 0 and tokens[start - 1].part_of_speech == "adjective":
            start -= 1
        drop = set(range(start, left.index + 1))
        text = " ".join(t.surface for t in tokens if t.index not in drop)
        rest = read_thought(text, perspective=perspective)
        if rest is None or not any(d.argument.head.lemma == right.lemma
                                   for d in rest.dependencies):
            continue
        name = replace(_lexeme(right, perspective, True), features=(("case", "nominative"),))
        kind = replace(_lexeme(left, perspective, True), features=(("case", "nominative"),))
        who = ClauseThought(
            ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
            (
                SemanticDependency("subject", ConceptArgument(
                    name, grammatical_case="nominative")),
                SemanticDependency("predicate_complement", ConceptArgument(
                    kind, tuple(_lexeme(t, perspective, True) for t in tokens[start:left.index]),
                    grammatical_case="nominative")),
            ),
            predicate_class="copular",
        )
        return (rest, who)
    return ()


def _cases(token) -> set:
    """Every case a written form may stand in."""
    found = {r.features().get("case") for r in DEFAULT_MORPHOLOGY.parse_word(token.surface)
             if r.lemma == token.lemma}
    found.add(dict(token.grammatical_features).get("case"))
    return found - {None}


def _forms(token) -> set:
    """Every (case, number) a written form may stand in."""
    return {(r.features().get("case"), r.features().get("number"))
            for r in DEFAULT_MORPHOLOGY.parse_word(token.surface) if r.lemma == token.lemma}


def _coordinated(structure: StructuredUtterance, perspective: str) -> tuple:
    """(wide) «Я люблю собак и кошек»: one thought for each of two nouns joined by «и», when the
    line read with only one of them is a thought, and the two thoughts differ in that noun
    alone. Nothing else of the line is guessed."""
    if len(structure.clauses) != 1:
        return ()
    tokens = structure.tokens
    found: list = []
    from debilgi.config import thought_reading_enabled

    # (reading) «у тебя есть желание или страх?»: a question that offers two things asks of
    # each; each is read as a question of its own, marked as one of the alternatives. A
    # statement with «или» says neither, and stays unread.
    offered = thought_reading_enabled() and structure.text.rstrip().endswith("?")
    for coordination in structure.clauses[0].coordinations:
        alternative = coordination.relation == "alternative" and offered
        if (coordination.relation != "additive" and not alternative) or len(
                coordination.member_indices) != 2:
            continue
        left, right = (tokens[i] for i in coordination.member_indices)
        if left.part_of_speech != "noun" or right.part_of_speech != "noun" or not (
                _cases(left) & _cases(right)):
            continue  # joined nouns stand in one case («собак и кошек»: both may be accusative)
        # the right member takes the adjectives right before it with it
        start = right.index
        while start - 1 > coordination.conjunction_index and tokens[start - 1].part_of_speech == (
                "adjective"):
            start -= 1
        dropped = (set(range(coordination.conjunction_index, right.index + 1)),
                   set(range(left.index, start)))
        readings = []
        for drop in dropped:
            text = " ".join(t.surface for t in tokens if t.index not in drop)
            readings.append(read_thought(text, perspective=perspective))
        if None in readings:
            continue
        one, other = readings
        heads = {right.lemma, left.lemma}
        same = [(d.role, d.argument.head.lemma) for d in one.dependencies]
        then = [(d.role, d.argument.head.lemma) for d in other.dependencies]
        differ = [(a, b) for a, b in zip(same, then, strict=False) if a != b]
        if len(same) != len(then) or len(differ) != 1 or {
                differ[0][0][1], differ[0][1][1]} != heads or differ[0][0][0] != differ[0][1][0]:
            continue
        for thought in readings:
            if alternative:
                thought = replace(thought, evidence=(*thought.evidence, "alternative"))
            if thought not in found:
                found.append(thought)
    return tuple(found)


_ADDRESSEE_WORDS = frozenset({"ты", "вы", "тебя", "вас", "тебе", "вам", "сам", "сама", "сами"})


def _returns(text: str) -> bool:
    """The line ends in a return («…, а у тебя?»): its own part and the return are two
    thoughts, not one question."""
    from debilgi.language.dialogue_learning import _RECIPROCAL_WORDS

    chunks = [c for c in _COMMA_PARTS.split(text) if c.strip(" ,;:-—–?!.")]
    words = set(re.findall(r"[^\W\d_]+", chunks[-1].casefold())) if len(chunks) > 1 else set()
    return bool(words) and words <= _RECIPROCAL_WORDS and bool(_ADDRESSEE_WORDS & words)


UNNAMED = "кто-то"


def unnamed_doer(argument: ConceptArgument | None) -> bool:
    return argument is not None and ("unnamed", "true") in argument.head.features


def _only_doers(word: str) -> bool:
    """A noun that can stand only for those who do («дети», «солдаты»), never for what is done
    to."""
    nouns = [r for r in DEFAULT_MORPHOLOGY.parse_word(word) if r.part_of_speech == "noun"]
    cases = {r.features().get("case") for r in nouns if r.number == "plural"}
    return bool(nouns) and "nominative" in cases and "accusative" not in {
        r.features().get("case") for r in nouns}


def _named_before(thought: ClauseThought, line: str) -> bool:
    """«Дети пришли и съели торт»: no one is unnamed where many are named or did something before
    and what it is done to does not open its own clause; who did both is told by the clause
    before."""
    if not any(unnamed_doer(d.argument) for d in thought.dependencies if d.role == "subject"):
        return False
    words = [w.casefold() for w in re.findall(r"[^\W_]+", line)]
    done = thought.predicate.surface.casefold()
    if done not in words:
        return False
    at = words.index(done)
    did = [i for i, w in enumerate(words[:at]) if any(
        r.tense and r.number == "plural" and "VERB" in r.grammemes
        for r in DEFAULT_MORPHOLOGY.parse_word(w))]
    things = {d.argument.head.surface.casefold() for d in thought.dependencies
              if d.role in {"direct_object", "indirect_object"}}
    own = words[did[-1] + 1 if did else 0:at]
    # («соседи хвалят этот двор и не чистят его»: «его» is after the doing, it opens nothing;
    # «зачем вы, Оля, спросили»: who did it stands before the name they are called by)
    return any(_only_doers(w) for w in own) or bool(did) and not (
        things - set(words[at + 1:])) & set(own) or any("NPRO" in r.grammemes and (
            r.features().get("case") == "nominative" and r.number == "plural")
            for w in own[-2:] for r in DEFAULT_MORPHOLOGY.parse_word(w))


def _unnamed_doer(verb, clause, tokens) -> ConceptArgument | None:
    """(``DEBILGI_THOUGHT_PARTS``) «Матч отменят», «Пете подарили часы»: a doing of several, with
    no one named and something it is done to, is done by someone the speaker leaves unnamed."""
    from debilgi.config import thought_parts_enabled

    features = dict(verb.grammatical_features) if verb is not None else {}
    number = features.get("number")
    # («Удаляет элемент из списка»: one does it, and what the talk is about tells which)
    one = number == "singular" and features.get("person") == "third" and features.get(
        "tense") in {"present", "future"}
    if not thought_parts_enabled() or not (one or number == "plural") or features.get(
            "person") in {"first", "second"} or "impr" in verb.grammemes or (
                verb.lemma == "звать"):  # («его зовут Коля»: that is his name)
        return None
    asked = tokens[clause.question_target_index] if clause.question_target_index is not None else (
        None)
    if not (clause.direct_object_indices or clause.indirect_object_indices or asked is not None
            and asked.surface.casefold() in (
                {"что", "кого", "кому"} if any(t.surface == "?" for t in tokens) else {"что"})):
        # («думаю, что построят»: what is held needs nothing it is done to)
        return None
    own = tokens[clause.token_start:clause.token_end]
    if any(t.surface.casefold() in {"все", "сами", "себе", "себя"}
           or t.surface.casefold() == "те" and (  # «спешат те, кто опоздал»
               t.index + 1 == len(tokens) or tokens[t.index + 1].part_of_speech != "noun")
           or t.part_of_speech in {"pronoun", "adjective"} and any(
               r.features().get("case") == "nominative" and r.number == "plural"
               and "NPRO" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(t.surface))
           for t in own):
        return None  # «все сменили резину», «они …»: someone is named
    if verb.lemma == "быть" and not any("INFN" in t.grammemes for t in own):
        return None
    done_to = {"accusative", "genitive", "instrumental"}
    for places, cases in ((clause.direct_object_indices, done_to),
                          (clause.indirect_object_indices, {"dative"})):
        if any(not cases & {r.features().get("case") for r in DEFAULT_MORPHOLOGY.parse_word(
                tokens[i].surface)} for i in places):
            return None  # «дом строили соседи»: that is who did it
    return ConceptArgument(ConceptLexeme(UNNAMED, "", "pronoun", (
        ("case", "nominative"), ("elided", "true"), ("number", number), ("person", "third"),
        ("unnamed", "true"))), grammatical_case="nominative")


def _so_around(verb, tokens) -> bool:
    """«Будет весело», «стало холодно»: how it is around is said of no one."""
    from debilgi.config import thought_parts_enabled

    return thought_parts_enabled() and verb is not None and verb.lemma in {
        "быть", "стать", "становиться"} and any(
        "ADJS" in reading.grammemes and reading.gender == "neuter"
        for t in tokens if t.part_of_speech == "adverb"
        for reading in DEFAULT_MORPHOLOGY.parse_word(t.surface))


def _none_there(doer: ConceptArgument, verb, tokens) -> bool:
    """«На неё не действует никаких сил», «у него не будет денег»: with «не», a doing in the form
    of no one, a thing in the genitive and a «she» or «he» it is so for, who would be «себя» if
    they did it. What is not there does nothing, and neither does the one spoken of before."""
    from debilgi.config import thought_parts_enabled

    if not thought_parts_enabled() or verb is None or not verb.index:
        return False
    said = dict(verb.grammatical_features)
    if tokens[verb.index - 1].lemma != "не" or said.get("number") != "singular" or not (
            said.get("person") == "third" or said.get("gender") == "neuter"):
        return False

    def reads(token, **wanted):
        return any(all(r.features().get(k) == v for k, v in wanted.items())
                   and r.part_of_speech == "noun"
                   for r in DEFAULT_MORPHOLOGY.parse_word(token.surface))

    head = dict(doer.head.features)
    of_whom = any(before.part_of_speech == "preposition" and any(
        "Af-p" in r.grammemes and all(
            not head.get(k) or not r.features().get(k) or head[k] == r.features()[k]
            for k in ("number", "gender")) for r in DEFAULT_MORPHOLOGY.parse_word(t.surface))
        for before, t in zip(tokens, tokens[1:], strict=False))
    return of_whom and any(reads(t, case="genitive") for t in tokens[verb.index + 1:])


def may_do(doer: ConceptArgument, verb) -> bool:
    """Whether who did the doing before can do this one too: the form of a verb says how many do
    it, and in the past of which gender («Егор заболеет, матч отменят» is not done by Egor)."""
    from debilgi.config import thought_parts_enabled

    if verb is None or verb.part_of_speech != "verb" or not thought_parts_enabled():
        return True
    said, head = dict(verb.grammatical_features), dict(doer.head.features)
    talker = doer.head.lemma in {"я", "ты", "мы", "вы"}
    if "Impe" in verb.grammemes:
        return False
    if said.get("person") in {"first", "second"}:
        return talker or doer.head.entity_kind == "semantic_variable"
    if said.get("person") == "third" and talker:
        return False
    number = head.get("number") or ("plural" if doer.head.lemma in {"мы", "вы"} else
                                    "singular" if talker else None)
    if "count" in head or any(m.part_of_speech == "number" or m.surface[:1].isdigit()
                              for m in doer.modifiers):
        number = None  # «три друга пришли»
    if number and said.get("number") and number != said["number"] and doer.head.lemma != "вы":
        return False
    if said.get("tense") != "past" or said.get("number") != "singular" or not said.get("gender"):
        return True
    gender = {head.get("gender")} if head.get("gender") else {"masculine", "feminine"} if (
        talker) else set()
    if any("ms-f" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(doer.head.surface)):
        gender = {"masculine", "feminine"}
    return not gender or said["gender"] in gender


def _past_own(verb) -> bool:
    """(fragments) A singular past verb of a person, masculine or feminine, that a speaker
    leaves without a subject: it says what the speaker (or, asked, the hearer) did."""
    from debilgi.config import thought_fragments_enabled

    features = dict(verb.grammatical_features)
    return (thought_fragments_enabled() and verb.part_of_speech == "verb"
            and features.get("tense") == "past" and features.get("number") == "singular"
            and features.get("gender") in {"masculine", "feminine"})


def _past_subject_said(gender, tokens) -> bool:
    """(fragments) A noun of the line can be the subject of the past verb: it can stand in the
    nominative in the verb's gender and number («у меня рабочий день кончился», «там лоля ещё и
    пезду палила», where the parser splits the line at «и»), so the verb is not left to the
    speaker."""
    for token in tokens:
        if token.part_of_speech in {"verb", "pronoun", "preposition"}:
            continue
        for reading in DEFAULT_MORPHOLOGY.parse_word(token.surface):
            features = reading.features()
            if ("NOUN" in reading.grammemes and features.get("case") == "nominative"
                    and features.get("number") == "singular"
                    and features.get("gender") in {gender, None}):
                return True
    return False


def _about(thought: ClauseThought, people: set[str]) -> bool:
    """The thought is about one of ``people``: one of them fills a role («я студент», «у меня
    есть кот»)."""
    return any(d.argument.head.lemma in people for d in thought.dependencies)


def _subject_lemma(thought: ClauseThought) -> str | None:
    return next((d.argument.head.lemma for d in thought.dependencies if d.role == "subject"),
                None)


def _elliptic(
    piece: str, own: tuple[ClauseThought, ...], heard: tuple[ClauseThought, ...],
    perspective: str,
) -> ClauseThought | None:
    """An elliptic clause read on records (Я3), or ``None``.

    The speaker is «ты» in the agent's view of a person's words and «я» in its view of its own.
    «а ты?» / «а у тебя?» (only words of a return, one of them the addressee) is the speaker's
    own last statement turned to the hearer, as a yes/no question; when that statement answered
    the hearer's question with the same verb, or there is none, it is that question put back.
    A clause of one noun phrase answers the hearer's question about the speaker: it takes the
    asked role, if its case (and preposition) is the one asked. Nothing is filled from
    anywhere but these thoughts.
    """
    from debilgi.language.dialogue_learning import _RECIPROCAL_WORDS

    speaker = {"ты", "вы"} if perspective == "user" else {"я", "мы"}
    words = re.findall(r"[^\W\d_]+", piece.casefold())
    if not words or not heard and not own:
        return None
    asked = next((t for t in reversed(heard) if t.clause_kind == "question"
                  and _subject_lemma(t) in speaker), None)
    from debilgi.config import thought_fragments_enabled, thought_parts_enabled

    fragments = thought_fragments_enabled()
    if fragments and (polar := _polar_answer(piece, heard)) is not None:
        return polar
    if set(words) <= _RECIPROCAL_WORDS and _ADDRESSEE_WORDS & set(words):
        mine = [t for t in own if t.clause_kind != "question" and _about(t, speaker)]
        if mine and (asked is None or asked.predicate.lemma != mine[-1].predicate.lemma):
            return replace(turned_thought(mine[-1]), clause_kind="question", focus_role=None,
                           evidence=(*mine[-1].evidence, "ellipsis:return_own"))
        if asked is not None:
            return replace(turned_thought(asked),
                           evidence=(*asked.evidence, "ellipsis:return_question"))
        return None
    if fragments and (asked is None or asked.focus_role is None):
        # (fragments) a bare answer answers the question just heard, whoever it is about
        # («Как зовут собаку?» — «Рекс»): the last thought heard, if it asks a word
        asked = heard[-1] if heard and heard[-1].clause_kind == "question" else None
    if asked is None or asked.focus_role is None:
        return None
    target = next(d.argument for d in asked.dependencies if d.role == asked.focus_role)
    structure = analyze_structured_utterance(piece)
    content = [t for t in structure.tokens if t.surface[:1].isalnum()
               and t.part_of_speech not in {"conjunction", "particle", "interjection"}]
    prepositions = [t for t in content if t.part_of_speech == "preposition"]
    nouns = [t for t in content if t.part_of_speech == "noun"]
    if fragments and thought_parts_enabled() and len(content) == 1 and content[
            0].part_of_speech == {"predicate_complement": "adjective", "location": "adverb"}.get(
            asked.focus_role):
        # («Какой кот?» — «Чёрный», «Где Настя?» — «Дома»)
        word = _lexeme(content[0], perspective, True)
        if asked.focus_role == "location" or dict(word.features).get("case") == "nominative" and (
                target.head.part_of_speech == "adjective"):
            return replace(
                asked, clause_kind="statement", focus_role=None,
                dependencies=tuple(replace(d, argument=ConceptArgument(
                    word, grammatical_case=target.grammatical_case))
                    if d.role == asked.focus_role else d for d in asked.dependencies),
                evidence=(*asked.evidence, "ellipsis:answer"))
    if len(nouns) != 1 or len(prepositions) > 1 or any(
            t.part_of_speech not in {"noun", "adjective", "preposition"} for t in content):
        return None
    noun = nouns[0]
    if fragments:
        from debilgi.language.pragmatics import analyze_pragmatics

        if _mostly_interjection(_lexeme(noun, perspective, True)) or any(
                cue.surface == noun.surface.casefold() for cue in analyze_pragmatics(piece).cues):
            return None  # «Привет» after a question greets; it answers nothing
    preposition = prepositions[0].lemma if prepositions else None
    if preposition is not None and preposition != target.preposition and not (
            target.preposition is None and target.grammatical_case is None
            and (not fragments or asked.focus_role == "location")):
        return None  # «где?» takes any place; «на кого?» only «на …»; «почему?» no place
    case = target.grammatical_case
    reading = next((r for r in DEFAULT_MORPHOLOGY.parse_word(noun.surface)
                    if r.lemma == noun.lemma
                    and (case is None or r.features().get("case") == case)), None)
    if reading is None or (case is None and preposition is None):
        return None
    head = replace(_lexeme(noun, perspective, True),
                   features=tuple(sorted(reading.features().items())))
    answer = ConceptArgument(head, tuple(
        _lexeme(t, perspective, True) for t in content if t.part_of_speech == "adjective"),
        preposition=preposition, grammatical_case=reading.features().get("case"))
    return replace(
        asked, clause_kind="statement", focus_role=None,
        dependencies=tuple(replace(d, argument=answer) if d.role == asked.focus_role else d
                           for d in asked.dependencies),
        evidence=(*asked.evidence, "ellipsis:answer"))


def _polar_answer(piece: str, heard: tuple[ClauseThought, ...]) -> ClauseThought | None:
    """(fragments) A bare «да» or «нет» answers the yes/no question just heard: it is that
    thought said, or said with «не». «Не приезжал?» — «Нет» keeps the «не»; «Не приезжал?» —
    «Да» can mean either, so it is not read. Only the last thought heard is answered, and only
    when nothing but the yes or the no (and words that carry no content) is said."""
    from debilgi.language.request_focus import polarity_of

    if not heard or heard[-1].clause_kind != "question" or heard[-1].focus_role is not None:
        return None
    structure = analyze_structured_utterance(piece)
    content = [t for t in structure.tokens if t.surface[:1].isalnum()]
    polar = [polarity_of(t.lemma) for t in content if polarity_of(t.lemma) is not None]
    rest = [t for t in content if polarity_of(t.lemma) is None]
    if len(polar) != 1 or any(
            t.part_of_speech not in {"particle", "conjunction", "interjection"}
            or t.lemma == "не" for t in rest):
        return None
    asked = heard[-1]
    if asked.negated and polar[0]:
        return None
    return replace(asked, clause_kind="statement", focus_role=None,
                   negated=asked.negated or not polar[0],
                   evidence=(*asked.evidence, "ellipsis:polar"))


def turned_thought(thought: ClauseThought) -> ClauseThought:
    """The same thought from the other side of the conversation (Я3): «я» ↔ «ты», «мой» ↔
    «твой». What one speaker holds about the other is what the other holds about itself; a
    plural possessive stays, as in reading («наш» may or may not include the hearer)."""

    def turn(lexeme: ConceptLexeme) -> ConceptLexeme:
        counterpart = deictic_counterpart(lexeme.lemma, possessives=True,
                                          inclusive_possessives=False)
        if not counterpart:
            return lexeme
        features = dict(lexeme.features)
        cell = person_cell(counterpart)
        if cell and cell[2] == "personal":
            features["person"] = cell[0]
        return replace(lexeme, lemma=counterpart, surface=counterpart,
                       features=tuple(features.items()))

    def argument(item: ConceptArgument) -> ConceptArgument:
        return replace(item, head=turn(item.head),
                       modifiers=tuple(turn(m) for m in item.modifiers),
                       postmodifiers=tuple(turn(m) for m in item.postmodifiers))

    return replace(thought, dependencies=tuple(
        replace(d, argument=argument(d.argument)) for d in thought.dependencies))


def _asked_verb(thought: ClauseThought) -> str:
    """The verb a place is asked of: «быть» of «я студент» is not «быть» of «у меня есть кот»
    («Что у тебя есть?» asks the second, never «Что ты студент?»)."""
    lemma = thought.predicate.lemma
    return f"{lemma}:copular" if thought.predicate_class == "copular" else lemma


def asked_roles(thoughts) -> dict[tuple[str, str], tuple[ConceptArgument, int]]:
    """What people have been heard asking (Я3): for a predicate and a role, the asked word they
    put there («Кем ты работаешь?» → работать, direct_object: «кем») and how often. Only
    questions read with what they ask (``focus_role``) count; the most frequent asked word of a
    predicate and role wins. Nothing here is a fact: it is how a role of a verb is asked."""
    seen: dict[tuple[str, str], dict[tuple, list]] = {}
    for thought in thoughts:
        if thought.clause_kind != "question" or thought.focus_role is None:
            continue
        asked = next((d.argument for d in thought.dependencies
                      if d.role == thought.focus_role), None)
        if asked is None:
            continue
        forms = seen.setdefault((_asked_verb(thought), thought.focus_role), {})
        key = (asked.head.lemma, asked.preposition, asked.grammatical_case)
        entry = forms.setdefault(key, [asked, 0])
        entry[1] += 1
    return {
        place: tuple(max(forms.values(), key=lambda entry: entry[1]))  # type: ignore[misc]
        for place, forms in seen.items()
    }


_DERIVED_CONFIDENCE = 0.6


def derive_thoughts(
    thought: ClauseThought,
    asked: dict[tuple[str, str], tuple[ConceptArgument, int]] | None = None,
) -> tuple[tuple[str, ClauseThought], ...]:
    """New thoughts made from the parts of a heard one (Я3), never picked from a store.

    The heard thought is in the agent's view («ты» is the person). Three operations, each a
    change of parts, each marked in ``evidence`` with where it came from and held at a lower
    confidence, because a made thought is a question or a guess, never a fact:

    - ``ask_gap``: the same predicate, asked about a role it does not fill yet, with the asked
      word people use for that role of that verb (``asked``, from experience): «я работаю» →
      «Кем ты работаешь?». No experience of a role, no question about it.
    - ``return``: a question put to the agent, put back to the person («а ты?»).
    - ``self``: what the person said of themselves, wondered of the agent («люблю ли я …?»): a
      question to the agent's own experience, which only experience may answer.
    - ``answer``: a question put to the agent, as the frame of its answer: the same thought as a
      statement, its asked place still open until experience fills it.
    """
    made: list[tuple[str, ClauseThought]] = []
    evidence = (*thought.evidence, f"derived_from:{proposition_key(thought)!r}")

    def derived(operation: str, new: ClauseThought) -> None:
        new = replace(new, confidence=round(thought.confidence * _DERIVED_CONFIDENCE, 3),
                      evidence=(*evidence, f"derived:{operation}"))
        if all(proposition_key(new) != proposition_key(old) or new.focus_role != old.focus_role
               for _, old in made):
            made.append((operation, new))

    roles = {d.role for d in thought.dependencies}
    subject = next((d.argument.head.lemma for d in thought.dependencies if d.role == "subject"),
                   None)
    if asked and thought.clause_kind != "question":
        for (predicate, role), (word, _) in sorted(asked.items()):
            if predicate != _asked_verb(thought) or role in roles - {"manner", "cause"}:
                continue
            derived("ask_gap", replace(
                thought, clause_kind="question", focus_role=role,
                dependencies=(*thought.dependencies, SemanticDependency(role, word))))
    if thought.clause_kind == "question" and subject in {"я", "мы"}:
        derived("return", replace(turned_thought(thought), focus_role=thought.focus_role))
        # the frame of the agent's own answer; what fills it (the asked word, yes or no) is
        # the agent's experience to give, so the frame keeps the asked word as its open place
        derived("answer", replace(thought, clause_kind="statement"))
    if thought.clause_kind != "question" and subject in {"ты", "вы"}:
        derived("self", replace(turned_thought(thought), clause_kind="question",
                                focus_role=None))
    return tuple(made)


def thought_frame(thought: ClauseThought) -> tuple:
    """Who, which verb, which polarity and which roles, without what fills them (Я3): what a
    made thought shares with a reply whose places were filled by the replier's experience."""
    return (thought.predicate.lemma, _subject_lemma(thought), thought.negated,
            tuple(sorted({d.role for d in thought.dependencies})))


def operation_context(thought: ClauseThought) -> tuple[str, str]:
    """Where an operation is used: what the heard thought is (asks or tells) and whom it is
    about in the agent's view (the person, the agent, someone else)."""
    subject = _subject_lemma(thought)
    about = "person" if subject in {"ты", "вы"} else "agent" if subject in {"я", "мы"} else "other"
    return thought.clause_kind, about


def learn_operations(exchanges, asked=None) -> dict[tuple[str, tuple[str, str]], tuple[int, int]]:
    """How often each operation, used where it was used, made what a person then said (Я3).

    ``exchanges`` are (heard thoughts, reply thoughts) pairs, both in the replier's view. For an
    operation and its context the count is (made, met at frame level). It is experience: which
    way of making a thought from a heard one people take, and where. Nothing else is learned."""
    counts: dict[tuple[str, tuple[str, str]], list[int]] = {}
    for heard, reply in exchanges:
        frames = {thought_frame(t) for t in reply}
        for thought in heard:
            context = operation_context(thought)
            for operation, made in derive_thoughts(thought, asked):
                entry = counts.setdefault((operation, context), [0, 0])
                entry[0] += 1
                entry[1] += thought_frame(made) in frames
    return {place: (made, met) for place, (made, met) in counts.items()}


def ranked_thoughts(
    thought: ClauseThought,
    asked: dict[tuple[str, str], tuple[ConceptArgument, int]] | None,
    operations: dict[tuple[str, tuple[str, str]], tuple[int, int]],
) -> tuple[tuple[str, ClauseThought, float], ...]:
    """The made thoughts of a heard one, the way people most often took first (Я3). The weight
    of an operation in its context is (met + 1) / (made + 2): no experience is one half."""
    context = operation_context(thought)
    weighted = []
    for operation, made in derive_thoughts(thought, asked):
        tried, met = operations.get((operation, context), (0, 0))
        weighted.append((operation, made, (met + 1) / (tried + 2)))
    return tuple(sorted(weighted, key=lambda item: -item[2]))


_ME = frozenset({"я", "мы"})
_YOU = frozenset({"ты", "вы"})


def opening_questions(thoughts) -> tuple[tuple[ClauseThought, int], ...]:
    """What people ask one another to begin with (Я4), most asked first: each question read
    from experience about the hearer, cut to its asker, its verb and the place it asks, in the
    asker's view («Кем ты работаешь?»), with what is not a thing of its own («Чем ты любишь
    заниматься?» keeps «заниматься»). A question kept whole would carry another person's words
    (their nouns); cut to these parts it is a way of asking, made again each time it is used."""
    seen: dict[tuple[str, str], list] = {}
    for thought in thoughts:
        if (thought.clause_kind != "question" or thought.focus_role is None
                or _subject_lemma(thought) not in _ME):
            continue
        kept = tuple(d for d in thought.dependencies if d.role in {"subject", thought.focus_role}
                     or d.argument.head.part_of_speech not in {"noun", "proper_noun"})
        made = replace(turned_thought(replace(thought, dependencies=kept)),
                       evidence=("opening",), confidence=_DERIVED_CONFIDENCE)
        entry = seen.setdefault((thought.predicate.lemma, thought.focus_role), [made, 0])
        entry[1] += 1
    return tuple((made, count) for made, count in sorted(seen.values(), key=lambda e: -e[1]))


def answer_frame(thought: ClauseThought) -> tuple:
    """The shape of an answer without its words: verb, kind of predicate, roles."""
    return (thought.predicate.lemma, thought.predicate_class,
            tuple(sorted({d.role for d in thought.dependencies})))


def answer_frames(exchanges) -> dict[tuple[str, str], Counter]:
    """How people answer a question of what about themselves (Я4), from experience: for the
    asked verb and place, the shapes of the statements about themselves they answered with
    («Кем ты работаешь?» is answered by «я учитель» as often as by «я работаю учителем»).
    ``exchanges`` are (heard, reply) pairs in the replier's view."""
    frames: dict[tuple[str, str], Counter] = {}
    for heard, reply in exchanges:
        answers = [t for t in reply if t.clause_kind != "question" and _about(t, _ME)]
        for question in heard:
            if (question.clause_kind == "question" and question.focus_role is not None
                    and _about(question, _ME)):
                place = frames.setdefault((question.predicate.lemma, question.focus_role),
                                          Counter())
                place.update(answer_frame(t) for t in answers)
    return frames


_ANSWER_SHAPE_SEEN = 2
# a shape is an answer when at least this share of the answers to that place had it: a reply
# also says other things («я учитель, люблю гулять»), and those are not answers
_ANSWER_SHARE = 0.1


def own_answer(
    question: ClauseThought, own: tuple[ClauseThought, ...], frames: dict | None = None,
) -> ClauseThought | None:
    """The replier's own thought that answers a question about it (Я4), both in its view.

    A question of what («Кем ты работаешь?») is answered by an own statement with the same
    verb that fills the asked place, or else by one whose shape people answered that question
    with more than once and in a tenth of the answers at least (``frames``, from experience:
    «я менеджер»); a yes/no question by the
    own statement that is the same thought. Nothing else answers: what the replier does not
    hold stays open."""
    if not _about(question, _ME):
        return None
    facts = [f for f in own if f.clause_kind != "question" and _about(f, _ME)]
    for fact in facts:
        if fact.predicate.lemma != question.predicate.lemma:
            continue
        if question.focus_role is None:
            if proposition_key(fact) == proposition_key(question):
                return fact
        elif any(d.role == question.focus_role for d in fact.dependencies):
            return fact
    if question.focus_role is None or not frames:
        return None
    shapes = frames.get((question.predicate.lemma, question.focus_role), Counter())
    least = max(_ANSWER_SHAPE_SEEN, _ANSWER_SHARE * sum(shapes.values()))

    def weight(fact: ClauseThought) -> int:
        # a fact that says more than the shape («я менеджер в крупной компании») still has it
        verb, kind, roles = answer_frame(fact)
        return max((count for (v, k, r), count in shapes.items()
                    if (v, k) == (verb, kind) and set(r) <= set(roles) and count >= least),
                   default=0)

    seen = [(weight(f), f) for f in facts if weight(f)]
    return max(seen, key=lambda item: item[0])[1] if seen else None


def _told_of_doing(token, tokens, doing) -> ConceptLexeme | None:
    """(``DEBILGI_THOUGHT_PARTS``) «дед только пришёл», «больше всего любит чай»: what stands right
    before a doing and limits it, and the most of some measure, tell how it is done."""
    from debilgi.config import thought_parts_enabled

    if doing is None or not thought_parts_enabled():
        return None
    after = next((t for t in tokens if t.index == token.index + 1), None)
    if token.lemma == "только" and after is doing and "INFN" not in doing.grammemes and not any(
            t.lemma == "как" for t in tokens if t.index < token.index):  # «как только придёт»
        return ConceptLexeme("только", token.surface.casefold(), "adverb")
    if "COMP" in token.grammemes and after is not None and (
            after.surface.casefold() == "всего" and token.surface.casefold() != "скорее"):
        said = f"{token.surface.casefold()} всего"
        return ConceptLexeme(said, said, "adverb")
    ends = token.index > doing.index and not (after and after.surface.isalpha()) and not any(
        t.surface == "," for t in tokens if doing.index < t.index < token.index)
    if "COMP" in token.grammemes and (after is doing or ends) and token.index and (
            token.part_of_speech == "adjective"):
        # («дед раньше жил в Омске», «Оля лучше поёт», «Дима бегает быстрее»)
        return ConceptLexeme(token.surface.casefold(), token.surface.casefold(), "adverb")
    return None


def _named_by_quality(properties, tokens, doing, dependencies) -> bool:
    """«Аня учит английский»: a quality with no thing after it, where the doing wants one, names
    the thing by itself."""
    from debilgi.config import own_word_enabled
    from debilgi.language.soundness import _takes

    if not own_word_enabled() or len(properties) != 1 or doing is None or any(
            d.role == "direct_object" for d in dependencies):
        return False
    word = properties[0]
    after = [t for t in tokens if t.index > word.index and t.surface.isalpha()]
    return word.part_of_speech == "adjective" and not after and word.index > doing.index and (
        _takes(doing) is True) and any(
        r.part_of_speech == "adjective" and r.case == "accusative" and (
            r.features().get("animacy") != "animate")
        for r in DEFAULT_MORPHOLOGY.parse_word(word.surface))


def _counted(token, tokens, dependencies) -> list | None:
    """(``DEBILGI_THOUGHT_FRAGMENTS``) «Я знаю 4 языка»: a number written before a word that
    fills a role tells how many of it; it goes with that word as its count, and the word keeps
    the form it was said in («языка»), so it can be said back the same way."""
    from debilgi.config import thought_fragments_enabled

    if not thought_fragments_enabled() or token.part_of_speech != "number":
        return None
    after = next((t for t in tokens if t.index > token.index and t.surface[:1].isalnum()), None)
    if after is None:
        return None
    for i, dep in enumerate(dependencies):
        head = dep.argument.head
        if head.surface == after.surface and head.lemma == after.lemma and not any(
                m.part_of_speech == "number" for m in dep.argument.modifiers):
            count = ConceptLexeme(token.surface, token.surface, "number")
            of = dict(head.features)
            said = head.surface.casefold()
            if token.surface.isdigit() and dep.argument.preposition is None and dep.role != (
                    "indirect_object") and all(
                    r.case in {"prepositional", "dative", "instrumental"} for r in
                    DEFAULT_MORPHOLOGY.parse_word(said) if r.part_of_speech == "noun"):
                # («200 тенге»: no form a number asks for, so a word that keeps the one it has)
                head = replace(head, lemma=said)
                of = {"case": "accusative", "indeclinable": "true"}
            kept = replace(head, features=tuple(sorted({**of, "count": token.surface}.items())))
            out = list(dependencies)
            out[i] = replace(dep, argument=replace(
                dep.argument, head=kept, modifiers=(count, *dep.argument.modifiers)))
            return out
    return None


def _so_many_of_those(token, tokens, doing: ConceptLexeme, dependencies) -> bool:
    """«Оля нашла ещё 2»: a number said with nothing after it, to a doing that is done to
    something: so many of what was spoken of."""
    from debilgi.config import thought_fragments_enabled

    after = next((t for t in tokens if t.index > token.index and t.surface[:1].isalnum()), None)
    before = tokens[token.index - 1] if token.index else None
    if any(t.surface.strip(".,!?…:;) \"»") for t in tokens if t.index > token.index):
        return False  # («составляет 20 %»: a mark of what they are, and not of what was spoken of)
    return thought_fragments_enabled() and token.part_of_speech == "number" and after is None and (
        before is not None and before.part_of_speech not in {"preposition", "number"}
        and (token.surface.isdigit() or token.surface.isalpha())  # («15.03.2026» counts nothing)
        and dict(doing.features).get("transitivity") == "transitive"
        and not any(d.role in {"direct_object", "indirect_object", "action_complement"}
                    for d in dependencies))


def _counted_subject(tokens, held) -> list:
    """The one noun right after a number (``DEBILGI_THOUGHT_FRAGMENTS``), as the subject."""
    from debilgi.config import thought_fragments_enabled

    if not thought_fragments_enabled():
        return []
    found = [t for t in tokens if t.part_of_speech == "noun" and t.index not in held
             and t.index > 0 and tokens[t.index - 1].part_of_speech == "number"]
    return found if len(found) == 1 else []


def _counted_doer(tokens, held, doing) -> list:
    """«3 яблока весят 900 граммов», «6 яблок съели 3 мальчика»: of two counted things with the
    doing between them, the one alive does it, and of two alike the one said first."""
    from debilgi.config import thought_numbers_enabled

    if doing is None or not thought_numbers_enabled():
        return []
    found = [t for t in tokens if t.part_of_speech == "noun" and t.index not in held
             and t.index > 0 and tokens[t.index - 1].part_of_speech == "number"]
    if len(found) != 2 or not found[0].index < doing.index < found[1].index:
        return []
    # («тенге» in no form a number asks for is no «тенг»)
    alive = [t for t in found if (of := dict(t.grammatical_features)).get("animacy") == "animate"
             and of.get("case") in {"nominative", "genitive"}]
    return alive if len(alive) == 1 else found[:1]


def _one_named(argument: ConceptArgument) -> bool:
    """An argument that names one person or thing: a name, or a noun with its possessor («брат
    Оли»). «Петя — врач» says what Петя is, not who «врач» is: it is no identity."""
    head = argument.head
    return head.part_of_speech in {"noun", "proper_noun"} and (
        bool(argument.postmodifiers) or bool(head.entity_kind) or called(head)
        or _owned_by_speaker(argument))


_SPEAKER_OWNERS = frozenset({"мой", "твой", "наш", "ваш"})


def _owned_by_speaker(argument: ConceptArgument) -> bool:
    """(``DEBILGI_THOUGHT_FRAGMENTS``) «мой брат»: one person too, the one of whoever speaks. A
    record of it is only ever read against the same speaker's words, so «твой брат» in it and in
    their question is the same one."""
    from debilgi.config import thought_fragments_enabled

    return thought_fragments_enabled() and any(
        m.lemma in _SPEAKER_OWNERS for m in argument.modifiers)


# (Я8) The interface between words and the agent's own concepts. Thinking asks it about what
# only words know (are two verbs one verb in two aspects, are they of one root, which concept is
# the language's «быть»), never the words themselves. Unset: the concepts are named by the
# Russian lemmas, and the answers come from Russian morphology, as before.
_BINDING = None
# the few inner primitives a language names with a word of its own, and the Russian word for each
_PRIMITIVES = {"being": frozenset({"быть"})}


def install_binding(binding):
    """Put a binding of words to concepts between thinking and language; returns the one that
    was there. A binding answers ``same_family(a, b)``, ``kindred(a, b)`` and
    ``means(concept, primitive)`` of its own concepts."""
    global _BINDING
    before, _BINDING = _BINDING, binding
    return before


def same_family(a: str, b: str) -> bool:
    """One concept of doing, said with two verbs («уснуть» / «засыпать»)."""
    if a == b:
        return True
    if _BINDING is not None:
        return _BINDING.same_family(a, b)
    from debilgi.language.lexical_matching import verb_family

    return verb_family(a, b)


def kindred(a: str, b: str) -> bool:
    """Two concepts whose words share a root: only a guess at kinship («высыпаться» / «спать»)."""
    if _BINDING is not None:
        return _BINDING.kindred(a, b)
    from debilgi.language.lexical_matching import root_family

    return root_family(a, b)


def means(concept: str, primitive: str) -> bool:
    """The concept is the language's word for an inner primitive («быть»: ``being``)."""
    if _BINDING is not None:
        return _BINDING.means(concept, primitive)
    return concept in _PRIMITIVES[primitive]


def _concepts() -> bool:
    from debilgi.config import thought_concepts_enabled

    return thought_concepts_enabled()


# the names people here gave to someone, though a dictionary holds them for things («Жучка»)
NAMES_HERE: ContextVar[frozenset] = ContextVar("names_here", default=frozenset())


def names_told(records: Iterable[MeaningRecord],
               lines: Iterable[tuple[str, str]]) -> frozenset[str]:
    """«Жучка собака.», «Мурка кошка.»: told in so many words to be someone, and said by people
    far less often than what it is («сосед», «мама» are said as often as «врач»): a name. Not
    where anyone wrote it small in the middle of a line, as one writes of things."""
    from debilgi.language.heard_forms import heard

    book, told = heard(), {}
    said = {at: re.findall(r"[^\W\d_]+", text) for at, text in lines}
    small = {w for words in said.values() for w in words if w.islower()}
    for record in records:
        words = said.get(record.source_event_id, ())
        if len(words) != 2 or not words[0].istitle() or not words[1].islower() or len(
                record.conclusions) != 1 or book is None:
            continue
        places = {d.role: d.argument for d in record.conclusions[0].dependencies}
        one, what = places.get("subject"), places.get("predicate_complement")
        # («Карась рыба» may be taken so too: till it is written small)
        if (one is None or what is None or one.head.part_of_speech != "noun"
                or what.head.part_of_speech != "noun"
                or dict(what.head.features).get("animacy") != "animate"):
            continue
        if 10 * book.said.get(one.head.lemma, 0) < book.said.get(what.head.lemma, 0):
            told[one.head.lemma] = words[0].casefold()
    return frozenset(lemma for lemma, word in told.items() if not {lemma, word} & small)


def named(lemma: str) -> bool:
    """The word, as its own lemma, is a name of a person or a place («Света», not «свет»)."""
    return lemma in NAMES_HERE.get() or any(
        r.is_known and r.lemma == lemma and {"Name", "Surn", "Patr", "Geox"} & set(r.grammemes)
        for r in DEFAULT_MORPHOLOGY.parse_word(lemma))


def called(word: ConceptLexeme) -> bool:
    """The word is a name here: it can be one, and it was not written as a thing («радий»)."""
    return ("written", "small") not in word.features and (
        ("written", "name") in word.features or named(word.lemma))


_COMPARED = ("degree", "comparative")


_ONLY = frozenset({"только", "этот"})  # (they point at a thing, and make it no other one)


def _same_thing(a: ConceptArgument, b: ConceptArgument) -> bool:
    # («только Витя» is Vitya; «умный?» asks of «очень умный» too, not the other way round)
    far = any(m.part_of_speech == "adverb" for m in a.modifiers)
    if (_COMPARED in a.head.features) != (_COMPARED in b.head.features):
        return False  # who is older than someone is not yet old
    return (a.head.lemma, a.preposition, tuple(
        m.lemma for m in a.modifiers if m.lemma not in _ONLY), tuple(m.lemma for m in a.postmodifiers)) == (
        b.head.lemma, b.preposition, tuple(m.lemma for m in b.modifiers if m.lemma not in _ONLY and (
            far or m.part_of_speech != "adverb")),
        tuple(m.lemma for m in b.postmodifiers))


MARK = "mark"


def _same_marked(asked: ConceptArgument, held: ConceptArgument) -> bool:
    """(``DEBILGI_THOUGHT_PARTS``) «Кто подписал договор?» asks of «договор № 42-П» too, «договор
    № 43-П» does not; «Омега» is the «ТОО «Омега»» by the name it carries."""
    marks = [m for m in held.postmodifiers if m.part_of_speech == MARK]
    if not marks:
        return _same_counted(asked, held)
    plain = replace(held, postmodifiers=tuple(
        m for m in held.postmodifiers if m.part_of_speech != MARK))
    asked_marks = {m.lemma for m in asked.postmodifiers if m.part_of_speech == MARK}
    bare = replace(asked, postmodifiers=tuple(
        m for m in asked.postmodifiers if m.part_of_speech != MARK))
    if _same_thing(bare, plain):
        return asked_marks <= {m.lemma for m in marks}
    return not bare.modifiers and not bare.postmodifiers and bare.preposition == (
        held.preposition) and any(m.lemma.strip("«»\"“”") == bare.head.lemma for m in marks)


def _told_more(asked: SemanticDependency, held: ConceptArgument) -> bool:
    """(``DEBILGI_THOUGHT_PARTS``) «Кто купил машину?» asks of «красную машину» and «машину брата»
    too: the answer then says which it was."""
    from debilgi.config import thought_parts_enabled

    thing = asked.argument
    return thought_parts_enabled() and asked.role in {
        "direct_object", "indirect_object", "instrumental"} and (
        not thing.modifiers and not thing.postmodifiers and thing.head.part_of_speech == "noun"
        and (thing.head.lemma, thing.preposition) == (held.head.lemma, held.preposition)
        and bool(held.modifiers or held.postmodifiers))


def _same_counted(asked: ConceptArgument, held: ConceptArgument) -> bool:
    """«Кто купил билеты?» asks of «2 билета» too, and «кто купил цемент?» of «40 тонн цемента»:
    the answer says how much."""
    if "count" not in dict(held.head.features) or asked.preposition != held.preposition or any(
            m.part_of_speech == "number" for m in asked.modifiers):
        return False
    uncounted = replace(held, modifiers=tuple(
        m for m in held.modifiers if m.part_of_speech != "number"))
    return _same_thing(asked, uncounted) or not (asked.modifiers or asked.postmodifiers) and any(
        m.lemma == asked.head.lemma for m in held.postmodifiers)


def _identities(facts) -> tuple[tuple[ConceptArgument, ConceptArgument], ...]:
    """(x, y) for each «x — y» of the records where both name one thing, in both directions."""
    found = []
    for fact in facts:
        if (fact.predicate_class != "copular" or fact.clause_kind == "question" or fact.negated
                or (fact.predicate.lemma != "быть" and not _concepts())):
            continue  # (Я8) the reading's mark of identity, not the Russian copula, says it
        roles = {d.role: d.argument for d in fact.dependencies}
        if set(roles) != {"subject", "predicate_complement"}:
            continue
        x, y = roles["subject"], roles["predicate_complement"]
        if _one_named(x) and _one_named(y):
            found += [(x, y), (y, x)]
    return tuple(found)


def _answered_by(question: ClauseThought, fact: ClauseThought) -> ClauseThought | None:
    """The question made a statement by a record that answers it, or ``None``: same verb and
    kind, every place the question names held by the same thing, and the asked place filled."""
    if (fact.clause_kind == "question" or fact.predicate.lemma != question.predicate.lemma
            or fact.predicate_class != question.predicate_class
            or dict(fact.predicate.features).get("tense", "present")
            != dict(question.predicate.features).get("tense", "present")):
        return None
    from debilgi.language import whose
    from debilgi.language.what_kind import fits

    if not fits(question, fact) or not whose.fits(question, fact):
        return None  # («Какого цвета Мурка?»: not that she is kind)
    held = _held(question, fact)
    question = _asked_of(question, held)
    for dep in question.dependencies:
        if dep.role == question.focus_role:
            continue
        if dep.role not in held or not _same_thing(dep.argument, held[dep.role]) and not (
                _same_marked(dep.argument, held[dep.role])) and not (
                not question.negated and _told_more(dep, held[dep.role])):
            return None
    from debilgi.config import thought_parts_enabled

    how_many = question.focus_role in {"subject", "direct_object"} and any(
        m.lemma == "сколько" for d in question.dependencies if d.role == question.focus_role
        for m in d.argument.modifiers)
    if question.focus_role is not None and (question.focus_role not in held or not (
            how_many and fact.predicate.surface == "нет") and (  # «нет братьев»: that is how many
            fact.negated != question.negated if thought_parts_enabled() else fact.negated)):
        return None  # («кто не купил» is not answered by who did)
    if question.focus_role == "subject" and unnamed_doer(held["subject"]):
        return None  # «Матч отменили» does not say who
    if how_many:
        asked = next(d.argument for d in question.dependencies if d.role == question.focus_role)
        told = held[question.focus_role]
        if asked.head.lemma != told.head.lemma or not fact.negated and not any(
                m.part_of_speech == "number" for m in told.modifiers):
            return None  # («Сколько собак у Дани?» is not answered by his three cats)
    if question.focus_role == "topic" and not _same_tie(
            next(d.argument for d in question.dependencies if d.role == "topic"), held["topic"]):
        return None
    if question.focus_role is not None and not _same_case(
            next(d.argument for d in question.dependencies if d.role == question.focus_role),
            held[question.focus_role]):
        return None
    if question.focus_role == "manner" and thought_parts_enabled():
        from debilgi.language.time_spans import tells_time

        asks = next(d.argument.head.lemma for d in question.dependencies if d.role == "manner")
        if asks in {"когда", "как"} and tells_time(held["manner"].head.surface) != (
                asks == "когда"):
            return None  # («Когда Оля бегает?» is not answered by «быстро»)
    return _filled(question, fact)


def _amounts_to(argument: ConceptArgument) -> bool:
    """A bare number, or a thing with its number («5000 тенге», «2 билета»)."""
    return any(w.surface[:1].isdigit() for w in (argument.head, *argument.modifiers)) or (
        "count" in dict(argument.head.features))


def _asks_the_number(question: ClauseThought, held: dict) -> ClauseThought:
    """«Нине 50 лет?», «У Дани два кота?» are answered by the number that is so."""
    from debilgi.language.being import numbered

    asked = next((d.argument for d in question.dependencies if d.role == "subject"), None)
    if question.focus_role is not None or question.predicate.lemma != "быть" or (
            question.negated or asked is None or not numbered(asked)
            or "subject" not in held or not numbered(held["subject"])):
        return question
    how_many = replace(asked, modifiers=(ConceptLexeme("сколько", "сколько", "number"),),
                       head=replace(asked.head, features=tuple(
                           f for f in asked.head.features if f[0] != "count")))
    return replace(question, focus_role="subject", dependencies=tuple(
        replace(d, argument=how_many) if d.role == "subject" else d
        for d in question.dependencies))


def _asks_bare_amount(question: ClauseThought) -> bool:
    return question.focus_role in {None, "manner"} and any(
        d.role == "manner" and d.argument.head.lemma == "сколько"
        for d in question.dependencies)


def _asks_how_many(question: ClauseThought, held: dict) -> ClauseThought:
    """«Сколько заплатил», «сколько стоит» ask for the amount a record holds, wherever it is."""
    if not _asks_bare_amount(question):
        return question
    price = any(d.argument.head.lemma == "сколько" and d.argument.preposition == "за"
                for d in question.dependencies)  # («За сколько купил?» — «за 5000 тенге»)
    where = next((r for r in ("direct_object", "unread", "predicate_complement")
                  if r in held and (re.match(r"за \d", held[r].head.surface) if price
                                    else _amounts_to(held[r]))), None)
    from debilgi.config import event_hole_enabled
    if event_hole_enabled() and not price:
        from debilgi.language.event_hole import exact_amount
        extra = [r for r, arg in held.items() if exact_amount(arg) is not None and r != where]
        # Only extend on an exact previously unconsidered measured field;
        # preserve the ordinary quantity role if no such field is present.
        if extra:
            where = extra[0] if where is None and len(extra) == 1 else None
    return question if where is None else replace(
        question, focus_role=where, dependencies=tuple(
            replace(d, role=where) if d.argument.head.lemma == "сколько" else d
            for d in question.dependencies))


_BECAUSE = frozenset({"из-за", "благодаря", "вследствие"})


def _asked_of(question: ClauseThought, held: dict) -> ClauseThought:
    """The question with its asked place where this record holds what it asks for."""
    from debilgi.config import event_hole_enabled
    if event_hole_enabled():
        if TIME in held:
            question = _asks_when(question, held[TIME])
            if _asks_bare_amount(question):
                from debilgi.language.event_hole import exact_amount
                if any(exact_amount(arg) is not None for arg in held.values()):
                    question = _asks_how_many(question, held)
        else:
            question = _asks_how_many(question, held)
    else:
        question = _asks_when(question, held[TIME]) if TIME in held else (
            _asks_how_many(question, held))
    question = _asks_the_number(question, held)
    place = None
    if question.focus_role == "cause" and "direct_object" in held and any(
            d.role == "cause" and ("written", "чего") in d.argument.head.features
            for d in question.dependencies) and "genitive" in _cases_of(held["direct_object"]):
        place = "direct_object"  # («Чего достиг Дима?» — «успеха»)
    elif question.focus_role == "cause" and "cause" not in held:
        # («Рейс отменили из-за тумана»: what stands with «из-за» is the cause)
        place = next((r for r, a in held.items() if a.preposition in _BECAUSE), None)
    elif question.focus_role in {None, "manner"} and "direct_object" in held and any(
            d.role == "manner" and d.argument.head.lemma == "чего"
            for d in question.dependencies) and "genitive" in _cases_of(held["direct_object"]):
        place = "direct_object"  # («Чего боится Зина?» — «грозы»)
    elif question.focus_role == "manner" and "manner" not in held and any(
            d.role == "manner" and d.argument.head.lemma == "когда"
            for d in question.dependencies):
        place = next((r for r, a in held.items() if _is_when(a)), None)
    if place is None:
        return question
    asks = question.focus_role or "manner"
    return replace(question, focus_role=place, dependencies=tuple(
        replace(d, role=place) if d.role == asks else d for d in question.dependencies))


def _asks_when(question: ClauseThought, told: ConceptArgument) -> ClauseThought:
    """«Когда» asks for the time where a record tells one apart (``time_spans``), and of the
    kind the question names («в каком году» is not answered by «во вторник»)."""
    if any(d.argument.head.lemma == "когда" != d.argument.head.surface.casefold()
           and not of_the_kind(d.argument.head.surface, told.head.surface)
           for d in question.dependencies):
        return question
    return replace(question, focus_role=TIME, dependencies=tuple(
        replace(d, role=TIME) if d.role == question.focus_role else d
        for d in question.dependencies)) if question.focus_role == "manner" and any(
        d.role == "manner" and d.argument.head.lemma == "когда"
        for d in question.dependencies) else question


def _same_tie(asked: ConceptArgument, found: ConceptArgument) -> bool:
    """«У кого письмо?» is not answered by «Письмо от Ани»; «О чём книга?» is by «Книга про
    космос»."""
    from debilgi.language.being import _TIES

    of, told = (("о" if a.preposition in {"об", "про"} else a.preposition) for a in (asked, found))
    return of == told or not ({of, told} & _TIES.keys())


def _same_case(asked: ConceptArgument, found: ConceptArgument) -> bool:
    """(``DEBILGI_THOUGHT_READING``) The asked place is filled only by a thing in the case it
    is asked in: «кем работает?» by «пилотом», never «что работает?». A place with a
    preposition, or a case not read, is not judged."""
    from debilgi.config import thought_reading_enabled

    if not thought_reading_enabled() or asked.preposition or found.preposition:
        return True
    if not (asked.grammatical_case and found.grammatical_case):
        return True
    if "count" in dict(found.head.features):
        return True  # «2 билета»: the form is the one its number asks for
    return bool(_cases_of(asked) & _cases_of(found))


def _cases_of(argument: ConceptArgument) -> frozenset:
    """Every case its word form may be in («кого»: genitive or accusative)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    form = argument.head.surface
    if form == argument.head.lemma and argument.grammatical_case:
        # a question word is kept by its lemma: its form in that case shows its homonyms
        form = DEFAULT_MORPHOLOGY.inflect(form, case=argument.grammatical_case) or form
    return frozenset({argument.grammatical_case} | {
        r.case for r in DEFAULT_MORPHOLOGY.parse_word(form) if r.case})


def _held(question: ClauseThought, fact: ClauseThought) -> dict[str, ConceptArgument]:
    """What a record holds in each place; where it holds two («от стола к окну»), the one that
    stands with the preposition the question asks with («от чего?»)."""
    held = {d.role: d.argument for d in fact.dependencies}
    asked = {(d.role, d.argument.preposition) for d in question.dependencies}
    return held | {d.role: d.argument for d in fact.dependencies
                   if (d.role, d.argument.preposition) in asked}


def _filled(question: ClauseThought, fact: ClauseThought) -> ClauseThought:
    """The question as a statement, its asked place taken from the record (yes or no: the
    record's polarity)."""
    # (parts) what the record says word for word is said with it: the mark a thing carries, how
    # far it goes («менее горячее» is not «горячее»), and the piece no one understood
    held = _held(question, fact)
    if question.focus_role == "subject" and fact.negated and not question.negated:
        return replace(fact, evidence=())  # («сколько братьев?» — «нет братьев»)
    question = _asked_of(question, held)
    told = tuple(
        replace(d, argument=held[d.role]) if d.role != question.focus_role and d.role in held and (
            not question.negated and _told_more(d, held[d.role])
            or "count" in dict(held[d.role].head.features) or any(
                m.part_of_speech == MARK for m in held[d.role].postmodifiers) or any(
                m.part_of_speech == "adverb" for m in held[d.role].modifiers))
        else d for d in question.dependencies) + tuple(
        d for d in fact.dependencies if d.role in {"unread", TIME} and d.role not in {
            question.focus_role, *(q.role for q in question.dependencies)})
    if "subject" in held and (
            question.focus_role == "subject" or "count" in dict(held["subject"].head.features)):
        question = replace(question, predicate=fact.predicate)  # «кто спит?»: two cats «спят»
    if question.focus_role is None:
        return replace(question, clause_kind="statement", negated=fact.negated,
                       dependencies=told)
    from debilgi.config import own_word_enabled

    if _says_what_it_is(question, fact):
        # «Что такое физика?» asks for all that was said it is: «наука о природе»
        told += tuple(d for d in fact.dependencies if d.role not in {t.role for t in told})
        if own_word_enabled() and held["subject"].head.part_of_speech == "noun" and any(
                d.argument.head.lemma == "что" for d in question.dependencies):
            question = replace(question, evidence=(*question.evidence, NAMES_IT))
    from debilgi.config import thought_scales_enabled

    if thought_scales_enabled() and _COMPARED in held[question.focus_role].head.features and all(
            d.role != "comparison" for d in told):
        # («Кто такой Дима?» — «Дима старше Коли», not «Дима старше»)
        told += tuple(d for d in fact.dependencies if d.role == "comparison")
    return replace(question, clause_kind="statement", focus_role=None, dependencies=tuple(
        replace(d, argument=held[d.role]) if d.role == question.focus_role else d
        for d in told))


def _says_what_it_is(question: ClauseThought, told: ClauseThought) -> bool:
    """The question asks «что (кто) такое X?» and what was told names the thing it is, and not a
    property of it («наука», not «связана с математикой»)."""
    from debilgi.config import thought_being_enabled

    if (not thought_being_enabled() or question.focus_role != "predicate_complement"
            or question.predicate_class != "copular" or told.negated):
        return False
    asked = {d.role: d.argument for d in question.dependencies}
    said = next((d.argument for d in told.dependencies if d.role == "predicate_complement"), None)
    return (set(asked) == {"subject", "predicate_complement"} and said is not None
            and asked["predicate_complement"].head.lemma in {"что", "кто"}
            and said.head.part_of_speech == "noun" and not said.preposition)


def _had_one(thought: ClauseThought) -> ClauseThought:
    """(inference) «У Оли есть брат Петя»: the one had, named beside what he is to the one who
    has him, is that one's own: the thought «Петя — брат Оли». Any other thought stays."""
    if (not means(thought.predicate.lemma, "being") or thought.predicate_class != "lexical"
            or thought.negated or thought.clause_kind != "statement"):
        return thought
    roles = {d.role: d.argument for d in thought.dependencies}
    if set(roles) != {"subject", "direct_object", "topic"}:
        return thought
    what, who, owner = roles["subject"], roles["direct_object"], roles["topic"]
    if (owner.preposition != "у" or what.postmodifiers or who.postmodifiers or what.modifiers
            or not called(who.head) or called(what.head)
            or not _one_named(replace(owner, preposition=None))):
        return thought
    return replace(
        thought, predicate=ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
        predicate_class="copular", dependencies=(
            SemanticDependency("subject", replace(who, grammatical_case="nominative")),
            SemanticDependency("predicate_complement", replace(
                what, grammatical_case="nominative",
                postmodifiers=_as_possessor(replace(owner, preposition=None))))))


def _chain(argument: ConceptArgument) -> tuple[str, ...]:
    """The lemmas of a thing and of whose it is, in order («брат подруги Иры»: брат, подруга,
    ира)."""
    return (argument.head.lemma, *(m.lemma for m in argument.postmodifiers))


def _as_possessor(argument: ConceptArgument) -> tuple[ConceptLexeme, ...]:
    """A thing as the possessor of another («Оля» in «брат Оли»): its words in the genitive."""
    head = argument.head
    many = {"number": "plural"} if dict(head.features).get("number") == "plural" else {}
    surface = DEFAULT_MORPHOLOGY.inflect(head.lemma, case="genitive", **many) or head.surface
    features = {**dict(head.features), "case": "genitive"}
    return (replace(head, surface=surface, features=tuple(features.items())),
            *argument.postmodifiers)


def _put_in(argument: ConceptArgument, old: ConceptArgument,
            new: ConceptArgument) -> ConceptArgument:
    """The argument with old put as new: the whole of it, or the possessor it ends in («брат
    подруги Иры» with «подруга Иры» as «Оля»: «брат Оли»)."""
    if _same_thing(argument, old):
        return replace(new, preposition=argument.preposition,
                       grammatical_case=argument.grammatical_case)
    if old.modifiers or new.modifiers or old.preposition:
        return argument
    chain, held = _chain(old), argument.postmodifiers
    for start in range(len(held)):
        if tuple(m.lemma for m in held[start:]) == chain:
            return replace(argument, postmodifiers=(*held[:start], *_as_possessor(new)))
    return argument


def _put(thought: ClauseThought, old: ConceptArgument, new: ConceptArgument) -> ClauseThought:
    """The thought with one thing put in another's place, in that place's case."""
    return replace(thought, dependencies=tuple(
        replace(d, argument=_put_in(d.argument, old, new)) if d.role != thought.focus_role
        else d for d in thought.dependencies))


def _of_one_root(a: str, b: str) -> bool:
    """«Закрыто?» and «открыто», «добрый?» and «недобрый»: words that only open otherwise are of
    one thing, so what is the one is not the other."""
    a, b = (w[:-2] if w.endswith(("ый", "ий", "ой")) else w for w in (a, b))
    shared = len(commonprefix((a[::-1], b[::-1])))
    return shared >= 3 and shared >= 0.6 * max(len(a), len(b))


def _corrected_by(question: ClauseThought, fact: ClauseThought,
                  asked: ClauseThought) -> ClauseThought | None:
    """A yes/no question set right by a record about the same one that holds something else in
    one place («Живёт ли Петя в Москве?» ← «Петя живёт в Казани»): the asked question
    (``asked``) with that place as the record has it, or ``None``."""
    if (question.focus_role is not None or fact.clause_kind == "question" or fact.negated
            or fact.predicate.lemma != question.predicate.lemma
            or fact.predicate_class != question.predicate_class
            or dict(fact.predicate.features).get("tense", "present")
            != dict(question.predicate.features).get("tense", "present")):
        return None
    from debilgi.config import thought_parts_enabled

    held = {d.role: d.argument for d in fact.dependencies}
    if not {d.role for d in question.dependencies} <= set(held):
        return None  # what else the record holds (when: «теперь») does not matter here
    other = [d.role for d in question.dependencies
             if not _same_thing(d.argument, held[d.role])]
    if len(other) != 1 or other[0] == "subject":
        return None
    role = other[0]
    if thought_parts_enabled() and role == "predicate_complement" and "adjective" in {
            next(d.argument for d in question.dependencies
                             if d.role == role).head.part_of_speech,
            held[role].head.part_of_speech} and not _of_one_root(next(
                d.argument for d in question.dependencies if d.role == role).head.lemma,
                held[role].head.lemma):
        return None  # that Oleg is a doctor, or tall, says nothing of whether he is clever
    if _COMPARED in held[role].head.features and role == "predicate_complement" or (
            role == "comparison"):
        return None  # that he is older than someone says nothing of «старый?», nor of others
    # («на работе?» ← «дома», «под столом»: where it is keeps its own form)
    own = bool(held[role].preposition) or held[role].head.part_of_speech != "noun"
    return replace(asked, clause_kind="statement", negated=False, dependencies=tuple(
        replace(d, argument=held[role] if own else replace(held[role],
                preposition=d.argument.preposition)) if d.role == role else d
        for d in asked.dependencies))


# Rules learned from what people said (``DEBILGI_THOUGHT_RULES``). No rule is written here:
# a rule is the shape of records someone's words showed to hold together.
_VARIABLE = "semantic_variable"
_NOUNS = frozenset({"noun", "proper_noun"})


@dataclass(frozen=True, slots=True)
class LearnedRule:
    """What holds (``conclusion``) when some records hold (``premises``), their names taken out
    («@1 — брат @2», «@2 — дочь @3» → «@1 — сын @3»). ``confirmed``: people confirmed it, one
    person one vote; until then it only guesses. ``genders``: for each name taken out, the
    genders of the names it was seen with; on a name of another gender it only guesses.
    ``support``: how many times people said it."""

    premises: tuple[ClauseThought, ...]
    conclusion: ClauseThought
    confirmed: bool = False
    genders: tuple[tuple[str, frozenset], ...] = ()
    support: int = 0

    @property
    def key(self) -> tuple:
        return rule_key(self.premises, self.conclusion)


def rule_key(premises: tuple[ClauseThought, ...], conclusion: ClauseThought) -> tuple:
    """One rule however its records were ordered or worded."""
    return (tuple(sorted((_proof_key(p) for p in premises), key=repr)),
            _proof_key(conclusion))


def _name(lexeme: ConceptLexeme) -> bool:
    if lexeme.entity_kind == "name" and _concepts():
        # (Я8) a concept the binding of words marked as a name: no dictionary of Russian names
        # is asked in thinking
        return lexeme.part_of_speech in _NOUNS
    return (lexeme.entity_kind != _VARIABLE and lexeme.part_of_speech in _NOUNS
            and called(lexeme))


def _names_of(thought: ClauseThought) -> list[ConceptLexeme]:
    """The names of a thought, role by role, each thing before whose it is."""
    return [lexeme for d in sorted(thought.dependencies, key=lambda d: d.role)
            for lexeme in (d.argument.head, *d.argument.postmodifiers) if _name(lexeme)]


def _named_as(thought: ClauseThought, table: dict[str, str]) -> ClauseThought:
    """The thought with each name in ``table`` taken out for its mark («Петя» → «@1»)."""
    def lexeme(item: ConceptLexeme) -> ConceptLexeme:
        mark = table.get(item.lemma) if _name(item) else None
        if mark is None:
            return item
        features = dict(item.features)
        kept = tuple((k, features[k]) for k in ("case", "number") if k in features)
        return ConceptLexeme(mark, mark, item.part_of_speech, kept, _VARIABLE)

    return replace(thought, evidence=(), source_event_id=None, dependencies=tuple(replace(
        d, argument=replace(d.argument, head=lexeme(d.argument.head), postmodifiers=tuple(
            lexeme(m) for m in d.argument.postmodifiers))) for d in thought.dependencies))


def _generalized(premises: tuple[ClauseThought, ...], conclusion: ClauseThought):
    """The records and what they gave with their names taken out, the marks numbered the same
    way whatever the names were: (rule, the names in the order of their marks)."""
    def masked(thought):
        return repr(proposition_key(_named_as(thought, {n.lemma: "@" for n in _names_of(
            thought)})))

    ordered = tuple(sorted(premises, key=masked))
    table: dict[str, str] = {}
    names: list[ConceptLexeme] = []
    for thought in (conclusion, *ordered):
        for lexeme in _names_of(thought):
            if lexeme.lemma not in table:
                table[lexeme.lemma] = f"@{len(table) + 1}"
                names.append(lexeme)
    rule = LearnedRule(tuple(_named_as(p, table) for p in ordered), _named_as(conclusion, table))
    return rule, tuple(names)


def induce_rules(
    fact: ClauseThought, records: tuple[ClauseThought, ...],
) -> tuple[tuple[LearnedRule, tuple[ConceptLexeme, ...]], ...]:
    """The rules someone's words show, if any (``DEBILGI_THOUGHT_RULES``): ``fact`` is what they
    said, ``records`` what was held before. When the fewest records (one or two) that hold all
    its names and share a name with each other held it only in parts, their shape with the names
    taken out is a rule the words agree with; with «не» the words go against it (the caller
    votes so). Nothing is learned from what the records already say or answer. Each: (rule,
    the names it was seen with, in the order of its marks)."""
    if fact.clause_kind == "question" or fact.predicate_class == "dialogue_act" or _guessed(fact):
        return ()  # a guess says nothing is so: it votes for no rule
    positive = replace(fact, negated=False)
    names = {n.lemma for n in _names_of(positive)}
    if not names:
        return ()
    pool = list({proposition_key(r): r for r in records
                 if r.clause_kind != "question" and not r.negated and _names_of(r)}.values())
    keys = {proposition_key(r) for r in records}
    if proposition_key(positive) in keys or proposition_key(fact) in keys:
        return ()
    asked = replace(positive, clause_kind="question", focus_role=None)
    if any(kind == "answer" and "correction" not in thought.evidence
           for kind, thought in moves_on_records(asked, tuple(records))):
        return ()  # the records give it already: nothing new to learn

    def lemmas(thought):
        return {n.lemma for n in _names_of(thought)}

    near = [r for r in pool if lemmas(r) & names]
    found = [(r,) for r in near if lemmas(r) >= names]
    if not found:
        pairs = {}
        for first in near:
            for second in pool:
                # two records hang together on a name they share («брат Оли», «Оля — дочь»)
                if (second is not first and lemmas(second) & lemmas(first)
                        and (lemmas(first) | lemmas(second)) >= names):
                    pairs.setdefault(frozenset((id(first), id(second))), (first, second))
        found = list(pairs.values())
    return tuple(_generalized(premises, positive) for premises in found[:16])


def _bound_word(want: ConceptLexeme, have: ConceptLexeme, *, repeated=False) -> bool:
    """A stated instance cannot be proved merely by sharing a lexical name."""
    if want.participant_ref is not None or repeated and have.participant_ref is not None:
        return want.participant_ref == have.participant_ref
    return want.lemma == have.lemma


def _bind_argument(pattern: ConceptArgument, actual: ConceptArgument,
                   bound: dict, alike=None) -> dict | None:
    if (pattern.preposition != actual.preposition
            or len(pattern.modifiers) != len(actual.modifiers)
            or not all(_bound_word(want, have) for want, have in zip(
                pattern.modifiers, actual.modifiers, strict=True))
            or len(pattern.postmodifiers) != len(actual.postmodifiers)):
        return None
    for want, have in zip((pattern.head, *pattern.postmodifiers),
                          (actual.head, *actual.postmodifiers), strict=True):
        if want.entity_kind != _VARIABLE:
            if _bound_word(want, have):
                continue
            if want.participant_ref is not None:
                return None  # an exact ref is not a lexical analogy
            # (rules) a word of the rule met by a word people use alike («хирургом» for
            # «врачом»): the rule may hold for it, only as a guess, and the word goes along
            if (alike is None or want.part_of_speech != have.part_of_speech
                    or want.part_of_speech not in _NOUNS or _name(have)
                    or not alike(want.lemma, have.lemma)
                    or bound.get(("alike", want.lemma), have).lemma != have.lemma):
                return None
            bound = {**bound, ("alike", want.lemma): have}
            continue
        if not _name(have):
            return None
        if want.lemma in bound and not _bound_word(bound[want.lemma], have, repeated=True):
            return None
        bound = {**bound, want.lemma: have}
    return bound


def _bind(pattern: ClauseThought, actual: ClauseThought, bound: dict,
          alike=None) -> dict | None:
    """The names of ``actual`` in the marks of ``pattern``, or ``None`` if it is not of its
    shape."""
    if (actual.clause_kind == "question" or pattern.predicate.lemma != actual.predicate.lemma
            or pattern.predicate_class != actual.predicate_class
            or pattern.negated != actual.negated
            or dict(pattern.predicate.features).get("tense", "present")
            != dict(actual.predicate.features).get("tense", "present")):
        return None
    held = {d.role: d.argument for d in actual.dependencies}
    if {d.role for d in pattern.dependencies} != set(held):
        return None
    for dep in pattern.dependencies:
        bound = _bind_argument(dep.argument, held[dep.role], bound, alike)
        if bound is None:
            return None
    return bound


def _with_names(thought: ClauseThought, bound: dict) -> ClauseThought | None:
    """The rule's thought with its marks named, each name in its place's case."""
    def lexeme(item: ConceptLexeme) -> ConceptLexeme | None:
        if item.entity_kind != _VARIABLE:
            other = bound.get(("alike", item.lemma))
            if other is None:
                return item
            case = dict(item.features).get("case")
            features = {**dict(other.features), **({"case": case} if case else {})}
            surface = DEFAULT_MORPHOLOGY.inflect(other.lemma, case=case) if case else None
            return replace(other, surface=surface or other.surface,
                           features=tuple(features.items()))
        if item.lemma not in bound:
            return None
        name = bound[item.lemma]
        case = dict(item.features).get("case")
        features = {**dict(name.features), **({"case": case} if case else {})}
        surface = (DEFAULT_MORPHOLOGY.inflect(name.lemma, case=case) if case else None)
        return replace(name, surface=surface or name.surface, features=tuple(features.items()))

    dependencies = []
    for d in thought.dependencies:
        words = [lexeme(w) for w in (d.argument.head, *d.argument.postmodifiers)]
        if any(w is None for w in words):
            return None
        dependencies.append(replace(d, argument=replace(
            d.argument, head=words[0], postmodifiers=tuple(words[1:]))))
    return replace(thought, dependencies=tuple(dependencies))


def hedge_words(lines) -> tuple[tuple[str, int], ...]:
    """How people here say that something is not sure (``DEBILGI_THOUGHT_RULES``): each word of
    the closed class that opens a line of theirs, set off by a comma («Наверное, он дома»),
    with how many times; most used first. Nothing heard: ``()``, and then a guess has no way to
    be said in words."""
    counts: Counter = Counter()
    for line in lines:
        words = tokenize(line)
        if len(words) > 1 and words[0].casefold() in _EPISTEMIC and "," in line.split()[0]:
            counts[words[0].casefold()] += 1
    return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def hedged(thought: ClauseThought, words: tuple[tuple[str, int], ...]) -> ClauseThought:
    """A guess with the word it is to be said with: one of the words people use, as often as
    they use it (picked by the thought, so the same guess is said the same way). A thought
    that is no guess, or no word heard: as it is."""
    if not _guessed(thought) or not words or any(e.startswith("hedge:") for e in thought.evidence):
        return thought
    total = sum(count for _, count in words)
    point = int(hashlib.sha256(repr(proposition_key(thought)).encode()).hexdigest(), 16) % total
    ends = [sum(count for _, count in words[:index + 1]) for index in range(len(words))]
    chosen = next(word for (word, _), end in zip(words, ends, strict=True) if point < end)
    return replace(thought, evidence=(*thought.evidence, f"hedge:{chosen}"))


def _guess_read(text: str) -> tuple[str, str] | None:
    """(the word, the rest) of a line opened by a word that says it is not sure."""
    head, separator, rest = text.strip().partition(",")
    if separator and head.strip().casefold() in _EPISTEMIC and rest.strip():
        return head.strip().casefold(), rest.strip()
    from debilgi.config import thought_parts_enabled

    likely = re.search(r"(?is)(?:^|,)?\s*\b(скорее всего)\b,?\s*", text)
    if likely and thought_parts_enabled() and "?" not in text and not re.search(
            r"[.!…]\s*\S", text):
        rest = f"{text[:likely.start()]} {text[likely.end():]}".strip()
        if rest:
            return likely[1].casefold(), rest
    return None


def _guessed(thought: ClauseThought) -> bool:
    """Said or made on a rule people have not confirmed: a guess, wherever it goes."""
    return "guess" in thought.evidence


def _disagrees(thought: ClauseThought) -> bool:
    """«Лена — сын Наташи»: a named one said to be a living being of the other gender."""
    roles = {d.role: d.argument.head for d in thought.dependencies}
    who, what = roles.get("subject"), roles.get("predicate_complement")
    if thought.predicate_class != "copular" or who is None or what is None or not _name(who):
        return False
    one, other = (dict(x.features).get("gender") for x in (who, what))
    return (dict(what.features).get("animacy") == "animate" and one in {"masculine", "feminine"}
            and other in {"masculine", "feminine"} and one != other)


def _derived(facts: tuple[ClauseThought, ...], rules: tuple[LearnedRule, ...],
             alike=None) -> tuple[ClauseThought, ...]:
    """What the rules give on the records (two rounds), never what a record says or denies.
    A thought made on a rule not confirmed, or on a guess, is marked a guess."""
    keyed = [(f, _proof_key(f)) for f in facts]
    known = {key for _, key in keyed}
    eligible = [(f, key) for f, key in keyed if f.clause_kind not in {"question", "content"}]
    established = {key for f, key in eligible if not _guessed(f)}
    # The caller has already applied any explicit temporal/state replacement.
    # Leave contradictory records intact for direct/conflict answers, but do
    # not use either disputed sign as a premise for newly acquired conclusions.
    contested = {key[:-1] for key in established if (*key[:-1], not key[-1]) in established}
    pool = [f for f, key in eligible if key[:-1] not in contested
            and (not _guessed(f) or (*key[:-1], not key[-1]) not in established)]
    made: list[ClauseThought] = []
    for _ in range(2):
        new = []
        for rule in rules:
            genders = dict(rule.genders)
            matches: list[tuple[dict, tuple]] = [({}, ())]
            for premise in rule.premises:
                matches = [(bound, (*used, f)) for b, used in matches for f in pool
                           if f not in used
                           and (bound := _bind(premise, f, b, alike)) is not None][:64]
            for bound, used in matches:
                thought = _with_names(rule.conclusion, bound)
                if thought is None or _disagrees(thought):
                    continue
                key = _proof_key(thought)
                if key in known or (*key[:-1], not key[-1]) in known:
                    continue
                known.add(key)
                # a name of a gender the rule was never seen with: it may not hold for it
                unseen = any(isinstance(mark, str) and genders.get(mark) and dict(
                    name.features).get("gender") not in (None, *genders[mark])
                    for mark, name in bound.items())
                taken = any(isinstance(mark, tuple) for mark in bound)  # a word alike
                guessed = (not rule.confirmed or unseen or taken
                           or any(_guessed(f) for f in used))
                mark = hashlib.sha256(repr(rule.key).encode()).hexdigest()[:12]
                new.append(replace(
                    thought, clause_kind="statement", focus_role=None,
                    evidence=tuple(dict.fromkeys((
                        f"rule:{mark}", *(("guess",) if guessed else ()),
                        *(f"answer_on:{proposition_key(f)!r}" for f in used),
                        *(e for f in used if any(m.startswith("rule:") for m in f.evidence)
                          for e in f.evidence if e.startswith("answer_on:"))))),
                    # a guess weighs as much as people said the rule: 1 time .25, 6 times .43
                    confidence=round(min(f.confidence for f in used) * (
                        0.5 * rule.support / (rule.support + 1) if guessed else 0.8), 3)))
        if not new:
            break
        pool += new
        made += new
    return tuple(made)


def _state_key(thought: ClauseThought) -> tuple:
    """A told state apart from its sign and from words that only qualify it («теперь», «уже»):
    the doing, its time and what stands in its roles."""
    return (thought.predicate.lemma, dict(thought.predicate.features).get("tense", "present"),
            tuple(sorted((d.role, d.argument.head.lemma) for d in thought.dependencies
                         if d.argument.head.part_of_speech != "adverb"
                         and d.role not in {"manner", "time", "frequency", "degree"})))


def standing_facts(facts: tuple[ClauseThought, ...]) -> tuple[ClauseThought, ...]:
    """Facts in the order they were told, without those a later one says the other way of («Маша
    работает в Москве», later «Маша не работает в Москве»): what was said last of a state is
    what stands."""
    last = {}
    for index, fact in enumerate(facts):
        last[_state_key(fact)] = (index, fact.negated)
    return tuple(f for f in facts if last[_state_key(f)][1] == f.negated)


def moves_on_records(
    question: ClauseThought, facts: tuple[ClauseThought, ...], *, posed: frozenset = frozenset(),
    rules: tuple[LearnedRule, ...] = (), alike=None, single=None,
) -> tuple[tuple[str, ClauseThought], ...]:
    """``_moves_on_records``, and where nothing there answers a question that may be read the other
    way round (``DEBILGI_THOUGHT_WHOLE_LINE``: «Что отменяет приказ?» asks what an order cancels or
    what cancels it), the way that has an answer is the one meant."""
    from debilgi.config import (
        own_word_enabled,
        thought_apply_enabled,
        thought_asking_enabled,
        thought_numbers_enabled,
        thought_parts_enabled,
        thought_whole_line_enabled,
    )
    from debilgi.language.joined import all_told, asked_of_each, beside

    if own_word_enabled():
        from debilgi.language import purpose

        for asked in purpose.asked(question):
            moves = _moves_on_records(asked, facts, posed=posed, rules=rules, alike=alike,
                                      single=single)
            if moves and moves[0][0] == "answer":
                return moves
        # what for was not asked, and what is found out stands on the whole of what was told
        if (bare := tuple(map(purpose.without, facts))) != facts:
            was = {f"answer_on:{proposition_key(b)!r}": f"answer_on:{proposition_key(f)!r}"
                   for f, b in zip(facts, bare, strict=True) if f is not b}
            return tuple((kind, thought and replace(thought, evidence=tuple(
                was.get(e, e) for e in thought.evidence))) for kind, thought in moves_on_records(
                    question, bare, posed=posed, rules=rules, alike=alike, single=single))
    if thought_asking_enabled():
        from debilgi.language.whoever import told_of_each

        if each := told_of_each(question, facts):
            # («Кто спит, тот молчит», told of each one spoken of)
            was = {f"answer_on:{proposition_key(one)!r}": f"answer_on:{proposition_key(rule)!r}"
                   for rule, one in each}
            of_whom = {id(rule) for rule, _ in each}
            kept = (*(f for f in facts if id(f) not in of_whom), *(one for _, one in each))
            return tuple((kind, thought and replace(thought, evidence=tuple(
                was.get(e, e) for e in thought.evidence))) for kind, thought in moves_on_records(
                    question, kept, posed=posed, rules=rules, alike=alike, single=single))
    if thought_numbers_enabled():
        from debilgi.reckoning.asked import as_how_many, reckoned, same_number

        question = as_how_many(question, facts)
        many = reckoned(question, facts)
        if many is not None:
            # what one record tells just so is said as it was told («три кота»)
            told = () if beside(question) else _moves_on_records(
                question, facts, posed=posed, rules=rules, alike=alike, single=single)
            return told if told and told[0][0] == "answer" and same_number(
                told[0][1], many, question.focus_role) else ((
                    "guess" if "guess" in many.evidence else "answer", many),)
    if thought_numbers_enabled() and thought_apply_enabled():
        from debilgi.language.applied import supposing

        if (so := supposing(question, facts)) is not None:
            asked, held, at = so
            moves = moves_on_records(asked, held, posed=posed, rules=rules, alike=alike,
                                     single=single)
            return tuple((kind, thought if conditional(thought) or kind not in {
                "answer", "guess"} else replace(thought, dependencies=(
                    *thought.dependencies, at))) for kind, thought in moves)
    if beside(question):
        return asked_of_each(question, lambda part: moves_on_records(
            part, facts, posed=posed, rules=rules, alike=alike, single=single))
    if thought_parts_enabled() and question.predicate.lemma == "называться":
        facts = tuple(_named_by(f, question) for f in facts)
    moves = _moves_on_records(question, facts, posed=posed, rules=rules, alike=alike,
                              single=single)
    if thought_parts_enabled():
        moves = all_told(question, moves, facts)
    if thought_whole_line_enabled() and (not moves or moves[0][0] == "unknown") and (
            other := _the_other_way(question)) is not None:
        turned = _moves_on_records(other, facts, posed=posed, rules=rules, alike=alike,
                                   single=single)
        if turned and turned[0][0] == "answer":
            return turned
    if thought_apply_enabled() and (not moves or moves[0][0] == "unknown") and (
            other := _with_whom(question)) is not None:
        kept = _moves_on_records(other, facts, posed=posed, rules=rules, alike=alike,
                                 single=single)
        if kept and kept[0][0] in {"answer", "guess"}:
            return kept
    if thought_parts_enabled() and (not moves or moves[0][0] == "unknown") and (
            doing := _what_is_done(question, facts)) is not None:
        return (("answer", doing),)
    if thought_whole_line_enabled() and (not moves or moves[0][0] in {"unknown", "ask"}):
        named_so = _who_is_that(question, facts)
        if named_so:
            return tuple(("answer" if len(named_so) == 1 else "conflict", t) for t in named_so)
    return moves


def _named_by(fact: ClauseThought, question: ClauseThought) -> ClauseThought:
    """«Я Оля» tells what one is called as «Меня зовут Оля» does."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    held = {d.role: d.argument for d in fact.dependencies}
    name = held.get("predicate_complement")
    if (fact.predicate.lemma != "быть" or fact.negated or set(held) != {
            "subject", "predicate_complement"} or name.modifiers or name.postmodifiers
            or held["subject"].head.part_of_speech != "pronoun" or not any(
                "Name" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(name.head.lemma))):
        return fact
    return replace(fact, predicate=question.predicate, predicate_class=question.predicate_class)


# what one feels, can or has is not what one does
_NO_DOING = frozenset({"быть", "мочь", "уметь", "хотеть", "любить", "знать", "иметь", "стоить",
                       "нравиться", "казаться", "называться", "бояться", "помнить"})


def _what_is_done(question: ClauseThought, facts) -> ClauseThought | None:
    """«Что делает Петя?» ← «Петя спит»: the last doing told of the one asked about, in the time
    asked about and with all else the question names."""
    if question.predicate.lemma not in {"делать", "сделать"} or question.negated or (
            question.focus_role != "direct_object"):
        return None
    named = [d for d in question.dependencies if d.role != "direct_object"]
    asked = next((d.argument.head.lemma for d in question.dependencies
                  if d.role == "direct_object"), None)
    if asked != "что" or "subject" not in {d.role for d in named}:
        return None
    of, last = dict(question.predicate.features), None
    for fact in facts:
        does, held = dict(fact.predicate.features), _held(question, fact)
        if (fact.clause_kind == "statement" and not fact.negated and not conditional(fact)
                and fact.predicate_class == "lexical" and fact.predicate.lemma not in _NO_DOING
                and does.get("tense") == of.get("tense")
                and (question.predicate.lemma == "делать" or does.get("aspect") == "perfective")
                and all(d.role in held and _same_thing(d.argument, held[d.role]) for d in named)):
            last = fact
    return None if last is None else replace(
        last, evidence=(*last.evidence, f"answer_on:{proposition_key(last)!r}"))


def _who_is_that(question: ClauseThought, facts) -> tuple[ClauseThought, ...]:
    """«Кто брат Оли?» ← «Петя — брат Оли»: who is said to be that is the answer."""
    roles = {d.role: d.argument for d in question.dependencies}
    if (question.predicate_class != "copular" or question.focus_role != "predicate_complement"
            or set(roles) != {"subject", "predicate_complement"}
            or roles["predicate_complement"].head.lemma != "кто"):
        return ()
    found = {}
    for fact in facts:
        said = {d.role: d.argument for d in fact.dependencies}
        if (fact.predicate_class == "copular" and fact.clause_kind == "statement"
                and not fact.negated and {"subject", "predicate_complement"} <= set(said)
                and (_same_thing(roles["subject"], said["predicate_complement"])
                     or _same_marked(roles["subject"], said["predicate_complement"]))):
            found.setdefault(proposition_key(fact), replace(fact, evidence=(
                *question.evidence, f"answer_on:{proposition_key(fact)!r}")))
    return tuple(found.values())


def _is_when(argument: ConceptArgument) -> bool:
    """«после обеда», «во время урока»: a word before it that is of time and never of a place."""
    return argument.preposition in {"после", "накануне"} or (
        argument.preposition in {"в", "во"} and argument.head.lemma == "время"
        and bool(argument.postmodifiers))


def _with_whom(question: ClauseThought) -> ClauseThought | None:
    """«Где ключ?» may be answered by who has it («Ключ у Пети»)."""
    where = next((d for d in question.dependencies if d.role == "location"), None)
    if question.predicate.lemma != "быть" or question.focus_role != "location" or where is None or (
            where.argument.head.lemma != "где"):
        return None
    who = ConceptArgument(ConceptLexeme("кто", "кого", "pronoun", (("case", "genitive"),)),
                          preposition="у", grammatical_case="genitive")
    return replace(question, focus_role="topic", dependencies=tuple(
        SemanticDependency("topic", who) if d is where else d for d in question.dependencies))


def _the_other_way(question: ClauseThought) -> ClauseThought | None:
    """«Что V N?» with the doer and the thing done to changed over, where neither form says which
    is which and the verb agrees with both."""
    roles = {d.role: d.argument for d in question.dependencies}
    if question.focus_role not in {"subject", "direct_object"} or not {
            "subject", "direct_object"} <= set(roles):
        return None
    asked = roles[question.focus_role].head
    thing = roles[({"subject", "direct_object"} - {question.focus_role}).pop()].head
    said = dict(question.predicate.features)
    if asked.lemma != "что" or thing.part_of_speech != "noun" or said.get("tense") == "past" and (
            # («Что разбило стекло?»: the form is that of «что» and of «стекло» as well)
            not said.get("gender") == "neuter" == dict(thing.features).get("gender")):
        return None
    number = dict(question.predicate.features).get("number")
    forms = {(r.case, r.number) for r in _morphology().parse_word(thing.surface.casefold())
             if r.lemma == thing.lemma}
    if not {("nominative", number), ("accusative", number)} <= forms:
        return None
    return _swapped(question)


def _swapped(thought: ClauseThought) -> ClauseThought:
    swap = {"subject": "direct_object", "direct_object": "subject"}
    case = {"subject": "nominative", "direct_object": "accusative"}
    return replace(thought, focus_role=swap.get(thought.focus_role, thought.focus_role),
                   dependencies=tuple(replace(d, role=swap[d.role], argument=replace(
                       d.argument, grammatical_case=case[swap[d.role]])) if d.role in swap else d
                       for d in thought.dependencies))


def _moves_on_records(
    question: ClauseThought, facts: tuple[ClauseThought, ...], *, posed: frozenset = frozenset(),
    rules: tuple[LearnedRule, ...] = (), alike=None, single=None, applying: bool = False,
) -> tuple[tuple[str, ClauseThought], ...]:
    """A question about anyone answered on records (``DEBILGI_THOUGHT_INFERENCE``), made, never
    picked.

    A record answers the question as asked («Где живёт Петя?» ← «Петя живёт в Алматы»), or
    after records «x — y» put x in the place of y, as a whole or as whose it is («Где живёт брат
    подруги Иры?» ← «Оля — подруга Иры» + «Петя — брат Оли» + «Петя живёт в Алматы»), up to
    four records in all. The answer is the question's own thought with its asked place filled,
    so it says what was asked about, and its ``evidence`` names the records it rests on. Moves:

    - ``answer``: the made answer; a yes/no question with no record either way is set right by
      a record about the same one that holds something else in one place (``correction``);
    - ``conflict``: the records answer it in two ways: each answer, none taken over the other;
    - ``ask``: the last step needs a record the replier does not hold, so it is asked as a
      question of its own («Где живёт Петя?»), for whoever holds it: the one that names its
      things in the fewest words, and never one already put to the replier (``posed``: keys of
      the questions heard), which would only go back to its asker;
    - ``step``: each record «x — y» an answer or an ask rests on, so whoever hears it can take
      the same steps on records of their own;
    - ``unknown``: the question itself, marked: nothing here answers it, and nothing is guessed.

    ``single`` (the places, as (doing, role), people keep one thing in) also says that ``facts``
    come in the order they were told: a fact a later one says the other way of no longer stands,
    and two answers are no conflict: in a kept-one place the latest told is the answer, in any
    other each is.

    With learned ``rules`` (``DEBILGI_THOUGHT_RULES``), when no record answers, what the rules
    people confirmed give on the records answers too; a correction comes after that, and last
    ``guess``: an answer that rests on a rule not yet confirmed or on someone's guess, marked
    so, and only when one guess stands above the others. ``alike(word, other)``: whether people
    use the two words alike; a rule then reaches records with the other word, only as a guess.
    """
    from debilgi.language.held_thoughts import asserted

    # (beliefs) what someone holds is theirs: it answers nothing as a fact
    from debilgi.config import thought_loose_enabled

    if thought_loose_enabled():
        from debilgi.language.new_words import as_one_word

        facts = as_one_word(facts)
    with_held, facts = facts, asserted(facts)
    held = _held_moves(question, with_held)
    if held:
        return held

    def made(answer: ClauseThought, used: tuple[ClauseThought, ...],
             *marks: str) -> ClauseThought:
        if NAMES_IT in answer.evidence:
            marks = (NAMES_IT, *marks)
        return replace(answer, evidence=(*question.evidence, *marks, *(
            f"answer_on:{proposition_key(f)!r}" for f in used), *(
            e for f in used if any(m.startswith("rule:") for m in f.evidence)
            for e in f.evidence if e.startswith(("answer_on:", "sense_open:"))
            or e == "rule:applied")),
            confidence=round(min(f.confidence for f in used) * 0.9, 3))

    def steps(used: tuple[ClauseThought, ...]) -> list[tuple[str, ClauseThought]]:
        return [("step", f) for f in used if _identities((f,))]

    from debilgi.config import thought_apply_enabled

    told, outlived = facts, ()
    if single is not None:
        # facts in told order: what a later word said the other way of no longer stands
        if thought_apply_enabled():
            from debilgi.language.aftermath import lived_through

            facts = lived_through(facts, alike)  # («пошла в сад»: so she is there)
            stands = standing_facts(facts)
            outlived = tuple(f for f in standing_facts(told) if f not in stands
                             and _answered_by(question, f) is not None)
        facts = standing_facts(facts)
        from debilgi.config import thought_being_enabled

        if thought_being_enabled():
            from debilgi.language.being import standing_places

            facts = standing_places(facts)  # a thing is where it was told to be last
        from debilgi.language import stands as scene

        seen = scene.seen_in(question, facts, told)
        if seen.clash is not None:
            return (("cannot_be", replace(question, evidence=(
                "cannot_be", *seen.clash.evidence))),)
        facts = (*(f for f in facts if not any(f is g for g in seen.gone)), *seen.facts)
        outlived = (*outlived, *(f for f in seen.gone if _answered_by(question, f) is not None))

    from debilgi.language import thinking

    def search(facts):
        answers: dict = {}
        corrections: list = []
        asks: list = []
        frontier = [(question, ())]
        seen = {proposition_key(question)}
        while frontier and thinking.goes_on():  # (who is who, and who that is in its turn)
            reached = []
            for reduced, used in frontier:
                for fact in facts:
                    if fact in used:
                        continue
                    if _answered_by(reduced, fact) is not None:
                        answer = made(_filled(question, fact), (*used, fact))
                        answers.setdefault(proposition_key(answer), (answer, (*used, fact)))
                    elif not answers:
                        corrected = _corrected_by(reduced, fact, question)
                        if corrected is not None:
                            corrections.append((made(corrected, (*used, fact), "correction"),
                                                (*used, fact)))
                for identity in facts:
                    if identity in used:
                        continue
                    for x, y in _identities((identity,)):
                        put = _put(reduced, y, x)
                        key = proposition_key(put)
                        if key in seen:
                            continue
                        seen.add(key)
                        reached.append((put, (*used, identity)))
                        if (key, "question", put.focus_role) in posed:
                            continue
                        asks.append((replace(put, evidence=(
                            *question.evidence, f"reduced_from:{proposition_key(question)!r}",
                            *(f"answer_on:{proposition_key(f)!r}" for f in (*used, identity)))),
                            (*used, identity)))
            frontier = reached
        return answers, corrections, asks

    if outlived:  # it was told so, and something was done since
        question = replace(question, evidence=(*question.evidence, "outlived"))
    from debilgi.language.what_kind import as_named

    question = as_named(question, facts)
    from debilgi.config import own_word_enabled, thought_asking_enabled, thought_scales_enabled

    def of_all_or_some(ones: bool) -> tuple:
        from debilgi.language import all_and_some

        if not thought_asking_enabled() or ones and not thought_apply_enabled() or (
                settled := all_and_some.decided(question, facts, ones)) is None:
            return ()
        so, used = settled
        return (("guess" if "guess" in so.evidence else "answer", made(
            so, used, all_and_some.RULE, *so.evidence)), *steps(used))

    if settled := of_all_or_some(False):
        return settled
    of_a_sort = False
    if thought_asking_enabled():
        from debilgi.language.all_and_some import asked_of

        of_a_sort = asked_of(question)
    answers, corrections, asks = search(facts)

    if thought_scales_enabled():
        from debilgi.language.scales import against_one, follows, standing

        if against_one(question) is not None and single is not None and (
                stood := standing(facts)) != facts:
            facts = stood
            answers, corrections, asks = search(facts)
        ordered = follows(question, facts)
        if against_one(question) is False:
            # «Кто выше всех?» is not answered by who is higher than one of them
            answers, corrections, asks = search(ordered)
        elif ordered:
            answers, corrections, asks = search((*facts, *ordered))
        if not answers and not corrections:
            from debilgi.language.together import follows as changed_with

            if (changed := changed_with(question, facts)) is not None:
                return (("guess" if "guess" in changed.evidence else "answer", changed),)
    if thought_apply_enabled() and not applying and not answers:
        from debilgi.language.applied import applied

        # what was told of its kind, or under a condition that is met, answers of the one
        if taken := applied(question, with_held if single is None else (
                *facts, *(f for f in with_held if f.clause_kind == CONTENT_ROLE))):
            # (what was told of the one itself sets the question right before what follows does)
            answers, following, asks = search((*facts, *taken))
            corrections = corrections or following
    if thought_scales_enabled():
        from debilgi.language import whose
        from debilgi.language.what_kind import likeness, told_beside

        if not answers and (beside := told_beside(question, facts) or whose.told_beside(
                question, facts)):
            answers, corrections, asks = search((*facts, *beside))
        answers = likeness(question, answers)
    if len(answers) > 1 and (named := {
            k: v for k, v in answers.items() if _says_what_it_is(question, v[0])}):
        answers = named  # what it is comes before what it is like
    guesses: dict = {}
    if rules or any(_guessed(f) for _, used in answers.values() for f in used) or any(
            _guessed(f) for f in facts):
        for key, (_answer, used) in list(answers.items()):
            if any(_guessed(f) for f in used):
                guesses[key] = answers.pop(key)
        derived = _derived(facts, rules, alike) if not answers and rules else ()
        if derived:
            sure = tuple(d for d in derived if not _guessed(d))
            if sure:
                answers = {k: v for k, v in search((*facts, *sure))[0].items()
                           if not any(_guessed(f) for f in v[1])}
            if not answers:
                found, _, asks = search((*facts, *derived))  # asking claims nothing
                if not corrections:
                    guesses.update({k: v for k, v in found.items()
                                    if any(_guessed(f) for f in v[1])})
    if len(answers) > 1 and single is not None:
        # facts in told order and the places people keep one thing in are known: where one
        # thing is kept, the latest told is what stands now («теперь живёт в Москве»); where
        # several can be, each is an answer («пьёт кофе», «пьёт квас»)
        latest = max(answers.values(), key=lambda item: max(
            (told.index(f) for f in item[1] if f in told), default=-1))
        if (question.predicate.lemma, question.focus_role) in single:
            answer, used = latest
            return ("answer", replace(answer, evidence=(*answer.evidence, "latest_told"))), \
                *steps(used)
        ordered = sorted(answers.values(), key=lambda item: max(
            (told.index(f) for f in item[1] if f in told), default=-1))
        return (*(("answer", a) for a, _ in ordered),
                *dict.fromkeys(m for _, used in ordered for m in steps(used)))
    if len(answers) > 1:
        moves = [("conflict", replace(a, evidence=(*a.evidence, "conflict")))
                 for a, _ in answers.values()]
        return (*moves, *dict.fromkeys(m for _, used in answers.values() for m in steps(used)))
    if of_a_sort:  # («Некоторые соседы не волки?»: that some are says nothing of the others)
        answers = {k: v for k, v in answers.items() if v[0].negated == question.negated}
    if answers:
        answer, used = next(iter(answers.values()))
        return ("answer", _but_if(answer, used, with_held)), *steps(used)
    if corrections and guesses and own_word_enabled():
        # («Рекс зверь?», by «Рекс волк» and «Волки звери»: that he is a wolf sets nothing right)
        follows_from = {e for g, _ in guesses.values() for e in g.evidence
                        if "rule:applied" in g.evidence}
        corrections = [c for c in corrections if not {
            f"answer_on:{proposition_key(f)!r}" for f in c[1]} <= follows_from]
    if of_a_sort:
        corrections = []  # («Все врачи повары?», by «Все врачи коты»: that is not known by it)
    if corrections and thought_asking_enabled():
        from debilgi.language.all_and_some import leaves_open

        corrections = [c for c in corrections if not leaves_open(question, c[0], with_held)]
    if corrections:
        answer, used = corrections[0]
        if any(_guessed(f) for f in used):
            return ("guess", replace(answer, evidence=(*answer.evidence, "guess"))), *steps(used)
        return ("answer", answer), *steps(used)
    if settled := of_all_or_some(True):
        return settled
    if thought_asking_enabled() and thought_apply_enabled() and not applying and not of_a_sort:
        from debilgi.language import by_contradiction, ways

        def moves(asked: ClauseThought, records) -> tuple:
            return _moves_on_records(asked, records, rules=rules, alike=alike, single=single)

        if (whole := ways.settled(question, with_held, moves)) is not None:
            rests = tuple(f"answer_on:{proposition_key(f)!r}" for f in whole.used)
            if whole.so is None:
                return (("cannot_be", replace(question, evidence=("cannot_be", *rests))),)
            return (("answer", replace(
                question, clause_kind="statement", negated=not whole.so, confidence=0.8,
                evidence=("rule:applied", *rests))), *steps(whole.used))
        if (so := by_contradiction.follows(question, with_held, moves)) is not None and (
                settled := moves(question, (*with_held, so))) and settled[0][0] == "answer":
            return settled
    on_condition = _on_condition(question, with_held)
    if on_condition:
        return on_condition
    ranked = sorted(guesses.values(), key=lambda item: (-item[0].confidence, len(item[1])))
    if len(ranked) > 1 and single is not None and all(
            len(used) == 1 and used[0] in told for _, used in ranked):
        # each was told, and nobody showed how long it holds: the latest told is likeliest
        ranked = [max(ranked, key=lambda item: told.index(item[1][0]))]
    if ranked and (len(ranked) == 1 or ranked[0][0].confidence > ranked[1][0].confidence):
        answer, used = ranked[0]
        return ("guess", replace(answer, evidence=(*answer.evidence, "guess"))), *steps(used)
    carried = _carried_over(question, facts)
    if carried is not None:
        answer, used, like = carried
        return (("guess", replace(made(answer, used, "guess", *(
            f"carried_from:{w}" for w in like)), confidence=answer.confidence)),)
    if asks:
        ask, used = min(asks, key=lambda item: (sum(
            len(_chain(d.argument)) for d in item[0].dependencies), -len(item[1])))
        return ("ask", ask), *steps(used)
    unknown = ("unknown", replace(question, evidence=(*question.evidence, "unknown:records")))
    from debilgi.config import thought_beliefs_enabled

    if thought_beliefs_enabled() and question.focus_role is None and any(
            t.clause_kind == CONTENT_ROLE for t in with_held):
        # (beliefs) nobody told it as so, but someone holds it: the agent's own view, a
        # thought of its own («не знаю», with whose thinking it rests on)
        from debilgi.language.held_thoughts import own_view

        view = own_view(replace(question, clause_kind="statement", evidence=()), with_held)
        if view.held_for or view.held_against:
            return unknown, ("view", view.as_thought())
    return (unknown,)


def _held_moves(question: ClauseThought, told) -> tuple:
    """(``DEBILGI_THOUGHT_BELIEFS``) «Что думает Вася?»: the thoughts Вася holds by that doing,
    each as a move ``held``: the content itself, marked whose it is and by what doing."""
    from debilgi.config import thought_beliefs_enabled

    if not thought_beliefs_enabled() or question.clause_kind != "question" or (
            question.focus_role not in {"direct_object", CONTENT_ROLE}):
        return ()
    from debilgi.language.held_thoughts import what_holds

    return tuple(("held", replace(h.content, evidence=(
        *h.content.evidence, f"held_by:{h.holder}", f"attitude:{h.attitude}",
        *(["held_not"] if h.negated else [])))) for h in what_holds(question, told))


CONTENT_ROLE = "content"


def _carried_over(question: ClauseThought, facts: tuple[ClauseThought, ...]):
    """(``DEBILGI_THOUGHT_IMAGE``) Nothing told of the thing asked about, but the things it is
    like hold the answer: what they do, it may do too («кепы синеют?» when «фепы», «мофы»,
    «хлупы», which «кепы» are like in where they stand, all «синеют»). Likeness is the image of
    the words in the records (``alike_words``); only words more alike than the average vote,
    each with its likeness, for the answer the records give of it with it in the thing's place.
    An answer is carried only when at least two words give it and it holds more than half of
    all the votes, those that say nothing among them: one word alike is chance. What is told of
    the thing itself always comes first: this is asked only when nothing answers. Returns (the
    answer, the records it rests on, the words it came from) or ``None``."""
    from debilgi.config import thought_image_enabled

    if not thought_image_enabled() or question.clause_kind != "question":
        return None
    from debilgi.config import thought_senses_enabled

    images = word_images(facts)
    senses = word_senses(facts) if thought_senses_enabled() else {}
    whole = images
    if senses:
        images = sense_images(facts)
    for dependency in question.dependencies:
        thing = dependency.argument.head
        if dependency.role == question.focus_role or not _thing(thing):
            continue
        node = thing.lemma
        if node in senses:
            # (``DEBILGI_THOUGHT_SENSES``) the sense the question is in, from what stands
            # where the thing stands in it; a use like none of its senses carries nothing
            asked_places = next((p for _, h, p in _uses((question,)) if h.lemma == node), None)
            sense = sense_of(asked_places or Counter(), senses[node], whole)
            if sense is None:
                continue
            node = sense.name
        if node not in images:
            continue
        alike = alike_words(images[node], images, exclude={node})
        if not alike:
            continue
        floor = sum(alike.values()) / len(alike)
        # (with senses, a sense's like words are often all alike, and none is above the
        # average then: the ones at it vote too)
        voters = {w: score for w, score in alike.items()
                  if score > floor or (senses and score == floor)}
        votes: Counter = Counter()
        given: dict = {}
        for word, score in voters.items():
            base, _, _ = word.partition("#")
            told = facts
            if base in senses:
                sense = next(x for x in senses[base] if x.name == word)
                told = tuple(facts[i] for i in sense.uses)
            head = next((d.argument.head for f in told for d in f.dependencies
                         if d.argument.head.lemma == base), None)
            if head is None:
                continue
            asked = replace(question, dependencies=tuple(
                replace(d, argument=replace(d.argument, head=head)) if d is dependency else d
                for d in question.dependencies))
            for fact in told:
                if _answered_by(asked, fact) is None:
                    continue
                answer = replace(_filled(question, fact), confidence=1.0)
                key = proposition_key(answer)
                votes[key] += score
                given.setdefault(key, (answer, [], []))
                given[key][1].append(fact)
                given[key][2].append(base)
                break
        if not votes:
            continue
        key, best = votes.most_common(1)[0]
        answer, used, words = given[key]
        if len(words) < 2 or best <= sum(voters.values()) / 2:
            continue
        share = best / sum(voters.values())
        return (replace(answer, confidence=round(0.5 * share, 3)), tuple(used),
                tuple(sorted(words)))
    return None


def answer_on_records(
    question: ClauseThought, facts: tuple[ClauseThought, ...],
) -> tuple[str, ClauseThought]:
    """The first move of ``moves_on_records``: (kind, thought)."""
    return moves_on_records(question, facts)[0]


def respond_on_records(
    heard: tuple[ClauseThought, ...], own: tuple[ClauseThought, ...], *,
    asked: dict | None = None, operations: dict | None = None,
    openings: tuple[tuple[ClauseThought, int], ...] = (), frames: dict | None = None,
    said: tuple[ClauseThought, ...] = (),
    hearsay: tuple[ClauseThought, ...] = (),
    rules: tuple[LearnedRule, ...] = (),
    hedges: tuple[tuple[str, int], ...] = (), alike=None,
) -> tuple[tuple[str, ClauseThought], ...]:
    """A reply made on records, with no text on the way (``DEBILGI_THOUGHT_LANGUAGE``, Я4).

    ``heard`` are the other's thoughts in the replier's view, ``own`` what the replier holds
    about itself, ``said`` what it has said in this conversation. A question about the replier
    gets its own thought (``answer``) or stays open (``unknown``: the question itself, marked,
    never an invented answer). What the other told of itself gets the replier's own thought on
    the same verb, if it has one (``share``). Then one question, made from the heard thoughts
    by the operation experience weighs highest (``return``, ``ask_gap``), or, with none, a new
    place to ask (``opening``). Nothing said before is said again.

    With ``DEBILGI_THOUGHT_INFERENCE`` a question about someone else is answered on the
    replier's records and on what the other told in this conversation (``hearsay``), in up to
    three records (``moves_on_records``): ``answer``, ``conflict``, ``ask`` (the step only the
    other's records can make), with the ``step`` records it rests on, or ``unknown``. With
    ``DEBILGI_THOUGHT_RULES`` the learned ``rules`` answer too, or only ``guess``; a guess
    carries one of the words people here use for it (``hedges``, see ``hedge_words``)."""
    from debilgi.config import (
        thought_inference_enabled,
        thought_language_enabled,
        thought_rules_enabled,
    )

    if not thought_language_enabled():
        return ()
    reply: list[tuple[str, ClauseThought]] = []
    done = {(proposition_key(t), t.clause_kind, t.focus_role) for t in said}

    inferring = thought_inference_enabled()
    posed = {(proposition_key(t), t.clause_kind, t.focus_role) for t in heard
             if t.clause_kind == "question"}

    def say(kind: str, thought: ClauseThought) -> None:
        key = (proposition_key(thought), thought.clause_kind, thought.focus_role)
        if inferring and (kind == "ask" and key in posed or kind == "answer" and any(
                (proposition_key(t), t.clause_kind, t.focus_role) == key for _, t in reply)):
            return  # (inference) a question back to its asker, or one answer twice in a turn
        # an answer to a question asked now may be said again («я же говорил»); nothing else is
        if key not in done or kind == "answer" and all(t != thought for _, t in reply):
            done.add(key)
            reply.append((kind, thought))

    for thought in heard:
        if (inferring and thought.clause_kind == "question" and not _about(thought, _ME)
                and not _about(thought, _YOU)):
            for kind, move in moves_on_records(thought, (*own, *hearsay), posed=frozenset(posed),
                                               rules=rules if thought_rules_enabled() else (),
                                               alike=alike):
                if kind != "step" or move in own:  # what they told needs no telling back
                    say(kind, hedged(move, hedges) if kind == "guess" else move)
        elif thought.clause_kind == "question" and _about(thought, _ME):
            fact = own_answer(thought, own, frames)
            if fact is not None:
                say("answer", fact)
            else:
                say("unknown", replace(thought, evidence=(*thought.evidence, "unknown:own")))
        elif thought.clause_kind != "question" and _about(thought, _YOU):
            mine = next((f for f in own if f.clause_kind != "question"
                         and f.predicate.lemma == thought.predicate.lemma), None)
            if mine is not None:
                say("share", mine)
    asking = len(reply)
    for thought in heard:
        for operation, made, _ in ranked_thoughts(thought, asked, operations or {}):
            # a question put back is a way of asking, not the asker's things: «Почему ты любишь
            # кошек?» asked of my cats is no question to put to the other
            things = any(d.role not in {"subject", made.focus_role}
                         and d.argument.head.part_of_speech in {"noun", "proper_noun"}
                         for d in made.dependencies)
            if (operation == "ask_gap" or operation == "return" and not things) and (
                    len(reply) == asking):
                say(operation, made)
    if len(reply) == asking:
        for made, _ in openings:
            say("opening", made)
            if len(reply) > asking:
                break
    return tuple(reply)



def thought_graph(thoughts) -> Counter:
    """An agent's own graph of meaning (Я5): how often a node stands in a role of another, from
    its thoughts. Edges are (verb, role, argument head) and (head, «modifier», modifier). The
    nodes are the agent's own; their names are its own business."""
    from debilgi.config import thought_events_enabled

    events = thought_events_enabled()
    edges: Counter = Counter()
    for thought in thoughts:
        verb = thought.predicate.lemma
        for dependency in thought.dependencies:
            head = dependency.argument.head.lemma
            edges[verb, dependency.role, head] += 1
            for modifier in dependency.argument.modifiers:
                edges[head, "modifier", modifier.lemma] += 1
        if events:
            # (events) each participant also stands in the event as the rest of it: «кофе» is
            # what is drunk by Петя, «Петя» the one who drinks кофе
            taking = sorted((d.role, d.argument.head.lemma) for d in thought.dependencies
                            if d.argument.head.part_of_speech in {"noun", "proper_noun"})
            for index, (role, head) in enumerate(taking):
                rest = taking[:index] + taking[index + 1:]
                if rest:
                    edges[_frame(verb, rest), role, head] += 1
    return edges


def _frame(verb: str, rest) -> str:
    """An event as a node: its doing and its participants but one (``thought_graph``)."""
    return "⟨" + verb + "|" + ";".join(f"{role}={head}" for role, head in rest) + "⟩"


def _frame_mapped(node: str, mapped: dict):
    """A node of an event of theirs named in my nodes, where its doing and every participant
    in it are already matched; else ``None``."""
    if not node.startswith("⟨"):
        return mapped.get(node)
    verb, _, rest = node[1:-1].partition("|")
    if verb not in mapped:
        return None
    parts = []
    for part in rest.split(";"):
        role, _, head = part.partition("=")
        if head not in mapped:
            return None
        parts.append((role, mapped[head]))
    return _frame(mapped[verb], sorted(parts))


def _typed_neighbors(edges: Counter) -> dict:
    """node → {(role, direction, neighbor): count}."""
    around: dict = {}
    for (head, role, dependent), count in edges.items():
        around.setdefault(head, Counter())[role, "out", dependent] += count
        around.setdefault(dependent, Counter())[role, "in", head] += count
    return around


_ALIGN_LEAST = 0.5
_ALIGN_MARGIN = 0.1
_ALIGN_ROUNDS = 4
# one or two shared places are chance («работать» whom: «электрик», «воспитатель»); a wrong
# match is worse than none (none can be asked about, a wrong one is misunderstood), so a match
# needs this many
_ALIGN_SHARED = 3


def align_graphs(
    theirs: Counter, mine: Counter, anchors: dict, *,
    their_profiles: dict | None = None, my_profiles: dict | None = None,
) -> dict:
    """Which of another agent's nodes are which of mine, with no shared register of ids (Я5).

    ``theirs`` and ``mine`` are the two graphs (``thought_graph``), each in its own node ids.
    ``anchors`` are nodes already known to be the same: the few the other named by their
    initial form. Every other node of theirs is matched to one of mine by what stands around it:
    the roles it fills with nodes already matched (the edges, weighted), and, where both agents
    have word vectors (Н6), its profile of cosines to the anchors in each agent's own space
    (``*_profiles``: node → vector over the anchors, in the same anchor order). A match needs
    three places in common at least; it is taken when it is the best both ways, clears a floor
    and beats the next by a margin; matched nodes then help match the rest, for a few rounds.
    Returns {their node: (my node, score)}: anchors at 1.0. A node of theirs left out is one I
    cannot place: a hole in my graph, or in theirs."""
    from debilgi.config import thought_language_enabled

    if not thought_language_enabled():
        return {}
    from debilgi.config import thought_events_enabled

    matched = {node: (other, 1.0) for node, other in anchors.items()}
    their_around, my_around = _typed_neighbors(theirs), _typed_neighbors(mine)
    by_context: dict = {}
    for node, around in my_around.items():
        for (role, direction, neighbor) in around:
            by_context.setdefault((role, direction, neighbor), set()).add(node)
    # (events) a place many of my nodes stand in says little of which one this is: «Петя did
    # something to it» is true of half the world. Each place weighs by how few share it.
    rare = thought_events_enabled()
    nodes = max(1, len(my_around))

    def weight(key) -> float:
        if not rare:
            return 1.0
        return math.log((1 + nodes) / (1 + len(by_context.get(key, ()))))
    taken = {other for other, _ in matched.values()}
    for _ in range(_ALIGN_ROUNDS):
        mapped = {node: other for node, (other, _) in matched.items()}
        best: dict = {}
        for node, around in their_around.items():
            if node in matched or node.startswith("⟨"):
                continue  # an event is named by its parts, not matched on its own
            context: Counter = Counter()
            for (role, direction, neighbor), count in around.items():
                if neighbor in mapped:
                    context[role, direction, mapped[neighbor]] += count
                elif rare and (named := _frame_mapped(neighbor, mapped)) is not None:
                    # (events) an event whose doing and other participants are matched
                    context[role, direction, named] += count
            if not context:
                continue
            candidates = {c for c in set().union(*(by_context.get(key, ()) for key in context))
                          if not c.startswith("⟨")} - taken
            scored = []
            for other in candidates:
                mine_around = my_around[other]
                common = [k for k in context if k in mine_around]
                # (events) an event repeats its doing: toward the least it counts as its doing,
                # so a match never rests on events alone (with little told, «Лена моет» fits
                # the car as well as the window); events weigh in the score and the margin
                if len({k[2].split("|")[0].lstrip("⟨") if k[2].startswith("⟨") else k[2]
                        for k in common} if rare else common) < _ALIGN_SHARED:
                    continue
                shared = sum(weight(k) * math.log1p(min(context[k], mine_around[k]))
                             for k in common)
                union = sum(weight(k) * math.log1p(c) for k, c in context.items()) + sum(
                    weight(k) * math.log1p(c) for k, c in mine_around.items()
                    if k[2] in taken and k not in context)
                score = shared / union if union else 0.0
                if their_profiles and my_profiles and node in their_profiles and (
                        other in my_profiles):
                    left, right = their_profiles[node], my_profiles[other]
                    norm = float(np.linalg.norm(left) * np.linalg.norm(right))
                    score = (score + (float(left @ right) / norm if norm else 0.0)) / 2
                scored.append((score, other))
            scored.sort(reverse=True)
            if scored and scored[0][0] >= _ALIGN_LEAST and (
                    len(scored) == 1 or scored[0][0] - scored[1][0] >= _ALIGN_MARGIN):
                best[node] = scored[0]
        claims: dict = {}
        for node, (score, other) in best.items():
            if other not in claims or claims[other][0] < score:
                claims[other] = (score, node)
        added = 0
        for other, (score, node) in claims.items():
            matched[node] = (other, round(score, 3))
            taken.add(other)
            added += 1
        if not added:
            break
    return matched


def label_guess(theirs: Counter, mine: Counter, matched: dict, node: str):
    """For a node of theirs ``align_graphs`` left out: the one node of mine that stands in more
    of its places (counted through nodes already matched) than any other, as a guess to ask
    about («coffee — это кофе?»), or ``None`` where it shares no place with mine or two of mine
    share as many. Never taken as a match on its own: only the person's yes makes it one."""
    mapped = {n: other for n, (other, _) in matched.items()}
    taken = set(mapped.values())
    around = _typed_neighbors(theirs).get(node, Counter())
    mine_around = _typed_neighbors(mine)
    # (events) an event whose doing and other participants are matched is a place too
    places = {(role, direction, named) for (role, direction, neighbor) in around
              if (named := _frame_mapped(neighbor, mapped)) is not None}
    if not places:
        return None
    shared = sorted(((len(places & set(mine_around[other])), other) for other in mine_around
                     if other not in taken and not other.startswith("⟨")), reverse=True)
    if not shared or not shared[0][0] or (len(shared) > 1 and shared[1][0] == shared[0][0]):
        return None
    return shared[0][1], shared[0][0]


def graph_nodes(edges: Counter) -> frozenset[str]:
    """Every node that stands at either end of an edge of a graph of meaning."""
    return frozenset(node for head, _role, dependent in edges for node in (head, dependent))


def _readings_all(lemma: str, grammemes: set[str]) -> bool:
    """Every dictionary reading of the word carries one of these grammemes."""
    readings = DEFAULT_MORPHOLOGY.parse_word(lemma)
    return bool(readings) and all(set(r.grammemes) & grammemes for r in readings)


def unplaced_words(thoughts, nodes) -> tuple[ConceptLexeme, ...]:
    """The nouns of heard thoughts that the agent's own graph has no place for (Я6).

    A noun heads an argument or hangs on one as a modifier; a word with no edge at all in the
    agent's graph is one it has never met in any role: what was said about it cannot be
    understood, only repeated. Pronouns and the asked words are not nouns of the world, a
    person's name is not a gap in it, and a word the dictionary does not know is most often a
    slip of the keys («осковном»), a gap in the writing rather than in the world.
    """
    found: dict[str, ConceptLexeme] = {}
    for thought in thoughts:
        for dependency in thought.dependencies:
            for word in (dependency.argument.head, *dependency.argument.modifiers):
                if word.part_of_speech == "noun" and word.lemma not in nodes and not (
                        word.entity_kind or _readings_all(word.lemma, {"Name", "Surn", "Patr"})
                ) and any(r.is_known for r in DEFAULT_MORPHOLOGY.parse_word(word.lemma)):
                    found.setdefault(word.lemma, word)
    return tuple(found.values())


def what_is(word: ConceptLexeme) -> ClauseThought:
    """The question «what is it» about one noun, as a thought: copular, the noun the subject,
    the asked «что» (or «кто» for a living being) the predicate complement with the focus on it,
    «такой» hanging on it, agreeing as the grammar wants. The same shape ``read_thought`` gives
    a person's «Что такое квас?»."""
    features = dict(word.features)
    animate = features.get("animacy") == "animate"
    asked = "кто" if animate else "что"
    governor = word if animate else ConceptLexeme(
        "что", "что", "pronoun", (("gender", "neuter"), ("number", "singular")))
    attribute = _agreeing_with(ConceptLexeme("такой", "такой", "adjective"), governor)
    subject = replace(word, features=tuple(
        (k, v) for k, v in word.features if k != "case") + (("case", "nominative"),))
    return ClauseThought(
        ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
        (
            SemanticDependency("subject", ConceptArgument(subject, grammatical_case="nominative")),
            SemanticDependency("predicate_complement", ConceptArgument(
                ConceptLexeme(asked, asked, "pronoun", (("case", "nominative"),)),
                postmodifiers=(attribute,), grammatical_case="nominative")),
        ),
        clause_kind="question",
        focus_role="predicate_complement",
        evidence=("clarify:what_is",),
        predicate_class="copular",
    )


def guess_question(word: ConceptLexeme, kind: str, *, evidence=()) -> ClauseThought:
    """The question «is it a ...?» about one noun (Я7): what its image suggests it may be, put
    to the person to confirm rather than asked open («Квас напиток?» for «Что такое квас?»).
    Copular, the noun the subject, the guessed kind the complement, both nominative."""
    subject = replace(word, features=tuple(
        (k, v) for k, v in word.features if k != "case") + (("case", "nominative"),))
    complement = ConceptLexeme(kind, kind, "noun", (("case", "nominative"),
                                                    ("number", "singular")))
    return ClauseThought(
        ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
        (
            SemanticDependency("subject", ConceptArgument(subject, grammatical_case="nominative")),
            SemanticDependency("predicate_complement", ConceptArgument(
                complement, grammatical_case="nominative")),
        ),
        clause_kind="question",
        evidence=("clarify:guess", *evidence),
        predicate_class="copular",
    )


def clarifying_question(
    heard, nodes, *, asked=frozenset(), last_was_ask=False, asks=0, turns=0,
    people_share=0.0,
) -> ClauseThought | None:
    """A rare question back about one word the agent cannot place (Я6), or ``None``.

    Asked only when the heard turn has exactly one such word (none: nothing to ask; more: one
    question cannot rescue the turn, and a string of questions is an interrogation), never about
    a word asked before, never two turns in a row, and, after the first one, only while the
    agent's share of such questions among the turns stays at or under the share of questions
    people themselves ask back (``people_share``, measured on their turns, as
    ``repair_rate_ok`` does): the agent does not question more than they do. Off: ``None``.
    """
    from debilgi.config import thought_language_enabled

    if not thought_language_enabled() or last_was_ask:
        return None
    unknown = [w for w in unplaced_words(heard, nodes) if w.lemma not in asked]
    if len(unknown) != 1 or len(unplaced_words(heard, nodes)) != 1:
        return None
    if asks and (asks + 1) / max(turns, 1) > people_share:
        return None
    return what_is(unknown[0])


def answer_edges(word: str, thoughts) -> Counter:
    """What an answer says about ``word``, as edges of a graph of meaning.

    «Квас — это напиток» places the subject under its complement (an «is» edge, and the
    complement's attributes stay on the complement); any other thought places the word in the
    role it takes under the verb, and its attributes on it. Edges that do not touch the word
    are left out: the answer is about it.
    """
    edges: Counter = Counter()
    for thought in thoughts:
        if thought.clause_kind == "question":
            continue
        subject = next((d.argument for d in thought.dependencies if d.role == "subject"), None)
        complement = next(
            (d.argument for d in thought.dependencies if d.role == "predicate_complement"),
            None,
        )
        if thought.predicate_class == "copular" and subject is not None and (
                complement is not None and subject.head.lemma == word):
            head = complement.head
            if _pronominal(head.lemma):
                continue
            # a noun is what the word is; an adjective is how it is
            if head.part_of_speech == "noun":
                edges[word, "is", head.lemma] += 1
            elif head.part_of_speech in {"adjective", "participle"}:
                edges[word, "modifier", head.lemma] += 1
            continue
        for dependency in thought.dependencies:
            argument = dependency.argument
            if argument.head.lemma == word:
                edges[thought.predicate.lemma, dependency.role, word] += 1
                for modifier in argument.modifiers:
                    if not _pronominal(modifier.lemma):
                        edges[word, "modifier", modifier.lemma] += 1
    return edges


def _pronominal(lemma: str) -> bool:
    """«этот», «мой», «весь»: an attribute that points, it says nothing of what a thing is."""
    return _readings_all(lemma, {"Apro", "NPRO"})


def _zero_copula(thought: ClauseThought, structure: StructuredUtterance) -> bool:
    """(wide) The thought was read with an unsaid «быть» before a place, an owner or a word of
    how: no verb was written and no noun or adjective says what the subject is."""
    if thought.predicate.lemma != "быть" or any(
            t.part_of_speech == "verb" and t.lemma == "быть" for t in structure.tokens):
        return False
    complement = next((d.argument.head for d in thought.dependencies
                       if d.role == "predicate_complement"), None)
    return complement is None or complement.part_of_speech == "adverb"


def _mostly_interjection(word: ConceptLexeme) -> bool:
    """The likeliest reading of the word is a cry or a particle («спасибо», «ура»)."""
    readings = DEFAULT_MORPHOLOGY.parse_word(word.surface or word.lemma)
    return bool(readings) and readings[0].part_of_speech in {"interjection", "particle"}


def _thing(word: ConceptLexeme) -> bool:
    """A noun of the world: not a name, not a pronoun."""
    return word.part_of_speech == "noun" and not word.entity_kind and not _readings_all(
        word.lemma, {"Name", "Surn", "Patr"}) and not _pronominal(word.lemma)


def _place_word(word: ConceptLexeme) -> str:
    """How a neighbour stands in a place of an image: a name is any name, the rest itself.
    A word that may be a name («Дима», «Вера») counts as one: who did it says nothing of what
    was done with the thing."""
    return "@name" if word.entity_kind or any(
        {"Name", "Surn", "Patr"} & set(r.grammemes)
        for r in DEFAULT_MORPHOLOGY.parse_word(word.lemma)) else word.lemma


def _copula(thought):
    """(subject, complement) heads of «X — Y», or ``None``."""
    if thought.predicate_class != "copular" or thought.clause_kind == "question":
        return None
    subject = next((d.argument.head for d in thought.dependencies if d.role == "subject"), None)
    complement = next((d.argument.head for d in thought.dependencies
                       if d.role == "predicate_complement"), None)
    if subject is None or complement is None:
        return None
    return subject, complement


def thought_kinds(thoughts) -> dict:
    """What people said things are: «Сок — это напиток» → {«сок»: {«напиток»: 1}}."""
    kinds: dict = {}
    for thought in thoughts:
        pair = _copula(thought)
        if pair and not thought.negated and _thing(pair[0]) and _thing(pair[1]) and (
                pair[0].lemma != pair[1].lemma):
            kinds.setdefault(pair[0].lemma, Counter())[pair[1].lemma] += 1
    return kinds


def word_images(thoughts) -> dict:
    """The image of every noun of the world (Я7): the places it takes in what was said.

    A place is whose role the noun fills (the object of «купить»), what stands beside it in the
    same thought and in which role (beside «в магазине», beside a name), and the attributes it
    carries. What people said a thing *is* is kept apart (``thought_kinds``): an image is where a
    word stands, not what it was called. node → Counter of places."""
    images: dict = {}
    for _, head, places in _uses(thoughts):
        images.setdefault(head.lemma, Counter()).update(places)
    return images


def _uses(thoughts):
    """Each use of a noun: (which thought, the noun's lexeme, the places it takes there)."""
    for index, thought in enumerate(thoughts):
        if _copula(thought):
            continue
        verb = thought.predicate.lemma
        for dependency in thought.dependencies:
            head = dependency.argument.head
            if not _thing(head):
                continue
            places: Counter = Counter()
            places[dependency.role, "of", verb] += 1
            for other in thought.dependencies:
                if other is not dependency:
                    places[dependency.role, "beside", other.role,
                           _place_word(other.argument.head)] += 1
            for modifier in dependency.argument.modifiers:
                if not _pronominal(modifier.lemma):
                    places["modifier", "has", modifier.lemma] += 1
            yield index, head, places


@dataclass(frozen=True, slots=True)
class Sense:
    """(``DEBILGI_THOUGHT_SENSES``) One sense of a word: its image, the words that stand where
    most of its uses stand and the other senses' almost never do, and the thoughts it was
    used in."""

    word: str
    name: str
    image: Counter
    marks: tuple
    uses: tuple[int, ...]
    # the words its uses are like, each with in how many of them
    like: Counter


# a word is looked at for senses, and a sense is held, on at least this many uses (two uses
# with a habit of their own and two more to tell it from chance)
_SENSE_USES_LEAST = 4


def word_senses(thoughts) -> dict:
    """Words whose uses fall apart into senses, word → its senses, «ключ#1», «ключ#2»…; a word
    of one sense is not in it. A use is known by the other words that take its places (where
    «ключ» opens a door, «отмычка» stands; where it springs from the ground, «родник»): one
    thought is too little to show a sense by itself, but what else stands there shows what
    this use is like. Uses that would not gather as one, each part with words of its own, are
    senses (``parts_of``, the way languages are told apart); a sense's marks are those words."""
    from debilgi.language.language_clusters import parts_of

    told: dict = {}
    holders: dict = {}
    for index, head, places in _uses(thoughts):
        told.setdefault(head.lemma, []).append((index, places))
        if _place_word(head) == "@name":
            continue  # who it was says nothing of what a thing is like
        for place in places:
            holders.setdefault(place, set()).add(head.lemma)
    senses: dict = {}
    for lemma, uses in told.items():
        if len(uses) < _SENSE_USES_LEAST:
            continue
        # «beside someone» (a name, «я», «ты») says who was there, not what the thing is like
        like = [{other for place in places
                 if place[-1] != "@name" and not _pronominal(str(place[-1]))
                 for other in holders.get(place, ()) if other != lemma}
                for _, places in uses]
        roles = [{place[0] for place in places} for _, places in uses]
        parts = parts_of(like, roles)
        # a sense is held only on as many uses as a word needs to be looked at at all
        if len(parts) < 2 or min(len(part.members) for part in parts) < _SENSE_USES_LEAST:
            continue
        senses[lemma] = tuple(
            Sense(lemma, f"{lemma}#{n}", sum((uses[m][1] for m in part.members), Counter()),
                  part.marks, tuple(uses[m][0] for m in part.members),
                  Counter(w for m in part.members for w in like[m]))
            for n, part in enumerate(parts, 1))
    return senses


def sense_images(thoughts) -> dict:
    """``word_images`` with each word of several senses standing as its senses instead."""
    images = word_images(thoughts)
    for lemma, senses in word_senses(thoughts).items():
        del images[lemma]
        for sense in senses:
            images[sense.name] = sense.image
    return images


def sense_of(places: Counter, senses, images: dict) -> Sense | None:
    """Which sense a new use is in: the one whose uses are like the words that stand in this
    use's places (``images``); ``None`` when it is like none of them, or like two alike."""
    word = senses[0].word if senses else None
    like = {w for w, image in images.items()
            if w.split("#")[0] != word and any(place in image for place in places)}
    ranked = sorted(((sum(s.like[w] for w in like) / max(1, len(s.uses)), s) for s in senses),
                    key=lambda x: -x[0])
    if not ranked or ranked[0][0] == 0.0 or (len(ranked) > 1 and ranked[1][0] == ranked[0][0]):
        return None
    return ranked[0][1]


@dataclass(frozen=True, slots=True)
class ImageGuess:
    """What a word may be, from words with a like image: the kind, its share of the votes, the
    words that voted for it."""

    kind: str
    share: float
    words: tuple[str, ...]


# the decay of a current at every hop, as ``spread_activation`` has it
_WEB_DECAY = 0.78


@dataclass(frozen=True, slots=True)
class _ImageIndex:
    """What is counted once for a server's images: how telling each place is, which words
    take it, each word's weight (its telling places together), and each verb's partners in the
    other aspect."""

    images: dict
    idf: dict
    holders: dict
    weight: dict
    partners: dict


_INDEXES: dict = {}


def _index(images: dict) -> _ImageIndex:
    found = _INDEXES.get(id(images))
    if found is not None and found.images is images:
        return found
    from debilgi.language.lexical_matching import _VERBAL_PREFIXES, aspect_pair

    holders: dict = {}
    for word, image in images.items():
        for place in image:
            holders.setdefault(place, []).append(word)
    total = len(images) or 1
    # how telling a place is: a place many words take («любить X») tells little
    idf = {place: math.log(1 + total / len(words)) for place, words in holders.items()}
    weight = {word: sum(idf[place] for place in image) for word, image in images.items()}
    verbs = sorted({place[2] for place in holders if len(place) == 3 and place[1] == "of"})
    known = set(verbs)
    by_stem: dict = {}
    for verb in verbs:
        by_stem.setdefault(verb[:3], []).append(verb)
    partners = {}
    for verb in verbs:
        # a partner in the other aspect shares its first three letters, or is the verb with
        # a verbal prefix put on or taken off (``aspect_pair``); only those are asked
        near = set(by_stem.get(verb[:3], ()))
        for prefix in _VERBAL_PREFIXES:
            if prefix + verb in known:
                near.add(prefix + verb)
            if verb.startswith(prefix) and verb[len(prefix):] in known:
                near.add(verb[len(prefix):])
        partners[verb] = tuple(o for o in sorted(near) if o != verb and aspect_pair(verb, o))
    index = _ImageIndex(images, idf, holders, weight, partners)
    if len(_INDEXES) >= 4:
        _INDEXES.pop(next(iter(_INDEXES)))
    _INDEXES[id(images)] = index
    return index


def _likeness(left: Counter, right: Counter, idf: dict, left_weight=None,
              right_weight=None) -> float:
    """The share of two images' telling places that they have in common."""
    small, large = (left, right) if len(left) <= len(right) else (right, left)
    shared = sum(idf.get(k, 0.0) for k in small if k in large)
    if not shared:
        return 0.0
    if left_weight is None:
        left_weight = sum(idf.get(k, 0.0) for k in left)
    if right_weight is None:
        right_weight = sum(idf.get(k, 0.0) for k in right)
    union = left_weight + right_weight - shared
    return shared / union if union else 0.0


def _with_aspect_partners(places: Counter, index: _ImageIndex) -> Counter:
    """The places of a word with each verb's partner in the other aspect added: «заварил X»
    stands where «заваривает X» stands («заварить»/«заваривать»), as one verb."""
    from debilgi.language.lexical_matching import aspect_pair

    widened = Counter(places)
    for place, count in places.items():
        if len(place) == 3 and place[1] == "of":
            verb = place[2]
            known = index.partners.get(verb)
            if known is None:  # a verb no word of the server stood with
                known = tuple(other for other in index.partners
                              if other[:3] == verb[:3] and aspect_pair(verb, other))
            for partner in known:
                widened[place[0], "of", partner] += count
    return widened


def _alike_to(places: Counter, index: _ImageIndex, exclude, weight=None) -> dict:
    """Words that take at least one of the places, with how alike they are."""
    weight = sum(index.idf.get(k, 0.0) for k in places) if weight is None else weight
    candidates = set()
    for place in places:
        candidates.update(index.holders.get(place, ()))
    found = {}
    for word in candidates:
        if word in exclude:
            continue
        score = _likeness(places, index.images[word], index.idf, weight, index.weight[word])
        if score > 0:
            found[word] = score
    return found


def alike_words(places: Counter, images: dict, *, exclude=(), web=True) -> dict:
    """Words whose image is like ``places`` (Я7), each with how alike, by a web of two hops.

    First the words that take the same places; then, through each of them, the words like it,
    the current weaker at the second hop (``_WEB_DECAY``): a word met only beside «в магазине»
    reaches «сок» through «чай», which stood beside both. The strongest current to a word
    counts. Only words that share a place are looked at. word → likeness in [0, 1]."""
    index = _index(images)
    places = _with_aspect_partners(places, index)
    first = _alike_to(places, index, exclude)
    found = dict(first)
    if web:
        for word, score in sorted(first.items(), key=lambda item: -item[1])[:8]:
            near = _alike_to(images[word], index, set(exclude) | {word}, index.weight[word])
            for other, likeness in near.items():
                current = score * _WEB_DECAY * likeness
                if current > found.get(other, 0.0):
                    found[other] = current
    return found


def image_guess(places: Counter, images: dict, kinds: dict, *, exclude=(),
                web=True) -> ImageGuess | None:
    """What a word may be, from what people said the words with a like image are (Я7).

    Every word more alike than the average word people said something of votes with its
    likeness: for what people said it is, or, for a word nobody said anything of, for what its
    own image says it may be (a bridge, part of the web: «какао» is drunk like «сок»), or else
    for «not known». The guess is taken only when one kind holds more than half of all the
    votes, «not known» among them, and still holds more than all the others without its
    strongest word: one word alike is chance, a word like everything (only ever «loved») is like
    nothing, and words that are themselves unknown do not make it known. Otherwise ``None``:
    the word is to be asked about. Off (``DEBILGI_THOUGHT_IMAGE``): ``None``."""
    from debilgi.config import thought_image_enabled

    if not thought_image_enabled() or not places:
        return None
    found = _vote(places, images, kinds, frozenset(exclude), web=web, bridges=web)
    if found is None and _concepts():
        # (Я8) no vote holds, but the word is one of a group the agent holds as its own concept,
        # and people named that group by one of its members: the name is the group's
        found = _group_kind(places, images, kinds, frozenset(exclude))
    return found


@dataclass(frozen=True, slots=True)
class UnnamedConcept:
    """A concept of the agent's own, with no word for it (Я8): words that stand in the same
    places as one another, all of them. ``places``: each place with how many members hold it;
    ``core``: the places every member holds, which is what the concept is; ``concept_id``:
    named by that structure, not by any word."""

    concept_id: str
    members: tuple[str, ...]
    core: tuple
    places: tuple


def _near(word: str, images: dict) -> set:
    """The words alike to ``word`` at least half as much as the most alike one (first hop): a
    word that shares most places is near, one that shares a stray place is not, however few
    other words there are to average over."""
    alike = alike_words(images[word], images, exclude={word}, web=False)
    if not alike:
        return set()
    best = max(alike.values())
    return {w for w, score in alike.items() if score >= best / 2}


def _concept_of(members, images) -> UnnamedConcept | None:
    held = Counter(place for m in members for place in set(images[m]))
    core = tuple(sorted(p for p, n in held.items() if n == len(members)))
    if len(core) < 2:
        return None
    concept_id = "понятие:" + hashlib.sha256(repr(core).encode()).hexdigest()[:8]
    return UnnamedConcept(concept_id, tuple(sorted(members)), core,
                          tuple(sorted(held.items(), key=lambda i: (-i[1], i[0]))))


def concept_around(word: str, images: dict, *, least: int = 3) -> UnnamedConcept | None:
    """The concept of its own the agent holds ``word`` in (Я8), or ``None``: the words near it
    that are near it back and near one another, at least ``least`` with it, sharing two places
    at least. Read only around the word, so it costs a few lookups, not the whole vocabulary."""
    if word not in images:
        return None
    near = {word: _near(word, images)}
    for other in near[word]:
        near[other] = _near(other, images)
    group = {word}
    for other in sorted(near[word], key=lambda o: (-len(near[o]), o)):
        if word in near[other] and all(other in near[m] and m in near[other]
                                       for m in group if m != word):
            group.add(other)
    return _concept_of(group, images) if len(group) >= least else None


def unnamed_concepts(images: dict, *, least: int = 3) -> tuple[UnnamedConcept, ...]:
    """The groups of words the agent holds as concepts of its own (Я8), named or not.

    Two words are near when each is, for the other, more alike than the average word alike to
    it (``alike_words``, first hop only). A group is a set of at least ``least`` words all near
    one another and sharing two places at least: a word alike to only some of them (a «гук»
    that lives in no burrow) is not in it. Nothing is written: the groups are read from the
    images each time, and grow or split as the images do. Reads the whole vocabulary: for one
    word, ``concept_around``."""
    found: dict = {}
    for word in sorted(images):
        concept = concept_around(word, images, least=least)
        if concept is not None and not any(set(concept.members) <= set(c.members)
                                           for c in found.values()):
            found = {k: c for k, c in found.items()
                     if not set(c.members) <= set(concept.members)}
            found[concept.concept_id] = concept
    return tuple(found.values())


def _group_kind(places, images, kinds, exclude) -> ImageGuess | None:
    """The kind people gave the members of the one group the word belongs to, when they gave
    one and only one kind and no member of the group is said to be something else."""
    word = next((w for w, image in images.items() if image == places and w in exclude), None)
    if word is None:
        return None
    concept = concept_around(word, images)
    if concept is not None:
        said = Counter()
        for member in concept.members:
            if member != word:
                said.update(kinds.get(member, Counter()))
        if len(said) == 1:
            kind = next(iter(said))
            told = tuple(m for m in concept.members if kind in kinds.get(m, ()))
            return ImageGuess(kind, round(len(told) / len(concept.members), 3), told)
    return None


def _vote(places, images, kinds, exclude, *, web, bridges) -> ImageGuess | None:
    alike = alike_words(places, images, exclude=exclude, web=web)
    if not alike:
        return None
    # only words more alike than the average word people said something of vote: the long
    # tail of words that share a name beside them or a «покупать» is everyone, and everyone
    # is no one
    said_of = [score for word, score in alike.items() if kinds.get(word)] or list(alike.values())
    floor = sum(said_of) / len(said_of)
    votes: Counter = Counter()
    voters: dict = {}
    for word, score in sorted(alike.items(), key=lambda item: -item[1]):
        if score <= floor:
            continue
        said = kinds.get(word)
        if not said:
            own = _vote(images[word], images, kinds, exclude | {word}, web=False,
                        bridges=False) if bridges else None
            said = Counter({own.kind if own is not None else None: 1})
        total = sum(said.values())
        for kind, count in said.items():
            if kind in exclude:
                continue
            vote = score * count / total
            votes[kind] += vote
            voters.setdefault(kind, {})[word] = vote
    known = [(kind, vote) for kind, vote in votes.most_common() if kind is not None]
    if not known:
        return None
    kind, best = known[0]
    everyone = sum(votes.values())
    # the majority must hold without its strongest word: a guess one word carries is that
    # word's, not the image's
    without = best - max(voters[kind].values())
    if best / everyone <= 0.5 or without <= everyone - best:
        return None
    return ImageGuess(kind, round(best / everyone, 3), tuple(sorted(voters[kind])))


@dataclass
class Hearsay:
    """Edges people told the agent in answers (Я6): hypotheses, each with the people who said it.

    One author is one voice; an edge is confirmed only when two different people said it.
    Nothing here is written anywhere: the caller decides what to keep.
    """

    voices: dict = None

    def __post_init__(self):
        if self.voices is None:
            self.voices = {}

    def hear(self, author: str, edges: Counter) -> None:
        for edge in edges:
            self.voices.setdefault(edge, set()).add(author)

    def edges(self) -> Counter:
        return Counter({edge: len(people) for edge, people in self.voices.items()})

    def confirmed(self) -> frozenset:
        return frozenset(edge for edge, people in self.voices.items() if len(people) >= 2)

    def placed(self, word: str, nodes) -> bool:
        """The word now stands next to a node the agent already had."""
        return any(word in (head, dependent) and ({head, dependent} - {word}) & set(nodes)
                   for head, _role, dependent in self.voices)


@by_voice(2048)
@told_apart
def parse_proposition(
    text: str | StructuredUtterance,
    *,
    perspective: str = "user",
    fallback_subject: ConceptArgument | None = None,
    allow_question: bool = False,
    future_auxiliary: bool = False,
    possessive_deixis: bool = False,
    irrealis: bool = False,
    tree: bool = False,
    evaluation: bool = False,
    definition: bool = False,
    action_object: bool = False,
    language: bool = False,
    possessors: bool = False,
) -> ClauseThought | None:
    """Parse a complete simple proposition, including zero copula and modality.

    ``future_auxiliary`` reads «буду/будешь + infinitive» as the infinitive's
    future event. It is opt-in so that existing daytime readers are unchanged.
    ``possessive_deixis`` also turns the possessives of the speaker into those of the
    addressee («мой»→«твой») when a clause is retold; plural possessives stay (inclusive
    «наш» needs a context signal). Fact keys use the default (off). ``irrealis`` accepts the
    particle «бы» and marks the predicate ``mood=conditional`` (the 4.22 mood feature) instead
    of refusing the clause; only the retelling of the agent's own limit uses it.
    ``tree`` (stage 4.24, opt-in) keeps the attachments the default reading flattens: «как X»
    (X not in the asked slot) becomes a ``comparison`` dependency, and the arguments that stand
    behind the infinitive of a modal get ``head="action_complement"`` (their governor is the
    embedded verb, not the modal). Facts and every other reader keep the default.
    ``evaluation`` / ``definition`` (stage 4.37, opt-in, only with ``DEBILGI_THOUGHT_CONTENT``)
    first try ``evaluative_reading``: the short adjective («прав»), the evaluative adjective of a
    predicate noun, the comparison («лучше собак») and the definition «X — это Y».
    ``language`` (``read_thought`` only, ``DEBILGI_THOUGHT_LANGUAGE``): those opt-ins of the
    thought-content stages apply without ``DEBILGI_THOUGHT_CONTENT``, and a zero-copula clause
    may predicate a noun («я студент», «ты интересный человек»).
    ``possessors`` (``read_thought`` only, ``DEBILGI_THOUGHT_INFERENCE``): a genitive noun right
    after a noun is that noun's possessor, kept as its postmodifier («брат Оли», «мама Пети»),
    not an object of the verb or a second predicate noun.
    """
    structure = (
        text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(text)
    )
    text = structure.text
    if structure.corrections or any(
        reason != "fragment" or fallback_subject is None
        for c in structure.clauses
        for reason in c.unsupported
    ):
        return None
    if len(structure.clauses) != 1 or structure.clause_links:
        return None
    c = structure.clauses[0]
    tokens = structure.tokens
    owned = _possessors(tokens, c) if possessors else {}
    held = {j for run in owned.values() for j in run}
    if (
        not tokens
        or (("?" in text or c.clause_kind == "question") and not allow_question)
        # («Петя и Оля не пришли»: with one named who does it, it is no request; another reads it)
        or c.clause_kind == "command" and (not language or c.subject_indices or not _only_asked(
            tokens, c))
    ):
        return None
    from debilgi.config import thought_content_enabled, thought_parts_enabled

    unsupported = _UNSUPPORTED - {"бы"} if irrealis else _UNSUPPORTED
    if thought_parts_enabled() and re.search(r"(?i)\bскорее\s+всего\b", structure.text):
        return None  # a guess is no fact; the thought reader reads it as one («скорее всего»)
    if any(_told_of_doing(t, tokens, after) for t, after in zip(tokens, tokens[1:], strict=False)
           if t.lemma == "только" and after.part_of_speech == "verb"):
        unsupported = unsupported - {"только"}
    # «остался только Витя»: the one who does it, and no one else
    sole = next((t.index for t, after in zip(tokens, tokens[1:], strict=False)
                 if t.lemma == "только" and c.subject_indices == (after.index,)
                 and c.predicate_index is not None and (
                     # («был красный, только он сломался», «только я опоздал»: it says «but»)
                     c.predicate_index < t.index or t.index == 0
                     and after.part_of_speech != "pronoun")), None) if (
                     thought_parts_enabled() and "?" not in text) else None
    if sole is not None and sum(t.lemma == "только" for t in tokens) == 1:
        unsupported = unsupported - {"только"}
    # («Когда Оля купила билеты?»: the word that asks opens no other clause)
    asks_when = c.question_target_index if (
        allow_question and "?" in text and thought_parts_enabled()) else None
    if any(t.lemma in unsupported and not (t.lemma == "когда" and t.index == asks_when)
           or t.surface in {"«", "»", '"'} for t in tokens):
        return None

    if (evaluation or definition) and (thought_content_enabled() or language):
        from debilgi.language.evaluative_reading import read_evaluative

        read = read_evaluative(
            structure, perspective=perspective, possessive_deixis=possessive_deixis,
            evaluation=evaluation, definition=definition, allow_question=allow_question,
            fallback_subject=fallback_subject,
        )
        if read is not None:
            return read
    # a verb the structure reads as a pragmatic marker («значит», «смотри») is not the predicate
    # (4.35, flag only): «ты значит честный?» is the question «ты честный?»
    marker_free = thought_content_enabled() or language
    finite = [t for t in tokens if t.part_of_speech == "verb" and "VERB" in t.grammemes
              and not (marker_free and t.semantic_role == "pragmatic_marker")]
    if len(finite) > 1:
        return None
    predicate = finite[0] if finite else needed_of_none(c, tokens) if language else None
    auxiliary = None
    if future_auxiliary and predicate is not None and predicate.lemma == "быть":
        actions = [t for t in tokens if "INFN" in t.grammemes and t.lemma != "быть"]
        if len(actions) == 1 and dict(predicate.grammatical_features).get("tense") == "future":
            auxiliary, predicate = predicate, actions[0]
    person_source = auxiliary or predicate
    subjects = [
        tokens[i]
        for i in c.subject_indices
        if tokens[i].part_of_speech in {"noun", "pronoun"} and tokens[i].lemma not in {"кто", "что"}
        and i not in held
    ]
    from debilgi.config import thought_roles_enabled, thought_whole_line_enabled

    asked_doer = None
    if (thought_roles_enabled() and not subjects and c.question_target_index is not None
            and tokens[c.question_target_index].lemma in {"кто", "что"}
            and dict(tokens[c.question_target_index].grammatical_features).get("case") in {
                None, "nominative"}
            # («что отменят?»: who or what does it is asked of one)
            and not (thought_parts_enabled() and person_source is not None and dict(
                person_source.grammatical_features).get("number") == "plural")
            and (person_source is None or dict(person_source.grammatical_features).get(
                "person") in {None, "third"})
            # («что удалось поймать?»: it asks what was done to, no one does it)
            and not (language and tokens[c.question_target_index].lemma == "что" and any(
                "INFN" in t.grammemes for t in tokens) and of_none(person_source, c, tokens))):
        # (roles) «кто пьёт кофе?», «кто живёт в Москве?»: the analyzer saw no subject, and the
        # asked word in the nominative is the doer asked about; a noun it saw as the object
        # («кофе», which reads nominative too) is not taken for the doer. A verb of the first
        # or second person has its doer in itself («что делаешь?»: ты)
        asked_doer = tokens[c.question_target_index]
    if not subjects:
        subjects = [
            t
            for t in tokens
            if t.part_of_speech in {"noun", "pronoun"}
            and dict(t.grammatical_features).get("case") == "nominative"
            and t.lemma not in {"это", "что", "кто"} and t.index not in held
            and not (asked_doer is not None and t.index in c.direct_object_indices)
        ]
    if not subjects and asked_doer is not None:
        subjects = [asked_doer]
    if language and not subjects:
        # (fragments) «у меня есть 3 брата», «мне 27 лет»: a word counted by a number before it
        # takes the case the number asks for, never the nominative; it is still the subject
        subjects = _counted_subject(tokens, held) or _counted_doer(tokens, held, person_source)
        if subjects and thought_parts_enabled() and person_source is not None and dict(
                person_source.grammatical_features).get("gender") in {"masculine", "feminine"}:
            # («потом нашёл 3 яблока»: so many of them agree with no «он нашёл»)
            subjects = []
    if possessors and not subjects and person_source is not None and dict(
            person_source.grammatical_features).get("person") == "third":
        # (inference) «Где живёт мать Кости?», «Что любит дочь Вани?»: with no subject, the one
        # object noun whose form is also a nominative agreeing with the verb is the subject
        number = dict(person_source.grammatical_features).get("number")

        def agreeing(indices):
            return [tokens[i] for i in indices
                    if tokens[i].part_of_speech == "noun" and i not in held and any(
                        r.lemma == tokens[i].lemma and r.features().get("case") == "nominative"
                        and r.features().get("number") in {None, number}
                        for r in DEFAULT_MORPHOLOGY.parse_word(tokens[i].surface))]

        # a noun the structure left with no place comes first: the object's place is taken
        # («Дочь Димы любит футбол?»)
        for promoted in (agreeing([t.index for t in tokens
                                   if t.semantic_role == "unassigned_content"]),
                         # («Удаляет элемент»: told of a doing to something, the one thing there
                         # is what it is done to; «Что любит дочь?» asks for that thing)
                         () if thought_parts_enabled() and c.question_target_index is None
                         and "tran" in person_source.grammemes
                         else agreeing(c.direct_object_indices)):
            if len(promoted) == 1:
                subjects = promoted
                break
    demoted: tuple[int, ...] = ()
    if (language and len(subjects) == 1 and subjects[0].part_of_speech == "noun"
            and person_source is not None and not c.direct_object_indices
            and dict(person_source.grammatical_features).get("person") in {"first", "second"}
            # («Блин, читаю»: what stands before a comma is not the verb's)
            and not (thought_whole_line_enabled() and any(
                t.surface == "," for t in tokens[subjects[0].index:person_source.index]))
            and any(r.lemma == subjects[0].lemma and r.features().get("case") == "accusative"
                    for r in DEFAULT_MORPHOLOGY.parse_word(subjects[0].surface))):
        # «Любишь театр?»: a verb of the first or second person does not agree with a noun, so
        # the noun is its accusative object and the person of the verb is the subject
        demoted, subjects = (subjects[0].index,), []
    if (language and len(subjects) == 1 and person_source is not None
            and subjects[0].part_of_speech == "noun" and person_source.lemma != "быть"
            # («два кота спят»: it agrees with how many there are)
            and not _counted_subject(tokens[:subjects[0].index + 1], held)
            and dict(person_source.grammatical_features).get("number")
            and dict(subjects[0].grammatical_features).get("number")
            and dict(person_source.grammatical_features)["number"]
            != dict(subjects[0].grammatical_features)["number"]):
        # «Меня зовут Влад»: a verb that does not agree in number with the noun does not have
        # it for its subject; no thought is better than «Влад зовёт тебя». The «есть» of having
        # does not change with number («у тебя есть друзья?»)
        return None
    if predicate is not None and predicate.part_of_speech == "predicate":
        subjects = []  # «хлопать надо двумя руками»: nothing there does the needing
        if language and needed_of_none(c, tokens) and (
                brought := what_to_do_it_to(c, tokens)) is not None:
            demoted = (brought,)  # («окно можно открыть»)
    if language and len(subjects) == 1 and not c.direct_object_indices and done_to_by_none(
            subjects[0], person_source, tokens):
        # («масло класть не понадобится»: it is what is put, and nobody does the needing)
        demoted, subjects = (subjects[0].index,), []
    if len(subjects) > 1:
        return None
    objects = tuple(c.direct_object_indices)
    placed = held | {t.index for t in subjects}
    if possessors and objects and all(i in placed for i in objects):
        # (inference) «Работает ли сестра Олега врачом?», «Любит ли дочь Светы музыку?»: the
        # object the structure saw was the possessor or became the subject; the one noun left
        # with no place takes the object's place
        left = [t.index for t in tokens if t.part_of_speech == "noun" and t.index not in placed
                and t.semantic_role == "unassigned_content"]
        if len(left) == 1:
            objects = tuple(left)
    if (possessors and not thought_whole_line_enabled()  # there form is never silent alone
            and len(subjects) == 1 and len(objects) == 1
            and tokens[objects[0]].part_of_speech == "noun"
            and objects[0] < subjects[0].index
            and subjects[0].part_of_speech == "noun" and all(
                {"nominative", "accusative"} <= {r.features().get("case")
                                                 for r in DEFAULT_MORPHOLOGY.parse_word(
                                                     tokens[i].surface)
                                                 if r.lemma == tokens[i].lemma}
                for i in (subjects[0].index, objects[0]))):
        # (inference) «Любит ли дочь Вани чай?»: where both nouns read as either case, the one
        # standing first is the subject (the order a Russian clause takes when form is silent)
        subjects, objects, demoted = [tokens[objects[0]]], (), (subjects[0].index,)
    told_of_doing = {t.index: told for t in tokens
                     if (told := _told_of_doing(t, tokens, predicate)) is not None}
    used = {j for i, told in told_of_doing.items()
            for j in ((i, i + 1) if " " in told.surface else (i,))}
    if subjects:
        subject_token = subjects[0]
        subject_lexeme = _lexeme(subject_token, perspective, possessive_deixis)
        if language and dict(subject_lexeme.features).get("case") not in {None, "nominative"}:
            # «Как дела?»: the subject is the nominative reading of its word («дела» plural), not
            # the first one the dictionary lists (genitive singular)
            nominative = next((r for r in DEFAULT_MORPHOLOGY.parse_word(subject_token.surface)
                               if r.lemma == subject_lexeme.lemma
                               and r.features().get("case") == "nominative"), None)
            if nominative is not None:
                subject_lexeme = replace(subject_lexeme,
                                         features=tuple(sorted(nominative.features().items())))
        subject = ConceptArgument(subject_lexeme, grammatical_case="nominative",
                                  postmodifiers=_possessor_lexemes(tokens, owned,
                                                                   subject_token.index))
        used.update((subject_token.index, *owned.get(subject_token.index, ())))
        if sole is not None and subject_token.index == sole + 1:
            subject = replace(subject, modifiers=(
                ConceptLexeme("только", "только", "particle"), *subject.modifiers))
            used.add(sole)
        if (
            person_source
            and dict(person_source.grammatical_features).get("person") in {"first", "second"}
            and subject_token.part_of_speech != "pronoun"
        ):
            return None
    elif (unnamed := _unnamed_doer(person_source, c, tokens)) is not None and (
            fallback_subject is None or not may_do(fallback_subject, person_source)
            or fallback_subject.head.entity_kind == "semantic_variable"
            # («дети заболеют, матч отменят»: what is done to stands first, so another tells)
            or any(i < person_source.index for i in (
                *c.direct_object_indices, *c.indirect_object_indices))):
        subject = unnamed
    elif language and of_none(person_source, c, tokens):
        subject = None  # «мне пришлось уйти»: nobody does it, it befalls one
    elif fallback_subject and may_do(fallback_subject, person_source) and not (
            _so_around(person_source, tokens) or _none_there(
                fallback_subject, person_source, tokens)):
        subject = fallback_subject
    elif person_source and (dict(person_source.grammatical_features).get("person") in {
        "first", "second"
    } or language and dict(person_source.grammatical_features).get("mood") in {
        "imperative", "impr"} or (language and _past_own(person_source) and not _past_subject_said(
            dict(person_source.grammatical_features).get("gender"), tokens))):
        features = dict(person_source.grammatical_features)
        if "person" not in features:
            # (fragments) a past verb carries no person: without a subject it is the speaker's
            # own («в двух местах сломала ногу»), and in a question the hearer's («видел?»)
            asking = "?" in text
            # («Открой файл»: what is asked is asked of the one spoken to)
            features["person"] = "second" if asking or features.get("mood") in {
                "imperative", "impr"} else "first"
        personal = deictic_person(features.get("person"), features.get("number"))
        asked_of = language and features.get("mood") in {"imperative", "impr"}
        if asked_of:
            # («Найдите значение», «Реши задачу»: it is asked of the one spoken to, however many
            # the form says, and «Вася, закрой дверь» of Вася)
            personal = "ты"
        if not personal:
            return None
        personal = _toward_speaker(personal, perspective)
        # (language) the person a verb carries is the same nominative subject a pronoun gives:
        # «Чем занимаетесь?» and «Чем вы занимаетесь?» are one thought
        person_features = (("case", "nominative"),
                           ("number", "plural" if personal in {"мы", "вы"} else "singular"),
                           ("person", "first" if personal in {"я", "мы"} else "second"))
        subject = ConceptArgument(
            ConceptLexeme(personal, personal, "pronoun", person_features if language else ()),
            grammatical_case="nominative" if language else None)
        called = [tokens[i] for i in c.vocative_indices if tokens[i].part_of_speech in {
            "noun", "proper_noun"}] if asked_of else []
        if called:
            subject = ConceptArgument(_lexeme(called[0], perspective, possessive_deixis),
                                      grammatical_case="nominative")
            used.update(c.vocative_indices)
    else:
        return None
    dependencies = [SemanticDependency("subject", subject)] if subject is not None else []
    if auxiliary is not None:
        used.update((auxiliary.index, predicate.index))
        predicate_lexeme = replace(
            _lexeme(predicate, perspective, possessive_deixis), features=(("tense", "future"),)
        )
        predicate_class = "modal" if predicate.lemma in _MODALS else "lexical"
    elif predicate:
        used.add(predicate.index)
        predicate_lexeme = _lexeme(predicate, perspective, possessive_deixis)
        predicate_class = "modal" if predicate.lemma in _MODALS else "lexical"
    else:
        predicate_lexeme = ConceptLexeme("быть", "быть", "verb", (("tense", "present"),))
        predicate_class = "copular"
    infinitives = [t for t in tokens if "INFN" in t.grammemes and t.index not in used]
    action_index: int | None = None
    # Negation of the embedded action isn't negation of ability/desire.
    # Keep unsupported nested scope out of the graph rather than changing it.
    if predicate and any(t.lemma == "не" and t.index > predicate.index for t in tokens):
        return None
    if predicate_class == "copular":
        if any(t.lemma != "быть" for t in infinitives):
            return None
        used.update(t.index for t in infinitives)
    elif predicate_class == "modal" or (
        # (4.41, opt-in, flag only) the object of a question retold by the agent is kept:
        # «ты любишь спать?» asks about «спать», whatever the verb that governs the infinitive
        action_object and marker_free and predicate is not None and len(infinitives) == 1
    ) or (
        # (roles) any verb that governs an action («пытаюсь бросить курить»): the action is what
        # it is about; a second infinitive right after the first is the first one's own object
        _roles_reading() and predicate is not None and infinitives
        and "?" not in text and c.clause_kind == "statement" and predicate.lemma != "быть"
        and infinitives[0].index > predicate.index and (
            len(infinitives) == 1 or len(infinitives) == 2
            and infinitives[1].index == infinitives[0].index + 1)
    ):
        if len(infinitives) != 1 and not (_roles_reading() and len(infinitives) == 2):
            return None
        predicate_class = "modal"
        action = infinitives[0]
        dependencies.append(
            SemanticDependency(
                "action_complement",
                ConceptArgument(_lexeme(action, perspective, possessive_deixis)),
            )
        )
        used.add(action.index)
        action_index = action.index
        if len(infinitives) == 2:
            inner = infinitives[1]
            dependencies.append(SemanticDependency(
                "direct_object", ConceptArgument(ConceptLexeme(
                    inner.lemma, inner.lemma, "verb", (("mood", "infinitive"),))),
                head="action_complement"))
            used.add(inner.index)
    elif infinitives:
        return None
    positions: dict[str, int] = {}

    def argument(indices: tuple[int, ...], role: str, preposition: str | None = None) -> bool:
        indices = tuple(i for i in indices if i not in used and i not in held)
        if not indices:
            return True
        heads = [
            tokens[i] for i in indices if tokens[i].part_of_speech in {"noun", "pronoun", "number"}
        ]
        counted = len(heads) == 2 and preposition is not None and heads[0].part_of_speech == (
            "number") and heads[1].index == heads[0].index + 1 and heads.pop(0)
        if len(heads) != 1:
            return False
        head = heads[0]
        modifiers = [tokens[i] for i in indices if i != head.index]
        before = head.index - 1
        while before >= 0 and tokens[before].part_of_speech == "adjective" and before not in used:
            if tokens[before] not in modifiers:
                modifiers.append(tokens[before])
            before -= 1
        if any(t.part_of_speech != "adjective" for t in modifiers if t is not counted):
            return False
        dependencies.append(
            SemanticDependency(
                role,
                ConceptArgument(
                    _lexeme(head, perspective, possessive_deixis),
                    tuple(_lexeme(t, perspective, possessive_deixis) for t in modifiers),
                    preposition=preposition,
                    grammatical_case=dict(head.grammatical_features).get("case"),
                    postmodifiers=_possessor_lexemes(tokens, owned, head.index),
                ),
            )
        )
        used.update((head.index, *(t.index for t in modifiers), *owned.get(head.index, ())))
        positions[role] = head.index
        return True

    if tree:
        likeness = _likeness_indices(tokens, used)
        if likeness is not None and predicate_class == "lexical" and predicate is not None:
            # A transitive verb with no object of its own («знаешь как дела») takes «как …» as
            # what it is told or asked, not as a standard of comparison.
            reading = DEFAULT_MORPHOLOGY.best(predicate.lemma)
            if (
                reading is not None
                and reading.features().get("transitivity") == "transitive"
                and not [i for i in c.direct_object_indices if i not in likeness[1]]
            ):
                likeness = None
        if likeness is not None:
            marker_index, phrase = likeness
            if not argument(phrase, "comparison"):
                return None
            used.add(marker_index)
            last = dependencies[-1]
            dependencies[-1] = SemanticDependency(
                "comparison",
                replace(
                    last.argument, preposition=tokens[marker_index].lemma,
                    grammatical_case="nominative",
                ),
                head="action_complement" if action_index is not None else None,
            )
    for indices, role in (
        (objects or demoted, "direct_object"),
        (c.indirect_object_indices, "indirect_object"),
    ):
        if not argument(indices, role):
            return None
    at = next((i for i, d in enumerate(dependencies) if d.role == "direct_object"), None)
    if demoted and at is not None:
        # (a demoted subject that found no object place: nothing to mark; the line reads on)
        dependencies[at] = replace(dependencies[at], argument=replace(
            dependencies[at].argument, grammatical_case="accusative"))
    for complement in c.complements:
        prep = tokens[complement.preposition_index]
        if not argument(
            complement.object_indices,
            "location" if complement.role.startswith("location") else "topic",
            prep.lemma,
        ):
            return None
        used.add(prep.index)
    nominal = [i for i in c.predicate_complement_indices
               if i not in used and tokens[i].part_of_speech == "noun"]
    # «я студент»: the predicate noun with its adjectives is what the subject is
    if language and predicate_class == "copular" and nominal and not argument(
            tuple(c.predicate_complement_indices), "predicate_complement"):
        return None
    from debilgi.config import thought_roles_enabled

    if (language or thought_roles_enabled()) and subjects:
        # (``DEBILGI_THOUGHT_ROLES``: also in what is kept as a fact, asked «какой?» the
        # subject's own word answers it: «мне не нравится моя работа»)
        # «Как твои дела?»: a word that only modifies the subject (an «amod» arc to it and no
        # copular arc of its own) belongs to the subject, not to what is said about it
        head_index = subjects[0].index
        copular = {a.dependent_index for a in structure.dependencies
                   if a.relation == "copular_complement"}
        attached = [t for t in tokens if t.index not in used and t.index not in copular
                    and t.part_of_speech == "adjective" and any(
                        a.head_index == head_index and a.dependent_index == t.index
                        and a.relation == "amod" for a in structure.dependencies)
                    # (roles, outside the thought reader) only a content word standing before
                    # a noun subject: «моя работа», never «такое» in «что такое плед?» or the
                    # «сам» of «сам ты тупой»
                    and (language or (subjects[0].part_of_speech == "noun"
                                      and t.index < head_index
                                      and t.semantic_role == "unassigned_content"))]
        if attached:
            at = next(i for i, d in enumerate(dependencies) if d.role == "subject")
            subject_argument = dependencies[at].argument
            dependencies[at] = replace(dependencies[at], argument=replace(
                subject_argument, modifiers=(*subject_argument.modifiers, *(
                    _lexeme(t, perspective, possessive_deixis) for t in attached))))
            used.update(t.index for t in attached)
    dependencies.extend(SemanticDependency("manner", ConceptArgument(told))
                        for told in told_of_doing.values())
    properties = [
        t for t in tokens if t.index not in used and t.part_of_speech in {"adjective", "participle"}
    ]
    if properties:
        copular_action = any(
            d.role == "action_complement" and d.argument.head.lemma == "быть" for d in dependencies
        )
        # «ты был прав?»: what one was is told as what one is
        was = thought_parts_enabled() and predicate is not None and predicate.lemma == "быть" and (
            len(subjects) == 1)
        if len(properties) != 1 or (predicate_class != "copular" and not copular_action
                                    and not was):
            if not _named_by_quality(properties, tokens, predicate, dependencies):
                return None
            named = _lexeme(properties[0], perspective, possessive_deixis)
            dependencies.append(SemanticDependency("direct_object", ConceptArgument(replace(
                named, features=tuple(sorted({**dict(named.features), "indeclinable": "true",
                                              "case": "accusative"}.items()))),
                grammatical_case="accusative")))
            used.add(properties[0].index)
            properties = []
    if properties:
        prop = properties[0]
        dependencies.append(
            SemanticDependency(
                "predicate_complement",
                ConceptArgument(
                    _lexeme(prop, perspective, possessive_deixis),
                    grammatical_case="nominative"
                    if predicate_class == "copular" or was
                    else "instrumental",
                ),
            )
        )
        used.add(prop.index)
        if was:
            predicate_class = "copular"
    asked_manner = (language and allow_question and c.question_target_index is not None
                    and tokens[c.question_target_index].lemma == "как")
    if language and allow_question and c.question_target_index is not None and not asked_manner:
        from debilgi.config import thought_fragments_enabled

        # (fragments) «Ты откуда?», «Вы где?»: the zero copula asks where the person is
        asked_manner = thought_fragments_enabled() and _ASKED_ADVERB_ROLE.get(
            tokens[c.question_target_index].lemma) == "location"
    if predicate_class == "copular" and not properties and "predicate_complement" not in positions \
            and not asked_manner:  # (language) «Как дела?» asks how the subject is
        from debilgi.config import thought_wide_enabled

        wide = thought_wide_enabled()
        if wide and _mostly_interjection(subject.head):
            return None  # «Спасибо за беседу»: a word most often said as a cry is no subject
        said = [tokens[i] for i in c.predicate_complement_indices if i not in used]
        if wide and len(said) == 1 and said[0].part_of_speech == "adverb" and not any(
                d.argument.preposition for d in dependencies):
            # (wide) «Я замужем», «Ты дома?»: the zero copula before a word that says how or
            # where the subject is, the word its complement
            dependencies.append(SemanticDependency("predicate_complement", ConceptArgument(
                _lexeme(said[0], perspective, possessive_deixis))))
            used.add(said[0].index)
            positions["predicate_complement"] = said[0].index
        elif not (wide and any(d.argument.preposition for d in dependencies)):
            return None
        elif any(d.argument.preposition == "у" for d in dependencies):
            # (wide) «у меня кот»: a zero copula before an owner is the «есть» of having that
            # was not said, the same thought as «у меня есть кот»
            predicate_class = "lexical"
        elif subject.head.part_of_speech == "pronoun" or subject.head.entity_kind or any(
                {"Name", "Surn", "Patr"} & set(r.grammemes)
                for r in DEFAULT_MORPHOLOGY.parse_word(subject.head.lemma)):
            # (wide) «я из России», «Петя в Туле»: the zero copula before a place stays one.
            # Only for a person named or pointed at: «островок на башке» is a thing named
            # with its place, not a thought about where it is
            pass
        else:
            return None
    for token in tokens:
        if token.index in used or not token.surface[:1].isalnum():
            continue
        if allow_question and token.semantic_role == "question_target":
            continue
        if (with_degree := _how_far(token, tokens, dependencies)) is not None:
            dependencies = with_degree
        elif token.part_of_speech == "adverb" and token.semantic_role == "unassigned_content":
            from debilgi.language.whole_line import adverb_role

            dependencies.append(SemanticDependency(
                adverb_role(token.surface, dependencies),
                ConceptArgument(_lexeme(token, perspective, possessive_deixis))))
        elif token.lemma == "не" or token.semantic_role in {"function_word", "pragmatic_marker"}:
            continue
        elif (counted := _counted(token, tokens, dependencies)) is not None:
            dependencies = counted
        elif _so_many_of_those(token, tokens, predicate_lexeme, dependencies):
            dependencies.append(SemanticDependency("direct_object", ConceptArgument(
                _lexeme(token, perspective, possessive_deixis))))
        else:
            return None
    if tree and action_index is not None:
        dependencies = [
            replace(dep, head="action_complement")
            if dep.head is None and dep.role in _EMBEDDED_ROLES
            and positions.get(dep.role, -1) > action_index
            else dep
            for dep in dependencies
        ]
    if irrealis and any(t.lemma == "бы" for t in tokens):
        predicate_lexeme = replace(
            predicate_lexeme,
            features=(
                *(f for f in predicate_lexeme.features if f[0] != "mood"),
                ("mood", "conditional"),
            ),
        )
    if subject is None and not dependencies:
        return None  # «не повезло!»: of whom, or of what, is not said
    return ClauseThought(
        predicate_lexeme,
        tuple(dependencies),
        negated=any(t.lemma == "не" for t in tokens),
        confidence=0.86,
        predicate_class=predicate_class,
        semantic_time=c.semantic_time,
        scopes=c.scopes,
        parser_version=structure.parser_version,
        source_event_id=structure.source_event_id,
        # («Открой файл»: what is asked of one, not told as done; no fact is made of it)
        # («Петя и Оля не пришли»: one who is named does it, so it is told, not asked)
        clause_kind="command" if c.clause_kind == "command" and not c.subject_indices
        else "statement",
        evidence=("called_by_name",) if language and c.clause_kind == "command" and any(
            d.role == "subject" and any(tokens[i].surface == d.argument.head.surface
                                        for i in c.vocative_indices)
            for d in dependencies) else (),
    )


def _only_asked(tokens, clause) -> bool:
    """(language) The doing of a request has no form that tells of one done: «нашли» may be
    «they found» as well as «send!», and is then read as told («Козлов нашли 100 ящиков»)."""
    if clause.predicate_index is None:
        return False
    verb = tokens[clause.predicate_index]
    readings = [r for r in DEFAULT_MORPHOLOGY.parse_word(verb.surface.casefold())
                if r.part_of_speech == "verb"]
    return bool(readings) and not any(r.features().get("tense") for r in readings)


def _how_far(token, tokens, dependencies):
    """(``DEBILGI_THOUGHT_PARTS``) «к менее горячему телу», «очень старый дом»: a word that says
    how far a quality goes stays with that quality; it tells nothing of the doing."""
    from debilgi.config import thought_parts_enabled
    from debilgi.language.heard_forms import heard

    word = token.surface.casefold()
    after = next((t for t in tokens if t.index == token.index + 1), None)
    if not thought_parts_enabled() or after is None or not any(
            {"ADJF", "ADJS", "PRTF", "PRTS"} & r.grammemes
            for r in DEFAULT_MORPHOLOGY.parse_word(after.surface)):
        return None
    book = heard()
    if word not in {"более", "менее"} and (book is None or word not in book.degrees):
        return None
    degree, quality = ConceptLexeme(word, word, "adverb"), after.surface.casefold()
    for i, dep in enumerate(dependencies):
        held = dep.argument
        if held.head.surface.casefold() == quality:
            more = (degree, *held.modifiers)
        else:
            at = next((k for k, m in enumerate(held.modifiers)
                       if m.surface.casefold() == quality), None)
            if at is None:
                continue
            more = (*held.modifiers[:at], degree, *held.modifiers[at:])
        return [*dependencies[:i], replace(dep, argument=replace(held, modifiers=more)),
                *dependencies[i + 1:]]
    return None


def _genitive_reading(token):
    """The word's reading as a genitive. A word with one form for every case («кофе») shows no
    genitive by its form, so it has none here."""
    return next((r for r in DEFAULT_MORPHOLOGY.parse_word(token.surface)
                 # («Волковой» of «Волкова», whom the dictionary lists under «Волков»)
                 if (r.lemma == token.lemma or "Surn" in r.grammemes
                     and token.lemma == f"{r.lemma}а") and r.part_of_speech == "noun"
                 and r.features().get("case") == "genitive" and "Fixd" not in r.grammemes),
                None)


def _possessors(tokens, clause) -> dict[int, tuple[int, ...]]:
    """Nouns that stand right after a noun in a form of the genitive (``possessors``): the
    possessor of the noun before them («брат Оли», «сестра брата Оли»). A noun the clause takes
    for its only subject stays its subject. Position and case decide, no word list."""
    owned: dict[int, tuple[int, ...]] = {}
    nouns = {t.index for t in tokens if t.part_of_speech == "noun"}
    subject = set(clause.subject_indices)
    from debilgi.config import thought_parts_enabled, thought_whole_line_enabled

    # («дал Маше деньги»: what is given is not hers yet)
    given = set(clause.direct_object_indices) if thought_whole_line_enabled() else set()
    # («Глеб человек»: what he is, not whose)
    is_ = {i for i in clause.predicate_complement_indices if thought_parts_enabled() and dict(
        tokens[i].grammatical_features).get("case") == "nominative"}
    for token in tokens:
        if token.index not in nouns or token.index in {j for r in owned.values() for j in r}:
            continue
        after, run = token.index + 1, []
        while (after in nouns and not (subject == {after} and token.index not in subject)
               and not (given == {after} and token.index in clause.indirect_object_indices)
               and not (is_ == {after} and token.index in subject)
               and _genitive_reading(tokens[after]) is not None):
            run.append(after)
            after += 1
        if run:
            owned[token.index] = tuple(run)
    return owned


def _possessor_lexemes(tokens, owned, index: int) -> tuple[ConceptLexeme, ...]:
    made = []
    for j in owned.get(index, ()):
        token, reading = tokens[j], _genitive_reading(tokens[j])
        features = {**dict(token.grammatical_features), **reading.features(), "case": "genitive"}
        made.append(ConceptLexeme(token.lemma, token.corrected_form or token.surface, "noun",
                                  tuple(features.items()), token.entity_kind,
                                  token.participant.ref if token.participant else None))
    return tuple(made)


# Roles whose word, standing behind the infinitive of a modal, belongs to that infinitive.
_EMBEDDED_ROLES = frozenset(
    {"direct_object", "indirect_object", "predicate_complement", "location", "topic"}
)


def _likeness_indices(tokens, used: set[int]) -> tuple[int, tuple[int, ...]] | None:
    """«как X»: the conjunction «как» that compares (it follows a word, it asks nothing) and the
    noun phrase it introduces, or ``None``. Position and part of speech decide, no word list
    beyond the relation's own conjunction."""
    for token in tokens:
        if token.lemma != "как" or token.part_of_speech != "conjunction" or token.index == 0:
            continue
        before = tokens[token.index - 1]
        if not before.surface[:1].isalnum():
            continue
        phrase: list[int] = []
        for later in tokens[token.index + 1:]:
            if later.part_of_speech == "adjective":
                phrase.append(later.index)
            elif later.part_of_speech in {"noun", "pronoun", "number"}:
                phrase.append(later.index)
                break
            else:
                break
        else:
            return None
        if (
            phrase
            and tokens[phrase[-1]].part_of_speech in {"noun", "pronoun", "number"}
            and not set(phrase) & used
            # «как ты спишь», «как мне быть»: a verb after the phrase makes «как» a question
            # about manner, and the phrase its subject, not a standard of comparison.
            and not any(t.part_of_speech == "verb" for t in tokens[phrase[-1] + 1:])
        ):
            return token.index, tuple(phrase)
    return None


def complete_nested_complement(
    thought: ClauseThought, earlier_texts: tuple[str, ...]
) -> ClauseThought:
    """«а хотел бы быть?»: an embedded verb with nothing attached takes what the earlier
    question named for the same verb («ты хочешь быть как Гитлер?» → «… как Гитлер»).

    ``earlier_texts`` are earlier turns of people, most recent first (never the agent's own
    words). The first earlier turn that reads, as a modal with the same embedded verb, decides:
    its attached arguments are copied (marked ``elliptical_complement`` in ``evidence`` so a
    planner can screen what it borrowed); a turn with that verb and nothing attached ends the
    search. Everything else is skipped. Nothing is invented: no earlier turn, no change.
    """
    if thought.predicate_class != "modal":
        return thought
    action = next((d for d in thought.dependencies if d.role == "action_complement"), None)
    if action is None or any(d.head == "action_complement" for d in thought.dependencies):
        return thought
    for text in earlier_texts:
        earlier = parse_proposition(
            text, allow_question=True, possessive_deixis=True, irrealis=True, tree=True
        )
        if earlier is None or earlier.predicate_class != "modal":
            continue
        verb = next((d for d in earlier.dependencies if d.role == "action_complement"), None)
        if verb is None or verb.argument.head.lemma != action.argument.head.lemma:
            continue
        attached = tuple(d for d in earlier.dependencies if d.head == "action_complement")
        if not attached:
            break
        return replace(
            thought,
            dependencies=(*thought.dependencies, *attached),
            evidence=(*thought.evidence, "elliptical_complement"),
        )
    return thought


# The speech-report predicates the agent already uses to quote itself (own_turn_plan);
# other report verbs («думать», «утверждать») are deliberately not covered.
SPEECH_REPORT_LEMMAS = frozenset({"сказать", "говорить"})


@dataclass(frozen=True, slots=True)
class ReportedProposition:
    """What an interlocutor attributes to the addressee: «ты говорил, что P»."""

    content: ClauseThought
    tense: str
    question: bool


@by_voice(2048)
def reported_proposition(
    text: str | StructuredUtterance, *, perspective: str = "user"
) -> ReportedProposition | None:
    """Read «<addressee> <say-verb>, что P» as the addressee's reported statement.

    Opt-in reader: ``parse_proposition`` is unchanged. Exactly one ``ccomp`` link, the
    matrix subject is the addressee («ты/вы»), the matrix predicate a speech-report
    anchor, and the complement parses by itself, without the conjunction.
    """
    structure = (
        text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(text)
    )
    links = [link for link in structure.clause_links if link.relation == "ccomp"]
    if len(links) != 1 or len(structure.clause_links) != 1 or len(structure.clauses) != 2:
        return None
    link = links[0]
    matrix = structure.clauses[link.parent_clause_index]
    child = structure.clauses[link.child_clause_index]
    tokens = structure.tokens
    if matrix.clause_kind != "statement" or matrix.predicate_index is None or matrix.negated:
        return None
    predicate = tokens[matrix.predicate_index]
    if predicate.lemma not in SPEECH_REPORT_LEMMAS:
        return None
    if not any(tokens[i].lemma in {"ты", "вы"} for i in matrix.subject_indices):
        return None
    inner = " ".join(
        t.surface
        for t in tokens[child.token_start:child.token_end]
        if t.index != link.marker_index and t.surface[:1].isalnum()
    )
    content = parse_proposition(inner, perspective=perspective) if inner else None
    if content is None:
        return None
    tense = dict(predicate.grammatical_features).get("tense", "present")
    return ReportedProposition(content, tense, "?" in structure.text)


@dataclass(frozen=True, slots=True)
class ConditionalProposition:
    """«если C, то P»: what is asked under a condition, and whether it is only imagined."""

    condition: ClauseThought | None
    consequent: ClauseThought
    irrealis: bool


@by_voice(2048)
def conditional_proposition(
    text: str | StructuredUtterance,
    *,
    perspective: str = "user",
    possessive_deixis: bool = False,
) -> ConditionalProposition | None:
    """Read one ``advcl:condition`` link as a condition and its consequent.

    Opt-in reader: ``parse_proposition`` is unchanged (it refuses clause links and the
    conditional words). Each clause is parsed alone by its own token range, without the
    conditional particles; a clause without a subject takes the participant its structure
    names. The consequent must parse; the condition may stay unread (a modal without its
    infinitive is not a proposition), then it is ``None``. ``irrealis`` is the particle «бы»
    among the consequent's operators.
    """
    structure = (
        text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(text)
    )
    links = [link for link in structure.clause_links if link.relation == "advcl:condition"]
    if len(links) != 1 or len(structure.clause_links) != 1 or len(structure.clauses) != 2:
        return None
    link = links[0]
    tokens = structure.tokens
    noise = {"бы", "то", "если", "ежели", "а", "но", "и"}

    def read(clause):
        words = [
            t for t in tokens[clause.token_start:clause.token_end]
            if t.surface[:1].isalnum() and t.lemma not in noise
        ]
        if not words:
            return None
        text_ = " ".join(t.surface for t in words)
        if not clause.subject_indices and clause.implicit_subject:
            text_ = ("ты " if clause.implicit_subject == "addressee" else "я ") + text_
        return parse_proposition(
            text_, perspective=perspective, possessive_deixis=possessive_deixis
        )

    consequent_clause = structure.clauses[link.parent_clause_index]
    consequent = read(consequent_clause)
    if consequent is None:
        return None
    irrealis = any(
        t.lemma == "бы" for t in tokens[consequent_clause.token_start:consequent_clause.token_end]
    )
    return ConditionalProposition(
        read(structure.clauses[link.child_clause_index]), consequent, irrealis
    )


def _parts(text: str) -> tuple[str, ...]:
    # Split only conjunctions/commas whose two sides independently parse.
    pieces = tuple(
        part.strip(" ,.;") for part in re.split(r",|;|\bи\b", text) if part.strip(" ,.;")
    )
    return pieces if len(pieces) > 1 else (text,)


STANDS_FOR = "stands_for:"  # in which place of a thought the line itself has «она»


def _who_is_meant(thought: ClauseThought, before: ClauseThought | None) -> ClauseThought:
    """(own word) «Собаке плохо, потому что она съела шоколад», «Лену уволили, потому что она
    опоздала»: whoever stands in the first half, in whatever place, when only one fits."""
    from debilgi.config import own_word_enabled
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if before is None or not own_word_enabled():
        return thought
    named = [d.argument for d in before.dependencies if d.argument.head.part_of_speech in {
        "noun", "proper_noun"} and d.role not in {"manner", "time", "unread"}]

    def of(argument: ConceptArgument) -> tuple:
        said = dict(argument.head.features)
        return ("plural", None) if said.get("number") == "plural" else (
            "singular", said.get("gender"))

    fits = {"он": ("singular", "masculine"), "она": ("singular", "feminine"),
            "оно": ("singular", "neuter"), "они": ("plural", None)}

    stood = []

    def meant(d: SemanticDependency) -> SemanticDependency:
        word = d.argument.head
        if word.lemma not in fits:
            return d
        said = dict(word.features)
        like = fits["они" if said.get("number") == "plural" else {
            "feminine": "она", "neuter": "оно"}.get(said.get("gender"), word.lemma)]
        found = [a for a in named if of(a) == like]
        if len(found) > 1 and d.role == "subject":
            from debilgi.language.why_so import meant as by_cause

            found = [one] if (one := by_cause(before, thought, found)) else found
        if len(found) != 1:
            return d
        case = d.argument.grammatical_case or "nominative"
        own = found[0]
        form = DEFAULT_MORPHOLOGY.inflect(own.head.lemma, case=case, number=like[0])
        if form is None:
            return d
        large = own.head.surface[:1].isupper()
        stood.append(f"{STANDS_FOR}{d.role}:{word.lemma}:{word.surface}")
        return replace(d, argument=replace(
            own, preposition=d.argument.preposition, grammatical_case=case, head=replace(
                own.head, surface=form.capitalize() if large else form, features=tuple(
                    (k, case if k == "case" else v) for k, v in own.head.features))))

    dependencies = tuple(map(meant, thought.dependencies))
    return replace(thought, dependencies=dependencies, evidence=(*thought.evidence, *stood))


def _group(
    text: str,
    perspective: str,
    antecedent: ClauseThought | None = None,
    structure: StructuredUtterance | None = None,
) -> tuple[ClauseThought, ...]:
    fallback = subject_of(antecedent) if antecedent else None
    result = []
    parts = _parts(text)
    for part in parts:
        thought = parse_proposition(
            structure if structure is not None and len(parts) == 1 else part,
            perspective=perspective,
            fallback_subject=fallback,
        )
        if thought is None:
            from debilgi.config import thought_being_enabled
            from debilgi.language.being import read_being

            being = read_being(part, perspective) if thought_being_enabled() else ()
            if not being and thought_being_enabled():
                being = tuple(t for t in read_thoughts(part, perspective=perspective)
                              if t.clause_kind == "statement")  # «…, потому что окно открыто»
            if len(being) != 1 or len(parts) > 1:
                return ()
            return being  # «Маше скучно, потому что …»
        thought = _who_is_meant(thought, antecedent)
        subject = subject_of(thought)
        if subject.head.lemma in _THIRD_PERSON:
            if fallback is None:
                return ()
            # Don't guess a referent when the previous action names two actors.
            if antecedent and any(
                d.role != "subject" and d.argument.head.part_of_speech in {"noun", "pronoun"}
                for d in antecedent.dependencies
            ):
                return ()
            thought = with_subject(thought, fallback)
        result.append(thought)
        fallback = subject_of(thought)
    return tuple(result)


def _record(
    source: str,
    text: str,
    kind: str,
    premises: tuple[ClauseThought, ...],
    conclusions: tuple[ClauseThought, ...],
) -> MeaningRecord:
    key = json.dumps(
        (
            kind,
            tuple(identity_graph(t) for t in premises),
            tuple(identity_graph(t) for t in conclusions),
        ),
        ensure_ascii=False,
        sort_keys=True,
    )
    meaning_id = hashlib.sha256((source + "|" + key).encode()).hexdigest()
    from debilgi.config import own_word_enabled

    if own_word_enabled():
        premises, conclusions = as_written(premises, text), as_written(conclusions, text)
    return MeaningRecord(meaning_id, source, text, kind, premises, conclusions)


def extract_meanings(
    text: str | StructuredUtterance,
    source_event_id: str,
    *,
    perspective: str = "user",
    structure: StructuredUtterance | None = None,
) -> tuple[MeaningRecord, ...]:
    if isinstance(text, StructuredUtterance):
        structure, text = text, text.text
    from debilgi.language.same_marks import without_accents

    if (put := without_accents(text)) != text:
        structure, text = None, put
    from debilgi.config import (
        thought_loose_enabled,
        thought_parts_enabled,
        thought_scales_enabled,
    )
    if thought_loose_enabled():
        from debilgi.language import new_words, reading_budget
        from debilgi.language.own_talk import taking

        with reading_budget.if_there_is_time(text):
            taken = {}
            taken = new_words.meant(text, lambda line: read_thoughts(
                line, perspective=perspective, freely=False))
        if taken:
            with taking(taken):
                return extract_meanings(text, source_event_id, perspective=perspective)
    from debilgi.language.being import state_alone
    from debilgi.language.left_out import SAID_THROUGH
    from debilgi.language.unread_parts import kept_whole, sentences_of

    results = []
    parts = thought_parts_enabled()
    if parts:
        from debilgi.config import thought_conditions_enabled
        from debilgi.language.applied import as_condition
        from debilgi.language.line_core import named_again, unknown_names, with_names

        if thought_conditions_enabled() and (put := as_condition(text)) != text:
            return extract_meanings(put, source_event_id, perspective=perspective)

        line = structure or analyze_structured_utterance(text)
        if names := unknown_names(text, line):
            return tuple(replace(
                r, text=with_names(r.text, {own: known for known, own in names.items()}),
                premises=tuple(named_again(t, names) for t in r.premises),
                conclusions=tuple(named_again(t, names) for t in r.conclusions))
                for r in extract_meanings(with_names(text, names), source_event_id,
                                          perspective=perspective))

    def held_in_parts(line: str) -> bool:
        """(parts) what only reads with a piece of it kept word for word is a fact as it stands."""
        told = tuple(t for t in read_thoughts(line, perspective=perspective)
                     if t.clause_kind == "statement" and kept_whole(t)) if parts else ()
        if told:
            results.append(_record(source_event_id, line, "fact", (), told))
        return bool(told)

    for sentence in sentences_of(text) if parts else re.split(r"(?<=[.!?])\s+", text.strip()):
        if parts and sentence and (either := _either_or(sentence, perspective)):
            results += [r for one in either for r in extract_meanings(
                one, source_event_id, perspective=perspective)]
            continue
        if parts and sentence and (of_any := _whoever(sentence, lambda said: read_thoughts(
                said, perspective=perspective))):
            results.append(_record(source_event_id, sentence, "fact", (), of_any))
            continue
        if (
            not sentence
            or "?" in sentence
            or any(word in _UNSUPPORTED - {"если", "когда"} for word in tokenize(sentence))
            or (parts and _guess_read(sentence))
        ):
            continue
        if parts and thought_scales_enabled():
            from debilgi.language.scales import read_ordered
            from debilgi.language.together import read_together

            line = structure if structure is not None and sentence == text else sentence
            if told := tuple(t for t in read_ordered(line, perspective) or read_together(
                    line, perspective) if t.clause_kind == "statement"):
                results.append(_record(source_event_id, sentence, "fact", (), told))
                continue
        if any(mark in sentence for mark in ('"', "«", "»", "№")) and held_in_parts(sentence):
            continue
        if any(mark in sentence for mark in ('"', "«", "»")):
            continue
        lower = sentence.casefold().strip(" .!")
        if lower.startswith("если "):
            condition, separator, effect = lower[5:].partition(",")
            premises = _group(condition, perspective)
            conclusions = (
                _group(effect, perspective, premises[0] if len(premises) == 1 else None)
                if separator
                else ()
            )
            if premises and conclusions:
                results.append(
                    _record(source_event_id, sentence, "condition", premises, conclusions)
                )
            from debilgi.config import thought_conditions_enabled

            if thought_conditions_enabled():
                # («если честно, я люблю кошек»: nothing hangs on it, so it is said plainly)
                under = tuple(t for t in read_thoughts(sentence, perspective=perspective)
                              if conditional(t) or t.clause_kind == "statement")
                if under:
                    results.append(_record(source_event_id, sentence, "fact", (), under))
            continue
        match = re.search(r"\b(?:это\s+когда|означает,?\s+что|значит,?\s+что)\b", lower)
        if match:
            left = lower[: match.start()].strip(" ,—–-")
            right = lower[match.end() :].strip(" ,—–-")
            scope = re.search(r"\bдля\s+(тебя|меня|вас|нас)\s*$", left)
            subject = None
            if scope:
                personal = {"тебя": "ты", "меня": "я", "вас": "вы", "нас": "мы"}[scope[1]]
                personal = _toward_speaker(personal, perspective)
                subject = ConceptArgument(ConceptLexeme(personal, personal, "pronoun"))
                left = left[: scope.start()].strip(" ,—–-")
            premise = parse_proposition(
                left, perspective=perspective, fallback_subject=subject or variable_subject()
            )
            if premise:
                conclusions = _group(right, perspective, premise)
                if conclusions:
                    if subject_of(premise).head.entity_kind == "semantic_variable":
                        head = subject_of(conclusions[0])
                        if head.head.entity_kind != "semantic_variable":
                            premise = with_subject(premise, head)
                    if all(
                        subject_of(t).head.lemma == subject_of(premise).head.lemma
                        for t in conclusions
                    ):
                        results.append(
                            _record(
                                source_event_id, sentence, "definition", (premise,), conclusions
                            )
                        )
            continue
        match = re.search(r",?\s+потому\s+что\s+", lower)
        so = re.search(r",\s+(?:и\s+)?поэтому\s+", lower) if parts and not match else None
        if match or so:
            if so:  # («Холодно, поэтому я надел шапку»: the reason is told first)
                cause = _group(lower[: so.start()], perspective) or state_alone(
                    lower[: so.start()], perspective)
                effect = _group(
                    lower[so.end() :], perspective, cause[0] if len(cause) == 1 else None)
            else:
                effect = _group(lower[: match.start()], perspective)
                cause = _group(
                    lower[match.end() :], perspective, effect[0] if len(effect) == 1 else None
                ) or (state_alone(lower[match.end() :], perspective) if parts else ())
            if effect and cause:
                from debilgi.language.line_core import things_not_names

                # («потому что нет света»: its writing tells that no one called Света is meant)
                effect, cause = (tuple(things_not_names(t, sentence) for t in group)
                                 for group in (effect, cause))
                results.append(_record(source_event_id, sentence, "cause", cause, effect))
                results.append(_record(source_event_id, sentence, "fact", (), (*cause, *effect)))
            continue
        from debilgi.config import thought_beliefs_enabled

        if thought_beliefs_enabled():
            # (beliefs) a clause that holds another: the holding and what it holds are one
            # record, the held thought kept as the holder's content, never a fact of its own
            from debilgi.language.held_thoughts import CONTENT

            nested = read_thoughts(structure if structure is not None and sentence == text
                                   else sentence, perspective=perspective)
            if any(t.clause_kind == CONTENT for t in nested):
                results.append(_record(source_event_id, sentence, "fact", (), nested))
                continue
        thoughts = _group(sentence, perspective, structure=structure if sentence == text else None)
        if thoughts and not any(
            subject_of(t).head.entity_kind == "semantic_variable" for t in thoughts
        ):
            if parts:
                kept = read_thoughts(structure if structure is not None and (
                    sentence == text) else sentence, perspective=perspective)
                if not kept:
                    continue  # what the line speaks against is no fact read another way either
                from debilgi.language.soundness import settled, sound

                thoughts = tuple(map(settled, thoughts))
                told = {proposition_key(t): t for t in kept}
                # («кот съел рыба»: taken to say so, it is kept as what it was taken for)
                thoughts = tuple(told[k] if (k := proposition_key(t)) in told and (
                    "guess" in told[k].evidence) else t for t in thoughts)
                thoughts = tuple(t for t in thoughts if proposition_key(t) in told or sound(
                    (t,), sentence, turned_thought if perspective == "user" else None))
                # («…, а Рома купил»: what the first clause says for the second is told too)
                full = tuple(t for t in kept if SAID_THROUGH in t.evidence)
                thoughts = (*(t for t in thoughts if not any(
                    t.predicate.lemma == f.predicate.lemma
                    and subject_of(t).head.lemma == subject_of(f).head.lemma for f in full)), *full)
                thoughts = thoughts or tuple(
                    t for t in kept if t.clause_kind == "statement" and not conditional(t))
                if not thoughts:
                    continue
            results.append(_record(source_event_id, sentence, "fact", (), thoughts))
        elif not thoughts and not held_in_parts(sentence):
            from debilgi.config import thought_content_enabled

            # without contents a question is not told from a statement
            told = tuple(t for t in read_thoughts(sentence, perspective=perspective)
                         if t.clause_kind == "statement" and not conditional(t) and (
                             t.predicate.lemma != "быть" or not {d.role for d in t.dependencies}
                             <= {"subject", "indirect_object", "manner"})) if (
                                 parts and thought_content_enabled()) else ()
            if told:  # («Мама и папа купили торт»)
                results.append(_record(source_event_id, sentence, "fact", (), told))
                continue
            from debilgi.config import thought_conditions_enabled

            if thought_conditions_enabled() and _CONDITIONAL & set(tokenize(lower)):
                # («Петя живёт в Омске, если что»)
                told = tuple(t for t in read_thoughts(sentence, perspective=perspective)
                             if t.clause_kind == "statement")
                if told:
                    results.append(_record(source_event_id, sentence, "fact", (), told))
    facts = [r for r in results if r.kind == "fact"]
    if parts and len(facts) > 1:
        # («Олег продал гараж. Его сестра купила машину.»: the sentence before says whose)
        from debilgi.language.left_out import who_it_was, whose_it_was

        told = tuple(t for r in facts for t in r.conclusions)
        if (whose := one_after_another(who_it_was(text, whose_it_was(text, told)), text)) != told:
            left = iter(whose)
            results = [r if r.kind != "fact" else _record(
                source_event_id, r.text, "fact", (), tuple(next(left) for _ in r.conclusions))
                for r in results]
    return tuple(results)


def meaning_from_data(data: dict) -> MeaningRecord:
    return MeaningRecord(
        data["meaning_id"],
        data["source_event_id"],
        data["text"],
        data["kind"],
        tuple(thought_from_data(t) for t in data["premises"]),
        tuple(thought_from_data(t) for t in data["conclusions"]),
        tuple(data.get("claim_ids", ())),
        data.get("origin", ""),
        tuple(data.get("rests_on", ())),
    )


@by_voice(8192)
def _raw_argument_key(argument: ConceptArgument) -> tuple:
    head = argument.head
    lemma, pos, voice = head.lemma, head.part_of_speech, dict(head.features).get("voice")
    if pos in {"adjective", "participle"}:
        features = dict(head.features)
        short_features = {
            "form": "short_adjective" if pos == "adjective" else "short_participle",
            "number": features.get("number", "singular"),
        }
        if short_features["number"] != "plural":
            short_features["gender"] = features.get("gender", "masculine")
        short = DEFAULT_MORPHOLOGY.inflect(head.surface, **short_features)
        reading = DEFAULT_MORPHOLOGY.best(short) if short else None
        if reading:
            lemma, pos = reading.lemma, reading.part_of_speech
            voice = reading.features().get("voice")
    return (
        lemma,
        pos,
        argument.preposition,
        dict(head.features).get("number", "singular"),
        voice,
        tuple(m.lemma for m in argument.modifiers),
        tuple(m.lemma for m in argument.postmodifiers),
    )


_MEANING_CANON = ContextVar("meaning_canon", default=None)


def _argument_key(argument: ConceptArgument, canonical=None) -> tuple:
    raw = _raw_argument_key(argument)
    canonical = _MEANING_CANON.get() if canonical is None else canonical
    if not canonical:
        return raw
    def lemma(word):
        return canonical.get(word, word)
    return (lemma(raw[0]), *raw[1:5], tuple(map(lemma, raw[5])), tuple(map(lemma, raw[6])))


@contextmanager
def canonical_meanings(canonical):
    """A server's canon is local to this operation, including concurrent replies."""
    token = _MEANING_CANON.set(canonical)
    try:
        yield
    finally:
        _MEANING_CANON.reset(token)


def proposition_key(thought: ClauseThought, *, signed: bool = True, canonical=None) -> tuple:
    # The empty canon must preserve the historical tuple byte for byte.
    if canonical is None:
        canonical = _MEANING_CANON.get()
    key = (
        thought.predicate.lemma,
        thought.predicate_class,
        dict(thought.predicate.features).get("tense", "present"),
        tuple(
            sorted(
                (dep.role, _argument_key(dep.argument, canonical)) for dep in thought.dependencies
            )
        ),
        thought.negated if signed else None,
    )
    if not canonical:
        return key

    return (canonical.get(key[0], key[0]), *key[1:])


def _bound_argument(argument: ConceptArgument) -> bool:
    return any(w.participant_ref is not None
               for w in (argument.head, *argument.modifiers, *argument.postmodifiers))


def _proof_argument_key(argument: ConceptArgument) -> tuple:
    """A local binding key; do not change historical lexical/persistent keys."""
    raw = _argument_key(argument)
    if not _bound_argument(argument):
        return raw

    def mark(word, lemma):
        return (("participant_ref", word.participant_ref)
                if word.participant_ref is not None else lemma)

    return (mark(argument.head, raw[0]), *raw[1:5],
            tuple(mark(w, m) for w, m in zip(argument.modifiers, raw[5], strict=True)),
            tuple(mark(w, m) for w, m in zip(argument.postmodifiers, raw[6], strict=True)))


def _proof_key(thought: ClauseThought, *, signed=True) -> tuple:
    """An in-memory proof key retaining explicitly bound participants in their roles.

    Unbound thoughts retain the historical proposition_key verbatim. The
    proposition_key used by stored records, lexical categories and rendering is
    deliberately not replaced by this instance-specific key.
    """
    key = proposition_key(thought, signed=signed)
    if not any(_bound_argument(d.argument) for d in thought.dependencies):
        return key
    return (*key[:3], tuple(sorted(((d.role, _proof_argument_key(d.argument))
                                    for d in thought.dependencies), key=repr)), key[-1])


def contextual(thought: ClauseThought) -> bool:
    return any(dep.argument.head.lemma in _RELATIVE | _THIRD_PERSON for dep in thought.dependencies)


def _match(
    pattern: ClauseThought, actual: ClauseThought, bindings: dict[str, ConceptArgument]
) -> dict[str, ConceptArgument] | None:
    canon = _MEANING_CANON.get() or {}
    if (
        canon.get(pattern.predicate.lemma, pattern.predicate.lemma)
        != canon.get(actual.predicate.lemma, actual.predicate.lemma)
        or pattern.predicate_class != actual.predicate_class
        or pattern.negated != actual.negated
        or dict(pattern.predicate.features).get("tense", "present")
        != dict(actual.predicate.features).get("tense", "present")
    ):
        return None
    desired = {dep.role: dep.argument for dep in pattern.dependencies}
    supplied = {dep.role: dep.argument for dep in actual.dependencies}
    if desired.keys() != supplied.keys():
        return None
    result = dict(bindings)
    for role, argument in desired.items():
        value = supplied[role]
        if argument.head.entity_kind == "semantic_variable":
            previous = result.get(argument.head.lemma)
            if previous is not None and _proof_argument_key(previous) != _proof_argument_key(value):
                return None
            result[argument.head.lemma] = value
        elif _bound_argument(argument):
            if _proof_argument_key(argument) != _proof_argument_key(value):
                return None
        elif _argument_key(argument) != _argument_key(value):
            return None
    return result


def _instantiate(
    thought: ClauseThought, bindings: dict[str, ConceptArgument]
) -> ClauseThought | None:
    if any(
        d.argument.head.entity_kind == "semantic_variable" and d.argument.head.lemma not in bindings
        for d in thought.dependencies
    ):
        return None
    return replace(
        thought,
        dependencies=tuple(
            replace(dep, argument=bindings[dep.argument.head.lemma])
            if dep.argument.head.entity_kind == "semantic_variable" else dep
            for dep in thought.dependencies
        ),
    )


def matches_proposition(pattern: ClauseThought, actual: ClauseThought) -> bool:
    return _match(pattern, actual, {}) is not None


def infer_meanings(
    records: tuple[MeaningRecord, ...], *, assumptions: tuple[ClauseThought, ...] = ()
) -> tuple[MeaningProof, ...]:
    seeds: dict[tuple, MeaningProof] = {}
    rules = []
    for record in records:
        if record.kind == "refuted":
            continue  # (roles) a guess the person refuted is no rule
        if record.kind == "fact":
            for thought in record.conclusions:
                if thought.clause_kind == "content":
                    continue  # said only under a condition or by someone: no fact to infer from
                seeds.setdefault(
                    _proof_key(thought),
                    MeaningProof(thought, (record.source_event_id,), claim_ids=record.claim_ids),
                )
        else:
            rules.append((record, record.premises, record.conclusions))
            if record.kind == "definition":
                # A conjunction in a definition is reversed only as a whole.
                rules.append((record, record.conclusions, record.premises))
    for thought in assumptions:
        seeds[_proof_key(thought)] = MeaningProof(thought, tuple(thought.evidence))

    def disputed(proofs: dict[tuple, MeaningProof]) -> set[tuple]:
        return {key[:-1] for key in proofs if (*key[:-1], not key[-1]) in proofs}

    def derive(allowed: set[tuple] | None = None) -> dict[tuple, MeaningProof]:
        # Start afresh from observations/assumptions, not from the previous
        # conclusions: a cycle without a surviving premise proves nothing.
        proofs = {key: p for key, p in seeds.items() if allowed is None or key in allowed}
        for _ in range(5):
            snapshot = tuple(proofs.items())
            conflicts = disputed(proofs)
            changed = False
            for record, premises, conclusions in rules[:256]:
                matches: list[tuple[dict, tuple[MeaningProof, ...]]] = [({}, ())]
                for premise in premises:
                    following = []
                    for bindings, sources in matches:
                        for key, proof in snapshot:
                            if key[:-1] in conflicts:
                                continue
                            bound = _match(premise, proof.thought, bindings)
                            if bound is not None:
                                following.append((bound, (*sources, proof)))
                    matches = following[:64]
                for bindings, sources in matches:
                    events = tuple(
                        dict.fromkeys(
                            (*[e for p in sources for e in p.source_event_ids], record.source_event_id)
                        )
                    )
                    path = tuple(
                        dict.fromkeys((*[r for p in sources for r in p.rule_ids], record.meaning_id))
                    )
                    for conclusion in conclusions:
                        thought = _instantiate(conclusion, bindings)
                        if thought is None:
                            continue
                        thought = replace(thought, evidence=events, confidence=0.84)
                        key = _proof_key(thought)
                        if allowed is not None and key not in allowed:
                            continue
                        if key not in proofs:
                            proofs[key] = MeaningProof(
                                thought,
                                events,
                                path,
                                tuple(_proof_key(p.thought) for p in sources),
                                tuple(dict.fromkeys(c for p in sources for c in p.claim_ids)),
                            )
                            changed = True
                if len(proofs) >= 128:
                    break
            if not changed or len(proofs) >= 128:
                break
        return proofs

    proofs = derive()
    conflicts = disputed(proofs)
    if not conflicts:
        return tuple(proofs.values())
    blocked = {key for key in proofs if key[:-1] in conflicts}
    allowed = set(proofs) - blocked
    # Removing a disputed fact must remove the witness, not necessarily the
    # conclusion: A -> X and B -> X are alternative proofs, unlike A & B -> X.
    # Only replay when a surviving candidate's chosen proof used a blocked key.
    if not any(parent in blocked for key in allowed for parent in proofs[key].premise_keys):
        return tuple(p for key, p in proofs.items() if key in allowed)

    # The original skeptical conflict boundary is fixed for this call. Re-run
    # the existing bounded inference once with both signs of those propositions
    # excluded. Do not let a different traversal at a search cap introduce new
    # conclusions outside the original candidate set (and unexamined conflicts).
    # This finds supported alternatives within the existing limits without
    # retaining every possible proof path or claiming complete truth maintenance.
    surviving = derive(allowed)
    # Preserve the original proposition order, but return the newly validated
    # proof and its actual premises/rules/sources, never the discarded witness.
    return tuple(surviving[key] for key in proofs if key in surviving)


def _conditional_query(text: str) -> MeaningQuery | None:
    """(``DEBILGI_THOUGHT_ROLES``, level three: «а если бы») The part «если …» is the assumption
    and the clause it hangs on is what is asked of it («если бы я не пил кофе, я бы высыпался?»);
    «бы» is read, as the mood of a supposed world, not refused. Without such a clause («а если бы
    я не пил кофе?», «что будет, если …») only the assumption is given."""
    structure = analyze_structured_utterance(text)
    tokens = structure.tokens

    def part(clause, drop=()):
        words = [t.surface for t in tokens[clause.token_start:clause.token_end]
                 if t.lemma not in {"если", "а", *drop} and t.semantic_role != "punctuation"]
        return " ".join(words)

    link = next((l for l in structure.clause_links if l.relation == "advcl:condition"), None)
    if link is None:
        if not structure.tokens or "если" not in {t.lemma for t in tokens}:
            return None
        start = next(i for i, t in enumerate(tokens) if t.lemma == "если") + 1
        said = " ".join(t.surface for t in tokens[start:] if t.semantic_role != "punctuation")
        assumption = parse_proposition(said, irrealis=True, future_auxiliary=True)
        return MeaningQuery("consequence", None, assumption) if assumption else None
    clauses = {c.clause_index: c for c in structure.clauses}
    assumption = parse_proposition(part(clauses[link.child_clause_index]), irrealis=True,
                                   future_auxiliary=True)
    if assumption is None:
        return None
    asked = parse_proposition(part(clauses[link.parent_clause_index]), irrealis=True,
                              allow_question=True, future_auxiliary=True)
    if asked is not None and asked.predicate.lemma in {"быть"} and not asked.dependencies[1:]:
        asked = None  # «что будет, если …» asks what follows, nothing in particular
    return MeaningQuery("consequence", asked, assumption)


def meaning_query(text: str) -> MeaningQuery:
    tokens = tokenize(text)
    if "кто" in tokens:
        thought = parse_proposition(text, allow_question=True, fallback_subject=variable_subject())
        if thought and subject_of(thought).head.entity_kind == "semantic_variable":
            return MeaningQuery("subject_slot", thought)
    if "если" in tokens:
        from debilgi.config import thought_roles_enabled

        if thought_roles_enabled():
            read = _conditional_query(text)
            if read is not None:
                return read
        index = tokens.index("если")
        assumption = parse_proposition(" ".join(tokens[index + 1 :]).rstrip("?"))
        return MeaningQuery("consequence", None, assumption)
    if "что" in tokens and any(word in tokens for word in {"значит", "означает", "такое"}):
        marker = next(i for i, word in enumerate(tokens) if word in {"значит", "означает", "такое"})
        state = parse_proposition(
            " ".join(tokens[marker + 1 :]).rstrip("?"), fallback_subject=variable_subject()
        )
        return MeaningQuery("definition", state, state)
    thought = parse_proposition(text, allow_question=True)
    from debilgi.config import own_word_enabled

    if "чего" in tokens and own_word_enabled() and any(
            d.role == "cause" and ("written", "чего") in d.argument.head.features
            for t in read_thoughts(text, perspective="user") for d in t.dependencies):
        return meaning_query(re.sub(r"(?i)\bчего\b", "почему", text))  # («Чего молчишь?»)
    if "почему" in tokens or "зачем" in tokens and own_word_enabled():
        from debilgi.config import thought_being_enabled

        if thought is None and thought_being_enabled():
            from debilgi.language.being import read_being

            # «Почему Маше скучно?»: what is asked the cause of is told as any such line
            told = read_being(re.sub(r"(?i)\b(?:почему|зачем)\b|[?!.]", " ", text).strip())
            thought = told[0] if len(told) == 1 else None
        return MeaningQuery("cause", thought)
    if thought and thought.predicate.lemma == "хотеть":
        actions = [d for d in thought.dependencies if d.role == "action_complement"]
        if actions and actions[0].argument.head.lemma == "быть":
            state = replace(
                thought,
                predicate=ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
                dependencies=tuple(
                    replace(d, argument=replace(d.argument, grammatical_case="nominative"))
                    if d.role == "predicate_complement"
                    else d
                    for d in thought.dependencies
                    if d.role != "action_complement"
                ),
                negated=False,
                predicate_class="copular",
            )
            return MeaningQuery("preference", thought, state)
        return MeaningQuery("preference", thought)
    return MeaningQuery("polar" if "?" in text else "statement", thought)


def goal_effect(thought: ClauseThought, goal: MeaningGoal) -> float:
    """Evaluate a learned capability against the current task, not a fixed state preference."""
    if thought.predicate.lemma not in {"мочь", "уметь"}:
        return 0.0
    roles = {d.role: d.argument for d in thought.dependencies}
    action = roles.get("action_complement")
    if not action or action.head.lemma != goal.action.predicate.lemma:
        return 0.0
    if subject_of(thought).head.lemma != subject_of(goal.action).head.lemma:
        return 0.0
    desired = {d.role: d.argument for d in goal.action.dependencies}
    for role, argument in roles.items():
        if role in {"subject", "action_complement"}:
            continue
        if role not in desired or _argument_key(argument) != _argument_key(desired[role]):
            return 0.0
    return (-1.0 if thought.negated != goal.action.negated else 1.0) * goal.weight


def learned_result_link(
    action: ClauseThought, records: tuple[MeaningRecord, ...], source_event_id: str, text: str
) -> MeaningRecord | None:
    """A completed transitive event supplies its passive result for the patient.

    Only connect to a passive state actually present in learned rules. No named
    action/state mapping is supplied by the program. Keep the original event as
    the premise so the answer never loses its actor or condition.
    """
    features = dict(action.predicate.features)
    roles = {d.role: d.argument for d in action.dependencies}
    if (
        action.negated
        or action.predicate_class != "lexical"
        or features.get("aspect") != "perfective"
        or features.get("tense") not in {"future", "past"}
        or roles.keys() != {"subject", "direct_object"}
    ):
        return None
    for record in records:
        for state in record.premises:
            prop = next(
                (d.argument for d in state.dependencies if d.role == "predicate_complement"), None
            )
            if (
                state.predicate_class == "copular"
                and not state.negated
                and prop
                and prop.head.lemma == action.predicate.lemma
                and dict(prop.head.features).get("voice") == "passive"
                and {d.role for d in state.dependencies} == {"subject", "predicate_complement"}
            ):
                return _record(
                    source_event_id,
                    text,
                    "event_result",
                    (action,),
                    (with_subject(state, roles["direct_object"]),),
                )
    return None
