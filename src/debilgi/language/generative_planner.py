"""Evidence -> independent meaning plans -> grammar; no act-to-reply table.

Rules below describe reusable operations on propositions (retrieve, bind a
slot, attribute a report, appraise, ask for a missing argument). They do not
contain completed response sentences. A plan retains its actual premises.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, replace
from math import log2

from debilgi.language.answer_selection import select_answer_shape
from debilgi.language.canonical_claims import answer_thought, argument_ref
from debilgi.language.capabilities import assess_capability_question
from debilgi.language.clarification_policy import is_contact_request
from debilgi.language.communication import KnowledgeLimit, MessagePlan, reader_goal
from debilgi.language.content import content_lemmas
from debilgi.language.dialogue_search import query_unobserved_relation, search_continuations
from debilgi.language.dialogue_state import analyze_dialogue_state
from debilgi.language.dialogue_task_reasoning import plan_task_resolution
from debilgi.language.lexical_choice import LexicalOption, choose_lexeme
from debilgi.language.lexicon import WordAnalysis
from debilgi.language.morphology import deictic_counterpart, person_cell
from debilgi.language.planning import ReplyContext
from debilgi.language.premise_reasoning import lexical_premise
from debilgi.language.productive_nlg import (
    OF_WHAT,
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    DependencyPattern,
    SemanticDependency,
)
from debilgi.language.relation_reasoning import (
    analyze_relation_question,
    reason_about_relation,
)
from debilgi.language.request_focus import focus_request, is_response_control
from debilgi.language.semantic_graph import (
    extract_meanings,
    goal_effect,
    infer_meanings,
    learned_result_link,
    matches_proposition,
    meaning_query,
    proposition_key,
    subject_of,
    with_subject,
)
from debilgi.language.structured_utterance import (
    StructuredUtterance,
    TokenInterpretation,
    analyze_structured_utterance,
)
from debilgi.language.time_spans import told_apart
from debilgi.language.valency import ValencySlot, predicate_valency

_CONTENT_PREDICATES = frozenset(
    {
        "знать",
        "помнить",
        "вспомнить",
        "понять",
        "понимать",
        "слышать",
        "услышать",
        "читать",
        "прочитать",
        "узнать",
        "рассказать",
        "сообщить",
        "описать",
        "объяснить",
    }
)
_REPORT_PREDICATES = frozenset({"услышать", "слышать", "прочитать", "читать"})
_INTERNAL_STATE_PREDICATES = frozenset(
    {
        "знать",
        "понимать",
        "помнить",
        "хотеть",
        "мочь",
        "уметь",
    }
)
_ACTION_BEARING_MODAL_PREDICATES = frozenset({"мочь", "уметь", "хотеть"})
_NEXT_ACTION_MARKERS = frozenset({"теперь", "дальше", "сейчас", "потом"})
_INTERROGATIVES = frozenset({"что", "кто", "какой", "где", "куда", "когда", "как", "сколько"})
_QUESTION_ROLE = {
    "где": "location",
    "куда": "location",
    "откуда": "location",
    "когда": "manner",
    "как": "manner",
    "почему": "cause",
    "зачем": "cause",
}


@dataclass(frozen=True, slots=True)
class DialogueObjective:
    kind: str
    predicate: str | None
    question_word: str | None
    topics: tuple[str, ...]
    known_roles: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class SemanticEvidence:
    evidence_id: str
    kind: str
    text: str
    thought: ClauseThought


@dataclass(frozen=True, slots=True)
class DerivedPlan:
    plan: MessagePlan
    operation: str
    premises: tuple[SemanticEvidence, ...]
    answer_slot: str | None = None
    patterns: tuple[DependencyPattern, ...] = ()

    @property
    def confidence(self) -> float:
        return self.plan.claim.confidence


@dataclass(frozen=True, slots=True)
class PlanningResult:
    objective: DialogueObjective
    proposals: tuple[DerivedPlan, ...]
    evidence: tuple[SemanticEvidence, ...]
    unresolved: tuple[str, ...]
    event_hole: dict | None = None


@dataclass(frozen=True, slots=True)
class ResponseDecision:
    mode: str
    reason: str
    act: str
    parse_confidence: float
    intent_confidence: float
    fact_confidence: float | None
    expression_confidence: float | None = None
    ambiguous_slot: str | None = None
    alternatives: tuple[str, ...] = ()
    expected_information_gain: float = 0.0
    allow_hook_question: bool = False
    turn_kind: str | None = None
    tone: tuple[str, ...] = ()
    confidence_level: str = "answer"
    target_meaning: str | None = None
    rule_id: str | None = None
    rule_weight: float = 0.0
    rule_source_ids: tuple[str, ...] = ()
    activation: float = 0.0
    input_features: tuple[str, ...] = ()
    target_features: tuple[str, ...] = ()
    mixture: tuple[tuple[str, float], ...] = ()
    known_slots: tuple[tuple[str, str, str], ...] = ()
    hypothesis: tuple[tuple[str, str], ...] = ()
    compatible_supports: tuple[dict, ...] = ()
    selection_context: dict | None = None

    def __post_init__(self):
        if self.act == "withhold":
            object.__setattr__(self, "confidence_level", "silence")


def plans_for_claim_result(result, structure) -> tuple[DerivedPlan, ...]:
    """The same graph operation serves interlocutor and direct parser requests."""
    from debilgi.language.canonical_claims import self_query

    goal = reader_goal(structure)
    records = tuple(
        SemanticEvidence(
            c.claim_id, "canonical_claim", c.source_event_id, answer_thought(c, result.query)
        )
        for c in result.claims
    )
    from debilgi.config import thought_parts_enabled

    if thought_parts_enabled() and goal.question_word:
        # «Кто купил?» asks of whom it is so: those of whom it is not are named only for want of
        # anyone else
        denies = "не" in {t.surface.casefold() for t in structure.tokens}
        records = tuple(r for r in records if r.thought.negated == denies) or records
    if thought_parts_enabled() and goal.question_word == "как":
        records = tuple(replace(r, thought=_as_a_name(r.thought)) for r in records)
    return tuple(
        DerivedPlan(
            MessagePlan(goal, r.thought),
            "retrieve_self_claim" if self_query(result.query) else "retrieve_proposition",
            (r,),
            goal.question_word,
        )
        for r in records
    )


def _as_a_name(thought: ClauseThought) -> ClauseThought:
    """«Меня зовут Коля» is kept as one who calls another; asked how someone is called, the one
    who «calls» is the name."""
    roles = {d.role: d.argument for d in thought.dependencies}
    name, who = roles.get("subject"), roles.get("direct_object")
    if thought.predicate.lemma != "звать" or name is None or who is None or len(roles) != 2:
        return thought

    def bare(a: ConceptArgument) -> ConceptArgument:
        return replace(a, grammatical_case="nominative", head=replace(a.head, features=(
            *((k, v) for k, v in a.head.features if k != "case"), ("case", "nominative"))))

    return replace(
        thought, predicate=replace(thought.predicate, lemma="называться", surface="называться"),
        predicate_class="copular", dependencies=(
            SemanticDependency("subject", bare(who)),
            SemanticDependency("predicate_complement", bare(name))))


def _of_someone_new(context) -> ClauseThought | None:
    """«Пришёл Дарбу?»: a new word in it is someone's name, and it is not asked of the agent."""
    from debilgi.language.own_talk import new_names, new_words
    from debilgi.language.semantic_graph import read_thoughts

    text = getattr(context, "written_prompt", "") or getattr(context, "prompt", "")
    if not (new := new_words(text) | new_names(text)):
        return None
    asked = [t for t in read_thoughts(text, perspective="user") if t.clause_kind == "question"]
    return asked[0] if len(asked) == 1 and any(
        d.role == "subject" and d.argument.head.surface.casefold() in new
        for d in asked[0].dependencies) else None


def read_whole_question(context) -> ClauseThought | None:
    """(``DEBILGI_THOUGHT_ANSWER``) The one question the thought reader reads whole in the turn
    about a person other than the agent: the asker («Откуда я?»), someone they speak of («А
    откуда он?», «Где живёт Петя?»), and which part is asked. None when the flag is off, when the
    turn is not read so («Норм, сам как?», «Сколько у меня братьев?»), or when it asks of the
    agent itself or of what a thing is («Как дела?»): those have their own ways."""
    from debilgi.config import own_word_enabled, thought_answer_enabled, thought_parts_enabled
    from debilgi.language import whose
    from debilgi.language.no_doer import nobodys
    from debilgi.language.semantic_graph import called, read_thoughts

    text = getattr(context, "written_prompt", "") or getattr(context, "prompt", "")
    if not thought_answer_enabled() or not text:
        return None
    asked = [t for t in read_thoughts(text, perspective="user") if t.clause_kind == "question"]
    if len(asked) != 1 or asked[0].focus_role is None:
        return None
    subject = next((d.argument.head for d in asked[0].dependencies if d.role == "subject"), None)
    if thought_parts_enabled() and (nobodys(asked[0]) or whose.asked(asked[0])):
        return asked[0]  # (parts) with nobody for it: «Кому пришлось уйти?», «Что можно открыть?»
    if subject is not None and subject.lemma == "я" and thought_parts_enabled():
        # (parts) of the agent itself too: «Ты откуда?», «На каком факультете ты учишься?»
        return asked[0]
    if (thought_parts_enabled() and subject is not None and subject.part_of_speech == "noun"
            and asked[0].predicate_class == "copular"
            and asked[0].focus_role == "predicate_complement"
            and any(d.role == "predicate_complement"
                    and d.argument.head.part_of_speech == "adjective"
                    for d in asked[0].dependencies)):
        # (parts) which one of its kind: «Какое у тебя хобби?», «Какие планы на вечер?»
        return asked[0]
    if own_word_enabled() and subject is not None and subject.part_of_speech == "noun" and (
            asked[0].predicate_class == "copular" and any(
                d.role == asked[0].focus_role == "predicate_complement" and any(
                    m.lemma == "такой" for m in d.argument.postmodifiers)
                for d in asked[0].dependencies)):
        return asked[0]  # (own word) «Что такое соль?»: «Я не знаю, что такое соль»
    if own_word_enabled() and subject is not None and subject.part_of_speech == "noun" and (
            asked[0].predicate.lemma == "называться"):
        return asked[0]  # («Как зовут кота?», «Как называется этот город?»)
    if subject is None or subject.lemma == "я" or not (
            subject.part_of_speech == "pronoun" or called(subject)
            # («как происходит передача тепла?»: a thing that does something is asked of whole)
            or thought_parts_enabled() and asked[0].predicate_class == "lexical"
            and asked[0].focus_role != "subject"):
        return None
    return asked[0]


def _whether_nobodys(context) -> ClauseThought | None:
    """(``DEBILGI_THOUGHT_PARTS``) «Можно открыть окно?», «Маше надо идти домой?»: the one doing
    with nobody for it that a turn asks yes or no of."""
    from debilgi.config import thought_parts_enabled
    from debilgi.language.no_doer import nobodys
    from debilgi.language.semantic_graph import read_thoughts

    text = getattr(context, "written_prompt", "") or getattr(context, "prompt", "")
    if not thought_parts_enabled() or not text:
        return None
    asked = read_thoughts(text, perspective="user")
    return asked[0] if len(asked) == 1 and asked[0].clause_kind == "question" and (
        asked[0].focus_role is None) and nobodys(asked[0]) else None


def _tells(structure, goal) -> bool:
    """(``DEBILGI_THOUGHT_INTENT``) The line asks nothing: no clause of it asks, it asks for no
    slot, holds no question («скажи, где…») and does not end as a question. It tells («Я живу
    в Омске») or sets a thought to hold («Представь, что я живу в Москве»); not «я ведь в
    Омске живу?»."""
    from debilgi.config import thought_parts_enabled

    return (not goal.question_word
            and not structure.text.rstrip().endswith("?")
            and bool(structure.clauses)
            and all(c.clause_kind in {"statement", "command"} or thought_parts_enabled()
                    and c.clause_kind == "fragment" for c in structure.clauses)
            and not any(link.relation == "ccomp:interrogative"
                        for link in structure.clause_links))


def _about_agent(query) -> bool:
    from debilgi.language.canonical_claims import self_query

    return self_query(query)


def _offered_question(structure) -> ClauseThought | None:
    """(``DEBILGI_THOUGHT_READING``) «у тебя есть желание или страх?»: the question that offers
    two things, as one thought whose differing argument names both, joined by «или», so the
    limit retells the question asked, not one half of it. Off, or no such question: ``None``."""
    from debilgi.config import thought_reading_enabled
    from debilgi.language.semantic_graph import read_thoughts

    if not thought_reading_enabled():
        return None
    offered = [t for t in read_thoughts(structure) if "alternative" in t.evidence]
    if len(offered) != 2:
        return None
    one, other = offered
    differ = [i for i, (a, b) in enumerate(zip(one.dependencies, other.dependencies, strict=False))
              if a != b]
    if len(one.dependencies) != len(other.dependencies) or len(differ) != 1:
        return None
    at = differ[0]
    first, second = one.dependencies[at], other.dependencies[at]
    joined = replace(first, argument=replace(first.argument, postmodifiers=(
        *first.argument.postmodifiers, ConceptLexeme("или", "или", "conjunction"),
        second.argument.head)))
    dependencies = list(one.dependencies)
    dependencies[at] = joined
    return replace(one, dependencies=tuple(dependencies),
                   evidence=tuple(e for e in one.evidence if e != "alternative"))


def _whether_it_is(context: ReplyContext) -> ClauseThought | None:
    """«Рома врач?»: whether one is that; the word order of asking takes the place of a verb."""
    from debilgi.config import thought_asking_enabled
    from debilgi.language.semantic_graph import _ME, _YOU, _about, read_thoughts

    if not thought_asking_enabled():
        return None
    text = getattr(context, "written_prompt", "") or getattr(context, "prompt", "")
    asked = read_thoughts(text, perspective="user")
    if len(asked) != 1 or asked[0].clause_kind != "question" or asked[0].negated or (
            asked[0].predicate_class != "copular") or asked[0].focus_role is not None or (
            "guess" in asked[0].evidence) or _about(asked[0], _ME) or _about(asked[0], _YOU) or {
            d.role for d in asked[0].dependencies} != {"subject", "predicate_complement"} or any(
            d.argument.head.part_of_speech not in {"noun", "adjective"}
            for d in asked[0].dependencies):
        return None
    return asked[0]


def knowledge_limit_plan(context: ReplyContext) -> DerivedPlan | None:
    """Bind an epistemic assertion to the unfilled query, without asserting its body."""
    from debilgi.language.semantic_graph import parse_proposition

    result, structure = context.claim_result, context.structure
    if result is None or result.status != "Unknown":
        return None
    goal = reader_goal(structure)
    query = result.query
    from debilgi.config import thought_intent_enabled

    if thought_intent_enabled() and _tells(structure, goal) and not _about_agent(query):
        # (intent) the line tells, it asks nothing: what it tells is now known from the one
        # who told it, and not having known it before is no reply to it
        return None
    # The clause is retold by the bot: the interlocutor's possessives turn to the addressee's.
    question = parse_proposition(
        structure, allow_question=True, possessive_deixis=True, irrealis=True, tree=True,
        action_object=True,
    )
    from debilgi.language.canonical_claims import self_query

    if self_query(query):
        nouns = [
            t
            for t in structure.tokens
            if t.semantic_role == "predicate_complement" and t.part_of_speech == "noun"
        ]
        if query.predicate == "быть" and not goal.question_word and len(nouns) == 1:
            modifiers = tuple(
                ConceptLexeme(t.lemma, t.surface, t.part_of_speech, t.grammatical_features)
                for t in structure.tokens
                if t.semantic_role == "predicate_complement" and t.part_of_speech == "adjective"
            )
            question = ClauseThought(
                ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
                (
                    SemanticDependency(
                        "subject", ConceptArgument(ConceptLexeme("я", "я", "pronoun"))
                    ),
                    SemanticDependency(
                        "predicate_complement",
                        ConceptArgument(
                            ConceptLexeme(
                                nouns[0].lemma,
                                nouns[0].surface,
                                "noun",
                                nouns[0].grammatical_features,
                            ),
                            modifiers=modifiers,
                            grammatical_case="nominative",
                        ),
                    ),
                ),
                predicate_class="copular",
                confidence=0.86,
            )
        elif (
            query.predicate == "быть"
            and goal.question_word == "что"
            and any(t.lemma == "у" for t in structure.tokens)
        ):
            question = ClauseThought(
                ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
                (
                    SemanticDependency(
                        "subject", ConceptArgument(ConceptLexeme("что", "что", "pronoun"))
                    ),
                    SemanticDependency(
                        "location",
                        ConceptArgument(
                            ConceptLexeme("я", "я", "pronoun"),
                            preposition="у",
                            grammatical_case="genitive",
                        ),
                    ),
                ),
                predicate_class="existential",
                confidence=0.86,
            )
    if question is None and goal.question_word in {"где", "кто"} and goal.subject:
        subject = deictic_counterpart(goal.subject[0], possessives=False) or goal.subject[0]
        question = ClauseThought(
            ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
            (
                SemanticDependency(
                    "subject", ConceptArgument(ConceptLexeme(subject, subject, "pronoun"))
                ),
            ),
            predicate_class="copular",
            confidence=0.86,
        )
    if (
        question is None
        and goal.question_word
        and goal.addressed
        and self_query(query)
        and query.predicate
        and query.requested_role
        and query.predicate != "быть"
    ):
        # An open slot about the agent's own action whose clause the proposition reader cannot
        # take whole (a modal without its infinitive: «что ты хочешь?»): the limit is still
        # about that predicate of the agent, the slot being the asked word.
        clause = next((c for c in structure.clauses if c.predicate_index is not None), None)
        tense = clause.semantic_time.tense if clause and clause.semantic_time else None
        question = ClauseThought(
            ConceptLexeme(
                query.predicate, query.predicate, "verb", (("tense", tense or "present"),)
            ),
            (SemanticDependency("subject", ConceptArgument(ConceptLexeme("я", "я", "pronoun"))),),
            predicate_class="lexical",
            confidence=0.86,
        )
    offered = None
    if question is None and not goal.question_word:
        question = offered = _offered_question(structure)
    whole = read_whole_question(context)
    if whole is not None and not goal.question_word and (word := next((
            d.argument.head for d in whole.dependencies if d.role == whole.focus_role), None)
            ) is not None and (word.surface == "чего" or word.features == OF_WHAT):
        goal = replace(goal, question_word=word.surface)  # («Чего боится Ларс?»)
    from debilgi.language import whose

    if whole is not None and whose.asked(whole):
        goal = replace(goal, question_word=whose.WHOSE)
    of_another = None if goal.question_word or question is not None and any(
        d.role == "subject" and d.argument.head.lemma != "я"
        for d in question.dependencies) else _of_someone_new(context)
    whole = whole if goal.question_word else None
    asked_word = next((d.argument.head.lemma for d in whole.dependencies
                       if d.role == whole.focus_role), None) if whole is not None else None
    read_whole = whole is not None and (question is None or not any(
        d.role == whole.focus_role and (
            # («Что Глеб подарил Насте?»: «Насте» in the place of «что» is the wrong word)
            asked_word is None or d.argument.head.lemma == asked_word)
        for d in question.dependencies))
    if whole is not None and (whole.predicate_class == "copular" or whose.asked(whole) or any(
            d.role == "subject" and d.argument.head.lemma == "я" for d in whole.dependencies)):
        read_whole = True  # (parts) understood once, not read a second time from the words
    if read_whole:
        # (``DEBILGI_THOUGHT_ANSWER``) «Откуда я?», «Кем я работаю?»: the proposition reader
        # cannot take it whole, or loses the asked word; the thought reader holds both. What is
        # not known is that question, retold as it reads it
        question = whole
    if of_another is not None:
        question, read_whole = of_another, True
    from debilgi.language.being import asked_whole
    from debilgi.language.no_doer import nobodys
    from debilgi.language.scales import asked_whole as asked_of_order
    from debilgi.language.semantic_graph import asked_price

    if (being := asked_whole(context) or asked_of_order(context) or asked_price(context) or (
            _whether_nobodys(context) or _whether_it_is(context)
            if not goal.question_word else None)) is not None:
        # (being) «Петя дома?», «Кому скучно?»: understood whole, and retold so
        question, read_whole = replace(being, evidence=(*being.evidence, "read_whole")), True
    condition = None
    if question is None and not goal.question_word:
        # «а если C, то P бы?»: what is unknown is the consequent under the condition,
        # asked in its own mood, not an answer to the whole question.
        from debilgi.language.semantic_graph import conditional_proposition

        conditional = conditional_proposition(structure, possessive_deixis=True)
        if (
            conditional is not None
            and conditional.consequent.predicate.lemma == (query.predicate or "")
            and any(
                d.role == "subject" and d.argument.head.lemma == "я"
                for d in conditional.consequent.dependencies
            )
        ):
            question = conditional.consequent
            if conditional.irrealis:
                question = replace(
                    question,
                    predicate=replace(
                        question.predicate,
                        features=(
                            *(f for f in question.predicate.features if f[0] != "mood"),
                            ("mood", "conditional"),
                        ),
                    ),
                )
            condition = conditional.condition
    implicit_agent = any(
        c.implicit_subject == "addressee" and c.predicate_index is not None
        for c in structure.clauses
    )
    if question is None and implicit_agent and not goal.question_word and self_query(query):
        # A past-tense clause without a subject addresses the bot (the grammar gives it no
        # person to read the subject from). Retell it with the bot as its subject, but only
        # when that clause can be said; otherwise the general limit below stays the answer.
        from debilgi.language.productive_nlg import realize_thought

        retold = parse_proposition(
            structure,
            allow_question=True,
            fallback_subject=ConceptArgument(ConceptLexeme("я", "я", "pronoun")),
            possessive_deixis=True,
            tree=True,
        )
        if retold is not None and realize_thought(retold, limit=1):
            question = retold
            implicit_agent = False
    if (context.response_options and offered is None) or question is None and implicit_agent:
        # (reading) the options a two-way question offers are no answer domain of their own:
        # what is unknown is the question asked, retold
        # An observed answer domain is not a copular proposition A=B.
        # Until its predicate is supported, retain the query scope and express
        # the existing epistemic act without manufacturing an embedded clause.
        from debilgi.language.productive_nlg import unresolved_answer_thought

        assertion = replace(
            unresolved_answer_thought(confidence=structure.confidence),
            evidence=(query.exclude_event_id,),
        )
        return DerivedPlan(
            MessagePlan(
                goal, assertion, knowledge_limit=KnowledgeLimit(query, None, goal.question_word)
            ),
            "express_query_unknown",
            (),
            goal.question_word,
        )
    if question is None or being is None and not (
            query.predicate or query.arguments or read_whole and nobodys(question)):
        return None
    role = query.requested_role or ("direct_object" if query.predicate_parent else None)
    if question.predicate_class == "existential" and goal.question_word == "что":
        role = "subject"
    wh = next((t for t in structure.tokens if t.semantic_role == "question_target"), None)
    if role is None and wh and wh.part_of_speech == "adjective":
        role = "direct_object" if any(c.direct_object_indices for c in structure.clauses) else None
    prep = (
        structure.tokens[wh.index - 1].lemma
        if wh and wh.index and structure.tokens[wh.index - 1].part_of_speech == "preposition"
        else None
    )
    if prep:
        role = "topic"
    if role == "subject" and wh and wh.lemma in {"кто", "что"} and (
            question.predicate_class == "copular") and not any(
            d.role == "predicate_complement" or d.argument.head.lemma == wh.lemma
            for d in question.dependencies):
        role = "predicate_complement"  # «Кто Роман для Юли?»: who does it is named
    if not prep and wh is not None:  # («Что нравится Оле?»: it stands in its place already)
        role = next((d.role for d in question.dependencies
                     if d.argument.head.lemma == wh.lemma), role)
    if read_whole:
        role = question.focus_role  # the thought reader already holds the asked word in its place
    if goal.question_word and role and not any(d.role == role for d in question.dependencies):
        question = replace(
            question,
            dependencies=(
                *question.dependencies,
                SemanticDependency(
                    role,
                    ConceptArgument(
                        ConceptLexeme(
                            goal.question_word,
                            goal.question_word,
                            "adverb" if role in {"location", "cause", "manner"} else "pronoun",
                            wh.grammatical_features if wh else (),
                        ),
                        preposition=prep,
                        grammatical_case=(
                            "nominative"
                            if query.requested_role == "predicate_complement"
                            else dict(wh.grammatical_features).get("case")
                            if wh
                            else None
                        ),
                    ),
                ),
            ),
        )
    question = replace(question, clause_kind="question", focus_role=role)
    # Reuse the epistemic predicate, replacing its old generic answer/topic
    # arguments by an explicitly scoped interrogative complement.
    from debilgi.language.productive_nlg import unresolved_answer_thought

    assertion = unresolved_answer_thought(confidence=0.95)
    assertion = replace(
        assertion,
        dependencies=tuple(d for d in assertion.dependencies if d.role == "subject"),
        evidence=(query.exclude_event_id,),
    )
    from debilgi.config import own_word_enabled

    maybe = _what_may_have_brought(context, question) if own_word_enabled() and (
        question.focus_role == "cause") else None
    return DerivedPlan(
        MessagePlan(
            goal,
            assertion,
            knowledge_limit=KnowledgeLimit(query, question, goal.question_word),
            condition=condition,
            follow_up=maybe,
        ),
        "express_query_unknown",
        (),
        goal.question_word,
    )


def _what_may_have_brought(context, question: ClauseThought) -> ClauseThought | None:
    """«Телефон упал. Телефон не работает.»: asked why, what came before may be asked of."""
    from debilgi.language import because

    lines = {at: n for n, (at, _) in enumerate(context.own_lines)}
    facts = sorted((((lines.get((r.told_last or (r.source_event_id,))[0], -1),
                      r.told_last[1] if r.told_last else 0, n), t)
                    for n, (r, t) in enumerate((r, t) for r in context.meaning_records
                                               if r.kind == "fact" for t in r.conclusions)),
                   key=lambda one: one[0])
    causes, denied = ([(cause, effect) for r in context.meaning_records if r.kind == kind
                       for cause in r.premises for effect in r.conclusions]
                      for kind in ("cause", because.NOT))
    found = because.hunch(question, [t for _, t in facts], causes, denied)
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.unread_parts import sentences_of

    # how they told it («Телефон упал.»), for it to be the cause when they say yes
    lines = [next((s for _, text in reversed(context.own_lines) for s in sentences_of(text)
                   if "?" not in s and [t.predicate.lemma for t in read_thoughts(
                       s, perspective="user")] == [one.predicate.lemma]
                   and because.of(one) & because.words_of(s)), "") for one in found]
    asked = [(one, line) for one, line in zip(found, lines, strict=True) if line]
    return because.asks(*zip(*asked, strict=True)) if asked else None


def decide_response_mode(context, planning, hypotheses=(), **options):
    """Commit the response act before any wording or surface scores exist."""
    decision = _decide_response_mode(context, planning, hypotheses, **options)
    from debilgi.config import thought_dispute_enabled

    if (decision.mode != "silence_or_unknown" or not thought_dispute_enabled()
            or decision.reason in {"not_addressed", "empty_turn"}):
        return decision
    recall = next((p for p in planning.proposals if p.operation == "recall_own_word"), None)
    if recall is None:
        return decision
    # (dispute) the person says of themselves the opposite of their own record and the agent
    # has nothing learned to answer it with: what it remembers is still something to say
    return replace(decision, mode="answer", reason="recall_own_word", act="inform",
                   fact_confidence=recall.confidence, confidence_level="answer",
                   mixture=(("known", 1.0),))


def _decide_response_mode(
    context,
    planning,
    hypotheses=(),
    *,
    clarification_allowed=True,
    observed_reaction=False,
    hook_allowed=True,
    observed_forms=(),
    hypothesis_allowed=True,
):
    """Commit the response act before any wording or surface scores exist."""
    from debilgi.language.dialogue_learning import reactive_act

    structure = context.structure
    intent_confidence = max((h.confidence for h in hypotheses), default=0.0)
    form = context.turn_form
    base = dict(
        parse_confidence=structure.confidence,
        intent_confidence=intent_confidence,
        turn_kind=form.kind if form else None,
        tone=form.tone if form else (),
        selection_context={
            "enabled": False,
            "personality": asdict(context.personality) if context.personality else {},
            "affect": dict(context.affect_features),
            "relation": asdict(context.relation.vector) if context.relation else {},
        },
    )
    if form is not None and (not form.addressed or form.kind == "empty"):
        return ResponseDecision(
            "silence_or_unknown",
            "not_addressed" if not form.addressed else "empty_turn",
            "withhold",
            **base,
            fact_confidence=None,
        )
    bound = next(
        (
            p
            for p in planning.proposals
            if p.operation
            in {
                "ask_unbound_variable",
                "bind_delivered_variable",
                "explain_delivered_basis",
                "verify_reported_position",
                "supposition",
                "opinion",
            }
        ),
        None,
    )
    if bound is not None:
        return ResponseDecision(
            "answer",
            "bound_interrogative_variable",
            "clarify_variable",
            **base,
            fact_confidence=None,
            mixture=bound.plan.mixture,
            known_slots=bound.plan.known_slots,
            activation=(
                context.prior_bot_turn.get("activation", 0.0) if context.prior_bot_turn else 0.0
            ),
        )
    task = context.dialogue_situation.active_task if context.dialogue_situation else None
    if task and task.goal == "perform_utterance":
        return ResponseDecision(
            "answer", "explicit_utterance_request", "perform", **base, fact_confidence=None
        )
    state = context.dialogue_state or analyze_dialogue_state(
        context.prompt,
        context.dialogue_messages,
        structure=structure,
    )
    gap = next(
        (
            r
            for r in state.unresolved_references
            if structure.supported
            and len(structure.clauses) == 1
            # what is told is heard, not asked back: only a question or a request
            # hangs on whom the pronoun means
            and structure.clauses[0].clause_kind in {"question", "command"}
            and r.kind == "explicit_pronoun"
            and len({a.lemma for a in r.alternatives}) >= 2
        ),
        None,
    )
    if gap is not None:
        options = tuple(dict.fromkeys(a.lemma for a in gap.alternatives))[:3]
        return ResponseDecision(
            "clarification" if clarification_allowed else "silence_or_unknown",
            (
                "ambiguous_reference"
                if clarification_allowed
                else "clarification_chain_budget_exhausted"
            ),
            "clarify_reference" if clarification_allowed else "withhold",
            **base,
            fact_confidence=None,
            ambiguous_slot=gap.semantic_role,
            alternatives=options,
            expected_information_gain=log2(len(options)),
        )
    if (
        context.response_options
        and knowledge_limit_plan(context) is not None
        and not any(p.plan.status == "inform" and p.premises for p in planning.proposals)
    ):
        return ResponseDecision(
            "silence_or_unknown",
            "answer_domain_has_no_supported_fact",
            "express_limit",
            **base,
            fact_confidence=None,
        )
    reaction = reactive_act(context.prompt)
    claim_result = context.claim_result
    confirmed_own_action = (
        claim_result is not None
        and claim_result.status == "Known"
        and any(c.source_kind == "agent_observed" for c in claim_result.claims)
        and not any(c.clause_kind == "question" for c in structure.clauses)
    )  # «ну ты же X»: the statement about the agent is verified by its own record
    factual_context = (
        form is None
        or confirmed_own_action
        or planning.objective.kind in {"slot", "polar", "content"}
        or reaction is None
        and any(
            c.predicate_index is not None
            and c.clause_kind == "statement"
            and c.implicit_subject not in {"speaker", "addressee"}
            and not any(
                structure.tokens[i].lemma in {"я", "ты", "мы", "вы"} for i in c.subject_indices
            )
            for c in structure.clauses
        )
    )
    delivered = tuple(
        p
        for p in planning.proposals
        if any(e.kind == "sent_turn" and e.evidence_id.startswith("receipt:") for e in p.premises)
    )
    if (factual_context or delivered) and any(
        p.plan.status == "inform"
        and p.plan.claim.clause_kind != "question"
        or p in delivered
        and p.plan.knowledge_limit is not None
        for p in planning.proposals
    ):
        return ResponseDecision(
            "answer",
            "relevant_evidence_found",
            "inform",
            **base,
            fact_confidence=max(p.confidence for p in planning.proposals),
            mixture=(("known", 1.0),),
            activation=(
                context.prior_bot_turn.get("activation", 0.0)
                if delivered and context.prior_bot_turn
                else 0.0
            ),
            known_slots=tuple(s for p in delivered for s in p.plan.known_slots),
        )

    def free_reaction(act):
        if form is not None and not observed_reaction:
            return ResponseDecision(
                "silence_or_unknown",
                "no_observed_social_form",
                "withhold",
                **base,
                fact_confidence=None,
            )
        cores = [
            f
            for f in observed_forms
            if f.component == "core"
            and f.activation > 0
            and not f.recovery_only
            and (f.clause_kind != "question" or hook_allowed)
        ]
        if observed_forms and not cores:
            return ResponseDecision(
                "silence_or_unknown",
                "zero_rule_activation",
                "withhold",
                **base,
                fact_confidence=None,
                confidence_level="silence",
            )
        if cores:
            eligible = [f for f in cores if hypothesis_allowed or f.confidence_level == "answer"]
            if not eligible:
                return ResponseDecision(
                    "silence_or_unknown",
                    "hypothesis_chain_budget_exhausted",
                    "withhold",
                    **base,
                    fact_confidence=None,
                    confidence_level="silence",
                )
            winner = max(eligible, key=lambda f: (f.activation, f.support, f.rule_id or ""))
            level = winner.confidence_level
            return ResponseDecision(
                "free_form",
                "activated_transformation",
                act,
                **base,
                fact_confidence=None,
                allow_hook_question=hook_allowed,
                confidence_level=level,
                target_meaning=winner.meaning,
                rule_id=winner.rule_id,
                rule_weight=winner.rule_weight,
                rule_source_ids=tuple(
                    dict.fromkeys(
                        e for f in cores if f.rule_id == winner.rule_id for e in f.evidence_ids
                    )
                ),
                activation=winner.activation,
                input_features=winner.input_features,
                target_features=winner.target_features,
                mixture=winner.mixture,
                known_slots=winner.known_slots,
                hypothesis=winner.hypothesis,
                compatible_supports=tuple(
                    {
                        "meaning": f.meaning,
                        "activation": f.activation,
                        "rule_id": f.rule_id,
                        "rule_weight": f.rule_weight,
                        "source_ids": f.evidence_ids,
                        "hypothesis": f.hypothesis,
                    }
                    for f in sorted(
                        cores, key=lambda f: (-f.activation, -f.support, f.rule_id or "")
                    )[:16]
                ),
            )
        return ResponseDecision(
            "free_form",
            "reactive_" + act,
            act,
            **base,
            fact_confidence=None,
            allow_hook_question=hook_allowed,
        )

    from debilgi.language.canonical_claims import self_query

    explicit_unknown = bool(
        context.claim_result is not None
        and context.claim_result.status == "Unknown"
        and self_query(context.claim_result.query)
        and knowledge_limit_plan(context) is not None
    )
    if (reaction or observed_reaction and form is None) and not explicit_unknown:
        return free_reaction(reaction or "fragment")
    if planning.objective.kind in {"slot", "polar", "content"}:
        expressible = knowledge_limit_plan(context) is not None
        bid = (
            form is not None
            and form.addressed
            and structure.tokens
            and not planning.objective.question_word
            and not any(t.part_of_speech == "noun" for t in structure.tokens)
            and any(
                dict(t.grammatical_features).get("tense") == "future"
                and dict(t.grammatical_features).get("person") == "second"
                for t in structure.tokens
            )
        )
        if (not expressible or bid) and form is not None and form.addressed:
            return free_reaction(form.kind)
        reason = (
            "query_has_no_supported_fact"
            if expressible
            else "unsupported_query_construction"
            if context.claim_result is not None
            else "query_not_executed"
        )
        return ResponseDecision(
            "silence_or_unknown",
            reason,
            "express_limit" if expressible else "withhold",
            **base,
            fact_confidence=None,
        )
    if form is not None and form.addressed:
        return free_reaction(form.kind)
    return ResponseDecision(
        "silence_or_unknown", "no_reactive_evidence", "withhold", **base, fact_confidence=None
    )


def compatible_response_decisions(decision, forms, *, hypothesis_allowed=True, limit=4):
    """Keep the original choice first, then independently supported alternatives.

    The budget bounds extra search, never removes the original reply path.
    Different wording alone does not manufacture another semantic candidate.
    """
    review = decision.selection_context if decision.selection_context is not None else {}
    review["enabled"] = limit > 1
    review["phase"] = "supported"
    yield decision
    if decision.mode != "free_form" or limit <= 1:
        return
    seen = {(decision.target_meaning, decision.hypothesis, False)}
    committed_support = max(
        (
            f.support
            for f in forms
            if f.component == "core" and f.meaning == decision.target_meaning
        ),
        default=0,
    )
    normal = sorted(
        (f for f in forms if not f.recovery_only),
        key=lambda f: (-f.activation, -f.support, f.rule_id or ""),
    )
    recovery = sorted(
        (f for f in forms if f.recovery_only),
        key=lambda f: (f.clause_kind == "question", -f.support, f.rule_id or ""),
    )
    count = 1
    for form in (*normal, *recovery):
        key = (form.meaning, form.hypothesis, form.recovery_only)
        if (
            form.component not in {"core", "reserve"}
            or form.activation <= 0
            or key in seen
            or form.clause_kind == "question"
            and not decision.allow_hook_question
            # An alternative meaning needs independent support too: a one-off observation
            # does not compete with a repeatedly observed committed reaction.
            or not form.recovery_only
            and form.support < 2 <= committed_support
        ):
            continue
        if form.recovery_only:
            if not review.get("failures") or any(c["passed"] for c in review.get("considered", ())):
                review.setdefault("scope_candidates", []).append(
                    {
                        "rule_id": form.rule_id,
                        "meaning": form.meaning,
                        "source_ids": form.evidence_ids,
                        "surface_checked": False,
                        "eligible": False,
                        "reason": "lower_level_not_needed",
                    }
                )
                seen.add(key)
                continue
            review["phase"] = "clarification" if form.clause_kind == "question" else "tone"
            review["reactivation"] = {
                "source": "reader_failure",
                "meaning": form.meaning,
                "level": review["phase"],
                "source_ids": form.evidence_ids,
                "questions": list(review.get("questions", ())),
            }
        elif recovery and count >= limit - 1:
            continue  # reserve one bounded attempt for a supported lower level
        level = form.confidence_level
        if level == "hypothesis" and not hypothesis_allowed:
            continue
        seen.add(key)
        yield replace(
            decision,
            target_meaning=form.meaning,
            rule_id=form.rule_id,
            rule_weight=form.rule_weight,
            rule_source_ids=form.evidence_ids,
            activation=form.activation,
            input_features=form.input_features,
            target_features=form.target_features,
            mixture=form.mixture,
            known_slots=form.known_slots,
            hypothesis=form.hypothesis,
            confidence_level=level,
        )
        count += 1
        if count >= limit:
            return


def response_self_questions(context, forms=(), proposals=(), roles=()):
    """Inspect missing variables using existing graph/state/receipt evidence only.

    ``roles`` (``DEBILGI_THOUGHT_ROLES``): the agent's own «кто? что делает? когда?» to the
    line and the words that answer them, kept beside the other self-questions."""
    from debilgi.language.dialogue_learning import ellipsis_variable

    decision = context.response_decision
    if decision is not None and decision.selection_context is not None:
        decision.selection_context["enabled"] = True
        for proposal in proposals:
            if proposal.plan.deliberation is not decision.selection_context:
                proposal.plan.deliberation["control"] = decision.selection_context
        if decision.mode != "free_form" and not context.response_options:
            from time import perf_counter

            from debilgi.language.communication import PendingText, ResponseComposer

            review = decision.selection_context
            composer = ResponseComposer(context.structure)
            started, previews = perf_counter(), []
            playing = any(dict(p.plan.hypothesis).get("kind") in {"fantasy", "opinion"}
                          for p in proposals)
            for proposal in proposals:
                if len(previews) >= 4 or perf_counter() - started >= 1.0:
                    break
                # (next to a game the honest limit is previewed too, so that it stays viable)
                if not any(e.kind in {"canonical_claim", "sent_turn", "fantasy_frame", "sympathy"}
                           for e in proposal.premises) and not (
                               playing and proposal.plan.knowledge_limit is not None):
                    continue
                message = replace(proposal.plan, answer_shape="sentence", focus_role=None)
                # Inspect the original form, not a recovery, before choosing
                # among proved facts. A failed first choice cannot hide another.
                surfaces = composer.realize(
                    PendingText(message, (*proposal.patterns, *context.dependency_patterns), 3)
                )
                previews.append(
                    {
                        "plan_key": proposal.plan.key,
                        "passed": bool(surfaces),
                        "surfaces": len(surfaces),
                        "source_ids": proposal.plan.claim.evidence,
                    }
                )
            review["fact_previews"] = previews
            review["viable_plan_keys"] = [p["plan_key"] for p in previews if p["passed"]]
    variable = ellipsis_variable(context.prompt)
    prior = context.prior_bot_turn
    state = context.dialogue_state
    slots = tuple(dict.fromkeys(s for f in forms for s in f.known_slots))
    values = [
        {
            "slot": "addressee",
            "answer": context.turn_form.address_evidence
            if context.turn_form and context.turn_form.addressed
            else None,
            "source_ids": (context.source_event_id,),
        },
        {
            "slot": "evaluation_sign",
            "answer": next((f.event_valence for f in forms if f.event_valence is not None), None),
            "source_ids": tuple(dict.fromkeys(e for f in forms for e in f.activation_source_ids)),
        },
        {
            "slot": "time",
            "answer": tuple(
                dict.fromkeys(
                    (k, v)
                    for t in context.structure.tokens
                    for k, v in t.grammatical_features
                    if k == "tense"
                )
            ),
            "source_ids": (context.source_event_id,),
        },
    ]
    # Level 1 of the agent's questions to itself (grammatical relations); causes, «what if»
    # and its own reasons are later levels asked over these answers, not a fixed list.
    from debilgi.language.dialogue_learning import _ROLE_SAID

    values.extend({"slot": role, "asked_as": _ROLE_SAID.get(role), "answer": words,
                   "source_ids": (context.source_event_id,), "asked_of": "line",
                   "level": "cause" if role in {"cause_clause", "condition", "concession"}
                   else "grammar"} for role, words in roles)
    if roles and any(r == "action" for r, _ in roles) and not any(
            r == "cause_clause" for r, _ in roles):
        # Level two: «почему?» is asked of what was done; the line does not tell it
        values.append({"slot": "cause_clause", "asked_as": _ROLE_SAID["cause_clause"],
                       "answer": None, "source_ids": (context.source_event_id,),
                       "asked_of": "line", "level": "cause"})
    if variable:
        bound = prior and not any(p.operation == "ask_unbound_variable" for p in proposals)
        values.append(
            {
                "slot": variable["role"],
                "features": variable.get("features", {}),
                "answer": prior.get("response_text") if bound else None,
                "source_ids": (prior["receipt_id"],) if bound else (),
                "binding": slots,
                "unresolved_references": tuple(r.kind for r in state.unresolved_references)
                if state
                else (),
            }
        )
    return tuple(values)


def self_inquiry(context, roles=()) -> tuple[dict, ...]:
    """(``DEBILGI_THOUGHT_ROLES``) The agent's questions to itself, combined by what it finds:
    each answer decides the next question, and the walk stops when a question adds nothing new.

    It starts from what the person says of themselves now. «Почему?» is asked of it; the line
    itself, or the person's own records, may answer. A told cause opens «а если бы не …?»
    (what would turn without it); no cause opens «чего мне не хватает?», and what is missing
    is something only the person can tell. Every conclusion is then looked at for what it rests
    on («хватает ли сведений?»). Nothing here is said: it is what the agent thinks, kept with the
    turn beside the other self-questions."""
    from debilgi.language.semantic_graph import read_thoughts

    read = read_thoughts(context.written_prompt or context.prompt, perspective="user")
    said = [t for t in read
            if t.clause_kind == "statement" and any(
                d.role in {"subject", "indirect_object"} and d.argument.head.lemma == "ты"
                and not d.argument.modifiers for d in t.dependencies)]
    if not said:
        return ()
    meanings = tuple(context.meaning_records)
    frame = None
    if any(link.relation == "ccomp" for link in context.structure.clause_links) and said[0] in read:
        # «я считаю, что ты не прав»: what the person holds is the clause after «что»; it is
        # what «почему?» is asked of, while the verb that frames it is what invites the question
        content = read[read.index(said[0]) + 1:]
        # (beliefs) the frame holds the clause as its content node: still a bare frame
        if content and not any(d.role not in {"subject", "content"}
                               for d in said[0].dependencies):
            frame, said = said[0], [replace(content[0], clause_kind="statement")]
    # «я опять не высыпаюсь» is the same state as «я не высыпаюсь»: a word that only says how
    # or how often does not make it another one
    thought = replace(said[0], dependencies=tuple(
        d for d in said[0].dependencies if d.argument.head.part_of_speech != "adverb"))
    steps, asked = [], set()
    steps_of: dict = {}

    def name(t):
        return ("не " if t.negated else "") + t.predicate.lemma

    def ask(level, question, answer, sources=(), opened_by=None):
        key = (level, question)
        if key in asked:
            return False  # the same question again tells nothing new
        asked.add(key)
        steps.append({"slot": "inquiry", "level": level, "asked_as": question,
                      "answer": answer, "source_ids": tuple(sources),
                      "opened_by": opened_by, "asked_of": "self"})
        return True

    line_cause = next((words for role, words in roles if role == "cause_clause"), None)
    story = _cause_story(meanings, thought)
    before = story["story"][story["asked_at"] - 1] if story["asked_at"] else None
    if line_cause:
        ask("cause", f"почему {name(thought)}?", line_cause, (context.source_event_id,))
        return tuple(steps)  # the line tells its own cause; the agent takes it as said
    if before is None:
        ask("cause", f"почему {name(thought)}?", None)
        after = story["story"][story["asked_at"] + 1:]
        if after:
            # no cause of it is told, but it is itself a cause: what follows from it is known
            ask("consequence", "к чему это ведёт?", [name(t) for t in after],
                story["records"], opened_by=0)
        ask("metacognition", "чего мне не хватает?", f"cause_of:{name(thought)}",
            opened_by=len(steps) - 1)
        steps[-1]["only_the_person_knows"] = True
        steps_of[id(steps)] = (thought, None, None)
        result = _with_thought(steps, steps_of)
        result.frame = frame
        return result
    ask("cause", f"почему {name(thought)}?", name(before), story["records"][:1])
    steps_of[id(steps)] = (thought, before, story["records"][0])
    turned, kept = _what_if(meanings, replace(before, negated=not before.negated))
    ask("what_if", f"а если бы {name(replace(before, negated=not before.negated))}?",
        [name(t) for t, _ in turned] or (f"kept_by:{kept[1].premises[0].predicate.lemma}"
                                         if kept else None),
        [m for _, m in turned] or ((kept[1].meaning_id,) if kept else ()), opened_by=0)
    missing = []
    if story["beginning"] == "no_record" and story["story"]:
        missing.append("cause_of:" + name(story["story"][0]))
    if turned and kept is None:
        missing.append("untold_causes")
    ask("metacognition", "хватает ли сведений?",
        judgment_grounds("told", story["records"], len(story["records"]), missing),
        story["records"], opened_by=len(steps) - 1)
    return _with_thought(steps, steps_of)


class Inquiry(tuple):
    """The agent's steps of self-questioning, with the person's thought they were asked of and
    the cause their own records told (if any): what a reply can be made of."""

    thought = None
    cause = None
    record = None
    frame = None  # the verb that frames what the person holds («считаю, что …»), if any


def _with_thought(steps, steps_of):
    result = Inquiry(steps)
    result.thought, result.cause, result.record = steps_of.get(id(steps), (None, None, None))
    return result


def inquiry_plans(context, inquiry, asked=None) -> tuple:
    """(``DEBILGI_THOUGHT_ROLES``) What the agent's own questions found, as things it may say.

    Where its records hold the person's cause of what they say now, it checks that cause with
    them, as a question («ты не высыпаешься, потому что ты не можешь уснуть?»): they told it
    of an earlier time, and now may differ. Where only the person knows the cause, it asks
    them («почему ты устал?»), but only of what people here were asked the cause of when they
    said it of themselves (``AskedWords.why_of``): «почему ты живёшь в Москве?» is a question
    nobody here asks.
    Either competes with the learned reactions; the choice is the arbiter's, as for every
    reply."""
    from debilgi.language.communication import ClarificationNeed

    thought = getattr(inquiry, "thought", None)
    if thought is None:
        return ()
    goal = reader_goal(context.structure)
    source = context.source_event_id or "current_turn"
    said = _said_back(replace(thought, evidence=(source,)))
    if inquiry.cause is not None:
        confidence = 0.8  # the person's own word, of another time
        gain = -sum(p * log2(p) for p in (confidence, 1 - confidence))
        plan = MessagePlan(goal, replace(said, clause_kind="statement", confidence=confidence),
                           reason=_said_back(inquiry.cause),
                           clarification=ClarificationNeed(
                               "cause", (inquiry.cause.predicate.lemma,
                                         thought.predicate.lemma), gain),
                           deliberation={"self_inquiry": list(inquiry)})
        return (DerivedPlan(plan, "check_told_cause", (SemanticEvidence(
            inquiry.record, "learned_cause", context.prompt, said),), "почему"),)
    invites = (getattr(inquiry, "frame", None) or thought).predicate.lemma
    if any(step.get("only_the_person_knows") for step in inquiry) and asked is not None and (
            invites in asked.why_of):
        why = SemanticDependency("cause", ConceptArgument(ConceptLexeme(
            "почему", "почему", "adverb")))
        question = replace(said, clause_kind="question", focus_role="cause",
                           dependencies=(*said.dependencies, why), confidence=0.7)
        plan = MessagePlan(goal, question, speech_act="question",
                           mixture=(("curiosity", 1.0),),
                           deliberation={"self_inquiry": list(inquiry)})
        return (DerivedPlan(plan, "curiosity", (SemanticEvidence(
            source, "self_inquiry", context.prompt, thought),), "почему"),)
    return ()


def response_act_plan(context, decision, forms=()):
    """A social act or concrete reference question has a plan before its form."""
    from debilgi.language.communication import ClarificationNeed

    goal = reader_goal(context.structure)
    if decision.mode == "clarification":
        if decision.ambiguous_slot is None:
            return None
        # Ask which reference the user intends. Repeating two factual
        # alternatives ("X left or Y left?") would presuppose an unproved event.
        questions = tuple(
            ClauseThought(
                ConceptLexeme("спрашивать", "спрашивать", "verb", (("tense", "present"),)),
                (
                    SemanticDependency(
                        "subject", ConceptArgument(ConceptLexeme("ты", "ты", "pronoun"))
                    ),
                    SemanticDependency(
                        "topic",
                        ConceptArgument(
                            ConceptLexeme(value, value, "noun"),
                            preposition="о",
                            grammatical_case="prepositional",
                        ),
                    ),
                ),
                clause_kind="question",
                confidence=0.95,
                evidence=(context.source_event_id,),
            )
            for value in decision.alternatives
        )
        return DerivedPlan(
            MessagePlan(
                goal,
                questions[0],
                additional_claims=questions[1:],
                clarification=ClarificationNeed(
                    decision.ambiguous_slot,
                    decision.alternatives,
                    decision.expected_information_gain,
                ),
            ),
            "clarify_interlocutor:reference",
            (),
        )
    if decision.mode == "free_form":
        review = decision.selection_context or {}
        forms = tuple(
            replace(f, component="core") if f.recovery_only else f
            for f in forms
            if not f.recovery_only or review.get("phase") in {"tone", "clarification"}
        )
        cores = [f for f in forms if f.component == "core"
                 and (decision.target_meaning is None or f.meaning == decision.target_meaning)
                 and (f.clause_kind != "question" or decision.allow_hook_question)]
        # Input features have already propagated through the learned exchange graph: the
        # strongest meaning is bound without a table of acts and their priorities.
        winner = max(cores, key=lambda f: (f.activation, f.relevance, f.support,
                                           f.rule_id or ""), default=None)
        if winner is None:
            return None
        act = ClauseThought(
            ConceptLexeme(winner.meaning, winner.meaning, "dialogue_act"), (),
            clause_kind="fragment", predicate_class="dialogue_act",
            evidence=tuple(dict.fromkeys(
                e for f in forms if f.meaning == winner.meaning for e in f.evidence_ids)),
        )
        confidence = decision.activation or (winner.activation if winner.rule_id else 1.0)
        if review.get("enabled"):
            seen, members, residual = set(), [], 1.0
            for f in sorted(forms, key=lambda f: -f.activation):
                if (
                    f.component != "core"
                    or f.meaning != decision.target_meaning
                    or f.recovery_only != (review.get("phase") in {"tone", "clarification"})
                ):
                    continue
                independent = set(f.evidence_ids) - seen
                if not independent:
                    continue
                strength = f.activation * len(independent) / max(1, len(set(f.evidence_ids)))
                residual *= 1 - min(0.95, strength)
                seen.update(independent)
                members.append(
                    {"rule_id": f.rule_id, "source_ids": sorted(independent), "strength": strength}
                )
            confidence = max(confidence, min(0.95, 1 - residual))
            review.setdefault("coalitions", {})[decision.target_meaning] = {
                "members": members,
                "strength": confidence,
                "independent_sources": len(seen),
            }
        thought = replace(act, confidence=confidence)
        return DerivedPlan(
            MessagePlan(
                goal,
                thought,
                speech_act=decision.act,
                mixture=decision.mixture,
                known_slots=decision.known_slots,
                hypothesis=decision.hypothesis,
                deliberation=review,
            ),
            "compose_reaction:" + winner.meaning,
            (),
        )
    return None


def objective_for(structure: StructuredUtterance) -> DialogueObjective:
    goal = reader_goal(structure)
    clause = next(
        (c for c in reversed(structure.clauses) if c.clause_kind == "question"),
        next(iter(structure.clauses), None),
    )
    predicate = (
        structure.tokens[clause.predicate_index].lemma
        if clause is not None and clause.predicate_index is not None
        else None
    )
    topics = tuple(
        dict.fromkeys(
            structure.tokens[i].lemma
            for c in structure.clauses
            for comp in c.complements
            if comp.role == "topic"
            for i in comp.object_indices
            if structure.tokens[i].part_of_speech in {"noun", "adjective", "number"}
        )
    )
    # The request is identified by its information slot and grounded topic,
    # not by a whitelist of verbs. New predicates can therefore participate
    # without adding another scripted branch.
    content_request = bool(
        goal.question_word
        and any(comp.role == "topic" for c in structure.clauses for comp in c.complements)
    ) or bool(clause and clause.clause_kind == "command" and goal.topics)
    kind = (
        "content"
        if content_request
        else "slot"
        if goal.question_word
        else "polar"
        if any(c.clause_kind == "question" for c in structure.clauses)
        else "command"
        if any(c.clause_kind == "command" for c in structure.clauses)
        else "respond"
    )
    return DialogueObjective(
        kind, predicate, goal.question_word, topics or goal.topics, goal.known_roles
    )


def _lexeme(token: TokenInterpretation, *, speaker: str | None = None) -> ConceptLexeme:
    lemma, surface = token.lemma, token.corrected_form or token.surface
    features = dict(token.grammatical_features)
    counterpart = deictic_counterpart(lemma) if speaker == "user" else None
    if counterpart:
        cell = person_cell(counterpart)
        lemma = surface = counterpart
        if cell and cell[2] == "personal":
            features["person"] = cell[0]
    return ConceptLexeme(
        lemma,
        surface,
        token.part_of_speech,
        tuple(features.items()),
        token.entity_kind,
        token.participant.ref if token.participant else None,
    )


@told_apart
def statement_thought(
    text: str | StructuredUtterance, *, speaker: str | None = None
) -> ClauseThought | None:
    """Conservatively preserve one proposition, including its qualifications.

    Unsupported relations are rejected, never silently removed to obtain a
    simpler but materially different fact.
    """
    structure = (
        text if isinstance(text, StructuredUtterance) else analyze_structured_utterance(text)
    )
    if structure.corrections or any(c.unsupported for c in structure.clauses):
        return None
    if len(structure.clauses) != 1:
        return None
    c = structure.clauses[0]
    if c.predicate_index is not None and c.subject_indices:
        verb_features = dict(structure.tokens[c.predicate_index].grammatical_features)
        subjects = tuple(structure.tokens[index] for index in c.subject_indices)
        # A dependency guess must not turn an omitted first/second-person
        # subject into a visible noun ("ногти потеряешь" -> "ногти потеряют").
        if verb_features.get("person") in {"first", "second"} and all(
            token.part_of_speech != "pronoun" for token in subjects
        ):
            return None
    if (
        c.clause_kind not in {"statement", "fragment"}
        or c.coordinations
        or c.modal_lemmas
        or (not c.subject_indices and not (speaker and c.implicit_subject == "speaker"))
        or (c.predicate_index is None and c.implicit_predicate != "быть")
    ):
        return _recover_topic_subject_thought(structure)
    used = {c.predicate_index} if c.predicate_index is not None else set()

    def argument(indices: tuple[int, ...], preposition: str | None = None):
        heads = [
            i
            for i in indices
            if structure.tokens[i].part_of_speech in {"noun", "pronoun", "number", "verb"}
        ]
        if not heads:
            heads = list(indices[-1:])
        if len(heads) != 1:
            return None
        index = heads[0]
        modifiers = set(indices) - {index}
        # Parser role groups may omit adjacent attributive adjectives.
        before = index - 1
        while before >= c.token_start and structure.tokens[before].part_of_speech == "adjective":
            modifiers.add(before)
            before -= 1
        if any(structure.tokens[i].part_of_speech != "adjective" for i in modifiers):
            return None
        used.update((index, *modifiers))
        token = structure.tokens[index]
        return ConceptArgument(
            _lexeme(token, speaker=speaker),
            tuple(_lexeme(structure.tokens[i], speaker=speaker) for i in sorted(modifiers)),
            preposition=preposition,
            grammatical_case=dict(token.grammatical_features).get("case"),
        )

    dependencies = []
    if not c.subject_indices and speaker == "user" and c.implicit_subject == "speaker":
        dependencies.append(
            SemanticDependency(
                "subject",
                ConceptArgument(ConceptLexeme("ты", "ты", "pronoun")),
            )
        )
    for role, indices in (
        ("subject", c.subject_indices),
        ("direct_object", c.direct_object_indices),
        ("indirect_object", c.indirect_object_indices),
        ("predicate_complement", c.predicate_complement_indices),
        ("action_complement", c.action_complement_indices),
    ):
        if indices:
            arg = argument(indices)
            if arg is None:
                return None
            dependencies.append(SemanticDependency(role, arg))
    for complement in c.complements:
        if complement.role not in {"topic", "location", "location_or_destination"}:
            return None
        prep = structure.tokens[complement.preposition_index].lemma
        arg = argument(complement.object_indices, prep)
        if arg is None:
            return None
        used.add(complement.preposition_index)
        dependencies.append(
            SemanticDependency(
                "location" if complement.role.startswith("location") else "topic",
                arg,
            )
        )
    for token in structure.tokens:
        if (
            token.index not in used
            and token.part_of_speech == "adverb"
            and token.lemma not in {"возможно", "наверное", "якобы", "вероятно"}
        ):
            from debilgi.language.whole_line import adverb_role

            dependencies.append(SemanticDependency(
                adverb_role(token.surface, dependencies), ConceptArgument(_lexeme(token))))
            used.add(token.index)
    remaining = [
        t
        for t in structure.tokens
        if t.index not in used
        and t.surface[:1].isalnum()
        and t.lemma not in {"не", "это"}
        and not (t.semantic_role == "function_word" and t.lemma in {"а", "то", "ну", "да"})
        and not (
            t.semantic_role == "pragmatic_marker"
            and (
                t.part_of_speech == "interjection"
                or (
                    bool(t.pragmatic_functions)
                    and set(t.pragmatic_functions)
                    <= {
                        "coarse_emphasis",
                        "turn_management",
                        "parenthetical_attention_marker",
                        "summary_or_topic_shift",
                    }
                )
            )
        )
    ]
    # Unbound content and particles may change scope or certainty.
    if remaining:
        return _recover_topic_subject_thought(structure)
    predicate = (
        _lexeme(structure.tokens[c.predicate_index])
        if c.predicate_index is not None
        else ConceptLexeme("быть", "быть", "verb", (("tense", "present"),))
    )
    return ClauseThought(
        predicate,
        tuple(dependencies),
        negated=c.negated,
        confidence=min(0.92, max(0.72, c.confidence)),
        predicate_class="copular" if c.predicate_index is None else "lexical",
        semantic_time=c.semantic_time,
        scopes=c.scopes,
        parser_version=structure.parser_version,
        source_event_id=structure.source_event_id,
    )


def _recover_topic_subject_thought(structure: StructuredUtterance) -> ClauseThought | None:
    """Recover a subject split by discourse particles or quantifiers.

    The parser can label the topical noun as unassigned when a discourse
    particle (``-то``/``а``) precedes it. We recover the dependency from the
    token roles and morphology, without tying it to particular vocabulary.
    """
    if len(structure.clauses) != 1:
        return None
    clause = structure.clauses[0]
    tokens = structure.tokens
    if clause.predicate_index is None or not clause.action_complement_indices:
        return None
    predicate = _lexeme(tokens[clause.predicate_index])
    action = tokens[clause.action_complement_indices[0]]
    if action.part_of_speech != "verb":
        return None
    subject = next((tokens[i] for i in clause.subject_indices), None)
    topical_noun = next(
        (
            token
            for token in tokens
            if token.part_of_speech == "noun" and token.semantic_role == "unassigned_content"
        ),
        None,
    )
    quantifier = next(
        (
            tokens[i]
            for i in clause.subject_indices
            if tokens[i].part_of_speech in {"pronoun", "adjective"}
        ),
        None,
    )
    if topical_noun is None or subject is None or quantifier is None:
        return None
    head_token = _lexeme(topical_noun)
    head_features = dict(head_token.features)
    # The quantifier determines the noun's agreement in this construction;
    # the parser's isolated genitive reading is a surface ambiguity.
    head_features.update({"case": "nominative", "number": "plural"})
    head = replace(head_token, features=tuple(head_features.items()))
    dependencies = (
        SemanticDependency(
            "subject",
            ConceptArgument(head, modifiers=(_lexeme(quantifier),), grammatical_case="nominative"),
        ),
        SemanticDependency("action_complement", ConceptArgument(_lexeme(action))),
    )
    return ClauseThought(
        predicate,
        dependencies,
        confidence=min(0.88, clause.confidence + 0.12),
    )


def _record(kind: str, text: str, thought: ClauseThought) -> SemanticEvidence:
    key = hashlib.sha256(f"{kind}|{text}".encode()).hexdigest()[:20]
    evidence_id = f"premise:{key}"
    return SemanticEvidence(
        evidence_id, kind, text, replace(thought, evidence=(evidence_id, *thought.evidence))
    )


def _terms(thought: ClauseThought) -> set[str]:
    return {
        thought.predicate.lemma,
        *(
            lexeme.lemma
            for dep in thought.dependencies
            for lexeme in (dep.argument.head, *dep.argument.modifiers)
        ),
    }


def _proposition_key(thought: ClauseThought) -> tuple:
    from debilgi.language.semantic_graph import proposition_key

    return proposition_key(thought, signed=False)


def _conflicted(record: SemanticEvidence, records: list[SemanticEvidence]) -> bool:
    from debilgi.language.canonical_claims import bound_participants

    key = _proposition_key(record.thought)
    scope = bound_participants(record.thought)
    return any(
        other.thought.negated != record.thought.negated
        and _proposition_key(other.thought) == key
        and bound_participants(other.thought) == scope
        for other in records
    )


def _supports(objective: DialogueObjective, thought: ClauseThought) -> bool:
    roles = {d.role: d.argument.head.lemma for d in thought.dependencies}
    topics = set(objective.topics) - _INTERROGATIVES
    if objective.kind == "content" and not topics:
        return False
    if topics and not topics <= _terms(thought):
        return False
    if objective.kind in {"slot", "polar"}:
        if objective.predicate and thought.predicate.lemma != objective.predicate:
            return False
        if any(
            lemma not in _INTERROGATIVES and roles.get(role) != lemma
            for role, lemma in objective.known_roles
        ):
            return False
        wanted = _QUESTION_ROLE.get(objective.question_word)
        if wanted and wanted not in roles:
            return False
    return bool(topics or objective.predicate)


def _is_incomplete_modal_request(
    structure: StructuredUtterance,
    objective: DialogueObjective,
) -> bool:
    """Tell a complete modal question from one that inherited its action.

    Russian freely omits an already mentioned infinitive: ``можешь?`` can be
    a full conversational turn while still being an incomplete proposition.
    Treating the finite modal itself as sufficient loses the action and makes
    the planner search evidence for an unbound ``can`` relation.
    """

    if objective.kind != "polar" or objective.predicate not in _ACTION_BEARING_MODAL_PREDICATES:
        return False
    for clause in reversed(structure.clauses):
        if clause.predicate_index is None:
            continue
        predicate = structure.tokens[clause.predicate_index]
        if predicate.lemma != objective.predicate:
            continue
        return not any(
            token.index != clause.predicate_index
            and token.part_of_speech == "verb"
            and "INFN" in token.grammemes
            for token in structure.tokens[clause.token_start : clause.token_end]
        )
    return False


def resolve_evidence_context(context: ReplyContext) -> ReplyContext:
    """Recover an omitted request from a labelled turn, never from bot wording."""
    active_task = (
        context.dialogue_situation.active_task if context.dialogue_situation is not None else None
    )
    if (
        active_task is not None
        and (
            active_task.source_event_id == context.source_event_id
            or active_task.objective.target_event_id == context.source_event_id
        )
        and active_task.goal == "repair_shared_model"
        and not is_response_control(context.turn_prompt or context.prompt)
    ):
        if active_task.kind == "response_quality_repair":
            passed_agent_turn = False
            for message in reversed(context.consultation_messages):
                speaker, separator, previous = message.partition(": ")
                if not separator:
                    continue
                if speaker.casefold() == "agent":
                    passed_agent_turn = True
                    continue
                if (
                    speaker.casefold() == "user"
                    and passed_agent_turn
                    and not is_response_control(previous)
                    and content_lemmas(previous)
                ):
                    return replace(
                        context,
                        prompt=previous,
                        turn_prompt=context.turn_prompt or context.prompt,
                        focus_reason="repair_previous_answer_request",
                        dialogue_state=None,
                    )
        # A correction is new evidence about the shared model.  Replacing it
        # with an older unanswered question recreates the very error it reports.
        return replace(
            context,
            turn_prompt=context.turn_prompt or context.prompt,
            focus_reason="active_repair_task",
        )
    if (
        context.dialogue_state
        and context.dialogue_state.exchange
        and (context.dialogue_state.exchange.status == "matched")
    ):
        return context
    focus = focus_request(
        context.turn_prompt or context.prompt,
        context.consultation_messages,
        open_request=(
            active_task.objective.request_text
            if active_task and active_task.goal == "answer_question"
            else None
        ),
    )
    context = replace(
        context,
        prompt=focus.request_text,
        turn_prompt=focus.turn_text,
        response_options=focus.alternatives,
        focus_reason=focus.reason,
        dialogue_state=None if focus.request_text != context.prompt else context.dialogue_state,
    )
    structure = context.structure
    objective = objective_for(structure)
    incomplete_modal = _is_incomplete_modal_request(structure, objective)
    from debilgi.language.dialogue_learning import exchange_analysis

    if (
        context.turn_form is not None
        and context.turn_form.kind == "question"
        and not incomplete_modal
        and not is_response_control(context.turn_prompt or context.prompt)
    ):
        # A new missing slot belongs to this turn. Replacing "which one?" by
        # the earlier action question would turn an honest gap into a repeat.
        return replace(context, focus_reason="current_question_form")
    # Contact starts an episode even when an earlier question was unanswered.
    # Only an actual continuation licenses recovering an older request below.
    if is_contact_request(context.prompt) or exchange_analysis(context.prompt)[1] == "greeting":
        return replace(context, focus_reason="current_contact_new_episode")
    if (
        focus.reason in {"current_question", "answer_control_keeps_request"}
        and not incomplete_modal
    ):
        return context
    contact = is_contact_request(context.prompt)
    if not contact and (
        objective.topics or statement_thought(context.structure, speaker="user") is not None
    ):
        return context
    if (
        objective.kind == "respond"
        and content_lemmas(context.prompt)
        and any(
            clause.clause_kind == "statement" and clause.predicate_index is not None
            for clause in structure.clauses
        )
    ):
        return context
    from debilgi.language.request_focus import is_invention_request

    # A request with its own predicate/slot is independent of earlier requests.
    if is_invention_request(context.turn_prompt or context.prompt, bare=False):
        return context  # «расскажи что-нибудь смешное» asks for play, not the earlier answer
    if (
        objective.kind in {"slot", "polar"}
        and (objective.predicate or objective.known_roles)
        and not incomplete_modal
    ) or (objective.kind == "command" and objective.predicate not in _CONTENT_PREDICATES):
        return context
    from debilgi.language.dialogue_learning import ellipsis_variable

    elliptical_cause = ellipsis_variable(context.prompt)
    if (
        elliptical_cause
        and elliptical_cause.get("relation") == "cause"
        and context.prior_bot_turn is None
    ):
        # "Why?" asks for a cause, not for the earlier question: substituting that question
        # would answer a different kind of request. With no delivered turn to bind to,
        # the variable stays unbound and is asked about.
        return replace(context, focus_reason="elliptical_request_recovery")
    continuation = (
        incomplete_modal
        or is_response_control(context.turn_prompt or context.prompt)
        or objective.kind == "command"
        and objective.predicate in _CONTENT_PREDICATES
        or objective.predicate in _ACTION_BEARING_MODAL_PREDICATES
        and not any(c.action_complement_indices for c in structure.clauses)
        or bool(
            structure.clauses
            and structure.clauses[0].elliptical
            and objective.question_word
            and not objective.topics
        )
    )
    if not continuation:
        return context
    for message in reversed(context.consultation_messages):
        speaker, sep, text = message.partition(": ")
        if not sep or speaker.casefold() != "user":
            continue
        prior_structure = analyze_structured_utterance(text)
        prior = objective_for(prior_structure)
        prior_incomplete_modal = _is_incomplete_modal_request(prior_structure, prior)
        if (
            prior.kind in {"content", "slot", "polar"}
            and (prior.topics or prior.predicate or prior.known_roles)
            and not prior_incomplete_modal
        ) or (contact and prior.kind == "respond" and statement_thought(text, speaker="user")):
            return replace(context, prompt=text, dialogue_state=None)
        # Do not chase an older request across a new substantive user turn.
        if prior.topics or statement_thought(text, speaker="user") is not None:
            break
    return context


def proposition_sentences(text: str) -> tuple[str, ...]:
    """Split explicit sentence boundaries; unsupported clauses remain rejected. The first letters
    of a name («В. П. Мишин») and a town («в г. Омске») end nothing."""
    return tuple(part.strip() for part in re.split(
        r"(?<=[.!?])(?<!\b[A-ZА-ЯЁ][.])(?<![^\W\d_]\sг[.])\s+(?=[A-ZА-ЯЁ])", text) if part.strip())


def plan_from_evidence(
    context: ReplyContext,
    analyses: tuple[WordAnalysis, ...] = (),
    *,
    explore_meanings: bool = False,
) -> PlanningResult:
    """What there is to answer, thought through for as long as something new comes of it; where the
    server's guard stopped that and nothing was found, it is said that it was not thought through,
    which is no «I do not know»."""
    from debilgi.language import thinking

    with thinking.of_a_turn() as turn:
        planned = _thought_through(context, analyses, explore_meanings=explore_meanings)
        if not turn.stopped or any(p.plan.status == "inform" for p in planned.proposals) or (
                context.structure is None or not any(
                    c.clause_kind == "question" for c in context.structure.clauses)):
            return planned
        from debilgi.reckoning.written import as_answer

        asked = context.written_prompt or context.prompt
        claim = replace(as_answer("Не успел додумать до конца."), confidence=0.7)
        plan = DerivedPlan(MessagePlan(reader_goal(context.structure), claim), "infer_on_records", (
            SemanticEvidence(context.source_event_id or "current_turn", "current_turn", asked,
                             claim),))
        return PlanningResult(replace(planned.objective, kind="slot"), (plan,), plan.premises, ())


def _thought_through(
    context: ReplyContext,
    analyses: tuple[WordAnalysis, ...] = (),
    *,
    explore_meanings: bool = False,
) -> PlanningResult:
    planned = _plan_from_evidence(context, analyses, explore_meanings=explore_meanings)
    from debilgi.config import event_hole_enabled
    if event_hole_enabled() and any(u.startswith("event_hole:") for u in planned.unresolved):
        return planned
    if context.asked is not None:
        planned = _as_asked(context, planned)
    from debilgi.config import thought_asking_enabled

    goal = reader_goal(context.structure)
    asks = context.structure is not None and any(
        c.clause_kind == "question" for c in context.structure.clauses)
    if thought_asking_enabled() and asks and context.claim_result is not None and not any(
            p.plan.status == "inform" for p in planned.proposals) and (
            known := _plan_on_records(replace(context, claim_result=None), goal)):
        # (whatever else the question looked like, what was told here answers it)
        return PlanningResult(planned.objective, known, known[0].premises, ())
    if asks and thought_asking_enabled() and _wants_a_number(context):
        # («Сколько стран содержат …?» is not answered by «Амазония содержит …»)
        planned = replace(planned, proposals=tuple(
            p for p in planned.proposals if p.operation != "retrieve_proposition"
            or _tells_a_number(p.plan.claim)))
    if asks and thought_asking_enabled() and _of_them_all(context):
        planned = replace(planned, proposals=tuple(
            p for p in planned.proposals if p.operation != "retrieve_proposition"))
    if asks and (new := _of_someone_new(context)) is not None:
        # («Зелибо спит?» is not answered by «Рома спит»)
        who = next(d.argument.head.lemma for d in new.dependencies if d.role == "subject")
        planned = replace(planned, proposals=tuple(
            p for p in planned.proposals if p.operation != "retrieve_proposition" or any(
                who in {d.argument.head.lemma, d.argument.head.surface.casefold()}
                for d in p.plan.claim.dependencies)))
    from debilgi.reckoning.on_table import is_unknown

    # (an ability that found nothing to work with has not answered for the others, and what they
    # agree on is said in its place)
    informs = [p for p in planned.proposals if p.plan.status == "inform"]
    lacking = [p for p in informs if is_unknown(p.plan.claim)]
    if len(informs) == len(lacking) and (shown := _plan_shown(context, goal)) and (
            not lacking or shown[0].plan.follow_up is not None):
        objective = planned.objective if planned.objective.kind in {"slot", "polar"} else replace(
            planned.objective, kind="slot")
        return PlanningResult(objective, shown, shown[0].premises, ())
    return planned


def _wants_a_number(context: ReplyContext) -> bool:
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.reckoning.asked import asks_how_many

    asked = read_thoughts(context.written_prompt or context.prompt, perspective="user")
    return len(asked) == 1 and asked[0].clause_kind == "question" and asks_how_many(asked[0])


def _of_them_all(context: ReplyContext) -> bool:
    """«Сколько всего яблок?»: what one of them has does not say it."""
    from debilgi.reckoning import listed

    return listed.asks_of_all(context.written_prompt or context.prompt, [
        text for _, text in context.own_lines])


def _tells_a_number(claim: ClauseThought) -> bool:
    return any(w.part_of_speech == "number" or w.surface[:1].isdigit() or dict(
        w.features).get("count") for d in claim.dependencies
        for w in (d.argument.head, *d.argument.modifiers))


def _as_asked(context: ReplyContext, planned: PlanningResult) -> PlanningResult:
    """(``DEBILGI_THOUGHT_ASKING``) What was planned to the question a line was heard as, and where
    nothing answers it, the told line that has the answer in it word for word; where there are
    things to choose from, the one of them that it names."""
    from debilgi.language import asking
    from debilgi.language.loose_reading import LOOSE
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.reckoning.written import as_answer

    asked, goal = context.asked, reader_goal(context.structure)

    def said(text: str, premises=()) -> PlanningResult:
        claim = as_answer(text)
        plan = DerivedPlan(MessagePlan(goal, claim), "infer_on_records", (
            SemanticEvidence(context.source_event_id or "current_turn", "told_line",
                             asked.told.line if asked.told else asked.line, claim), *premises))
        objective = planned.objective
        return PlanningResult(objective if objective.kind in {"slot", "polar"} else replace(
            objective, kind="slot"), (plan,), plan.premises, ())

    found = next((p for p in planned.proposals if p.operation == "infer_on_records"
                  and p.plan.status == "inform" and "guess" not in p.plan.claim.evidence), None)
    if asked.options:
        for text in (*((_named_in(found.plan.claim),) if found else ()),
                     *((asked.told.answer,) if asked.told else ())):
            if (option := asking.chosen(asked, text)) is not None:
                return said(f"{option.mark} {option.text}", found.premises if found else ())
        if (option := _that_is_so(context)) is not None:
            return said(f"{option.mark} {option.text}")
    if asked.told is not None and not any(
            p.plan.status == "inform" and ("guess" not in p.plan.claim.evidence or any(
                # («вася пошёл школа»: what it was taken to say, not the line over again)
                LOOSE in t.evidence for t in read_thoughts(asked.told.line, perspective="user")))
            for p in planned.proposals) and not _is_no_more(context, asked.told.line):
        return said(asked.told.line.strip())
    return planned


def _is_no_more(context: ReplyContext, line: str) -> bool:
    """Whether what a told line says is so no longer after what was told since."""
    from debilgi.language import stands
    from debilgi.language.aftermath import lived_through
    from debilgi.language.semantic_graph import standing_facts

    records = [r for r in context.meaning_records if r.kind == "fact"]
    told = tuple(t for r in sorted(records, key=lambda r: _told_order(
        (r.told_last or (r.source_event_id,))[0])) for t in r.conclusions)
    since = lived_through(told)
    were, are = ({proposition_key(t) for t in standing_facts(facts)} for facts in (told, since))
    are -= {proposition_key(t) for t in stands.so_no_more(since)}
    at = {event for event, text in context.own_lines if line in text}
    return any(k in were and k not in are for r in records if r.source_event_id in at
               for k in map(proposition_key, r.conclusions))


def _named_in(claim: ClauseThought) -> str:
    words = []
    for d in claim.dependencies:
        if d.argument.head.part_of_speech == "as_said":  # («12 * 3 - 6 = 30»: what it comes to)
            words.append(d.argument.head.surface.rpartition("=")[2])
            continue
        words += [m.surface for m in d.argument.modifiers] + [d.argument.head.surface] + [
            m.surface for m in d.argument.postmodifiers]
    return " ".join(words)


def _that_is_so(context: ReplyContext):
    """The one thing to choose from that is so when asked about by itself: «Рекс это зверь?»."""
    yes, no = [], []
    for option, text in zip(context.asked.options, context.asked.each, strict=False):
        text = " ".join(part for part in (context.asked.before, text) if part)
        alone = replace(context, prompt=text, written_prompt=text, turn_prompt=text,
                        input_meaning=None, claim_result=None, asked=None)
        got = _plan_on_records(alone, reader_goal(analyze_structured_utterance(text)))
        found = next((p for p in got if p.plan.status == "inform"
                      and "guess" not in p.plan.claim.evidence), None)
        if found is not None:
            (no if found.plan.claim.negated or "correction" in found.plan.claim.evidence
             else yes).append(option)
    if len(yes) == 1:
        return yes[0]
    left = [o for o in context.asked.options if o not in no]
    return left[0] if not yes and len(left) == 1 and len(no) > 1 else None


def _plan_from_evidence(
    context: ReplyContext,
    analyses: tuple[WordAnalysis, ...] = (),
    *,
    explore_meanings: bool = False,
) -> PlanningResult:
    context = resolve_evidence_context(context)
    structure = context.structure
    goal, objective = reader_goal(structure), objective_for(structure)
    state = context.dialogue_state or analyze_dialogue_state(
        context.prompt, context.dialogue_messages, structure=structure
    )
    bindings = dict(state.resolved_bindings)
    if bindings:
        known = tuple((role, bindings.get(role, lemma)) for role, lemma in objective.known_roles)
        objective = replace(objective, known_roles=known)
        goal = replace(goal, known_roles=known)
        if objective.kind == "content" and not objective.topics and "topic" in bindings:
            objective = replace(objective, topics=(bindings["topic"],))
            goal = replace(goal, topics=objective.topics)
    from debilgi.config import event_hole_enabled, thought_answer_enabled
    hole = None
    if event_hole_enabled() and thought_answer_enabled():
        from debilgi.language.event_hole import direct_hole, field_value

        hole = direct_hole(context, goal)
        if hole is not None and hole.status == "ready":
            # The ordinary direct event matcher filled the actual requested
            # role. Use that scoped report before the free scalar recognizers.
            assert hole.record is not None and hole.fact is not None and hole.filled is not None
            r, fact, filled = hole.record, hole.fact, hole.filled
            # The answer keeps the original report's full qualifiers, not a
            # shortened restatement with other event fields silently lost.
            position = hole.occurrence
            assert position is not None
            claim = replace(fact, evidence=(*filled.evidence, *fact.evidence,
                          f"answer_on:{proposition_key(fact)!r}",
                          f"event_hole:{r.source_event_id}:{hole.role}:{position}"))
            source_text = next(text for source, text in context.own_lines
                               if source == r.source_event_id)
            reported_hypothesis = hole.source_receipt is not None and hole.source_receipt.get(
                "epistemic_status") == "hypothesis"
            premise = SemanticEvidence(r.meaning_id,
                "attributed_report" if reported_hypothesis else "learned_fact",
                source_text, replace(fact, evidence=(r.source_event_id, *fact.evidence)))
            shape = select_answer_shape(objective, claim)
            receipt = {
                "status": hole.status, "source_event": r.source_event_id,
                "meaning_id": r.meaning_id, "claim_ids": r.claim_ids,
                "requested_role": hole.role, "occurrence": hole.occurrence,
                "value": field_value(fact.dependencies[position].argument), "predicate": fact.predicate.lemma,
                "polarity": not fact.negated, "source": hole.source_receipt,
                "canonical_requested_role": context.claim_result.query.requested_role
                if context.claim_result is not None else None,
                "alternatives": hole.alternatives, "residual": hole.residual,
                "operation": "native_direct_match", "refill_consistent": True,
            }
            # The field is determined in the human's report, not independently
            # established as world truth. Use the existing attributed-content
            # realization for a reported hypothesis rather than bare assertion.
            if reported_hypothesis:
                receipt["surface_mode"] = "attributed_prior_report"
                carrier = _user_report_frame(claim.evidence)
                plan = DerivedPlan(MessagePlan(goal, carrier, recalled=claim,
                    deliberation={"event_hole": receipt}), "tell_held_thought",
                    (premise,), goal.question_word)
            else:
                receipt["surface_mode"] = "supported_report"
                plan = DerivedPlan(MessagePlan(goal, claim, answer_shape=shape.mode,
                    focus_role=shape.focus_role, deliberation={"event_hole": receipt}),
                    "infer_on_records", (premise,), goal.question_word)
            return PlanningResult(objective, (plan,), (premise,), (), receipt)
        if hole is not None and hole.status in {"opposite_only", "ambiguous"}:
            # Do not let a looser arithmetic/text route turn a competing or
            # expressly negative event into a positive numeric observation.
            limit = knowledge_limit_plan(context)
            receipt = {"status": hole.status, "alternatives": hole.alternatives,
                       "source": hole.source_receipt,
                       "operation": "native_direct_match", "refill_consistent": False}
            if limit is None and context.claim_result is not None:
                from debilgi.language.productive_nlg import unresolved_answer_thought
                assertion = unresolved_answer_thought(confidence=0.95)
                limit = DerivedPlan(MessagePlan(goal, assertion,
                    knowledge_limit=KnowledgeLimit(context.claim_result.query,
                                                   hole.question, goal.question_word)),
                    "express_query_unknown", (), goal.question_word)
            if limit is not None:
                limit = replace(limit, plan=replace(limit.plan, deliberation={"event_hole": receipt}))
                return PlanningResult(objective, (limit,), limit.premises,
                                      (f"event_hole:{hole.status}",), receipt)
            return PlanningResult(objective, (), (), (f"event_hole:{hole.status}",), receipt)
    if written := _plan_on_who_saw(context, goal) or _plan_in_signs(
            context, goal) or _plan_whose(context, goal):
        # («Чему равно F?»: whatever its words look like, an amount is asked)
        asked = objective if objective.kind in {"slot", "polar"} else replace(
            objective, kind="slot")
        return PlanningResult(asked, written, written[0].premises, ())
    # Self content comes exclusively from the same canonical graph. Corpus and
    # personality may shape the realization, never fill an absent biography.
    from debilgi.language.canonical_claims import self_query

    if context.claim_result is not None and (
        self_query(context.claim_result.query)
        or objective.kind in {"slot", "polar"}
        and context.claim_result.claims
    ):
        if not self_query(context.claim_result.query):
            semantic = _plan_meaning_graph(context, goal)
            if semantic:
                evidence = tuple(dict.fromkeys(p for s in semantic for p in s.premises))
                return PlanningResult(objective, semantic, evidence, ())
        elif not context.claim_result.claims and (taste := _plan_own_taste(context, goal)):
            # (preferences) its own choices are its own record too: what it took over what
            # else it could have taken, said as a guess about itself
            return PlanningResult(objective, taste, taste[0].premises, ())
        records = tuple(
            SemanticEvidence(
                c.claim_id,
                "canonical_claim",
                c.source_event_id,
                answer_thought(c, context.claim_result.query),
            )
            for c in context.claim_result.claims
        )
        proposals = plans_for_claim_result(context.claim_result, structure)
        if not proposals and (limit := knowledge_limit_plan(context)) is not None:
            proposals = (limit,)
        return PlanningResult(
            objective, proposals, records, () if records else ("query_has_no_supported_fact",)
        )
    records: list[SemanticEvidence] = []
    semantic = _plan_meaning_graph(context, goal)
    if semantic:
        evidence = tuple(dict.fromkeys(p for proposal in semantic for p in proposal.premises))
        if objective.kind == "respond" and semantic[0].operation == "infer_on_records":
            objective = replace(objective, kind="slot")  # (it was asked, and this is the answer)
        return PlanningResult(objective, semantic, evidence, ())
    if reflected := _reflect(context, goal):
        if objective.kind == "respond":
            objective = replace(objective, kind="slot")
        return PlanningResult(objective, (reflected,), reflected.premises, ())
    modal_capability_question = any(
        clause.predicate_index is not None
        and structure.tokens[clause.predicate_index].lemma in {"мочь", "уметь"}
        for clause in structure.clauses
    )
    capability = (
        assess_capability_question(
            structure,
            analyses=analyses,
            context_messages=context.dialogue_messages,
            knowledge_facts=context.knowledge_facts,
            study_completed=True,
            perspective=context.perspective,
        )
        if modal_capability_question
        else None
    )
    if capability is not None and not capability.supported:
        record = _record(
            "capability_reasoning",
            " ".join((capability.action_lemma, capability.reason, *capability.evidence)),
            capability.thought,
        )
        plan = DerivedPlan(
            MessagePlan(goal, record.thought),
            "resolve_capability",
            (record,),
            "polarity",
            capability.patterns,
        )
        return PlanningResult(objective, (plan,), (record,), ())
    relation_frame = analyze_relation_question(structure)
    if relation_frame is not None:
        object_terms = set(relation_frame.object_lemmas)
        has_lexical_evidence = any(
            bool({word.lemma, word.normalized_form} & object_terms)
            and bool(
                word.personal_interpretation
                or word.local_meaning
                or word.selected_meaning
                or word.dictionary_meanings
            )
            for word in analyses
        )
        has_reference_evidence = any(
            bool(object_terms & (set(content_lemmas(title)) | {title.casefold().replace("ё", "е")}))
            and bool(definition)
            for title, definition in context.reference_definitions
        )
        relation = reason_about_relation(
            relation_frame,
            analyses,
            context.reference_definitions,
            study_completed=has_lexical_evidence or has_reference_evidence,
        )
        relation_thought = relation.productive_thought
        if relation_thought is not None:
            evidence_text = " ".join(
                (
                    relation.object_lemma or relation_frame.object_surface,
                    *relation.evidence_terms,
                )
            ).strip()
            record = _record("relation_reasoning", evidence_text, relation_thought)
            plan = DerivedPlan(
                MessagePlan(goal, record.thought),
                "resolve_relation",
                (record,),
                "quantity" if relation_frame.query_quantity else "polarity",
            )
            return PlanningResult(objective, (plan,), (record,), ())
    exchange = state.exchange
    if exchange and exchange.status == "matched" and exchange.bound_proposition is not None:
        evidence = tuple(e for e in (exchange.question_event_id, exchange.answer_event_id) if e)
        kind = (
            "statement"
            if exchange.obligation.expected_role in {"cause", "name", "polarity"}
            else "question"
        )
        thought = replace(exchange.bound_proposition, clause_kind=kind, evidence=evidence)
        record = _record("bound_user_answer", exchange.answer_message, thought)
        plan = DerivedPlan(
            MessagePlan(goal, record.thought),
            "integrate_user_answer",
            (record,),
            exchange.obligation.expected_role,
        )
        return PlanningResult(objective, (plan,), (record,), ())
    for text in dict.fromkeys(
        sentence
        for fact in (*context.knowledge_facts, *context.required_facts)
        for sentence in proposition_sentences(fact)
    ):
        thought = statement_thought(text)
        if thought is not None and not (
            any(
                lexeme.lemma in {"я", "мы", "мой", "наш"}
                for dependency in thought.dependencies
                for lexeme in (
                    dependency.argument.head,
                    *dependency.argument.modifiers,
                    *dependency.argument.postmodifiers,
                )
            )
        ):
            records.append(_record("knowledge", text, thought))
    for claim in context.assertion_memory.assertions:
        if claim.speaker != "agent" and context.claim_result is None:
            records.append(_record("dialogue_report", claim.source_event_id, claim.thought))
    if context.claim_result is not None:
        for claim in context.claim_result.claims:
            thought = answer_thought(claim, context.claim_result.query)
            records.append(
                SemanticEvidence(claim.claim_id, "canonical_claim", claim.source_event_id, thought)
            )
    legacy_reports = context.proposition_reports if context.claim_result is None else ()
    for source_event_id, text in legacy_reports:
        thought = statement_thought(text, speaker="user")
        if thought is not None:
            records.append(_record("remembered_user_report", source_event_id, thought))
    for report in context.dialogue_reports:
        thought = replace(
            report.thought, evidence=(report.question_event_id, report.answer_event_id)
        )
        records.append(_record("remembered_dialogue_answer", report.answer_text, thought))
    for word in analyses:
        target = word.lemma or word.normalized_form
        chosen = word.personal_interpretation or word.local_meaning or word.selected_meaning
        meanings = (chosen,) if chosen else word.dictionary_meanings
        # Competing senses need sense resolution; frequency is not proof.
        if len(meanings) != 1:
            continue
        options = [
            LexicalOption(target, target, meanings[0], evidence=(word.sense_id or word.source,))
        ]
        options.extend(
            LexicalOption(link.target, link.target, meanings[0], evidence=word.relation_evidence)
            for link in word.typed_relations
            if link.relation == "synonym"
        )
        choice = choose_lexeme(target, tuple(options))
        if choice is not None:
            target = choice.option.lemma
        premise = lexical_premise(meanings[0])
        if premise is None:
            continue
        thought = ClauseThought(
            ConceptLexeme("являться", "являться", "verb", (("tense", "present"),)),
            (
                SemanticDependency(
                    "subject", ConceptArgument(ConceptLexeme(target, target, "noun"))
                ),
                SemanticDependency(
                    "predicate_complement",
                    replace(premise.category, grammatical_case="instrumental"),
                ),
            ),
            confidence=0.86,
        )
        records.append(_record("lexical_meaning", f"{target}: {meanings[0]}", thought))
    proposals: list[DerivedPlan] = []
    if objective.kind in {"content", "slot", "polar"}:
        for record in records:
            if record.kind != "canonical_claim" and not _supports(objective, record.thought):
                continue
            if _conflicted(record, records):
                continue
            # A claim that someone knows X is not the content of X.
            if (
                objective.kind == "content"
                and record.thought.predicate.lemma in _CONTENT_PREDICATES
            ):
                continue
            shape = select_answer_shape(objective, record.thought)
            proposals.append(
                DerivedPlan(
                    MessagePlan(
                        goal, record.thought, answer_shape=shape.mode, focus_role=shape.focus_role
                    ),
                    "retrieve_proposition",
                    (record,),
                    objective.question_word,
                )
            )
    # Reconstruct what was actually said from labelled dialogue, not a report
    # about the success/failure of processing it.
    if (
        context.claim_result is None
        and objective.kind in {"content", "slot"}
        and objective.predicate in _REPORT_PREDICATES
    ):
        for message in reversed(context.consultation_messages):
            speaker, sep, text = message.partition(": ")
            if not sep or speaker.casefold() != "user" or not text.strip():
                continue
            if objective.topics and not set(objective.topics) <= set(content_lemmas(text)):
                continue
            thought = ClauseThought(
                ConceptLexeme("написать", "написать", "verb", (("tense", "past"),)),
                (
                    SemanticDependency(
                        "subject", ConceptArgument(ConceptLexeme("ты", "ты", "pronoun"))
                    ),
                    SemanticDependency(
                        "direct_object",
                        ConceptArgument(
                            ConceptLexeme(
                                text, f"«{text.strip()}»", "noun", entity_kind="quoted_claim"
                            )
                        ),
                    ),
                ),
                confidence=0.95,
            )
            record = _record("quoted_user_turn", text, thought)
            proposals.append(
                DerivedPlan(
                    MessagePlan(goal, record.thought),
                    "attribute_dialogue_turn",
                    (record,),
                    objective.question_word,
                )
            )
            break
    if not proposals and objective.kind in {"respond", "command"}:
        current = statement_thought(context.structure, speaker="user")
        if current is not None and bindings:
            current = replace(
                current,
                dependencies=tuple(
                    replace(
                        dep,
                        argument=replace(
                            dep.argument,
                            head=replace(
                                dep.argument.head,
                                lemma=bindings[dep.role],
                                surface=bindings[dep.role],
                                part_of_speech="noun",
                            ),
                        ),
                    )
                    if dep.role in bindings
                    else dep
                    for dep in current.dependencies
                ),
            )
        if current is not None:
            record = _record("current_user_report", context.prompt, current)
            records.append(record)
            # Continue the actual topic with another remembered proposition.
            # Personal pronouns cannot connect otherwise unrelated memories.
            anchors = {
                dep.argument.head.lemma
                for dep in current.dependencies
                if dep.argument.head.part_of_speech == "noun"
            }
            for remembered in records[:-1]:
                if _conflicted(remembered, records):
                    continue
                if remembered.kind == "lexical_meaning" or not anchors.intersection(
                    _terms(remembered.thought)
                ):
                    continue
                if remembered.thought.predicate.lemma == current.predicate.lemma:
                    continue
                proposals.append(
                    DerivedPlan(
                        MessagePlan(goal, remembered.thought),
                        "continue_from_memory",
                        (record, remembered),
                    )
                )
            for continuation in search_continuations(goal, current, evidence_id=record.evidence_id):
                proposals.append(
                    DerivedPlan(
                        continuation.plan,
                        continuation.operation,
                        (record,),
                    )
                )
            valency = predicate_valency(current.predicate.lemma)
            present = {d.role for d in current.dependencies}
            if current.negated and current.predicate.lemma in _INTERNAL_STATE_PREDICATES:
                slots = ()
            elif valency:
                slots = valency.slots
            elif dict(current.predicate.features).get("transitivity") == "transitive":
                slots = (ValencySlot("direct_object", grammatical_case="accusative"),)
            else:
                slots = ()
            for slot in slots:
                if slot.role in present or slot.role == "subject":
                    continue
                if slot.role not in {"direct_object", "indirect_object", "location"}:
                    continue
                word = "где" if slot.role == "location" else "что"
                arg = ConceptArgument(
                    ConceptLexeme(word, word, "adverb" if word == "где" else "pronoun"),
                    grammatical_case=slot.grammatical_case,
                )
                thought = replace(
                    current,
                    clause_kind="question",
                    response_polarity=None,
                    dependencies=(*current.dependencies, SemanticDependency(slot.role, arg)),
                    focus_role=slot.role,
                    evidence=(record.evidence_id,),
                )
                proposals.append(
                    DerivedPlan(MessagePlan(goal, thought), "request_missing_argument", (record,))
                )
            if (explore_meanings or not proposals) and not (
                current.negated and current.predicate.lemma in _INTERNAL_STATE_PREDICATES
            ):
                for continuation in query_unobserved_relation(
                    goal,
                    current,
                    evidence_id=record.evidence_id,
                ):
                    proposals.append(
                        DerivedPlan(
                            continuation.plan,
                            continuation.operation,
                            (record,),
                        )
                    )
    active_task = (
        context.dialogue_situation.active_task if context.dialogue_situation is not None else None
    )
    if not proposals and active_task is not None:
        resolution = plan_task_resolution(active_task, goal)
        if resolution is not None:
            evidence = SemanticEvidence(
                active_task.task_id,
                "dialogue_task_state",
                resolution.evidence_text,
                resolution.plan.claim,
            )
            records.append(evidence)
            proposals.append(
                DerivedPlan(
                    resolution.plan,
                    resolution.operation,
                    (evidence,),
                    resolution.plan.claim.focus_role,
                )
            )
    unique = {proposal.plan.key: proposal for proposal in proposals}
    if not unique and objective.kind in {"slot", "polar", "content"}:
        limit = knowledge_limit_plan(context)
        if limit is not None:
            unique[limit.plan.key] = limit
    unresolved = (
        ()
        if unique
        else tuple(
            dict.fromkeys(
                s.reason for s in structure.unresolved_slots if s.reason != "requested_slot"
            )
        )
        or (
            "query_has_no_supported_fact"
            if objective.kind in {"slot", "polar", "content"}
            else "no_relevant_continuation",
        )
    )
    return PlanningResult(objective, tuple(unique.values()), tuple(records), unresolved)


def as_it_stands(context: ReplyContext) -> ReplyContext:
    """(``DEBILGI_THOUGHT_APPLY``) What was told and is so no more after what was done since
    («Ключ у Димы.» … «Дима потерял ключ.») is not known any longer."""
    from debilgi.config import thought_apply_enabled
    from debilgi.language import whose
    from debilgi.language.canonical_claims import Unknown
    from debilgi.language.semantic_graph import hedged, proposition_key, standing_facts

    known = context.claim_result
    if thought_apply_enabled() and known is not None and known.status == "Known" and any(
            "guess" in c.thought.evidence for c in known.claims):
        # (told a day ago and nobody showed how long it holds: a guess has its word to be said by)
        known = replace(known, claims=tuple(replace(c, thought=hedged(
            c.thought, tuple(context.hedges))) for c in known.claims))
        context = replace(context, claim_result=known)
    if thought_apply_enabled() and known is not None and known.status == "Known" and (
            of := _asked_whose(context)) is not None and len(those := tuple(
                c for c in known.claims if whose.fits(of, c.thought))) < len(known.claims):
        # («Чей кот спит?») that a cat sleeps does not say it
        return replace(context, claim_result=replace(known, claims=those) if those else Unknown(
            known.query, reports=known.reports))
    if not thought_apply_enabled() or known is None or known.status != "Known" or not all(
            c.thought.predicate.lemma == "быть" for c in known.claims):
        return context
    from debilgi.language import stands, what_kind
    from debilgi.language.aftermath import lived_through
    from debilgi.language.semantic_graph import read_thoughts

    if (of := next((t for t in read_thoughts(context.written_prompt or context.prompt,
                                             perspective="user")
                    if t.clause_kind == "question" and what_kind.asked_of(t)), None)) is not None:
        # («Какого цвета Бернард?») that he is a swan does not say it
        those = tuple(c for c in known.claims if what_kind.fits(of, c.thought))
        if len(those) < len(known.claims):
            return replace(context, claim_result=replace(known, claims=those) if those else Unknown(
                known.query, reports=known.reports))
    told = tuple(t for _, t in sorted(
        ((r, t) for r in context.meaning_records if r.kind == "fact" for t in r.conclusions),
        key=lambda item: (_told_order((item[0].told_last or (item[0].source_event_id,))[0]),
                          (item[0].told_last or (0, 0))[1])))
    if _more_was_told(context, told):
        return replace(context, claim_result=Unknown(known.query, reports=known.reports))
    since = lived_through(told)
    were, are = ({proposition_key(t) for t in standing_facts(facts)} for facts in (told, since))
    are -= {proposition_key(t) for t in stands.so_no_more(since)}
    stand = tuple(c for c in known.claims if (k := proposition_key(c.thought)) not in were
                  or k in are)
    if len(stand) == len(known.claims):
        return context
    return replace(context, claim_result=replace(known, claims=stand) if stand else Unknown(
        known.query, reports=known.reports))


def _asked_whose(context: ReplyContext) -> ClauseThought | None:
    """The question, where it is asked whose something is."""
    from debilgi.language import whose
    from debilgi.language.semantic_graph import read_thoughts

    return next((t for t in read_thoughts(context.written_prompt or context.prompt,
                                          perspective="user")
                 if t.clause_kind == "question" and whose.asked(t)), None)


def _more_was_told(context: ReplyContext, told: tuple[ClauseThought, ...]) -> bool:
    """An amount is asked, and something was told of it since that says no number or was not made
    out («У Пети 10 груш.» … «Груши сгнили.»): the amount told before is no answer."""
    from debilgi.config import thought_numbers_enabled
    from debilgi.language.canonical_claims import _said_to_asker
    from debilgi.language.semantic_graph import read_thoughts

    if not thought_numbers_enabled():
        return False
    from debilgi.reckoning.asked import asks_how_many, changed_since, unheard

    asked = [_said_to_asker(t, None) for t in read_thoughts(
        context.written_prompt or context.prompt, perspective="user")
        if t.clause_kind == "question"]
    return len(asked) == 1 and asks_how_many(asked[0]) and (
        changed_since(asked[0], list(told)) or unheard(asked[0], context.own_lines, tuple(
            (r.source_event_id, t) for r in context.meaning_records if r.kind == "fact"
            for t in r.conclusions)))


def _denies_only(question: ClauseThought, known) -> bool:
    """Whether, asked who or what, all that is known is of those of whom it is not so."""
    return question.focus_role is not None and all(
        answer_thought(c, known.query).negated != question.negated for c in known.claims)


def _of_others_too(question: ClauseThought, known) -> bool:
    """Whether, asked if it is so of someone, something is also known of others («Соня любит
    рыбу» is no answer to «Клёпа любит рыбу?»)."""
    def who(thought):
        return next((d.argument.head.lemma for d in thought.dependencies if d.role == "subject"),
                    None)

    return question.focus_role is None and any(
        who(answer_thought(c, known.query)) != who(question) for c in known.claims)


def _of_the_others(question: ClauseThought, held, single) -> ClauseThought | None:
    """(own word) «Волки играют в футбол?»: what was told of the others called so, of them."""
    from debilgi.language.nuances import as_yours, of_the_others
    from debilgi.language.semantic_graph import moves_on_records

    facts = tuple(t for _, t in held)
    for other in of_the_others(question, facts):
        (way, told), *_ = moves_on_records(other, facts, single=single)
        if way == "answer" and "correction" not in told.evidence:
            return replace(as_yours(told), clause_kind="statement")
    return None


def _names_one(question: ClauseThought, answer: ClauseThought) -> bool:
    """«Кто тигр?» — «Оля тигр», and not what tigers are."""
    asked, given = ({d.role: d.argument.head.lemma for d in t.dependencies}
                    for t in (question, answer))
    return (question.predicate_class == "copular" and asked.get("predicate_complement") == "кто"
            and asked.get("subject") == given.get("predicate_complement"))


def _reflect(context: ReplyContext, goal) -> DerivedPlan | None:
    """Try a local analogy only after the ordinary claims and deductions."""
    from debilgi.config import thought_frames_enabled

    if not thought_frames_enabled():
        return None
    from debilgi.language.adaptive_context import consider, resume
    from debilgi.reckoning.written import as_answer

    asked = context.written_prompt or context.prompt
    own = [text for _, text in context.own_lines]
    delivered = (context.prior_bot_turn or {}).get("response_text")
    result = consider(asked, own) or resume(asked, own, delivered)
    if result is None:
        return None
    sources = {fact.source for fact in result.basis.evidence}
    records = (*context.own_lines, (context.source_event_id or "current_turn", asked))
    evidence = tuple(SemanticEvidence(event, "user_turn", text, as_answer(text))
                     for event, text in records if any(s in text for s in sources))
    claim = as_answer(result.text)
    return DerivedPlan(MessagePlan(goal, claim), "infer_on_records", evidence)


def _plan_in_signs(context: ReplyContext, goal) -> tuple[DerivedPlan, ...]:
    """(``DEBILGI_THOUGHT_NUMBERS``) «Сколько будет 2 + 3?», «x + 2 = 5, чему равен x?»."""
    from debilgi.config import thought_numbers_enabled

    if not thought_numbers_enabled():
        return ()
    from debilgi.language import own_trials, thinking
    from debilgi.reckoning.written import as_answer

    asked = context.written_prompt or context.prompt
    # (with what the person, or the developers, wrote before, where the turn asks for that)
    own = [text for _, text in context.own_lines]
    from debilgi.config import (
        night_native_continue_enabled, temporal_coordinate_enabled, thought_time_enabled,
    )

    receipt = {"attempts": [], "source_event": context.source_event_id,
               "request": asked} if context.night_replay else None
    if receipt is not None and context.night_receipts is not None:
        context.night_receipts.append(receipt)
    continuing = receipt is not None and night_native_continue_enabled()
    temporal=None
    if (temporal_coordinate_enabled() and thought_time_enabled()
            and (not continuing or thinking.goes_on())):
        from debilgi.reckoning.time_ingress import project
        temporal=project(asked,own,clock_at=context.source_timestamp,calendar_zone=context.calendar_zone)
    if receipt is not None:
        receipt["attempts"].append({"route": "temporal_coordinate",
                                    "returned": temporal is not None})
    if continuing and temporal is not None and temporal.status != "ready":
        receipt.setdefault("nonfindings", []).append({
            "route": "temporal_coordinate", "status": temporal.status,
            "result": temporal.answer, "source": temporal.source,
            "projection": temporal.projection, "kernel": temporal.kernel,
            "reason": "not_ready",
        })
        temporal = None
    if temporal is not None:
        said=temporal.answer
        if receipt is not None:
            receipt.update(route="temporal_coordinate", status=temporal.status,
                           source_only=False, source=temporal.source,
                           projection=temporal.projection, kernel=temporal.kernel)
    else:
        said = (own_trials.answered(asked, _in_signs)
                if not continuing or thinking.goes_on() else None)
        if receipt is not None:
            receipt["attempts"].append({"route": "own_trials", "returned": bool(said)})
            if said:
                receipt.update(route="own_trials", status="reported_trial", source_only=False)
        if continuing and said:
            receipt.setdefault("nonfindings", []).append({
                "route": "own_trials", "status": "reported_trial", "result": said,
                "reason": "no_static_calculation_receipt",
            })
            said = None
    if not said:
        if temporal_coordinate_enabled():
            said = _in_signs(asked, own, context.dialogue_messages, _unsure_word(context),
                             clock_at=context.source_timestamp, calendar_zone=context.calendar_zone,
                             anchored_clock=True, temporal_checked=True, receipt=receipt)
        else:
            said = _in_signs(asked, own, context.dialogue_messages, _unsure_word(context),
                             receipt=receipt)
    if said is None:
        if receipt is not None:
            receipt.update(status="no_native_result", source_only=False)
        return ()
    claim = as_answer(said)
    if temporal is not None:
        provenance=f"temporal:{temporal.status}:{temporal.projection}:{temporal.kernel}:{temporal.source}"
        if temporal.source=="event_clock":
            provenance+=f":{context.source_timestamp}:{context.calendar_zone}"
        claim=replace(claim,evidence=(*claim.evidence,provenance),
                      confidence=1.0 if temporal.status=="ready" else 0.7)
    if receipt is not None:
        receipt.update(request=asked, result=said, source_event=context.source_event_id)
    return (DerivedPlan(MessagePlan(goal, claim, deliberation={
        "sleep_native_basis": receipt} if receipt is not None else {}),
        "infer_on_records", (SemanticEvidence(
        context.source_event_id or "current_turn", "current_turn", asked, claim),)),)


def _in_signs(asked: str, own: list[str], dialogue=(), hedge: str = "наверное", *,
              clock_at=None, calendar_zone=None, anchored_clock=False, temporal_checked=False,
              receipt=None) -> str | None:
    """What signs leave open, or what an ability gives of the numbers shown, where that is asked.

    The optional receipt identifies the native route and its own grounds. It
    does not change the search order or admit another result after a guard.
    """
    from debilgi.config import night_native_continue_enabled
    from debilgi.language import reading_budget, taught, thinking
    from debilgi.reckoning import abilities, ledgers, listed, nearing, on_table
    from debilgi.reckoning.calls import put_in_full
    from debilgi.reckoning.written import answered, recalled

    if reading_budget.lacks_a_part(asked):
        return None
    if (said := nearing.answered(asked, own)) is not None:
        if receipt is not None:
            # (what a name was told to be may be of before)
            receipt.update(route="nearing", status="ready",
                           source_only=nearing.answered(asked) == said)
        return said
    if (put := put_in_full(asked, own)) is not None:
        # («f(x) = 2 * x + 1. Чему равно f(3)?» is «2 * 3 + 1», asked of f(3))
        result = _in_signs(put.text, own, dialogue, hedge, clock_at=clock_at,
                           calendar_zone=calendar_zone, anchored_clock=anchored_clock,
                           temporal_checked=temporal_checked, receipt=receipt)
        if receipt is not None and put.from_before:
            receipt["source_only"] = False
        return result and put.back(result)

    continuing = receipt is not None and night_native_continue_enabled()

    def tried(name, call, *args, typed=False, source_only=False, check_without_history=False,
              **kw):
        if receipt is None:
            return call(*args, **kw)
        if continuing and not thinking.goes_on():
            receipt["attempts"].append({"route": name, "returned": False,
                                       "status": "budget_exhausted"})
            return None
        proof = {}
        result = call(*args, receipt=proof, **kw) if typed else call(*args, **kw)
        receipt["attempts"].append({"route": name, "returned": bool(result),
                                    "status": proof.get("status")})
        if result:
            ready = proof.get("status") == "ready"
            if "?" in result:
                ready = False
                proof["status"] = "missing"
            if ready and check_without_history and (
                    not continuing or thinking.goes_on()):
                # Only a replay of this same native operation on the literal
                # question, without episode history, licenses static recall.
                # A matching conditional or unknown is not a checked result.
                alone = {}
                only = call(asked, (), receipt=alone, **kw)
                source_only = (only == result and alone.get("status") == "ready"
                               and (not continuing or thinking.goes_on()))
                receipt["history_free_check"] = {
                    "returned": only, "status": alone.get("status"), "grounds": alone}
            grounds = alone if ready and check_without_history and source_only else proof
            status = "ready" if ready else proof.get("status", "unverified")
            if continuing:
                # A remaining calculation may be well-formed in its own
                # narrower representation and still ignore a premise that
                # an earlier native route could not reconcile. Retain all
                # such competing results, rather than turn them into facts.
                previous = receipt.setdefault("nonfindings", [])
                if not (ready and source_only) or previous:
                    previous.append({
                        "route": name, "status": status, "result": result,
                        "grounds": grounds, "source_only": source_only and ready,
                        "reason": ("prior_native_nonfinding" if ready and source_only else
                                   "not_ready_or_not_static"),
                        "earlier_routes": [item["route"] for item in previous],
                    })
                    return None
            receipt.update(route=name, status=status,
                           source_only=source_only and ready, grounds=grounds)
        return result

    if anchored_clock and not temporal_checked:
        from debilgi.config import temporal_coordinate_enabled, thought_time_enabled
        if temporal_coordinate_enabled() and thought_time_enabled():
            from debilgi.reckoning.time_ingress import project
            projected=project(asked,own,clock_at=clock_at,calendar_zone=calendar_zone)
            if projected is not None:return projected.answer
    if result := tried("quantity_table", on_table.answered, asked, own, typed=True,
                       check_without_history=True):
        return result
    return tried("recalled_signs", recalled, asked,
                 (*(taught.lines() if taught.enabled() else ()), *own)) or tried(
        "written_signs", answered, asked, typed=True, source_only=True) or tried(
        "learned_ability", abilities.answered, asked, dialogue, typed=True,
        check_without_history=True) or tried(
        "holds", _where_it_holds, asked, True, source_only=True) or tried(
        "shares", _in_shares, asked, own) or tried(
        "holds", _where_it_holds, asked, source_only=True) or tried(
        "shorter", _said_shorter, asked, source_only=True) or tried(
        "roots", nearing.answered, asked, (), True, source_only=True) or tried(
        "listed", listed.answered, asked, own) or tried("spatial", _on_the_grid, asked, own) or (
        tried("time", _in_time, asked, own, clock_at=clock_at, calendar_zone=calendar_zone,
              anchored_clock=True) if anchored_clock else tried("time", _in_time, asked, own)
    ) or tried("frames", _in_frames, asked, own) or tried("ledgers", ledgers.answered,
                                                        asked, own, hedge)


def _in_shares(asked: str, before: list[str]) -> str | None:
    from debilgi.config import thought_shares_enabled

    if not thought_shares_enabled():
        return None
    from debilgi.reckoning import shares

    return shares.answered(asked, before)


def _where_it_holds(asked: str, more: bool = False) -> str | None:
    from debilgi.config import thought_shares_enabled

    if not thought_shares_enabled():
        return None
    from debilgi.reckoning import holds, like

    return holds.answered(asked, more) or (like.answered(asked) if more else None)


def _said_shorter(asked: str) -> str | None:
    from debilgi.config import thought_shares_enabled

    if not thought_shares_enabled():
        return None
    from debilgi.reckoning import shorter

    return shorter.answered(asked)


def _in_frames(asked: str, before: list[str]) -> str | None:
    from debilgi.config import thought_frames_enabled

    if not thought_frames_enabled():
        return None
    from debilgi.language import frames

    return frames.answered(asked, before)


def _in_time(asked: str, before: list[str], *, clock_at=None, calendar_zone=None,
             anchored_clock=False) -> str | None:
    from debilgi.config import thought_time_enabled

    if not thought_time_enabled():
        return None
    from debilgi.reckoning import hours, measures, rounds

    # Opt-in replay uses the immutable actual source anchor and the same
    # configured memory zone. Missing explicit inputs yield no clock claim.
    clock = (rounds.by_the_clock(clock_at, zone=calendar_zone) if clock_at is not None and calendar_zone else ()) \
        if anchored_clock else rounds.by_the_clock()
    before = [*clock, *before]
    return measures.answered(asked, before) or rounds.answered(
        asked, before) or hours.answered(asked, before)


def _on_the_grid(asked: str, before: list[str]) -> str | None:
    from debilgi.config import thought_scene_enabled

    if not thought_scene_enabled():
        return None
    from debilgi.language import ends
    from debilgi.reckoning import boxes, grid

    return boxes.answered(asked, before) or grid.answered(asked, before) or ends.answered(
        asked, before)


def _unsure_word(context: ReplyContext) -> str:
    """The word people here use most for not being sure."""
    return max(context.hedges, key=lambda h: h[1], default=("наверное", 1))[0]


def _plan_on_who_saw(context: ReplyContext, goal) -> tuple[DerivedPlan, ...]:
    """(``DEBILGI_THOUGHT_OTHERS``) «Где Салли будет искать мяч?»: where she saw it last."""
    from debilgi.config import thought_others_enabled

    if not thought_others_enabled():
        return ()
    from debilgi.language import who_saw
    from debilgi.reckoning.written import as_answer

    asked = context.written_prompt or context.prompt
    said = who_saw.answer(asked, [text for _, text in context.own_lines],
                          hedge=_unsure_word(context))
    if said is None:
        return ()
    claim = as_answer(said)
    return (DerivedPlan(MessagePlan(goal, claim), "infer_on_records", (SemanticEvidence(
        context.source_event_id or "current_turn", "current_turn", asked, claim),)),)


def _plan_whose(context: ReplyContext, goal) -> tuple[DerivedPlan, ...]:
    """(``DEBILGI_THOUGHT_APPLY``) «Чей это телефон?»: «Это телефон Маши» was said in this talk;
    what is «это» is not kept any longer than that."""
    from debilgi.config import thought_apply_enabled
    from debilgi.language import whose
    from debilgi.language.semantic_graph import read_thoughts

    if not thought_apply_enabled() or not context.own_lines or (
            question := _asked_whose(context)) is None:
        return ()
    told = tuple(t for _, text in context.own_lines[-_LAST_LINES:]
                 for t in read_thoughts(text, perspective="user"))
    if len(found := whose.told_beside(question, told)) != 1:
        return ()
    return (DerivedPlan(MessagePlan(goal, found[0]), "infer_on_records", (SemanticEvidence(
        context.source_event_id or "current_turn", "current_turn",
        context.written_prompt or context.prompt, found[0]),)),)


_LAST_LINES = 12  # so far back «это» may still be shown


def _not_the_doer(thought: ClauseThought, who) -> bool:
    """«Что мне нравится?», «Что у меня болит?»: told of the tea and of the leg, so what is kept
    of the person themselves does not have it."""
    return all(d.argument.head.lemma not in who for d in thought.dependencies
               if d.role == "subject")


def _plan_on_records(context: ReplyContext, goal) -> tuple[DerivedPlan, ...]:
    """(``DEBILGI_THOUGHT_ANSWER``) A question about someone else answered on what the asker told
    here (``meaning_records``: their own facts in this channel, no one else's), in up to four
    records, and with ``DEBILGI_THOUGHT_RULES`` on the rules this server's people confirmed
    (``moves_on_records``). An answer is planned as said; a guess only with a word people here
    use for not being sure (``hedged``), never without one; anything else (no record, records
    that disagree, a step to ask about) leaves the turn to the planners as before."""
    from debilgi.config import (
        thought_answer_enabled,
        thought_parts_enabled,
        thought_rules_enabled,
    )
    from debilgi.language.joined import beside
    from debilgi.language.semantic_graph import (
        _ME,
        _YOU,
        _about,
        _says_what_it_is,
        conditional,
        hedged,
        moves_on_records,
        read_thoughts,
    )

    known = context.claim_result is not None and context.claim_result.status == "Known"
    if not thought_answer_enabled() or known and not thought_parts_enabled() and not any(
            conditional(t) for r in context.meaning_records if r.kind == "fact"
            for t in r.conclusions):
        return ()
    heard = read_thoughts(context.written_prompt or context.prompt, perspective="user")
    if context.lines_before:  # («Маша в саду.» … «Где она?»)
        from debilgi.language.left_out import who_it_was

        before = [t for said in context.lines_before
                  for t in read_thoughts(said, perspective="user")]
        heard = who_it_was(context.written_prompt or context.prompt, (*before, *heard))[
            len(before):]
    asked = [t for t in heard if t.clause_kind == "question"]
    told = [t for t in heard if t.clause_kind == "statement"]
    from debilgi.config import thought_either_enabled, thought_scales_enabled

    if thought_scales_enabled():
        from debilgi.language.canonical_claims import _said_to_asker

        # the records are kept as they are said back («твой брат»), so is the question
        asked, told = ([_said_to_asker(t, None) for t in some] for some in (asked, told))
    offered = (thought_either_enabled() and len(asked) == 2
               and all("alternative" in t.evidence for t in asked))
    from debilgi.config import thought_numbers_enabled

    counting = False
    if thought_numbers_enabled():
        from debilgi.reckoning.asked import asked_of_both, asks_how_many

        if (both := asked_of_both(asked)) is not None:
            asked = [both]
        counting = len(asked) == 1 and asks_how_many(asked[0])
    if offered:
        asked = [replace(t, evidence=tuple(e for e in t.evidence if e != "alternative"))
                 for t in asked]
    elif len(asked) != 1:
        return ()
    from debilgi.config import own_word_enabled, thought_being_enabled
    from debilgi.language import purpose
    from debilgi.language.being import of_being

    from debilgi.language import taught

    # «Ты бот?»: only the developers' word of it counts (taught), not what a person says it is
    itself = taught.of_itself() if taught.enabled() and any(_about(t, _ME) for t in asked) else ()
    if any(_about(t, _ME) and not itself or _about(t, _YOU) and not (
            counting or own_word_enabled() or not known and _not_the_doer(t, _YOU)
            or thought_being_enabled() and (
                of_being(t) or t.predicate.lemma == "называться" or offered)
                # («Зачем я купил молоко?»: they told what for)
                or t.focus_role in {"cause", "topic"} and purpose.asked(t) and any(
                    d.role == "purpose" for r in context.meaning_records for f in r.conclusions
                    for d in f.dependencies)) for t in asked):
        return ()
    held = [] if itself else [
        (r, t) for r in context.meaning_records if r.kind == "fact" for t in r.conclusions]
    own_lines, now = context.own_lines, context.source_event_id or "current_turn"
    if told and asked and thought_numbers_enabled() and (
            context.written_prompt or context.prompt).rstrip().endswith("?"):
        # «У Пети было 9 яблок. Он отдал 4. Сколько осталось?»: what the turn itself tells
        from debilgi.language.semantic_graph import MeaningRecord
        from debilgi.language.unread_parts import sentences_of

        text = context.written_prompt or context.prompt
        keys = {proposition_key(t) for t in told}
        held = [(r, t) for r, t in held if proposition_key(t) not in keys] + [
            (MeaningRecord(now, now, text, "fact", (), (t,)), t) for t in told]
        own_lines = (*own_lines, (now, " ".join(
            s for s in sentences_of(text) if "?" not in s)))
    from debilgi.language import shelf

    known_too, read_too, by_name = (), (), asked[0]
    if itself:
        known_too = (*itself, *taught.bearing_on(asked[0], (r.conclusions[0] for r in itself)))
        if moves_on_records(asked[0], tuple(t for r in known_too for t in r.conclusions),
                            single=frozenset())[0][0] != "answer":
            return ()
    elif taught.enabled() and not any(_about(t, _YOU) for t in asked):
        known_too = taught.bearing_on(asked[0], (t for _, t in held))
        # (shelf) what is told of a thing is thought of under the one name books give it
        read_too = shelf.bearing_on(called := shelf.under_one_name(asked[0]), (
            t for _, t in held))
        if read_too:
            asked[0], held = called, [(r, shelf.under_one_name(t)) for r, t in held]
    if not held and not known_too and not read_too:
        return ()
    if offered:
        return _either_on_records(asked, [*held, *(
            (r, t) for r in (*known_too, *read_too) for t in r.conclusions)], goal)
    rules = tuple(context.learned_rules) if thought_rules_enabled() else ()
    vectors = context.word_vectors
    from debilgi.language.distributional import SOFT_MATCH

    def alike(word: str, other: str) -> bool:
        # words people of this server use in the same places (Н6), as close as soft matching
        return vectors is not None and vectors.cosine(word, other) >= SOFT_MATCH

    from debilgi.config import thought_revision_enabled

    single = None
    if thought_revision_enabled():
        # (revision) the records in the order they were told, and the places people here keep
        # one thing in: what a later word said the other way, or put another thing in, stands
        held = sorted(held, key=lambda item: (
            item[0].source_event_id == now, _told_order((item[0].told_last or (
                item[0].source_event_id,))[0]), (item[0].told_last or (0, 0))[1]))
        single = frozenset((verb, role) for verb, role, _ in context.single_places)
    people, sure, own = held, [], None
    for more in (known_too, read_too):
        # (taught, shelf) the developers' data say it, or the books: so it is, and people who
        # say otherwise are heard
        sure = [*sure, *((r, t) for r in more for t in r.conclusions)]
        if more and (own := moves_on_records(
                asked[0], tuple(t for _, t in sure), single=frozenset())[0])[0] == "answer":
            break
        own = None
    if own is not None:
        moves = (own,)
        held = sure
        theirs = moves_on_records(asked[0], tuple(t for _, t in people), single=single)[0] if (
            people) else ("unknown", None)
        said = theirs[1] and replace(theirs[1], clause_kind="statement", evidence=())
        if theirs[0] == "answer" and (taught.against(said) or taught.against(
                said, shelf.bearing_on(said))) is not None:
            return (_both_said(shelf.as_asked(own[1], by_name), shelf.as_asked(
                theirs[1], by_name), [*sure, *people], goal),)
        known = False
    else:
        held = [*sure, *held]
        moves = moves_on_records(asked[0], tuple(t for _, t in held), rules=rules,
                                 alike=alike if vectors is not None else None, single=single)
        from debilgi.config import thought_asking_enabled

        if moves[0][0] not in {"answer", "guess"} and thought_asking_enabled():
            # (asking) told from the other side: «подарила Оле» is what «что получила Оля?» asks
            from debilgi.language import views

            turned = [(held[at][0], twin) for at, twin in views.twins(
                asked[0], [t for _, t in held])]
            seen_so = turned and moves_on_records(asked[0], tuple(
                t for _, t in (*held, *turned)), rules=rules, single=single)
            if seen_so and seen_so[0][0] == "answer":
                moves, held = seen_so, [*held, *turned]
        from debilgi.config import thought_loose_enabled

        if moves[0][0] not in {"answer", "guess"} and thought_loose_enabled():
            # (loose) «пкарь испёк пирог», «Что испёк пекарь?»: the word nobody knows may be this
            from debilgi.language import writing

            put = [(r, writing.as_asked(asked[0], t)) for r, t in held]
            meant_so = put != held and moves_on_records(
                asked[0], tuple(t for _, t in put), rules=rules, single=single)
            if meant_so and meant_so[0][0] == "answer":
                moves, held = (("guess", replace(meant_so[0][1], evidence=(
                    *meant_so[0][1].evidence, "guess"))), *meant_so[1:]), put
    kind, thought = moves[0]
    if kind == "cannot_be":
        return _cannot_be(thought, held, goal)
    from debilgi.language.own_word import not_worth_saying, only_no

    only_denied = {at for at, text in context.own_lines if only_no(text)} if (
        own_word_enabled()) else set()
    if said_no := [t for r, t in held if (r.told_last or (r.source_event_id,))[0] in only_denied]:
        # (own word) «Нет.» to what followed from other words of theirs: they do not go together,
        # and which of them is not so is for the person to tell
        kept = [(r, t) for r, t in held if t not in said_no]
        still = moves_on_records(asked[0], tuple(t for _, t in kept), rules=rules, single=single)[0]
        if still[0] == "answer" and "rule:applied" in still[1].evidence and (denied := next((
                t for t in said_no if proposition_key(t, signed=False) == proposition_key(
                    still[1], signed=False) and t.negated != still[1].negated), None)):
            return _does_not_go(denied, still[1], kept, goal)
    nuance = None  # what holds otherwise with a few of those it is supposed of
    if own_word_enabled() and not counting:
        from debilgi.language.nuances import as_yours, goes, said_shortly, senses
        from debilgi.language.productive_nlg import NAMES_IT

        names_it = (NAMES_IT,) if asked[0].predicate.lemma == "быть" and any(
            d.role == asked[0].focus_role == "predicate_complement"
            and d.argument.head.lemma == "что" for d in asked[0].dependencies) else ()

        if told_so := senses(asked[0], [t for _, t in held]):
            return (DerivedPlan(MessagePlan(
                goal, replace(told_so[0], evidence=("answer_on:general", *names_it)),
                follow_up=replace(told_so[1], clause_kind="statement", evidence=(
                    *told_so[1].evidence, *names_it))),
                "infer_on_records", tuple(
                    SemanticEvidence(r.meaning_id, "learned_fact", r.text, replace(t, evidence=(
                        r.source_event_id,))) for r, t in held if any(
                            t.predicate == x.predicate and t.dependencies[-1].argument.head == (
                                x.dependencies[-1].argument.head) for x in told_so[:2])),
                goal.question_word),)

        if (found := goes(asked[0], [t for _, t in held])) is not None:
            # («Птицы летают. Пингвин не летает.») how it goes with them, and then the nuance
            general, partly = found
            told = {repr(proposition_key(t, signed=False)) for t in partly}
            premises = tuple(
                SemanticEvidence(r.meaning_id, "learned_fact", r.text, replace(t, evidence=(
                    r.source_event_id,)))
                for r, t in held if repr(proposition_key(t, signed=False)) in told
                or t.predicate == general.predicate and t.negated == general.negated
                and {d.role: d.argument for d in t.dependencies if d.role != "subject"} == {
                    d.role: d.argument for d in general.dependencies if d.role != "subject"
                    and not d.role.startswith("beside")})
            if premises:
                return (DerivedPlan(MessagePlan(
                    goal, replace(general, evidence=("answer_on:general", *names_it)),
                    follow_up=as_yours(replace(said_shortly(partly), clause_kind="statement"))
                    if partly else None),
                    "infer_on_records", premises, goal.question_word),)
    if counting:
        from debilgi.reckoning.asked import changed_since, unheard

        if unheard(asked[0], own_lines, tuple((r.source_event_id, t) for r, t in held)) or (
                "reckoned" not in thought.evidence and changed_since(
                    asked[0], [t for _, t in held])):
            return ()  # a part of the story went past: what is left of it gives a wrong number
    others = _of_the_others(asked[0], held, single) if (
        own_word_enabled() and not counting) else None
    if known and others is None and "outlived" not in thought.evidence and not (
            kind == "answer" and (
            conditional(thought) or thought_parts_enabled() and (
            "rule:applied" in thought.evidence  # (apply) known only «if», and the «if» is met
            or "reckoned" in thought.evidence  # («на 6 больше» is told, how many is worked out)
            or beside(thought) or _says_what_it_is(asked[0], thought)
            or _denies_only(asked[0], context.claim_result)
            or own_word_enabled() and (_of_others_too(asked[0], context.claim_result)
                                       or _names_one(asked[0], thought))))):
        # what is known is said as before, unless it was told to have an exception, of several
        # at once, or only the other way round («Дима не купил» is no answer to who did), or
        # was told also what the thing is, and not only what it is like
        return ()
    if kind not in {"answer", "guess"} and context.word_weights is not None:
        felt = _felt_on_records(asked[0], held, context.word_weights)
        if felt is not None:
            kind, thought = "guess", felt
    if own_word_enabled() and not counting and (
            kind not in {"answer", "guess"} or "correction" in thought.evidence):
        from debilgi.language.nuances import of_a_kind, said_shortly
        from debilgi.language.supposing import not_all, suppose

        if (case := not_all(asked[0], [t for _, t in held])) is not None:
            kind, thought = "answer", replace(case[0], evidence=tuple(
                "answer_on:" + repr(proposition_key(t)) for t in case))
        elif (found := suppose(asked[0], [t for _, t in held])) is not None:
            kind, thought = "guess", replace(found.thought, evidence=(
                *found.thought.evidence, *("answer_on:" + repr(proposition_key(t))
                                           for t in (found.shared, *(
                                               t for case in found.cases for t in case), *(
                                               not_so for _, not_so in found.but)))))
            if found.but and of_a_kind(next(
                    d.argument for d in found.thought.dependencies if d.role == "subject")):
                nuance = replace(said_shortly([t for _, t in found.but]), clause_kind="statement")
    if own_word_enabled() and (kind not in {"answer", "guess"} or (
            "correction" in thought.evidence)) and not counting:
        from debilgi.language.nuances import made_out

        if (found := made_out(asked[0], [t for _, t in held])) is not None:
            # («Костя зверь?») a word of his goes with the ones called lions, not with lions
            kind, thought = "guess", replace(found[0], evidence=tuple(
                "answer_on:" + repr(proposition_key(t)) for t in found[1]) + ("guess",))
    if others is not None and nuance is None:
        if kind == "answer" and "correction" not in thought.evidence:
            nuance = others
        else:
            kind, thought = "answer", others
            goal = replace(goal, subject=(), known_roles=())
    if own_word_enabled() and kind == "answer" and "correction" in thought.evidence:
        from debilgi.language.nuances import rather

        if (better := rather(thought, [t for _, t in held])) is not None:
            thought = replace(better, evidence=(*thought.evidence, *(
                "answer_on:" + repr(proposition_key(t)) for _, t in held
                if t.predicate == better.predicate and t.dependencies[0] == better.dependencies[0]
                and t.dependencies[-1].argument.head == better.dependencies[-1].argument.head)))
    if own_word_enabled() and kind in {"answer", "guess"} and nuance is None and (sense := next((
            e for e in thought.evidence if e.startswith("sense_open:")), None)):
        # «Наверное, Рекс зверь. Рекс из вашей группы?»: which of the two called so they are
        from debilgi.language.nuances import what_would_tell

        one = next(d.argument for d in thought.dependencies if d.role == "subject")
        if not any(text.rstrip().endswith("?") and one.head.surface.casefold() in text.casefold()
                   and not text.casefold().startswith("user:")
                   for text in context.consultation_messages[-4:]):
            nuance = what_would_tell(one, sense.partition(":")[2], [t for _, t in held])
    from debilgi.config import thought_speech_enabled

    if thought_speech_enabled() and (kind in {"held", "unknown"} or kind == "answer" and any(
            d.role == "content" for d in thought.dependencies)):
        said = _said_as_theirs(asked[0], held, kind, moves, goal)
        if said is not None:
            return (said,)
    if kind in {"answer", "guess"} and own_word_enabled() and not_worth_saying(
            thought, context.reasoning_record):
        return ()  # (own word) such answers were mostly wrong with this person
    if kind == "guess":
        carried = any(e.startswith("carried_from:") for e in thought.evidence)
        if carried and context.reasoning_record and guess_trust(
                context.reasoning_record, "carried") < 0.5:
            # (surprise) carrying a doing over from like things was more often wrong than
            # right with this person: the agent no longer says such a guess
            return ()
        thought = hedged(thought, tuple(context.hedges))
        if not any(e.startswith("hedge:") for e in thought.evidence):
            return ()  # no word here for a guess: it is not said
    elif kind != "answer":
        return ()
    used = {e[len("answer_on:"):] for e in thought.evidence if e.startswith("answer_on:")}
    premises = tuple(
        SemanticEvidence(r.meaning_id, "learned_fact", r.text, replace(t, evidence=(
            r.source_event_id,)))
        for r, t in held if repr(proposition_key(t)) in used)
    if own_word_enabled() and asked[0].focus_role in {"subject", "direct_object"}:
        was, now = ({d.role: d.argument.head.lemma for d in t.dependencies}
                    for t in (asked[0], thought))
        if was.get("subject") and was.get("subject") == now.get("direct_object"):
            # «Что поддерживает горение?»: it was asked what keeps it up, not what it keeps up
            goal = replace(goal, subject=(), known_roles=())
    return (DerivedPlan(MessagePlan(goal, replace(
        shelf.as_asked(thought, by_name), clause_kind="statement"), follow_up=nuance),
        "infer_on_records", premises, goal.question_word),)


def _both_said(known, theirs, held, goal) -> DerivedPlan:
    """(``DEBILGI_THOUGHT_TAUGHT``) «Люди говорят, что кит рыба. Кит млекопитающее.»"""
    from debilgi.language.semantic_graph import proposition_key
    from debilgi.language.taught import people_say

    used = {e[len("answer_on:"):] for t in (known, theirs) for e in t.evidence
            if e.startswith("answer_on:")}
    premises = tuple(SemanticEvidence(r.meaning_id, "learned_fact", r.text, replace(t, evidence=(
        r.source_event_id,))) for r, t in held if repr(proposition_key(t)) in used)
    says = people_say()
    return DerivedPlan(
        MessagePlan(goal, replace(says, evidence=(*says.evidence, *theirs.evidence)),
                    recalled=replace(theirs, clause_kind="statement"),
                    follow_up=replace(known, clause_kind="statement")),
        "tell_held_thought", premises, goal.question_word)


def _user_report_frame(evidence: tuple[str, ...]) -> ClauseThought:
    """Existing human attribution frame, whose content is a separate recalled thought."""
    return ClauseThought(
        ConceptLexeme("говорить", "говоришь", "verb", (
            ("number", "singular"), ("person", "second"), ("tense", "present"))),
        (SemanticDependency("subject", ConceptArgument(ConceptLexeme("ты", "ты", "pronoun", (
            ("case", "nominative"), ("number", "singular"), ("person", "second"))),
            grammatical_case="nominative")),),
        confidence=0.86, clause_kind="statement", evidence=("told_as_theirs", *evidence))


def _does_not_go(denied, follows, held, goal) -> tuple[DerivedPlan, ...]:
    """«Ты говоришь, что Рекс не зверь. Все волки звери.»"""
    from debilgi.language.semantic_graph import proposition_key

    used = {e[len("answer_on:"):] for e in follows.evidence if e.startswith("answer_on:")}
    on = [(r, t) for r, t in held if repr(proposition_key(t)) in used]
    whose = {d.argument.head.lemma for d in follows.dependencies if d.role == "subject"}
    general = next((t for _, t in on if not whose & {
        d.argument.head.lemma for d in t.dependencies if d.role == "subject"}), None)
    if general is None:
        return ()
    says = _user_report_frame(("answer_on:" + repr(proposition_key(denied)),))
    return (DerivedPlan(
        MessagePlan(goal, says, recalled=replace(denied, clause_kind="statement", evidence=()),
                    follow_up=replace(general, clause_kind="statement")),
        "tell_held_thought", tuple(SemanticEvidence(r.meaning_id, "learned_fact", r.text, replace(
            t, evidence=(r.source_event_id,))) for r, t in on), goal.question_word),)


def _plan_shown(context: ReplyContext, goal) -> tuple[DerivedPlan, ...]:
    """(``DEBILGI_THOUGHT_LOOSE``) «Ты писал: «…».»: nothing understood answers, but the place in
    what they told where this stands is clear, and it is shown as it was written."""
    from debilgi.config import thought_board_enabled, thought_loose_enabled, thought_steps_enabled
    from debilgi.language import pointed, thought_board
    from debilgi.reckoning.by_steps import is_task

    asked = (context.written_prompt or context.prompt).strip()
    if not thought_loose_enabled() or not asked.endswith("?") or (
            context.claim_result is not None and context.claim_result.status == "Known"):
        return ()
    told_here = [text for _, text in context.own_lines]
    found = pointed.perhaps(asked, told_here)
    kept = [t for record in context.meaning_records for t in record.conclusions]
    board = thought_board.look(asked, (*context.told_long_ago, *told_here), kept) if (
        thought_board_enabled()) else None
    if board is not None and board.trust >= thought_board.GUESS:
        line, clear = board.source, board.trust >= thought_board.LIKELY
        piece = board.inside
    elif found is None or thought_steps_enabled() and is_task(
            asked, (*context.told_long_ago, *told_here)):
        return ()  # (a task he could not reckon: no line of it is an answer)
    else:
        line, clear = found
        # (where all were asked and no one is to be trusted, only the place is shown)
        piece = pointed.piece(asked, line) if board is None else None
    at = next((event for event, text in context.own_lines if line in text), "told")
    from debilgi.reckoning.written import as_answer

    def told(text: str) -> ClauseThought:
        return replace(as_answer(text), confidence=0.7, evidence=("shown", at))

    shown = f"«{line.strip().rstrip('.!…')}»"
    # (shown is not answered: that comes first)
    claim = told(f"Точно не знаю. Ты написал {shown}." if clear else (
        f"Точно не знаю. Может быть, ответ тут: {shown}."))
    plan = MessagePlan(goal, claim)
    if piece is not None:
        # («Наверное, в 1968 году. Ты написал «…».»; where the place is only likely, less sure)
        claim = told(f"Ты написал {shown}.")
        unsure = f"{_unsure_word(context).capitalize()}," if clear else thought_board.HEDGES[
            board.level if board is not None else 1]
        plan = MessagePlan(goal, told(f"{unsure} {piece}."), follow_up=None if (
            board is not None and board.by_itself) else claim)
    return (DerivedPlan(plan, "show_place", (SemanticEvidence(
        at, "told_line", line, claim),), goal.question_word),)


def _cannot_be(asked, held, goal) -> tuple[DerivedPlan, ...]:
    """«Это противоречит себе. Глеб бреет себя, если Глеб не бреет себя.»: what was told does not go
    together whichever way it is, and the first of it is named."""
    from debilgi.language.semantic_graph import proposition_key, read_thoughts

    used = {e[len("answer_on:"):] for e in asked.evidence if e.startswith("answer_on:")}
    on = [(r, t) for r, t in held if repr(proposition_key(t)) in used]
    if not on:
        return ()
    from debilgi.language.whoever import told_of_each

    each = told_of_each(asked, tuple(t for _, t in held))
    named = next((one for rule, one in each if rule is on[0][1] and any(
        d.role == "subject" and d.argument.head.lemma == a.argument.head.lemma
        for d in one.dependencies for a in asked.dependencies if a.role == "subject")
        and all(any(b.role == a.role and b.argument.head.lemma == a.argument.head.lemma
                    for b in one.dependencies) for a in asked.dependencies)), on[0][1])
    so = replace(next(iter(read_thoughts("Это противоречит себе.", perspective="user"))), evidence=(
        "cannot_be", *(f"answer_on:{key}" for key in used)))
    return (DerivedPlan(
        MessagePlan(goal, so, follow_up=replace(named, clause_kind="statement")),
        "infer_on_records", tuple(SemanticEvidence(r.meaning_id, "learned_fact", r.text, replace(
            t, evidence=(r.source_event_id,))) for r, t in on), goal.question_word),)


def _felt_on_records(asked, held, weights):
    """(``DEBILGI_THOUGHT_WEIGHT``) «Петя обиделся?» with nothing told of it, but a word told of
    Петя: a bad word is unpleasant to whoever it is said of, a good one pleasant, so a feeling of
    the same side is guessed and one of the other side is guessed not to be. The latest such word
    counts. None when the question is not about someone's feeling or no such word was told."""
    from debilgi.cognition.affect import felt_valence
    from debilgi.cognition.word_weight import feeling_sign

    feeling = feeling_sign(asked.predicate.lemma, weights)
    if feeling is None or asked.focus_role is not None:
        return None
    roles = {d.role: d.argument.head.lemma for d in asked.dependencies}
    whose = roles.get("indirect_object") or roles.get("subject")
    if whose is None or set(roles) - {"subject", "indirect_object"}:
        return None
    for _, told in reversed(held):
        named = {d.role: d.argument.head.lemma for d in told.dependencies}
        word = named.get("predicate_complement")
        if told.predicate.lemma != "быть" or named.get("subject") != whose or not word:
            continue
        sign = felt_valence(word, weights)
        if sign:
            same = (sign * feeling > 0) != told.negated
            return replace(
                asked, clause_kind="statement", negated=not same,
                evidence=(*asked.evidence, "guess", f"felt_from:{word}",
                          "answer_on:" + repr(proposition_key(told))))
    return None


def _either_on_records(asked, held, goal) -> tuple[DerivedPlan, ...]:
    """(``DEBILGI_THOUGHT_EITHER``) «X или Y?» on the asker's records: the offered things the
    records say yes to, as statements (both joined when both hold); none, and the turn goes on
    as before (the agent does not know)."""
    from debilgi.language.semantic_graph import moves_on_records, proposition_key

    facts = tuple(t for _, t in held)

    def roles(thought):
        return {(d.role, d.argument.head.lemma) for d in thought.dependencies}

    said = []
    for question in asked:
        kind, thought = moves_on_records(question, facts)[0]
        # only a yes to this offered thing: «Маша пьёт кофе» answers «кофе?», not «чай?»;
        # a record that corrects the offer («чёрный чай» to «зелёный чай?») is no yes to it
        if (kind == "answer" and not thought.negated and thought.response_polarity is not False
                and "correction" not in thought.evidence
                and roles(thought) == roles(question)
                and all(roles(thought) != roles(other) for other in said)):
            said.append(replace(thought, clause_kind="statement", response_polarity=None))
    if not said:
        return ()
    used = {e[len("answer_on:"):] for t in said for e in t.evidence
            if e.startswith("answer_on:")}
    premises = tuple(
        SemanticEvidence(r.meaning_id, "learned_fact", r.text, replace(t, evidence=(
            r.source_event_id,)))
        for r, t in held if repr(proposition_key(t)) in used)
    if len(said) == 2:
        joined = _joined(said[0], said[1], "и")
        if joined is not None:
            said = [joined]  # «Оля любит чай и кофе», not the clause said twice
    plan = MessagePlan(goal, said[0], additional_claims=tuple(said[1:]))
    return (DerivedPlan(plan, "infer_on_records", premises, goal.question_word),)


def _joined(one, other, word):
    """Two thoughts that differ in one participant, as one thought naming both with ``word``."""
    differ = [i for i, (a, b) in enumerate(zip(one.dependencies, other.dependencies, strict=False))
              if a.argument.head.lemma != b.argument.head.lemma or a.role != b.role]
    if len(one.dependencies) != len(other.dependencies) or len(differ) != 1:
        return None
    at = differ[0]
    first, second = one.dependencies[at], other.dependencies[at]
    if first.role != second.role or first.argument.preposition != second.argument.preposition:
        return None
    joined = replace(first, argument=replace(first.argument, postmodifiers=(
        *first.argument.postmodifiers, ConceptLexeme(word, word, "conjunction"),
        second.argument.head)))
    dependencies = list(one.dependencies)
    dependencies[at] = joined
    return replace(one, dependencies=tuple(dependencies),
                   evidence=tuple(dict.fromkeys((*one.evidence, *other.evidence))))


def _said_as_theirs(question, held, kind, moves, goal) -> DerivedPlan | None:
    """(``DEBILGI_THOUGHT_SPEECH``) What someone thinks, told as theirs: the holding said with
    what it holds as its clause («Вася думает, что Тимур врёт»). Asked what they think, their
    latest holding; asked whether it is so and nobody told it as so, the latest holding about
    it, so the agent says whose thought it is and claims nothing itself."""
    from debilgi.config import thought_parts_enabled
    from debilgi.language import held_thoughts as ht
    from debilgi.language.semantic_graph import _answered_by

    facts = tuple(t for _, t in held)
    if kind == "held" or kind != "answer" and question.focus_role in {"direct_object", ht.CONTENT}:
        found = ht.what_holds(question, facts) if kind == "held" else ()
        if not found:
            # the one asked of no longer holds it («больше не думает»): their latest word
            # stands, «не» and all
            holder = next((d.argument.head.lemma for d in question.dependencies
                           if d.role == "subject"), None)
            found = tuple(h for h in ht.current(ht.holdings(facts))[0] if h.negated
                          and h.holder == holder and h.attitude == question.predicate.lemma)
    elif kind == "answer":  # «Кто сказал, что Игорь уволился?»: who holds it, with what is held
        found = tuple(h for h in ht.holdings(facts) if (
            f"answer_on:{proposition_key(h.record)!r}" in moves[0][1].evidence))
    elif question.focus_role is not None:
        # «Кто уволился?» when no one told it as so: whose word it is that someone did
        if not thought_parts_enabled():
            return None
        found = tuple(h for h in ht.holdings(facts) if not h.negated
                      and _answered_by(question, h.content) is not None)
    else:
        if not any(k == "view" for k, _ in moves):
            return None
        seen = ht.own_view(replace(question, clause_kind="statement", focus_role=None), facts)
        if seen.stance != "unknown":
            return None
        found = (*seen.held_for, *seen.held_against)
    found = tuple(sorted(found, key=lambda h: facts.index(h.record)))
    if not found:
        return None
    holding = found[-1]
    claim = replace(holding.record, clause_kind="statement", dependencies=tuple(
        d for d in holding.record.dependencies if d.role != ht.CONTENT),
        evidence=(*holding.record.evidence, "told_as_theirs"))
    recalled = replace(holding.content, clause_kind="statement")
    sources = {id(holding.record), id(holding.content)}
    premises = tuple(
        SemanticEvidence(r.meaning_id, "learned_fact", r.text, replace(t, evidence=(
            r.source_event_id,)))
        for r, t in held if id(t) in sources)
    return DerivedPlan(MessagePlan(goal, claim, recalled=recalled), "tell_held_thought",
                       premises, goal.question_word)


def _told_order(event_id: str) -> tuple:
    """Where an event stands in time by its id: the number it ends with (a message id grows
    with time); an id without one keeps its place."""
    tail = (event_id or "").rsplit(":", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, 0)


def _plan_recall(context: ReplyContext, goal) -> tuple[DerivedPlan, ...]:
    """(``DEBILGI_THOUGHT_DISPUTE``) «Не, я в Бишкеке живу» from someone whose record says
    «живу в Москве»: what they said before, held up against what they say now, made from that
    record alone («Я помню, что ты живёшь в Москве»). It is one more thing the agent can say;
    whether it says it, or just takes the new word, is chosen as any reply is, and how the person
    takes it moves that choice. Nothing is made when no record of theirs says otherwise."""
    from debilgi.config import thought_dispute_enabled
    from debilgi.language.semantic_graph import read_thoughts

    if not thought_dispute_enabled():
        return ()
    said = [t for t in read_thoughts(context.written_prompt or context.prompt, perspective="user")
            if t.clause_kind == "statement" and _of_hearer(t)]
    if not said:
        return ()
    held = [(r, t) for r in context.meaning_records if r.kind == "fact" for t in r.conclusions
            if t.clause_kind == "statement" and _of_hearer(t)]
    tokens = context.structure.tokens
    # «нет, …» puts something right also where the reader finds no verb («Не, я с Уфы»: the
    # thought it read there is the elided «быть»), and so does the chat's short «не, …» before
    # a statement (``said`` holds only statements)
    putting_right = bool(context.structure.corrections) or bool(
        tokens and tokens[0].lemma in {"нет", "не"} and any(t.surface == "," for t in tokens[:3]))
    from debilgi.config import thought_intent_enabled

    if putting_right and thought_intent_enabled():
        # (intent) the person puts their own word right: the new word is taken, the old one
        # is not held up against it; a word that goes the other way unannounced still is
        return ()
    asked = _asked_yes_or_no(context)
    for now in said:
        if asked is not None and asked.predicate.lemma == now.predicate.lemma:
            # (habits) «Ты не играешь в доту?» — «я сегодня не играю»: the agent asked whether it
            # holds, and this is the answer, not a word that goes against an earlier one
            continue
        before = [(r, t) for r, t in held
                  if _says_otherwise(now, t, putting_right, context.single_places)]
        if not before:
            continue
        record, then = before[0]
        remembering = remembering_thought(then.confidence or 0.8, (record.source_event_id,))
        premise = SemanticEvidence(record.meaning_id, "learned_fact", record.text,
                                   replace(then, evidence=(record.source_event_id,)))
        plan = MessagePlan(goal, remembering, recalled=replace(then, clause_kind="statement"))
        return (DerivedPlan(plan, "recall_own_word", (premise,), None),)
    return ()


def _asked_yes_or_no(context: ReplyContext) -> ClauseThought | None:
    """(``DEBILGI_THOUGHT_HABITS``) The yes-or-no question the agent's last turn to the person
    put, if it put one."""
    from debilgi.config import thought_habits_enabled

    if not thought_habits_enabled():
        return None
    plan = (getattr(context, "prior_bot_turn", None) or {}).get("plan") or {}
    if not plan.get("claim"):
        return None
    from debilgi.language.dialogue_obligations import thought_from_data

    try:
        claim = thought_from_data(plan["claim"])
    except (KeyError, TypeError, ValueError):
        return None
    return claim if claim.clause_kind == "question" and claim.focus_role is None else None


def _plan_own_taste(context: ReplyContext, goal) -> tuple[DerivedPlan, ...]:
    """(``DEBILGI_THOUGHT_PREFERENCES``) «Ты любишь собак?» / «Что тебе нравится?» put to the
    agent with a verb people here use for what they like: answered from its own choices, as a
    guess about itself («Наверное, мне нравятся собаки»). A thing it took more often than chance
    where other ways were open is liked, one it passed over is not; a thing it has not chosen
    about often enough, or no word here for a guess, and nothing is said. Asked what it likes,
    the thing it took most over chance."""
    from debilgi.config import thought_preferences_enabled

    tastes = getattr(context, "own_tastes", None)
    if not thought_preferences_enabled() or not tastes:
        return ()
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.semantic_graph import hedged, read_thoughts

    verbs = getattr(context, "liking_verbs", frozenset())
    asked = next((t for t in read_thoughts(context.written_prompt or context.prompt,
                                           perspective="user")
                  if t.clause_kind == "question" and t.predicate.lemma in verbs
                  and any(d.argument.head.lemma == "я" for d in t.dependencies)), None)
    if asked is None:
        return ()
    things = [d for d in asked.dependencies if d.argument.head.lemma != "я"
              and d.argument.head.part_of_speech == "noun"]
    if asked.focus_role is None and len(things) == 1:
        role, thing = things[0].role, things[0].argument.head.lemma
        taste = tastes.get(thing)
        if taste is None or not taste.known or taste.lift == 1:
            return ()
        thought = replace(asked, negated=taste.lift < 1)
    elif asked.focus_role not in {None, "manner"} and not things:
        # (some choices are of what to do, by a name of its own that is no word of theirs)
        liked = [(t.lift, thing) for thing, t in tastes.items() if t.known and t.lift > 1
                 and any(r.part_of_speech == "noun" and r.lemma == thing and r.is_known
                         for r in DEFAULT_MORPHOLOGY.parse_word(thing))]
        if not liked:
            return ()
        _, thing = max(liked)
        role, taste = asked.focus_role, tastes[thing]
        reading = next(r for r in DEFAULT_MORPHOLOGY.parse_word(thing)
                       if r.part_of_speech == "noun" and r.lemma == thing)
        lexeme = ConceptLexeme(thing, thing, "noun", tuple(sorted(reading.features().items())))
        thought = replace(asked, dependencies=tuple(
            replace(d, argument=replace(d.argument, head=lexeme, preposition=None))
            if d.role == role else d for d in asked.dependencies))
    else:
        return ()
    ground = f"own_choices:{thing}:{taste.chosen}:{taste.expected:.2f}:{taste.offered}"
    thought = hedged(replace(thought, clause_kind="statement", focus_role=None,
                             confidence=round(abs(taste.lift - 1) / (taste.lift + 1), 3),
                             evidence=(ground, "guess")), tuple(context.hedges))
    if not any(e.startswith("hedge:") for e in thought.evidence):
        return ()  # no word here for a guess: it is not said
    premise = SemanticEvidence(ground, "own_choice", thing, thought)
    return (DerivedPlan(MessagePlan(goal, thought), "infer_on_records", (premise,),
                        goal.question_word),)


def remembering_thought(confidence: float, evidence: tuple) -> ClauseThought:
    """«Я помню»: the agent's own act of holding what a person said (its recall operation)."""
    return ClauseThought(
        ConceptLexeme("помнить", "помню", "verb",
                      (("number", "singular"), ("person", "first"), ("tense", "present"))),
        (SemanticDependency("subject", ConceptArgument(ConceptLexeme(
            "я", "я", "pronoun", (("case", "nominative"), ("number", "singular"),
                                  ("person", "first"))), grammatical_case="nominative")),),
        confidence=confidence, evidence=evidence)


def having_read(confidence: float, evidence: tuple) -> ClauseThought:
    """«Я читал»: what it knows from a book, and from no one's word."""
    return replace(remembering_thought(confidence, evidence), predicate=ConceptLexeme(
        "читать", "читал", "verb", (
            ("aspect", "imperfective"), ("gender", "masculine"), ("mood", "indicative"),
            ("number", "singular"), ("tense", "past"))))


def judgment_grounds(kind: str, records, steps: int, missing=()) -> dict:
    """(``DEBILGI_THOUGHT_ROLES``, level four) What a conclusion of the agent rests on, kept with
    it so the agent can later look at its own reasoning: ``told`` is what the person said in so
    many words, ``supposed`` a world imagined from what they said, ``guess`` a link nobody said.
    ``missing`` names what the agent knows it does not know; the conclusion is enough to say
    only when it rests on told records and is not itself a guess."""
    records = [r for r in dict.fromkeys(records) if r]
    return {"kind": kind, "records": records, "steps": steps,
            # a supposition that lacks what the person never told is not enough to say as known;
            # what a told answer lacks is only how far back the story goes
            "enough": kind != "guess" and bool(records) and not (kind == "supposed" and missing),
            "missing": list(missing)}


def _of_hearer(thought: ClauseThought) -> bool:
    return any(d.role == "subject" and d.argument.head.lemma == "ты"
               and not d.argument.modifiers for d in thought.dependencies)


def _says_otherwise(now: ClauseThought, then: ClauseThought, putting_right: bool = False,
                    single: frozenset = frozenset()) -> bool:
    """Two words of one person on the same verb, at the same time, that cannot both hold: the
    same thing said once with «не» and once without, or the same place filled by another thing
    when the person says «нет, …» («Нет, я в Бишкеке живу» after «живу в Москве»), or when the
    people of the server keep one thing in that place (``single``: verb, role, time, learned by
    ``places_held_one``). Elsewhere another thing in the same place is just one more («читал
    книгу», «читал журнал»)."""
    if now.predicate.lemma != then.predicate.lemma:
        return False
    if (dict(now.predicate.features).get("tense", "present")
            != dict(then.predicate.features).get("tense", "present")):
        return False
    a = {d.role: d.argument for d in now.dependencies if d.role != "subject"}
    b = {d.role: d.argument for d in then.dependencies if d.role != "subject"}
    shared = set(a) & set(b)
    if not shared:
        return False
    differ = [r for r in shared if a[r].head.lemma != b[r].head.lemma]
    if differ:
        if now.negated != then.negated or len(differ) != len(shared):
            return False
        tense = dict(now.predicate.features).get("tense", "present")
        return putting_right or all((now.predicate.lemma, r, tense) in single for r in differ)
    return now.negated != then.negated


def _said_back(t):
    """The person's own possessives said back to them: «моя работа» → «твоя работа»."""
    if t is None:
        return t
    return replace(t, dependencies=tuple(replace(d, argument=replace(
        d.argument, modifiers=tuple(
            replace(m, lemma=flip, surface=flip)
            if (flip := deictic_counterpart(m.lemma, possessives=True,
                                            inclusive_possessives=False))
            and m.part_of_speech in {"adjective", "pronoun"} else m
            for m in d.argument.modifiers)))
        for d in t.dependencies))


def _same_state(a: ClauseThought, b: ClauseThought) -> bool:
    """The same state whatever its tense, mood and aspect («пью кофе» / «не пил бы кофе» /
    «не буду пить кофе»): the sign is compared apart."""
    from debilgi.language.semantic_graph import same_family

    def roles(t):  # who and what, without the words that only qualify them
        return sorted((d.role, argument_ref(d.argument)) for d in t.dependencies)

    if roles(a) != roles(b):
        return False
    return same_family(a.predicate.lemma, b.predicate.lemma)


def _same_said_state(a: ClauseThought, b: ClauseThought, speaker=None) -> bool:
    """The same state said of the same person, whatever words only qualify it («пью кофе» /
    «теперь не пью кофе»), whether the person is kept as «ты» or as their account: the sign is
    compared apart. Both thoughts are of one speaker's own words."""
    from debilgi.language.semantic_graph import same_family

    def roles(t):
        found = []
        for d in t.dependencies:
            if d.argument.head.part_of_speech == "adverb" or d.role in {
                    "manner", "time", "frequency", "degree"}:
                continue
            ref = argument_ref(d.argument)
            if ref in {f"discord:user:{speaker}", "concept:ты", "concept:я"}:
                ref = "person"
            found.append((d.role, ref))
        return sorted(found)

    if roles(a) != roles(b):
        return False
    return same_family(a.predicate.lemma, b.predicate.lemma)


def standing_records(records, times=None, deleted=frozenset(), said=(), speaker=None):
    """(``DEBILGI_THOUGHT_KNOWLEDGE``) The records of meaning that stand now, each on what it
    came from. A record from a message its writer deleted is forgotten, and so is a record that
    rests on it (``rests_on``: the records the agent's own guess was built from), unless the same
    meaning stands on its own elsewhere. A cause the person told, or said yes to, whose state
    they have since said otherwise of («я теперь не пью кофе» after «…, потому что пью кофе»)
    is the past, not the present: it leaves what holds now. A yes to a supposition («без кофе я
    бы уснул») is about an imagined world, and what they say now does not make it the past.
    ``times``: meaning id → when it was said; ``deleted``: source events their writers removed;
    ``said``: (when, thought, source event) of what the person said of themselves, current or
    not; ``speaker``: whose words these are, so that their account and «ты» are one person.
    Returns the records that stand, in their order."""
    times = times or {}
    if not deleted and not times:
        return tuple(records)

    def identity(record):
        return (record.kind,
                tuple(proposition_key(t) for t in record.premises),
                tuple(proposition_key(t) for t in record.conclusions))

    gone = {r.meaning_id for r in records if r.source_event_id in deleted}
    changed = True
    while changed:  # what rested on a forgotten record goes with it, unless it stands alone too
        changed = False
        for record in records:
            if record.meaning_id in gone or not set(record.rests_on) & gone:
                continue
            if not any(r.meaning_id not in gone and r.meaning_id != record.meaning_id
                       and not set(r.rests_on) & gone and identity(r) == identity(record)
                       for r in records):
                gone.add(record.meaning_id)
                changed = True
    heard = [(times.get(r.meaning_id, ""), t) for r in records if r.meaning_id not in gone
            and r.kind in {"fact", "cause"} and r.origin != "supposed"
            for t in (*r.premises, *r.conclusions)]
    words = [(when, t) for when, t, source in said if source not in deleted]
    past = set()
    for record in records:
        if (record.meaning_id in gone or record.kind != "cause" or record.origin == "supposed"
                or record.meaning_id not in times):
            continue
        at = times[record.meaning_id]
        if any(when > at and other.negated != t.negated
               and _same_said_state(t, other, speaker)
               for t in (*record.premises, *record.conclusions)
               for when, other in (*heard, *words)):
            past.add(record.meaning_id)
    return tuple(r for r in records if r.meaning_id not in gone | past)


def guess_outcomes(guesses, said, speaker=None) -> tuple:
    """(``DEBILGI_THOUGHT_SURPRISE``) What came of each guess the agent said: ``guesses`` are
    (when, way, the thought guessed), ``said`` (when, thought) what the person said. A guess
    the person later said in so many words is confirmed; one they later said the other way of
    is refuted (an expectation the world did not meet: a surprise); one they said nothing of
    is not known yet. Returns ((way, (confirmed, refuted, not known)), …), by way."""
    tally: dict = {}
    for when, way, guessed in guesses:
        after = [t for at, t in said if at > when and _same_said_state(t, guessed, speaker)]
        confirmed = [t for t in after if t.negated == guessed.negated]
        refuted = [t for t in after if t.negated != guessed.negated]
        counts = tally.setdefault(way, [0, 0, 0])
        counts[0 if confirmed and not refuted else 1 if refuted else 2] += 1
    return tuple((way, tuple(counts)) for way, counts in sorted(tally.items()))


def guess_trust(record, way: str) -> float:
    """How far the agent's own record lets it trust a way of guessing: right and wrong guesses
    counted, with one of each before any (none said yet: an even ½)."""
    confirmed, refuted, _ = dict(record).get(way, (0, 0, 0))
    return (confirmed + 1) / (confirmed + refuted + 2)


def _what_if(meanings, assumption: ClauseThought):
    """(``DEBILGI_THOUGHT_ROLES``, level three: «а если бы») Suppose the opposite of a cause the
    person told («если бы я не пил кофе» against «я пью кофе»). Each effect that cause carried,
    with no other cause in memory, would turn the other way, and so on down the story. An effect
    with another cause stands: the walk says only what the remembered story supports. Returns
    the turned effects in order with the records they rest on (or nothing), and the first
    effect another cause kept, with that cause's record."""
    causes = [r for r in meanings if r.kind == "cause" and len(r.premises) == 1 and r.conclusions]
    denied = [r for r in causes if _same_state(r.premises[0], assumption)
              and r.premises[0].negated != assumption.negated]
    if not denied:
        return (), None
    # the person's own «нет» to this very supposition: without the cause the effect still holds
    refuted = [r for r in meanings if r.kind == "refuted" and len(r.premises) == 1
               and r.conclusions and _same_state(r.premises[0], assumption)
               and r.premises[0].negated == assumption.negated]
    kept = None
    gone, turned, used = [denied[0].premises[0]], [], []
    frontier = [denied[0]]
    while frontier:
        record = frontier.pop(0)
        effect = record.conclusions[0]
        if any(_same_state(t, effect) for t in turned):
            continue
        said_no = next((r for r in refuted if _same_state(r.conclusions[0], effect)), None)
        if said_no is not None:
            if kept is None:
                kept = (effect, said_no)
            continue
        others = [r for r in causes if r is not record
                  and _same_state(r.conclusions[0], effect)
                  and r.conclusions[0].negated == effect.negated
                  and not any(_same_state(r.premises[0], g) and r.premises[0].negated == g.negated
                              for g in gone)]
        if others:
            if kept is None:
                kept = (effect, others[0])
            continue  # another cause keeps it
        turned.append(replace(effect, negated=not effect.negated))
        used.append(record.meaning_id)
        gone.append(effect)
        frontier.extend(r for r in causes if _same_state(r.premises[0], effect)
                        and r.premises[0].negated == effect.negated)
    return tuple(zip(turned, used)), kept


def _supposed(thought: ClauseThought, like: ClauseThought) -> ClauseThought:
    """The thought said in the mood of the supposition: «бы» with the past form, the person's
    own gender taken from their own words, or as it is (indicative future) when they asked so."""
    mood = dict(like.predicate.features).get("mood")
    if mood != "conditional":
        return thought
    features = dict(thought.predicate.features)
    features.update(mood="conditional", tense="past")
    gender = dict(like.predicate.features).get("gender")
    if gender:
        features["gender"] = gender
    features.pop("person", None)
    return replace(thought, predicate=replace(thought.predicate,
                                              features=tuple(sorted(features.items()))))


def _told_supposition(query, meanings):
    """(the person's own word on the very supposition) A cause they told whose condition is the
    supposed one itself («без кофе я высыпаюсь», or their yes to the agent's check): what it
    brings, and the record. Nothing when they never said it."""
    assumption = query.assumption
    for record in meanings:
        if (record.kind != "cause" or len(record.premises) != 1 or not record.conclusions
                or not _same_state(record.premises[0], assumption)
                or record.premises[0].negated != assumption.negated):
            continue
        effect = record.conclusions[0]
        if query.proposition is not None:
            if not _same_state(effect, query.proposition):
                continue
            effect = replace(query.proposition, negated=effect.negated, clause_kind="statement")
        return effect, record
    return None


def _plan_what_if(goal, query, meanings, hedges=(), trust=None):
    """The answer to «если бы …, …?» on the person's own story of causes, or nothing.

    A cause the person told («не могу уснуть, потому что пью кофе») says that it brought the
    effect, not that without it the effect would go: causes they never told may hold it too, and
    it may only have made it likelier. So what the imagined world turns is a supposition, never
    said as known: it is said with the word people here use for one when there is such a word,
    and asked back otherwise, and the person's own answer settles it for them (their yes is their
    word on the supposition, their no keeps the effect). Only their word on the very supposition
    («без кофе я высыпаюсь») is said as known."""
    from debilgi.language.communication import ClarificationNeed
    from debilgi.language.semantic_graph import hedged

    assumption = query.assumption
    told = _told_supposition(query, meanings)
    if told is not None:
        effect, record = told
        claim = _said_back(replace(_supposed(effect, assumption), confidence=0.86,
                                   evidence=(record.source_event_id,)))
        plan = MessagePlan(goal, claim, condition=_said_back(assumption), deliberation={
            "what_if": {"supposed": ("не " if assumption.negated else "")
                        + assumption.predicate.lemma, "told": True},
            "grounds": judgment_grounds("told", (record.meaning_id,), 1)})
        return DerivedPlan(plan, "infer_what_if", (SemanticEvidence(
            record.meaning_id, "learned_cause", record.text,
            replace(record.conclusions[0], evidence=(record.source_event_id,))),), "polarity")
    turned, kept = _what_if(meanings, assumption)
    if not turned and kept is not None:
        # the supposed world keeps the effect: another cause the person told holds it
        # («если бы не кофе…» — «…ты не мог бы уснуть, потому что у тебя болит спина»), or the
        # person said no to this very supposition before
        effect, other = kept
        said_no = other.kind == "refuted"
        claim = _said_back(replace(_supposed(effect, assumption),
                                   confidence=0.86 if said_no else 0.7,
                                   evidence=(other.source_event_id,)))
        plan = MessagePlan(goal, claim, condition=_said_back(assumption),
                           reason=None if said_no else _said_back(other.premises[0]),
                           deliberation={"what_if": {
                               "supposed": ("не " if assumption.negated else "")
                               + assumption.predicate.lemma,
                               "kept_by": "their_no" if said_no
                               else other.premises[0].predicate.lemma},
                               "grounds": judgment_grounds("told" if said_no else "supposed",
                                                           (other.meaning_id,), 1)})
        return DerivedPlan(plan, "infer_what_if", (SemanticEvidence(
            other.meaning_id, "learned_cause", other.text,
            replace(other.conclusions[0], evidence=(other.source_event_id,))),), "polarity")
    if not turned:
        return None
    if query.proposition is not None:
        at = next((i for i, (t, _) in enumerate(turned) if _same_state(t, query.proposition)),
                  None)
        if at is None:
            return None  # the story does not reach what is asked
        effect = replace(query.proposition, negated=turned[at][0].negated,
                         clause_kind="statement")
    else:
        at, effect = 0, turned[0][0]
    steps = at + 1
    # each step down the story is one more cause that may not be the only one
    confidence = round(0.5 ** steps, 3)
    claim = _said_back(replace(_supposed(effect, assumption), confidence=confidence,
                               evidence=(*(m for _, m in turned[:steps]), "guess")))
    claim = hedged(claim, tuple(hedges))
    if not any(e.startswith("hedge:") for e in claim.evidence) or (
            trust is not None and trust < 0.5):
        # no word here for a supposition, or the agent's own suppositions with this person
        # were more often wrong than right: it is asked back, not said
        claim = replace(claim, clause_kind="question",
                        evidence=tuple(e for e in claim.evidence if e != "guess"))
    said_assumption = _said_back(assumption)
    records = {r.meaning_id: r for r in meanings}
    premises = tuple(SemanticEvidence(m, "learned_cause", records[m].text,
                                      replace(records[m].conclusions[0],
                                              evidence=(records[m].source_event_id,)))
                     for _, m in turned[:steps] if m in records)
    plan = MessagePlan(goal, claim, condition=said_assumption, deliberation={"what_if": {
        "supposed": ("не " if assumption.negated else "") + assumption.predicate.lemma,
        "then": [("не " if t.negated else "") + t.predicate.lemma for t, _ in turned[:steps]],
        # what the person's yes or no to this supposition is about
        "check": {"assumption": asdict(replace(assumption, evidence=())),
                  "effect": asdict(replace(effect, evidence=(), confidence=0.86)),
                  "rests_on": [m for _, m in turned[:steps]]}},
        # only the causes the person told are in the imagined world: one they never told would
        # keep the effect, and the agent cannot know of it
        "grounds": judgment_grounds("supposed", (m for _, m in turned[:steps]), steps,
                                    ("untold_causes",))})
    if claim.clause_kind == "question":
        plan = replace(plan, clarification=ClarificationNeed(
            "what_if", (assumption.predicate.lemma, effect.predicate.lemma),
            -sum(p * log2(p) for p in (confidence, 1 - confidence))))
    return DerivedPlan(plan, "infer_what_if", premises, "polarity")


def _kin_cause_guess(goal, asked: ClauseThought, meanings):
    """(``DEBILGI_THOUGHT_ROLES``, causes) Memory holds no cause of what is asked, but it holds
    one of a state named by a verb of the same root («не высыпаешься» / «не спишь»). The kinship
    is only a guess (one root can carry another meaning), so the cause is not said as known: it is
    asked back as a question, and the person's answer confirms or refutes it."""
    from debilgi.language.communication import ClarificationNeed
    from debilgi.language.semantic_graph import kindred, same_family

    def subject(t):
        return next((argument_ref(d.argument) for d in t.dependencies if d.role == "subject"),
                    None)

    refuted = {(proposition_key(r.premises[0], signed=True), proposition_key(
        r.conclusions[0], signed=False)) for r in meanings
        if r.kind == "refuted" and r.premises and r.conclusions}
    for record in meanings:
        if record.kind != "cause" or len(record.premises) != 1 or not record.conclusions:
            continue
        if (proposition_key(record.premises[0], signed=True),
                proposition_key(asked, signed=False)) in refuted:
            continue  # the person said no to this very guess
        told = record.conclusions[0]
        if (told.negated != asked.negated or subject(told) != subject(asked)
                or told.predicate.lemma == asked.predicate.lemma
                or not (same_family(told.predicate.lemma, asked.predicate.lemma)
                        or kindred(told.predicate.lemma, asked.predicate.lemma))):
            continue
        confidence = 0.5  # a kinship of root, neither known nor refuted
        claim = replace(asked, clause_kind="statement", confidence=confidence,
                        evidence=(record.source_event_id,))
        # asking it settles one of two: the told cause is this one's too, or it is not
        gain = -sum(p * log2(p) for p in (confidence, 1 - confidence))
        return DerivedPlan(
            MessagePlan(goal, claim, reason=record.premises[0],
                        clarification=ClarificationNeed(
                            "cause", (told.predicate.lemma, asked.predicate.lemma), gain),
                        deliberation={"kin_cause": {
                            "asked": asked.predicate.lemma, "told": told.predicate.lemma,
                            "record": record.meaning_id},
                            "grounds": judgment_grounds(
                                "guess", (record.meaning_id,), 1,
                                (f"{told.predicate.lemma}~{asked.predicate.lemma}",))}),
            "guess_kin_cause",
            (SemanticEvidence(record.meaning_id, "learned_cause", record.text,
                              replace(told, evidence=(record.source_event_id,))),),
            "почему",
        )
    return None


def _cause_story(meanings, thought: ClauseThought) -> dict:
    """(``DEBILGI_THOUGHT_ROLES``, causes) The whole story a cause belongs to, as remembered:
    from its beginning (a cause memory holds no cause of) through the middle to its end (an
    effect nothing further follows from). Each step is a record people said («X, потому что Y»);
    the walk stops by what it finds, not by a count: no further record, or a step already in the
    story (a circle). What stopped it is kept, so the agent knows where its knowing ends."""
    causes = [r for r in meanings if r.kind == "cause" and len(r.premises) == 1 and r.conclusions]

    def walk(key, back):
        steps, seen, stop = [], {key}, "no_record"
        while True:
            nxt = next((r for r in causes if any(
                proposition_key(t) == key for t in (r.conclusions if back else r.premises))), None)
            if nxt is None:
                break
            following = nxt.premises[0] if back else nxt.conclusions[0]
            k = proposition_key(following)
            if k in seen:
                stop = "circle"
                break
            seen.add(k)
            steps.append((following, nxt.meaning_id))
            key = k
        return steps, stop

    key = proposition_key(thought)
    back, start_stop = walk(key, True)
    forward, end_stop = walk(key, False)
    told = {proposition_key(t) for t, _ in back}
    if any(proposition_key(t) in told for t, _ in forward):
        # a circle is one story: told once, from where it was asked
        forward, end_stop = [], "circle"
    story = [*(t for t, _ in reversed(back)), thought, *(t for t, _ in forward)]
    return {"story": tuple(story), "asked_at": len(back),
            "beginning": start_stop, "end": end_stop,
            "records": tuple(m for _, m in (*back, *forward))}


def _plan_meaning_graph(context: ReplyContext, goal) -> tuple[DerivedPlan, ...]:
    recall = _plan_recall(context, goal)
    if recall:
        return recall
    taste = _plan_own_taste(context, goal)
    if taste:
        return taste
    inferred = _plan_on_records(context, goal)
    if inferred:
        return inferred
    current = extract_meanings(context.prompt, context.source_event_id or "current_turn")
    # An explicit state update in this turn replaces the older same scoped atom.
    updates = {
        proposition_key(t, signed=False) for r in current if r.kind == "fact"
        for t in r.conclusions if t.clause_kind != "content"
    }
    retained = tuple(
        replace(
            r,
            conclusions=tuple(
                t for t in r.conclusions if proposition_key(t, signed=False) not in updates
            ),
        )
        if r.kind == "fact"
        else r
        for r in context.meaning_records
    )
    meanings = (*retained, *current)
    if not meanings and not context.meaning_goals:
        return ()
    sources = {r.meaning_id: r for r in meanings}

    def evidence_for(
        ids: tuple[str, ...], thought: ClauseThought, hypothesis: ClauseThought | None = None
    ) -> tuple[SemanticEvidence, ...]:
        records = tuple(
            SemanticEvidence(
                r.meaning_id,
                "learned_" + r.kind,
                r.text,
                replace((r.premises or r.conclusions)[0], evidence=(r.source_event_id,)),
            )
            for key in ids
            if (r := sources.get(key)) and (r.premises or r.conclusions)
        )
        if hypothesis:
            records += (
                SemanticEvidence(
                    context.source_event_id or "current_turn",
                    "hypothesis",
                    context.prompt,
                    hypothesis,
                ),
            )
        if not records:
            records = tuple(
                SemanticEvidence(
                    r.meaning_id,
                    "learned_fact",
                    r.text,
                    replace(thought, evidence=(r.source_event_id,)),
                )
                for r in meanings
                if r.kind == "fact"
                and any(t.clause_kind != "content"
                        and proposition_key(t) == proposition_key(thought)
                        for t in r.conclusions)
            )
        return records

    query = meaning_query(context.prompt)
    from debilgi.config import thought_roles_enabled

    stepped_back, explained_run = False, []
    if thought_roles_enabled() and query.kind == "cause" and context.prior_bot_turn:
        # (causes) «а почему?» after the agent named a cause asks the cause of that cause: the
        # story goes on a step back from where the agent stopped. The elliptical «почему?» is
        # read as the request it follows, which the agent has just explained
        prior_plan = context.prior_bot_turn.get("plan") or {}
        said = prior_plan.get("reason")
        if said and prior_plan.get("claim"):
            from debilgi.language.dialogue_obligations import thought_from_data

            try:
                explained = proposition_key(thought_from_data(prior_plan["claim"]), signed=False)
                from debilgi.language.dialogue_learning import ellipsis_variable

                bare = ellipsis_variable(getattr(context, "turn_prompt", None) or context.prompt)
                # the elliptical «а почему?» is read as the request it follows; what it asks of
                # is the cause the agent just named, however far back the run has gone
                if query.proposition is None or bare is not None and bare.get("role") == "cause":
                    query = replace(query, proposition=thought_from_data(said))
                    stepped_back = True
                    # what this run of «а почему?» has already explained, from its first answer
                    explained_run = list(((prior_plan.get("deliberation") or {}).get(
                        "cause_story") or {}).get("explained") or [repr(explained)])
                    asked = query.proposition
                    # the goal follows the step back: it is the cause now asked of, not the
                    # request the agent already answered
                    goal = replace(
                        goal, predicate=asked.predicate.lemma,
                        subject=tuple(d.argument.head.lemma for d in asked.dependencies
                                      if d.role == "subject"),
                        topics=tuple(d.argument.head.lemma for d in asked.dependencies
                                     if d.role != "subject"
                                     and d.argument.head.part_of_speech == "noun"),
                        known_roles=tuple((d.role, d.argument.head.lemma)
                                          for d in asked.dependencies))
            except (KeyError, TypeError, ValueError):
                pass
    prompt_terms = tuple(content_lemmas(context.prompt))
    next_action_marker = next(
        (term for term in prompt_terms if term in _NEXT_ACTION_MARKERS),
        None,
    )
    self_goals = tuple(
        active
        for active in context.meaning_goals
        if subject_of(active.action).head.lemma in {"я", "мы"}
    )
    if (
        self_goals
        and goal.kind == "answer_slot"
        and goal.question_word == "что"
        and goal.predicate is None
        and not goal.topics
        and next_action_marker is not None
        and set(prompt_terms) <= _NEXT_ACTION_MARKERS
    ):
        # An open ``what now/next?`` asks which action currently wins.  The
        # answer comes from a valued operational goal, then goes through the
        # ordinary morphology and dependency realizer.  No stored utterance is
        # retrieved or replayed.
        active = max(
            self_goals,
            key=lambda item: (item.weight, item.evidence_id),
        )
        predicate_features = dict(active.action.predicate.features)
        predicate_features.update({"tense": "present", "number": "singular", "person": "first"})
        dependencies = active.action.dependencies
        if not any(dependency.role == "manner" for dependency in dependencies):
            dependencies = (
                *dependencies,
                SemanticDependency(
                    "manner",
                    ConceptArgument(
                        ConceptLexeme(
                            next_action_marker,
                            next_action_marker,
                            "adverb",
                        )
                    ),
                ),
            )
        claim = replace(
            active.action,
            predicate=replace(
                active.action.predicate,
                surface=active.action.predicate.lemma,
                features=tuple(predicate_features.items()),
            ),
            dependencies=dependencies,
            clause_kind="statement",
            confidence=min(0.92, 0.72 + active.weight * 0.20),
            evidence=(active.evidence_id,),
        )
        premise = SemanticEvidence(
            active.evidence_id,
            "operational_goal",
            "",
            replace(active.action, evidence=(active.evidence_id,)),
        )
        return (
            DerivedPlan(
                MessagePlan(
                    replace(
                        goal,
                        kind="respond",
                        question_word=None,
                        predicate=claim.predicate.lemma,
                        known_roles=(),
                    ),
                    claim,
                ),
                "continue_active_goal",
                (premise,),
            ),
        )
    assumption = query.assumption
    if thought_roles_enabled() and query.kind == "consequence" and assumption is not None:
        supposed = _plan_what_if(
            goal, query, meanings, context.hedges,
            guess_trust(context.reasoning_record, "supposed")
            if context.reasoning_record else None)
        if supposed is not None:
            return (supposed,)
    if query.kind == "preference" and not assumption and query.proposition:
        wanted = query.proposition
        action = next(
            (d.argument.head for d in wanted.dependencies if d.role == "action_complement"), None
        )
        if action:
            desired_action = replace(
                wanted,
                predicate=action,
                predicate_class="lexical",
                negated=False,
                dependencies=tuple(d for d in wanted.dependencies if d.role != "action_complement"),
            )
            for active in context.meaning_goals:
                if proposition_key(desired_action, signed=False) != proposition_key(
                    active.action, signed=False
                ):
                    continue
                claim = replace(
                    wanted,
                    negated=active.action.negated,
                    confidence=0.84,
                    evidence=(active.evidence_id,),
                )
                premise = SemanticEvidence(
                    active.evidence_id,
                    "operational_goal",
                    "",
                    replace(active.action, evidence=(active.evidence_id,)),
                )
                return (
                    DerivedPlan(
                        MessagePlan(goal, claim), "express_active_goal", (premise,), "polarity"
                    ),
                )
    if assumption and query.kind == "consequence":
        link = learned_result_link(
            assumption, meanings, context.source_event_id or "current_turn", context.prompt
        )
        if link:
            meanings = (*meanings, link)
            sources[link.meaning_id] = link
    generic = ConceptArgument(
        ConceptLexeme("кто-то", "кто-то", "pronoun", entity_kind="generic_actor")
    )

    def express_variables(thought: ClauseThought) -> ClauseThought:
        return (
            with_subject(thought, generic)
            if subject_of(thought).head.entity_kind == "semantic_variable"
            else thought
        )

    if (
        "?" not in context.prompt
        and len(current) == 1
        and current[0].kind in {"definition", "condition"}
    ):
        rule = current[0]
        if len(rule.premises) == 1 and rule.conclusions:
            return (
                DerivedPlan(
                    MessagePlan(
                        replace(goal, kind="respond", question_word=None, known_roles=()),
                        replace(
                            express_variables(rule.conclusions[0]), evidence=(rule.source_event_id,)
                        ),
                        condition=express_variables(rule.premises[0]),
                        additional_claims=tuple(express_variables(t) for t in rule.conclusions[1:]),
                    ),
                    "learn_semantic_relation",
                    evidence_for((rule.meaning_id,), rule.conclusions[0]),
                ),
            )
    # The older syntactic reader can mistake a definition for a question.
    # Definition extraction is independent of that classification.
    if len(current) == 1 and current[0].kind == "definition" and "?" not in context.prompt:
        rule = current[0]
        return (
            DerivedPlan(
                MessagePlan(
                    replace(goal, kind="respond", question_word=None, known_roles=()),
                    replace(
                        express_variables(rule.conclusions[0]), evidence=(rule.source_event_id,)
                    ),
                    condition=express_variables(rule.premises[0]),
                    additional_claims=tuple(express_variables(t) for t in rule.conclusions[1:]),
                ),
                "learn_semantic_relation",
                evidence_for((rule.meaning_id,), rule.conclusions[0]),
            ),
        )
    if assumption and subject_of(assumption).head.entity_kind == "semantic_variable":
        # A scoped definition can answer a nominal request about its own state.
        candidates = [
            with_subject(assumption, subject_of(r.premises[0]))
            for r in meanings
            if r.kind == "definition"
            and len(r.premises) == 1
            and proposition_key(with_subject(assumption, subject_of(r.premises[0])))
            == proposition_key(r.premises[0])
        ]
        assumption = candidates[0] if candidates else express_variables(assumption)
    if assumption and query.kind in {"consequence", "definition", "preference"}:
        marker = "hypothesis:" + (context.source_event_id or "current_turn")
        assumption = replace(assumption, evidence=(marker,))
        proofs = tuple(
            p
            for p in infer_meanings(meanings, assumptions=(assumption,))
            if marker in p.source_event_ids
            and p.rule_ids
            and proposition_key(p.thought) != proposition_key(assumption)
        )
        if query.kind == "preference" and query.proposition:
            effects = [
                (sum(goal_effect(p.thought, g) for g in context.meaning_goals), p) for p in proofs
            ]
            score = sum(effect for effect, _ in effects)
            relevant = [
                (effect, p) for effect, p in effects if effect and (effect > 0) == (score > 0)
            ]
            if not relevant or not score:
                return ()
            _, proof = max(relevant, key=lambda item: abs(item[0]))
            premises = evidence_for(proof.rule_ids, proof.thought, assumption)
            premises += tuple(
                SemanticEvidence(
                    g.evidence_id,
                    "operational_goal",
                    "",
                    replace(g.action, evidence=(g.evidence_id,)),
                )
                for g in context.meaning_goals
                if goal_effect(proof.thought, g)
            )
            claim = replace(
                query.proposition,
                negated=score < 0,
                confidence=0.84,
                evidence=tuple(
                    dict.fromkeys((*proof.source_event_ids, *(p.evidence_id for p in premises)))
                ),
            )
            return (
                DerivedPlan(
                    MessagePlan(goal, claim, reason=proof.thought, reason_condition=assumption),
                    "appraise_learned_consequence",
                    premises,
                    "polarity",
                ),
            )
        if proofs and query.kind in {"consequence", "definition"}:
            rules = tuple(dict.fromkeys(r for p in proofs for r in p.rule_ids))
            return (
                DerivedPlan(
                    MessagePlan(
                        goal,
                        proofs[0].thought,
                        condition=assumption,
                        additional_claims=tuple(p.thought for p in proofs[1:]),
                    ),
                    "infer_conditional_consequences",
                    evidence_for(rules, proofs[0].thought, assumption),
                ),
            )
        return ()
    if query.kind in {"polar", "cause", "subject_slot"} and query.proposition:
        requested = proposition_key(query.proposition, signed=False)
        proofs = infer_meanings(meanings)
        for proof in proofs:
            # Direct persisted facts have one authority: the structural query.
            # Rules may still derive a new fact through the existing proof engine.
            if context.claim_result is not None and not proof.rule_ids and query.kind != "cause":
                continue
            if context.claim_result is not None and not stepped_back:
                request = context.claim_result.query
                roles = {d.role: argument_ref(d.argument) for d in proof.thought.dependencies}
                if thought_roles_enabled() and request.speaker_id is not None:
                    # (causes) these records are this person's own; an unbound «ты» in them is
                    # the person («мне не нравится моя работа»: asked «кому?», the speaker)
                    roles = {r: (f"discord:user:{request.speaker_id}" if ref == "concept:ты"
                                 else ref) for r, ref in roles.items()}
                    # («Почему Петя не выспался?» names him anew, the record in its own line)
                    # (or only by name, where the record knows whose name it is)
                    named = {r: ref.rpartition(":named:")[2].removeprefix("concept:")
                             for r, ref in request.arguments if ":named:" in ref or (
                                 ref.startswith("concept:") and ":named:" in roles.get(r, ""))}
                    roles.update({r: ref for r, ref in request.arguments if r in named and any(
                        d.role == r and d.argument.head.lemma == named[r]
                        for d in proof.thought.dependencies)})
                if any(roles.get(role) != ref for role, ref in request.arguments if role != "*"):
                    continue
                time = proof.thought.semantic_time
                if (
                    request.valid_from
                    and request.valid_to
                    and not (
                        time.start
                        and time.end
                        and time.start < request.valid_to
                        and time.end > request.valid_from
                    )
                ):
                    continue
            if query.kind == "subject_slot":
                if not matches_proposition(query.proposition, proof.thought):
                    continue
            elif proposition_key(proof.thought, signed=False) != requested:
                continue
            reason = None
            if query.kind == "cause":
                rules = [
                    sources[r]
                    for r in proof.rule_ids
                    if sources[r].kind == "cause" and len(sources[r].premises) == 1
                ]
                # A directly retained effect can occupy the proof key before
                # forward chaining reaches its causal relation. Retain that
                # relation only when its antecedent is independently supported.
                if not rules:
                    for rule in meanings:
                        if (
                            rule.kind != "cause"
                            or len(rule.premises) != 1
                            or not any(
                                proposition_key(t) == proposition_key(proof.thought)
                                for t in rule.conclusions
                            )
                        ):
                            continue
                        antecedent = next(
                            (
                                p
                                for p in proofs
                                if proposition_key(p.thought) == proposition_key(rule.premises[0])
                            ),
                            None,
                        )
                        if antecedent is None and not any(
                                proposition_key(p.thought, signed=False) == proposition_key(
                                    rule.premises[0], signed=False) for p in proofs):
                            # («…, потому что нет света»: whoever tells the cause tells the
                            # reason too, and nothing says otherwise)
                            antecedent = replace(proof, thought=rule.premises[0], claim_ids=(),
                                                 source_event_ids=(rule.source_event_id,))
                        if antecedent:
                            rules = [rule]
                            proof = replace(
                                proof,
                                source_event_ids=tuple(
                                    dict.fromkeys(
                                        (
                                            *proof.source_event_ids,
                                            *antecedent.source_event_ids,
                                            rule.source_event_id,
                                        )
                                    )
                                ),
                                rule_ids=(*proof.rule_ids, rule.meaning_id),
                                claim_ids=tuple(
                                    dict.fromkeys((*proof.claim_ids, *antecedent.claim_ids))
                                ),
                            )
                            break
                if not rules:
                    continue
                reason = rules[-1].premises[0]
            premises = evidence_for(proof.rule_ids, proof.thought)
            # Rules and the actual enabling facts both remain reviewable.
            premises += tuple(
                SemanticEvidence(
                    r.meaning_id,
                    "learned_fact",
                    r.text,
                    replace(r.conclusions[0], evidence=(r.source_event_id,)),
                )
                for r in meanings
                if r.kind == "fact"
                and r.conclusions
                and r.source_event_id in proof.source_event_ids
                and all(p.evidence_id != r.meaning_id for p in premises)
            )
            claim = replace(
                proof.thought,
                evidence=tuple(dict.fromkeys((*proof.claim_ids, *proof.source_event_ids))),
            )
            if thought_roles_enabled() and query.kind == "cause":
                # (causes) the records keep the person's own words («моя работа»); said back to
                # them, «мой» is theirs, as the pronouns already are: «твоя работа»
                claim, reason = _said_back(claim), _said_back(reason)
            plan = MessagePlan(goal, claim, reason=reason)
            if thought_roles_enabled() and query.kind == "cause":
                asked_key = repr(proposition_key(proof.thought, signed=False))
                if stepped_back and asked_key in explained_run:
                    # (causes) what is asked of now this run of «а почему?» already explained:
                    # the story has closed on itself and a further step adds nothing new; the
                    # walk stops here (a circle is said once, when it closes)
                    return ()
                explained_now = [*explained_run, asked_key]
                story = _cause_story(meanings, proof.thought)
                # (level three) the agent asks itself «а если бы не …?» of where the story
                # begins: what of it would turn, on the remembered records alone
                beginning = story["story"][0] if story["story"] else None
                supposed = (_what_if(meanings, replace(beginning,
                                                       negated=not beginning.negated))[0]
                            if beginning is not None and story["beginning"] == "no_record"
                            else ())
                plan = replace(plan, deliberation={"what_if": {
                    "without": ("не " if beginning.negated else "") + beginning.predicate.lemma,
                    "then": [("не " if t.negated else "") + t.predicate.lemma
                             for t, _ in supposed]} if supposed else None,
                    "cause_story": {
                    "story": [" ".join(filter(None, (
                        "не" if t.negated else "", t.predicate.lemma,
                        *(d.argument.head.lemma for d in t.dependencies
                          if d.role != "subject")))) for t in story["story"]],
                    "beginning": story["beginning"], "end": story["end"],
                    "asked_at": story["asked_at"], "length": len(story["story"]),
                    "records": list(story["records"]), "stepped_back": stepped_back,
                    "explained": explained_now},
                    "grounds": judgment_grounds(
                        "told", (p.evidence_id for p in premises if p.kind == "learned_cause"),
                        len(proof.rule_ids),
                        ("cause_of:" + ("не " if beginning.negated else "")
                         + beginning.predicate.lemma,)
                        if beginning is not None and story["beginning"] == "no_record" else ())})
            return (
                DerivedPlan(
                    plan,
                    "infer_from_learned_relations",
                    premises,
                    "почему" if query.kind == "cause" else "polarity",
                ),
            )
        if thought_roles_enabled() and query.kind == "cause" and not stepped_back:
            guess = _kin_cause_guess(goal, query.proposition, meanings)
            if guess is not None:
                return (guess,)
    return ()
