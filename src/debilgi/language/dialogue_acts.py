"""General dialogue acts and response obligations above words and templates."""

from __future__ import annotations

import re
from dataclasses import dataclass

from debilgi.language.content import content_lemmas, content_tokens
from debilgi.language.pragmatics import PragmaticAnalysis, analyze_pragmatics
from debilgi.language.repair_signals import signals_prior_answer_correction
from debilgi.language.structured_utterance import StructuredUtterance
from debilgi.language.tokenizer import tokenize
from debilgi.social.models import SocialReaction
from debilgi.social.signals import evidence_counts

_EVALUATIVE_QUALITY_LEMMAS = frozenset(
    {
        "адекватный",
        "бесполезный",
        "важный",
        "вредный",
        "гений",
        "глупый",
        "добрый",
        "достойный",
        "злой",
        "идиот",
        "интересный",
        "красивый",
        "логичный",
        "лох",
        "молодец",
        "надежный",
        "нормальный",
        "плохой",
        "полезный",
        "правильный",
        "разумный",
        "странный",
        "умный",
        "умник",
        "убедительный",
        "хороший",
        "честный",
    }
)
_DEICTIC_SUBJECTS = frozenset({"addressee", "speaker", "я", "ты", "вы"})
_STUDY_PREDICATES = frozenset({"изучить", "исследовать", "узнать", "разобраться"})
_POSITION_EXPRESSION_PREDICATES = frozenset(
    {"сказать", "высказать", "выразить", "поделиться"}
)
_ADDRESSEE_POSSESSIVES = frozenset({"твой", "ваш"})
_DIALOGUE_REFERENCE_NOUNS = frozenset(
    {"ответ", "реплика", "сообщение", "слово", "фраза", "вопрос"}
)


@dataclass(frozen=True, slots=True)
class DialogueActFrame:
    kind: str
    response_obligation: str
    subject: str | None
    predicate: str | None
    objects: tuple[str, ...]
    polarity: float
    register: str
    complete: bool
    confidence: float
    evidence: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TurnForm:
    """Observable turn shape. No open-class word needs a dictionary reading."""

    kind: str
    tone: tuple[str, ...]
    addressed: bool = False
    address_evidence: tuple[str, ...] = ()
    follows_bot: bool = False
    prior_bot_move: str | None = None
    habitual_tone: tuple[str, ...] = ()
    tone_change: tuple[str, ...] = ()


def addressee_does(text: str) -> bool:
    """(``DEBILGI_THOUGHT_ROLES``) Asked «кто? что делает?», the line answers «ты» and a verb
    («пока ты спал»): it tells of the addressee's doing, not of what the addressee is."""
    from debilgi.config import thought_roles_enabled

    if not thought_roles_enabled():
        return False
    from debilgi.language.structured_utterance import analyze_structured_utterance

    structure = analyze_structured_utterance(text)
    if any(t.lemma == "я" for t in structure.tokens):
        return False  # «ты меня бесишь»: asked «кого?», it answers «меня», of the two of them
    return any(
        c.predicate_index is not None
        and structure.tokens[c.predicate_index].part_of_speech == "verb"
        and structure.tokens[c.predicate_index].lemma != "быть"
        and structure.tokens[c.predicate_index].morphology_known  # not a guess at a new word
        and any(structure.tokens[i].lemma in {"ты", "вы"} for i in c.subject_indices)
        for c in structure.clauses)


def _asks_on_its_own(text: str) -> bool:
    """(``DEBILGI_THOUGHT_SCALES``) «Какой рост у Оли?» right after the agent's «Рост Ани 170 см»:
    read as a question, it names a thing and whose or which it is, so it asks of that, not of
    the words just said («какой рост?» does)."""
    from debilgi.config import thought_scales_enabled

    if not thought_scales_enabled() or "?" not in text:
        return False
    from debilgi.language.semantic_graph import read_thoughts

    asked = read_thoughts(text)
    if any({"subject", "predicate_complement", "cause"} <= {d.role for d in t.dependencies}
           and any(d.role == "subject" and d.argument.head.part_of_speech == "noun"
                   for d in t.dependencies) for t in asked):
        return True  # («Почему трава сухая?» says of what it asks, and what of it)
    return any(
        t.clause_kind == "question" and sum(
            w.part_of_speech == "noun" or w.part_of_speech == "adjective" and w is not (
                d.argument.head) and w.lemma not in {"какой", "каков", "такой"}
            for d in t.dependencies for w in (
                d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)) >= 2
        for t in asked)


def analyze_turn_form(
    text: str, *, addressed: bool = False, address_evidence: tuple[str, ...] = (),
    follows_bot: bool = False, previous_bot_text: str = "",
    habitual_tone: tuple[str, ...] = (),
) -> TurnForm:
    """Closed grammar, punctuation and social cues precede semantic analysis.

    Unmarked foreign/slang fragments stay fragments: their hostile meaning
    cannot honestly be inferred from an unfamiliar spelling alone.
    """
    text = re.sub(r"<@!?\d+>", " ", text)
    words = tuple(t.casefold().replace("ё", "е") for t in tokenize(text) if t[:1].isalnum())
    pragmatics = analyze_pragmatics(text)
    functions = pragmatics.functions
    counts = evidence_counts(words)
    tone = tuple(sorted(
        ({"coarse"} if "coarse_emphasis" in functions else set())
        | ({"caps"} if any(t.isupper() for t in re.findall(r"[^\W\d_]{2,}", text)) else set())
        | ({"smile"} if ")" in text else set())
        | ({"sad"} if "(" in text else set())
        | ({"emphatic"} if "!" in text else set())
    ))
    wh = {"кто", "что", "че", "чё", "где", "куда", "откуда", "когда", "почему",
          "зачем", "как", "какой", "какая", "какую", "какие", "чем", "сколько"}
    question = "?" in text or bool(set(words) & wh)
    if question and "?" not in text and set(words) & wh == {"что"}:
        # «что» that only introduces a complement clause («ты говорил, что…») is a conjunction.
        from debilgi.language.structured_utterance import analyze_structured_utterance

        linked = analyze_structured_utterance(text)
        question = not any(
            link.relation == "ccomp" and linked.tokens[link.marker_index].lemma == "что"
            for link in linked.clause_links
        )
        from debilgi.config import thought_roles_enabled

        if question and thought_roles_enabled():
            # (``DEBILGI_THOUGHT_ROLES``) asked «кто? что?», «что» that closes the marker
            # opening a clause («потому что я не высыпаюсь») answers none: it joins the clause
            joined = {
                link.marker_index + 1 for link in linked.clause_links
                if link.marker_index is not None
                and link.marker_index + 1 < len(linked.tokens)
                and linked.tokens[link.marker_index + 1].part_of_speech == "conjunction"
            }
            question = any(t.lemma == "что" and i not in joined
                           for i, t in enumerate(linked.tokens))
    call = "attention_call" in functions or bool(words and len(words) <= 3 and re.fullmatch(
        r"а(?:л+[оауе]+|у+)", words[0]))
    # Surface inflections are cues, not a demand for a known predicate lemma.
    imperative = any(re.fullmatch(r"[а-я]{2,}(?:й|йте|ись|итесь)", w) for w in words
                     if not w.endswith(("ый", "ий"))
                     and w not in {"мой", "твой", "свой", "такой", "какой"})
    quality_shape = bool(set(words) & {"ты", "вы"}) and any(
        w.endswith(("ый", "ий", "ой", "ая", "ое", "ые")) for w in words)
    from debilgi.language.structured_utterance import analyze_structured_utterance

    tokens = analyze_structured_utterance(text).tokens if follows_bot else ()
    has_predicate = any(t.part_of_speech == "verb" for t in tokens)
    from debilgi.config import own_word_enabled

    # (a line of theirs shown back in quotes is not what he said himself)
    his_own = re.sub(r"Ты написал «.*", " ", previous_bot_text or "", flags=re.S)
    before = {t.casefold().replace("ё", "е") for t in tokenize(his_own)}
    # («Что такое тень?» after «Я не знаю, что такое соль»: it names a thing not spoken of yet)
    of_its_own = own_word_enabled() and any(
        t.part_of_speech == "noun" and t.surface.casefold().replace("ё", "е") not in before
        for t in tokens)
    repair = follows_bot and (
        bool(set(words) & {"почему", "зачем"}) and len(words) <= 6 and not has_predicate
        or bool(set(words) & {"какую", "какой", "какие", "какая"})
        and len(words) <= 4 and not has_predicate and not of_its_own
        or {"к", "чему"} <= set(words)
        or bool(set(words) & {"че", "что"}) and "так" in words and len(words) <= 5
        or bool(set(words) & {"че", "что"}) and len(words) <= 5 and not has_predicate
        and bool((set(words) - {"че", "что", "а", "это"}) & before) and not of_its_own
        or "не" in words and bool(set(words) & {"понял", "поняла", "понимаю", "понятно"})
        and bool(set(words) & {"ты", "тебя", "это", "я"})
    )
    from debilgi.language.being import asked_by_itself

    # («Почему мне холодно?» asks of what is, and leaves nothing to what was said before)
    repair = repair and not _asks_on_its_own(text) and asked_by_itself(text) is None
    kind = (
        "repair" if repair
        else "greeting" if "greeting" in functions and len(words) <= 3
        else "call" if call
        else "question" if question
        else "request" if imperative and not quality_shape
        else "self_report" if set(words) & {"я", "мне"} and len(words) > 1
        else "evaluation" if set(words) & {"ты", "вы"} and len(words) > 1
        else "amusement" if "amusement" in functions
        else "positive_evaluation" if counts["approval"]
        else "negative_evaluation" if counts["disapproval"] or counts["aversion"]
        else "emotion" if functions & {"regret", "joy", "annoyance", "aversion"}
        else "fragment" if words else "empty"
    )
    prior = ("question" if "?" in previous_bot_text else "statement") if previous_bot_text else None
    return TurnForm(kind, tone, addressed, address_evidence, follows_bot, prior,
                    habitual_tone, tuple(t for t in tone if t not in habitual_tone))


def analyze_dialogue_act(
    structure: StructuredUtterance,
    *,
    pragmatics: PragmaticAnalysis | None = None,
    reaction: SocialReaction | None = None,
) -> DialogueActFrame:
    """Turn syntax, social evidence and pragmatics into one response contract."""

    pragmatics = pragmatics or analyze_pragmatics(structure.text)
    words = tuple(
        token.casefold().replace("ё", "е")
        for token in tokenize(structure.text)
        if token[:1].isalnum()
    )
    counts = evidence_counts(words)
    positive = min(1.0, counts["approval"] * 0.72 + counts["affirmation"] * 0.28)
    negative = min(
        1.0,
        counts["disapproval"] * 0.64
        + counts["aversion"] * 0.72
        + counts["refusal"] * 0.20,
    )
    if reaction is not None:
        positive = max(positive, reaction.vector.approval * reaction.confidence)
        negative = max(
            negative,
            max(reaction.vector.aversion, reaction.vector.resistance)
            * reaction.confidence,
        )
    register = (
        "coarse"
        if "coarse_emphasis" in pragmatics.functions
        else "emotional"
        if pragmatics.emotional_intensity >= 0.58
        else "neutral"
    )
    embedded_question_indices = {
        link.child_clause_index
        for link in structure.clause_links
        if link.relation.startswith("ccomp")
    }
    question_clause = next(
        (
            item
            for item in structure.clauses
            if item.clause_kind == "question"
            and item.clause_index not in embedded_question_indices
        ),
        None,
    )
    support_clause = max(
        (
            item
            for item in structure.clauses
            if item.predicate_index is not None or item.implicit_predicate is not None
        ),
        key=lambda item: item.confidence,
        default=None,
    )
    clause = question_clause or support_clause
    semantic_clause = (
        clause
        if clause is not None
        and (clause.predicate_index is not None or clause.implicit_predicate is not None)
        else support_clause
    )
    subject = (
        (
            _first_lemma(structure, semantic_clause.subject_indices)
            or semantic_clause.implicit_subject
        )
        if semantic_clause
        else None
    )
    predicate = (
        structure.tokens[semantic_clause.predicate_index].lemma
        if semantic_clause is not None and semantic_clause.predicate_index is not None
        else semantic_clause.implicit_predicate
        if semantic_clause is not None
        else None
    )
    objects = (
        tuple(
            dict.fromkeys(
                structure.tokens[index].surface.casefold()
            for index in (
                *semantic_clause.direct_object_indices,
                *semantic_clause.indirect_object_indices,
                *semantic_clause.predicate_complement_indices,
                    *(
                        index
                        for complement in semantic_clause.complements
                        for index in complement.object_indices
                        if structure.tokens[index].semantic_role
                        == "unassigned_content"
                    ),
            )
            )
        )
        if semantic_clause is not None
        else ()
    )

    # Conversational constructions carry a stronger obligation than the
    # isolated lexical items inside them.  This is deliberately evaluated
    # before ordinary question routing: ``как думаешь`` asks for a position,
    # while ``ты что ...`` usually challenges the preceding answer rather
    # than requesting a dictionary fact about its last noun.
    pragmatic_functions = pragmatics.functions
    topical = content_lemmas(structure.text)
    understanding_challenge = _understanding_challenge(structure)
    if understanding_challenge:
        return DialogueActFrame(
            kind="understanding_challenge",
            response_obligation="acknowledge_understanding",
            subject="addressee",
            predicate="понять",
            objects=("намёк",),
            polarity=0.0,
            register=register,
            complete=True,
            confidence=max(0.86, structure.confidence * 0.94),
            evidence=("construction:do_not_pretend_not_to_understand",),
        )
    if "prior_answer_challenge" in pragmatic_functions:
        return DialogueActFrame(
            kind="prior_answer_challenge",
            response_obligation="repair_previous_answer",
            subject="addressee",
            predicate=predicate or "сказать",
            objects=topical,
            polarity=-0.72,
            register=register,
            complete=True,
            confidence=max(0.88, structure.confidence * 0.94),
            evidence=("construction:prior_answer_challenge",),
        )
    if signals_prior_answer_correction(structure.text):
        return DialogueActFrame(
            kind="prior_answer_correction",
            response_obligation="repair_previous_answer",
            subject="addressee",
            predicate=predicate or "сказать",
            objects=topical,
            polarity=-0.78,
            register=register,
            complete=True,
            confidence=max(0.88, structure.confidence * 0.94),
            evidence=("construction:prior_answer_correction",),
        )
    if "rhetorical_challenge" in pragmatic_functions and predicate is not None:
        return DialogueActFrame(
            kind="rhetorical_challenge",
            response_obligation="repair_previous_answer",
            subject="addressee",
            predicate=predicate,
            objects=topical,
            polarity=-0.72,
            register=register,
            complete=True,
            confidence=max(0.82, structure.confidence * 0.90),
            evidence=("construction:rhetorical_challenge",),
        )
    if "ellipsis_alternative_request" in pragmatic_functions:
        return DialogueActFrame(
            kind="elliptical_follow_up",
            response_obligation="repair_previous_answer",
            subject="addressee",
            predicate=predicate,
            objects=topical,
            polarity=0.0,
            register=register,
            complete=True,
            confidence=max(0.84, structure.confidence * 0.92),
            evidence=("construction:ellipsis_alternative_request",),
        )
    if "attention_call" in pragmatic_functions:
        return DialogueActFrame(
            kind="attention_call",
            response_obligation="acknowledge_attention",
            subject="speaker",
            predicate=None,
            objects=(),
            polarity=0.0,
            register=register,
            complete=True,
            confidence=max(0.88, structure.confidence * 0.92),
            evidence=("construction:attention_call",),
        )
    if pragmatic_functions & {"opinion_request", "binary_answer_demand"}:
        opinion_objects = content_tokens(structure.text)
        return DialogueActFrame(
            kind="opinion_question",
            response_obligation="express_position",
            subject=subject or (clause.implicit_subject if clause else None),
            predicate=predicate,
            objects=opinion_objects,
            polarity=0.0,
            register=register,
            complete=bool(opinion_objects),
            confidence=max(0.84, structure.confidence * 0.92),
            evidence=tuple(
                f"construction:{item}"
                for item in ("opinion_request", "binary_answer_demand")
                if item in pragmatic_functions
            ),
        )

    # A Russian zero-copula question can request an evaluation without an
    # explicit ``как думаешь``: ``лохи хорошие люди?``.  Treat the evaluative
    # complement as a position slot, while ordinary properties such as
    # ``стол красный?`` remain factual questions.
    if (
        clause is not None
        and clause.clause_kind == "question"
        and clause.implicit_predicate == "быть"
        and clause.subject_indices
        and subject not in _DEICTIC_SUBJECTS
        and clause.predicate_complement_indices
    ):
        quality_index = next(
            (
                index
                for index in clause.predicate_complement_indices
                if structure.tokens[index].lemma in _EVALUATIVE_QUALITY_LEMMAS
            ),
            None,
        )
        if quality_index is not None:
            target_index = clause.subject_indices[0]
            return DialogueActFrame(
                kind="opinion_question",
                response_obligation="express_position",
                subject=subject,
                predicate="считать",
                objects=(
                    structure.tokens[target_index].surface.casefold(),
                    structure.tokens[quality_index].surface.casefold(),
                ),
                polarity=0.0,
                register=register,
                complete=True,
                confidence=max(0.82, structure.confidence * 0.90),
                evidence=("construction:evaluative_copular_question",),
            )

    is_question = question_clause is not None
    if is_question:
        complete = bool(
            semantic_clause is not None
            and (
                semantic_clause.predicate_index is not None
                or semantic_clause.complements
                or semantic_clause.implicit_predicate is not None
            )
            or question_clause.question_target_index is not None
        )
        question_target = _semantic_question_target(structure, question_clause)
        return DialogueActFrame(
            kind="information_question",
            response_obligation="answer_question",
            subject=subject or question_clause.implicit_subject,
            predicate=predicate,
            objects=objects or topical if not complete else objects,
            polarity=0.0,
            register=register,
            complete=complete,
            confidence=structure.confidence * (0.94 if complete else 0.68),
            evidence=(
                "question_clause",
                *(("predicate",) if predicate else ()),
                *((f"question_target:{question_target}",) if question_target else ()),
            ),
        )

    if positive >= 0.46 and positive > negative + 0.12:
        return DialogueActFrame(
            kind="positive_evaluation",
            response_obligation="acknowledge_evaluation",
            subject="addressee",
            predicate=predicate,
            objects=objects,
            polarity=positive,
            register=register,
            complete=True,
            confidence=max(0.72, structure.confidence * 0.80 + positive * 0.20),
            evidence=("positive_social_evidence",),
        )
    if negative >= 0.46 and negative > positive + 0.12:
        return DialogueActFrame(
            kind="negative_evaluation",
            response_obligation="address_negative_evaluation",
            subject="addressee",
            predicate=predicate,
            objects=objects,
            polarity=-negative,
            register=register,
            complete=True,
            confidence=max(0.70, structure.confidence * 0.78 + negative * 0.22),
            evidence=("negative_social_evidence",),
        )
    reference = next(
        (
            token
            for token in structure.tokens
            if token.lemma in _DIALOGUE_REFERENCE_NOUNS
        ),
        None,
    )
    if (
        predicate is None
        and reference is not None
        and any(token.lemma in _ADDRESSEE_POSSESSIVES for token in structure.tokens)
    ):
        return DialogueActFrame(
            kind="dialogue_reference_fragment",
            response_obligation="acknowledge_reference",
            subject="addressee",
            predicate=None,
            objects=(reference.surface.casefold(),),
            polarity=0.0,
            register=register,
            complete=True,
            confidence=max(0.70, structure.confidence * 0.86),
            evidence=("elliptical_reference_to_agent_utterance",),
        )
    compound_directive = _compound_study_position_directive(structure, register)
    if compound_directive is not None:
        return compound_directive
    study_directive = _study_directive(structure, register)
    if study_directive is not None:
        return study_directive
    if clause is not None and clause.clause_kind == "command":
        return DialogueActFrame(
            kind="directive",
            response_obligation="handle_directive",
            subject=clause.implicit_subject,
            predicate=predicate,
            objects=objects,
            polarity=0.0,
            register=register,
            complete=predicate is not None,
            confidence=structure.confidence,
            evidence=("command_clause",),
        )
    return DialogueActFrame(
        kind="statement" if predicate else "fragment",
        response_obligation="continue_topic" if predicate else "clarify_fragment",
        subject=subject,
        predicate=predicate,
        objects=objects if predicate else objects or topical,
        polarity=positive - negative,
        register=register,
        complete=predicate is not None,
        confidence=structure.confidence * (0.82 if predicate else 0.56),
        evidence=("predicate",) if predicate else ("fragment",),
    )


def _understanding_challenge(structure: StructuredUtterance) -> bool:
    """Recognize ``не делай вид, что не понял`` as a social correction."""

    clauses = {clause.clause_index: clause for clause in structure.clauses}
    for link in structure.clause_links:
        if not link.relation.startswith("ccomp"):
            continue
        parent = clauses.get(link.parent_clause_index)
        child = clauses.get(link.child_clause_index)
        if parent is None or child is None:
            continue
        parent_predicate = (
            structure.tokens[parent.predicate_index].lemma
            if parent.predicate_index is not None
            else parent.implicit_predicate
        )
        child_predicate = (
            structure.tokens[child.predicate_index].lemma
            if child.predicate_index is not None
            else child.implicit_predicate
        )
        parent_objects = {
            structure.tokens[index].lemma
            for index in (
                *parent.direct_object_indices,
                *parent.predicate_complement_indices,
            )
        }
        if (
            parent.clause_kind == "command"
            and parent.negated
            and parent_predicate == "делать"
            and "вид" in parent_objects
            and child_predicate == "понять"
            and child.negated
        ):
            return True
    return False


def _semantic_question_target(structure: StructuredUtterance, clause: object) -> str | None:
    index = getattr(clause, "question_target_index", None)
    target = structure.tokens[index].lemma if index is not None else None
    lemmas = {token.lemma for token in structure.tokens}
    # Russian often asks for a cause through a nominal construction rather
    # than the adverb ``почему``: ``какая причина того, что ...``.  The noun
    # describes the requested answer slot and must never become an argument
    # of the embedded predicate.
    if target in {"какой", "что"} and lemmas & {"причина", "основание", "повод"}:
        return "почему"
    if target in {"какой", "что"} and lemmas & {"цель", "смысл"}:
        return "зачем"
    return target


def _compound_study_position_directive(
    structure: StructuredUtterance,
    register: str,
) -> DialogueActFrame | None:
    commands = tuple(
        clause for clause in structure.clauses if clause.clause_kind == "command"
    )
    predicates = {
        structure.tokens[clause.predicate_index].lemma
        for clause in commands
        if clause.predicate_index is not None
    }
    lemmas = {token.lemma for token in structure.tokens}
    if not (
        predicates & _STUDY_PREDICATES
        and predicates & _POSITION_EXPRESSION_PREDICATES
        and "мнение" in lemmas
    ):
        return None
    topics = tuple(
        dict.fromkeys(
            structure.tokens[index].surface.casefold()
            for clause in commands
            if clause.predicate_index is not None
            and structure.tokens[clause.predicate_index].lemma in _STUDY_PREDICATES
            for index in _study_topic_indices(structure, clause.clause_index)
            if structure.tokens[index].lemma != "мнение"
        )
    )
    return DialogueActFrame(
        kind="compound_directive",
        response_obligation="study_and_express_position",
        subject="addressee",
        predicate="сказать",
        objects=topics,
        polarity=0.0,
        register=register,
        complete=bool(topics),
        confidence=max(0.86, structure.confidence * 0.94),
        evidence=("subgoal:study", "subgoal:express_position"),
    )


def _study_directive(
    structure: StructuredUtterance,
    register: str,
) -> DialogueActFrame | None:
    commands = tuple(
        clause
        for clause in structure.clauses
        if clause.clause_kind == "command"
        and clause.predicate_index is not None
        and structure.tokens[clause.predicate_index].lemma in _STUDY_PREDICATES
    )
    if not commands:
        return None
    topics = tuple(
        dict.fromkeys(
            structure.tokens[index].surface.casefold()
            for clause in commands
            for index in _study_topic_indices(structure, clause.clause_index)
            if structure.tokens[index].lemma
            not in {
                "что",
                "такой",
                "ответить",
                "рассказать",
                "объяснить",
                "сказать",
            }
        )
    )
    return DialogueActFrame(
        kind="study_directive",
        response_obligation="study_and_answer",
        subject="addressee",
        predicate="изучить",
        objects=topics,
        polarity=0.0,
        register=register,
        complete=bool(topics),
        confidence=max(0.86, structure.confidence * 0.94),
        evidence=("subgoal:study", "subgoal:answer"),
    )


def _study_topic_indices(
    structure: StructuredUtterance,
    study_clause_index: int,
) -> tuple[int, ...]:
    clause = structure.clauses[study_clause_index]
    direct = clause.direct_object_indices
    linked = tuple(
        structure.clauses[link.child_clause_index]
        for link in structure.clause_links
        if link.parent_clause_index == study_clause_index
        and link.relation.startswith("ccomp")
    )
    subordinate_arguments = tuple(
        index
        for child in linked
        for index in (
            *child.subject_indices,
            *child.direct_object_indices,
            *child.predicate_complement_indices,
        )
        if structure.tokens[index].semantic_role not in {"question_target", "function_word"}
    )
    unassigned_content = tuple(
        token.index
        for token in structure.tokens[clause.token_start : clause.token_end]
        if token.semantic_role == "unassigned_content"
    )
    return tuple(
        dict.fromkeys((*direct, *subordinate_arguments, *unassigned_content))
    )


def _first_lemma(structure: StructuredUtterance, indices: tuple[int, ...]) -> str | None:
    return structure.tokens[indices[0]].lemma if indices else None
