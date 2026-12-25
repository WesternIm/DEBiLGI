"""Canonical values for PropositionMemory; no separate store or reply policy."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo

from debilgi.config import thought_content_enabled
from debilgi.events.models import Event
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument
from debilgi.language.semantic_graph import MeaningProof, parse_proposition
from debilgi.language.structured_utterance import SemanticTime, StructuredUtterance

SCHEMA_VERSION = 1
RELATIVE_DAYS = {"позавчера": -2, "вчера": -1, "сегодня": 0, "завтра": 1, "послезавтра": 2}
# Closed-class adverbs of recency and frequency (deictic grammar words, as RELATIVE_DAYS): the agent
# says one only if people of this server are seen to use it (stage 4.33).
RECENCY_ADVERB = "недавно"
FREQUENCY_ADVERBS = frozenset({"часто", "чаще", "обычно", "постоянно"})


def source_kind(event: Event) -> str:
    # Imported dialogue actors are fictional even when they have Discord-shaped IDs.
    if "corpus" in event.source or "book" in event.source or event.source.startswith("seed:"):
        return "corpus_form"
    return "self_report"


def argument_ref(argument: ConceptArgument) -> str:
    return argument.head.participant_ref or f"concept:{argument.head.lemma}"


def bound_participants(thought: ClauseThought) -> tuple:
    """Instance bindings scope a lexical meaning; they never become synonyms."""
    return tuple(
        sorted(
            (dep.role, slot, word.participant_ref)
            for dep in thought.dependencies
            for slot, words in (
                ("head", (dep.argument.head,)),
                ("modifier", dep.argument.modifiers),
                ("postmodifier", dep.argument.postmodifiers),
            )
            for word in words
            if word.participant_ref
        )
    )


def semantic_time(time: SemanticTime, event: Event, timezone: tzinfo | None) -> SemanticTime:
    local = event.timestamp.astimezone(timezone)
    start = end = None
    if time.deictic in RELATIVE_DAYS:
        start = local.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
            days=RELATIVE_DAYS[time.deictic]
        )
        end = start + timedelta(days=1)
    elif time.deictic == "сейчас":
        start, end = local, local + timedelta(hours=1)
    return replace(
        time,
        anchor=event.utc_timestamp.isoformat(),
        start=start.astimezone(UTC).isoformat() if start else None,
        end=end.astimezone(UTC).isoformat() if end else None,
    )


def fact_thought(structure: StructuredUtterance) -> ClauseThought | None:
    """Reuse the stage-1 adapters, consuming an IR correction only as an update."""
    from debilgi.language.generative_planner import statement_thought

    if structure.corrections:
        # Keep token positions/scopes intact. Only the IR-marked correction
        # operator is consumed; embedded negation remains part of the claim.
        structure = replace(
            structure,
            corrections=(),
            tokens=tuple(
                replace(t, surface="", lemma="") if t.index == 0 and t.lemma == "нет" else t
                for t in structure.tokens
            ),
        )
    thought = statement_thought(structure, speaker="user") or parse_proposition(structure)
    if thought is None:
        return None
    if structure.clauses and structure.clauses[0].subject_ref:
        ref = structure.clauses[0].subject_ref.ref
        thought = replace(
            thought,
            dependencies=tuple(
                replace(
                    d,
                    argument=replace(
                        d.argument, head=replace(d.argument.head, participant_ref=ref)
                    ),
                )
                if d.role == "subject"
                else d
                for d in thought.dependencies
            ),
        )
    return thought


@dataclass(frozen=True, slots=True)
class ClaimQuery:
    guild_id: int
    channel_id: int | None
    speaker_id: int | None
    snapshot_at: str
    exclude_event_id: str
    predicate: str | None = None
    arguments: tuple[tuple[str, str], ...] = ()
    requested_role: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    tense: str | None = None
    deictic: str | None = None
    include_history: bool = False
    include_unresolved: bool = False
    calendar_zone: str | None = None
    predicate_parent: str | None = None
    intent_evidence_ids: tuple[str, ...] = ()
    requested_attribute: bool = False
    # (thing, word) for each word that says which thing is asked about («красный» of «фосфор»)
    qualities: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class CanonicalClaim:
    claim_id: str
    subject_ref: str
    predicate: str
    polarity: int
    source_kind: str
    source_event_id: str
    speaker_id: int
    source_time: str
    valid_from: str | None
    valid_to: str | None
    confidence: float
    thought: ClauseThought
    proof: MeaningProof
    supersedes: tuple[str, ...] = ()
    epistemic_status: str = "fact"


@dataclass(frozen=True, slots=True)
class Known:
    query: ClaimQuery
    claims: tuple[CanonicalClaim, ...]
    status: str = "Known"
    reports: tuple[CanonicalClaim, ...] = ()


@dataclass(frozen=True, slots=True)
class Unknown:
    query: ClaimQuery
    claims: tuple[CanonicalClaim, ...] = ()
    status: str = "Unknown"
    reports: tuple[CanonicalClaim, ...] = ()


def asked_qualities(text: str) -> tuple[tuple[str, str], ...]:
    """(``DEBILGI_THOUGHT_PARTS``) What a question says of the things it names: which one, whose."""
    from debilgi.config import thought_parts_enabled
    from debilgi.language.semantic_graph import read_thoughts

    if not thought_parts_enabled():
        return ()
    asked = [t for t in read_thoughts(text, perspective="user") if t.clause_kind == "question"]
    return tuple((d.argument.head.lemma, w.lemma) for t in asked if len(asked) == 1
                 for d in t.dependencies if d.role in {
                     "subject", "direct_object", "indirect_object"} and d.role != t.focus_role
                 for w in (*(m for m in d.argument.modifiers if m.part_of_speech == "adjective"
                             and m.lemma not in _POINTING),
                           *(m for m in d.argument.postmodifiers if m.part_of_speech == "noun")))


# these point at a thing or say whose it is, which turns with the speaker; none tells its kind
_POINTING = frozenset({"этот", "тот", "такой", "какой", "который", "весь", "каждый", "любой",
                       "мой", "твой", "наш", "ваш", "свой", "сам", "самый"})


def holds_qualities(thought: ClauseThought, qualities) -> bool:
    """Whether the things of a thought are the ones asked about, where the question says which."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    def words(argument) -> set[str]:
        return {r.lemma for w in (*argument.modifiers, *argument.postmodifiers)
                for part in re.findall(r"[^\W_]+(?:-[^\W_]+)*", f"{w.lemma} {w.surface}")
                for r in DEFAULT_MORPHOLOGY.parse_word(part.casefold())}

    for thing in {thing for thing, _ in qualities}:
        named = [words(d.argument) for d in thought.dependencies if d.argument.head.lemma == thing]
        asked = {word for of, word in qualities if of == thing}
        if named and not any(asked <= told for told in named):
            return False
    return True


def _asked_as_understood(text: str):
    """(``DEBILGI_THOUGHT_PARTS``) What a turn asks, taken from the thought it was understood as
    and not read a second time from its words: (doing, asked place, what else is said, whether it
    is asked of the agent). Only a question whose asked word the thought holds («Ты откуда?»,
    «Кем вы работаете?», «Как кошку зовут?»); with any other the words are read as before."""
    from debilgi.config import thought_answer_enabled, thought_parts_enabled
    from debilgi.language.semantic_graph import read_thoughts

    if not (thought_answer_enabled() and thought_parts_enabled()) or not text:
        return None
    asked = [t for t in read_thoughts(text, perspective="user") if t.clause_kind == "question"]
    if len(asked) != 1 or asked[0].focus_role is None or asked[0].negated:
        return None
    thought, others, of_agent, named = asked[0], [], False, False
    for dependency in thought.dependencies:
        head, role = dependency.argument.head, dependency.role
        if role == thought.focus_role:
            continue
        if role == "subject":
            named = True
            # said to one, «вы» is the agent too, and turned round it reads «мы»
            of_agent = head.lemma in {"я", "мы"}
        if role == "subject" and of_agent:
            continue
        if role in _CLAIM_PLACES:
            others.append((role, head.participant_ref or f"concept:{head.lemma}"))
    if not named or any(role == "subject" and ref == "concept:ты" for role, ref in others):
        return None  # whose it is stays with the words: «Где я живу?»
    return thought.predicate.lemma, thought.focus_role, tuple(others), of_agent


_CLAIM_PLACES = frozenset({"subject", "direct_object", "indirect_object",
                           "predicate_complement", "action_complement"})


_NAMED_PLACES = frozenset({"subject", "direct_object", "indirect_object", "location"})


def to_the_point(text: str, query, claims: tuple) -> tuple | None:
    """(``DEBILGI_THOUGHT_PARTS``) Of the claims a query brought, those that speak of what the
    question names, by the thought it was understood as. The query is made of the words alone and
    may have lost one («Кто живёт в Омске?» the place, «Ковальски плавает?» a name no dictionary
    has), and then whoever lives or swims anywhere came. ``None``: the question tells nothing
    more. Asked yes or no, another place is an answer («нет, в Туле»), another one is not."""
    from debilgi.config import thought_answer_enabled, thought_parts_enabled
    from debilgi.language.semantic_graph import read_thoughts

    if not (thought_answer_enabled() and thought_parts_enabled()) or "?" not in text:
        return None
    asked = [t for t in read_thoughts(text, perspective="user") if t.clause_kind == "question"]
    if not asked and claims:
        # not understood, and it names one of whom nothing here speaks («Кто Роман для Юли?»)
        from debilgi.language.generative_planner import analyze_structured_utterance

        told = {lemma for _, lemma in query.arguments} | {
            w.lemma for c in claims for d in c.thought.dependencies
            for w in (d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)}
        return () if any(
            t.part_of_speech == "noun" and (t.semantic_role or "").startswith("complement:")
            and t.lemma not in told for t in analyze_structured_utterance(text).tokens) else None
    if len(asked) != 1:
        return None
    places = _NAMED_PLACES if asked[0].focus_role else {"subject"}
    known = {role for role, _ in query.arguments}
    named = {d.role: d.argument for d in asked[0].dependencies
             if d.role in places - known - {asked[0].focus_role}
             and d.argument.head.part_of_speech == "noun"
             and d.argument.head.participant_ref is None}
    if not named:
        return None

    def other(d) -> bool:
        head = d.argument.head
        return (d.role in named and head.part_of_speech == "noun" and head.participant_ref is None
                and head.lemma != named[d.role].head.lemma)

    return tuple(c for c in claims if c.thought.predicate.lemma != asked[0].predicate.lemma
                 or not any(map(other, c.thought.dependencies)))


def query_from_event(
    event: Event,
    text: str | None = None,
    *,
    timezone: tzinfo | None = None,
    hypotheses=(),
) -> ClaimQuery:
    from debilgi.language.generative_planner import objective_for

    structure = event.meaning
    if text is not None and text != structure.text:
        structure = replace(event, payload={**event.payload, "content": text}).meaning
    objective = objective_for(structure)
    clause = next(
        (c for c in reversed(structure.clauses) if c.clause_kind == "question"),
        next(iter(structure.clauses), None),
    )
    if clause and clause.predicate_index is not None and clause.implicit_subject == "addressee":
        from debilgi.language.semantic_graph import _unnamed_doer

        if _unnamed_doer(structure.tokens[clause.predicate_index], clause, structure.tokens):
            # «Концерт отменили?» asks what others did, not what the one asked did
            clause = replace(clause, implicit_subject=None, subject_ref=None)
    arguments = []
    if clause:
        roles = (
            ("subject", clause.subject_indices),
            ("direct_object", clause.direct_object_indices),
            ("indirect_object", clause.indirect_object_indices),
            ("predicate_complement", clause.predicate_complement_indices),
            ("action_complement", clause.action_complement_indices),
        )
        for role, indices in roles:
            heads = [
                structure.tokens[i]
                for i in indices
                if structure.tokens[i].part_of_speech
                in {"noun", "pronoun", "verb", "participle", "adjective"}
                and structure.tokens[i].semantic_role != "question_target"
            ]
            if len(heads) > 1 and role == "predicate_complement":
                nouns = [t for t in heads if t.part_of_speech == "noun"]
                if len(nouns) == 1:
                    heads = nouns
            if len(heads) == 1:
                token = heads[0]
                arguments.append(
                    (role, token.participant.ref if token.participant else f"concept:{token.lemma}")
                )
        if clause.subject_ref and not any(role == "subject" for role, _ in arguments):
            arguments.append(("subject", clause.subject_ref.ref))
    time = semantic_time(clause.semantic_time, event, timezone) if clause else SemanticTime()
    if objective.predicate is None and clause and clause.implicit_predicate != "быть":
        arguments = [
            ("*", f"concept:{t.lemma}") for t in structure.tokens if t.part_of_speech == "noun"
        ]
    requested = {
        "кто": "subject",
        "что": "direct_object",
        "кому": "indirect_object",
        "где": "location",
        "почему": "cause",
        "зачем": "cause",
    }.get(objective.question_word)
    wh = next((t for t in structure.tokens if t.semantic_role == "question_target"), None)
    attribute = bool(wh and wh.part_of_speech == "adjective")
    if attribute and requested is None:
        requested = "direct_object"
    if wh and wh.index and structure.tokens[wh.index - 1].part_of_speech == "preposition":
        requested = "topic"
    bot_id = event.payload.get("bot_user_id")
    agent_addressed = bool(event.payload.get("bot_mentioned")) or (
        isinstance(bot_id, int)
        and bot_id in {event.target_id, event.payload.get("reply_to_author_id")}
    )
    agent_ref = f"discord:agent:{bot_id}" if isinstance(bot_id, int) else "discord:agent:unresolved"
    addressed_self = (
        agent_addressed
        and (
            any(t.lemma in {"ты", "вы", "твой", "ваш"} for t in structure.tokens)
            or bool(clause and clause.implicit_subject == "addressee")
            or any(t.lemma == "себя" for t in structure.tokens)
        )
        and (
            bool(clause and clause.clause_kind == "question")
            or bool(objective.question_word)
            or any(t.lemma == "себя" for t in structure.tokens)
        )
    )
    predicate = objective.predicate or (
        "быть" if clause and clause.implicit_predicate == "быть" else None
    )
    if clause and any(structure.tokens[i].lemma in {"я", "мы"} for i in clause.subject_indices):
        addressed_self = False
    if any(link.relation == "advcl:condition" for link in structure.clause_links):
        addressed_self = False
    if addressed_self:
        arguments = [(r, v) for r, v in arguments if r != "subject"]
        arguments.append(("subject", agent_ref))
        if any(t.lemma == "звать" for t in structure.tokens):
            predicate, requested = "называться", "predicate_complement"
            arguments = [("subject", agent_ref)]
        if any(t.lemma == "где" for t in structure.tokens):
            requested = "location"
    # These are query operators, not proposed answers. Keep the original
    # predicate as a one-hop parent; never materialize generalized claims.
    parent = None
    # «Чем занимаешься?» asks the same (instrumental of «что»); flag only, stage 4.33.
    # The analyser reads «чем» as a conjunction, so for this verb the word itself is the cue.
    asked_what = objective.question_word == "что" or (
        thought_content_enabled() and predicate == "заниматься"
        and any(t.surface.casefold() == "чем" for t in structure.tokens))
    if predicate in {"делать", "заниматься"} and asked_what:
        parent, predicate, requested = predicate, None, None
    # Nominal location questions license a copula without a lexical predicate.
    if requested == "location" and predicate is None:
        predicate = "быть"
    if objective.question_word == "кто" and addressed_self:
        predicate, requested = "быть", "predicate_complement"
    # Learned intentions can fill an unspecified grammatical slot only when
    # their request predicate and interrogative agree with this turn. Their
    # demonstrated response predicates never become facts or query contents.
    aligned = tuple(
        h
        for h in hypotheses[:8]
        if objective.predicate in h.signature.get("request_predicates", ())
        and objective.question_word == h.signature.get("requested_slot")
    )
    if not requested and not parent and aligned:
        cases = {h.signature.get("requested_case") for h in aligned}
        if len(cases) == 1:
            requested = {"dative": "indirect_object", "accusative": "direct_object"}.get(
                next(iter(cases))
            )
    understood = _asked_as_understood(text or structure.text)
    if understood is not None:
        asked_predicate, asked_role, others, of_agent = understood
        if agent_addressed if of_agent else not addressed_self:
            predicate, requested, parent = asked_predicate, asked_role, None
            arguments = list(others)
            if of_agent:
                arguments.append(("subject", agent_ref))
            if of_agent and predicate in {"делать", "заниматься"} and requested == "direct_object":
                parent, predicate, requested = predicate, None, None
    return ClaimQuery(
        event.guild_id,
        event.channel_id,
        event.actor_id,
        event.utc_timestamp.isoformat(),
        event.event_id,
        predicate,
        tuple(arguments),
        requested,
        time.start,
        time.end,
        time.tense,
        time.deictic,
        calendar_zone=getattr(timezone, "key", None),
        predicate_parent=parent,
        intent_evidence_ids=tuple(dict.fromkeys(i for h in aligned for i in h.evidence_ids))[:8],
        requested_attribute=attribute,
        qualities=asked_qualities(text or structure.text),
    )


def _said_to_asker(thought: ClauseThought, asker: str | None) -> ClauseThought:
    """What the asker called their own («мой дядя») is theirs when it is said back to them.
    ``asker`` None: every word of the thought is the asker's own."""
    from debilgi.language.morphology import deictic_counterpart

    def theirs(word):
        if asker is not None and word.participant_ref != asker or word.lemma not in {"мой", "наш"}:
            return word
        other = deictic_counterpart(word.lemma, possessives=True, inclusive_possessives=False)
        return replace(word, lemma=other, surface=other) if other else word

    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        d.argument, modifiers=tuple(theirs(w) for w in d.argument.modifiers),
        postmodifiers=tuple(theirs(w) for w in d.argument.postmodifiers)))
        for d in thought.dependencies))


def answer_thought(claim: CanonicalClaim, query: ClaimQuery) -> ClauseThought:
    """Realize the retained interval in the question's temporal perspective."""
    thought = claim.thought
    expression = query.deictic
    if not expression and thought.semantic_time.deictic in RELATIVE_DAYS and claim.valid_from:
        zone = ZoneInfo(query.calendar_zone) if query.calendar_zone else None
        date = datetime.fromisoformat(claim.valid_from).astimezone(zone).date()
        today = datetime.fromisoformat(query.snapshot_at).astimezone(zone).date()
        expression = next(
            (word for word, days in RELATIVE_DAYS.items() if days == (date - today).days),
            date.strftime("%d.%m.%Y"),
        )
    if expression and thought.semantic_time.deictic:
        old = thought.semantic_time.deictic
        thought = replace(
            thought,
            semantic_time=replace(thought.semantic_time, deictic=expression),
            dependencies=tuple(
                replace(
                    d,
                    argument=replace(
                        d.argument,
                        head=replace(d.argument.head, lemma=expression, surface=expression),
                    ),
                )
                if d.role == "manner" and d.argument.head.lemma == old
                else d
                for d in thought.dependencies
            ),
        )
    from debilgi.config import thought_parts_enabled, thought_scales_enabled

    if thought_parts_enabled():
        # (scales) a claim the asker made is all in their words, marked or not
        own = thought_scales_enabled() and claim.speaker_id == query.speaker_id
        thought = _said_to_asker(thought, None if own else f"discord:user:{query.speaker_id}")
    from debilgi.language.joined import TOLD_AS, TOLD_TOGETHER

    together = tuple(e for e in thought.evidence
                     if e in {"guess", "told_long_ago"} or e.startswith(
                         ("hedge:", TOLD_TOGETHER, TOLD_AS)))
    return replace(
        thought,
        confidence=claim.confidence,
        evidence=tuple(dict.fromkeys((
            claim.claim_id, *claim.proof.source_event_ids, *together))),
    )


def self_query(query: ClaimQuery) -> bool:
    return any(
        role == "subject" and ref.startswith("discord:agent:") for role, ref in query.arguments
    )


def activity_thought(predicate: str, target: str | None = None) -> ClauseThought:
    """An operation's semantic frame; wording is left to productive morphology.

    An intransitive operation (no ``target``) has the agent as its only argument.
    """
    from debilgi.language.productive_nlg import ConceptLexeme, SemanticDependency

    dependencies = [
        SemanticDependency("subject", ConceptArgument(ConceptLexeme("я", "я", "pronoun")))
    ]
    if target is not None:
        dependencies.append(
            SemanticDependency(
                "direct_object",
                ConceptArgument(
                    ConceptLexeme(target, target, "noun"), grammatical_case="accusative"
                ),
            )
        )
    return ClauseThought(
        ConceptLexeme(predicate, predicate, "verb", (("tense", "past"), ("gender", "masculine"))),
        tuple(dependencies),
        confidence=1.0,
    )
