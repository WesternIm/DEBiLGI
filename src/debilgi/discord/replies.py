"""Narrow opt-in bridge from a stored intent to a harmless text reply."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from contextvars import ContextVar
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from time import perf_counter

from debilgi.autonomy.policy import InitiativePolicy
from debilgi.cognition.affect import AffectRepository
from debilgi.cognition.core_repository import CognitiveRepository
from debilgi.cognition.dialogue_tasks import DialogueTaskRepository, task_candidate_metadata
from debilgi.cognition.models import ActionIntent, ActionType
from debilgi.config import own_word_enabled, thought_numbers_enabled, thought_roles_enabled
from debilgi.dataset.self_dataset import SelfDatasetRepository
from debilgi.events.models import Event
from debilgi.experience.consolidation import ExperienceConsolidator
from debilgi.experience.meaning_intents import MeaningIntentRepository, delivered_basis
from debilgi.experience.models import PreparedReply
from debilgi.knowledge import looked_up
from debilgi.knowledge.models import KnowledgeGrounding
from debilgi.knowledge.service import KnowledgeAcquisitionService
from debilgi.language import reading_budget, thinking
from debilgi.language.addressing import DEFAULT_ADDRESSING
from debilgi.language.arbitration import (
    ArbitrationDecision,
    ArbitrationProfile,
    ResponseArbitrator,
    ResponseCandidate,
    expert_profile,
)
from debilgi.language.arbitration_repository import ArbitrationRepository
from debilgi.language.assertion_experience import AssertionExperienceRepository
from debilgi.language.assertion_memory import build_assertion_memory
from debilgi.language.clarification_policy import lexical_question_target, requests_word_definition
from debilgi.language.communication import ResponseComposer, plan_issues
from debilgi.language.content import content_lemmas, content_tokens
from debilgi.language.context_gate import WorkingFocus, WorkingMemoryContextGate
from debilgi.language.conversational_repair import repair_for_utterance
from debilgi.language.dialogue_obligations import exchange_from_events
from debilgi.language.dialogue_state import analyze_dialogue_state
from debilgi.language.entities import render_message_content
from debilgi.language.generative_planner import (
    compatible_response_decisions,
    decide_response_mode,
    knowledge_limit_plan,
    plan_from_evidence,
    resolve_evidence_context,
    response_act_plan,
    response_self_questions,
)
from debilgi.language.interlocutor_intent import hypothesis_data
from debilgi.language.lexicon import LexiconService, WordAnalysis
from debilgi.language.open_questions import OpenLanguageQuestionService
from debilgi.language.planning import (
    ReplyContext,
    StructuredThought,
    thought_from_intent,
    utterance_plan,
)
from debilgi.language.pragmatics import analyze_pragmatics
from debilgi.language.processing_outcomes import ProcessingOutcomeRepository
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.language.recovery import is_identity_question
from debilgi.language.reference_answers import unrequested_definition
from debilgi.language.request_focus import supported_alternative
from debilgi.language.research_wait import LexicalResearchPending
from debilgi.language.response_requirements import response_requirement
from debilgi.language.response_trace import ResponseTraceRepository
from debilgi.language.same_marks import same_marks
from debilgi.language.semantic_assimilation import (
    SemanticAssimilationService,
    SemanticLessonGuidance,
)
from debilgi.language.surface_coherence import evaluate_surface
from debilgi.language.thought_board import HEDGES
from debilgi.language.tokenizer import tokenize
from debilgi.memory.short_term import ShortTermMemory
from debilgi.personality.expression import PersonalityExpressionEngine
from debilgi.personality.perspective import build_personality_perspective
from debilgi.reckoning import coded
from debilgi.reckoning.written import WRITTEN
from debilgi.social.models import RelationState, SocialReaction
from debilgi.social.repository import SocialReactionRepository

_A_FORMULA = 300  # letters: what is longer is no one formula
_A_TEXT = 150  # letters: what is longer, and of more than one line, is told to be asked about
_ENDS = re.compile(r"[.!…](?=\s|$)")
_SIGNS_OF_ONE = re.compile(r"[=√∫^+*/×·<>≤≥'→∞]")
_WHITESPACE_RE = re.compile("\\s+")
_failure_logger = logging.getLogger("debilgi.reply_failures")
_identity_logger = logging.getLogger("debilgi.identity_replies")
_NATIVE_FOCUS_SNAPSHOT = WorkingMemoryContextGate.snapshot


def _completion_snapshot(value) -> str | None:
    """Compare native JSON records without retaining a mutable alias to their contents."""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        # An unsupported record must use the original final deadline check.
        return None


def _prepared_completion_snapshot(prepared: PreparedReply) -> str | None:
    try:
        return _completion_snapshot(asdict(prepared))
    except (TypeError, ValueError, RecursionError):
        return None


def _same_admitted_surface(decision: ArbitrationDecision, candidate) -> bool:
    winner = decision.winner
    if winner is candidate:
        return True
    # ResponseArbitrator.decide may replace an admitted candidate only to add
    # its personal surface-choice diagnostics. Require the same proposal and
    # *all* other fields and provenance. An opener/rewording is not covered.
    if winner is None or decision.selection_reason != "personal_surface_choice":
        return False
    fields = ("candidate_id", "source", "renderer", "text", "speech_act",
              "source_confidence", "required_facts", "key_points")
    before_diagnostic = candidate.metadata.get("diagnostic")
    after_diagnostic = winner.metadata.get("diagnostic")
    return (winner.proposal is candidate.proposal
            and all(getattr(winner, field) == getattr(candidate, field) for field in fields)
            and {k: v for k, v in winner.metadata.items()
                 if k not in {"surface_choice", "diagnostic"}}
            == {k: v for k, v in candidate.metadata.items()
                if k not in {"surface_choice", "diagnostic"}}
            and isinstance(before_diagnostic, Mapping) and isinstance(after_diagnostic, Mapping)
            # Native content_diagnostic includes premise/evidence identifiers as
            # well. Only its one personal-surface-choice field may differ.
            and {k: v for k, v in before_diagnostic.items() if k != "surface_choice"}
            == {k: v for k, v in after_diagnostic.items() if k != "surface_choice"})


def _is_grounded_information(decision: ArbitrationDecision) -> bool:
    if decision.winner is None:
        return False
    metadata = decision.winner.metadata
    # The arbitrator's broader grounded_answer rank also covers some honest
    # knowledge limits. Only a reader-checked informative claim is eligible;
    # limits, speculation and social/expressive moves keep the outer check.
    return (metadata.get("communicative_status") == "inform"
            and metadata.get("reader_checked") is True
            and metadata.get("epistemic_status") not in {"hypothesis", "fantasy", "unknown"}
            and not any(metadata.get(key) for key in (
                "sleep_hypothesis_id", "supposition_licensed", "opinion_licensed",
                "fantasy_licensed", "curiosity_licensed", "fantasy")))


def _native_focus_gate(gate) -> bool:
    return (type(gate) is WorkingMemoryContextGate
            and getattr(gate.snapshot, "__func__", None) is _NATIVE_FOCUS_SNAPSHOT)


def _focus_matches_event(focus, event: Event) -> bool:
    raw = event.payload.get("content")
    return (type(focus) is WorkingFocus and focus.guild_id == event.guild_id
            and focus.channel_id == event.channel_id and isinstance(raw, str)
            and any(turn.source_id == event.event_id and turn.actor_id == event.actor_id
                    and turn.text == raw.strip() for turn in focus.turns))


class _ReplyCompletion:
    """One guaranteed-reply invocation, never a store of answers or a new budget.

    Only a fully read, admitted grounded answer can seal its actual PreparedReply.
    The sole work excluded after a seal is returning that object through diagnostic
    persistence and scheduling. A later failed check, changed request, or different
    task/object cannot use the seal; delivery validation is still separate.
    """

    def __init__(self, service, event: Event, budget: reading_budget.Budget):
        self.service = service
        self.event = event
        self.budget = budget
        self.task = asyncio.current_task()
        self.payload = _completion_snapshot(dict(event.payload))
        self.original_prompt = None
        self.decision = None
        self.prepared = None
        self.snapshot = None
        self.completed_at = None
        self.deadline = None
        self.focus_gate = self.focus = None
        self.active = True
        self.consumed = False

    def _matches(self, service, event: Event) -> bool:
        return (self.active and service is self.service and event is self.event
                and asyncio.current_task() is self.task
                and reading_budget._ACTIVE.get() is self.budget
                and self.payload is not None
                and self.payload == _completion_snapshot(dict(event.payload))
                and not event.payload.get("unread_fragments"))

    def remember_request(self, service, event: Event, prompt: str, limit: int):
        # _reply_context is the existing initial cleaned projection, before
        # thought/focus rewrites. A limit-length projection could be truncated
        # even if it later parses as a valid prefix, so fail closed for receipt.
        raw = event.payload.get("content")
        if (self._matches(service, event) and self.original_prompt is None
                and isinstance(raw, str) and 0 < len(prompt) < limit and len(raw) < limit):
            self.original_prompt = prompt

    def selected(self, service, event: Event, context, structure,
                 decision: ArbitrationDecision, *, repaired: bool):
        if not self._matches(service, event):
            return
        # A requested slot is intentionally unanswered in the *question*; all
        # other missing arguments, unsupported constructs or partial input are
        # ineligible. Do not certify a reading of only a focused earlier request.
        self.decision = None
        original = self.original_prompt
        if (not repaired and original is not None
                # The native question path may simply uppercase the initial
                # character of the already cleaned (lowercase) turn. Do not
                # normalize arbitrary differences or certify a restatement.
                and context.prompt in {original, original[:1].upper() + original[1:]}
                and context.focus_reason not in {"thinking_restatement", "thinking_reconsider"}
                and context.turn_prompt == context.prompt
                and structure.text == context.prompt and structure.supported and structure.tokens
                and all(slot.role == "question_target" and slot.reason == "requested_slot"
                        for slot in structure.unresolved_slots)
                and decision.event_id == event.event_id and not decision.used_fallback
                and _is_grounded_information(decision)
                and any(score.eligible and score.answer_status == "grounded_answer"
                        and _same_admitted_surface(decision, score.candidate)
                        for score in decision.scores)):
            self.decision = decision

    async def capture_focus(self, service, event: Event, decision: ArbitrationDecision | None):
        # Native WorkingFocus is an immutable, in-memory channel snapshot. This
        # deliberately does not claim a version of the entire evidence database.
        gate = service._context_gate
        if (decision is None or decision is not self.decision or not self._matches(service, event)
                or not _native_focus_gate(gate) or event.channel_id is None):
            return False
        focus = await gate.snapshot(event.guild_id, event.channel_id)
        if not _focus_matches_event(focus, event):
            return False
        self.focus = focus
        self.focus_gate = gate
        return True

    async def permits_late(self, service, event: Event, prepared: PreparedReply | None) -> bool:
        # Preserve the ordinary deadline path. Only late, same-object receipts
        # require this extra current-context safety read; no parser or SQL work.
        if (self.prepared is None or prepared is not self.prepared or not self._matches(service, event)
                or self.budget.rejected or reading_budget.monotonic() < self.budget.until
                or self.focus_gate is not service._context_gate
                or not _native_focus_gate(self.focus_gate)):
            return False
        latest = await self.focus_gate.snapshot(event.guild_id, event.channel_id)
        return (_focus_matches_event(latest, event) and latest == self.focus
                and self.permits(service, event, prepared))

    def seal(self, service, event: Event, prepared: PreparedReply,
             decision: ArbitrationDecision | None):
        if (not self._matches(service, event) or decision is None
                or decision is not self.decision or decision.winner is None
                or thinking.was_stopped()
                or prepared.fallback or prepared.candidate_count <= 0
                or prepared.text != decision.winner.text
                or prepared.arbitration_decision_id != decision.decision_id
                or prepared.winner_candidate_id != decision.winner.candidate_id):
            return
        snapshot = _prepared_completion_snapshot(prepared)
        if snapshot is None:
            return
        # All cognitive work and object construction have already finished. Check
        # the original cooperative deadline, including its sticky rejected state.
        reading_budget.check()
        completed_at = reading_budget.monotonic()
        if completed_at >= self.budget.until:
            reading_budget.check()
            return
        self.prepared = prepared
        self.snapshot = snapshot
        self.completed_at = completed_at
        self.deadline = self.budget.until

    def permits(self, service, event: Event, prepared: PreparedReply | None) -> bool:
        permitted = (not self.consumed and self.prepared is not None and prepared is self.prepared
                     and self._matches(service, event) and not self.budget.rejected
                     and self.deadline == self.budget.until
                     and self.completed_at is not None and self.completed_at < self.deadline
                     and self.snapshot == _prepared_completion_snapshot(prepared))
        if permitted:
            self.consumed = True
        return permitted

    def close(self):
        self.active = False
        self.prepared = self.decision = self.snapshot = self.payload = None
        self.focus_gate = self.focus = self.original_prompt = None
        self.task = self.service = self.event = self.budget = None


_REPLY_COMPLETION: ContextVar[_ReplyCompletion | None] = ContextVar(
    "guaranteed_reply_completion", default=None)


def _decision_trace_details(decision: ArbitrationDecision) -> dict[str, object]:
    return {
        "decision_id": decision.decision_id,
        "winner_candidate_id": decision.winner.candidate_id
        if decision.winner is not None
        else None,
        "sleep_hypothesis_id": decision.winner.metadata.get("sleep_hypothesis_id")
        if decision.winner else None,
        "winner_source": decision.winner.source if decision.winner is not None else None,
        "winner_text": decision.winner.text if decision.winner is not None else None,
        "diagnostic": dict(decision.winner.metadata["diagnostic"]) if decision.winner else None,
        "minimum_score": decision.minimum_score,
        "used_fallback": decision.used_fallback,
        "selection_reason": decision.selection_reason,
        "latency_ms": decision.latency_ms,
        "scores": tuple(
            {
                "candidate_id": score.candidate.candidate_id,
                "source": score.candidate.source,
                "renderer": score.candidate.renderer,
                "text": score.candidate.text,
                "total": score.total,
                "admission_score": score.admission_score,
                "answer_status": score.answer_status,
                "eligible": score.eligible,
                "rejection_reasons": score.rejection_reasons,
                "diagnostic": dict(score.candidate.metadata["diagnostic"]),
                "features": score.features.as_dict(),
                "weighted_components": dict(score.weighted_components),
            }
            for score in decision.scores
        ),
        "content_scores": tuple(
            {
                "proposal_id": score.proposal.proposal_id,
                "source": score.proposal.source,
                "response_goal": score.proposal.plan.response_goal,
                "total": score.total,
                "eligible": score.eligible,
                "rejection_reasons": score.rejection_reasons,
                "components": dict(score.components),
            }
            for score in decision.content_scores
        ),
    }


def elided_subject(proposal):
    """The same plan with the subject carried by the verb form («не знаю», not «я не знаю»)."""
    from debilgi.language.productive_nlg import ConceptArgument, SemanticDependency

    claim = proposal.plan.claim
    dependencies = tuple(
        SemanticDependency(d.role, ConceptArgument(
            replace(d.argument.head, features=(*d.argument.head.features, ("elided", "true"))),
            d.argument.modifiers, d.argument.preposition, d.argument.grammatical_case,
            d.argument.postmodifiers))
        if d.role == "subject" and d.argument.head.lemma in {"я", "мы"} else d
        for d in claim.dependencies)
    return replace(proposal, plan=replace(proposal.plan, claim=replace(
        claim, dependencies=dependencies)))


def _asks_of_the_person(plan, event) -> bool:
    """(``DEBILGI_THOUGHT_ROLES``, causes) the not-knowing is about the person's own story: the
    cause asked of is something they told of themselves, where the agent's memory ends."""
    limit = plan.knowledge_limit
    question = getattr(limit, "question", None) if limit is not None else None
    if question is None:
        return False
    from debilgi.language.being import no_ones

    of = "indirect_object" if no_ones(question) else "subject"  # «почему тебе грустно»
    return any(d.role == of and (
        d.argument.head.participant_ref == f"discord:user:{event.actor_id}"
        or d.argument.head.lemma == "ты" and not d.argument.head.participant_ref)
        for d in question.dependencies)


def _whole_reason_asked(plan) -> bool:
    """(``DEBILGI_THOUGHT_PARTS``) the question was read whole and it is its cause that is not
    known: that is said as «Кто ушёл?» gets it, instead of nothing («Почему нельзя курить?»)."""
    from debilgi.config import thought_parts_enabled
    from debilgi.language.own_word import holds_a_thought

    question = getattr(plan.knowledge_limit, "question", None)
    return (thought_parts_enabled() and question is not None and question.focus_role == "cause"
            # («Почему ты так думаешь?» with nothing said before: there is no such thought)
            and not holds_a_thought(question))


def _habit_surprise(proposals) -> tuple:
    """(``DEBILGI_THOUGHT_HABITS``) the surprise of a turn that went against a habit, as a
    state feature: how sure the expectation was."""
    found = [float(e.split(":", 2)[2]) for p in proposals for e in p.plan.claim.evidence
             if e.startswith("surprise:habit:")]
    return (("habit_surprise", max(found)),) if found else ()


def _tells_whose(plan) -> bool:
    """(``DEBILGI_THOUGHT_SPEECH``) the reply tells whose thought the asked one is («Вася
    думает, что Тимур врёт»): it takes neither answer to a yes-or-no question, as a limit
    takes neither."""
    from debilgi.config import thought_speech_enabled

    return (thought_speech_enabled() and plan.recalled is not None
            and "told_as_theirs" in plan.claim.evidence)


def _stands_by_itself(plan) -> bool:
    """The reply is no pick of one of the options by its words: it tells whose thought it is, or
    it was reckoned and is said as it came out («Что дольше, час или минута?» — «Час.»), or a
    piece of what was told is shown (what is offered is a hint: the told may be another thing)."""
    return _tells_whose(plan) or _in_signs(plan) or "shown" in plan.claim.evidence


def _told_here(plan, context) -> bool:
    """(``DEBILGI_THOUGHT_SPEECH``) the not-knowing is about a thing told in this channel: the
    asked doing of the asked one is among the facts told here, only its cause is missing
    («Тимур боится высоты», then «почему Тимур боится высоты?»)."""
    from debilgi.config import thought_speech_enabled

    limit = plan.knowledge_limit
    question = getattr(limit, "question", None) if limit is not None else None
    if not thought_speech_enabled() or question is None:
        return False
    from debilgi.language.being import no_ones

    of = "indirect_object" if no_ones(question) else "subject"
    subject = next((d.argument.head.lemma for d in question.dependencies
                    if d.role == of), None)
    if subject is None:
        return False
    return any(t.clause_kind != "content" and t.predicate.lemma == question.predicate.lemma
               and any(
        d.role == of and d.argument.head.lemma == subject for d in t.dependencies)
        for r in getattr(context, "meaning_records", ()) if r.kind == "fact"
        for t in r.conclusions)


class _InnerFailure:
    """The first pass failed inside (4.40): the reason, for the repair pass."""

    __slots__ = ("reason",)

    def __init__(self, reason: str) -> None:
        self.reason = reason


def _meant_shapes(planning) -> dict:
    """(``DEBILGI_THOUGHT_UNSAID``) the shapes of what the planner meant to say, kept at the
    top of its trace step: the full plans sit deeper than the trace keeps."""
    from debilgi.config import thought_unsaid_enabled

    if not thought_unsaid_enabled():
        return {}
    from debilgi.cognition.continuous import _thought_shape

    shapes = []
    for proposal in getattr(planning, "proposals", ()) or ():
        claim = getattr(getattr(proposal, "plan", None), "claim", None)
        if claim is not None:
            shapes.append(_thought_shape(claim.clause_kind, claim.predicate.lemma,
                                         (d.role for d in claim.dependencies)))
    return {"meant": shapes} if shapes else {}


class SafeMentionReplyService:
    _encyclopedia: looked_up.Encyclopedia | None = None  # (none, unless one is given)

    def __init__(
        self,
        repository: CognitiveRepository,
        memory: ShortTermMemory,
        expression_engine: PersonalityExpressionEngine,
        experience_consolidator: ExperienceConsolidator,
        initiative_policy: InitiativePolicy,
        *,
        social_reactions: SocialReactionRepository | None = None,
        knowledge_service: KnowledgeAcquisitionService | None = None,
        encyclopedia: looked_up.Encyclopedia | None = None,
        lexicon: LexiconService | None = None,
        self_dataset: SelfDatasetRepository | None = None,
        open_questions: OpenLanguageQuestionService | None = None,
        arbitration_repository: ArbitrationRepository | None = None,
        context_gate: WorkingMemoryContextGate | None = None,
        semantic_assimilation: SemanticAssimilationService | None = None,
        processing_outcomes: ProcessingOutcomeRepository | None = None,
        response_traces: ResponseTraceRepository | None = None,
        assertion_experiences: AssertionExperienceRepository | None = None,
        arbitration_minimum_score: float = 0.45,
        context_character_limit: int = 600,
        productive_only_replies: bool = False,
        response_deliberation_enabled: bool = True,
        proposition_memory: PropositionMemory | None = None,
        meaning_intents: MeaningIntentRepository | None = None,
        affect: AffectRepository | None = None,
        dialogue_tasks: DialogueTaskRepository | None = None,
        enabled: bool = False,
    ) -> None:
        if context_character_limit <= 0:
            raise ValueError("context_character_limit must be positive")
        self._repository = repository
        self._assertion_experiences = assertion_experiences
        self._memory = memory
        self._expression_engine = expression_engine
        self._experience_consolidator = experience_consolidator
        self._meaning_intents = meaning_intents
        self._interlocutor_withhold_reasons: OrderedDict[str, str] = OrderedDict()
        self._held_steps: dict[str, list[dict]] = {}
        self._affect = affect
        self._dialogue_tasks = dialogue_tasks
        self._initiative_policy = initiative_policy
        self._social_reactions = social_reactions
        self._knowledge_service = knowledge_service
        self._encyclopedia = encyclopedia
        self._lexicon = lexicon
        self._self_dataset = self_dataset
        self._open_questions = open_questions
        self._arbitration_repository = arbitration_repository
        self._context_gate = context_gate
        self._semantic_assimilation = semantic_assimilation
        self._processing_outcomes = processing_outcomes
        self._response_traces = response_traces
        self._arbitrator = ResponseArbitrator(minimum_score=arbitration_minimum_score)
        self._context_character_limit = context_character_limit
        self._productive_only_replies = productive_only_replies
        self._response_deliberation_enabled = response_deliberation_enabled
        self._proposition_memory = proposition_memory
        self._candidate_sources: OrderedDict[str, str] = OrderedDict()
        self._arbitration_decisions: OrderedDict[str, ArbitrationDecision] = OrderedDict()
        self.enabled = enabled
        self.sleep_cognition = None

    @property
    def productive_only_replies(self) -> bool:
        return self._productive_only_replies

    async def response_for(self, event: Event) -> str | None:
        prepared = await self.prepare_reply(event)
        return prepared.text if prepared else None

    async def _trace_begin(self, event: Event) -> None:
        if self._response_traces is None:
            return
        await self._response_traces.begin(event, prompt=self._clean_content(event))

    async def _trace_step(
        self,
        event_id: str,
        *,
        stage: str,
        component: str,
        status: str,
        summary: str,
        details: dict[str, object] | None = None,
    ) -> None:
        if self._response_traces is None:
            return
        held = self._held_steps.get(event_id)
        if held is not None:
            held.append(dict(event_id=event_id, stage=stage, component=component, status=status,
                             summary=summary, details=details))
            return
        await self._response_traces.step(
            event_id,
            stage=stage,
            component=component,
            status=status,
            summary=summary,
            details=details,
        )

    async def _hearing(self, event: Event):
        """(``DEBILGI_THOUGHT_EARS``) the turn is read with how this server uses its verbs."""
        from debilgi.config import thought_ears_enabled
        from debilgi.language.semantic_graph import HEARD_ISLANDS

        islands = None
        if thought_ears_enabled() and self._semantic_assimilation is not None:
            try:
                islands = await self._semantic_assimilation.dialogue_learning.word_islands(
                    event, hearing=True)
            except Exception:  # hearing only enriches reading; the reply goes on without it
                islands = None
        return HEARD_ISLANDS.set(islands)

    async def prepare_guaranteed_reply(
        self, event: Event, *, upstream_failure: str | None = None
    ) -> PreparedReply | None:
        """What can be said by what was told here, and else what the encyclopedia has to it."""
        reply = await self._prepared_from_here(event, upstream_failure=upstream_failure)
        unmarked = not str(event.payload.get("content") or "").rstrip().endswith("?")
        if (reply is None or reply.asks_back or reply.unknown and unmarked) and (
                upstream_failure is None) and (said := await self._from_the_board(
                    event, unanswered=True, asks_back=reply is not None and reply.asks_back)
                ) is not None:
            # (nothing took it for a question, or no one had a word to it, but it was told of)
            reply = self._reading_notice(event, said, source="board")
        reply = await self._from_the_encyclopedia(event, reply) or reply
        if reply is None and (kept := self._told_to_keep(event, thought_over=True)) is not None:
            # (silence after a whole text looks as if it was not heard)
            return self._reading_notice(event, kept)
        return reply

    async def _from_the_encyclopedia(
        self, event: Event, reply: PreparedReply | None
    ) -> PreparedReply | None:
        """Only where nothing here answers, or it is no more than a guess, and there is one to
        look into. It never takes the place of what was told here."""
        if self._encyclopedia is None or event.payload.get("bot_mentioned") is not True:
            return None
        guessed = reply is not None and reply.text.startswith(HEDGES[0])
        if not (reply is None or reply.unknown or guessed or reply.response_source == "unread"):
            return None
        asked = re.sub(r"<[@#:a][^>]*>", " ", str(event.payload.get("content") or "")).strip()
        told = () if self._proposition_memory is None else (
            text for _, text in await self._proposition_memory.own_lines(event))
        people = (str(one.get(key) or "") for one in (
            event.payload.get("author_identity") or {}, event.payload.get("bot_identity") or {},
            *(event.payload.get("mentioned_users") or ())) if isinstance(one, dict)
            for key in ("display_name", "username", "global_name", "name"))
        try:
            found = await looked_up.answered(asked, self._encyclopedia, told, people)
        except Exception as problem:  # (no network is no reason to stay silent)
            _failure_logger.warning("event=%s reason=encyclopedia_unreachable error=%s",
                                    event.event_id, type(problem).__name__)
            return None
        if found is None or guessed and not found.found.level:
            return None
        return self._reading_notice(event, found.said(), source="encyclopedia")

    async def _prepared_from_here(
        self, event: Event, *, upstream_failure: str | None = None
    ) -> PreparedReply | None:
        """Guarantee a user-facing response for every direct, enabled mention."""
        from debilgi.language.semantic_graph import HEARD_ISLANDS

        if thought_numbers_enabled() and (
                said := coded.answered(str(event.payload.get("content") or ""))):
            # (a function is no sentence: it is told by its own signs, not by the reading of words)
            return self._reading_notice(event, said, source="coded")
        completion = None
        completion_token = _REPLY_COMPLETION.set(None)
        try:
            reading_budget.check()
            budget = reading_budget._ACTIVE.get()
            if budget is not None and upstream_failure is None:
                completion = _ReplyCompletion(self, event, budget)
                _REPLY_COMPLETION.set(completion)
            token = await self._hearing(event)
            try:
                result = await self._prepare_guaranteed_reply(
                    event, upstream_failure=upstream_failure
                )
                if completion is None or not await completion.permits_late(self, event, result):
                    reading_budget.check()
                if result is None and event.payload.get("unread_fragments"):
                    return self._reading_notice(event, "Не удалось разобрать часть сообщения.")
                return result
            finally:
                HEARD_ISLANDS.reset(token)
        except reading_budget.Unread:
            text = ("Не успел додумать до конца." if thinking.seconds() <= 0
                    else "Не получилось прочитать сообщение.")
            if (said := self._by_signs(event)) is not None:
                return self._reading_notice(event, said, source="by_signs")
            return self._reading_notice(
                event, await self._from_the_board(event) or self._told_to_keep(event) or text)
        finally:
            if completion is not None:
                completion.close()
            _REPLY_COMPLETION.reset(completion_token)

    def _told_to_keep(self, event: Event, *, thought_over: bool = False) -> str | None:
        """A long text he had no time to think through is no failure: it is kept as it was told,
        and is read when it is asked about."""
        from debilgi.config import thought_board_enabled

        told = str(event.payload.get("content") or "").strip()
        if not (thought_board_enabled() and self._proposition_memory) or told.endswith("?") or (
                len(_ENDS.findall(told)) < 2 or len(told) < _A_TEXT):
            return None
        return ("Запомнил" if thought_over else "Весь сразу не осмыслил, но запомнил"
                ) + ". Спрашивай по тексту."

    def _by_signs(self, event: Event) -> str | None:
        """A formula is no sentence: where the reading of words gave it up, its signs still say
        what it comes to."""
        from debilgi.language.generative_planner import _in_signs
        from debilgi.reckoning.marked import in_signs

        if not thought_numbers_enabled() or thinking.seconds() <= 0:
            return None
        asked = in_signs(re.sub(
            r"<[@#:a][^>]*>", " ", str(event.payload.get("content") or "")).strip())
        if len(asked) > _A_FORMULA or not _SIGNS_OF_ONE.search(asked):
            return None
        try:
            with reading_budget.reading(reading_budget.Budget(reading_budget.monotonic() + min(
                    reading_budget.WINDOW / 2, thinking.seconds()))):
                reading_budget.check()
                return _in_signs(asked, [])
        except reading_budget.Unread:
            return None

    async def _from_the_board(self, event: Event, *, unanswered: bool = False,
                              asks_back: bool = False) -> str | None:
        """Time ran out before a whole answer was thought through: what lies on the board already
        is still said. Only for a message the reader had its full time for. ``unanswered``: time
        was enough, but no one answered; people ask with no «?» too, and then a mere guess is not
        said, for it may be no question. Nor is it in place of asking who «он» is (``asks_back``)."""
        from debilgi.config import thought_board_enabled, thought_loose_enabled
        from debilgi.language import learnt_reader, own_task, thought_board

        asked = str(event.payload.get("content") or "")
        if event.payload.get("bot_mentioned") is not True or not (thought_board_enabled() and thought_loose_enabled() and self._proposition_memory
                ) or thinking.seconds() <= 0 or (
                reading_budget.allowance(asked) < reading_budget.WINDOW):
            return None
        asked = re.sub(r"<[@#:a][^>]*>", " ", asked).strip()
        sets_a_task = False
        least = thought_board.MAYBE if asks_back else thought_board.GUESS
        if not asked.endswith("?"):
            book = learnt_reader.book() if unanswered else None
            if book is None:
                return None
            if not book.asks_unmarked(asked):
                sets_a_task = True  # («найди вес»: it is seen below, by what was told)
            else:
                least = thought_board.MAYBE
        try:
            with reading_budget.reading(reading_budget.Budget(
                    reading_budget.monotonic() + thought_board.LATE)):
                told = await self._proposition_memory.own_lines(event, about=asked)
                texts = (*await self._proposition_memory.told_long_ago(event, asked),
                         *(text for _, text in told))
                if sets_a_task:
                    if not (own_task.turned_down(asked, texts) or own_task.set_by(asked, texts)):
                        return None
                    least = thought_board.GUESS
                found = thought_board.look(asked, texts, alone=unanswered)
        except reading_budget.Unread:
            return None
        if found is None or found.trust >= least:
            return found and found.said()
        # (the piece is not to be trusted at all, and still this is where it was told of)
        return found.place() if unanswered and least == thought_board.GUESS and (
            not found.by_itself) else None

    def _reading_notice(
        self, event: Event, text: str, source: str = "unread"
    ) -> PreparedReply | None:
        if (not self.enabled or event.payload.get("bot_mentioned") is not True
                or event.payload.get("author_is_bot") is True):
            return None
        intent = self._direct_reply_intent(event)
        return PreparedReply(
            text=text, intent_id=intent.intent_id, tokens=tokenize(text),
            genome_signature=self._expression_engine.express(intent).genome_signature,
            candidate_count=int(source != "unread"), fallback=source == "unread",
            response_source=source,
        )

    async def _prepare_guaranteed_reply(
        self, event: Event, *, upstream_failure: str | None = None
    ) -> PreparedReply | None:
        if not self.enabled:
            await self._trace_begin(event)
            await self._trace_step(
                event.event_id,
                stage="preparation",
                component="safe_reply_service",
                status="withheld",
                summary="reply service is disabled",
                details={"reason": "replies_disabled"},
            )
            return None
        if (
            event.payload.get("bot_mentioned") is not True
            or event.payload.get("author_is_bot") is True
        ):
            await self._trace_begin(event)
            await self._trace_step(
                event.event_id,
                stage="addressing",
                component="dialogue_loop_guard",
                status="withheld",
                summary="the turn does not require an agent reply",
                details={
                    "reason": "bot_author_loop_prevented"
                    if event.payload.get("author_is_bot")
                    else "not_addressed"
                },
            )
            return None
        await self._trace_begin(event)
        if upstream_failure is not None:
            await self._trace_step(
                event.event_id,
                stage="upstream",
                component="event_pipeline",
                status="failed",
                summary="event processing failed before reply generation",
                details={"failure": upstream_failure},
            )
            self._log_reply_failure(event, upstream_failure)
            return await self._prepare_data_exploration(event)
        try:
            prepared = await self.prepare_reply(event)
        except asyncio.CancelledError:
            raise
        except reading_budget.Unread:
            raise
        except LexicalResearchPending:
            return await self._prepare_data_exploration(event)
        except Exception as exc:
            await self._trace_step(
                event.event_id,
                stage="generation",
                component="safe_reply_service",
                status="failed",
                summary="reply generation raised an exception",
                details={"exception_type": type(exc).__name__, "exception": str(exc)},
            )
            self._log_reply_failure(event, "generation_exception", exc)
            return await self._prepare_data_exploration(event)
        if prepared is not None and prepared.text.strip():
            return prepared
        return await self._prepare_data_exploration(event)

    async def prepare_reply(self, event: Event) -> PreparedReply | None:
        from debilgi.language.semantic_graph import HEARD_ISLANDS

        token = await self._hearing(event)
        try:
            with thinking.of_a_turn():
                return await self._prepare_reply(event)
        finally:
            HEARD_ISLANDS.reset(token)

    async def _prepare_reply(self, event: Event) -> PreparedReply | None:
        if (
            not self.enabled
            or event.payload.get("bot_mentioned") is not True
            or event.payload.get("author_is_bot") is True
        ):
            return None
        await self._trace_begin(event)
        intent = await self._repository.intent_for_event(event.event_id)
        if intent is None:
            intent = self._direct_reply_intent(event)
        if intent is None:
            await self._trace_step(
                event.event_id,
                stage="intent",
                component="cognitive_repository",
                status="missing",
                summary="no action intent was available",
            )
            return None
        await self._trace_step(
            event.event_id,
            stage="intent",
            component="cognitive_repository",
            status="selected",
            summary="action intent selected",
            details={
                "intent_id": intent.intent_id,
                "action_type": intent.action_type.value,
                "confidence": intent.confidence,
                "evidence": intent.evidence,
                "reasoning_trace": intent.reasoning_trace,
            },
        )
        context = await self._reply_context(event, intent)
        if (completion := _REPLY_COMPLETION.get()) is not None:
            completion.remember_request(self, event, context.prompt, self._context_character_limit)
        if (played := await self._at_the_table(event, intent, context)) is not None:
            return played
        await self._trace_step(
            event.event_id,
            stage="context",
            component="reply_context",
            status="assembled",
            summary="conversation and knowledge context assembled",
            details={
                "prompt": context.prompt,
                "dialogue_messages": context.dialogue_messages,
                "consultation_messages": context.consultation_messages,
                "exact_answer": context.exact_answer,
                "required_facts": context.required_facts,
                "knowledge_facts": context.knowledge_facts,
                "dialogue_state": context.dialogue_state,
                "dialogue_situation": context.dialogue_situation,
                "affect_features": context.affect_features,
            },
        )
        plan = utterance_plan(thought_from_intent(intent), context=context)
        if plan is None:
            intent = self._direct_reply_intent(event)
            plan = utterance_plan(thought_from_intent(intent), context=context)
        if plan is None:
            await self._trace_step(
                event.event_id,
                stage="planning",
                component="utterance_plan",
                status="failed",
                summary="utterance plan could not be created",
            )
            return None
        await self._trace_step(
            event.event_id,
            stage="planning",
            component="utterance_plan",
            status="created",
            summary="meaning-level utterance plan created",
            details={
                "speech_act": plan.speech_act,
                "objective": plan.thought.objective,
                "confidence": plan.thought.confidence,
            },
        )
        text = await self._generate_evidence_reply(event, plan)
        if unrequested_definition(
            text, plan.context.prompt, plan.context.reference_definitions
        ) or requests_word_definition(text):
            self._arbitration_decisions.pop(event.event_id, None)
            text = ""
            if requests_word_definition(text) or unrequested_definition(
                text, plan.context.prompt, plan.context.reference_definitions
            ):
                text = ""
                self._arbitration_decisions.pop(event.event_id, None)
        if not text or context.personality is None:
            return None
        arbitration = self._arbitration_decisions.pop(event.event_id, None)
        candidate_source = self._candidate_sources.pop(event.event_id, "graph")
        prepared = PreparedReply(
            text=text,
            intent_id=intent.intent_id,
            tokens=tokenize(text),
            genome_signature=context.personality.genome_signature,
            candidate_count=len(arbitration.scores)
            if arbitration is not None
            else context.personality.candidate_count,
            fallback=arbitration.used_fallback
            if arbitration is not None
            else candidate_source in {"fallback", "board_hypothesis"},
            response_source=f"arbitrated:{arbitration.winner.source}"
            if arbitration is not None and arbitration.winner is not None
            else candidate_source,
            arbitration_decision_id=arbitration.decision_id if arbitration is not None else None,
            winner_candidate_id=arbitration.winner.candidate_id
            if arbitration is not None and arbitration.winner is not None
            else None,
            arbitration_weight_version=arbitration.weight_version if arbitration is not None else 0,
            unknown=arbitration is not None and arbitration.winner is not None
            and arbitration.winner.metadata.get("epistemic_query") is not None,
            asks_back=arbitration is not None and arbitration.winner is not None
            and arbitration.winner.metadata.get("genuine_clarification") is True,
            assertion_experience=arbitration.winner.metadata.get("assertion_experience")
            if arbitration is not None
            and arbitration.winner is not None
            and (arbitration.winner.text == text)
            else None,
            meaning_intention_id=arbitration.winner.metadata.get("meaning_intention_id")
            if arbitration is not None
            and arbitration.winner is not None
            and (arbitration.winner.text == text)
            else None,
            dialogue_task_id=str(arbitration.winner.metadata["dialogue_task_id"])
            if arbitration is not None
            and arbitration.winner is not None
            and (arbitration.winner.text == text)
            and arbitration.winner.metadata.get("dialogue_task_id")
            else None,
            dialogue_task_progress=float(arbitration.winner.metadata["dialogue_task_progress"])
            if arbitration is not None
            and arbitration.winner is not None
            and (arbitration.winner.text == text)
            and isinstance(arbitration.winner.metadata.get("dialogue_task_progress"), int | float)
            else None,
        )
        if (completion := _REPLY_COMPLETION.get()) is not None:
            if await completion.capture_focus(self, event, arbitration):
                completion.seal(self, event, prepared, arbitration)
        await self._trace_step(
            event.event_id,
            stage="prepared",
            component="safe_reply_service",
            status="ready",
            summary="reply is ready for the context gate",
            details={
                "text": prepared.text,
                "response_source": prepared.response_source,
                "fallback": prepared.fallback,
                "candidate_count": prepared.candidate_count,
                "arbitration_decision_id": prepared.arbitration_decision_id,
                "winner_candidate_id": prepared.winner_candidate_id,
            },
        )
        return prepared

    async def _at_the_table(self, event: Event, intent, context) -> PreparedReply | None:
        """(``DEBILGI_THOUGHT_TABLE``) A turn of a game played with this person here, or one that
        calls to it: what is answered is a move and the board, and no meaning to weigh."""
        from debilgi.config import thought_table_enabled

        if not thought_table_enabled() or context.personality is None:
            return None
        from debilgi.discord.table import Tables

        self._tables = getattr(self, "_tables", None) or Tables()
        who = (event.guild_id, event.channel_id, event.actor_id)
        text = await asyncio.to_thread(self._tables.said, who, context.prompt)
        if text is None:
            return None
        await self._trace_step(
            event.event_id, stage="prepared", component="table", status="ready",
            summary="a turn of a game", details={"text": text})
        return PreparedReply(
            text=text, intent_id=intent.intent_id, tokens=tokenize(text),
            genome_signature=context.personality.genome_signature,
            candidate_count=1, response_source="game")

    async def prepare_initiative(self, event: Event) -> PreparedReply | None:
        if event.payload.get("author_is_bot"):
            return None
        intent = await self._repository.intent_for_event(event.event_id)
        if intent is None:
            return None
        decision = await self._initiative_policy.evaluate(event, intent)
        if not decision.should_initiate or decision.goal_id is None:
            return None
        context = await self._reply_context(event, intent)
        from debilgi.config import thought_content_enabled

        if context.exact_answer is None and not thought_content_enabled():
            # (4.38: under the flag a question about the unknown is a plan, ``curiosity_plans``)
            curiosity_question = await self._curiosity_question(event)
            if curiosity_question:
                context = replace(context, exact_answer=curiosity_question)
        thought = StructuredThought(
            action_type=ActionType.ASK_QUESTION,
            target_id=event.actor_id,
            objective="reduce uncertainty through voluntary inquiry",
            confidence=intent.confidence,
            evidence=(*intent.evidence, decision.goal_id),
        )
        plan = utterance_plan(thought, context=context)
        if plan is None:
            return None
        text = await self._generate_evidence_reply(event, plan)
        if text and (not text.rstrip().endswith("?")):
            repair = repair_for_utterance(context.structure, analyze_pragmatics(context.prompt))
            text = repair.realize() or text
        if not text or context.personality is None:
            return None
        return PreparedReply(
            text=text,
            intent_id=intent.intent_id,
            tokens=tokenize(text),
            genome_signature=context.personality.genome_signature,
            candidate_count=context.personality.candidate_count,
            initiative=True,
            goal_id=decision.goal_id,
            initiative_drive=decision.drive,
            initiative_reasoning=decision.reasoning,
            response_source="initiative_graph",
        )

    async def record_sent(
        self, prompt: Event, *, response_message_id: int, reply: PreparedReply, created_at: datetime
    ) -> None:
        if self._proposition_memory is not None:
            from debilgi.language.canonical_claims import activity_thought

            await self._proposition_memory.record_agent_activity(
                prompt,
                source_key=f"receipt:{prompt.channel_id}:{response_message_id}",
                operation="send",
                thought=activity_thought("отправить", "сообщение"),
                occurred_at=created_at,
                receipt_id=response_message_id,
            )
        if self._dialogue_tasks is not None and reply.dialogue_task_id is not None:
            await self._dialogue_tasks.record_attempt(
                prompt,
                task_id=reply.dialogue_task_id,
                response_message_id=response_message_id,
                text=reply.text,
                created_at=created_at,
                predicted_progress=reply.dialogue_task_progress,
            )
        if self._meaning_intents is not None and reply.meaning_intention_id is not None:
            await self._meaning_intents.record_sent(
                prompt,
                intention_id=reply.meaning_intention_id,
                response_message_id=response_message_id,
                created_at=created_at,
                text=reply.text,
            )
        if self._assertion_experiences is not None and reply.assertion_experience is not None:
            await self._assertion_experiences.record_sent(
                prompt,
                response_message_id=response_message_id,
                proposal=reply.assertion_experience,
                created_at=created_at,
            )
        if reply.response_source in {"unread", "coded", "by_signs"}:  # (no speech to learn from)
            return
        prompt_text = self._clean_content(prompt)
        if reply.processing_outcome is not None and self._processing_outcomes is not None:
            await self._processing_outcomes.save(
                prompt,
                reply.processing_outcome,
                response_message_id=response_message_id,
                created_at=created_at,
            )
        if reply.arbitration_decision_id is not None and self._arbitration_repository is not None:
            await self._arbitration_repository.mark_sent(
                reply.arbitration_decision_id,
                response_message_id=response_message_id,
                sent_at=created_at,
            )
        if is_identity_question(prompt_text):
            _identity_logger.info(
                "event=%s guild=%s channel=%s actor=%s prompt=%r response=%r",
                prompt.event_id,
                prompt.guild_id,
                prompt.channel_id,
                prompt.actor_id,
                _one_line(prompt_text),
                _one_line(reply.text),
            )
        pending_concept = reply.pending_concept or lexical_question_target(reply.text)
        if (
            pending_concept is not None
            and self._open_questions is not None
            and requests_word_definition(reply.text)
        ):
            await self._open_questions.open_for(
                prompt,
                concept=pending_concept,
                question_message_id=response_message_id,
                asked_at=created_at,
            )
        if (
            reply.fallback
            or reply.contextual_learning
            or (not evaluate_surface(reply.text).learnable)
        ):
            return
        await self._experience_consolidator.register_sent(
            prompt, response_message_id=response_message_id, reply=reply, created_at=created_at
        )
        if self._self_dataset is not None:
            await self._self_dataset.capture_exchange(
                prompt, response_message_id=response_message_id, reply=reply, created_at=created_at
            )
        if reply.initiative:
            await self._initiative_policy.autonomy.start_goal(
                prompt, response_message_id=response_message_id, reply=reply, created_at=created_at
            )

    async def _reply_context(self, event: Event, intent: ActionIntent) -> ReplyContext:
        turn_form = event.turn_form
        prompt = self._clean_content(event)
        from debilgi.config import temporal_coordinate_enabled

        calendar_zone = (getattr(getattr(self._proposition_memory, "_timezone", None), "key", None)
                         if temporal_coordinate_enabled() else None)
        affect_features: tuple[tuple[str, float], ...] = ()
        if self._affect is not None and event.actor_id is not None:
            affect_features = (
                await self._affect.state(event.guild_id, event.actor_id, at=event.utc_timestamp)
            ).features
        expressive_intent = replace(
            intent, decision_context={**intent.decision_context, **dict(affect_features)}
        )
        personality = (
            self._expression_engine.express(expressive_intent)
            if self._proposition_memory is None
            or event.actor_id is None
            or event.channel_id is None
            else None
        )
        if event.actor_id is None or event.channel_id is None:
            return ReplyContext(
                prompt=prompt,
                turn_form=turn_form,
                source_event_id=event.event_id,
                source_timestamp=event.timestamp, calendar_zone=calendar_zone,
                input_meaning=event.meaning,
                seed=_stable_response_seed(prompt, scope=str(event.guild_id)),
                personality=personality,
                perspective=build_personality_perspective(personality),
                affect_features=affect_features,
            )
        turns, lesson, reaction, relation, grounding = await asyncio.gather(
            self._recent_turns(event),
            self._semantic_lesson_context(event, prompt),
            self._reaction_context(event),
            self._relation_context(event),
            self._knowledge_context(event, prompt),
        )
        addressed = tuple(
            t
            for t in turns
            if t.actor_id == event.actor_id
            and (not t.payload.get("author_is_bot"))
            or (
                t.payload.get("author_is_bot")
                and t.actor_id == event.payload.get("bot_user_id")
                and (t.target_id == event.actor_id)
            )
        )
        from debilgi.language.pointed import at_hand

        addressed = tuple(addressed[i] for i in at_hand(
            prompt, [str(t.payload.get("content") or "") for t in addressed]))
        messages = await self._said_in(addressed)
        # who says it stands with it, for «я» and «ты» are not the same in both
        consultation = tuple(
            f"{'agent' if t.payload.get('author_is_bot') is True else 'user'}: {said}"
            for t, said in zip(addressed, messages, strict=True) if said)
        state = replace(
            analyze_dialogue_state(prompt, messages, structure=event.meaning),
            exchange=exchange_from_events(turns, event),
        )
        situation = (
            await self._dialogue_tasks.deliberate(
                event, prompt=prompt, consultation_messages=consultation, dialogue_state=state
            )
            if self._dialogue_tasks is not None
            else None
        )
        expressive_intent = replace(
            intent,
            decision_context={
                **intent.decision_context,
                **dict(affect_features),
                **(dict(situation.features) if situation else {}),
            },
        )
        personality = self._expression_engine.express(expressive_intent)
        return ReplyContext(
            prompt=prompt,
            turn_form=turn_form,
            source_event_id=event.event_id,
            source_timestamp=event.timestamp, calendar_zone=calendar_zone,
            input_meaning=event.meaning,
            seed=_stable_response_seed(prompt, scope=f"{event.guild_id}:{event.channel_id}"),
            personality=personality,
            perspective=build_personality_perspective(
                personality, reaction=reaction, relation=relation
            ),
            reaction=reaction,
            relation=relation,
            dialogue_messages=messages,
            consultation_messages=consultation,
            dialogue_state=state,
            dialogue_situation=situation,
            affect_features=affect_features,
            assertion_memory=build_assertion_memory(turns, event),
            dependency_patterns=lesson.dependency_patterns,
            learned_syntax_patterns=lesson.syntax_patterns,
            learned_constructions=lesson.constructions,
            knowledge_facts=grounding.facts,
            required_facts=grounding.facts,
            exact_answer=grounding.exact_answer,
        )

    async def _recent_turns(self, event: Event) -> tuple[Event, ...]:
        """What was said here before this turn, oldest first."""
        if self._proposition_memory is not None:
            return await self._proposition_memory.recent_conversation(event)
        return tuple(e for e in await self._memory.channel_context(
            event.guild_id, event.channel_id)
            if e.event_id != event.event_id and e.utc_timestamp <= event.utc_timestamp)

    async def _semantic_lesson_context(self, event: Event, prompt: str) -> SemanticLessonGuidance:
        if self._semantic_assimilation is None:
            return SemanticLessonGuidance()
        return await self._semantic_assimilation.guidance_for_prompt(event.guild_id, prompt)

    @staticmethod
    def _direct_reply_intent(event: Event) -> ActionIntent:
        """An observed direct address permits a reply even without a stored intent."""
        return ActionIntent(
            intent_id=f"local-response:{event.event_id}",
            guild_id=event.guild_id,
            action_type=ActionType.SHORT_REPLY,
            target_id=event.actor_id,
            channel_id=event.channel_id,
            urgency=0.5,
            confidence=0.25,
            expected_effect={"hypothesis": "respond_to_observed_message"},
            reasoning_trace=({"source": "direct_address", "event_id": event.event_id},),
            evidence=(event.event_id,),
            decision_context={"state_uncertainty": 1.0},
            created_at=event.utc_timestamp,
            expires_at=event.utc_timestamp + timedelta(minutes=5),
        )

    async def _prepare_data_exploration(self, event: Event) -> PreparedReply | None:
        """Enter the same meaning policy once when upstream preparation failed."""
        if event.event_id in self._arbitration_decisions:
            self._arbitration_decisions.pop(event.event_id, None)
            return await self._withhold_non_productive_failure(
                event,
                self._interlocutor_withhold_reasons.pop(
                    event.event_id, "unrealizable_selected_plan"
                ),
            )
        intent = self._direct_reply_intent(event)
        affect_features: tuple[tuple[str, float], ...] = ()
        if self._affect is not None and event.actor_id is not None:
            affect_features = (
                await self._affect.state(event.guild_id, event.actor_id, at=event.utc_timestamp)
            ).features
            intent = replace(
                intent, decision_context={**intent.decision_context, **dict(affect_features)}
            )
        dialogue_situation = (
            await self._dialogue_tasks.situation(event.guild_id, event.channel_id, event.actor_id)
            if self._dialogue_tasks is not None
            and event.channel_id is not None
            and (event.actor_id is not None)
            else None
        )
        context = ReplyContext(
            prompt=self._clean_content(event),
            seed=event.event_id,
            personality=self._expression_engine.express(intent),
            source_event_id=event.event_id,
            input_meaning=event.meaning,
            dialogue_situation=dialogue_situation,
            affect_features=affect_features,
        )
        plan = utterance_plan(thought_from_intent(intent), context=context)
        try:
            await self._generate_evidence_reply(event, plan)
        except Exception:
            _failure_logger.exception("event=%s reason=query_execution_failed", event.event_id)
            return await self._withhold_non_productive_failure(event, "query_execution_failed")
        decision = self._arbitration_decisions.get(event.event_id)
        if decision is None:
            return await self._withhold_non_productive_failure(event, "unrealizable_selected_plan")
        winner = decision.winner
        self._arbitration_decisions.pop(event.event_id, None)
        self._candidate_sources.pop(event.event_id, None)
        if winner is None:
            return await self._withhold_non_productive_failure(
                event,
                self._interlocutor_withhold_reasons.pop(
                    event.event_id, "exploration_did_not_fulfill_dialogue_task"
                ),
            )
        return PreparedReply(
            text=winner.text,
            intent_id=intent.intent_id,
            tokens=tokenize(winner.text),
            genome_signature=context.personality.genome_signature,
            candidate_count=len(decision.scores),
            fallback=False,
            response_source=f"arbitrated:{winner.source}",
            meaning_intention_id=winner.metadata.get("meaning_intention_id"),
            arbitration_decision_id=decision.decision_id,
            winner_candidate_id=winner.candidate_id,
            arbitration_weight_version=decision.weight_version,
            dialogue_task_id=str(winner.metadata["dialogue_task_id"])
            if winner.metadata.get("dialogue_task_id")
            else None,
            dialogue_task_progress=float(winner.metadata["dialogue_task_progress"])
            if isinstance(winner.metadata.get("dialogue_task_progress"), int | float)
            else None,
        )

    async def _generate_evidence_reply(
        self, event: Event, utterance, *, remember: bool = True
    ) -> str:
        from debilgi.language.own_talk import knowing
        from debilgi.language.semantic_graph import canonical_meanings

        canon = await self._lexicon.canonical_lemmas(event.guild_id) if self._lexicon else {}
        with canonical_meanings(canon), knowing(await self._told_before(event)):
            return await self._generate_canonical_reply(event, utterance, remember=remember)

    async def _told_before(self, event: Event) -> tuple[str, ...]:
        """The lines this person said here before, for the new words in them."""
        from debilgi.config import thought_loose_enabled

        if self._proposition_memory is None or not thought_loose_enabled():
            return ()
        return tuple(line for _, line in await self._proposition_memory.own_lines(event))

    async def _generate_canonical_reply(
        self, event: Event, utterance, *, remember: bool = True
    ) -> str:
        """One local evidence path; no fallback to act-specific semantic scripts.

        With the flag (4.40) an inner failure of the first pass (no observed social form, an
        unrealizable plan) is not the end: a second pass offers only a question about what was
        not understood. The trace keeps one decision per event: the steps of a first pass that
        is repeated are not written.
        """
        from debilgi.config import thinking_enabled, thought_content_enabled

        thinking = thinking_enabled()
        if not thought_content_enabled() and not thinking:
            return await self._canonical_pass(event, utterance, remember=remember)
        if thinking and thought_content_enabled():
            view = await self._reconsider_view(event, utterance, remember=remember)
            if view:
                return view
        held = self._held_steps[event.event_id] = []
        try:
            result = await self._canonical_pass(
                event, utterance, remember=remember,
                may_repair=thought_content_enabled(), may_think=thinking)
        except BaseException:
            self._held_steps.pop(event.event_id, None)
            await self._flush_steps(held)
            raise
        self._held_steps.pop(event.event_id, None)
        if isinstance(result, _InnerFailure) and thinking:
            result = await self._think(event, utterance, result, remember=remember)
            if isinstance(result, str):
                return result
        if isinstance(result, _InnerFailure):
            if not thought_content_enabled():
                # Thinking found nothing either: the first pass is run again to be written.
                return await self._canonical_pass(event, utterance, remember=remember)
            return await self._canonical_pass(event, utterance, remember=remember,
                                              repair=result.reason)
        await self._flush_steps(held)
        return result

    async def _think(self, event: Event, utterance, failure: _InnerFailure, *,
                     remember: bool = True):
        """Thinking (flag): inner moves over meanings before the agent falls silent.

        At most three thoughts, each through the same evidence path as the first pass:
        «переформулировать» restores what an elliptic counter-question left out, from words
        already said, and reads the turn again; «обобщить» lets a rule learned on another turn
        kind answer, through the existing bridge at lower confidence, if it shares content with
        the turn; «самопроверка» reads every draft a thought found back and drops an echo or a
        question returned for a question. Moves never add facts. The chain, with what each move
        found, is written to the trace. Returns the reply or the original failure.
        """
        from debilgi.config import thought_language_enabled
        from debilgi.language.dialogue_learning import (
            draft_issues,
            restate_on_records,
            restate_reciprocal,
            thought_issues,
        )

        # (Я3, flag) the moves read and check thoughts, not strings
        on_records = thought_language_enabled()
        restate = restate_on_records if on_records else restate_reciprocal
        check = thought_issues if on_records else draft_issues
        context = utterance.context
        said = getattr(context, "turn_prompt", "") or context.prompt
        chain: list[dict] = [{"move": "first_pass", "outcome": failure.reason}]
        reading = utterance
        restated = restate(said, tuple(context.consultation_messages))
        moves = []
        if restated and restated.casefold() != said.casefold():
            reading = replace(utterance, context=replace(
                context, prompt=restated, turn_prompt=restated,
                focus_reason="thinking_restatement"))
            moves.append(("restate", reading, False))
        from debilgi.config import thinking_generalize_enabled

        if thinking_generalize_enabled():
            moves.append(("generalize", reading, True))
        for move, attempt_reading, generalize in moves:
            held = self._held_steps[event.event_id] = []
            try:
                attempt = await self._canonical_pass(event, attempt_reading, remember=remember,
                                                     may_think=True, generalize=generalize)
            except BaseException:
                self._held_steps.pop(event.event_id, None)
                await self._flush_steps(held)
                raise
            self._held_steps.pop(event.event_id, None)
            link: dict[str, object] = {"move": move}
            if move == "restate":
                link.update({"from": said, "to": restated,
                             "on": "records" if on_records else "words"})
            chain.append(link)
            if not (isinstance(attempt, str) and attempt):
                link["outcome"] = (attempt.reason if isinstance(attempt, _InnerFailure)
                                   else "nothing")
                continue
            issues = check(attempt, attempt_reading.context.prompt)
            chain.append({"move": "self_check", "draft": attempt,
                          "outcome": "rejected" if issues else "accepted",
                          "issues": list(issues)})
            link["outcome"] = "draft"
            if issues:
                continue
            await self._trace_step(
                event.event_id, stage="reasoning", component="thinking",
                status="resolved", summary="inner moves over meanings before answering",
                details={"chain": chain})
            await self._flush_steps(held)
            return attempt
        await self._trace_step(
            event.event_id, stage="reasoning", component="thinking", status="unresolved",
            summary="inner moves over meanings before answering", details={"chain": chain})
        return failure

    async def _reconsider_view(self, event: Event, utterance, *, remember: bool = True) -> str:
        """Thinking (flag), move «предположить»: the agent said it does not know its own view of
        X; the person's next words say what X is. Read the open question again with those words
        as a ground: the agent's own experience of them may give a view of X («думаю, …»), told
        and kept as a view, never as a fact. No ground, no view: "" and the turn goes on as
        usual. The chain is written to the trace only when the move was tried."""
        if self._semantic_assimilation is None or self._meaning_intents is None:
            return ""
        from debilgi.language.dialogue_learning import exchange_analysis

        learning = self._semantic_assimilation.dialogue_learning
        context = utterance.context
        said = getattr(context, "turn_prompt", "") or context.prompt
        structure = exchange_analysis(said)[0]
        if "?" in said or any(c.clause_kind == "question" for c in structure.clauses):
            return ""  # a question of the person's own is answered as such
        open_view = await learning.open_own_view(event, await learning.prior_response_for(event))
        if open_view is None:
            return ""
        question, topic = open_view
        from debilgi.language.morphology import DEFAULT_MORPHOLOGY

        described = tuple(dict.fromkeys(
            t.lemma for t in structure.tokens
            if t.part_of_speech in {"noun", "adjective", "verb"} and t.lemma not in {"быть", topic}
            and t.semantic_role not in {"pragmatic_marker", "time", "duration"}
            # «этот», «такой» point at X; they say nothing of what it is
            and not any("Apro" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word(t.surface))))
        refers = any(t.lemma == topic or any(
            {"Anph", "Apro"} & r.grammemes or {"NPRO", "3per"} <= r.grammemes
            for r in DEFAULT_MORPHOLOGY.parse_word(t.surface)) for t in structure.tokens)
        if not described or not refers:
            return ""  # the words must be about X: name it or point back at it («это …»)
        reading = replace(utterance, context=replace(
            context, prompt=question, turn_prompt=question, focus_reason="thinking_reconsider",
            thinking_topics=described))
        held = self._held_steps[event.event_id] = []
        try:
            attempt = await self._canonical_pass(event, reading, remember=remember)
        except BaseException:
            self._held_steps.pop(event.event_id, None)
            await self._flush_steps(held)
            raise
        self._held_steps.pop(event.event_id, None)
        # Only a view counts: the limit, said again, would be no thought at all.
        viewed = any(step["component"] == "response_arbitrator" and step["status"] == "selected"
                     and ((step.get("details") or {}).get("diagnostic") or {}).get("operation")
                     == "opinion" for step in held)
        found = attempt if viewed and isinstance(attempt, str) and attempt else ""
        chain = [{"move": "reconsider", "question": question, "topic": topic,
                  "described": list(described), "outcome": "view" if found else "no_ground"}]
        await self._trace_step(
            event.event_id, stage="reasoning", component="thinking",
            status="resolved" if found else "unresolved",
            summary="inner moves over meanings before answering", details={"chain": chain})
        if found:
            await self._flush_steps(held)
        return found

    async def _repair_possible(self, event, context, failure, irritation, boredom, allowed) -> bool:
        learning = self._semantic_assimilation.dialogue_learning
        return bool(await learning.repair_plans(
            event, context, failure, allowed=allowed, irritation=irritation, boredom=boredom))

    async def _flush_steps(self, held: list) -> None:
        for step in held:
            await self._trace_step(**step)

    async def _by_own_record(self, event, context, planning):
        """(``DEBILGI_THOUGHT_RECORD``) each statement of the agent's said as its record with that
        verb bears it out: carefully where people put it right more often than not, plainly
        where its guesses held more often than not (``fillers.with_record``)."""
        from debilgi.config import thought_record_enabled
        from debilgi.language.own_word import as_sure, way_of

        if self._semantic_assimilation is None:
            return planning
        record = await self._semantic_assimilation.dialogue_learning.own_record(event) if (
            thought_record_enabled()) else {}
        ways = getattr(context, "reasoning_record", ()) if own_word_enabled() else ()
        if not record and not ways:
            return planning
        from debilgi.language.fillers import with_record

        hedge = next((word for word, _ in getattr(context, "hedges", ()) or ()), None)
        proposals = []
        for proposal in planning.proposals:
            if own_word_enabled() and proposal.operation == "explain_delivered_basis":
                proposals.append(proposal)  # («Я уверен.»: how sure it is was just weighed)
                continue
            way = way_of(proposal.plan.claim.evidence, (p.kind for p in proposal.premises)) if (
                own_word_enabled()) else None
            # (own word) an answer goes by how often the way it was found was right
            claim = with_record(proposal.plan.claim, record, hedge) if way is None else as_sure(
                proposal.plan.claim, way, ways, hedge)
            proposals.append(proposal if claim is proposal.plan.claim else replace(
                proposal, plan=replace(proposal.plan, claim=claim)))
        return replace(planning, proposals=tuple(proposals))

    async def _with_opener(self, event, prompt: str, decision, proposals=(), context=None):
        """(``DEBILGI_THOUGHT_FILLERS``) the said line opened as people open theirs
        (``language/fillers.py``): with a feeling word («ого») when the agent itself feels it
        (a turn against a habit it expected: as likely as the turn was unexpected), otherwise,
        in a composed answer, with the talk word people open such lines with, as often as they
        do."""
        from debilgi.config import thought_fillers_enabled

        winner = decision.winner
        if (not thought_fillers_enabled() or winner is None
                or self._semantic_assimilation is None):
            return decision
        from debilgi.language.fillers import with_feeling, with_opener

        key = winner.metadata.get("intention_plan_key")
        plan = next((p for p in proposals if p.plan.key == key), None) if key else None
        bits = max((float(e.split(":", 2)[2]) for e in (plan.plan.claim.evidence if plan else ())
                    if e.startswith("habit:bits:")), default=0.0)
        feeling = ("surprise", bits) if bits else self._own_feeling(context, prompt)
        if feeling is None and winner.source != "semantic_reasoning":
            return decision
        learned = await self._semantic_assimilation.dialogue_learning.line_openers(event)
        kind = ("question" if winner.text.rstrip().endswith("?") else
                "answer" if (prompt or "").rstrip().endswith("?") else "statement")
        text = winner.text
        if feeling is not None:
            text = with_feeling(text, *feeling, learned, event.event_id)
        if text == winner.text and winner.source == "semantic_reasoning":
            text = with_opener(text, kind, learned, event.event_id)
        if text == winner.text:
            return decision
        return replace(decision, winner=replace(
            winner, text=text, metadata={**winner.metadata, "line_opened": True,
                                         "line_kind": kind, "own_feeling": feeling}))

    @staticmethod
    def _own_feeling(context, prompt: str):
        """(``DEBILGI_THOUGHT_FILLERS``) what the agent feels at this answer to its own last
        turn: put right, a guess that held, a guess that did not (``fillers.own_feeling``)."""
        from debilgi.language.dialogue_obligations import thought_from_data
        from debilgi.language.fillers import own_feeling

        plan = (getattr(context, "prior_bot_turn", None) or {}).get("plan") or {}
        if not plan.get("claim"):
            return None
        try:
            said = thought_from_data(plan["claim"])
        except (KeyError, TypeError, ValueError):
            return None
        structure = getattr(context, "structure", None)
        return own_feeling(said, prompt or "",
                           corrected=bool(structure is not None and structure.corrections))

    async def _own_pull_of_text(self, event: Event):
        """(``DEBILGI_THOUGHT_PREFERENCES``) How much a take draws the agent by the things it
        names: its liking and interest for each, as strong as it is curious. Two takes about
        different things («а кошка какая?», «а собака какая?») differ by it. Off: nothing."""
        from debilgi.config import thought_preferences_enabled

        if not thought_preferences_enabled() or self._meaning_intents is None:
            return lambda text: 0.0
        from debilgi.language.content import content_lemmas
        from debilgi.personality.genome import DEBILGI_GENOME

        drawn = await self._meaning_intents._own_pull(event)
        curiosity = DEBILGI_GENOME.traits()["curiosity"]
        return lambda text: curiosity * sum(drawn(t) for t in set(content_lemmas(text)))

    async def _heard_as_asked(self, event: Event, context, *, current_prefix=None):
        """(``DEBILGI_THOUGHT_ASKING``) «Укажи столицу Кубы.» is heard as «какая столица Кубы?»."""
        from debilgi.language import asking, taught

        lines = [text for _, text in await self._proposition_memory.own_lines(
            event, current_prefix=current_prefix,
            about=str(event.payload.get("content") or ""))]
        asked = asking.heard(re.sub(r"<[@#:a][^>]*>|https?://\S+", " ", render_message_content(
            current_prefix.question if current_prefix is not None else
            str(event.payload.get("content") or ""), event.payload)).strip(),
            (*(taught.lines() if taught.enabled() else ()), *lines))
        if asked is None:
            return context
        context = replace(context, asked=asked)
        if asked.question is None or asked.question == context.prompt:
            return context
        text = " ".join(part for part in (asked.before, asked.question) if part)
        return replace(context, prompt=text, turn_prompt=text, input_meaning=None,
                       dialogue_state=None, focus_reason="embedded_question")

    async def _with_native_records(
        self, event: Event, context: ReplyContext, *, partner_hypotheses=(), reconcile=True
    ) -> ReplyContext:
        """One evidence-reading path for day and replay; the latter performs no reconciliation."""
        from debilgi.config import thought_asking_enabled, thought_intent_enabled
        from debilgi.language.turn_scope import preceding_span

        rejected = []
        original_context = context
        prefix = preceding_span(event, rejected=rejected)
        if prefix is not None:
            question_view = prefix.text_view(event, question=True)
            question = self._clean_content(question_view)
            presented = self._clean_content(event)
            # The *actual focused prompt*, not just the outer presentation,
            # must refer to this source. Never replace a recovered task.
            shaped = {question.casefold(), presented.casefold()}
            if context.prompt.casefold() not in shaped:
                rejected.append("focused_request_is_not_current_span")
                prefix = None
            elif context.focus_reason in {"own_delivered_turn_repair",
                    "repair_previous_answer_request", "active_repair_task"}:
                rejected.append("repair_scope")
                prefix = None
            else:
                context = replace(context, prompt=question, turn_prompt=question,
                                  input_meaning=question_view.meaning,
                                  turn_form=question_view.turn_form,
                                  dialogue_state=None,
                                  focus_reason="current_question_span")

        async def interpret_request(current, span):
            if thought_asking_enabled() and self._proposition_memory is not None:
                current = await self._heard_as_asked(event, current, current_prefix=span)
            if thought_intent_enabled() and current.asked is None:
                from debilgi.language.semantic_graph import embedded_question

                inner = embedded_question(current.prompt)
                if inner is not None:
                    current = replace(current, prompt=inner, turn_prompt=inner, input_meaning=None,
                                      focus_reason="embedded_question")
            return current

        context = await interpret_request(context, prefix)
        if prefix is not None and context.prompt.casefold() != question.casefold():
            # A learned or embedded request may be something else. It may
            # still use the ordinary reader, but cannot carry this receipt.
            rejected.append("interpreted_request_differs_from_actual_span")
            prefix = None
            context = await interpret_request(original_context, None)
        prefix_read = {"current_prefix": prefix} if prefix is not None else {}
        if rejected and reconcile:
            await self._trace_step(
                event.event_id, stage="input", component="current_question_span",
                status="rejected", summary="preceding source span not admitted",
                details={"source_event": event.event_id, "reasons": rejected})
        if self._proposition_memory is not None:
            query = (
                context.dialogue_state.retrieval_query if context.dialogue_state else context.prompt
            )
            from debilgi.config import event_hole_enabled
            hole_claims = [] if event_hole_enabled() and "?" in context.prompt else None
            read_only = {} if reconcile else {"reconcile": False}
            gathered = await asyncio.gather(
                self._proposition_memory.retrieve_claims(
                    event, context.prompt, hypotheses=partner_hypotheses, **read_only, **prefix_read
                ),
                self._proposition_memory.relevant_utterances(event, query, **prefix_read),
                self._proposition_memory.learned_word_relations(event),
                self._proposition_memory.relevant_dialogue_reports(event, query, **read_only),
                self._proposition_memory.learned_meanings(
                    event, claim_receipts=hole_claims, **read_only, **prefix_read),
                self._proposition_memory.relevant_reports(
                    event, query, current_only=True, **read_only, **prefix_read),
            )
            claims, corpus, relations, dialogue_reports, meanings, reports = gathered
            context = replace(
                context,
                proposition_reports=reports,
                claim_result=claims,
                corpus_utterances=corpus,
                word_relations=relations,
                dialogue_reports=dialogue_reports,
                meaning_records=meanings,
                event_hole_claims=tuple(hole_claims or ()),
            )
            from debilgi.config import thought_answer_enabled

            if thought_answer_enabled():
                from debilgi.cognition import word_weight
                from debilgi.language import distributional

                # (answer on records) the rules of this server and its words for not sure
                context = replace(
                    context,
                    learned_rules=await self._proposition_memory.server_rules(event),
                    hedges=await self._proposition_memory.server_hedges(event),
                    written_prompt=(
                        (context.asked and context.asked.question
                         or context.focus_reason == "embedded_question") and context.prompt
                        ) or _WHITESPACE_RE.sub(" ", render_message_content(
                            prefix.question if prefix is not None else
                            str(event.payload.get("content") or ""), event.payload)).strip(),
                    word_vectors=distributional.for_guild(event.guild_id),
                    word_weights=word_weight.for_guild(event.guild_id),
                )
                from debilgi.config import (
                    thought_board_enabled,
                    thought_dispute_enabled,
                    thought_frames_enabled,
                    thought_numbers_enabled,
                    thought_parts_enabled,
                    thought_revision_enabled,
                )
                from debilgi.language.left_out import WHO_BEFORE

                if thought_numbers_enabled() and "?" in context.written_prompt:
                    context = replace(context, own_lines=await self._proposition_memory.own_lines(
                        event, about=context.written_prompt, **prefix_read))
                    if thought_board_enabled():
                        context = replace(context, told_long_ago=(
                            await self._proposition_memory.told_long_ago(
                                event, context.written_prompt)))
                    if own_word_enabled():
                        from debilgi.language.semantic_graph import NAMES_HERE, names_told

                        NAMES_HERE.set(names_told(meanings, context.own_lines))
                        from debilgi.language import nuances

                        nuances.NEAR.set(context.word_vectors)
                elif thought_frames_enabled() and (
                        (context.prior_bot_turn or {}).get("response_text") or "").endswith("?"):
                    # Only the same person's evidence can complete a clarification.
                    context = replace(
                        context, own_lines=await self._proposition_memory.own_lines(event))
                if thought_parts_enabled() and WHO_BEFORE.search(context.written_prompt):
                    context = replace(context, lines_before=(
                        await self._proposition_memory.lines_before(event)))
                if thought_dispute_enabled() or thought_revision_enabled():
                    # (dispute) where people here keep one thing: another thing there, even
                    # without «нет», says otherwise
                    context = replace(context, single_places=(
                        await self._proposition_memory.server_places(event)))
            from debilgi.config import thought_surprise_enabled

            if thought_surprise_enabled() and self._semantic_assimilation is not None:
                # (surprise) how the agent's own guesses with this person came out
                context = replace(context, reasoning_record=(
                    await self._semantic_assimilation.dialogue_learning.reasoning_record(event)))
            from debilgi.language.generative_planner import as_it_stands

            context = as_it_stands(context)
            if prefix is not None and reconcile:
                await self._trace_step(
                    event.event_id, stage="input", component="current_question_span",
                    status="observed", summary="same-event statement span precedes question",
                    details={"source_event": event.event_id, "receipt": prefix.receipt,
                             "admitted_current_claims": [c.meaning_id for c in meanings
                                if c.source_event_id == event.event_id]},
                )
        return context

    async def _canonical_pass(
        self, event: Event, utterance, *, remember: bool = True, repair: str | None = None,
        may_repair: bool = False, may_think: bool = False, generalize: bool = False,
    ) -> str:
        """One pass of the evidence path (see ``_generate_canonical_reply``)."""
        started = perf_counter()
        context = utterance.context
        if self._semantic_assimilation is not None:
            context = replace(
                context,
                turn_form=await self._semantic_assimilation.dialogue_learning.turn_form_for(event),
            )
            context = replace(
                context,
                prior_bot_turn=await (
                    self._semantic_assimilation.dialogue_learning.prior_response_for(event)
                ),
            )
            from debilgi.config import thought_preferences_enabled

            if thought_preferences_enabled():
                # (preferences) what the agent took over what else it could have taken, and the
                # verbs people here use for what they like
                tastes, verbs = await (
                    self._semantic_assimilation.dialogue_learning.own_tastes(event))
                context = replace(context, own_tastes=tastes, liking_verbs=verbs)
        elif context.turn_form is None:
            context = replace(context, turn_form=event.turn_form)
        await self._trace_step(
            event.event_id,
            stage="input",
            component="turn_form",
            status="observed",
            summary="turn shape and address precede lexical evidence retrieval",
            details={"form": context.turn_form},
        )
        context = resolve_evidence_context(context)
        if (
            context.turn_form
            and context.turn_form.kind == "repair"
            and context.prior_bot_turn
            and (
                context.focus_reason
                not in {"answer_control_keeps_request", "open_request_continuation"}
            )
        ):
            context = replace(
                context,
                prompt=self._clean_content(event),
                input_meaning=event.meaning,
                response_options=(),
                focus_reason="own_delivered_turn_repair",
            )
        context = replace(
            context,
            source_event_id=event.event_id,
            meaning_goals=await self._meaning_intents.learned_goals(event)
            if self._meaning_intents is not None
            else (),
        )
        partner_hypotheses = ()
        partner_repair_allowed = True
        partner_rejected_relations = frozenset()
        if self._semantic_assimilation is not None:
            partner = self._semantic_assimilation.dialogue_learning.interlocutor
            partner_hypotheses = await partner.infer(event, context.prompt)
            partner_repair_allowed = await partner.clarification_allowed(event)
            partner_rejected_relations = await partner.rejected_relations(event)
        context = await self._with_native_records(
            event, context, partner_hypotheses=partner_hypotheses)
        utterance = replace(utterance, context=context)
        analyses = await self._word_analyses(event, context.prompt)
        planning = plan_from_evidence(
            context, analyses, explore_meanings=self._meaning_intents is not None
        )
        if self._semantic_assimilation is not None:
            # «Почему?» after the agent's own play: own up to it or go on with the game.
            play_followup = await (
                self._semantic_assimilation.dialogue_learning.fantasy_followup_plans(
                    event, context
                )
            )
            variable = None if play_followup else await (
                self._semantic_assimilation.dialogue_learning.variable_plan(event, context)
            )
            reported_check = None if variable is not None or play_followup else await (
                self._semantic_assimilation.dialogue_learning.verify_reported_position(
                    event, context
                )
            )
            if any(_in_signs(p.plan) for p in planning.proposals):
                pass  # («Какая сила?» asked again: it was worked out anew, with what is told since)
            elif context.focus_reason == "thinking_reconsider":
                # Thinking: the open question about its own view, read again with what the
                # person has said of the thing. Only a view of its own is said here; with no
                # ground the move finds nothing (the limit was already said).
                planning = replace(planning, proposals=(
                    await self._opinion_plans(event, context, planning) or planning.proposals))
            elif play_followup:
                planning = replace(planning, proposals=play_followup)
            elif variable is not None:
                planning = replace(planning, proposals=(variable,))
            elif reported_check is not None:
                planning = replace(planning, proposals=(reported_check,))
            elif held_position := await (
                self._semantic_assimilation.dialogue_learning.own_position_plans(
                    event, context, planning
                )
            ):
                planning = replace(planning, proposals=held_position)
            elif own_word_enabled() and any(
                    p.operation == "infer_on_records" for p in planning.proposals):
                pass  # what was told answers it, and may have been told otherwise since
            elif (opined := await self._opinion_plans(event, context, planning)):
                # A view of its own (4.45) next to the honest limit, which stays if it loses —
                # but not once the stance is held: it has said what it thinks, "I do not know"
                # would be untrue.
                held_view = any(json.loads(dict(p.plan.hypothesis).get("basis") or "{}").get("held")
                                for p in opined)
                planning = replace(planning, proposals=opined if held_view
                                   else (*opined, *planning.proposals))
            elif supposed := await (
                self._semantic_assimilation.dialogue_learning.supposition_plans(
                    event, context, planning
                )
            ):
                planning = replace(planning, proposals=supposed)
            elif made_up := await (
                self._semantic_assimilation.dialogue_learning.fantasy_plans(
                    event, context, planning
                )
            ):
                # The game competes with the honest limit, which stays if it loses.
                planning = replace(planning, proposals=(*made_up, *planning.proposals))
            elif (
                context.turn_form and context.turn_form.kind == "repair" and context.prior_bot_turn
            ):
                from debilgi.language.dialogue_learning import own_turn_plan

                delivered_plan = own_turn_plan(context, None)
                if delivered_plan is not None:
                    planning = replace(planning, proposals=(delivered_plan,))
        planning = await self._by_own_record(event, context, planning)
        if self._semantic_assimilation is not None:
            await self._trace_step(
                event.event_id,
                stage="intent",
                component="interlocutor_model",
                status="inferred" if partner_hypotheses else "unresolved",
                summary="partner goals inferred from observed response graphs before realization",
                details={
                    "hypotheses": hypothesis_data(partner_hypotheses),
                    "graph_query": context.claim_result.query if context.claim_result else None,
                    "max_inference_depth": 1,
                    "max_examples": 2048,
                    "max_neighbours": 32,
                },
            )
        observed_forms, recent_reactions, recent_surfaces = ((), (), ())
        accepting_report = False
        # Irritation R (4.34, flag only): what this person did to the agent, by journal and clock.
        irritation = (await self._meaning_intents.irritation(event, context.prompt)
                      if self._meaning_intents is not None
                      and context.turn_form is not None and context.turn_form.addressed
                      else None)
        hostile = bool(irritation is not None and irritation.hostile)
        if self._semantic_assimilation is not None:
            learning = self._semantic_assimilation.dialogue_learning
            from debilgi.language.morphology import DEFAULT_MORPHOLOGY

            accepting_report = bool(
                context.dialogue_situation
                and any(
                    t.objective.response_options
                    and set(content_lemmas(context.prompt))
                    & {DEFAULT_MORPHOLOGY.lemma(o) for o in t.objective.response_options}
                    for t in context.dialogue_situation.open_tasks
                )
                and (
                    not any(
                        c.clause_kind in {"question", "command"} for c in context.structure.clauses
                    )
                )
            )
            from debilgi.language.canonical_claims import self_query

            # A scoped self Unknown commits to the existing epistemic reader
            # before reaction forms are considered. Avoid hydrating the whole
            # reaction projection when that branch cannot consume it.
            scoped_unknown = (
                context.claim_result is not None
                and context.claim_result.status == "Unknown"
                and self_query(context.claim_result.query)
                and decide_response_mode(context, planning, partner_hypotheses).act
                == "express_limit"
            )
            from debilgi.config import late_inhibition_enabled

            recent_reactions = await learning.recent_reactions(event)
            if not scoped_unknown:
                observed_forms = await learning.forms_for(
                    event, context.prompt, accepting_report=accepting_report,
                    hostile=hostile,
                    question_admissible=(not (recent_reactions and recent_reactions[0][2])
                                         if late_inhibition_enabled() else None),
                    generalize=generalize,
                )
            recent_surfaces = await learning.recent_reactions(
                event, minutes=60, include_repairs=True)
        hypothesis_allowed = (
            await learning.hypothesis_allowed(event)
            if self._semantic_assimilation is not None
            else False
        )
        from debilgi.language.dialogue_learning import reactive_act

        # Boredom (4.33, flag only): a function of the agent's own delivered turns and the clock.
        boredom = (await self._meaning_intents.boredom_ledger(event)
                   if self._meaning_intents is not None else None)
        hypothesis_allowed = hypothesis_allowed or (
            context.turn_form is not None
            and context.turn_form.addressed
            and (accepting_report or reactive_act(context.prompt) == "acknowledgment")
        )
        if boredom is not None and any(
                p.operation == "ask_unbound_variable" for p in planning.proposals) and not (
                partner_repair_allowed and await learning.repair_rate_ok(event, boredom)):
            # The question about the unbound variable is a repair too (4.40): it obeys the same
            # budget (not twice in a row) and the same rate (not above people's own).
            planning = replace(planning, proposals=tuple(
                p for p in planning.proposals if p.operation != "ask_unbound_variable"))
        # Curiosity (4.38, flag only): a question about the unknown topic competes with the limit.
        curious = (
            await self._semantic_assimilation.dialogue_learning.curiosity_plans(
                event, context, planning, irritation=irritation, boredom=boredom)
            if self._semantic_assimilation is not None and boredom is not None else ()
        )
        mode_decision = decide_response_mode(
            context,
            planning,
            partner_hypotheses,
            clarification_allowed=partner_repair_allowed,
            observed_reaction=any(
                f.component == "core"
                and (
                    f.clause_kind != "question"
                    or not recent_reactions
                    or (not recent_reactions[0][2])
                )
                for f in observed_forms
            ),
            hook_allowed=not recent_reactions or not recent_reactions[0][2],
            observed_forms=observed_forms,
            hypothesis_allowed=hypothesis_allowed,
        )
        # Past its patience (the genome's 1 - patience = R's own gain) the agent stops giving
        # social reactions to this person; a turn with something to answer is never ignored.
        spent_patience = irritation is not None and irritation.value > irritation.sensitivity
        if (hostile or spent_patience) and (
            hostile and not (
                mode_decision.mode == "free_form" and mode_decision.target_meaning == "retort")
            or mode_decision.mode == "free_form" and mode_decision.target_meaning != "retort"
        ):
            # An attack is answered only by a form people on this server used against an attack;
            # otherwise ignoring it is the agent's own choice, and R is its reason.
            mode_decision = replace(
                mode_decision, mode="silence_or_unknown", act="withhold",
                reason="irritation_ignored", confidence_level="silence", target_meaning=None,
                rule_id=None, allow_hook_question=False, known_slots=(), hypothesis=(),
                compatible_supports=(),
            )
        if repair is not None and self._semantic_assimilation is not None:
            repairs = await learning.repair_plans(
                event, context, repair, allowed=partner_repair_allowed,
                irritation=irritation, boredom=boredom)
            if repairs:
                mode_decision = replace(
                    mode_decision, mode="answer", act="clarify_variable",
                    reason="repair_of_failure", confidence_level="answer", target_meaning=None,
                    rule_id=None, allow_hook_question=False, known_slots=(), hypothesis=(),
                    compatible_supports=())
                planning = replace(planning, proposals=repairs)
                curious = ()
        if repair is None and self._semantic_assimilation is not None:
            received = await learning.reception_plans(event, context, irritation=irritation)
            if received:
                # The reply to the agent's own question is received (4.44), not a new topic.
                mode_decision = replace(
                    mode_decision, mode="answer", act="acknowledge_report",
                    reason="report_received", confidence_level="answer", target_meaning=None,
                    rule_id=None, allow_hook_question=False, known_slots=(), hypothesis=(),
                    compatible_supports=())
                planning = replace(planning, proposals=received)
                curious = ()
        if not mode_decision.input_features:
            from debilgi.language.dialogue_learning import turn_features

            mode_decision = replace(
                mode_decision, input_features=tuple(sorted(turn_features(context.prompt)))
            )
        requested_options = context.response_options
        context = replace(
            context,
            response_decision=mode_decision,
            response_options=() if mode_decision.mode == "free_form" else context.response_options,
        )
        utterance = replace(utterance, context=context)
        proposals = tuple(
            p
            for p in planning.proposals
            if p.plan.claim.clause_kind != "question"
            or p.operation in {"ask_unbound_variable", "repair"}
        )
        if mode_decision.mode in {"free_form", "clarification"}:
            act_plan = response_act_plan(context, mode_decision, observed_forms)
            proposals = (act_plan,) if act_plan is not None else ()
        elif mode_decision.mode == "silence_or_unknown":
            limit = knowledge_limit_plan(context) if mode_decision.act == "express_limit" else None
            if limit is not None and self._semantic_assimilation is not None:
                limit = await learning.remember_position(event, context, limit)  # (4.44)
            proposals = (limit,) if limit else ()
            # (Я6, flag only) after a statement the agent has nothing to say to, its rare «что
            # такое X?» about the one word it cannot place is offered even with no limit
            from debilgi.config import thought_language_enabled
            from debilgi.language.dialogue_learning import _STATEMENT_FORMS

            asks_on_statement = thought_language_enabled() and getattr(
                context.turn_form, "kind", None) in _STATEMENT_FORMS
            if curious and (limit or asks_on_statement):
                proposals = (*proposals, *curious)
        composer = ResponseComposer(context.structure)
        if self._semantic_assimilation is not None:
            # (islands, flag only) how people here use each verb
            composer.word_islands = await (
                self._semantic_assimilation.dialogue_learning.word_islands(event))
            if composer.word_islands is not None and self._meaning_intents is not None:
                composer.guess_experience = await self._meaning_intents.guess_experience(event)
        source_answers = (
            await learning.source_answers(event)
            if mode_decision.mode == "free_form" and observed_forms
            else frozenset()
        )
        checked_surfaces, plan_decisions = ({}, {})
        deliberation_started = perf_counter()
        roles, asked = (), None
        if self._semantic_assimilation is not None:
            asked = await self._semantic_assimilation.dialogue_learning.asked_words(event)
            if asked is not None:
                from debilgi.language.dialogue_learning import role_answers

                roles = role_answers(context.structure, asked)
        questions = (
            response_self_questions(context, observed_forms, proposals, roles)
            if self._response_deliberation_enabled
            else ()
        )
        inquiry = ()
        if roles:
            from debilgi.language.generative_planner import inquiry_plans, self_inquiry

            # (roles) the higher levels, combined by what each answer finds; a thought kept with
            # the turn, apart from the questions that pace the reply. What it found the agent may
            # say: the cause it holds, checked with the person, or the question only they answer
            inquiry = self_inquiry(context, roles)
        examined = []
        if mode_decision.mode == "free_form":
            plans = []
            extra_started = None
            for option in compatible_response_decisions(
                mode_decision,
                observed_forms,
                hypothesis_allowed=hypothesis_allowed,
                limit=4 if self._response_deliberation_enabled else 1,
            ):
                if examined and extra_started is None:
                    extra_started = perf_counter()
                if extra_started is not None and perf_counter() - extra_started >= 1.0:
                    break
                forms = tuple(
                    f
                    for f in observed_forms
                    if f.component != "core"
                    or (
                        f.meaning == option.target_meaning
                        and f.hypothesis == option.hypothesis
                        and (f.confidence_level == option.confidence_level)
                    )
                )
                proposal = response_act_plan(context, option, forms)
                if proposal is None:
                    continue
                surfaces = composer.compose(
                    proposal.plan,
                    (*proposal.patterns, *context.dependency_patterns),
                    exchange_forms=forms,
                    source_answers=source_answers,
                    recent_texts=tuple((t for t, _, _ in recent_surfaces)),
                    variation_key="" if boredom is not None else event.event_id,
                    limit=12,
                )
                examined.append(
                    {
                        "plan_key": proposal.plan.key,
                        "meaning": option.target_meaning,
                        "activation": option.activation,
                        "passed": bool(surfaces),
                    }
                )
                if surfaces:
                    plans.append(proposal)
                    checked_surfaces[proposal.plan.key] = surfaces
                    plan_decisions[proposal.plan.key] = option
            proposals = tuple(plans)
            # (habits) a day that goes against a habit: the surprise stands beside the learned
            # reactions, and which is said is the policy's choice, as any curiosity is
            proposals = (*proposals, *(p for p in curious
                                       if any(e.startswith(("surprise:habit", "wonder:"))
                                              for e in p.plan.claim.evidence)))
            for recall in (p for p in planning.proposals if p.operation == "recall_own_word"):
                # (dispute) what the person said before stands beside the learned reactions to
                # their new word; which one is said is the policy's choice like any other
                surfaces = composer.compose(
                    recall.plan, (*recall.patterns, *context.dependency_patterns))
                examined.append({"plan_key": recall.plan.key, "meaning": "recall_own_word",
                                 "activation": recall.plan.claim.confidence,
                                 "passed": bool(surfaces)})
                if surfaces:
                    proposals = (*proposals, recall)
                    checked_surfaces[recall.plan.key] = surfaces
            if boredom is not None and proposals and self._meaning_intents is not None:
                # What this person pressed again after this operation (4.41) meets alternatives:
                # the honest limit about the very request, else a question about it (4.40).
                left_open = await self._meaning_intents.unclosed_by_operation(
                    event, planning.objective)
                # ... and what this person is predicted to meet with laughter, hostility or
                # rejection (4.42: the person's own tested reactions, never another person's)
                from debilgi.experience.meaning_intents import move_type

                unwelcome = await self._meaning_intents.unwelcome_by_operation(event)
                if any(p.operation in left_open
                       or move_type(p.operation, dict(p.plan.hypothesis).get("kind")) in unwelcome
                       for p in proposals):
                    extra = knowledge_limit_plan(context)
                    if extra is None and self._semantic_assimilation is not None:
                        extra = next(iter(await learning.repair_plans(
                            event, context, "demand_left_open", allowed=partner_repair_allowed,
                            irritation=irritation, boredom=boredom)), None)
                    if extra is not None and extra.plan.knowledge_limit is not None and not (
                            context.word_relations or context.dependency_patterns
                            or context.corpus_utterances):
                        extra = None  # (a limit with no observed wording would fail to be said)
                    if extra is not None and extra.plan.key not in {p.plan.key for p in proposals}:
                        surfaces = composer.compose(
                            extra.plan, (*extra.patterns, *context.dependency_patterns))
                        if surfaces:
                            proposals = (*proposals, extra)
                            checked_surfaces[extra.plan.key] = surfaces
        if inquiry and mode_decision.mode in {"free_form", "silence_or_unknown"}:
            # (roles) what the agent's own questions found stands beside the other replies
            for found in inquiry_plans(context, inquiry, asked):
                surfaces = composer.compose(
                    found.plan, (*found.patterns, *context.dependency_patterns))
                examined.append({"plan_key": found.plan.key, "meaning": found.operation,
                                 "activation": found.plan.claim.confidence,
                                 "passed": bool(surfaces)})
                if surfaces and found.plan.key not in {p.plan.key for p in proposals}:
                    proposals = (*proposals, found)
                    checked_surfaces[found.plan.key] = surfaces
        recent_reply_texts = tuple((t for t, _, _ in recent_surfaces))
        if not recent_reply_texts:
            recent_reply_texts = await self._recent_self_replies(event)
        sole_limit = [p for p in proposals if p.plan.knowledge_limit is not None]
        if len(sole_limit) == 1 and all(
            p.plan.knowledge_limit is not None
            or dict(p.plan.hypothesis).get("kind") == "fantasy"
            or p.operation in {"curiosity", "opinion"}
            for p in proposals
        ):
            from debilgi.language.dialogue_learning import response_repetition
            from debilgi.language.productive_nlg import unresolved_answer_thought

            proposal = sole_limit[0]
            surfaces = composer.compose(
                proposal.plan, (*proposal.patterns, *context.dependency_patterns)
            )

            from debilgi.language.communication import construction_repetition

            # The same words, or the same clause skeleton, as a recent reply: other forms of
            # not knowing compete (the compact limit; the limit with the person carried by
            # the verb, when people of this server are seen to say it so).
            playing = any(dict(p.plan.hypothesis).get("kind") == "fantasy" or p.operation
                          == "opinion" for p in proposals)
            if surfaces and (playing or any(
                response_repetition(s.text, recent_reply_texts) > 0
                or construction_repetition(s.text, recent_reply_texts) >= 0.25
                or boredom is not None and boredom.reading(text=s.text).surface > 0
                for s in surfaces
            )):
                limit = replace(proposal.plan.knowledge_limit, question=None)
                claim = replace(
                    unresolved_answer_thought(confidence=proposal.confidence),
                    evidence=proposal.plan.claim.evidence,
                )
                alternative = replace(
                    proposal, plan=replace(proposal.plan, claim=claim, knowledge_limit=limit)
                )
                if alternative.plan.key == proposal.plan.key:
                    claim = replace(
                        claim,
                        dependencies=tuple(d for d in claim.dependencies if d.role != "topic"),
                    )
                    alternative = replace(alternative, plan=replace(alternative.plan, claim=claim))
                forms = [alternative]
                if self._semantic_assimilation is not None and await (
                    self._semantic_assimilation.dialogue_learning.elided_limit_observed(event)
                ):
                    forms = [alternative, *(
                        elided_subject(item) for item in (proposal, alternative))]
                proposals = (*proposals, *forms)
            if boredom is not None:
                proposals = (*proposals, *self._tired_of_limit(boredom, proposal, context))
        deliberation = {
            "self_questions": questions,
            **({"self_inquiry": inquiry} if inquiry else {}),
            "candidates": examined,
            "candidate_count": len(examined) or len(proposals),
            "rejected_plans": sum(not p["passed"] for p in examined),
            "budget": {"max_plans": 4, "extra_seconds": 1.0, "primary_preserved": True},
            "elapsed_ms": (perf_counter() - deliberation_started) * 1000,
        }
        await self._trace_step(
            event.event_id,
            stage="intent",
            component="response_activation",
            status="selected",
            summary="response act committed before generation",
            details={
                "decision": mode_decision,
                "query": context.claim_result.query if context.claim_result is not None else None,
                "requested_response_options": requested_options,
                "internal_requests": planning.unresolved,
                **({"event_hole": planning.event_hole} if planning.event_hole is not None else {}),
                "max_inference_depth": 1,
                "activation_graph": {
                    "decay": 0.78,
                    "threshold": 0.025,
                    "memory_depth": 3,
                    "rule_depth": 2,
                    "total_depth": 5,
                },
            },
        )
        from debilgi.config import alternatives_enabled

        if alternatives_enabled():
            from debilgi.experience.meaning_intents import move_families

            await self._trace_step(
                event.event_id,
                stage="intent",
                component="move_families",
                status="read",
                summary="kinds of move the agent can choose between on this turn (Н2 diagnostic)",
                details=move_families(proposals, mode_decision.mode),
            )
        selection = None
        if self._meaning_intents is not None:
            proposals = tuple(
                proposal
                for proposal in proposals
                if not plan_issues(proposal.plan)
                and (
                    proposal.plan.status == "express_limit"
                    or _stands_by_itself(proposal.plan)
                    or not context.response_options
                    or supported_alternative(
                        context.prompt, context.response_options, proposal.plan.claim
                    )
                    is not None
                )
            )
            selection = await self._meaning_intents.choose(
                event,
                proposals,
                planning.objective,
                request_text=context.prompt,
                query_result=context.claim_result,
                response_decision=mode_decision,
                parent_intent_id=utterance.thought.intention_id or "direct-reply:" + event.event_id,
                state_features=tuple(
                    dict(
                        (
                            *utterance.thought.state_features,
                            *context.affect_features,
                            *((("irritation", irritation.value),)
                              if irritation is not None else ()),
                            *(
                                context.dialogue_situation.features
                                if context.dialogue_situation is not None
                                else ()
                            ),
                            # (habits) how sure the expectation the turn went against was
                            *_habit_surprise(proposals),
                        )
                    ).items()
                ),
            )
            admitted_keys = {a["plan_key"] for a in selection.alternatives} if selection else set()
            proposals = tuple(p for p in proposals if p.plan.key in admitted_keys)
            if curious and selection is not None and selection.proposal.operation != "curiosity":
                # The policy kept the limit: the inquiry did not win the drives, it is not offered.
                proposals = tuple(p for p in proposals if p.operation != "curiosity")
            if selection is not None and selection.proposal.operation != "opinion":
                # (4.45) the policy, with what this person is predicted to do to a view of its own
                # (H) and who they are for the agent (P), kept another move: no view is offered.
                proposals = tuple(p for p in proposals if p.operation != "opinion")
            if selection is not None:
                mode_decision = plan_decisions.get(selection.proposal.plan.key, mode_decision)
                is_question = selection.proposal.plan.claim.clause_kind == "question"
                utterance = replace(
                    utterance,
                    speech_act="clarifying_question" if is_question else "brief_statement",
                    thought=replace(
                        utterance.thought,
                        intention_id=selection.intention_id,
                        action_type=ActionType.ASK_QUESTION
                        if is_question
                        else ActionType.SHORT_REPLY,
                        objective=selection.expected_outcome or selection.proposal.operation,
                    ),
                )
            await self._trace_step(
                event.event_id,
                stage="intent",
                component="learned_meaning_policy",
                status="selected" if selection is not None else "unresolved",
                summary="a semantic intention was selected before wording from actual experience",
                details={
                    "selection": selection,
                    "learned_goals": context.meaning_goals,
                    "script_fallback_enabled": False,
                },
            )
        if irritation is not None:
            await self._trace_step(
                event.event_id,
                stage="intent",
                component="irritation",
                status="ignored" if mode_decision.reason == "irritation_ignored" else "read",
                summary="what this person did to the agent, decayed by the clock",
                details=irritation.as_dict(),
            )
        if boredom is not None:
            await self._trace_step(
                event.event_id,
                stage="intent",
                component="boredom",
                status="read",
                summary="repetition of the agent's own delivered turns, decayed by the clock",
                details={
                    "rows": len(boredom.rows),
                    "sensitivity": boredom.sensitivity,
                    "half_life_seconds": boredom.half_life,
                    "alternatives": [
                        {"plan_key": a["plan_key"], "operation": a["operation"],
                         "boredom": a.get("boredom")}
                        for a in (selection.alternatives if selection is not None else ())],
                },
            )
        input_structure = context.structure
        await self._trace_step(
            event.event_id,
            stage="reasoning",
            component="evidence_planner",
            status="derived" if planning.proposals else "unresolved",
            summary="local response meanings retain their actual source propositions",
            details={
                **_meant_shapes(planning),
                "planning": planning,
                "input_parse": {
                    "parser_version": input_structure.parser_version,
                    "supported": input_structure.supported,
                    "participants": input_structure.participants,
                    "unresolved_slots": input_structure.unresolved_slots,
                    "corrections": input_structure.corrections,
                    "clause_count": len(input_structure.clauses),
                    "ambiguities": input_structure.ambiguities,
                    "has_tokens": bool(input_structure.tokens),
                },
                "script_fallback_enabled": False,
                "turn_prompt": context.turn_prompt,
                "focused_request": context.prompt,
                "focus_reason": context.focus_reason,
                "response_options": context.response_options,
            },
        )
        from debilgi.language.own_word import way_of
        from debilgi.language.word_relations import observe_word_relations

        candidates = []
        _drawn_to = await self._own_pull_of_text(event)
        expression_confidences = []
        active_task = (
            context.dialogue_situation.active_task
            if context.dialogue_situation is not None
            else None
        )
        for proposal in proposals:
            proposal_decision = plan_decisions.get(proposal.plan.key, mode_decision)
            alternative = (
                next((a for a in selection.alternatives if a["plan_key"] == proposal.plan.key), {})
                if selection
                else {}
            )
            preference_index = (
                next(
                    (
                        i
                        for i, a in enumerate(selection.alternatives)
                        if a["plan_key"] == proposal.plan.key
                    ),
                    0,
                )
                if selection
                else 0
            )
            totals = selection.choice.get("totals", ()) if selection else ()
            preference = totals[preference_index] if preference_index < len(totals) else 0.0
            if proposal.plan.knowledge_limit and (
                not (
                    context.word_relations
                    or context.dependency_patterns
                    or context.corpus_utterances
                )
            ):
                continue
            answer_option = (
                supported_alternative(context.prompt, context.response_options, proposal.plan.claim)
                if context.response_options
                else None
            )
            if (
                context.response_options
                and answer_option is None
                and (proposal.plan.status != "express_limit")
                and not _stands_by_itself(proposal.plan)
            ):
                continue
            message = replace(proposal.plan, answer_shape="sentence", focus_role=None)
            is_fantasy = dict(proposal.plan.hypothesis).get("kind") == "fantasy"
            for surface in checked_surfaces.get(proposal.plan.key, ()) or composer.compose(
                message,
                (*proposal.patterns, *context.dependency_patterns),
                **{
                    "exchange_forms": observed_forms,
                    "source_answers": source_answers,
                    "recent_texts": tuple((t for t, _, _ in recent_surfaces)),
                    "variation_key": "" if boredom is not None else event.event_id,
                    "limit": 12,
                }
                if mode_decision.mode == "free_form"
                else {},
            ):
                expression_confidences.append(surface.confidence)
                text = (
                    answer_option[:1].upper() + answer_option[1:]
                    if answer_option and not _either_said_whole(context.response_options)
                    else surface.text
                )
                if unrequested_definition(text, context.prompt, context.reference_definitions):
                    continue
                if is_fantasy and await (
                    self._semantic_assimilation.dialogue_learning.is_human_utterance(event, text)
                ):
                    continue  # make-believe is composed, never a person's words repeated
                bored = (self._boredom_of(boredom, proposal, alternative, text)
                         if boredom is not None else None)
                candidates.append(
                    ResponseCandidate.create(
                        event_id=event.event_id,
                        source="learned_dialogue_structure"
                        if mode_decision.mode == "free_form"
                        else "semantic_reasoning",
                        renderer=f"response_composer:{proposal.operation}"
                        if mode_decision.mode == "free_form"
                        else f"evidence_planner:{proposal.operation}",
                        text=text,
                        speech_act=utterance.speech_act,
                        source_confidence=surface.confidence
                        if mode_decision.mode == "free_form"
                        else proposal.confidence,
                        key_points=planning.objective.topics,
                        metadata=task_candidate_metadata(
                            active_task,
                            text,
                            {
                                **composer.metadata_for(surface.text, plan_key=message.key),
                                "authored_reply_template": False,
                                "locally_composed": True,
                                "learned_response_act": mode_decision.act
                                if mode_decision.mode == "free_form"
                                else None,
                                "role_order": surface.role_order,
                                "meaning_origin": "derived",
                                "semantic_origin": "derived",
                                "semantic_scaffold": False,
                                "reasoning_evidence": tuple(
                                    p.evidence_id for p in proposal.premises
                                ),
                                "premises": proposal.premises,
                                "derivation": proposal.operation,
                                "claim_query_event_id": context.claim_result.query.exclude_event_id
                                if context.claim_result is not None
                                else None,
                                "hard_rejection": "corrected_lexical_exception"
                                if not message.knowledge_limit
                                # (own word) an answer on what was told goes by what was told
                                and not (own_word_enabled() and (
                                    way_of(message.claim.evidence, (
                                        p.kind for p in proposal.premises))
                                    or proposal.operation == "explain_delivered_basis"))
                                and any(
                                    (edge.governor, edge.dependent, edge.relation)
                                    in partner_rejected_relations
                                    for edge in observe_word_relations(text)
                                )
                                else None,
                                "answer_slot": proposal.answer_slot,
                                "response_decision": asdict(proposal_decision),
                                "deliberation": deliberation,
                                "response_mixture": proposal_decision.mixture,
                                "known_slots": proposal.plan.known_slots
                                or proposal_decision.known_slots,
                                "hypothesis": proposal_decision.hypothesis,
                                "ambiguous_slot": proposal_decision.ambiguous_slot,
                                "alternatives": proposal_decision.alternatives,
                                "expected_information_gain": (
                                    proposal_decision.expected_information_gain
                                ),
                                "genuine_clarification": mode_decision.mode == "clarification"
                                or proposal.operation in {"ask_unbound_variable", "repair"}
                                # (roles) the kindred cause is asked, with its real gain
                                or (thought_roles_enabled()
                                    and proposal.operation in {"guess_kin_cause",
                                                               "check_told_cause"}),
                                "response_move": proposal_decision.act,
                                "epistemic_query": proposal.plan.knowledge_limit,
                                "unresolved_requirement": "explain_reason"
                                if proposal.operation
                                in {"ask_unbound_variable", "bind_delivered_variable", "repair"}
                                # (``DEBILGI_THOUGHT_ROLES``) an honest limit leaves a required
                                # explanation unresolved, as the night's limit does: the chain of
                                # causes ends where memory has no further one
                                or (thought_roles_enabled()
                                    and proposal.plan.status == "express_limit"
                                    and response_requirement(context.prompt) == "explain_reason"
                                    and (_asks_of_the_person(proposal.plan, event)
                                         or _told_here(proposal.plan, context)
                                         or _whole_reason_asked(proposal.plan)))
                                else "review_prior_claim"
                                if proposal.operation == "verify_reported_position"
                                and not proposal.premises
                                else None,
                                # The review of a prior claim the agent actually made.
                                "reviewed_agent_claim": proposal.operation
                                == "verify_reported_position" and bool(proposal.premises),
                                "claim_source": "dialogue"
                                if proposal.operation == "verify_reported_position" else None,
                                # A marked supposition on the agent's own record: a
                                # hypothesis, never a fact of the agent or of a person.
                                "supposition_licensed": proposal.operation == "supposition"
                                and not is_fantasy,
                                # A view of its own (4.45): a stance of the agent, never a claim,
                                # a fact or a hypothesis of the world; its ground goes to basis.
                                "opinion_licensed": proposal.operation == "opinion",
                                "opinion": json.loads(dict(proposal.plan.hypothesis).get(
                                    "basis") or "null") if proposal.operation == "opinion"
                                else None,
                                # A question about the unknown topic: never a claim of anyone.
                                "curiosity_licensed": proposal.operation == "curiosity",
                                # (answer on records) the reader that made the answer reads the
                                # surface back as the very thought planned
                                "thought_read_back": (
                                    proposal.operation == "infer_on_records"
                                    or proposal.operation == "retrieve_proposition"
                                    and _fragments_enabled())
                                and _reads_back(text, message.claim),
                                "repair_licensed": proposal.operation == "repair",
                                "report_licensed": proposal.operation == "acknowledge_report",
                                "curiosity_target": proposal.premises[0].text
                                if proposal.operation == "curiosity" and proposal.premises
                                else None,
                                # Make-believe: never a hypothesis, a fact or a position.
                                "fantasy_licensed": is_fantasy,
                                "fantasy": is_fantasy,
                                "fantasy_continuation": dict(proposal.plan.hypothesis).get(
                                    "continues") == "play",
                                "epistemic_status": "fantasy"
                                if is_fantasy
                                else "hypothesis"
                                if proposal.operation == "supposition"
                                else "opinion" if proposal.operation == "opinion" else None,
                                "obligation_fit": sum(
                                    (
                                        (role, lemma)
                                        in {
                                            (d.role, d.argument.head.lemma)
                                            for d in message.claim.dependencies
                                        }
                                        for role, lemma in message.goal.known_roles
                                    )
                                )
                                / len(message.goal.known_roles)
                                if message.goal.known_roles and (not message.knowledge_limit)
                                else surface.confidence,
                                "meaning_activation": proposal_decision.activation
                                or proposal.confidence,
                                "meaning_preference": 0.5
                                + (preference + _drawn_to(text))
                                / (2 * (1 + abs(preference + _drawn_to(text)))),
                                "meaning_expected_reward": alternative.get("expected_reward", 0.0),
                                "choice_context": {
                                    **(proposal_decision.selection_context or {}),
                                    "enabled": self._response_deliberation_enabled,
                                },
                                "response_options": context.response_options,
                                "focused_request": context.prompt,
                                "choice_is_provisional": False,
                                "task_resolution": proposal.operation.startswith("task_"),
                                "meaning_intention_id": selection.intention_id
                                if selection is not None
                                else None,
                                **({"boredom": bored} if bored is not None else {}),
                                "intention_plan_key": proposal.plan.key,
                                "expected_outcome": alternative.get("expected_outcome"),
                            },
                        ),
                    )
                )
        if (
            active_task is not None
            and active_task.goal == "perform_utterance"
            and active_task.objective.required_content
            # («назови самое маленькое: 9, 2, 5»: what is asked for was found, they are no words
            # to say after)
            and not any(_in_signs(p.plan) for p in proposals)
        ):
            requested = active_task.objective.required_content.strip()
            text = requested[:1].upper() + requested[1:]
            if text and text[-1].isalnum():
                text += "."
            candidates.append(
                ResponseCandidate.create(
                    event_id=event.event_id,
                    source="dialogue_task",
                    renderer="requested_utterance_effect",
                    text=text,
                    speech_act="brief_statement",
                    source_confidence=active_task.confidence,
                    key_points=active_task.objective.focus_terms,
                    metadata=task_candidate_metadata(
                        active_task,
                        text,
                        {
                            "authored_reply_template": False,
                            "locally_composed": True,
                            "meaning_origin": "dialogue_task_effect",
                            "semantic_origin": "current_turn_request",
                            "semantic_scaffold": False,
                            "task_resolution": "perform_utterance",
                            "obligation_fit": float(
                                text.rstrip(".").casefold() == requested.rstrip(".").casefold()
                            ),
                            "semantic_frame_fit": active_task.confidence,
                            "focused_request": context.prompt,
                        },
                    ),
                )
            )
        if (self.sleep_cognition is not None and
                (context.claim_result is None or context.claim_result.status != "Known")):
            for candidate in await self.sleep_cognition.sleep_candidates(
                    event, context.prompt, context=context):
                if self._context_gate is not None and event.channel_id is not None:
                    gate = await self._context_gate.evaluate(
                        guild_id=event.guild_id, channel_id=event.channel_id,
                        candidate_text=candidate.text, source="arbitrated:semantic_reasoning",
                        now=event.utc_timestamp)
                    if not gate.allowed or gate.text != candidate.text:
                        candidate = replace(candidate, metadata={
                            **candidate.metadata, "hard_rejection": "sleep_context:" + gate.reason})
                candidates.append(candidate)
        await self._trace_step(
            event.event_id,
            stage="candidate_generation",
            component="evidence_planner",
            status="completed",
            summary="only evidence-derived meanings were realized",
            details={
                "candidate_count": len(candidates),
                "candidates": tuple(
                    {
                        "source": c.source,
                        "renderer": c.renderer,
                        "text": c.text,
                        "metadata": dict(c.metadata),
                    }
                    for c in candidates
                ),
                "composition": composer.records,
                "deliberation": {
                    **deliberation,
                    "reverse_rejections": sum(
                        bool(c["issues"]) for r in composer.records for c in r["surface_checks"]
                    ),
                },
                "confidence_dimensions": {
                    "parse": mode_decision.parse_confidence,
                    "intent": mode_decision.intent_confidence,
                    "fact": mode_decision.fact_confidence,
                    "expression": max(expression_confidences, default=0.0),
                },
            },
        )
        if self._context_gate is not None and event.channel_id is not None and candidates:
            relevance = await self._context_gate.measure_candidates(
                guild_id=event.guild_id,
                channel_id=event.channel_id,
                candidate_texts=tuple(c.text for c in candidates),
            )
            candidates = [
                replace(
                    c,
                    metadata={
                        **c.metadata,
                        "context_relevance": r.score,
                        "lexical_context_relevance": r.score,
                    },
                )
                for c, r in zip(candidates, relevance, strict=True)
            ]
        profile = (
            await self._arbitration_repository.profile(event.guild_id)
            if self._arbitration_repository is not None
            else ArbitrationProfile.baseline(event.guild_id)
        )
        from debilgi.config import gain_modulation_enabled

        if gain_modulation_enabled() and context.turn_form is not None:
            # (Н5) the expert for this kind of incoming turn; without its own experience it is
            # the guild profile
            profile = expert_profile(profile, context.turn_form.kind)
        structural_weights = (
            await self._arbitration_repository.structural_weights(event.guild_id)
            if self._arbitration_repository is not None
            else {}
        )
        from debilgi.config import thought_content_enabled

        select = (
            self._arbitrator.decide_answer_domain
            if context.response_options
            else self._arbitrator.decide
        )
        recent_replies = recent_reply_texts
        decision = select(
            **{"options": context.response_options} if context.response_options else {},
            event_id=event.event_id,
            prompt=context.prompt,
            focus_concepts=planning.objective.topics,
            candidates=tuple(candidates),
            recent_replies=recent_replies,
            profile=profile,
            structural_weights=structural_weights,
            **({"waive_floor": "repair" if repair is not None else "limit"}
               if thought_content_enabled() and not hostile and not (
                   irritation is not None and irritation.value > irritation.sensitivity)
               else {}),
        )
        decision = await self._with_opener(event, context.prompt, decision, proposals, context)
        if decision.winner is not None and selection is not None:
            key = decision.winner.metadata.get("intention_plan_key")
            final_proposal = next((p for p in proposals if p.plan.key == key), None)
            if final_proposal is not None:
                mode_decision = plan_decisions.get(final_proposal.plan.key, mode_decision)
                selection = await self._meaning_intents.finalize_selection(
                    selection,
                    final_proposal,
                    decision=mode_decision,
                    pattern_id=decision.winner.metadata.get("exchange_pattern_id"),
                    island_guess=(
                        (decision.winner.metadata.get("reverse_check") or {}).get(
                            "island_strength")
                        if (decision.winner.metadata.get("reverse_check") or {}).get(
                            "island_guess") else None),
                    basis=delivered_basis(
                        final_proposal.premises, decision.winner.metadata
                    ) if (decision.winner.metadata.get("fantasy")
                          or decision.winner.metadata.get("opinion_licensed")) else None,
                )
            elif (
                decision.winner.metadata.get("sleep_hypothesis_id")
                and decision.winner.metadata.get("message_plan")
            ):
                # A night hypothesis said by day is the bot's own turn: it is remembered
                # as the delivered plan (never as a fact), so the next turn, the
                # repetition check and the contradiction check can see it.
                selection = await self._meaning_intents.adopt_hypothesis(
                    selection,
                    decision.winner.metadata["message_plan"],
                    decision.winner.metadata["sleep_hypothesis_id"],
                    decision.winner.metadata.get("message_plan_key"),
                    decision=mode_decision,
                    basis=delivered_basis(metadata=decision.winner.metadata),
                )
                decision = replace(
                    decision,
                    winner=replace(
                        decision.winner,
                        metadata={
                            **decision.winner.metadata,
                            "meaning_intention_id": selection.intention_id,
                        },
                    ),
                )
        await self._trace_step(
            event.event_id,
            stage="intent",
            component="response_mode",
            status="selected",
            summary="compatible response plan after bounded reader checks",
            details={"decision": mode_decision, "deliberation": deliberation},
        )
        if decision.winner is None:
            failure = (
                mode_decision.reason
                if mode_decision.act == "withhold"
                else "no_observed_social_form"
                if mode_decision.mode == "free_form"
                else "unrealizable_selected_plan"
            )
            if (may_repair and boredom is not None and self._semantic_assimilation is not None
                    and failure in {"no_observed_social_form", "unrealizable_selected_plan"}
                    and await self._repair_possible(event, context, failure, irritation,
                                                    boredom, partner_repair_allowed)):
                # An inner failure is not a decision to be silent: ask what was not understood.
                return _InnerFailure(failure)
            if may_think and failure in {"no_observed_social_form", "unrealizable_selected_plan"}:
                # Thinking (flag): before silence, the turn is read again in other ways.
                return _InnerFailure(failure)
            self._interlocutor_withhold_reasons[event.event_id] = failure
        decision = replace(decision, latency_ms=(perf_counter() - started) * 1000.0)
        await self._trace_step(
            event.event_id,
            stage="selection",
            component="response_arbitrator",
            status="selected" if decision.winner is not None else "failed",
            summary="local evidence selection completed without scripted recovery",
            details=_decision_trace_details(decision),
        )
        if self._arbitration_repository is not None:
            try:
                await self._arbitration_repository.save_decision(
                    event,
                    decision,
                    mode="active",
                    prompt=context.prompt,
                    legacy_text=None,
                    legacy_source=None,
                )
            except Exception:
                _failure_logger.exception(
                    "event=%s reason=arbitration_persistence_failed decision=%s",
                    event.event_id,
                    decision.decision_id,
                )
        self._log_arbitration(event, decision, mode="active", legacy_text=None, legacy_source=None)
        if remember:
            self._remember_arbitration(event.event_id, decision)
            if (completion := _REPLY_COMPLETION.get()) is not None:
                completion.selected(self, event, context, input_structure, decision,
                                    repaired=repair is not None or generalize)
        if decision.winner is None:
            return ""
        if remember:
            self._remember_candidate_source(event.event_id, f"arbitrated:{decision.winner.source}")
        return decision.winner.text

    @staticmethod
    def _boredom_of(ledger, proposal, alternative, text) -> dict:
        """B of one candidate wording, from the journal: what is repeated and whether it is spent.

        A not-knowing of the same question said ``TIRED_REPEATS`` times lately is spent, and so
        is a report of the agent's own words that was already made (in any word order: it may
        not be said twice). The reading and its sources are kept in the candidate and in the trace.
        """
        from debilgi.experience.meaning_intents import (
            TIRED_REPEATS,
            claim_terms,
            goal_material,
            limit_scope,
        )

        limit = proposal.plan.knowledge_limit
        reading = ledger.reading(
            behavior_key=alternative.get("behavior_key"), operation=proposal.operation,
            terms=claim_terms(proposal.plan.claim), text=text,
            scope=limit_scope(limit.query, getattr(limit, "question", None)) if limit is not None else None,
            material=goal_material(goal) if (goal := getattr(proposal.plan, "goal", None))
            else frozenset())
        report = proposal.operation == "verify_reported_position" and any(
            p.kind == "sent_turn" for p in proposal.premises)
        # A repair question said again in the same words to the same person is spent as a
        # limit is (4.40): the third time within the journal's memory is no longer asked.
        asked_again = proposal.operation == "repair" and reading.surface >= (
            1.0 - math.exp(-ledger.sensitivity * TIRED_REPEATS))
        spent = (limit is not None and reading.repeats >= TIRED_REPEATS) or (
            report and reading.same_plan > 0) or asked_again
        return {**reading.as_data(), "spent": spent}

    @staticmethod
    def _tired_of_limit(ledger, proposal, context) -> tuple:
        """Having said «не знаю» about this twice already, the agent says that it did (a report)."""
        from debilgi.experience.meaning_intents import TIRED_REPEATS, limit_scope
        from debilgi.language.communication import reader_goal
        from debilgi.language.dialogue_learning import delivered_report_plan

        limit = proposal.plan.knowledge_limit
        scope = limit_scope(limit.query, getattr(limit, "question", None))
        said = [r for r in ledger.rows if r.scope == scope and r.operation == proposal.operation]
        if len(said) < 1 or ledger.reading(
                operation=proposal.operation, scope=scope).repeats < TIRED_REPEATS:
            return ()
        row = said[0]
        return (delivered_report_plan(reader_goal(context.structure), {
            "receipt_id": row.receipt_id, "text": row.text}),)

    async def _opinion_plans(self, event: Event, context, planning) -> tuple:
        """A view of the agent's own on what is asked (4.45, flag only): its ground S and the
        kind of move it is (H, P) are read by `MeaningIntentRepository`; the plan by learning."""
        from debilgi.config import thought_content_enabled

        if (not thought_content_enabled() or self._meaning_intents is None
                or self._semantic_assimilation is None):
            return ()
        irritation = (await self._meaning_intents.irritation(event, context.prompt)
                      if context.turn_form is not None and context.turn_form.addressed else None)
        return await self._semantic_assimilation.dialogue_learning.opinion_plans(
            event, context, planning, sympathy=self._meaning_intents.sympathy,
            irritation=irritation)

    async def _recent_self_replies(self, event: Event) -> tuple[str, ...]:
        if event.channel_id is None:
            return ()
        context = await self._memory.channel_context(event.guild_id, event.channel_id)
        return tuple(
            content
            for item in context[-40:]
            if item.payload.get("author_is_bot") is True
            and item.target_id == event.actor_id
            and (item.utc_timestamp < event.utc_timestamp)
            and isinstance((content := item.payload.get("content")), str)
            and content.strip()
        )[-6:][::-1]

    async def _word_analyses(self, event: Event, prompt: str) -> tuple[WordAnalysis, ...]:
        if self._lexicon is None:
            return ()
        words = content_tokens(prompt)[:20]
        return tuple(
            await asyncio.gather(
                *(
                    self._lexicon.analyze_word(
                        word, guild_id=event.guild_id, channel_id=event.channel_id, context=prompt
                    )
                    for word in words
                )
            )
        )

    async def _withhold_non_productive_failure(self, event: Event, reason: str) -> None:
        await self._trace_step(
            event.event_id,
            stage="recovery",
            component="productive_only_policy",
            status="withheld",
            summary="no productively realized surface was available",
            details={"reason": reason, "fixed_transport_fallback_disabled": True},
        )
        return None

    def _remember_candidate_source(self, event_id: str, source: str) -> None:
        if not event_id:
            return
        self._candidate_sources[event_id] = source
        self._candidate_sources.move_to_end(event_id)
        while len(self._candidate_sources) > 256:
            self._candidate_sources.popitem(last=False)

    async def replay_sleep_episode(
        self, event: Event, *, variation: dict | None = None
    ) -> tuple[dict, ...]:
        """The night's replay of a hole, read with how this server uses its verbs."""
        from debilgi.language.semantic_graph import HEARD_ISLANDS

        token = await self._hearing(event)
        try:
            from debilgi.config import night_native_replay_enabled
            if not night_native_replay_enabled():
                return await self._replay_sleep_episode(event, variation=variation)
            from debilgi.language.nuances import NEAR
            from debilgi.language.own_talk import knowing
            from debilgi.language.semantic_graph import NAMES_HERE, canonical_meanings

            canon = await self._lexicon.canonical_lemmas(event.guild_id) if self._lexicon else {}
            names_token = NAMES_HERE.set(frozenset())
            near_token = NEAR.set(None)
            try:
                with canonical_meanings(canon), knowing(await self._told_before(event)):
                    try:
                        return await self._replay_sleep_episode(event, variation=variation)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        # A formerly unseen native-reader/solver failure
                        # should describe the residual, not fabricate an
                        # answer or stop all the other gaps tonight.
                        await self._trace_step(event.event_id, stage="sleep_replay",
                            component="native_planner", status="failed",
                            summary="native replay raised an exception",
                            details={"rejection": "native_replay_exception",
                                     "exception_type": type(exc).__name__,
                                     "exception": str(exc)})
                        return ()
            finally:
                NAMES_HERE.reset(names_token)
                NEAR.reset(near_token)
        finally:
            HEARD_ISLANDS.reset(token)

    async def _replay_sleep_episode(
        self, event: Event, *, variation: dict | None = None
    ) -> tuple[dict, ...]:
        """Cross local episode plans and observed forms, without running a reply.

        No consultant, knowledge fetch, send, intention selection, or fact write
        is reachable here. The same composer and reader check every variant.
        A revisit (``variation["visit"]`` > 0) widens the same windows over
        existing pieces — more neighbour forms, human donors and compatible
        acts — and skips plans already tried; examined plan keys are reported
        back in ``variation["examined"]``. Visit 0 is the original replay.
        """
        variation = variation if variation is not None else {}
        # Windows grow with each visit, up to a bounded unit (the 120 s budget).
        breadth = 1 + min(5, max(0, int(variation.get("visit", 0))))
        tried = set(variation.get("tried", ()))
        from debilgi.config import night_native_replay_enabled, temporal_coordinate_enabled
        from debilgi.language.dialogue_learning import own_turn_plan
        from debilgi.language.productive_nlg import unresolved_answer_thought

        native = night_native_replay_enabled()
        if self._semantic_assimilation is None or self._proposition_memory is None:
            return ()
        learning = self._semantic_assimilation.dialogue_learning
        prompt = self._clean_content(event)
        lesson = await self._semantic_lesson_context(event, prompt)
        context = ReplyContext(
            prompt=prompt, source_event_id=event.event_id, input_meaning=event.meaning,
            turn_form=event.turn_form, dependency_patterns=lesson.dependency_patterns,
            prior_bot_turn=await learning.prior_response_for(event),
            claim_result=await self._proposition_memory.retrieve_claims(
                event, prompt, reconcile=False),
        )
        if native:
            neighbours = await self._proposition_memory.recent_conversation(event)
            addressed = tuple(t for t in neighbours if (
                t.actor_id == event.actor_id and not t.payload.get("author_is_bot")) or (
                t.payload.get("author_is_bot")
                and t.actor_id == event.payload.get("bot_user_id")
                and t.target_id == event.actor_id))
            messages = await self._said_in(addressed)
            from debilgi.language.reading_budget import readable
            if event.payload.get("unread_fragments") or not readable(event.payload):
                await self._trace_step(event.event_id, stage="sleep_replay",
                    component="native_planner", status="withheld",
                    summary="original source not fully readable",
                    details={"rejection": "incomplete_source"})
                return ()
            context = replace(context, night_replay=True, night_receipts=[],
                dialogue_messages=messages,
                dialogue_state=replace(
                    analyze_dialogue_state(prompt, messages, structure=event.meaning),
                    exchange=exchange_from_events(neighbours, event)),
                assertion_memory=build_assertion_memory(neighbours, event),
                source_timestamp=event.timestamp,
                calendar_zone=(getattr(getattr(self._proposition_memory, "_timezone", None),
                                       "key", None) if temporal_coordinate_enabled() else None))
        context = resolve_evidence_context(context)
        if native:
            context = await self._with_native_records(event, context, reconcile=False)
        forms = await learning.forms_for(event, context.prompt)
        # Adjacent human turns may lend a question move, while the current
        # scoped query supplies its arguments. They supply grammar, not facts.
        neighbours = await self._proposition_memory.recent_conversation(event)
        for neighbour in [n for n in neighbours if n.actor_id == event.actor_id
                          and n.event_id != event.event_id
                          and not n.payload.get("author_is_bot")][-2 * breadth:]:
            nearby = await learning.forms_for(event, self._clean_content(neighbour))
            forms += tuple(f for f in nearby if f.clause_kind == "question")
        # (night shapes, flag only) lines people said of the same shape lend the moves they
        # were answered with: grammar of the exchange, not facts
        for line in await learning.same_shape_lines(event, context.prompt, limit=2 * breadth):
            forms += tuple(f for f in await learning.forms_for(event, line) if f not in forms)
        planning = plan_from_evidence(context, ())
        native_proposals, native_checks = [], []
        if native:
            from debilgi.language.own_word import RECKONED, TOLD, way_of

            for proposal in planning.proposals:
                plan = proposal.plan
                grounds = plan.deliberation.get("sleep_native_basis")
                basis = way_of(plan.claim.evidence, (p.kind for p in proposal.premises))
                reason = ("not_an_answer" if plan.status != "inform" else
                          "unresolved_native_plan" if planning.unresolved else
                          "no_native_calculation_receipt" if not grounds else
                          "native_not_ready" if grounds.get("status") != "ready" else
                          "context_dependent_calculation" if not grounds.get("source_only") else
                          "changed_focus" if context.prompt != prompt else None)
                kind = ("calculated" if grounds and grounds.get("status") == "ready" else
                        "recalled" if basis == TOLD else
                        "unverified_computation" if basis == RECKONED else "hypothesis")
                info = {"kind": kind, "operation": proposal.operation,
                        "plan_key": plan.key, "premises": [p.evidence_id for p in proposal.premises],
                        "grounds": grounds, "plan_status": plan.status,
                        "proof_rejection": reason}
                native_checks.append(info)
                if reason is None:
                    native_proposals.append((proposal, {"sleep_native_basis": {
                        **info, "source_event": event.event_id,
                        "request_raw": event.payload.get("content"),
                        "request_prompt": prompt}, "answer_slot": True}))
        human_proposals = await learning.sleep_answer_plans(event, context,
                                                            breadth=3 * breadth)
        repair = await learning.sleep_repair_plan(event, context, neighbours)
        if repair is not None:
            human_proposals = (repair, *human_proposals)
        proposals = []
        variable = await learning.variable_plan(event, context)
        if variable is not None:
            proposals.append(variable)
        delivered = (
            own_turn_plan(context, None)
            if context.prior_bot_turn and event.turn_form.kind == "repair"
            else None
        )
        if delivered is not None:
            proposals.append(delivered)
        limit = knowledge_limit_plan(context)
        from debilgi.config import thought_night_enabled
        from debilgi.language.dialogue_learning import line_asks

        if limit is not None and thought_night_enabled() and not line_asks(context.prompt):
            # (night) a line that asks nothing has no answer for the agent not to know
            limit = None
        if limit is not None:
            # Cross the scoped query with the already used compact epistemic
            # operator; the original daytime answer remains a competitor.
            compact = replace(limit.plan.knowledge_limit, question=None)
            claim = replace(unresolved_answer_thought(confidence=limit.confidence),
                            evidence=limit.plan.claim.evidence)
            proposals.append(replace(limit, plan=replace(
                limit.plan, claim=claim, knowledge_limit=compact)))
        decision = decide_response_mode(context, planning, (), observed_forms=forms,
                                        hypothesis_allowed=True)
        for option in compatible_response_decisions(
            decision, forms, hypothesis_allowed=True, limit=3 * breadth
        ):
            proposal = response_act_plan(context, option, forms)
            # Unconfirmed declarative world/user claims are never realized as
            # factual assertions. Experiments may ask, or admit an epistemic limit.
            if proposal and (proposal.plan.status in {"clarify", "express_limit"}
                             or proposal.plan.claim.predicate_class == "dialogue_act"):
                proposals.append(proposal)
        question_forms = tuple(f for f in forms if f.clause_kind == "question")
        if question_forms:
            exploratory = replace(decision, mode="free_form", act="question",
                                  target_meaning=None, allow_hook_question=True)
            for option in compatible_response_decisions(
                exploratory, question_forms, hypothesis_allowed=True, limit=3 * breadth
            ):
                proposal = response_act_plan(context, option, question_forms)
                if proposal is not None:
                    proposals.append(proposal)
        if tried:
            native_proposals = [(p, m) for p, m in native_proposals if p.plan.key not in tried]
            proposals = [p for p in proposals if p.plan.key not in tried]
            human_proposals = tuple(h for h in human_proposals if h[0].plan.key not in tried)
        proposals.sort(key=lambda p: p.plan.status == "express_limit")
        limits = [p for p in proposals if p.plan.status == "express_limit"]
        bounded = proposals[:3] + limits[-1:] if limits else proposals[:4]
        result = []
        old_trace = await learning._database.fetchone(
            "SELECT final_text FROM language_response_traces WHERE source_event_id=?",
            (event.event_id,))
        previous = old_trace[0] if old_trace else None
        from debilgi.cognition.continuous import ContinuousCognitionService

        if previous and ContinuousCognitionService.admits_not_knowing(previous):
            # An honest admission is not replaced by an unevidenced guess made
            # only of the question's own thought; it needs a human donor.
            human_proposals = tuple(h for h in human_proposals
                                    if not h[1].get("sleep_composed"))
        checked = []
        accepted_plans = set()
        examined = variation.setdefault("examined", [])
        for proposal, extra in (*native_proposals, *human_proposals, *((p, {}) for p in bounded)):
            if proposal.plan.key not in examined:
                examined.append(proposal.plan.key)
            composer = ResponseComposer(context.structure)
            if learning is not None:
                # (islands, flag only) how people here use each verb
                composer.word_islands = await learning.word_islands(event)
                if composer.word_islands is not None and self._meaning_intents is not None:
                    composer.guess_experience = await self._meaning_intents.guess_experience(
                        event)
            surfaces = await asyncio.to_thread(
                composer.compose, proposal.plan,
                (*proposal.patterns, *context.dependency_patterns),
                exchange_forms=forms, limit=3,
            )
            for surface in surfaces[:2]:
                metadata = {
                    **composer.metadata_for(surface.text, plan_key=proposal.plan.key),
                    "authored_reply_template": False, "locally_composed": True,
                    "meaning_origin": "derived", "semantic_origin": "derived",
                    "semantic_scaffold": False, "derivation": proposal.operation,
                    "reasoning_evidence": tuple(p.evidence_id for p in proposal.premises),
                    "intention_plan_key": proposal.plan.key,
                    "genuine_clarification": proposal.plan.status == "clarify",
                    "communicative_status": proposal.plan.status,
                    "obligation_fit": surface.confidence,
                    "semantic_frame_fit": surface.confidence,
                    "sleep_previous_text": previous,
                    # An honest limit leaves a required explanation unresolved,
                    # exactly as the daytime variable question does.
                    "unresolved_requirement": response_requirement(context.prompt)
                    if proposal.plan.status == "express_limit" else None,
                    **extra,
                }
                if extra.get("human_answer_match"):
                    # Relevance to the request and confidence in its personal
                    # truth are different measurements. Keep the latter low.
                    metadata["obligation_fit"] = extra["human_answer_match"]
                    metadata["semantic_frame_fit"] = extra["human_answer_match"]
                    metadata["answer_slot"] = extra.get("sleep_answer_slot", False)
                candidate = {"renderer": "sleep_replay:" + proposal.operation,
                               "text": surface.text, "speech_act": proposal.plan.speech_act
                               or "brief_statement",
                               "source_confidence": proposal.confidence if extra.get(
                                   "sleep_native_basis") else min(
                                   0.6, extra.get("human_answer_match", surface.confidence)),
                               "key_points": list(planning.objective.topics),
                               "metadata": metadata}
                from debilgi.cognition.continuous import ContinuousCognitionService
                rejection = ContinuousCognitionService.sleep_rejection(event, candidate)
                checked.append({"text": surface.text, "operation": proposal.operation,
                                "rejection": rejection,
                                **({"basis": extra.get("sleep_native_basis") or "hypothesis",
                                    "plan_status": proposal.plan.status} if native else {})})
                if rejection is None and proposal.plan.key not in accepted_plans:
                    result.append(candidate)
                    accepted_plans.add(proposal.plan.key)
        await self._trace_step(
            event.event_id, stage="sleep_replay", component="meaning_reader", status="completed",
            summary="candidate meanings checked against the original hole",
            details={"candidates": checked, "composition": composer.records if checked else [],
                     **({"native_plans": native_checks, "native_attempts": context.night_receipts,
                        "native_unresolved": planning.unresolved,
                        "native_source": event.event_id, "visit": variation.get("visit", 0)}
                        if native else {})})
        return tuple(result[:3])

    def _remember_arbitration(self, event_id: str, decision: ArbitrationDecision) -> None:
        self._arbitration_decisions[event_id] = decision
        self._arbitration_decisions.move_to_end(event_id)
        while len(self._arbitration_decisions) > 512:
            self._arbitration_decisions.popitem(last=False)

    @staticmethod
    def _log_arbitration(
        event: Event,
        decision: ArbitrationDecision,
        *,
        mode: str,
        legacy_text: str | None,
        legacy_source: str | None,
    ) -> None:
        logger = logging.getLogger("debilgi.response_arbitration")
        winner_id = decision.winner.candidate_id if decision.winner else None
        disagreed = bool(
            legacy_text is not None
            and decision.winner is not None
            and (
                " ".join(legacy_text.casefold().split())
                != " ".join(decision.winner.text.casefold().split())
            )
        )
        logger.info(
            "event=%s mode=%s decision=%s winner=%s source=%s candidates=%s eligible=%s "
            "fallback=%s reason=%s weights=%s latency_ms=%.2f legacy_source=%s shadow_disagreed=%s",
            event.event_id,
            mode,
            decision.decision_id,
            winner_id,
            decision.winner.source if decision.winner else None,
            len(decision.scores),
            sum(item.eligible for item in decision.scores),
            decision.used_fallback,
            decision.selection_reason,
            decision.weight_version,
            decision.latency_ms,
            legacy_source,
            disagreed,
        )
        for item in decision.scores:
            logger.info(
                "decision=%s candidate=%s source=%s renderer=%s score=%.4f eligible=%s "
                "features=%s rejected=%s text=%r",
                decision.decision_id,
                item.candidate.candidate_id,
                item.candidate.source,
                item.candidate.renderer,
                item.total,
                item.eligible,
                item.features.as_dict(),
                item.rejection_reasons,
                _one_line(item.candidate.text, 240),
            )

    @staticmethod
    def _log_reply_failure(event: Event, reason: str, error: Exception | None = None) -> None:
        _failure_logger.error(
            "event=%s guild=%s channel=%s actor=%s reason=%s error=%s input=%r",
            event.event_id,
            event.guild_id,
            event.channel_id,
            event.actor_id,
            reason,
            f"{type(error).__name__}: {error}" if error is not None else "none",
            _one_line(str(event.payload.get("content", ""))),
            exc_info=error is not None,
        )

    async def _knowledge_context(self, event: Event, prompt: str) -> KnowledgeGrounding:
        if self._knowledge_service is None:
            return KnowledgeGrounding()
        evidence_for_event = getattr(self._knowledge_service, "grounding_evidence_for_event", None)
        if callable(evidence_for_event):
            return await evidence_for_event(event, prompt)
        facts, exact = await self._knowledge_service.grounding_for_event(event, prompt)
        return KnowledgeGrounding(facts=facts, exact_answer=exact)

    async def _curiosity_question(self, event: Event) -> str | None:
        return None

    async def _reaction_context(self, event: Event) -> SocialReaction | None:
        if self._social_reactions is None:
            return None
        return await self._social_reactions.reaction_for_event(event.event_id)

    async def _relation_context(self, event: Event) -> RelationState | None:
        if self._social_reactions is None or event.actor_id is None:
            return None
        return await self._social_reactions.relation_state(event.guild_id, event.actor_id)

    async def _said_in(self, turns: tuple[Event, ...]) -> tuple[str, ...]:
        if self._proposition_memory is None:
            return tuple(map(self._clean_content, turns))
        return await self._proposition_memory.lines_read(turns, self._clean_content)

    def _clean_content(self, event: Event) -> str:
        content = event.payload.get("content")
        if not isinstance(content, str):
            return ""
        rendered = _in_plain_writing(same_marks(render_message_content(content, event.payload)))
        cleaned = _WHITESPACE_RE.sub(" ", rendered).strip()
        return DEFAULT_ADDRESSING.analyze(cleaned).content_text[: self._context_character_limit]


def _in_plain_writing(line: str) -> str:
    """(loose) «п.р.и.в.е.т.», «пpивeт»: the words that were written, however they were written."""
    from debilgi.config import thought_loose_enabled

    if not thought_loose_enabled():
        return line
    from debilgi.language import writing

    return writing.plain(line)


def _fragments_enabled() -> bool:
    """(fragments) A fact kept from a bare answer («Кем ты работаешь?» — «Учителем») is
    said back in full («Ты работаешь учителем»); the reader that kept it vouches for the
    wording, as it does for an answer on records."""
    from debilgi.config import thought_fragments_enabled

    return thought_fragments_enabled()


def _in_signs(plan) -> bool:
    return any(e.startswith(WRITTEN) for e in plan.claim.evidence)


def _reads_back(text: str, claim) -> bool:
    """The surface read by the thought reader is the planned thought, not another one."""
    from debilgi.language.joined import apart
    from debilgi.language.semantic_graph import proposition_key, read_thoughts

    read = [t for t in read_thoughts(text, perspective="agent") if t.clause_kind == "statement"]
    meant = [proposition_key(t) for t in apart(claim)]  # what is said of two is read of each
    return len(read) == len(meant) and {proposition_key(t) for t in read} == set(meant)


def _one_line(value: str, limit: int = 600) -> str:
    return _WHITESPACE_RE.sub(" ", value).strip()[:limit]


def _stable_response_seed(
    prompt: str,
    dialogue_chain: tuple[str, ...] = (),
    facts: tuple[str, ...] = (),
    *,
    scope: str = "",
) -> str:
    """Keep wording stable for the same semantic input, independent of Discord IDs."""
    normalized_prompt = " ".join(tokenize(prompt))
    normalized_chain = (" ".join(tokenize(item)) for item in dialogue_chain[-6:])
    normalized_facts = (" ".join(tokenize(item)) for item in facts[:3])
    material = "\n".join((scope, normalized_prompt, *normalized_chain, *normalized_facts))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


def _either_said_whole(options) -> bool:
    """(``DEBILGI_THOUGHT_EITHER``) the chosen offered thing is said in its whole statement
    («Маша пьёт кофе.»), not as the bare word («Кофе»), which the reader takes for a fragment.
    A «да или нет» choice is still answered with the word itself."""
    from debilgi.config import thought_either_enabled
    from debilgi.language.request_focus import offers_things

    return thought_either_enabled() and offers_things(options)
