"""Cross-source response candidates, common scoring and deterministic arbitration."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from types import MappingProxyType
from uuid import uuid4

from debilgi.language.clarification_policy import clarification_rejection
from debilgi.language.construction_nlg import ResponseContentPlan
from debilgi.language.content import content_lemmas
from debilgi.language.facts import (
    StructuredFact,
    covers_structured_fact,
)
from debilgi.language.lexical_gaps import irrelevant_lexical_question
from debilgi.language.response_requirements import requirement_rejection
from debilgi.language.response_trace import content_diagnostic
from debilgi.language.structural_learning import (
    learned_structural_bonus,
    structural_response_features,
)
from debilgi.language.structured_utterance import analyze_structured_utterance
from debilgi.language.surface_coherence import COMPOSED_SURFACE_SOFT_ISSUES, evaluate_surface
from debilgi.language.surface_policy import internal_surface_reason
from debilgi.language.tokenizer import tokenize

_TECHNICAL_RE = re.compile(r"<(?:user|role|channel|url|emoji:[^>]+)>", re.IGNORECASE)
_UNCERTAINTY_MARKERS = frozenset(
    {"похоже", "возможно", "вероятно", "кажется", "не", "уверен", "точно"}
)


@dataclass(frozen=True, slots=True)
class ContentProposal:
    proposal_id: str
    source: str
    plan: ResponseContentPlan
    applicability: float | None
    source_confidence: float
    evidence_ids: tuple[str, ...]
    metadata: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))

    @classmethod
    def create(
        cls,
        *,
        event_id: str,
        source: str,
        plan: ResponseContentPlan,
        source_confidence: float,
        applicability: float | None = None,
        evidence_ids: tuple[str, ...] = (),
        metadata: Mapping[str, object] | None = None,
    ) -> ContentProposal:
        material = "\x1f".join(
            (
                event_id,
                source,
                plan.speech_act,
                plan.response_goal or plan.response_act,
                "|".join(fact.text for fact in plan.required_facts),
                "|".join(plan.key_points),
                str((metadata or {}).get("message_plan_key", "")),
            )
        )
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]
        return cls(
            proposal_id=f"proposal:{digest}",
            source=source,
            plan=plan,
            applicability=_clamp(applicability) if applicability is not None else None,
            source_confidence=_clamp(source_confidence),
            evidence_ids=tuple(dict.fromkeys(evidence_ids)),
            metadata=MappingProxyType(dict(metadata or {})),
        )


@dataclass(frozen=True, slots=True)
class SurfaceCandidate:
    candidate_id: str
    proposal: ContentProposal
    source: str
    renderer: str
    text: str
    speech_act: str
    source_confidence: float
    required_facts: tuple[StructuredFact, ...] = ()
    key_points: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType({
            **self.metadata,
            "diagnostic": content_diagnostic(
                source=self.source, renderer=self.renderer, speech_act=self.speech_act,
                metadata=self.metadata, candidate_id=self.candidate_id, text=self.text,
            ),
        }))

    @classmethod
    def create(
        cls,
        *,
        event_id: str,
        source: str,
        renderer: str,
        text: str,
        speech_act: str,
        source_confidence: float,
        required_facts: tuple[str | StructuredFact, ...] = (),
        key_points: tuple[str, ...] = (),
        metadata: Mapping[str, object] | None = None,
        content_plan: ResponseContentPlan | None = None,
        proposal: ContentProposal | None = None,
    ) -> SurfaceCandidate:
        candidate_metadata = MappingProxyType(dict(metadata or {}))
        fact_target = (
            f"user:{candidate_metadata['target_id']}"
            if isinstance(candidate_metadata.get("target_id"), int)
            and not isinstance(candidate_metadata.get("target_id"), bool)
            else None
        )
        structured_facts = tuple(
            fact
            if isinstance(fact, StructuredFact)
            else StructuredFact.from_text(
                fact,
                certainty=source_confidence,
                target=fact_target,
                provenance=(event_id, source),
            )
            for fact in required_facts
        )
        if proposal is None:
            measured_applicability = candidate_metadata.get("applicability")
            applicability = (
                float(measured_applicability)
                if isinstance(measured_applicability, int | float)
                and not isinstance(measured_applicability, bool)
                else None
            )
            plan = content_plan or ResponseContentPlan(
                response_act=speech_act,
                answer_polarity=None,
                clauses=(),
                confidence=_clamp(source_confidence),
                response_goal=str(candidate_metadata.get("response_obligation", speech_act)),
                target_id=(
                    int(candidate_metadata["target_id"])
                    if isinstance(candidate_metadata.get("target_id"), int)
                    and not isinstance(candidate_metadata.get("target_id"), bool)
                    else None
                ),
                topic_ids=tuple(
                    dict.fromkeys(
                        term
                        for value in (*key_points, *(fact.text for fact in structured_facts))
                        for term in content_lemmas(value)
                    )
                ),
                key_points=key_points,
                required_facts=structured_facts,
                evidence=(event_id, source),
            )
            proposal = ContentProposal.create(
                event_id=event_id,
                source=source,
                plan=plan,
                source_confidence=source_confidence,
                applicability=applicability,
                evidence_ids=tuple(
                    evidence for fact in structured_facts for evidence in fact.provenance
                ),
                metadata=candidate_metadata,
            )
        material = "\x1f".join((event_id, source, renderer, " ".join(text.split())))
        digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]
        return cls(
            candidate_id=f"candidate:{digest}",
            proposal=proposal,
            source=source,
            renderer=renderer,
            text=text.strip(),
            speech_act=speech_act,
            source_confidence=_clamp(source_confidence),
            required_facts=structured_facts,
            key_points=key_points,
            metadata=candidate_metadata,
        )


# Compatibility name for integrations built before the content/surface split.
ResponseCandidate = SurfaceCandidate


@dataclass(frozen=True, slots=True)
class CandidateFeatures:
    applicability: float | None
    context_relevance: float
    source_confidence: float
    reply_binding: float | None
    speech_act_fit: float
    plan_coverage: float
    fact_grounding: float | None
    topic_continuity: float
    grammar_fit: float
    specificity: float
    length_fit: float
    non_repetition: float
    uncertainty_calibration: float
    truth_grounding: float | None
    stance_consistency: float | None
    semantic_frame_fit: float
    social_coherence: float | None
    prompt_echo_penalty: float
    reference_copy_penalty: float
    retrieval_dump_penalty: float
    repetition_penalty: float
    broken_surface_penalty: float
    intra_phrase_repetition: float = 0.0
    meaning_activation: float | None = None
    meaning_preference: float | None = None
    personal_warmth: float | None = None
    personal_expressiveness: float | None = None
    personal_brevity: float | None = None

    def as_dict(self) -> dict[str, float | None]:
        return {
            name: float(value) if value is not None else None
            for name in self.__dataclass_fields__
            for value in (getattr(self, name),)
        }


DEFAULT_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "applicability": 1.40,
        "context_relevance": 1.35,
        "source_confidence": 1.15,
        "reply_binding": 0.65,
        "speech_act_fit": 1.10,
        "plan_coverage": 1.25,
        "fact_grounding": 1.25,
        "topic_continuity": 1.10,
        "grammar_fit": 0.90,
        "specificity": 0.75,
        "length_fit": 0.55,
        "non_repetition": 0.70,
        "uncertainty_calibration": 0.60,
        "truth_grounding": 1.35,
        "stance_consistency": 0.90,
        "semantic_frame_fit": 1.25,
        "social_coherence": 1.05,
        "prompt_echo_penalty": 1.50,
        "reference_copy_penalty": 1.20,
        "retrieval_dump_penalty": 0.80,
        "repetition_penalty": 1.10,
        "broken_surface_penalty": 2.00,
        "intra_phrase_repetition": 0.20,
        "meaning_activation": 0.65,
        "meaning_preference": 1.15,
        "personal_warmth": 0.60,
        "personal_expressiveness": 0.45,
        "personal_brevity": 0.35,
    }
)

DEFAULT_SOURCE_BIASES: Mapping[str, float] = MappingProxyType(
    {
        "discord_identity": 0.45,
        "autonomous_semantic_plan": 0.48,
        "dialogue_task": 0.50,
        "contextual_learning": 0.35,
        "short_act": 0.30,
        "exact_archive": 0.25,
        "lexical_reference": 0.25,
        "knowledge_retrieval": 0.20,
        "dialogue_context": 0.24,
        "personal_action": 0.30,
        "semantic_reasoning": 0.23,
        "semantic_recovery": 0.04,
        "abstract_reasoning": 0.32,
        "relation_reasoning": 0.28,
        "runtime_state": 0.34,
        "causal_reasoning": 0.30,
        "dialogue_act": 0.26,
        "semantic_synthesis": 0.08,
        "dialogue_rule": 0.08,
        "cache": 0.02,
        "graph": 0.0,
        "recovery": -0.15,
        "fallback": -0.40,
    }
)

# (Н5, flag only) the state the feature weights are modulated by: the same affect vector the
# personal choice reads (``choice_context.affect``); a missing component is 0.
GAIN_STATE = (
    "emotion_valence", "emotion_arousal", "emotion_dominance", "emotion_novelty",
    "emotion_affiliation", "state_interest", "state_tension", "state_uncertainty",
)
GAIN_PREFIX = "gain:"
EXPERT_PREFIX = "act:"
EXPERT_PRIOR = 20.0


def gain_state(candidate) -> dict[str, float]:
    """The state vector of one candidate's choice, rounded so that stored and live agree."""
    context = candidate.metadata.get("choice_context")
    affect = context.get("affect", {}) if isinstance(context, Mapping) else {}
    return {name: round(float(affect.get(name, 0.0) or 0.0), 6) for name in GAIN_STATE}


def gain(weights: Mapping[str, float], name: str, state: Mapping[str, float]) -> float:
    """``sum_k M[name, k] * s_k`` from the ``gain:<feature>:<state>`` entries of a profile."""
    return sum(float(weights.get(f"{GAIN_PREFIX}{name}:{key}", 0.0)) * value
               for key, value in state.items() if value)


def expert_profile(profile, act: str | None):
    """(Н5) the guild profile specialized to the kind of the incoming turn: each weight is the
    guild weight plus the turn kind's learned offset, trusted by ``n / (n + 20)`` of that kind's
    own observations. With no observations it is the guild profile under the expert's id (so the
    feedback on its decision knows which kind it was)."""
    if not act:
        return profile
    prefix = f"{EXPERT_PREFIX}{act}:"
    n = float(profile.weights.get(f"{prefix}#observations", 0.0))
    trust = n / (n + EXPERT_PRIOR)
    weights = dict(profile.weights)
    if trust:
        for name in DEFAULT_WEIGHTS:
            offset = float(profile.weights.get(prefix + name, 0.0))
            if offset:
                weights[name] = max(0.05, min(3.0, float(weights.get(
                    name, DEFAULT_WEIGHTS[name])) + trust * offset))
    return replace(profile, profile_id=f"{profile.profile_id}:act:{act}",
                   weights=MappingProxyType(weights))


def expert_act(profile_id: str) -> str | None:
    marker = ":act:"
    return profile_id.rsplit(marker, 1)[1] if marker in profile_id else None


_PENALTY_NAMES = frozenset(
    {
        "prompt_echo_penalty",
        "reference_copy_penalty",
        "retrieval_dump_penalty",
        "repetition_penalty",
        "intra_phrase_repetition",
        "broken_surface_penalty",
    }
)


@dataclass(frozen=True, slots=True)
class ArbitrationProfile:
    profile_id: str
    guild_id: int
    weights: Mapping[str, float]
    source_biases: Mapping[str, float]
    observations: int = 0
    confidence: float = 0.0
    version: int = 1

    @classmethod
    def baseline(cls, guild_id: int) -> ArbitrationProfile:
        return cls(
            profile_id=f"arbitration-profile:guild:{guild_id}",
            guild_id=guild_id,
            weights=DEFAULT_WEIGHTS,
            source_biases=DEFAULT_SOURCE_BIASES,
        )


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    candidate: SurfaceCandidate
    features: CandidateFeatures
    weighted_components: Mapping[str, float]
    total: float
    eligible: bool
    rejection_reasons: tuple[str, ...]
    admission_score: float = 0.0
    answer_status: str = "candidate"
    construction_repeat: float = 0.0
    marked_order: float = 0.0
    # Boredom of the candidate (stage 4.33, flag only): what it repeats of the agent's journal.
    boredom: float = 0.0
    # Said so often lately that any admitted wording that is not spent goes before it (but a
    # spent one is still said when nothing else is admitted: B never silences by itself).
    spent: bool = False
    # (Н4, flag only) tiredness of the candidate's clause skeleton in this channel: it orders only
    # wordings of one answer status (the personal surface choice), never an answer against a limit.
    construction_fatigue: float = 0.0
    # (Н5, flag only) the state the weights were modulated by; stored with the candidate so the
    # feedback on this choice moves the modulation by the state it was made in.
    gain_state: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ArbitrationDecision:
    decision_id: str
    event_id: str
    winner: SurfaceCandidate | None
    scores: tuple[ScoredCandidate, ...]
    profile_id: str
    weight_version: int
    minimum_score: float
    used_fallback: bool
    selection_reason: str
    content_scores: tuple[ScoredContentProposal, ...] = ()
    selected_proposal_ids: tuple[str, ...] = ()
    latency_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class ScoredContentProposal:
    proposal: ContentProposal
    total: float
    eligible: bool
    rejection_reasons: tuple[str, ...]
    components: Mapping[str, float]


def _own_phrases(premises) -> frozenset:
    """(``DEBILGI_THOUGHT_HABITS``) The (preposition, word) pairs of the thoughts a person told
    that a candidate gives back (its premises): their words, which the dictionary does not judge."""
    from debilgi.config import thought_habits_enabled

    if not thought_habits_enabled():
        return frozenset()
    return frozenset(
        (d.argument.preposition.casefold(), d.argument.head.surface.casefold())
        for premise in premises or ()
        if getattr(premise, "kind", None) == "learned_fact"
        for d in getattr(getattr(premise, "thought", None), "dependencies", ())
        if d.argument.preposition and d.argument.head.surface)


def merge_recovery_decision(
    primary: ArbitrationDecision,
    recovery: ArbitrationDecision,
    *,
    selection_reason: str = "semantic_recovery_after_below_threshold",
) -> ArbitrationDecision:
    """Attach rejected primary surfaces without orphaning their content proposals."""

    scores = {item.candidate.candidate_id: item for item in (*recovery.scores, *primary.scores)}
    content_scores = {
        item.proposal.proposal_id: item
        for item in (*recovery.content_scores, *primary.content_scores)
    }
    return replace(
        recovery,
        scores=tuple(scores.values()),
        content_scores=tuple(content_scores.values()),
        selected_proposal_ids=tuple(
            dict.fromkeys(
                (
                    *recovery.selected_proposal_ids,
                    *primary.selected_proposal_ids,
                )
            )
        ),
        used_fallback=True,
        selection_reason=selection_reason,
    )


class ResponseArbitrator:
    def __init__(self, *, minimum_score: float = 0.45) -> None:
        self.minimum_score = minimum_score

    def decide_exploration(self, **kwargs) -> ArbitrationDecision:
        """Let learned composition compete only while it remains context-bound.

        Retain the ordinary quality scores and rejection reasons for diagnostics.
        Corpus preference may break a tie between applicable compositions, but
        it cannot overrule semantic relevance or the active dialogue task.
        """
        decision = self.decide(**kwargs)
        if decision.winner is not None:
            return decision
        from debilgi.language.copying import is_input_copy

        usable = tuple(
            score
            for score in decision.scores
            if score.eligible
            and score.candidate.source == "learned_distribution"
            and score.candidate.text.strip()
            and not _TECHNICAL_RE.search(score.candidate.text)
            and internal_surface_reason(score.candidate.text) is None
            and not is_input_copy(score.candidate.text, kwargs["prompt"])
            and isinstance(
                score.candidate.metadata.get("dialogue_task_progress"), int | float
            )
            and not isinstance(
                score.candidate.metadata.get("dialogue_task_progress"), bool
            )
            and float(score.candidate.metadata["dialogue_task_progress"]) >= 0.45
            and score.features.context_relevance >= 0.45
        )
        selected = max(
            usable,
            key=lambda score: (
                float(score.candidate.metadata["dialogue_task_progress"]),
                score.features.context_relevance,
                score.total,
                float(score.candidate.metadata.get("generation_score", 0.0)),
                score.features.non_repetition,
                score.candidate.candidate_id,
            ),
            default=None,
        )
        return replace(
            decision,
            winner=selected.candidate if selected else None,
            selection_reason=(
                "context_bound_learned_composition"
                if selected is not None
                else decision.selection_reason
            ),
            selected_proposal_ids=(selected.candidate.proposal.proposal_id,) if selected else (),
        )

    def decide_answer_domain(self, *, options: tuple[str, ...], **kwargs) -> ArbitrationDecision:
        """A proved slot value needn't satisfy grammar for a complete sentence."""
        from debilgi.language.dialogue_obligations import thought_from_data
        from debilgi.language.request_focus import supported_alternative

        decision = self.decide(**kwargs)
        usable = []
        for score in decision.scores:
            candidate = score.candidate
            metadata = candidate.metadata
            plan = metadata.get("message_plan")
            if score.eligible and metadata.get("communicative_status") == "express_limit":
                usable.append(score)
                continue
            if (not score.eligible or candidate.source != "semantic_reasoning"
                    or not plan or not metadata.get("premises")):
                continue
            if _in_signs(plan["claim"]):  # (reckoned: it is said as it came out)
                usable.append(score)
                continue
            thought = thought_from_data(plan["claim"])
            supported = supported_alternative(kwargs["prompt"], options, thought)
            from debilgi.config import thought_either_enabled
            from debilgi.language.request_focus import offers_things

            if supported is not None and (
                    candidate.text.casefold() == supported.casefold()
                    # (either) the offered thing said in its whole statement: «Маша пьёт кофе.»
                    or thought_either_enabled() and offers_things(options)):
                usable.append(score)
        # Keep the deliberate choice if it already belongs to the answer domain.
        selected = next((s for s in usable if decision.winner and
                         s.candidate.candidate_id == decision.winner.candidate_id), None)
        selected = selected or max(usable, key=lambda score: score.total, default=None)
        return replace(
            decision,
            winner=(decision.winner if selected and decision.winner and
                    selected.candidate.candidate_id == decision.winner.candidate_id
                    else selected.candidate if selected else None),
            selection_reason="grounded_observed_answer_domain",
            selected_proposal_ids=(selected.candidate.proposal.proposal_id,) if selected else (),
        )

    def decide(
        self,
        *,
        event_id: str,
        prompt: str,
        focus_concepts: tuple[str, ...],
        candidates: tuple[ResponseCandidate, ...],
        recent_replies: tuple[str, ...],
        profile: ArbitrationProfile,
        structural_weights: Mapping[str, float] | None = None,
        used_fallback: bool = False,
        clarifiable_terms: tuple[str, ...] | None = None,
        waive_floor: str | None = None,
    ) -> ArbitrationDecision:
        unique = self._deduplicate(candidates)
        proposals = {candidate.proposal.proposal_id: candidate.proposal for candidate in unique}
        content_scores = tuple(
            sorted(
                (self._score_content(proposal, profile=profile) for proposal in proposals.values()),
                key=lambda item: (
                    item.total,
                    _stable_number(f"{event_id}|{item.proposal.proposal_id}"),
                ),
                reverse=True,
            )
        )
        selected_proposal_ids = tuple(
            item.proposal.proposal_id for item in content_scores if item.eligible
        )
        scores = tuple(
            self._score(
                candidate,
                clarifiable_terms=clarifiable_terms,
                prompt=prompt,
                focus_concepts=focus_concepts,
                recent_replies=recent_replies,
                profile=profile,
                structural_weights=structural_weights or {},
            )
            # Confidence-only pruning used to hide potentially useful answers
            # before their relevance or actual surface had even been assessed.
            for candidate in unique
        )
        eligible = tuple(item for item in scores if item.eligible)
        admitted = tuple(item for item in eligible if item.admission_score >= self.minimum_score)
        if waive_floor and not admitted:
            # Inner failure of a turn that is not an attack (4.44): the floor ranks several
            # answers, it does not turn the only honest ones into silence. The second pass of
            # a failure («repair») competes with nothing but the silence the failure would have
            # caused; otherwise only the honest limit is let through (learned wording feedback
            # still ranks the eligible ones).
            from debilgi.config import thought_asking_enabled

            admitted = eligible if waive_floor == "repair" else tuple(
                item for item in eligible
                if item.candidate.metadata.get("communicative_status") == "express_limit"
                # (asking) nor does it silence what was found out for the one who asked
                or thought_asking_enabled()
                and item.candidate.metadata.get("derivation") in {
                    "infer_on_records", "show_place"}
                and item.candidate.text not in recent_replies)
        sleep_trial = any(s.candidate.metadata.get("reader_checked")
                          and (s.candidate.metadata.get("sleep_hypothesis_id")
                               and (s.candidate.metadata.get("sleep_opinion") or
                                    s.candidate.metadata.get("repair_unbound_reference"))
                               or s.candidate.metadata.get("supposition_licensed")
                               or s.candidate.metadata.get("opinion_licensed")
                               or s.candidate.metadata.get("curiosity_licensed")
                               or s.candidate.metadata.get("fantasy_licensed"))
                          for s in admitted)
        neutral = _neutral_siblings(admitted)
        from debilgi.config import thought_satiation_enabled

        satiated = thought_satiation_enabled()
        winner_score = max(
            admitted,
            key=lambda item: (
                # Preserve competition between different valid answer methods;
                # only a no-answer recovery belongs to a lower priority pool.
                int(item.answer_status != "recovery"),
                # A checked trial may compete with a scoped Unknown on its
                # original hole. Reliable Known never admits a sleep trial.
                int(not sleep_trial or
                    item.candidate.metadata.get("communicative_status") != "express_limit" or
                    item.candidate.metadata.get("repair_unbound_reference", False) or
                    item.candidate.metadata.get("supposition_licensed", False) or
                    item.candidate.metadata.get("opinion_licensed", False) or
                    item.candidate.metadata.get("curiosity_licensed", False)),
                int(not item.spent),
                # The clause skeleton the agent has just used loses to any admitted
                # alternative built differently (a way of not knowing, a guess, a game).
                int(item.construction_repeat < 0.5
                    and not (satiated and _island_guess(item))),
                # The same plan worded with its personal subject behind the verb never beats
                # its neutral wording (the reordering is no way to avoid saying a thing twice).
                int(item.marked_order == 0 or item.candidate.metadata.get(
                    "message_plan_key") not in neutral),
                # What the agent has said less lately (B), not what a hash of the event picks:
                # with a journal the last tie is the wording itself, not a draw.
                -item.boredom,
                item.total,
                _lexical_tie(item),
                _stable_number(f"{event_id}|{item.candidate.candidate_id}"),
            ),
            default=None,
        )
        winner = winner_score.candidate if winner_score is not None else None
        reason = (
            "grounded_answer_then_surface"
            if winner_score is not None and winner_score.answer_status == "grounded_answer"
            else "highest_score"
            if winner is not None
            else "below_minimum_score"
            if eligible
            else "no_eligible_candidates"
        )
        if winner is not None and winner.metadata.get("choice_context", {}).get("enabled"):
            options = [s for s in admitted if s.answer_status == winner_score.answer_status]
            if satiated and not _island_guess(winner_score):
                # (satiation) taste picks among wordings people used so, not a guess of them
                options = [s for s in options if not _island_guess(s)] or options
            chosen, personal = self._deliberate_surface(options, winner, recent_replies)
            winner = replace(chosen, metadata={**chosen.metadata, "surface_choice": personal,
                             "diagnostic": {**chosen.metadata.get("diagnostic", {}),
                                            "surface_choice": personal}})
            reason = "personal_surface_choice"
        return ArbitrationDecision(
            decision_id=f"arbitration:{uuid4()}",
            event_id=event_id,
            winner=winner,
            scores=tuple(sorted(scores, key=lambda item: item.total, reverse=True)),
            profile_id=profile.profile_id,
            weight_version=profile.version,
            minimum_score=self.minimum_score,
            used_fallback=used_fallback,
            selection_reason=reason,
            content_scores=content_scores,
            selected_proposal_ids=selected_proposal_ids,
        )

    @staticmethod
    def _deliberate_surface(options, original, recent):
        """Quality admits surfaces; memory and character choose within that set."""
        from debilgi.language.dialogue_learning import normalized_response

        context = original.metadata.get("choice_context", {})
        traits = context.get("personality", {})
        affect = context.get("affect", {})
        # State determines the preferred utterance length continuously. Exact
        # ties preserve the evidence/activation order, never alphabet or a draw.
        target = traits.get("target_tokens", 12) * (1 + affect.get("state_interest", 0) * .2)
        features = [{**s.features.as_dict(),
                     **({"construction_fatigue": s.construction_fatigue}
                        if s.construction_fatigue else {})} for s in options]
        neutral = _neutral_siblings(options)
        selected = max(range(len(options)), key=lambda i: (
            int(not options[i].spent),
            int(options[i].marked_order == 0 or options[i].candidate.metadata.get(
                "message_plan_key") not in neutral),
            # (Н4, flag only) a skeleton just used tires like a meaning just said; without the
            # flag construction_fatigue is 0 and this is B
            -max(options[i].boredom, options[i].construction_fatigue),
            options[i].total,
            -abs(len(normalized_response(options[i].candidate.text).split()) - target),
            options[i].candidate.metadata.get("meaning_activation", 0.0),
        ))
        chosen = options[selected].candidate
        contributions = [dict(s.weighted_components) for s in options]
        reasons = [{"source": "weighted_features", "criterion": "proportional_preference",
                    "totals": [s.total for s in options], "contributions": contributions}]
        return chosen, {"considered": len(options), "score_first": original.candidate_id,
                        "selected": chosen.candidate_id,
                        "not_first_by_score": chosen.candidate_id != original.candidate_id,
                        "decisive_source": "weighted_features", "reasons": reasons,
                        "features": features, "state_target_words": target,
                        "recent_source": "scoped_delivered_replies" if recent else None}

    @staticmethod
    def _score_content(
        proposal: ContentProposal,
        *,
        profile: ArbitrationProfile,
    ) -> ScoredContentProposal:
        reasons: list[str] = []
        if proposal.applicability is not None and proposal.applicability <= 0.0:
            reasons.append("not_applicable")
        plan = proposal.plan
        response_goal = plan.response_goal or plan.response_act
        if not response_goal.strip():
            reasons.append("missing_response_goal")
        components = {
            "source_confidence": proposal.source_confidence * 1.15,
            "semantic_specificity": min(
                1.0,
                (len(plan.required_facts) * 2 + len(plan.key_points)) / 4.0,
            )
            * 0.85,
            "goal_specificity": float(response_goal not in {"", "statement", "question"}) * 0.55,
            "source_bias": float(
                profile.source_biases.get(
                    proposal.source,
                    DEFAULT_SOURCE_BIASES.get(proposal.source, 0.0),
                )
            ),
        }
        denominator = 3.55
        if proposal.applicability is not None:
            components["applicability"] = proposal.applicability * 1.40
            denominator += 1.40
        total = sum(components.values()) / denominator
        if reasons:
            total = min(total, -10.0)
        return ScoredContentProposal(
            proposal=proposal,
            total=total,
            eligible=not reasons,
            rejection_reasons=tuple(reasons),
            components=MappingProxyType(components),
        )

    def _score(
        self,
        candidate: ResponseCandidate,
        *,
        prompt: str,
        focus_concepts: tuple[str, ...],
        recent_replies: tuple[str, ...],
        profile: ArbitrationProfile,
        structural_weights: Mapping[str, float],
        clarifiable_terms: tuple[str, ...] | None = None,
    ) -> ScoredCandidate:
        reasons = self._hard_rejections(candidate)
        if clarifiable_terms is not None and (
            issue := clarification_rejection(candidate.text, clarifiable_terms)
        ):
            reasons = (*reasons, issue)
        if irrelevant_lexical_question(prompt, candidate.text):
            reasons = (*reasons, "definition_not_required_for_event")
        if unmet := requirement_rejection(prompt, candidate.metadata, text=candidate.text):
            reasons = (*reasons, unmet)
        if issue := _question_response_rejection(candidate):
            reasons = (*reasons, issue)
        features = extract_features(
            candidate,
            prompt=prompt,
            focus_concepts=focus_concepts,
            recent_replies=recent_replies,
        )
        from debilgi.language.communication import (
            CONSTRUCTION_WEIGHED,
            CONSTRUCTION_WEIGHED_STATUSES,
            construction_repetition,
        )

        weighed = (candidate.metadata.get("communicative_status") in CONSTRUCTION_WEIGHED
                   or candidate.metadata.get("epistemic_status") in CONSTRUCTION_WEIGHED_STATUSES)
        construction_repeat = (construction_repetition(candidate.text, recent_replies)
                               if weighed and recent_replies else 0.0)
        if construction_repeat:
            features = replace(features, repetition_penalty=max(
                features.repetition_penalty, _clamp(construction_repeat)))
        components: dict[str, float] = {}
        measured_features = {
            name: value for name, value in features.as_dict().items() if value is not None
        }
        admission_features = measured_features
        from debilgi.language import distributional

        embeddings = distributional.for_guild(profile.guild_id)
        if embeddings is not None and measured_features.get("topic_continuity") is not None:
            # (Н6, flag only) a lemma used like one of the prompt's counts as the same topic,
            # by its cosine; ranking only: admission keeps the exact overlap
            soft = distributional.soft_overlap(
                set(content_lemmas(candidate.text)),
                set(content_lemmas(prompt)) or set(focus_concepts), embeddings)
            if soft > measured_features["topic_continuity"]:
                measured_features = {**measured_features, "topic_continuity": soft}
        from debilgi.config import gain_modulation_enabled

        state = gain_state(candidate) if gain_modulation_enabled() else {}

        def effective(name: str) -> float:
            weight = float(profile.weights.get(name, DEFAULT_WEIGHTS.get(name, 0.0)))
            if state:
                # (Н5) gating: the same weight counts more or less in another state; M=0 → w
                weight *= 1.0 + math.tanh(gain(profile.weights, name, state))
            return weight

        for name, value in measured_features.items():
            assert value is not None
            weight = effective(name)
            components[name] = -weight * value if name in _PENALTY_NAMES else weight * value
        source_bias = float(
            profile.source_biases.get(
                candidate.source,
                DEFAULT_SOURCE_BIASES.get(candidate.source, 0.0),
            )
        )
        components["source_bias"] = source_bias
        maximum = (
            sum(
                effective(name)
                for name in measured_features
                if name not in _PENALTY_NAMES
            )
            + 1.0
        )
        structural_features = structural_response_features(
            prompt=prompt,
            candidate_text=candidate.text,
            source=candidate.source,
            speech_act=candidate.speech_act,
            metadata=candidate.metadata,
        )
        structural_bonus = learned_structural_bonus(
            structural_features,
            structural_weights,
        )
        components["learned_structure"] = structural_bonus * maximum
        total = sum(components.values()) / max(1.0, maximum)
        answer_status = _answer_status(candidate, features, prompt, focus_concepts)
        # Feedback about wording ranks admitted answers, but cannot suppress an
        # otherwise grounded answer or turn lack of an answer into evidence.
        admission_score = total
        if admission_features is not measured_features:
            # (Н6) the similarity bonus ranks, it never admits
            admission_score -= effective("topic_continuity") * (
                measured_features["topic_continuity"] - admission_features["topic_continuity"]
            ) / max(1.0, maximum)
        if answer_status in {"grounded_answer", "dialogue_response", "hypothesis_answer"}:
            stable_weights = {name: DEFAULT_WEIGHTS.get(name, 0.0) for name in admission_features}
            admission_score = sum(
                (-1 if name in _PENALTY_NAMES else 1) * stable_weights[name] * value
                for name, value in admission_features.items()
            ) / max(
                1.0,
                sum(
                    weight for name, weight in stable_weights.items() if name not in _PENALTY_NAMES
                ),
            )
        bored = candidate.metadata.get("boredom")
        if reasons:
            total = min(total, -10.0)
            admission_score = min(admission_score, -10.0)
        return ScoredCandidate(
            candidate=candidate,
            features=features,
            weighted_components=MappingProxyType(components),
            total=total,
            eligible=not reasons,
            rejection_reasons=reasons,
            admission_score=admission_score,
            answer_status=answer_status,
            construction_repeat=construction_repeat,
            marked_order=_marked_order(candidate),
            boredom=float(bored.get("value", 0.0)) if isinstance(bored, Mapping) else 0.0,
            spent=bool(bored.get("spent")) if isinstance(bored, Mapping) else False,
            construction_fatigue=float(bored.get("construction") or 0.0)
            if isinstance(bored, Mapping) else 0.0,
            gain_state=MappingProxyType(state),
        )

    @staticmethod
    def _hard_rejections(candidate: ResponseCandidate) -> tuple[str, ...]:
        reasons: list[str] = []
        if candidate.proposal.applicability is not None and candidate.proposal.applicability <= 0.0:
            reasons.append("not_applicable")
        text = candidate.text.strip()
        normalized = text.casefold()
        if not text:
            reasons.append("empty")
        if _TECHNICAL_RE.search(text):
            reasons.append("technical_token")
        if internal_surface_reason(normalized) is not None:
            reasons.append("internal_diagnostic_leak")
        from debilgi.language.dialogue_learning import observed_reaction_binding

        # (whole lines in quotes are cited: how they are put together is not the agent's)
        own = re.sub(r"«[^«»]*\s[^«»]*[.?!][^«»]*»", "«…»", text)
        surface = evaluate_surface(own, dialogue_act=bool(observed_reaction_binding(
            str(candidate.metadata.get("focused_request", "")), text, candidate.metadata,
        )), own_phrases=_own_phrases(candidate.metadata.get("premises", ())))
        researched_fact_surface = bool(
            candidate.metadata.get("foreground_research") is True
            and candidate.metadata.get("allow_rough_surface") is not True
            and candidate.required_facts
            and all(_covers_fact(text, fact) for fact in candidate.required_facts)
        )
        reasons.extend(
            f"surface:{issue}"
            for issue in surface.hard_issues
            if not (
                (researched_fact_surface and issue == "unexpected_valency_role")
                # (asking) a told line given back word for word: how it is said is not the agent's
                or _is_their_line(candidate.metadata)
                # («Какой день после вторника?» — «Среда.»: what was asked for, and it alone)
                # nor is a line shown just as it stands judged by which doing takes what
                or (issue in _AS_IT_STANDS and _in_signs(
                    (candidate.metadata.get("message_plan") or {}).get("claim") or {}))
                # (answer on records) «брат подруги Иры»: whose someone is, which the older
                # reader takes for an object; the thought reader read the answer back as planned
                or (candidate.metadata.get("thought_read_back") is True
                    and issue == "unexpected_valency_role")
                or (
                    candidate.metadata.get("allow_rough_surface") is True
                    and candidate.metadata.get("locally_composed") is True
                    and issue in COMPOSED_SURFACE_SOFT_ISSUES
                )
            )
        )
        explicit_rejection = candidate.metadata.get("hard_rejection")
        if isinstance(explicit_rejection, str) and explicit_rejection:
            reasons.append(explicit_rejection)
        task_progress = candidate.metadata.get("dialogue_task_progress")
        if (
            candidate.metadata.get("dialogue_task_required") is True
            and isinstance(task_progress, int | float)
            and not isinstance(task_progress, bool)
            and float(task_progress) < 0.45
        ):
            reasons.append("dialogue_task_not_advanced")
        for fact in candidate.required_facts:
            if not _covers_fact(text, fact):
                reasons.append(f"missing_required_fact:{_fact_key(fact)}")
        return tuple(dict.fromkeys(reasons))

    @staticmethod
    def _deduplicate(
        candidates: tuple[ResponseCandidate, ...],
    ) -> tuple[ResponseCandidate, ...]:
        # Equal wording does not imply equal provenance. Keep a checked
        # meaning plan over an unverified surface with a higher self-score.
        def provenance(item: ResponseCandidate) -> tuple[bool, float]:
            return (
                bool(
                    item.metadata.get("reader_checked")
                    and item.metadata.get("thought_before_surface")
                    and item.metadata.get("message_plan")
                ),
                item.source_confidence,
            )

        by_text: dict[str, ResponseCandidate] = {}
        for candidate in candidates:
            key = " ".join(candidate.text.casefold().split())
            current = by_text.get(key)
            candidate_rejected = bool(ResponseArbitrator._hard_rejections(candidate))
            current_rejected = (
                bool(ResponseArbitrator._hard_rejections(current)) if current is not None else True
            )
            if (
                current is None
                or (current_rejected and not candidate_rejected)
                or (
                    current_rejected == candidate_rejected
                    and provenance(candidate) > provenance(current)
                )
            ):
                by_text[key] = candidate
        return tuple(by_text.values())


def extract_features(
    candidate: ResponseCandidate,
    *,
    prompt: str,
    focus_concepts: tuple[str, ...],
    recent_replies: tuple[str, ...],
) -> CandidateFeatures:
    text = candidate.text
    prompt_terms = set(content_lemmas(prompt))
    candidate_terms = set(content_lemmas(text))
    focus_terms = set(focus_concepts)
    active_terms = prompt_terms | focus_terms
    measured_relevance = candidate.metadata.get("context_relevance")
    measured_applicability = candidate.metadata.get("applicability")
    applicability = (
        float(measured_applicability)
        if isinstance(measured_applicability, int | float)
        and not isinstance(measured_applicability, bool)
        else None
    )
    measured_binding = candidate.metadata.get("reply_binding")
    reply_binding = (
        float(measured_binding)
        if isinstance(measured_binding, int | float) and not isinstance(measured_binding, bool)
        else None
    )
    context_relevance = (
        float(measured_relevance)
        if isinstance(measured_relevance, int | float) and not isinstance(measured_relevance, bool)
        else _overlap(candidate_terms, active_terms)
    )
    dialogue_binding = _dialogue_binding(candidate, prompt)
    context_relevance = max(context_relevance, dialogue_binding)
    topic_continuity = _overlap(candidate_terms, prompt_terms or focus_terms)
    covered = sum(_covers_fact(text, fact) for fact in candidate.required_facts)
    covered += sum(_covers_key_point(text, point) for point in candidate.key_points)
    required_count = len(candidate.required_facts) + len(candidate.key_points)
    plan_coverage = covered / required_count if required_count else context_relevance
    required_terms = {
        term for fact in candidate.required_facts for term in content_lemmas(fact.text)
    }
    fact_grounding = _overlap(candidate_terms, required_terms) if required_terms else None
    tokens = tokenize(text)
    words = tuple(token for token in tokens if token[:1].isalnum())
    from debilgi.language.dialogue_learning import observed_reaction_binding

    surface = evaluate_surface(text, dialogue_act=bool(observed_reaction_binding(
        prompt, text, candidate.metadata,
    )), own_phrases=_own_phrases(candidate.metadata.get("premises", ())))
    order = tuple(candidate.metadata.get("role_order", ()))
    # Default Russian declarative order. A learned n-gram cannot turn the
    # marked final-subject order into perfect neutral grammar.
    marked_order = _marked_order(candidate)
    grammar_fit = surface.score * (1 - .25 * marked_order)
    specificity = min(1.0, len(candidate_terms) / 6.0)
    target_length = 16
    length_fit = 1.0 - min(1.0, abs(len(words) - target_length) / target_length)
    from debilgi.language.dialogue_learning import response_repetition, response_similarity

    recent_similarity = response_similarity(text, recent_replies)
    non_repetition = 1.0 - recent_similarity
    speech_act_fit = _speech_act_fit(candidate.speech_act, text)
    speech_act_fit = max(speech_act_fit, dialogue_binding)
    uncertainty_words = set(word.casefold() for word in words) & _UNCERTAINTY_MARKERS
    if any(
        len(pair) == 2 and (pair[0] == "operator" or tuple(pair) == ("kind", "fantasy"))
        for pair in (candidate.metadata.get("message_plan") or {}).get("hypothesis") or ()
    ):
        # The hedge is the plan's epistemic operator, not a word of the claim: a negated
        # and an affirmed guess are equally hedged ("не" alone is not uncertainty).
        uncertainty_words = {"operator"}
    from debilgi.config import thought_habits_enabled

    if (thought_habits_enabled()
            and ((candidate.metadata.get("message_plan") or {}).get("claim") or {}).get("negated")):
        # (habits) «Ты не играешь в доту?»: the «не» is the negation the plan itself carries,
        # the thought being asked about, not a hedge on it
        uncertainty_words -= {"не"}
    uncertainty_calibration = (
        1.0
        if candidate.source_confidence >= 0.70 and not uncertainty_words
        else 1.0
        if candidate.source_confidence < 0.70 and uncertainty_words
        else 0.55
    )
    truth_grounding = _metadata_score(candidate, "truth_grounding", fact_grounding)
    stance_consistency = _metadata_score(candidate, "stance_consistency", None)
    message_plan = candidate.metadata.get("message_plan") or {}
    claim = message_plan.get("claim", {})
    required_roles = {"predicate", *(d["role"] for d in claim.get("dependencies", ()))}
    frame_fit = (dialogue_binding if claim.get("predicate_class") == "dialogue_act" else
                 len(set(order) & required_roles) / len(required_roles)
                 if claim and order else grammar_fit)
    semantic_frame_fit = _metadata_score(candidate, "semantic_frame_fit", frame_fit)
    social_coherence = _metadata_score(candidate, "social_coherence", None)
    prompt_similarity = SequenceMatcher(None, " ".join(tokenize(prompt)), " ".join(tokens)).ratio()
    prompt_echo_penalty = max(0.0, (prompt_similarity - 0.62) / 0.38)
    reference_copy_penalty = _metadata_score(candidate, "reference_copy_penalty", 0.0)
    retrieval_dump_penalty = (
        min(1.0, max(0, len(words) - 48) / 64.0)
        if candidate.source in {"exact_archive", "lexical_reference", "knowledge_retrieval"}
        else 0.0
    )
    repetition_penalty = response_repetition(text, recent_replies)
    in_signs = _in_signs(claim)
    # (a line of signs says the same letter over and over and is as long as what it shows: that
    # is no poor wording)
    intra_phrase_repetition = 0.0 if in_signs else 1.0 - len(set(words)) / max(1, len(words))
    soft_surface = bool(
        candidate.metadata.get("allow_rough_surface") is True
        and candidate.metadata.get("locally_composed") is True
        and surface.hard_issues
        and not (set(surface.hard_issues) - COMPOSED_SURFACE_SOFT_ISSUES)
    )
    broken_surface_penalty = 0.15 if soft_surface else float(bool(
        set(surface.hard_issues) - (_AS_IT_STANDS if in_signs else set())))
    broken_surface_penalty = max(broken_surface_penalty, .25 * marked_order)
    context = candidate.metadata.get("choice_context", {})
    traits, affect = context.get("personality", {}), context.get("affect", {})
    personal = bool(context.get("enabled"))
    valence = .72 * affect.get("emotion_valence", 0) + .28 * affect.get("mood_valence", 0)
    warmth = traits.get("warmth", traits.get("sociability", .5)) - .5 + .5 * valence
    expression = traits.get("expressiveness", .5) - .5 + .2 * affect.get("emotion_arousal", 0)
    brevity = .5 - traits.get("patience", .5) - valence * .25
    return CandidateFeatures(
        intra_phrase_repetition=intra_phrase_repetition,
        meaning_activation=(_metadata_score(candidate, "meaning_activation", None)
                            if personal else None),
        meaning_preference=(_metadata_score(candidate, "meaning_preference", None)
                            if personal else None),
        personal_warmth=(.5 + warmth * (1 if ")" in text else -1) / 2) if personal else None,
        personal_expressiveness=(
            .5 + expression * (1 if "!" in text else -1) / 2) if personal else None,
        personal_brevity=(.5 + brevity * (1 - len(words) / 24) / 2) if personal else None,
        applicability=_clamp(applicability) if applicability is not None else None,
        context_relevance=_clamp(context_relevance),
        source_confidence=candidate.source_confidence,
        reply_binding=_clamp(reply_binding) if reply_binding is not None else None,
        speech_act_fit=_clamp(speech_act_fit),
        plan_coverage=_clamp(plan_coverage),
        fact_grounding=_clamp(fact_grounding) if fact_grounding is not None else None,
        topic_continuity=_clamp(topic_continuity),
        grammar_fit=_clamp(grammar_fit),
        specificity=_clamp(specificity),
        length_fit=1.0 if in_signs else _clamp(length_fit),
        non_repetition=_clamp(non_repetition),
        uncertainty_calibration=_clamp(uncertainty_calibration),
        truth_grounding=_clamp(truth_grounding) if truth_grounding is not None else None,
        stance_consistency=(_clamp(stance_consistency) if stance_consistency is not None else None),
        semantic_frame_fit=_clamp(semantic_frame_fit),
        social_coherence=_clamp(social_coherence) if social_coherence is not None else None,
        prompt_echo_penalty=_clamp(prompt_echo_penalty),
        reference_copy_penalty=_clamp(reference_copy_penalty),
        retrieval_dump_penalty=_clamp(retrieval_dump_penalty),
        repetition_penalty=_clamp(repetition_penalty),
        broken_surface_penalty=_clamp(broken_surface_penalty),
    )


def _marked_order(candidate) -> float:
    """How far a personal subject (я/ты/мы/вы) is moved behind its predicate (0 = neutral order)."""
    order = tuple(candidate.metadata.get("role_order", ()))
    if "subject" not in order or "predicate" not in order or (
            order.index("subject") < order.index("predicate")):
        return 0.0
    from debilgi.config import thought_order_enabled

    claim = (candidate.metadata.get("message_plan") or {}).get("claim") or {}
    if thought_order_enabled() and claim.get("clause_kind") == "statement":
        # (order) a statement with any subject behind its verb: «Пьёт Маша кофе.» is the same
        # thing as «Маша пьёт кофе.», moved only to look new
        return order.index("subject") / max(1, len(order) - 1)
    parsed = analyze_structured_utterance(candidate.text)
    personal = any(parsed.tokens[i].lemma in {"я", "ты", "мы", "вы"}
                   for c in parsed.clauses for i in c.subject_indices)
    return order.index("subject") / max(1, len(order) - 1) if personal else 0.0


def _neutral_siblings(scored) -> set:
    """Plans that were also worded in the neutral order: their marked variants are not needed."""
    return {s.candidate.metadata.get("message_plan_key") for s in scored if s.marked_order == 0}


def _answer_status(
    candidate: ResponseCandidate,
    features: CandidateFeatures,
    prompt: str,
    focus_concepts: tuple[str, ...],
) -> str:
    metadata = candidate.metadata
    if (
        candidate.source in {"fallback", "semantic_recovery"}
        or metadata.get("semantic_recovery") is True
    ):
        return "recovery"
    if metadata.get("epistemic_status") == "fantasy" and metadata.get("locally_composed"):
        return "fantasy_answer"  # play is never a dialogue act, a grounded answer or a hypothesis
    if _dialogue_binding(candidate, prompt) > 0.0:
        return "dialogue_response"
    composed = bool(
        metadata.get("locally_composed")
        or (
            metadata.get("authored_reply_template") is False
            and (metadata.get("role_order") or metadata.get("proposition_count"))
        )
    )
    evidence = bool(
        candidate.required_facts
        or any(
            metadata.get(key)
            for key in (
                "reasoning_evidence",
                "position_evidence",
                "used_evidence",
                "causal_path",
            )
        )
    )
    # Binding is checked against actual words too; a producer's numerical
    # confidence alone cannot make "I analyze context" answer any topic.
    topics = set(content_lemmas(prompt)) | set(focus_concepts)
    bound = bool(topics & set(content_lemmas(candidate.text)))
    if not bound:
        bound = bool(
            metadata.get("answer_slot")
            and features.semantic_frame_fit >= 0.8
            and metadata.get("obligation_fit", 0.0) >= 0.8
        )
    if (
        composed
        and evidence
        and bound
        and not metadata.get("response_signal_mismatch")
        and metadata.get("semantic_scaffold") is not True
    ):
        return ("hypothesis_answer" if (metadata.get("sleep_hypothesis_id") or
                                        metadata.get("supposition_licensed")) and
                metadata.get("epistemic_status") == "hypothesis" else "grounded_answer")
    return "candidate"


def _dialogue_binding(candidate: ResponseCandidate, prompt: str) -> float:
    """Measure an independently composed plan, without prescribing its move.

    A producer's name or a known move label cannot earn admission. The same
    checks apply to new plans and new predicates. Questions requesting facts
    still require answer evidence rather than conversational appropriateness.
    """
    from debilgi.language.dialogue_learning import observed_reaction_binding

    metadata = candidate.metadata
    if binding := observed_reaction_binding(prompt, candidate.text, metadata):
        return binding
    plan = metadata.get("message_plan")
    if (
        not isinstance(plan, Mapping)
        or metadata.get("reader_checked") is not True
        or metadata.get("locally_composed") is not True
        or not metadata.get("reasoning_evidence")
        or metadata.get("response_signal_mismatch")
        or metadata.get("semantic_recovery")
        or metadata.get("hard_rejection")
        or metadata.get("communicative_status") == "express_limit"
    ):
        return 0.0
    goal, claim = plan.get("goal"), plan.get("claim")
    if not isinstance(goal, Mapping) or not isinstance(claim, Mapping):
        return 0.0
    if goal.get("kind") != "respond" or not claim.get("evidence"):
        return 0.0
    if any(c.clause_kind == "question" for c in analyze_structured_utterance(prompt).clauses):
        return 0.0
    fit = metadata.get("obligation_fit")
    return _clamp(float(fit)) if isinstance(fit, int | float) and not isinstance(fit, bool) else 0.0


def _speech_act_fit(speech_act: str, text: str) -> float:
    is_question = text.rstrip().endswith("?")
    if speech_act in {"clarifying_question", "question", "invite_continuation"}:
        return 1.0 if is_question else 0.25
    return 0.85 if not is_question else 0.55


def _question_response_rejection(
    candidate: ResponseCandidate,
) -> str | None:
    if not candidate.text.rstrip().endswith("?"):
        return None
    response_move = candidate.metadata.get("response_move")
    from debilgi.language import because
    from debilgi.language.dialogue_learning import observed_reaction_binding

    if observed_reaction_binding(
        str(candidate.metadata.get("focused_request", "")), candidate.text, candidate.metadata,
    ):
        return None
    genuine_clarification = bool(
        candidate.metadata.get("genuine_clarification")
        or candidate.metadata.get("curiosity_licensed")
        or candidate.metadata.get("unresolved_reference")
        or response_move in {
            "clarify_reference",
            "clarify_intended_meaning",
            "request_required_argument",
        }
    )
    if genuine_clarification:
        return None
    claim = (candidate.metadata.get("message_plan") or {}).get("claim") or {}
    if any(str(e).startswith("written:") for e in claim.get("evidence") or ()):
        return None  # («a = ?»: what is still to be told to work it out)
    if any(str(e).startswith("sense_open:") for e in claim.get("evidence") or ()):
        return None  # («Наверное, Рекс зверь. Рекс из вашей группы?»: what the answer hangs on)
    if because.asked_in(candidate.metadata):
        return None  # («Я не знаю, почему он молчит. Может, потому что он устал?»)
    required = candidate.metadata.get("required_response_act")
    if required in {"answer", "repair"}:
        return "question_does_not_fulfill_answer_or_repair"
    return None


_AS_IT_STANDS = frozenset({"nominal_fragment", "unexpected_valency_role"})


def _in_signs(claim) -> bool:
    """The thought is what is to be shown, just as it stands."""
    return any(((d.get("argument") or {}).get("head") or {}).get("part_of_speech") == "as_said"
               for d in claim.get("dependencies", ()))


def _is_their_line(metadata) -> bool:
    return any((p.get("kind") if isinstance(p, dict) else getattr(p, "kind", None)) == "told_line"
               for p in metadata.get("premises") or ())


def _metadata_score(
    candidate: ResponseCandidate,
    name: str,
    default: float | None,
) -> float | None:
    value = candidate.metadata.get(name)
    return (
        float(value) if isinstance(value, int | float) and not isinstance(value, bool) else default
    )


def _covers_fact(text: str, fact: StructuredFact) -> bool:
    return covers_structured_fact(text, fact)


def _covers_key_point(text: str, point: str) -> bool:
    point_terms = set(content_lemmas(point))
    if not point_terms:
        return False
    text_terms = set(content_lemmas(text))
    return len(text_terms & point_terms) / len(point_terms) >= 0.72


def _fact_key(fact: StructuredFact) -> str:
    return hashlib.sha256(fact.text.encode("utf-8")).hexdigest()[:10]


def _overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / max(1, len(left | right))


def _lexical_tie(item) -> tuple:
    """With a boredom reading the final tie is alphabetical (first wording wins), never a draw."""
    if not isinstance(item.candidate.metadata.get("boredom"), Mapping):
        return ()
    return tuple(-ord(ch) for ch in item.candidate.text)


def _stable_number(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _island_guess(score) -> bool:
    """A wording that puts a person's verb into a slot people here never used it with: a guess
    of the word islands (``DEBILGI_THOUGHT_ISLANDS``)."""
    check = (score.candidate.metadata.get("diagnostic") or {}).get("reverse_check") or {}
    return bool(check.get("island_guess"))
