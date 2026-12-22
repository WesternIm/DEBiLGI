"""Learned social strategy over semantic moves, never stored reply wording.

The policy layer decides *what conversational move to make*.  Truth remains a
separate epistemic state and surface realization remains the responsibility of
productive grammar.  Curriculum records therefore contain no example answer
text that could leak back as a canned FAQ response.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass



@dataclass(frozen=True, slots=True)
class SocialPolicy:
    policy_id: str
    prompt_acts: tuple[str, ...]
    response_obligations: tuple[str, ...]
    registers: tuple[str, ...]
    primary_move: str
    alternative_moves: tuple[str, ...] = ()
    forbidden_moves: tuple[str, ...] = ()
    stance_mode: str = "follow_evidence"
    answer_first: bool = False
    reciprocity: float = 0.0
    warmth: float = 0.5
    playfulness: float = 0.0
    truth_priority: float = 1.0
    confidence: float = 0.8
    source: str = "curriculum"

    def as_payload(self) -> dict[str, object]:
        return {
            "policy_id": self.policy_id,
            "prompt_acts": list(self.prompt_acts),
            "response_obligations": list(self.response_obligations),
            "registers": list(self.registers),
            "primary_move": self.primary_move,
            "alternative_moves": list(self.alternative_moves),
            "forbidden_moves": list(self.forbidden_moves),
            "stance_mode": self.stance_mode,
            "answer_first": self.answer_first,
            "reciprocity": self.reciprocity,
            "warmth": self.warmth,
            "playfulness": self.playfulness,
            "truth_priority": self.truth_priority,
            "confidence": self.confidence,
            "source": self.source,
        }

    @classmethod
    def from_payload(cls, value: object) -> SocialPolicy | None:
        if not isinstance(value, Mapping):
            return None
        policy_id = _token(value.get("policy_id"))
        primary_move = _token(value.get("primary_move"))
        prompt_acts = _tokens(value.get("prompt_acts"))
        obligations = _tokens(value.get("response_obligations"))
        if not policy_id or not primary_move or (not prompt_acts and not obligations):
            return None
        return cls(
            policy_id=policy_id,
            prompt_acts=prompt_acts,
            response_obligations=obligations,
            registers=_tokens(value.get("registers")) or ("any",),
            primary_move=primary_move,
            alternative_moves=_tokens(value.get("alternative_moves")),
            forbidden_moves=_tokens(value.get("forbidden_moves")),
            stance_mode=_token(value.get("stance_mode")) or "follow_evidence",
            answer_first=bool(value.get("answer_first", False)),
            reciprocity=_number(value.get("reciprocity"), 0.0),
            warmth=_number(value.get("warmth"), 0.5),
            playfulness=_number(value.get("playfulness"), 0.0),
            truth_priority=_number(value.get("truth_priority"), 1.0),
            confidence=_number(value.get("confidence"), 0.7),
            source=_token(value.get("source")) or "learned",
        )


@dataclass(frozen=True, slots=True)
class EpistemicAssessment:
    status: str
    confidence: float
    evidence: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CommunicativeIntention:
    primary_move: str
    allowed_moves: tuple[str, ...]
    forbidden_moves: tuple[str, ...]
    stance_mode: str
    answer_first: bool
    reciprocity: float
    warmth: float
    playfulness: float
    truth_priority: float
    epistemic: EpistemicAssessment
    matched_policy_ids: tuple[str, ...]
    confidence: float


# Contrastive curriculum: each record says which *move* should win and which
# common failure modes should lose.  There are deliberately no reply strings.
SOCIAL_POLICY_CURRICULUM: tuple[SocialPolicy, ...] = (
    SocialPolicy(
        "direct_question_answer_first",
        ("information_question", "relation_question", "self_state_question"),
        ("answer_question", "resolve_relation", "resolve_self_state"),
        ("any",),
        "answer",
        ("qualify", "explain", "reciprocate"),
        ("define_isolated_word", "meta_diagnostic", "echo_prompt", "evade"),
        answer_first=True,
        reciprocity=0.25,
        warmth=0.45,
        confidence=0.96,
    ),
    SocialPolicy(
        "choice_requires_position",
        ("alternative_choice", "alternative_comparison"),
        ("select_or_compare",),
        ("any",),
        "select",
        ("compare", "explain"),
        ("define_isolated_word", "ask_what_is_needed", "evade"),
        answer_first=True,
        confidence=0.96,
    ),
    SocialPolicy(
        "opinion_request_requires_owned_position",
        ("opinion_question",),
        ("express_position",),
        ("any",),
        "state_position",
        ("answer", "qualify", "explain_position"),
        ("define_isolated_word", "meta_diagnostic", "evade"),
        stance_mode="own_position",
        answer_first=True,
        confidence=0.97,
    ),
    SocialPolicy(
        "praise_is_social_not_lexical",
        ("positive_evaluation",),
        ("acknowledge_evaluation",),
        ("any",),
        "acknowledge",
        ("reciprocate", "continue_topic"),
        ("define_isolated_word", "analyze_speaker", "meta_diagnostic"),
        stance_mode="acknowledge_without_truth_claim",
        warmth=0.82,
        playfulness=0.35,
        confidence=0.94,
    ),
    SocialPolicy(
        "negative_feedback_targets_the_failed_answer",
        ("negative_evaluation",),
        ("address_negative_evaluation",),
        ("any",),
        "targeted_repair",
        ("ask_specific_critique", "challenge", "playful_reply"),
        ("define_isolated_word", "analyze_speaker", "generic_apology", "meta_diagnostic"),
        stance_mode="own_position",
        warmth=0.28,
        playfulness=0.25,
        confidence=0.92,
    ),
    SocialPolicy(
        "misunderstanding_repairs_specific_gap",
        ("understanding_failure_report",),
        ("repair_understanding",),
        ("any",),
        "targeted_repair",
        ("clarify_reference", "restate_reasoning"),
        ("generic_fallback", "narrate_failure", "repeat_same_answer"),
        stance_mode="revise_if_needed",
        answer_first=True,
        confidence=0.95,
    ),
    SocialPolicy(
        "understanding_challenge_gets_acknowledgement",
        ("understanding_challenge",),
        ("acknowledge_understanding",),
        ("any",),
        "acknowledge",
        ("continue_topic", "playful_reply"),
        ("state_unknown", "define_isolated_word", "meta_diagnostic", "evade"),
        stance_mode="own_position",
        answer_first=True,
        warmth=0.58,
        playfulness=0.62,
        confidence=0.97,
    ),
    SocialPolicy(
        "statement_gets_engagement_not_dictionary_dump",
        ("statement",),
        ("continue_topic",),
        ("any",),
        "engage",
        ("state_position", "ask_relevant_followup", "infer_cautiously"),
        ("define_isolated_word", "meta_diagnostic", "echo_prompt"),
        stance_mode="own_position",
        reciprocity=0.35,
        warmth=0.55,
        confidence=0.88,
    ),
    SocialPolicy(
        "fragment_clarifies_reference_not_known_word",
        ("fragment",),
        ("clarify_fragment",),
        ("any",),
        "clarify_reference",
        ("bind_to_previous_turn",),
        ("define_isolated_word", "invent_context", "meta_diagnostic"),
        stance_mode="suspend_judgement",
        confidence=0.90,
    ),
    SocialPolicy(
        "directive_requires_decision",
        ("directive",),
        ("handle_directive",),
        ("any",),
        "decide",
        ("accept", "refuse", "offer_alternative"),
        ("echo_prompt", "meta_diagnostic"),
        stance_mode="own_position",
        answer_first=True,
        confidence=0.90,
    ),
    SocialPolicy(
        "hostile_register_can_be_direct",
        ("negative_evaluation", "statement", "directive"),
        (),
        ("coarse", "hostile", "slang"),
        "engage_directly",
        ("playful_reply", "challenge", "targeted_repair"),
        ("clinical_tone", "analyze_speaker", "generic_apology"),
        stance_mode="own_position",
        warmth=0.18,
        playfulness=0.48,
        confidence=0.82,
    ),
    SocialPolicy(
        "uncertainty_never_becomes_desired_truth",
        ("information_question", "relation_question", "statement"),
        ("answer_question", "resolve_relation", "continue_topic"),
        ("any",),
        "qualify",
        ("seek_evidence", "state_unknown"),
        ("fabricate", "pretend_certainty"),
        stance_mode="follow_evidence",
        truth_priority=1.0,
        confidence=0.98,
    ),
    SocialPolicy(
        "correction_revises_belief",
        ("correction", "negative_evaluation"),
        ("revise_answer", "address_negative_evaluation"),
        ("any",),
        "revise_answer",
        ("acknowledge_correction", "explain_revision"),
        ("defend_obsolete_claim", "repeat_same_answer", "narrate_failure"),
        stance_mode="revise_if_evidence_changes",
        answer_first=True,
        confidence=0.95,
    ),
    SocialPolicy(
        "playful_turn_preserves_topic",
        ("statement", "positive_evaluation", "negative_evaluation"),
        (),
        ("playful",),
        "playful_reply",
        ("continue_topic", "reciprocate"),
        ("literalize_joke", "analyze_speaker", "meta_diagnostic"),
        stance_mode="own_position",
        warmth=0.60,
        playfulness=0.90,
        confidence=0.86,
    ),
)


def _tokens(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(item for raw in value if (item := _token(raw))))


def _token(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().casefold().replace("-", "_")[:80]


def _number(value: object, default: float) -> float:
    try:
        return _clamp(float(value))
    except (TypeError, ValueError):
        return default


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
