"""Intention-bound semantic plans for the first clarification-only iteration.

The module deliberately contains no Discord or persistence code.  It accepts an
already selected intention, expresses its required meaning as propositions and
lets the existing productive NLG realize that meaning.  It does not select an
intention and does not retrieve an answer from memory.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType


EXPRESS_LACK_OF_UNDERSTANDING = "express_lack_of_understanding"
REQUEST_CLARIFICATION = "request_clarification"

_CLARIFICATION_ALLOWED_LEMMAS = frozenset(
    {
        "быть",
        "в",
        "вы",
        "его",
        "иметь",
        "мочь",
        "мысль",
        "не",
        "непонятно",
        "он",
        "понимать",
        "понять",
        "пояснить",
        "про",
        "разобраться",
        "сообщение",
        "смысл",
        "ты",
        "уточнить",
        "что",
        "это",
        "этот",
        "я",
    }
)
_UNDERSTANDING_LEMMAS = frozenset({"понимать", "понять", "разобраться"})
_CLARIFICATION_LEMMAS = frozenset({"пояснить", "уточнить", "объяснить"})


@dataclass(frozen=True, slots=True)
class Proposition:
    """A wording-independent statement or requested operation."""

    subject: str
    predicate: str
    object: str | None = None
    qualifiers: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class SemanticReplyPlan:
    """Meaning that must survive every surface realization."""

    plan_id: str
    intention_id: str
    speech_act: str
    propositions: tuple[Proposition, ...]
    requested_information: tuple[str, ...]
    target_user_id: int | None
    topic_ids: tuple[str, ...]
    emotional_tone: str | None
    confidence: float
    required_elements: tuple[str, ...]
    optional_elements: tuple[str, ...]
    forbidden_drift_topics: tuple[str, ...]
    supporting_memory_ids: tuple[str, ...]
    causal_hypothesis_ids: tuple[str, ...]
    source_information: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.plan_id or not self.intention_id:
            raise ValueError("semantic reply plan identifiers must not be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("semantic reply plan confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class PlanValidationResult:
    is_valid: bool
    coverage: float
    contradictions: tuple[str, ...]
    missing_elements: tuple[str, ...]
    semantic_drift: tuple[str, ...]
    unsupported_claims: tuple[str, ...]


class ProcessingOutcomeType(StrEnum):
    REPLIED = "replied"
    INTENTIONAL_SILENCE = "intentional_silence"
    FAILED_TO_FORM_INTENTION = "failed_to_form_intention"
    FAILED_TO_FORM_PLAN = "failed_to_form_plan"
    FAILED_TO_REALIZE_LANGUAGE = "failed_to_realize_language"
    VALIDATION_REJECTED = "validation_rejected"
    INTERNAL_EXCEPTION = "internal_exception"


@dataclass(frozen=True, slots=True)
class ProcessingOutcome:
    """Terminal diagnostic state; intention and implementation failures stay distinct."""

    outcome_type: ProcessingOutcomeType
    intention_id: str | None
    reply_plan_id: str | None
    generated_text: str | None
    failure_stage: str | None
    failure_reason: str | None
    was_intentional: bool
    diagnostic_data: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "diagnostic_data",
            MappingProxyType(dict(self.diagnostic_data)),
        )
        if self.was_intentional and self.failure_stage is not None:
            raise ValueError("an intentional outcome cannot have a technical failure stage")
        if self.outcome_type is ProcessingOutcomeType.INTENTIONAL_SILENCE:
            if not self.was_intentional or self.generated_text is not None:
                raise ValueError("intentional silence must be intentional and text-free")
        elif self.was_intentional:
            raise ValueError("technical and replied outcomes cannot be marked intentional")


@dataclass(frozen=True, slots=True)
class ClarificationCandidate:
    text: str
    source: str
    confidence: float
    validation: PlanValidationResult


@dataclass(frozen=True, slots=True)
class SemanticRealizationResult:
    plan: SemanticReplyPlan
    text: str | None
    validation: PlanValidationResult
    candidates: tuple[ClarificationCandidate, ...]
    outcome: ProcessingOutcome
    used_fallback: bool
