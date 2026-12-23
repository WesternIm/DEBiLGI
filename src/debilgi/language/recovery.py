"""Minimal recovery surfaces for failures that cannot be reasoned through.

Content answers do not belong here.  Identity, self-state, capability,
relation, causal and lexical questions are handled by their semantic
reasoners.  This module retains only social protocol, explicit repair and
terminal lookup-failure language.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from debilgi.language.abbreviations import (
    is_abbreviation_candidate,
    normalize_abbreviation,
)
from debilgi.language.lexicon import WordAnalysis
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.tokenizer import tokenize
from debilgi.social.signals import APPROVAL, DISAPPROVAL

_WELLBEING_RE = re.compile(
    r"^(?:ну\s+)?(?:а\s+)?(?:как\s+(?:у\s+тебя\s+)?дела|как\s+ты|"
    r"как\s+жизнь|что\s+нового)[?!.…]*$",
    re.IGNORECASE,
)
_THANKS = frozenset({"спасибо", "благодарю", "пасиб", "спс"})
_CLARIFICATION_RE = re.compile(
    r"^(?:а\s+)?(?:чего|чё|че|что|в\s*смысле)(?:\s+(?:бля|блин|нахуй))?[?!.…]*[)\]]*$",
    re.IGNORECASE,
)
_ATTENTION_CALL_RE = re.compile(
    r"^(?:а+у+|ал+о+|ал+е+|эй+)[?!.…]*$",
    re.IGNORECASE,
)
_DIFFICULT_TO_EXPLAIN_RE = re.compile(
    r"^(?:это\s+)?(?:очень\s+)?сложно\s+(?:объяснить|описать|сказать)[?!.…]*$",
    re.IGNORECASE,
)
_DO_NOT_LAUGH_RE = re.compile(r"^не\s+смейся[?!.…]*$", re.IGNORECASE)
_SECOND_PERSON_PREDICATE_RE = re.compile(
    r"^ты\s+(?:(?:ведь|что)\s+)?(?P<negation>не\s+)?"
    r"(?P<trait>[а-яёa-z-]{2,40})(?:\s+теперь)?"
    r"(?:\s+что[\s-]*ли)?[?!.…]*$",
    re.IGNORECASE,
)
_REVERSED_SECOND_PERSON_PREDICATE_RE = re.compile(
    r"^(?P<trait>[а-яёa-z][а-яёa-z0-9_-]{1,47})\s+(?:это\s+)?ты[?!.…]*$",
    re.IGNORECASE,
)
_IMPLIED_SECOND_PERSON_PREDICATE_RE = re.compile(
    r"^(?P<trait>[а-яёa-z-]{3,40})(?:\s+что[\s-]*ли)?[?!.…]*$",
    re.IGNORECASE,
)
_SEMANTIC_SELF_STATE_TRAITS = frozenset(
    {"осознанный", "сознательный"}
)
_IDENTITY_QUESTION_RE = re.compile(
    r"^(?:а\s+)?(?:имя\s+какое\s+у\s+тебя|какое\s+у\s+тебя\s+имя|"
    r"как\s+тебя\s+зовут|у\s+тебя\s+есть\s+имя|кто\s+ты|"
    r"кем\s+ты\s+себя\s+считаешь|какой\s+у\s+тебя\s+ник|"
    r"твой\s+ник\s+какой|кто\s+я|как\s+меня\s+зовут|"
    r"какой\s+у\s+меня\s+ник|кто\s+тебе\s+пишет)[?!.…]*$",
    re.IGNORECASE,
)
_LEXICAL_LOOKUP_RE = re.compile(
    r"\b(?:значение\s+слова|что\s+(?:такое|значит|означает)"
    r"(?:\s+слово)?)\s+[«\"']?((?:[A-Za-zА-Яа-яЁё]\.){2,}|"
    r"[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё0-9_-]{1,47})",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RecoveryEvidence:
    prompt: str
    analyses: tuple[WordAnalysis, ...] = ()
    facts: tuple[str, ...] = ()
    similar_words: tuple[tuple[str, tuple[str, ...]], ...] = ()
    context_messages: tuple[str, ...] = ()


def lexical_lookup_target(prompt: str) -> str | None:
    """Extract the lexical subject of an explicit definition request."""

    match = _LEXICAL_LOOKUP_RE.search(prompt)
    if match is None:
        return None
    target = match.group(1)
    return (
        normalize_abbreviation(target)
        if is_abbreviation_candidate(target)
        else target.casefold().replace("ё", "е")
    )


def is_social_routine(prompt: str) -> bool:
    """Identify only acts whose response is genuinely conventional."""

    normalized = _normalized(prompt)
    words = _words(normalized)
    return bool(
        _WELLBEING_RE.fullmatch(normalized)
        or _ATTENTION_CALL_RE.fullmatch(normalized)
        or _CLARIFICATION_RE.fullmatch(normalized)
        or _DIFFICULT_TO_EXPLAIN_RE.fullmatch(normalized)
        or _DO_NOT_LAUGH_RE.fullmatch(normalized)
        or (
            (predicate := _SECOND_PERSON_PREDICATE_RE.fullmatch(normalized))
            is not None
            and not _is_semantic_self_state_trait(predicate.group("trait"))
        )
        or (
            (reversed_predicate := _REVERSED_SECOND_PERSON_PREDICATE_RE.fullmatch(normalized))
            is not None
            and not _is_semantic_self_state_trait(
                reversed_predicate.group("trait")
            )
        )
        or (
            (implied := _IMPLIED_SECOND_PERSON_PREDICATE_RE.fullmatch(normalized))
            is not None
            and _is_implied_second_person_predicate(implied.group("trait"))
        )
        or words & _THANKS
        or (len(words) <= 6 and words & (APPROVAL | DISAPPROVAL))
    )


def is_identity_question(prompt: str) -> bool:
    """Recognize identity prompts without prescribing their answer."""

    return _IDENTITY_QUESTION_RE.fullmatch(_normalized(prompt)) is not None


def _is_implied_second_person_predicate(surface: str) -> bool:
    reading = DEFAULT_MORPHOLOGY.best(surface)
    return bool(
        reading is not None
        and reading.part_of_speech == "verb"
        and reading.person == "second"
    )


def _is_semantic_self_state_trait(surface: str) -> bool:
    reading = DEFAULT_MORPHOLOGY.best(surface)
    lemma = reading.lemma if reading is not None else surface.casefold()
    return lemma in _SEMANTIC_SELF_STATE_TRAITS


def _normalized(prompt: str) -> str:
    return " ".join(prompt.strip().casefold().replace("ё", "е").split())


def _words(normalized: str) -> set[str]:
    return {
        token
        for token in tokenize(normalized)
        if token[:1].isalnum()
    }
