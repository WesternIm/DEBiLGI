"""Structural validation for generated response surfaces."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from debilgi.language.grammar import role
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.pragmatics import analyze_pragmatics
from debilgi.language.tokenizer import tokenize
from debilgi.language.valency import assess_predicate_valency, governed_object_case

_INVALID_OPENING = frozenset(".!?…,;:)]}")
_TERMINAL = frozenset(".!?…")
_CONTINUATION_MARKERS = frozenset(
    {"затем", "поэтому", "потом", "следовательно", "причём", "причем"}
)
_CONNECTORS = frozenset(
    {"но", "затем", "потом", "поэтому", "потому"}
)
_SAFE_SHORT_ROLES = frozenset({"interjection", "predicate", "adverb"})
_MALFORMED_PUNCTUATION_RE = re.compile(r"(?:\?\.|!\.|\.\?|\.!|,\.|\.,|;\.|:\.)")
_DOCUMENT_MARKER_RE = re.compile(r"^(?:#{1,6}|[*+-])\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")

# A case ending may be rough while the composed semantic roles remain valid.
COMPOSED_SURFACE_SOFT_ISSUES = frozenset({"governed_case_mismatch"})


@dataclass(frozen=True, slots=True)
class SurfaceCoherence:
    score: float
    hard_issues: tuple[str, ...]
    sentence_completeness: float
    agreement: float

    @property
    def learnable(self) -> bool:
        return not self.hard_issues and self.score >= 0.72


def evaluate_surface(text: str, *, dialogue_act: bool = False,
                     own_phrases: frozenset = frozenset()) -> SurfaceCoherence:
    """Measure readable sentence structure independently of source and topic.

    ``own_phrases`` (``DEBILGI_THOUGHT_HABITS``): (preposition, word) pairs a person said so in
    a thought the text gives back; a form the dictionary does not know for that preposition is
    no error in the person's own words («в доту»).
    """

    stripped = text.strip()
    if not stripped:
        return SurfaceCoherence(0.0, ("empty",), 0.0, 0.0)

    issues: list[str] = []
    if stripped[0] in _INVALID_OPENING:
        issues.append("broken_opening")
    if _MALFORMED_PUNCTUATION_RE.search(stripped):
        issues.append("malformed_punctuation")
    if not _balanced_delimiters(stripped):
        issues.append("unbalanced_delimiters")
    if _DOCUMENT_MARKER_RE.match(stripped):
        issues.append("document_fragment")

    tokens = tokenize(stripped)
    lexical = tuple(token for token in tokens if token[:1].isalnum())
    if not lexical:
        issues.append("no_lexical_content")
    if (tokens and role(tokens[-1]) in {"preposition", "conjunction", "question"}
            and not dialogue_act
            and not (len(tokens) > 1 and tokens[-2] in {"=", "+", "-", "*", "/"})):  # («б = а - в»)
        issues.append("unfinished_ending")

    connector_counts = Counter(
        token.casefold() for token in lexical if token.casefold() in _CONNECTORS
    )
    if len(lexical) <= 14 and any(count >= 2 for count in connector_counts.values()):
        issues.append("repeated_connector")

    # Read the generated sentence back into semantic roles.  Morphological
    # agreement alone cannot notice that an intransitive predicate received a
    # direct object (``поперхнулся мозг``), while reverse valency can.
    from debilgi.config import thought_parts_enabled
    from debilgi.language.structured_utterance import analyze_structured_utterance

    worded = stripped
    if thought_parts_enabled():
        # the «К» of «№ 14-К» is a mark, not the preposition «к»
        from debilgi.language.unread_parts import without_marks

        worded = without_marks(stripped)[0]
    structure = analyze_structured_utterance(worded)
    issues.extend(_morphological_issues(structure, own_phrases))
    for clause in structure.clauses:
        if clause.predicate_index is None:
            continue
        predicate = structure.tokens[clause.predicate_index].lemma
        direct_object_indices = tuple(
            index
            for index in clause.direct_object_indices
            if not _continues_prepositional_complement(structure, clause, index)
            # («работал шахтёром»: that is as whom, and nothing is done to him)
            and {r.case for r in DEFAULT_MORPHOLOGY.parse_word(structure.tokens[index].surface)
                 if r.part_of_speech == "noun"} != {"instrumental"}
        )
        inferred_subject = False
        if (
            predicate.endswith(("ся", "сь"))
            and not clause.subject_indices
            and len(direct_object_indices) == 1
            and direct_object_indices[0] < clause.predicate_index
        ):
            possible_subject = structure.tokens[direct_object_indices[0]]
            subject_features = dict(possible_subject.grammatical_features)
            predicate_features = dict(
                structure.tokens[clause.predicate_index].grammatical_features
            )
            inferred_subject = (
                subject_features.get("case") == "nominative"
                or (
                    subject_features.get("case") == "accusative"
                    and subject_features.get("animacy") == "inanimate"
                )
            ) and all(
                not subject_features.get(feature)
                or not predicate_features.get(feature)
                or subject_features[feature] == predicate_features[feature]
                for feature in ("number", "gender")
            )
            if inferred_subject:
                direct_object_indices = ()
        present_roles = frozenset(
            role_name
            for indices, role_name in (
                (clause.subject_indices or ((-1,) if inferred_subject else ()), "subject"),
                (direct_object_indices, "direct_object"),
                (clause.indirect_object_indices, "indirect_object"),
                (clause.predicate_complement_indices, "predicate_complement"),
                (clause.action_complement_indices, "action_complement"),
            )
            if indices
        )
        if clause.action_complement_indices and direct_object_indices:
            last_action = clause.action_complement_indices[-1]
            if all(index > last_action for index in direct_object_indices):
                present_roles = present_roles - {"direct_object"}
        if predicate in {"мочь", "уметь", "хотеть"} and clause.action_complement_indices:
            last_action = clause.action_complement_indices[-1]
            if clause.indirect_object_indices and all(
                index > last_action for index in clause.indirect_object_indices
            ):
                present_roles = present_roles - {"indirect_object"}
        complement_roles = frozenset(item.role for item in clause.complements)
        valency = assess_predicate_valency(
            predicate,
            present_roles=present_roles,
            complement_roles=complement_roles,
            implicit_subject=clause.implicit_subject is not None,
            imperative=clause.clause_kind == "command",
        )
        if valency.unexpected_roles:
            issues.append("unexpected_valency_role")
        for index in range(clause.token_start, clause.token_end):
            object_token = structure.tokens[index]
            if (
                index != clause.predicate_index
                and
                object_token.part_of_speech == "participle"
                and object_token.lemma.casefold().replace("ё", "е")
                == predicate.casefold().replace("ё", "е")
            ):
                issues.append("predicate_participle_as_object")
        for action_index in clause.action_complement_indices:
            action = structure.tokens[action_index].lemma
            action_objects = tuple(
                index for index in direct_object_indices if index > action_index
            )
            action_valency = assess_predicate_valency(
                action,
                present_roles=frozenset(
                    {
                        "subject",
                        *("direct_object" for _ in action_objects),
                        *("indirect_object" for index in clause.indirect_object_indices
                          if index > action_index),
                        *("predicate_complement" for index in clause.predicate_complement_indices
                          if index > action_index),
                    }
                ),
                implicit_subject=True,
            )
            if action_valency.unexpected_roles or action_valency.missing_roles:
                issues.append("action_complement_valency_mismatch")
        for indices, role_name, default_case in (
            (direct_object_indices, "direct_object", "accusative"),
            (clause.indirect_object_indices, "indirect_object", "dative"),
        ):
            if not indices or role_name in valency.unexpected_roles or any(
                    action < indices[-1] for action in clause.action_complement_indices):
                continue  # («хочет стать врачом»: the second doing has a say in the form)
            expected_case = governed_object_case(predicate, role_name, default_case)
            head = structure.tokens[indices[-1]]
            head_features = dict(head.grammatical_features)
            actual_case = head_features.get("case")
            surface_supports_expected_case = bool(
                expected_case
                and any(
                    reading.features().get("case") == expected_case
                    for reading in DEFAULT_MORPHOLOGY.parse_word(head.surface)
                )
            )
            syncretic_accusative = (
                expected_case == "accusative"
                and (
                    (
                        actual_case == "nominative"
                        and head_features.get("animacy") == "inanimate"
                    )
                    or (
                        actual_case == "genitive"
                        and head_features.get("animacy") == "animate"
                    )
                )
            )
            if (
                valency.profile_source == "lexical_profile"
                and actual_case
                and expected_case
                and actual_case != expected_case
                and not (clause.negated and expected_case == "accusative"
                         and actual_case == "genitive")
                and not syncretic_accusative
                and not surface_supports_expected_case
            ):
                issues.append("governed_case_mismatch")

    sentences = tuple(
        sentence.strip()
        for sentence in _SENTENCE_SPLIT_RE.split(stripped)
        if sentence.strip()
    ) or (stripped,)
    normalized_sentences = tuple(
        " ".join(sentence.casefold().strip(" .!?…").split())
        for sentence in sentences
    )
    if len(set(normalized_sentences)) != len(normalized_sentences):
        issues.append("duplicate_sentence")
    completeness: list[float] = []
    agreement_scores: list[float] = []
    for sentence in sentences:
        words = tuple(token for token in tokenize(sentence) if token[:1].isalnum())
        if not words:
            completeness.append(0.0)
            continue
        readings = tuple(DEFAULT_MORPHOLOGY.best(word) for word in words)
        roles = tuple(role(word) for word in words)
        finite_predicate = any(
            reading is not None
            and (
                reading.part_of_speech == "predicate"
                or (
                    reading.part_of_speech == "verb"
                    and "INFN" not in reading.grammemes
                )
            )
            for reading in readings
        )
        sentence_structure = analyze_structured_utterance(sentence)
        impersonal_infinitive = any(
            clause.predicate_index is not None
            and "INFN"
            in sentence_structure.tokens[clause.predicate_index].grammemes
            and bool(clause.indirect_object_indices)
            for clause in sentence_structure.clauses
        )
        finite_predicate = finite_predicate or impersonal_infinitive
        has_infinitive = any(
            reading is not None and "INFN" in reading.grammemes for reading in readings
        )
        elliptical = (
            "—" in sentence
            or ":" in sentence
            or "question" in roles
            or (len(words) <= 3 and bool(set(roles) & _SAFE_SHORT_ROLES))
            or (len(words) <= 3 and "pronoun" in roles and "adverb" in roles)
            or (len(words) <= 3 and "greeting" in analyze_pragmatics(sentence).functions)
        )
        complete = finite_predicate or elliptical or dialogue_act
        completeness.append(1.0 if complete else 0.45 if len(words) >= 3 else 0.15)

        first = words[0].casefold().replace("ё", "е")
        if first in _CONTINUATION_MARKERS and not finite_predicate:
            issues.append("dangling_continuation")
        if (len(words) == 1 and roles[0] in {"content", "adjective", "preposition"}
                and not dialogue_act
                and not any(unicodedata.category(sign) == "Sm" for sign in sentence)  # («a = ?»)
                and "greeting" not in analyze_pragmatics(sentence).functions):
            issues.append("nominal_fragment")
        if has_infinitive and not finite_predicate and first in _CONTINUATION_MARKERS:
            issues.append("infinitive_fragment")

        agreement_scores.append(DEFAULT_MORPHOLOGY.analyze_sentence(sentence).agreement_score)

    sentence_completeness = sum(completeness) / max(1, len(completeness))
    agreement = sum(agreement_scores) / max(1, len(agreement_scores))
    score = (
        float(stripped[-1] in _TERMINAL) * 0.20
        + float(stripped[0] not in _INVALID_OPENING) * 0.15
        + sentence_completeness * 0.40
        + agreement * 0.25
    )
    unique_issues = tuple(dict.fromkeys(issues))
    if unique_issues:
        score = min(score, 0.20)
    return SurfaceCoherence(
        max(0.0, min(1.0, score)),
        unique_issues,
        sentence_completeness,
        agreement,
    )


def _balanced_delimiters(text: str) -> bool:
    # In chat a closing parenthesis can be an expressive mark. An actual
    # opened parenthesis must still have its closing delimiter.
    if "(" not in text:
        text = re.sub(r"(?<=[\w!?])\)+(?=[\s»\"”.,!?…]|$)", "", text)
    pairs = (("(", ")"), ("[", "]"), ("{", "}"), ("«", "»"))
    return all(text.count(opening) == text.count(closing) for opening, closing in pairs)


def _morphological_issues(structure, own_phrases: frozenset = frozenset()) -> tuple[str, ...]:
    """Check clause-local agreement, accepting genuinely ambiguous word forms.

    A sentence-wide first-noun/first-verb comparison crosses clause boundaries.
    Use the parser's subjects and the dictionary alternatives instead. Unknown
    features are not evidence of a violation.
    """
    issues = []
    for clause in structure.clauses:
        for complement in clause.complements:
            expected = DEFAULT_MORPHOLOGY.expected_cases(
                structure.tokens[complement.preposition_index].surface
            )
            heads = [structure.tokens[i] for i in complement.object_indices
                     if structure.tokens[i].part_of_speech in {"noun", "pronoun"}
                     and i not in clause.subject_indices]
            if not expected or not heads:
                continue
            if (structure.tokens[complement.preposition_index].surface.casefold(),
                    heads[-1].surface.casefold()) in own_phrases:
                continue
            # one word after the preposition in its case is enough: «с кем я живу»
            readings = [DEFAULT_MORPHOLOGY.parse_word(token.surface) for token in structure.tokens[
                complement.preposition_index + 1:max(heads[-1].index + 1,
                                                     complement.preposition_index + 2)]]
            # (a number in figures shows no case: «за 5000 рублей», «на 6 бусин»)
            if (not any(token.surface.isdigit() for token in structure.tokens[
                    complement.preposition_index + 1:heads[-1].index])
                    and any(r.case for r in DEFAULT_MORPHOLOGY.parse_word(heads[-1].surface))
                    and not any(r.case in expected for word in readings for r in word)):
                issues.append("preposition_case_mismatch")
        if clause.predicate_index is None:
            continue
        token = structure.tokens[clause.predicate_index]
        verbs = tuple(
            reading for reading in DEFAULT_MORPHOLOGY.parse_word(token.surface)
            if reading.part_of_speech == "verb" and "INFN" not in reading.grammemes
        )
        if not verbs:
            continue
        words = {t.surface.casefold() for t in
                 structure.tokens[clause.token_start:clause.token_end]}
        if words & {"бы", "б"} and all(v.tense in {"present", "future"} for v in verbs):
            issues.append("conditional_requires_past_or_infinitive")
        if len(clause.subject_indices) != 1 or clause.coordinations:
            continue
        if token.lemma == "звать" and any(v.number == "plural" for v in verbs):
            continue  # «тебя зовут Коля»: those who call are not named, the name is no doer
        subject = structure.tokens[clause.subject_indices[0]]
        before = [t.surface for t in structure.tokens if t.index < subject.index][-2:]
        if len(before) == 2 and before[1].casefold() == "и" and any(
                r.part_of_speech == "noun" and r.case == "nominative"
                for r in DEFAULT_MORPHOLOGY.parse_word(before[0])) and any(
                v.number == "plural" for v in verbs):
            continue  # «…, что Олег и Глеб пьют чай»: it is several who do
        subjects = tuple(
            reading for reading in DEFAULT_MORPHOLOGY.parse_word(subject.surface)
            if reading.case == "nominative" and reading.part_of_speech in {"noun", "pronoun"}
        )
        if not subjects or not any(
                r.is_known for r in DEFAULT_MORPHOLOGY.parse_word(subject.surface)):
            continue  # «Ковальски плавает»: how many a name no dictionary has names is a guess
        for feature in ("number", "person", "gender"):
            def compatible(s, v, feature=feature):
                if feature == "person" and v.tense == "past":
                    return True
                if feature == "gender" and (v.tense != "past" or v.number == "plural"):
                    return True
                left = getattr(s, feature)
                if feature == "person" and s.part_of_speech == "noun":
                    left = "third"
                right = getattr(v, feature)
                return left is None or right is None or left == right
            if not any(compatible(s, v) for s in subjects for v in verbs):
                issues.append(f"subject_verb_{feature}_mismatch")
    return tuple(dict.fromkeys(issues))


def _continues_prepositional_complement(structure, clause, token_index: int) -> bool:
    """Recover a complement head split off by an ambiguous adjective parse."""

    token = structure.tokens[token_index]
    actual_case = dict(token.grammatical_features).get("case")
    if actual_case is None:
        return False
    for complement in clause.complements:
        if not complement.object_indices:
            continue
        tail = max(complement.object_indices)
        if token_index != tail + 1:
            continue
        preposition = structure.tokens[complement.preposition_index].lemma
        expected_cases = DEFAULT_MORPHOLOGY.expected_cases(preposition)
        tail_case = dict(structure.tokens[tail].grammatical_features).get("case")
        if actual_case in expected_cases or (
            tail_case is not None and actual_case == tail_case
        ):
            return True
    return False
