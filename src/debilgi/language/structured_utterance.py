"""Shadow structural analysis between word understanding and response planning.

The structures in this module describe meaning-bearing roles.  They do not
render replies and therefore cannot turn a niche case into a hard-coded answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from itertools import pairwise

from debilgi.config import own_word_enabled
from debilgi.language.abbreviations import (
    abbreviation_mentions,
    is_abbreviation_candidate,
    normalize_abbreviation,
)
from debilgi.language.addressing import DEFAULT_ADDRESSING
from debilgi.language.entities import EntityAnalysis, EntityMention
from debilgi.language.function_words import SAYS_WHERE, service_word_reason
from debilgi.language.grammar import role
from debilgi.language.lexicon import WordAnalysis
from debilgi.language.morphology import DEFAULT_MORPHOLOGY, MorphologicalReading
from debilgi.language.own_talk import by_voice
from debilgi.language.pragmatics import analyze_pragmatics
from debilgi.language.syntax_backend import enrich_structure
from debilgi.language.tokenizer import normalize_chat_token, normalize_word
from debilgi.language.valency import predicate_valency

_CLAUSE_END = frozenset(".!?;…")
_LOCATION_PREPOSITIONS = frozenset(SAYS_WHERE) | {"во"}
_SOURCE_PREPOSITIONS = frozenset({"из", "от", "с", "со"})
_DESTINATION_PREPOSITIONS = frozenset({"к", "ко", "в", "во", "на"})
_TOPIC_PREPOSITIONS = frozenset({"о", "об", "обо", "про"})
_INSTRUMENT_PREPOSITIONS = frozenset({"с", "со"})
_MODAL_LEMMAS = frozenset(
    {"мочь", "хотеть", "должный", "следовать", "надо", "нужно", "можно", "нельзя"}
)
_EMOTIONAL_INTENSIFIERS = frozenset({"бля", "блять", "блин", "нахуй", "сука", "черт", "чёрт"})
_ATTENTION_CALL_RE = re.compile(r"^(?:а+у+|ал+о+|ал+е+|эй+)[?!.…]*$", re.IGNORECASE)
_QUOTE_TOKENS = frozenset({"«", "»", "“", "”", "„", '"'})
_COORDINATION_RELATIONS = {
    "и": "additive",
    "или": "alternative",
    "либо": "alternative",
    "а": "contrast",
    "но": "contrast",
    "зато": "contrast",
    "однако": "contrast",
}
_COORDINATABLE_PARTS = frozenset({"noun", "pronoun", "adjective", "participle", "number", "adverb"})
_SUBORDINATE_MARKERS = {
    "что": "ccomp",
    "чтобы": "ccomp:purpose",
    "если": "advcl:condition",
    "когда": "advcl:time",
    "пока": "advcl:time",
    "потому": "advcl:cause",
    "поскольку": "advcl:cause",
    "ибо": "advcl:cause",
    "раз": "advcl:cause_or_condition",
    "ежели": "advcl:condition",
    "хотя": "advcl:concession",
    "хоть": "advcl:concession",
    "будто": "advcl:comparison",
    "словно": "advcl:comparison",
}
_INTERROGATIVE_COMPLEMENT_PREDICATES = frozenset(
    {
        "выяснить",
        "забыть",
        "знать",
        "интересоваться",
        "объяснить",
        "понимать",
        "помнить",
        "сказать",
        "спросить",
        "спрашивать",
        "рассказать",
        "узнать",
    }
)


PARSER_VERSION = "meaning-ir/1"
_TIME_UNITS = frozenset({"секунда", "минута", "час", "день", "сутки", "неделя", "месяц", "год"})
_RELATIVE_DAYS = {"позавчера": -2, "вчера": -1, "сегодня": 0, "завтра": 1, "послезавтра": 2}


@dataclass(frozen=True, slots=True)
class ParticipantRef:
    # Unknown references are local to the source turn, never a guessed person.
    ref: str
    kind: str = "person"
    resolved: bool = True


@dataclass(frozen=True, slots=True)
class SemanticTime:
    tense: str | None = None
    anchor: str | None = None
    start: str | None = None
    end: str | None = None
    deictic: str | None = None
    duration_indices: tuple[int, ...] = ()
    duration_quantity: str | None = None
    duration_unit: str | None = None


@dataclass(frozen=True, slots=True)
class SemanticScope:
    operator: str
    token_index: int
    target_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class UnresolvedSlot:
    clause_index: int
    role: str
    reason: str


@dataclass(frozen=True, slots=True)
class Correction:
    clause_index: int
    target: str = "previous_fact"
    target_event_id: str | None = None


@dataclass(frozen=True, slots=True)
class TokenInterpretation:
    index: int
    clause_index: int | None
    surface: str
    normalized: str
    corrected_form: str | None
    lemma: str
    part_of_speech: str | None
    grammatical_features: tuple[tuple[str, str], ...]
    grammemes: tuple[str, ...]
    semantic_role: str
    entity_kind: str | None = None
    entity_role: str | None = None
    entity_id: int | None = None
    pragmatic_functions: tuple[str, ...] = ()
    selected_meaning: str | None = None
    personal_meaning: str | None = None
    local_meaning: str | None = None
    meaning_candidates: tuple[str, ...] = ()
    style_labels: tuple[str, ...] = ()
    lexical_source: str | None = None
    meaning_confidence: float = 0.0
    context_fit: float = 0.0
    unknown_kind: str | None = None
    morphology_known: bool | None = None
    morphology_source: str | None = None
    confidence: float = 0.0
    participant: ParticipantRef | None = None


@dataclass(frozen=True, slots=True)
class ClauseComplement:
    role: str
    preposition_index: int
    object_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ClauseCoordination:
    """A structural operator connecting equal semantic members."""

    relation: str
    conjunction_index: int
    member_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DependencyArc:
    """A local dependency edge between two overt tokens.

    Clause frames remain the semantic API used by the reasoners.  These arcs
    expose the same analysis as a dependency graph so diagnostics and learned
    construction patterns do not have to reconstruct word-to-word links from
    flat POS tags.
    """

    clause_index: int
    head_index: int
    dependent_index: int
    relation: str


@dataclass(frozen=True, slots=True)
class ClauseLink:
    """A relation between matrix, subordinate or coordinated clauses."""

    parent_clause_index: int
    child_clause_index: int
    relation: str
    marker_index: int


@dataclass(frozen=True, slots=True)
class ClauseFrame:
    clause_index: int
    token_start: int
    token_end: int
    clause_kind: str
    subject_indices: tuple[int, ...]
    predicate_index: int | None
    action_complement_indices: tuple[int, ...]
    predicate_complement_indices: tuple[int, ...]
    direct_object_indices: tuple[int, ...]
    indirect_object_indices: tuple[int, ...]
    complements: tuple[ClauseComplement, ...]
    coordinations: tuple[ClauseCoordination, ...]
    vocative_indices: tuple[int, ...]
    question_target_index: int | None
    negated: bool
    modal_lemmas: tuple[str, ...]
    implicit_subject: str | None
    implicit_predicate: str | None
    elliptical: bool
    confidence: float
    duration_indices: tuple[int, ...] = ()
    experiencer_indices: tuple[int, ...] = ()
    semantic_time: SemanticTime = SemanticTime()
    scopes: tuple[SemanticScope, ...] = ()
    subject_ref: ParticipantRef | None = None
    construction: str = "clause"
    unsupported: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StructuredUtterance:
    text: str
    tokens: tuple[TokenInterpretation, ...]
    clauses: tuple[ClauseFrame, ...]
    dependencies: tuple[DependencyArc, ...]
    clause_links: tuple[ClauseLink, ...]
    niche_signals: tuple[str, ...]
    ambiguities: tuple[str, ...]
    confidence: float
    parser_version: str = PARSER_VERSION
    source_event_id: str | None = None
    participants: tuple[tuple[str, ParticipantRef], ...] = ()
    unresolved_slots: tuple[UnresolvedSlot, ...] = ()
    corrections: tuple[Correction, ...] = ()

    @property
    def supported(self) -> bool:
        return bool(self.clauses) and not any(c.unsupported for c in self.clauses)


def analyze_structured_utterance(
    text: str,
    lexical_analyses: tuple[WordAnalysis, ...] = (),
    entity_analysis: EntityAnalysis | None = None,
    *,
    whole: bool | None = None,
) -> StructuredUtterance:
    """Build token cards and clause roles without affecting response selection. ``whole``: the
    readings of a clause are weighed together; ``None``: as the flag says."""

    from debilgi.config import thought_inference_enabled, thought_whole_line_enabled

    names = thought_inference_enabled()
    if whole is None:
        whole = thought_whole_line_enabled()
    if not lexical_analyses and entity_analysis is None:
        return _cached_structure(text, names, whole)
    return _analyze_structure(text, lexical_analyses, entity_analysis, names=names, whole=whole)


@by_voice(2048)
def _cached_structure(text: str, names: bool = False, whole: bool = False) -> StructuredUtterance:
    return _analyze_structure(text, names=names, whole=whole)


_NAME_GRAMMEMES = frozenset({"Name", "Surn", "Patr", "Geox"})


def _written_names(text: str, tokens) -> tuple[frozenset[int], frozenset[int]]:
    """Words written with a capital (``names``, ``DEBILGI_THOUGHT_INFERENCE``): inside a sentence
    and at its opening, where a capital says less. «сестра Кати» is the name, not the verb
    «катить»."""
    inside, opening_words, cursor, opening = set(), set(), 0, True
    for index, token in enumerate(tokens):
        at = text.lower().find(token.lower(), cursor) if token else -1
        if at < 0:
            return frozenset(), frozenset()
        cursor = at + len(token)
        if token[:1].isalnum():
            if text[at:at + 1].isupper():
                (opening_words if opening else inside).add(index)
            opening = False
        elif token[:1] in ".!?…":
            opening = True
    return frozenset(inside), frozenset(opening_words)


def _name_reading(reading, alternatives, *, opening: bool, after_noun: bool = False):
    """The reading of a capitalized word as a name. Inside a sentence the capital is enough;
    a word that opens one is a name only where the other reading is no nominative of the
    word itself («Света живёт…» is not the genitive of «свет»; «Вера важна» stays «вера»). Of
    the name's readings the one in the case the word was read in comes first, else the
    nominative (the form a clause takes for a subject or a predicate noun); right after a noun
    the genitive comes first («сестра Кати»); a name with a form for each case comes before one
    that never changes («Ани» of «Аня», not the name «Ани»)."""
    if opening and reading is not None and reading.part_of_speech in {"preposition", "conjunction"}:
        return reading  # «По договору …»: every first word has a capital, and «По» is a river
    names = [a for a in alternatives if _NAME_GRAMMEMES & set(a.grammemes)]
    if reading is not None and _NAME_GRAMMEMES & set(reading.grammemes) and (
            "Fixd" not in reading.grammemes) and not (
            # «дочь Вадима»: right after a noun a name that is also another name's genitive
            # («Вадима», a woman's name, or Вадим's) is that one's, whose the noun is
            after_noun and reading.features().get("case") != "genitive"
            and any(a.features().get("case") == "genitive"
                    and a.features().get("number") != "plural" for a in names)):
        return reading
    if not names:
        return reading
    case = reading.features().get("case") if reading is not None else None
    if opening and case == "nominative":
        return reading
    names.sort(key=lambda a: (not after_noun or a.features().get("case") != "genitive",
                              a.features().get("case") != case,
                              a.features().get("case") != "nominative",
                              # a name that keeps one form in every case says the least
                              "Fixd" in a.grammemes))
    if opening and names[0].features().get("case") != "nominative":
        return reading
    return names[0]


def _named_by_a_quality(tokens, readings):
    """«Алая — роза», «Алая растение?»: a word that tells a quality is no attribute of a thing it
    is parted from, or that it doesn't agree with; it is what someone or something is called."""
    from debilgi.config import thought_parts_enabled

    said = [i for i, token in enumerate(tokens) if token[:1].isalnum()]
    if not thought_parts_enabled() or len(said) != 2 or said[0] != 0:
        return None
    one, what = readings[0], readings[said[1]]
    if one is None or what is None or [
            one.part_of_speech, one.case, one.number, what.part_of_speech, what.case] != [
                "adjective", "nominative", "singular", "noun", "nominative"] or (
                    "Apro" in one.grammemes):
        return None
    if said[1] == 1 and (one.gender == what.gender or what.number != "singular"):
        return None
    if said[1] > 1 and tokens[1] not in {"—", "–", "-"}:
        return None
    return replace(one, lemma=one.surface_form, part_of_speech="noun", animacy="animate",
                   grammemes=(one.grammemes - {"ADJF", "Qual"}) | {"NOUN", "Name", "anim"})


def _set_before_a_thing(readings, alternatives, large) -> None:
    """«позади дивана», «внутри коробки»: a word that says where by itself, or by a thing after
    it in the genitive, is set by the thing when one stands there."""
    for i, (said, after) in enumerate(pairwise(readings)):
        if said is None or after is None or said.part_of_speech != "adverb":
            continue
        by_thing = next((a for a in alternatives[i] if a.part_of_speech == "preposition"), None)
        whose = [a for a in alternatives[i + 1] if a.part_of_speech == "noun"
                 and a.features().get("case") == "genitive"]
        if by_thing is None or not whose or any(
                "COMP" in a.grammemes for a in alternatives[i]) or i + 1 not in large and (
                # («дома» is also «at home», but not behind «позади»)
                after.part_of_speech != "adverb" and (
                    after.part_of_speech != "noun" or max(a.score for a in whose) < 0.5)):
            continue
        readings[i], readings[i + 1] = by_thing, whose[0]


def _analyze_structure(
    text: str,
    lexical_analyses: tuple[WordAnalysis, ...] = (),
    entity_analysis: EntityAnalysis | None = None,
    *,
    names: bool = False,
    whole: bool = False,
    reading_choice: tuple[int, MorphologicalReading] | None = None,
) -> StructuredUtterance:
    sentence = DEFAULT_MORPHOLOGY.analyze_sentence(text, whole)
    written, opening = (_written_names(text, sentence.tokens) if names
                        else (frozenset(), frozenset()))
    addressing = DEFAULT_ADDRESSING.analyze(text)
    pragmatic = analyze_pragmatics(text)
    entity_analysis = entity_analysis or EntityAnalysis((), (), ())
    lexical_by_form = _lexical_index(lexical_analyses)
    readings = list(sentence.readings)
    switched = set()
    for index in sorted(written | opening):
        before = readings[index - 1] if index else None
        named = _name_reading(readings[index], sentence.alternatives[index],
                              opening=index in opening,
                              after_noun=before is not None and before.part_of_speech == "noun")
        if named is not readings[index]:
            readings[index] = named
            switched.add(index)
    if opening and (named := _named_by_a_quality(sentence.tokens, readings)) is not None:
        readings[0] = named
        switched.add(0)
    if whole:
        _set_before_a_thing(readings, sentence.alternatives, written)
    verbs = [i for i, r in enumerate(readings) if r is not None and r.part_of_speech == "verb"]
    if whole:  # «суп начал остывать»: a doing and what it leads to are no two doings
        verbs = [i for i in verbs if "INFN" not in readings[i].grammemes]
    if names and len(verbs) > 1:
        # (inference) «Где живёт сын матери Наташи?»: of two verbs, a word right after a noun
        # that is also that noun's genitive is the possessor, and the clause keeps one verb
        for index in verbs:
            before = readings[index - 1] if index else None
            genitive = next((a for a in sentence.alternatives[index]
                             if a.part_of_speech == "noun"
                             and a.features().get("case") == "genitive"), None)
            if before is not None and before.part_of_speech == "noun" and genitive is not None:
                readings[index] = genitive
                switched.add(index)
    if names and not any(r is not None and r.part_of_speech == "verb" for r in readings):
        # (inference) with no verb nothing governs an accusative: «Дочь Кати — Ира» opens with
        # the nominative «дочь»
        for index, reading in enumerate(readings):
            if (reading is not None and reading.part_of_speech == "noun"
                    and reading.features().get("case") == "accusative"):
                readings[index] = next(
                    (a for a in sentence.alternatives[index] if a.lemma == reading.lemma
                     and a.part_of_speech == "noun"
                     and a.features().get("case") == "nominative"
                     and a.features().get("number") == reading.features().get("number")),
                    reading)
    as_names = _written_names(text, sentence.tokens) if whole else ()
    for index, reading in enumerate(readings if whole else ()):
        # (whole line) «пёс кость грызёт»: written small, it is a thing, not someone's «Костя»
        if reading is None or "Name" not in reading.grammemes or (
                reading.case == "nominative") or any(
                index in seen for seen in as_names):
            continue
        things = [a for a in sentence.alternatives[index] if a.part_of_speech == "noun"
                  and a.is_known and a.lemma != reading.lemma
                  and not {"Name", "Surn", "Patr"} & a.grammemes]
        does = any(r is not None and r.case == "nominative" and i != index
                   for i, r in enumerate(readings))
        if things and things[0].score >= reading.score / 4:
            readings[index] = next((a for a in things if a.case == (
                "accusative" if does else "nominative")), things[0])
    if whole and not any(r is not None and r.part_of_speech == "verb" for r in readings):
        # (whole line) «Окно открыто», «Море спокойно»: with nothing done in the clause, the word
        # that closes it tells what the neuter thing before it is like, not how something is done
        for index in range(1, len(readings)):
            thing, how = readings[index - 1], readings[index]
            after = sentence.tokens[index + 1] if index + 1 < len(readings) else "."
            if index == 1 and how is not None and after in {".", "!", "?"} and (
                    how.part_of_speech in {"adverb", "preposition"}) and thing is not None and (
                    thing.features().get("case") == "nominative"
                    or thing.lemma in {"что", "кто"}):
                # («Берёза ниже», «Что выше?»: with nothing after it, it tells what one is like)
                more = next((a for a in sentence.alternatives[index]
                             if "COMP" in a.grammemes and any(
                                 r.part_of_speech == "adjective" for r in
                                 DEFAULT_MORPHOLOGY.parse_word(a.lemma)[:1])), None)
                if more is not None:
                    readings[index] = more
                    continue
            if thing is None or how is None or thing.part_of_speech != "noun" or after not in {
                    ".", "!", "?", ","} or how.part_of_speech != "adverb" or thing.features().get(
                    "gender") != "neuter" or thing.features().get("case") != "nominative":
                continue
            readings[index] = next((a for a in sentence.alternatives[index] if {
                "ADJS", "PRTS"} & set(a.grammemes) and "neut" in a.grammemes), how)
    # Experimental native alternative: a single observed token's existing
    # morphological reading. The ordinary clause/role analysis below still runs.
    if reading_choice is not None:
        at, choice = reading_choice
        if not (0 <= at < len(readings) and choice in sentence.alternatives[at]):
            raise ValueError("reading is not a native alternative")
        readings[at] = choice
    address_indices = frozenset(
        index for span in addressing.addresses for index in range(span.token_start, span.token_end)
        # an address without a comma rests on a verb after it («Петя брат, кати!»); a word that
        # turned out to be a name takes that verb away
        if not (switched and span.position.endswith("unpunctuated"))
    )
    entity_by_index = _entities_by_index(sentence.tokens, entity_analysis.mentions)
    pragmatic_by_index = _pragmatics_by_index(sentence.tokens, pragmatic.cues)
    quoted_indices = _quoted_indices(sentence.tokens)
    abbreviations = frozenset(abbreviation_mentions(text))

    token_cards: list[TokenInterpretation] = []
    ambiguities: list[str] = []
    niche_signals: list[str] = []
    for index, (surface, reading, alternatives) in enumerate(
        zip(sentence.tokens, readings, sentence.alternatives, strict=True)
    ):
        entity = entity_by_index.get(index)
        corrected = reading.corrected_form if reading is not None and entity is None else None
        expressive = normalize_chat_token(surface)
        abbreviation = is_abbreviation_candidate(surface)
        normalized = (
            normalize_abbreviation(surface)
            if abbreviation
            else corrected or normalize_word(surface)
        )
        lexical = lexical_by_form.get(normalized)
        lemma = (
            entity.canonical
            if entity is not None
            else lexical.lemma
            if lexical is not None
            and lexical.lemma
            and lexical.source in {"server_slang", "personal_lexicon"}
            else normalized
            if abbreviation
            else reading.lemma
            if reading is not None
            else lexical.lemma
            if lexical is not None and lexical.lemma
            else normalized
        )
        part = reading.part_of_speech if reading is not None else _normalized_part(lexical)
        features = (
            reading.features()
            if reading is not None
            else lexical.grammatical_features
            if lexical
            else {}
        )
        functions = pragmatic_by_index.get(index, ())
        service_reason = service_word_reason(
            lemma,
            part_of_speech=part,
            question_context=text.rstrip().endswith("?"),
        )
        initial_role = (
            "vocative"
            if index in address_indices
            else "quoted_content"
            if index in quoted_indices and surface not in _QUOTE_TOKENS
            else "punctuation"
            if not surface[:1].isalnum()
            else "pragmatic_marker"
            if normalized in _EMOTIONAL_INTENSIFIERS or functions
            else "function_word"
            if service_reason is not None
            else "unassigned_content"
        )
        selected_meaning = _selected_meaning(lexical)
        candidates = (
            tuple(label for _, label in lexical.sense_options)
            if lexical is not None and lexical.sense_options
            else lexical.dictionary_meanings
            if lexical is not None
            else ()
        )
        unknown_kind = lexical.unknown_kind.value if lexical and lexical.unknown_kind else None
        confidence = _token_confidence(reading, lexical, entity)
        token_cards.append(
            TokenInterpretation(
                index=index,
                clause_index=None,
                surface=surface,
                normalized=normalized,
                corrected_form=corrected,
                lemma=lemma,
                part_of_speech=part,
                grammatical_features=tuple(sorted(features.items())),
                grammemes=tuple(sorted(reading.grammemes)) if reading is not None else (),
                semantic_role=initial_role,
                entity_kind=(
                    entity.kind
                    if entity is not None
                    else "abbreviation"
                    if normalized in abbreviations
                    else None
                ),
                entity_role=entity.role if entity is not None else None,
                entity_id=entity.entity_id if entity is not None else None,
                pragmatic_functions=functions,
                selected_meaning=selected_meaning,
                personal_meaning=(lexical.personal_interpretation if lexical else None),
                local_meaning=lexical.local_meaning if lexical else None,
                meaning_candidates=candidates,
                style_labels=lexical.style_labels if lexical else (),
                lexical_source=lexical.source if lexical is not None else None,
                meaning_confidence=(lexical.confidence.meaning if lexical else 0.0),
                context_fit=lexical.confidence.context_fit if lexical else 0.0,
                unknown_kind=unknown_kind,
                morphology_known=reading.is_known if reading is not None else None,
                morphology_source=reading.analysis_kind if reading is not None else None,
                confidence=confidence,
            )
        )
        if corrected and expressive.kind is not None:
            niche_signals.append(f"expressive_{expressive.kind}:{surface}->{corrected}")
            niche_signals.append(f"expressive_intensity:{expressive.intensity:.2f}")
        elif corrected:
            niche_signals.append(f"spelling_correction:{surface}->{corrected}")
        if entity is not None:
            niche_signals.append(f"entity:{entity.kind}")
        if lexical is not None and lexical.source in {"server_slang", "personal_lexicon"}:
            niche_signals.append(f"contextual_lexicon:{lexical.source}")
        if lexical is not None and lexical.is_neologism:
            niche_signals.append("neologism")
        if lexical is not None and lexical.sense_id is not None:
            niche_signals.append(f"selected_sense:{lexical.source}:{lemma}:{lexical.sense_id}")
        if normalized in abbreviations:
            niche_signals.append(f"abbreviation:{normalized}")
        if normalized in _EMOTIONAL_INTENSIFIERS:
            niche_signals.append("emotional_intensifier")
        if lexical is not None and lexical.unknown_kind is not None:
            ambiguities.append(f"{surface}:{lexical.unknown_kind.value}")
        elif reading is not None and reading.analysis_kind == "guessed":
            ambiguities.append(f"{surface}:morphology_guess")
        elif len(candidates) > 1 and selected_meaning is None:
            ambiguities.append(f"{surface}:unresolved_sense")
        if len(alternatives) > 1 and reading is not None:
            distinct = {(item.lemma, item.part_of_speech) for item in alternatives}
            if len(distinct) > 1:
                ambiguities.append(f"{surface}:morphology_resolved_as:{reading.lemma}")

    normalized_text = " ".join(text.casefold().replace("ё", "е").split())
    if _ATTENTION_CALL_RE.fullmatch(normalized_text):
        niche_signals.append("attention_call")
    niche_signals.extend(
        f"pragmatic:{function}"
        for function in sorted(pragmatic.functions)
        if function not in {"turn_management"}
    )
    if address_indices:
        niche_signals.append("direct_address")

    clauses: list[ClauseFrame] = []
    if _fragments():
        token_cards = _edge_unknowns_as_markers(_bare_negations_as_answers(token_cards, text))
    mutable_cards = token_cards
    clause_ranges = _clause_ranges(sentence.tokens, tuple(token_cards))
    for clause_index, (start, end) in enumerate(clause_ranges):
        frame = _analyze_clause(
            clause_index,
            start,
            end,
            tuple(mutable_cards),
            address_indices,
            _range_has_question_terminal(sentence.tokens, end),
            whole,
        )
        clauses.append(frame)
        role_updates = _roles_for_frame(frame)
        if frame.predicate_index is None and len(role_updates) == 2 and len(
                frame.subject_indices) == len(frame.predicate_complement_indices) == 1:
            one, what = frame.subject_indices[0], frame.predicate_complement_indices[0]
            mutable_cards[what] = _what_one_is(mutable_cards[one], mutable_cards[what])
        for index in range(start, end):
            card = mutable_cards[index]
            role_name = role_updates.get(index, card.semantic_role)
            mutable_cards[index] = replace(
                card,
                clause_index=clause_index,
                semantic_role=role_name,
            )
        if frame.elliptical:
            niche_signals.append("ellipsis")
        if frame.implicit_predicate:
            niche_signals.append(f"implicit_predicate:{frame.implicit_predicate}")

    lexical_cards = tuple(card for card in mutable_cards if card.surface[:1].isalnum())
    token_confidence = (
        sum(card.confidence for card in lexical_cards) / len(lexical_cards)
        if lexical_cards
        else 0.0
    )
    clause_confidence = (
        sum(frame.confidence for frame in clauses) / len(clauses) if clauses else 0.0
    )
    clause_links = _clause_links(tuple(mutable_cards), tuple(clauses))
    mutable_cards, clauses = _normalize_subordinate_scope(
        mutable_cards,
        clauses,
        clause_links,
    )
    dependencies = _dependency_arcs(tuple(mutable_cards), tuple(clauses))
    return enrich_structure(
        StructuredUtterance(
            text=text,
            tokens=tuple(mutable_cards),
            clauses=tuple(clauses),
            dependencies=dependencies,
            clause_links=clause_links,
            niche_signals=tuple(dict.fromkeys(niche_signals)),
            ambiguities=tuple(dict.fromkeys(ambiguities)),
            confidence=min(1.0, token_confidence * 0.45 + clause_confidence * 0.55),
            unresolved_slots=_unresolved_slots(tuple(mutable_cards), tuple(clauses)),
            corrections=(Correction(0),)
            if mutable_cards
            and mutable_cards[0].lemma == "нет"
            and any(t.surface == "," for t in mutable_cards[:3])
            and clauses
            and clauses[0].predicate_index is not None
            else (),
        )
    )


def _unresolved_slots(
    tokens: tuple[TokenInterpretation, ...],
    clauses: tuple[ClauseFrame, ...],
) -> tuple[UnresolvedSlot, ...]:
    result = []
    for c in clauses:
        result.extend(
            UnresolvedSlot(c.clause_index, "construction", reason) for reason in c.unsupported
        )
        if c.question_target_index is not None:
            result.append(UnresolvedSlot(c.clause_index, "question_target", "requested_slot"))
        profile = (
            predicate_valency(tokens[c.predicate_index].lemma)
            if c.predicate_index is not None
            else None
        )
        if profile:
            for slot in profile.slots:
                if not slot.required_in_isolated_fact:
                    continue
                present = getattr(c, f"{slot.role}_indices", ())
                if slot.role == "subject" and (c.implicit_subject or c.experiencer_indices):
                    continue
                if not present:
                    result.append(UnresolvedSlot(c.clause_index, slot.role, "missing_argument"))
    return tuple(result)


def _analyze_clause(
    clause_index: int,
    start: int,
    end: int,
    cards: tuple[TokenInterpretation, ...],
    address_indices: frozenset[int],
    utterance_is_question: bool,
    whole: bool = False,
) -> ClauseFrame:
    # Structural operators must survive long enough to connect content words.
    # They are never arguments themselves, but removing them here would erase
    # negation, question force, prepositional government and coordination.
    #
    # A pragmatic reading is not automatically a syntactic deletion.  Russian
    # finite verbs such as ``знаешь`` and ``понимаешь`` can be parenthetical
    # turn markers, but they remain the predicate when the clause has no other
    # proposition scaffold (``а ты будто не знаешь``).  Treating every
    # pragmatic cue as detached used to erase the only verb and collapse a
    # complete utterance into a fragment.
    detached_pragmatic_indices = _detached_pragmatic_indices(
        cards,
        start=start,
        end=end,
        address_indices=address_indices,
    )
    syntactic_indices = tuple(
        index
        for index in range(start, end)
        if cards[index].surface[:1].isalnum()
        and index not in address_indices
        and cards[index].semantic_role != "emotional_modifier"
        and index not in detached_pragmatic_indices
    )
    content_indices = tuple(
        index for index in syntactic_indices if cards[index].semantic_role != "function_word"
    )
    predicate_index = next(
        (
            index
            for index in content_indices
            if cards[index].part_of_speech == "verb" and "INFN" not in cards[index].grammemes
        ),
        None,
    )
    if predicate_index is None:
        predicate_index = next(
            (index for index in content_indices if cards[index].part_of_speech == "predicate"),
            None,
        )
    if predicate_index is None:
        # Russian impersonal attitudes and necessities use a dative
        # experiencer with an infinitive as the main predicate: ``мне
        # плевать``, ``тебе решать``. Treating the infinitive only as a
        # possible complement erased the whole proposition and left dialogue
        # planning with a bag of topic words.
        predicate_index = next(
            (
                index
                for index in content_indices
                if cards[index].part_of_speech == "verb"
                and "INFN" in cards[index].grammemes
                and any(
                    earlier < index
                    and cards[earlier].part_of_speech in {"noun", "pronoun"}
                    and _feature(cards[earlier], "case") == "dative"
                    for earlier in content_indices
                )
            ),
            None,
        )
    imperative = bool(predicate_index is not None and "impr" in cards[predicate_index].grammemes)
    question_target = next(
        (
            index
            for index in syntactic_indices
            if (role(cards[index].surface) == "question" or role(cards[index].lemma) == "question")
            and not (
                cards[index].lemma == "что"
                and index > start
                and cards[index - 1].lemma in {"пока", "потому", "так", "только"}
            )
            and not (
                cards[index].lemma == "как" and index > start and cards[index - 1].lemma == "так"
            )
        ),
        None,
    )
    duration = tuple(
        index
        for index in content_indices
        if cards[index].lemma in _TIME_UNITS
        and _feature(cards[index], "case") in {"accusative", "genitive", "nominative"}
        and (
            any(
                cards[j].part_of_speech == "number" or cards[j].lemma in {"весь", "целый"}
                for j in range(max(start, index - 2), index)
            )
            or (
                predicate_index is not None
                and _feature(cards[predicate_index], "transitivity") == "intransitive"
                and any(
                    cards[j].part_of_speech in {"noun", "pronoun"}
                    and cards[j].lemma not in _TIME_UNITS
                    and _feature(cards[j], "case") == "nominative"
                    for j in content_indices
                )
            )
        )
        and not any(
            cards[j].part_of_speech == "preposition" for j in range(max(start, index - 2), index)
        )
    )
    argument_indices = tuple(i for i in content_indices if i not in duration)
    # Syncretic nominative/accusative and genitive/plural forms in zero-copula
    # clauses are licensed by agreement, not by their position after 'почему'.
    if predicate_index is None:
        nominal = [
            i
            for i in argument_indices
            if cards[i].part_of_speech in {"noun", "pronoun"}
            and not (i > start and cards[i - 1].part_of_speech == "preposition")
        ]
        if len(nominal) == 1 and (
            question_target is not None
            or any(cards[i].part_of_speech in {"adjective", "participle"} for i in argument_indices)
        ):
            candidate = nominal[0]
            if any(
                r.lemma == cards[candidate].lemma and r.features().get("case") == "nominative"
                for r in DEFAULT_MORPHOLOGY.parse_word(cards[candidate].surface)
            ):
                features = dict(cards[candidate].grammatical_features)
                features["case"] = "nominative"
                cards = tuple(
                    replace(t, grammatical_features=tuple(features.items()))
                    if t.index == candidate
                    else t
                    for t in cards
                )
    subject_index = _subject_index(cards, argument_indices, predicate_index)
    if imperative and subject_index is not None and subject_index > predicate_index:
        # A post-verbal nominal in an imperative is normally its object
        # (``открой дверь``), never a second addressee alongside the implicit
        # imperative subject.
        subject_index = None
    complements = _complements(cards, syntactic_indices, content_indices)
    coordinations = _coordinations(cards, syntactic_indices, content_indices)
    complement_objects = {
        index for complement in complements for index in complement.object_indices
    }
    predicate_complement: tuple[int, ...] = ()
    implicit_predicate: str | None = None
    if predicate_index is None and subject_index is not None:
        joined = {
            member
            for coordination in coordinations
            if subject_index in coordination.member_indices
            for member in coordination.member_indices
        } if _wide() else set()
        nominal_predicate_complement = tuple(
            index
            for index in content_indices
            if index > subject_index
            and index not in complement_objects
            # (wide) «мама и папа на работе»: a noun joined to the subject is not what it is
            and index not in joined
            and cards[index].part_of_speech in {"noun", "adjective", "participle"}
        )
        # Russian permits zero-copula predicatives beyond ordinary
        # nouns/adjectives: ``это хорошо`` and colloquial confirmation
        # questions may use an adverbial surface.  Use such a surface only
        # when there is no nominal complement; otherwise a trailing temporal
        # modifier such as ``теперь`` must not replace the actual role noun.
        adverbial_predicate_complement = (
            tuple(
                index
                for index in content_indices
                if index > subject_index
                and index not in complement_objects
                and cards[index].part_of_speech in {"adverb", "predicate"}
            )
            if cards[subject_index].lemma
            in {"я", "ты", "вы", "мы", "он", "она", "оно", "они", "это"}
            else ()
        )
        predicate_complement = nominal_predicate_complement or adverbial_predicate_complement
        if predicate_complement:
            implicit_predicate = "быть"
        elif question_target is not None and any(
            cards[index].lemma == "такой" for index in syntactic_indices
        ):
            # ``что такое небо`` has an overt subject and an omitted copula;
            # ``такое`` is a definitional scaffold, not a lexical predicate.
            implicit_predicate = "быть"
        elif complements and _wide() and not any(
                card.part_of_speech in {"verb", "participle", "gerund"} for card in cards) and (
                cards[subject_index].part_of_speech == "pronoun"
                or _possessed_by_pp(cards, complements)
                or any({"Name", "Surn", "Patr"} & set(r.grammemes)
                       for r in DEFAULT_MORPHOLOGY.parse_word(cards[subject_index].lemma))):
            # (wide) the zero copula before a place or an owner: ``я из России``, ``Петя в
            # Туле``, ``у меня большая семья`` say what ``есть``/``был`` would, in the present.
            # Only in a line with no verb at all: in a line with one, a verbless part is a piece
            # of a longer clause, not a thought of its own
            implicit_predicate = "быть"
        elif question_target is not None and _fragments() and not any(
                card.part_of_speech in {"verb", "participle", "gerund"} for card in cards) and (
                cards[subject_index].part_of_speech == "pronoun"
                and cards[subject_index].lemma in {"я", "ты", "вы", "мы", "он", "она", "они"}
                and cards[question_target].part_of_speech == "adverb"):
            # (fragments) the zero copula of a question about a person: ``ты откуда?``,
            # ``вы где?`` ask what ``ты откуда будешь?`` asks
            implicit_predicate = "быть"

    direct_object: tuple[int, ...] = ()
    indirect_object: tuple[int, ...] = ()
    action_complements: tuple[int, ...] = ()
    if predicate_index is not None:
        action_complements = tuple(
            index
            for index in content_indices
            if index != predicate_index
            and cards[index].part_of_speech == "verb"
            and "INFN" in cards[index].grammemes
        )
        after = tuple(
            index
            for index in argument_indices
            if index > predicate_index
            and index != subject_index
            and index not in complement_objects
            and cards[index].part_of_speech in {"noun", "pronoun"}
        )
        direct = next(
            (index for index in after if _feature(cards[index], "case") == "accusative"),
            None,
        )
        indirect = next(
            (index for index in after if _feature(cards[index], "case") == "dative"),
            None,
        )
        if direct is None:
            direct = next(
                (index for index in after if index != indirect),
                None,
            )
        if direct is None:
            profile = predicate_valency(cards[predicate_index].lemma)
            required_object_slot = (
                next(
                    (
                        slot
                        for slot in profile.slots
                        if slot.role == "direct_object" and slot.required_in_isolated_fact
                    ),
                    None,
                )
                if profile is not None
                else None
            )
            requires_object = required_object_slot is not None or (
                _feature(cards[predicate_index], "transitivity") == "transitive"
            )
            required_object_case = (
                required_object_slot.grammatical_case
                if required_object_slot is not None
                else "accusative"
                if requires_object
                else None
            )
            if requires_object:
                direct = next(
                    (
                        index
                        for index in reversed(argument_indices)
                        if index < predicate_index
                        and index != subject_index
                        and index not in complement_objects
                        and cards[index].part_of_speech in {"noun", "pronoun"}
                        and (
                            _can_be_accusative(cards[index])
                            if required_object_case == "accusative"
                            else _feature(cards[index], "case") == required_object_case
                            if required_object_case
                            else _can_be_accusative(cards[index])
                        )
                    ),
                    None,
                )
        if direct is None:
            # Russian freely places an object before its predicate: "я тебя
            # спрашиваю", "книгу читаю". Case, not word order,
            # distinguishes it from the subject.
            direct = next(
                (
                    index
                    for index in reversed(argument_indices)
                    if index < predicate_index
                    and index != subject_index
                    and index not in complement_objects
                    and cards[index].part_of_speech in {"noun", "pronoun"}
                    and _feature(cards[index], "case") == "accusative"
                ),
                None,
            )
        if indirect is None:
            indirect = next(
                (
                    index
                    for index in argument_indices
                    if index < predicate_index
                    and index != subject_index
                    and index not in complement_objects
                    and cards[index].part_of_speech in {"noun", "pronoun"}
                    and _feature(cards[index], "case") == "dative"
                ),
                None,
            )
        direct_object = (direct,) if direct is not None else ()
        indirect_object = (indirect,) if indirect is not None else ()
        direct_object = _expand_coordinated_role(direct_object, coordinations)
        indirect_object = _expand_coordinated_role(indirect_object, coordinations)
        profile = predicate_valency(cards[predicate_index].lemma)
        if direct_object and (
            profile is None or any(slot.role == "predicate_complement" for slot in profile.slots)
        ):
            # An instrumental adjective after an object can describe that
            # object through the predicate, rather than modify a following noun.
            # Keep the relation explicit so "считать себя умным" loses no property.
            predicate_complement = tuple(
                index
                for index in content_indices
                if index > direct_object[-1]
                and index not in complement_objects
                and cards[index].part_of_speech in {"adjective", "participle"}
                and _feature(cards[index], "case") == "instrumental"
                and not any(
                    following > index
                    and cards[following].part_of_speech == "noun"
                    and _feature(cards[following], "case") == "instrumental"
                    for following in content_indices
                )
            )

    negated = bool(
        predicate_index is not None
        and any(
            cards[index].lemma == "не"
            for index in range(max(start, predicate_index - 2), predicate_index)
        )
    )
    modal_lemmas = tuple(
        dict.fromkeys(
            cards[index].lemma for index in content_indices if cards[index].lemma in _MODAL_LEMMAS
        )
    )
    implicit_subject = (
        "addressee"
        if imperative
        or (
            predicate_index is not None
            and subject_index is None
            and (_feature(cards[predicate_index], "person") == "second"
                 or question_target is None and utterance_is_question
                 and _feature(cards[predicate_index], "tense") == "past"
                 # («вчера было жарко?»: no one spoken to is an «it»)
                 and not (whole and _feature(cards[predicate_index], "gender") == "neuter"))
        )
        else "speaker"
        if (
            predicate_index is not None
            and subject_index is None
            and _feature(cards[predicate_index], "person") == "first"
        )
        else "previous_clause_subject"
        if predicate_index is not None and subject_index is None and clause_index > 0
        else None
    )
    construction = "clause"
    if predicate_index is None and subject_index is None:
        properties = tuple(
            i for i in content_indices if cards[i].part_of_speech in {"adjective", "participle"}
        )
        if properties and (
            question_target is not None or any(cards[i].lemma == "быть" for i in content_indices)
        ):
            implicit_predicate = "быть"
            predicate_complement = properties
            construction = (
                "nominal_inquiry" if question_target is not None else "infinitive_copular"
            )
    if (
        predicate_index is None
        and question_target is not None
        and not any(cards[i].part_of_speech == "verb" for i in content_indices)
    ):
        question = cards[question_target].lemma
        if subject_index is not None and question in {"кто", "что", "какой", "как"}:
            implicit_predicate = "быть"
            construction = "nominal_inquiry"
            if question == "как":
                construction = "state_inquiry"
                implicit_subject = "addressee"
            elif not predicate_complement and question in {"кто", "что", "какой"}:
                predicate_complement = (question_target,)
    if implicit_predicate and predicate_complement:
        negated = any(cards[i].lemma == "не" for i in range(start, predicate_complement[-1]))
    experiencer = ()
    if predicate_index is not None:
        profile = predicate_valency(cards[predicate_index].lemma)
        if profile and dict(profile.complement_roles).get("dative") == "experiencer":
            experiencer = indirect_object
            direct_object = tuple(i for i in direct_object if i not in experiencer)
            construction = "dative_experiencer"
    scopes = tuple(
        SemanticScope(
            "negation" if cards[i].lemma == "не" else cards[i].lemma,
            i,
            tuple(
                j
                for j in (predicate_index, *action_complements)
                if j is not None
                and (j != i)
                and (j > i or cards[i].lemma in _MODAL_LEMMAS)
                and (
                    cards[i].lemma != "не"
                    or j
                    == next(
                        (
                            k
                            for k in (predicate_index, *action_complements)
                            if k is not None and k > i
                        ),
                        None,
                    )
                )
            ),
        )
        for i in range(start, end)
        if cards[i].lemma == "не" or cards[i].lemma in _MODAL_LEMMAS or cards[i].lemma == "бы"
    )
    tense = (
        _feature(cards[predicate_index], "tense")
        if predicate_index is not None
        else "present"
        if implicit_predicate
        else None
    )
    if (
        predicate_index is not None
        and cards[predicate_index].lemma == "быть"
        and action_complements
    ):
        tense = "future"
    unsupported = []
    if (
        len(
            [
                i
                for i in content_indices
                if cards[i].part_of_speech == "verb" and "INFN" not in cards[i].grammemes
            ]
        )
        > 1
    ):
        unsupported.append("multiple_unlinked_predicates")
    if any(cards[i].surface in _QUOTE_TOKENS for i in range(start, end)):
        unsupported.append("quoted_scope")
    if predicate_index is None and implicit_predicate is None:
        unsupported.append("fragment")
    if any(
        cards[i].lemma in {"возможно", "наверное", "якобы", "вероятно", "вряд"}
        for i in range(start, end)
    ):
        unsupported.append("epistemic_scope")
    elliptical = predicate_index is None and implicit_predicate is None
    question_word_has_main_scope = bool(
        question_target is not None
        and (predicate_index is None or question_target < predicate_index)
    )
    clause_kind = (
        "question"
        if utterance_is_question or question_word_has_main_scope
        else "command"
        if imperative
        else "nominal_statement"
        if implicit_predicate is not None
        else "statement"
        if predicate_index is not None
        else "fragment"
    )
    confidence = 0.24
    confidence += 0.28 if predicate_index is not None or implicit_predicate else 0.0
    confidence += 0.18 if subject_index is not None or implicit_subject else 0.0
    confidence += 0.12 if direct_object or indirect_object or complements else 0.0
    confidence += 0.10 if clause_kind in {"question", "command", "nominal_statement"} else 0.0
    if elliptical:
        confidence -= 0.08
    return ClauseFrame(
        clause_index=clause_index,
        token_start=start,
        token_end=end,
        clause_kind=clause_kind,
        subject_indices=(subject_index,) if subject_index is not None else (),
        predicate_index=predicate_index,
        action_complement_indices=action_complements,
        predicate_complement_indices=predicate_complement,
        direct_object_indices=direct_object,
        indirect_object_indices=indirect_object,
        complements=complements,
        coordinations=coordinations,
        vocative_indices=tuple(index for index in range(start, end) if index in address_indices),
        question_target_index=question_target,
        negated=negated,
        modal_lemmas=modal_lemmas,
        implicit_subject=implicit_subject,
        implicit_predicate=implicit_predicate,
        elliptical=elliptical,
        confidence=max(0.0, min(1.0, confidence)),
        duration_indices=duration,
        experiencer_indices=experiencer,
        semantic_time=SemanticTime(
            tense=tense,
            duration_indices=duration,
            duration_unit=cards[duration[0]].lemma if len(duration) == 1 else None,
            duration_quantity=" ".join(
                cards[j].lemma
                for j in range(max(start, duration[0] - 2), duration[0])
                if cards[j].part_of_speech == "number" or cards[j].lemma in {"весь", "целый"}
            )
            if len(duration) == 1
            else None,
        ),
        scopes=scopes,
        construction=construction,
        unsupported=tuple(unsupported),
    )


def _detached_pragmatic_indices(
    cards: tuple[TokenInterpretation, ...],
    *,
    start: int,
    end: int,
    address_indices: frozenset[int],
) -> frozenset[int]:
    """Detach discourse markers only when another proposition can host them."""

    pragmatic = tuple(
        index
        for index in range(start, end)
        if index not in address_indices and cards[index].semantic_role == "pragmatic_marker"
    )
    if not pragmatic:
        return frozenset()
    ordinary = tuple(
        index
        for index in range(start, end)
        if index not in address_indices
        and cards[index].surface[:1].isalnum()
        and cards[index].semantic_role
        not in {"emotional_modifier", "pragmatic_marker", "function_word"}
    )
    finite_ordinary = any(
        cards[index].part_of_speech == "verb" and "INFN" not in cards[index].grammemes
        for index in ordinary
    )
    predicative_ordinary = any(cards[index].part_of_speech == "predicate" for index in ordinary)
    nominal_subject = any(
        cards[index].part_of_speech in {"noun", "pronoun"}
        and _feature(cards[index], "case") == "nominative"
        for index in ordinary
    )
    nominal_complement = any(
        cards[index].part_of_speech in {"adjective", "participle", "adverb"} for index in ordinary
    )
    independent_scaffold = (
        finite_ordinary or predicative_ordinary or (nominal_subject and nominal_complement)
    )
    retained_finite_predicates = (
        frozenset()
        if independent_scaffold
        else frozenset(
            index
            for index in pragmatic
            if cards[index].part_of_speech == "verb" and "INFN" not in cards[index].grammemes
        )
    )
    return frozenset(index for index in pragmatic if index not in retained_finite_predicates)


def _another_is_done_to(cards, content_indices, predicate_index: int) -> bool:
    """«Кран налил пять литров»: what is done to stands after the verb, so a noun before it that
    looks the same in both cases is the doer."""
    return any(
        index > predicate_index and cards[index].part_of_speech == "noun"
        and cards[index - 1].part_of_speech == "number"
        and (index - 1 == predicate_index + 1) for index in content_indices)


def _what_one_is(one: TokenInterpretation, what: TokenInterpretation) -> TokenInterpretation:
    """«Глеб человек»: of one living thing the other says what it is, where its form can say that
    («рота солдат» is of a thing, and stays as it was)."""
    from debilgi.config import thought_parts_enabled

    if (not thought_parts_enabled() or what.part_of_speech != "noun"
            or _feature(what, "case") == "nominative" or [
                _feature(one, f) for f in ("case", "number", "animacy")] != [
                    "nominative", "singular", "animate"]):
        return what
    said = next((r for r in DEFAULT_MORPHOLOGY.parse_word(what.surface)
                 if r.lemma == what.lemma and r.case == "nominative"
                 and r.number == "singular"), None)
    return what if said is None else replace(
        what, grammatical_features=tuple(sorted(said.features().items())),
        grammemes=tuple(sorted(said.grammemes)))


def _subject_index(
    cards: tuple[TokenInterpretation, ...],
    content_indices: tuple[int, ...],
    predicate_index: int | None,
) -> int | None:
    before = tuple(
        index for index in content_indices if predicate_index is None or index < predicate_index
    )
    candidates = tuple(
        index
        for index in before
        if (
            cards[index].part_of_speech in {"noun", "pronoun"}
            or cards[index].entity_kind in {"person", "nickname"}
        )
        and _feature(cards[index], "case") in {None, "nominative"}
    )
    if predicate_index is not None:
        # Russian questions and colloquial speech freely place a nominative
        # subject after the predicate: "считаешь ты...?".  Do not confuse a
        # later accusative/reflexive object with that inverted subject.
        after_candidates = tuple(
            index
            for index in content_indices
            if index > predicate_index
            and (
                cards[index].part_of_speech in {"noun", "pronoun"}
                or cards[index].entity_kind in {"person", "nickname"}
            )
            and _feature(cards[index], "case") in {None, "nominative"}
        )
        if not candidates:
            candidates = after_candidates
        elif not any(cards[i].part_of_speech == "pronoun" for i in candidates):
            # A known animate subject can follow a syncretic inanimate object.
            # A guessed noun cannot displace an explicit personal subject.
            candidates += tuple(
                i
                for i in after_candidates
                if cards[i].morphology_known and _feature(cards[i], "animacy") == "animate"
            )
    if not candidates:
        # «Сколько литров накачал насос?»: what is done to is named first, by how many
        counted_first = predicate_index is not None and predicate_index >= 2 and (
            cards[predicate_index - 2].lemma == "сколько"
            and cards[predicate_index - 1].part_of_speech == "noun"
            and cards[predicate_index - 1].lemma not in _TIME_UNITS | {"раз"}
            and _feature(cards[predicate_index - 1], "case") == "genitive")
        if predicate_index is None or "intr" not in cards[predicate_index].grammemes and not (
                _wide() and (_another_is_done_to(cards, content_indices, predicate_index)
                             or counted_first)):
            return None
        # Syncretic neuter nouns are often tagged accusative ("время настало").
        # An intransitive predicate cannot govern that direct object.
        nominal = tuple(i for i in (tuple(
            i for i in content_indices if i > predicate_index
            and cards[i - 1].part_of_speech != "preposition") if _wide() and counted_first
            else before) if cards[i].part_of_speech == "noun")
        if len(nominal) != 1 or any(cards[i].part_of_speech == "adjective" for i in before):
            return None
        candidate = cards[nominal[0]]
        predicate = cards[predicate_index]
        if (
            _feature(candidate, "case") != "accusative"
            or _feature(candidate, "gender") != _feature(predicate, "gender")
            or DEFAULT_MORPHOLOGY.inflect(candidate.lemma, case="nominative")
            != candidate.surface.casefold()
        ):
            return None
        candidates = nominal
    if predicate_index is None or len(candidates) == 1:
        return candidates[0]
    predicate = cards[predicate_index]
    predicate_number = _feature(predicate, "number")
    predicate_gender = _feature(predicate, "gender")
    predicate_person = _feature(predicate, "person")

    def agreement_score(index: int) -> tuple[float, int]:
        candidate = cards[index]
        score = 0.0
        candidate_number = _feature(candidate, "number")
        candidate_gender = _feature(candidate, "gender")
        candidate_person = _feature(candidate, "person")
        if predicate_number and candidate_number:
            score += 0.58 if predicate_number == candidate_number else -0.62
        if predicate_gender and candidate_gender:
            score += 0.32 if predicate_gender == candidate_gender else -0.28
        if predicate_person and candidate_person:
            score += 0.54 if predicate_person == candidate_person else -0.50
        if candidate.part_of_speech == "pronoun":
            score += 0.16
        if candidate.lemma in {"я", "ты", "вы", "мы", "он", "она", "оно", "они"}:
            score += 0.18
        if _feature(predicate, "transitivity") == "transitive" and _can_be_accusative(candidate):
            score -= 0.22
        if (
            _feature(predicate, "transitivity") == "transitive"
            and _feature(candidate, "animacy") == "animate"
        ):
            score += 0.30
        # Proximity only breaks genuinely equivalent analyses; agreement must
        # beat the old "last noun before the verb" shortcut.
        distance = abs(predicate_index - index)
        score += max(0.0, 0.08 - distance * 0.01)
        return score, index

    return max(candidates, key=agreement_score)


def _counts(cards, index: int, content: set[int]) -> bool:
    """(``DEBILGI_THOUGHT_NUMBERS``) A number right before the thing it says how many of."""
    from debilgi.config import thought_numbers_enabled

    return (cards[index].part_of_speech == "number" and index + 1 in content
            and cards[index + 1].part_of_speech == "noun" and thought_numbers_enabled())


def _complements(
    cards: tuple[TokenInterpretation, ...],
    syntactic_indices: tuple[int, ...],
    content_indices: tuple[int, ...],
) -> tuple[ClauseComplement, ...]:
    complements: list[ClauseComplement] = []
    content_set = set(content_indices)
    for index in syntactic_indices:
        if cards[index].part_of_speech != "preposition":
            continue
        target = next(
            (
                following
                for following in range(index + 1, min(len(cards), index + 5))
                if following in content_set
                and (
                    cards[following].part_of_speech in {"noun", "pronoun", "number"}
                    or (
                        cards[following].part_of_speech is None
                        and cards[following].semantic_role == "unassigned_content"
                    )
                )
            ),
            None,
        )
        if target is None:
            continue
        object_indices = [target]
        if _counts(cards, target, content_set):
            object_indices.append(target + 1)  # «с 3 друзьями»: so many of a thing
            target += 1
        for following in range(target + 1, min(len(cards), target + 3)):
            if following not in content_set:
                break
            if cards[following].part_of_speech == "number" or (
                cards[following].part_of_speech is None
                and cards[following].semantic_role == "unassigned_content"
            ):
                object_indices.append(following)
                continue
            break
        complements.append(
            ClauseComplement(
                _complement_role(cards[index].lemma),
                index,
                tuple(object_indices),
            )
        )
    return tuple(complements)


def _coordinations(
    cards: tuple[TokenInterpretation, ...],
    syntactic_indices: tuple[int, ...],
    content_indices: tuple[int, ...],
) -> tuple[ClauseCoordination, ...]:
    """Resolve conjunctions as operators instead of semantic graph nodes."""

    content_set = set(content_indices)
    result: list[ClauseCoordination] = []
    for index in syntactic_indices:
        relation = _COORDINATION_RELATIONS.get(cards[index].lemma)
        if relation is None:
            continue
        left = next(
            (
                candidate
                for candidate in reversed(range(0, index))
                if candidate in content_set
                and cards[candidate].part_of_speech in _COORDINATABLE_PARTS
            ),
            None,
        )
        right = next(
            (
                candidate
                for candidate in range(index + 1, len(cards))
                if candidate in content_set
                and cards[candidate].part_of_speech in _COORDINATABLE_PARTS
            ),
            None,
        )
        if left is None or right is None:
            continue
        result.append(ClauseCoordination(relation, index, (left, right)))
    return tuple(result)


def _expand_coordinated_role(
    indices: tuple[int, ...],
    coordinations: tuple[ClauseCoordination, ...],
) -> tuple[int, ...]:
    expanded = list(indices)
    changed = True
    while changed:
        changed = False
        known = set(expanded)
        for coordination in coordinations:
            if not (known & set(coordination.member_indices)):
                continue
            for member in coordination.member_indices:
                if member not in known:
                    expanded.append(member)
                    known.add(member)
                    changed = True
    return tuple(sorted(expanded))


def _complement_role(preposition: str) -> str:
    if preposition in _TOPIC_PREPOSITIONS:
        return "topic"
    if preposition in _SOURCE_PREPOSITIONS:
        return "source_or_companion" if preposition in _INSTRUMENT_PREPOSITIONS else "source"
    if preposition in _LOCATION_PREPOSITIONS:
        return "location_or_destination"
    if preposition in _DESTINATION_PREPOSITIONS:
        return "destination_or_recipient"
    return "prepositional_complement"


def _roles_for_frame(frame: ClauseFrame) -> dict[int, str]:
    roles: dict[int, str] = {}
    for index in frame.vocative_indices:
        roles[index] = "vocative"
    for index in frame.subject_indices:
        roles[index] = "subject"
    if frame.predicate_index is not None:
        roles[frame.predicate_index] = "predicate"
    for index in frame.action_complement_indices:
        roles[index] = "action_complement"
    for index in frame.predicate_complement_indices:
        roles[index] = "predicate_complement"
    for index in frame.direct_object_indices:
        roles[index] = "direct_object"
    for index in frame.indirect_object_indices:
        roles[index] = "indirect_object"
    for index in frame.duration_indices:
        roles[index] = "duration"
    for index in frame.experiencer_indices:
        roles[index] = "experiencer"
    for complement in frame.complements:
        roles[complement.preposition_index] = f"complement_link:{complement.role}"
        for index in complement.object_indices:
            roles[index] = f"complement:{complement.role}"
    if frame.question_target_index is not None:
        roles[frame.question_target_index] = "question_target"
    return roles


def _dependency_arcs(
    cards: tuple[TokenInterpretation, ...],
    frames: tuple[ClauseFrame, ...],
) -> tuple[DependencyArc, ...]:
    """Project clause roles into a compact dependency graph.

    This intentionally uses only justified overt-token edges.  Implicit
    subjects and copulas stay on ``ClauseFrame`` instead of being represented
    by fake token indexes.
    """

    arcs: list[DependencyArc] = []
    for frame in frames:
        head = frame.predicate_index
        if head is None and frame.subject_indices:
            head = frame.subject_indices[0]
        if head is None:
            continue

        def connect(
            indices: tuple[int, ...],
            relation: str,
            *,
            clause_index: int = frame.clause_index,
            dependency_head: int = head,
        ) -> None:
            arcs.extend(
                DependencyArc(clause_index, dependency_head, index, relation)
                for index in indices
                if index != dependency_head
            )

        connect(frame.subject_indices, "nsubj")
        connect(frame.action_complement_indices, "xcomp")
        for object_index in frame.direct_object_indices:
            object_head = next(
                (
                    index
                    for index in reversed(frame.action_complement_indices)
                    if index < object_index
                ),
                head,
            )
            if object_index != object_head:
                arcs.append(
                    DependencyArc(
                        frame.clause_index,
                        object_head,
                        object_index,
                        "obj",
                    )
                )
        connect(frame.indirect_object_indices, "iobj")
        connect(frame.duration_indices, "obl:duration")
        connect(frame.experiencer_indices, "experiencer")
        connect(
            frame.predicate_complement_indices,
            "copular_complement" if frame.predicate_index is None else "xcomp",
        )
        for complement in frame.complements:
            for object_index in complement.object_indices:
                if object_index != head:
                    arcs.append(
                        DependencyArc(
                            frame.clause_index,
                            head,
                            object_index,
                            f"obl:{complement.role}",
                        )
                    )
                arcs.append(
                    DependencyArc(
                        frame.clause_index,
                        object_index,
                        complement.preposition_index,
                        "case",
                    )
                )
        if frame.question_target_index is not None and frame.question_target_index != head:
            arcs.append(
                DependencyArc(
                    frame.clause_index,
                    head,
                    frame.question_target_index,
                    "interrogative",
                )
            )
        if frame.negated and frame.predicate_index is not None:
            negation_index = next(
                (
                    index
                    for index in range(
                        max(frame.token_start, frame.predicate_index - 2),
                        frame.predicate_index,
                    )
                    if cards[index].lemma == "не"
                ),
                None,
            )
            if negation_index is not None:
                arcs.append(
                    DependencyArc(
                        frame.clause_index,
                        head,
                        negation_index,
                        "advmod:neg",
                    )
                )
        for coordination in frame.coordinations:
            coordination_head = coordination.member_indices[0]
            for member in coordination.member_indices[1:]:
                arcs.append(
                    DependencyArc(
                        frame.clause_index,
                        coordination_head,
                        member,
                        f"conj:{coordination.relation}",
                    )
                )
            arcs.append(
                DependencyArc(
                    frame.clause_index,
                    coordination_head,
                    coordination.conjunction_index,
                    "cc",
                )
            )

        argument_indices = tuple(
            dict.fromkeys(
                (
                    *frame.subject_indices,
                    *frame.action_complement_indices,
                    *frame.direct_object_indices,
                    *frame.indirect_object_indices,
                    *frame.predicate_complement_indices,
                    *(index for item in frame.complements for index in item.object_indices),
                )
            )
        )
        for argument_index in argument_indices:
            for modifier_index in range(max(frame.token_start, argument_index - 2), argument_index):
                if cards[modifier_index].part_of_speech in {"adjective", "participle"}:
                    arcs.append(
                        DependencyArc(
                            frame.clause_index,
                            argument_index,
                            modifier_index,
                            "amod",
                        )
                    )
    return tuple(dict.fromkeys(arcs))


def _clause_ranges(
    tokens: tuple[str, ...],
    cards: tuple[TokenInterpretation, ...],
) -> tuple[tuple[int, int], ...]:
    sentence_ranges: list[tuple[int, int]] = []
    start = 0
    for index, token in enumerate(tokens):
        if token not in _CLAUSE_END:
            continue
        if any(item[:1].isalnum() for item in tokens[start:index]):
            sentence_ranges.append((start, index))
        start = index + 1
    if any(item[:1].isalnum() for item in tokens[start:]):
        sentence_ranges.append((start, len(tokens)))

    ranges: list[tuple[int, int]] = []
    for sentence_start, sentence_end in sentence_ranges:
        boundaries: list[tuple[int, int]] = []
        for index in range(sentence_start + 1, sentence_end - 1):
            if (
                cards[index].lemma in _COORDINATION_RELATIONS
                and _has_clause_core(cards, sentence_start, index)
                and _has_clause_core(cards, index + 1, sentence_end)
                and not _too_is_its_doer(cards, sentence_start, index, sentence_end)
            ):
                boundaries.append((index, index + 1))
                continue
            if tokens[index] != ",":
                continue
            first_lexical = next(
                (
                    candidate
                    for candidate in range(sentence_start, index)
                    if cards[candidate].surface[:1].isalnum()
                    and not (
                        # A leading coordinating conjunction ("а если…, то…")
                        # does not hide the subordinate marker behind it.
                        cards[candidate].lemma in _COORDINATION_RELATIONS
                        and candidate + 1 < index
                        and cards[candidate + 1].lemma in _SUBORDINATE_MARKERS
                    )
                ),
                None,
            )
            if (
                first_lexical is not None
                and cards[first_lexical].lemma in _SUBORDINATE_MARKERS
                and _has_clause_core(cards, sentence_start, index)
                and _has_clause_core(cards, index + 1, sentence_end)
            ):
                boundaries.append((index, index + 1))
                continue
            marker_index = next(
                (
                    following
                    for following in range(index + 1, min(sentence_end, index + 3))
                    if cards[following].surface[:1].isalnum()
                ),
                None,
            )
            indirect_polar = any(cards[j].lemma == "ли" for j in range(index + 1, sentence_end))
            if (
                indirect_polar
                and _has_finite_predicate(cards, sentence_start, index)
                and _has_finite_predicate(cards, index + 1, sentence_end)
            ):
                boundaries.append((index, index + 1))
                continue
            if (
                marker_index is not None
                and (
                    role(cards[marker_index].surface) == "question"
                    or role(cards[marker_index].lemma) == "question"
                )
                and _has_clause_core(cards, sentence_start, index)
                and _has_clause_core(cards, marker_index, sentence_end)
            ):
                # A comma may introduce a new direct question rather than a
                # modifier of the preceding predicate:
                # ``вагонетка едет влево, откуда она появится``.  Keeping the
                # two finite predicates in one frame made the second one
                # disappear and downgraded the whole turn to a statement.
                boundaries.append((index, marker_index))
                continue
            if (
                marker_index is not None
                and cards[marker_index].lemma in _SUBORDINATE_MARKERS
                and _has_clause_core(cards, sentence_start, index)
                and _has_clause_core(cards, marker_index, sentence_end)
            ):
                boundaries.append((index, marker_index))
        clause_start = sentence_start
        for split_end, next_start in sorted(dict.fromkeys(boundaries)):
            if split_end < clause_start or not _has_clause_core(cards, clause_start, split_end):
                continue
            ranges.append((clause_start, split_end))
            clause_start = next_start
        if any(item[:1].isalnum() for item in tokens[clause_start:sentence_end]):
            ranges.append((clause_start, sentence_end))
    return tuple(ranges)


def _too_is_its_doer(cards: tuple[TokenInterpretation, ...], start: int, at: int,
                     end: int) -> bool:
    """«Появилась и секундная стрелка»: no two clauses, the «и» says "too" of the doer.

    So where the doing before it has no doer yet, and what follows does nothing itself and is one
    thing that agrees with that doing.
    """

    def form(card, name):
        return dict(card.grammatical_features).get(name)

    doings = [c for c in cards[start:at]
              if c.part_of_speech == "verb" and "INFN" not in c.grammemes]
    after = [c for c in cards[at + 1:end] if c.surface[:1].isalnum()]
    if not doings or _has_finite_predicate(cards, at + 1, end) or any(
            form(c, "case") == "nominative" for c in cards[start:at]
            if c.part_of_speech in {"noun", "pronoun"}):
        return False
    doing = doings[-1]
    if any(r.part_of_speech == "noun" and r.case == "nominative"
           and r.number == form(doing, "number") and form(doing, "gender") in {None, r.gender}
           for c in cards[start:at] if c.part_of_speech == "noun"
           for r in DEFAULT_MORPHOLOGY.parse_word(c.surface)):
        return False  # «смутила похожесть профиля и стреловидность»: the doer may be named
    thing = next((n for n, c in enumerate(after) if c.part_of_speech == "noun"), None)
    if thing is None or any(c.part_of_speech not in {"adjective", "participle"}
                            for c in after[:thing]) or any(
            c.part_of_speech in {"adjective", "participle", "predicate"} and form(
                c, "case") == "nominative" for c in after[thing + 1:]):
        return False
    doer = after[thing]
    genders = form(doer, "gender"), form(doing, "gender")
    return form(doer, "case") == "nominative" and form(doer, "number") == form(
        doing, "number") and (None in genders or genders[0] == genders[1]) and form(
            doing, "person") in {None, "third"}


def _range_has_question_terminal(tokens: tuple[str, ...], end: int) -> bool:
    """Apply ``?`` only to the clause immediately before that punctuation."""

    return end < len(tokens) and tokens[end] == "?"


def _has_clause_core(
    cards: tuple[TokenInterpretation, ...],
    start: int,
    end: int,
) -> bool:
    if _has_finite_predicate(cards, start, end):
        return True
    lexical = tuple(card for card in cards[start:end] if card.surface[:1].isalnum())
    has_nominal = any(card.part_of_speech in {"noun", "pronoun"} for card in lexical)
    has_question = any(
        role(card.surface) == "question" or role(card.lemma) == "question" for card in lexical
    )
    definitional = any(card.lemma == "такой" for card in lexical)
    has_property = any(
        card.part_of_speech in {"adjective", "participle", "predicate"} for card in lexical
    )
    return has_nominal and (has_question or definitional or has_property)


def _has_finite_predicate(
    cards: tuple[TokenInterpretation, ...],
    start: int,
    end: int,
) -> bool:
    return any(
        card.part_of_speech == "verb" and "INFN" not in card.grammemes for card in cards[start:end]
    )


def _clause_links(
    cards: tuple[TokenInterpretation, ...],
    frames: tuple[ClauseFrame, ...],
) -> tuple[ClauseLink, ...]:
    links: list[ClauseLink] = []
    preposed_root_indices: set[int] = set()
    if len(frames) >= 2:
        first_core_index = min(
            (
                *frames[0].subject_indices,
                *((frames[0].predicate_index,) if frames[0].predicate_index is not None else ()),
            ),
            default=frames[0].token_end,
        )
        first_marker = next(
            (
                index
                for index in range(frames[0].token_start, first_core_index)
                if cards[index].lemma in _SUBORDINATE_MARKERS
                and (
                    cards[index].semantic_role == "function_word"
                    or cards[index].part_of_speech in {"conjunction", "adverb"}
                )
            ),
            None,
        )
        if first_marker is not None:
            preposed_relation = _SUBORDINATE_MARKERS.get(cards[first_marker].lemma)
            if preposed_relation is not None:
                links.append(
                    ClauseLink(
                        frames[1].clause_index,
                        frames[0].clause_index,
                        preposed_relation,
                        first_marker,
                    )
                )
                preposed_root_indices.add(frames[1].clause_index)
    for child_index, child in enumerate(frames[1:], start=1):
        first_lexical = next(
            (
                index
                for index in range(child.token_start, child.token_end)
                if cards[index].surface[:1].isalnum()
            ),
            None,
        )
        if first_lexical is None:
            continue
        subordinate_relation = _SUBORDINATE_MARKERS.get(cards[first_lexical].lemma)
        if subordinate_relation is not None and not (
            child.clause_index in preposed_root_indices
            and child.clause_kind == "question"
            and (
                role(cards[first_lexical].surface) == "question"
                or role(cards[first_lexical].lemma) == "question"
            )
        ):
            links.append(
                ClauseLink(child_index - 1, child_index, subordinate_relation, first_lexical)
            )
            continue
        polar_marker = next(
            (i for i in range(child.token_start, child.token_end) if cards[i].lemma == "ли"), None
        )
        parent = frames[child_index - 1]
        parent_lemma = (
            cards[parent.predicate_index].lemma if parent.predicate_index is not None else None
        )
        if polar_marker is not None and parent_lemma in _INTERROGATIVE_COMPLEMENT_PREDICATES:
            links.append(
                ClauseLink(child_index - 1, child_index, "ccomp:interrogative", polar_marker)
            )
            continue
        if (
            role(cards[first_lexical].surface) == "question"
            or role(cards[first_lexical].lemma) == "question"
        ):
            parent = frames[child_index - 1]
            parent_predicate = (
                cards[parent.predicate_index].lemma if parent.predicate_index is not None else None
            )
            if parent_predicate in _INTERROGATIVE_COMPLEMENT_PREDICATES:
                links.append(
                    ClauseLink(
                        child_index - 1,
                        child_index,
                        "ccomp:interrogative",
                        first_lexical,
                    )
                )
                continue
        conjunction_index = child.token_start - 1
        if conjunction_index >= 0:
            coordination = _COORDINATION_RELATIONS.get(cards[conjunction_index].lemma)
            if coordination is not None:
                parent_index = child_index - 1
                parent_link = next(
                    (
                        item
                        for item in reversed(links)
                        if item.child_clause_index == parent_index
                        and item.relation.startswith("ccomp")
                    ),
                    None,
                )
                if parent_link is not None:
                    parent_index = parent_link.parent_clause_index
                links.append(
                    ClauseLink(
                        parent_index,
                        child_index,
                        f"coord:{coordination}",
                        conjunction_index,
                    )
                )
    return tuple(links)


def _normalize_subordinate_scope(
    cards: list[TokenInterpretation],
    frames: list[ClauseFrame],
    links: tuple[ClauseLink, ...],
) -> tuple[list[TokenInterpretation], list[ClauseFrame]]:
    """Keep subordinators and matrix question force out of embedded content."""

    frame_positions = {frame.clause_index: position for position, frame in enumerate(frames)}
    for link in links:
        if link.relation.startswith("coord:"):
            continue
        if link.relation == "ccomp:interrogative":
            parent = frames[frame_positions[link.parent_clause_index]]
            parent_lemma = (
                cards[parent.predicate_index].lemma if parent.predicate_index is not None else None
            )
            if parent.clause_kind == "command" or parent_lemma in {
                "спрашивать",
                "спросить",
                "интересоваться",
            }:
                position = frame_positions[link.child_clause_index]
                frames[position] = replace(frames[position], clause_kind="question")
                continue
        position = frame_positions.get(link.child_clause_index)
        if position is None:
            continue
        child = frames[position]
        marker_indices = {link.marker_index}
        if cards[link.marker_index].lemma == "потому":
            following = next(
                (
                    index
                    for index in range(link.marker_index + 1, child.token_end)
                    if cards[index].surface[:1].isalnum()
                ),
                None,
            )
            if following is not None and cards[following].lemma == "что":
                marker_indices.add(following)
        for index in marker_indices:
            cards[index] = replace(cards[index], semantic_role="function_word")
        question_target = child.question_target_index
        if question_target not in marker_indices and child.clause_kind != "question":
            continue
        inherited_question = child.clause_kind == "question" and (
            question_target is None or question_target in marker_indices
        )
        frames[position] = replace(
            child,
            clause_kind=(
                "command"
                if child.predicate_index is not None
                and "impr" in cards[child.predicate_index].grammemes
                else "nominal_statement"
                if child.implicit_predicate is not None
                else "statement"
                if child.predicate_index is not None
                else "fragment"
            )
            if inherited_question
            else child.clause_kind,
            question_target_index=(None if question_target in marker_indices else question_target),
        )
    return cards, frames


def _entities_by_index(
    tokens: tuple[str, ...], mentions: tuple[EntityMention, ...]
) -> dict[int, EntityMention]:
    result: dict[int, EntityMention] = {}
    for index, token in enumerate(tokens):
        normalized = normalize_word(token)
        matches = tuple(
            mention
            for mention in mentions
            if normalized == normalize_word(mention.canonical)
            or normalized in {normalize_word(item) for item in mention.surface.split()}
        )
        if matches:
            result[index] = max(matches, key=lambda item: item.confidence)
    return result


def _verb_follows_particle(tokens) -> bool:
    words = [normalize_word(token) for token in tokens]
    start = next((i for i, word in enumerate(words) if word == "что"), None)
    if start is None:
        return False
    return any(
        reading.part_of_speech in {"verb", "infinitive"}
        for token in tokens[start + 1 :]
        if token[:1].isalpha()
        for reading in DEFAULT_MORPHOLOGY.parse_word(token)
    )


def _pragmatics_by_index(tokens, cues) -> dict[int, tuple[str, ...]]:
    result: dict[int, list[str]] = {}
    for cue in cues:
        cue_terms = {normalize_word(token) for token in cue.surface.split()}
        if cue.function == "rhetorical_challenge" and not _verb_follows_particle(tokens):
            # The particle carries the challenge ("ты что рад?"); the addressee stays the
            # subject. With a verb ("ты что делаешь?") "что" is that verb's object.
            cue_terms -= {"ты", "вы"}
        for index, token in enumerate(tokens):
            if normalize_word(token) in cue_terms:
                result.setdefault(index, []).append(cue.function)
    return {index: tuple(dict.fromkeys(functions)) for index, functions in result.items()}


def _quoted_indices(tokens: tuple[str, ...]) -> frozenset[int]:
    quoted: set[int] = set()
    active = False
    for index, token in enumerate(tokens):
        if token in _QUOTE_TOKENS:
            quoted.add(index)
            active = not active
        elif active:
            quoted.add(index)
    return frozenset(quoted)


def _lexical_index(analyses: tuple[WordAnalysis, ...]) -> dict[str, WordAnalysis]:
    result: dict[str, WordAnalysis] = {}
    for analysis in analyses:
        for key in (
            normalize_word(analysis.surface_form),
            normalize_word(analysis.normalized_form),
            normalize_word(analysis.lemma or ""),
        ):
            if key:
                result.setdefault(key, analysis)
    return result


def _selected_meaning(analysis: WordAnalysis | None) -> str | None:
    if analysis is None:
        return None
    return analysis.local_meaning or analysis.selected_meaning or analysis.personal_interpretation


def _normalized_part(analysis: WordAnalysis | None) -> str | None:
    if analysis is None or analysis.part_of_speech is None:
        return None
    part = analysis.part_of_speech.casefold()
    aliases = {"noun": "noun", "npro": "pronoun", "verb": "verb", "infn": "verb"}
    return aliases.get(part, part)


def _token_confidence(
    reading: MorphologicalReading | None,
    lexical: WordAnalysis | None,
    entity: EntityMention | None,
) -> float:
    if entity is not None:
        return entity.confidence
    morphology = reading.score if reading is not None else 0.0
    lexical_confidence = lexical.confidence.form if lexical is not None else 0.0
    if reading is not None and lexical is not None:
        return min(1.0, morphology * 0.55 + lexical_confidence * 0.45)
    return max(morphology, lexical_confidence)


def _possessed_by_pp(cards, complements) -> bool:
    """(wide) One of the complements is «у» + owner: «у меня кот»."""
    return any(cards[c.preposition_index].lemma == "у" for c in complements
               if getattr(c, "preposition_index", None) is not None)


def _edge_unknowns_as_markers(cards: list) -> list:
    """(``DEBILGI_THOUGHT_FRAGMENTS``) «Я из Омска кст»: a word the dictionary does not know, at
    the very start or end of the line, where the clause is whole without it, is a word about the
    talk (as «кстати», «лол» are), not a part of the clause it stands next to."""
    words = [i for i, c in enumerate(cards) if c.surface[:1].isalnum()]
    if len(words) < 3:
        return cards
    out = list(cards)
    for i in (words[0], words[-1]):
        card = out[i]
        if card.part_of_speech is None and card.morphology_known is False and (
                card.entity_kind is None):
            out[i] = replace(card, semantic_role="pragmatic_marker")
    return out


def _states_after(text: str, word: str) -> bool:
    """What the line says after a bare «не»: a clause that asks nothing."""
    at = text.casefold().find(word.casefold())
    rest = text[at + len(word):].lstrip(" ,.!)(…") if at >= 0 else ""
    if not rest:
        return True  # «Не.» alone is the answer word
    if "?" in rest:
        return False
    after = _cached_structure(rest)
    return bool(after.clauses) and all(
        c.question_target_index is None and c.clause_kind != "question" for c in after.clauses)


def _bare_negations_as_answers(cards: list, text: str) -> list:
    """(``DEBILGI_THOUGHT_FRAGMENTS``) «Не, я из Бишкека»: a negating particle with no word after
    it to negate is the answer word «нет» said short, the way people say it in chat. It takes the
    reading the dictionary gives «нет», so a correction, a polar answer and the stripped answer word
    all see it; the written word stays as it was. Only before a statement: «не, ты чё» pushes
    back and asks, it puts nothing right."""
    out = list(cards)
    for i, card in enumerate(out):
        if card.lemma != "не" or card.part_of_speech != "particle":
            continue
        after = next((c for c in out[i + 1:]), None)
        if after is not None and after.surface[:1].isalnum():
            continue
        before = next((c for c in reversed(out[:i]) if c.surface[:1].isalnum()), None)
        if before is not None and not any(
                c.surface in {",", ".", "!", "?", "…", ")", "("} for c in out[out.index(before):i]):
            continue
        if not _states_after(text, card.surface):
            continue
        answer = _cached_structure("нет").tokens[0]
        out[i] = replace(
            answer, index=card.index, clause_index=card.clause_index, surface=card.surface,
            normalized=card.normalized, corrected_form=card.corrected_form,
            confidence=card.confidence)
    return out


def _fragments() -> bool:
    from debilgi.config import thought_fragments_enabled

    return thought_fragments_enabled()


def _wide() -> bool:
    from debilgi.config import thought_wide_enabled

    return thought_wide_enabled()


def _feature(card: TokenInterpretation, name: str) -> str | None:
    return dict(card.grammatical_features).get(name)


def _can_be_accusative(card: TokenInterpretation) -> bool:
    if _feature(card, "case") == "accusative":
        return True
    return any(
        reading.lemma == card.lemma
        and reading.part_of_speech == card.part_of_speech
        and reading.case == "accusative"
        for reading in DEFAULT_MORPHOLOGY.parse_word(card.corrected_form or card.surface)
    )


@by_voice(512)
def bind_utterance(
    structure: StructuredUtterance,
    *,
    source_event_id: str,
    speaker_id: int | None,
    addressee_id: int | None,
    agent_id: int | None,
    observed_at: datetime,
    entity_analysis: EntityAnalysis | None = None,
    previous_event_id: str | None = None,
) -> StructuredUtterance:
    """Bind syntax to its source; changing grammatical perspective never changes refs."""

    def person(value: int | None, role: str) -> ParticipantRef:
        return ParticipantRef(
            f"discord:user:{value}" if value is not None else f"{source_event_id}:{role}",
            resolved=value is not None,
        )

    participants = {
        "speaker": person(speaker_id, "speaker"),
        "addressee": person(addressee_id, "addressee"),
        "agent": person(agent_id, "agent"),
    }
    entity_analysis = entity_analysis or EntityAnalysis((), (), ())
    mentions = _entities_by_index(
        tuple(t.surface for t in structure.tokens), entity_analysis.mentions
    )
    tokens = []
    unresolved = list(structure.unresolved_slots)
    for token in structure.tokens:
        mention = mentions.get(token.index)
        ref = participants.get(
            "speaker"
            if token.lemma in {"я", "мы", "мой", "наш"}
            else "addressee"
            if token.lemma in {"ты", "вы", "твой", "ваш"}
            else ""
        )
        if token.lemma in {"мы", "вы", "наш", "ваш"}:
            ref = ParticipantRef(
                f"{source_event_id}:group:{token.lemma}",
                kind="group",
                resolved=False,
            )
        if mention is not None and mention.entity_id is not None:
            ref = person(mention.entity_id, "mention")
        elif token.entity_id is not None:
            ref = person(token.entity_id, "mention")
        elif token.lemma in {"он", "она", "оно", "они", "себя", "свой"}:
            ref = ParticipantRef(f"{source_event_id}:reference:{token.index}", resolved=False)
        elif mention is not None and mention.kind == "person":
            ref = ParticipantRef(f"{source_event_id}:named:{mention.canonical}", resolved=False)
        if ref is not None and not ref.resolved and token.lemma not in {"себя", "свой"}:
            unresolved.append(
                UnresolvedSlot(
                    token.clause_index or 0, token.semantic_role, "unresolved_participant"
                )
            )
        tokens.append(
            replace(
                token,
                participant=ref,
                entity_id=mention.entity_id if mention else token.entity_id,
                entity_kind=mention.kind if mention else token.entity_kind,
            )
        )
    clauses = []
    for clause in structure.clauses:
        time = clause.semantic_time
        deictics = [
            t.lemma
            for t in tokens[clause.token_start : clause.token_end]
            if t.lemma in {*_RELATIVE_DAYS, "сейчас"}
        ]
        deictic = deictics[0] if len(set(deictics)) == 1 else None
        start = end = None
        if deictic in _RELATIVE_DAYS:
            start = observed_at.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
                days=_RELATIVE_DAYS[deictic]
            )
            end = start + timedelta(days=1)
        elif deictic == "сейчас":
            start = end = observed_at
        if len(set(deictics)) > 1:
            unresolved.append(UnresolvedSlot(clause.clause_index, "time", "conflicting_deictics"))
        subject_ref = next(
            (tokens[i].participant for i in clause.subject_indices if tokens[i].participant), None
        )
        if subject_ref is None and clause.implicit_subject in participants:
            subject_ref = participants[clause.implicit_subject]
        if subject_ref is None and clause.implicit_subject == "previous_clause_subject":
            parent = next(
                (
                    link.parent_clause_index
                    for link in structure.clause_links
                    if link.child_clause_index == clause.clause_index
                    and link.relation.startswith("coord:")
                ),
                None,
            )
            if parent is not None and parent < len(clauses):
                subject_ref = clauses[parent].subject_ref
        if subject_ref is None and clause.subject_indices and own_word_enabled() and (
                tokens[clause.subject_indices[0]].part_of_speech == "noun"):
            # («Наша группа называет себя …»: whoever is named does it to themselves)
            itself = ParticipantRef(f"{source_event_id}:named:"
                                    f"{tokens[clause.subject_indices[0]].lemma}", resolved=False)
        else:
            itself = subject_ref
        for i in range(clause.token_start, clause.token_end):
            if tokens[i].lemma in {"себя", "свой"}:
                if itself is not None:
                    tokens[i] = replace(tokens[i], participant=itself)
                else:
                    unresolved.append(
                        UnresolvedSlot(
                            clause.clause_index, tokens[i].semantic_role, "unresolved_participant"
                        )
                    )
        clauses.append(
            replace(
                clause,
                subject_ref=subject_ref,
                semantic_time=replace(
                    time,
                    anchor=observed_at.isoformat(),
                    start=start.isoformat() if start is not None else None,
                    end=end.isoformat() if end is not None else None,
                    deictic=deictic,
                ),
            )
        )
    return replace(
        structure,
        tokens=tuple(tokens),
        clauses=tuple(clauses),
        source_event_id=source_event_id,
        participants=tuple(participants.items()),
        unresolved_slots=tuple(unresolved),
        corrections=tuple(
            replace(c, target_event_id=previous_event_id) for c in structure.corrections
        ),
    )


def analytic_future_events(structure: StructuredUtterance) -> dict[int, TokenInterpretation]:
    """Auxiliary «быть» index -> the infinitive naming the event (буду молчать).

    Opt-in helper: the general parse keeps the auxiliary as the clause predicate.
    """
    events = {}
    for clause in structure.clauses:
        head = (structure.tokens[clause.predicate_index]
                if clause.predicate_index is not None else None)
        actions = [structure.tokens[i] for i in clause.action_complement_indices
                   if "INFN" in structure.tokens[i].grammemes]
        if (head is not None and head.lemma == "быть" and len(actions) == 1
                and dict(head.grammatical_features).get("tense") == "future"):
            events[head.index] = actions[0]
    return events
