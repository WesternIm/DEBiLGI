"""Productive Russian NLG over semantic roles, not authored reply templates.

The input is a small dependency-like thought: a predicate, its arguments and
discourse features.  The realizer chooses a role order, inflects every lexeme
and assembles a sentence.  No complete response wording is stored here.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, replace

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.structured_utterance import (
    PARSER_VERSION,
    SemanticScope,
    SemanticTime,
    StructuredUtterance,
)
from debilgi.language.valency import assess_predicate_valency, governed_object_case

_ARGUMENT_ROLES = frozenset(
    {
        "subject",
        "direct_object",
        "indirect_object",
        "predicate_complement",
        "action_complement",
        "instrumental",
        "manner",
        "cause",
        "location",
        "topic",
        "comparison",
    }
)
_CORE_ROLE_ORDER = (
    "subject",
    "negation",
    "predicate",
    "indirect_object",
    "direct_object",
    "predicate_complement",
    "action_complement",
    "instrumental",
    "manner",
    "cause",
    "location",
    "topic",
    "comparison",
)
_QUESTION_FOCUS_LEMMAS = frozenset(
    {
        "где",
        "зачем",
        "как",
        "какой",
        "когда",
        "кто",
        "куда",
        "откуда",
        "почему",
        "сколько",
        "что",
    }
)


@dataclass(frozen=True, slots=True)
class ConceptLexeme:
    lemma: str
    surface: str
    part_of_speech: str | None = None
    features: tuple[tuple[str, str], ...] = ()
    entity_kind: str | None = None
    participant_ref: str | None = None


@dataclass(frozen=True, slots=True)
class ConceptArgument:
    head: ConceptLexeme
    modifiers: tuple[ConceptLexeme, ...] = ()
    preposition: str | None = None
    grammatical_case: str | None = None
    postmodifiers: tuple[ConceptLexeme, ...] = ()


@dataclass(frozen=True, slots=True)
class SemanticDependency:
    """One argument of a thought.

    ``head`` is the tree link (stage 4.24): the role of the dependency whose word governs this
    argument, ``None`` for the clause predicate. The default keeps every historical thought, its
    ``proposition_key`` and its readers unchanged; only an opt-in reader (``parse_proposition(
    tree=True)``) or a planner that knows the attachment (the object of «быть» in «хотел бы быть
    собакой») fills it.
    """

    role: str
    argument: ConceptArgument
    head: str | None = None


NAMES_IT = "names_it"  # what a thing is, told to one who asked «что такое …?»


def identity_graph(value) -> dict:
    """``asdict`` as it was before the ``head`` link existed: an unattached dependency
    (``head is None``, every historical thought) has no ``head`` key, so ids and keys hashed
    from the graph stay byte for byte what they were."""

    def clean(item):
        if isinstance(item, dict):
            return {k: clean(v) for k, v in item.items() if not (k == "head" and v is None)}
        if isinstance(item, tuple):
            return tuple(clean(v) for v in item)
        if isinstance(item, list):
            return [clean(v) for v in item]
        return item

    return clean(asdict(value))


@dataclass(frozen=True, slots=True)
class ClauseThought:
    """A proposition selected by reasoning before any surface wording exists."""

    predicate: ConceptLexeme
    dependencies: tuple[SemanticDependency, ...]
    clause_kind: str = "statement"
    negated: bool = False
    response_polarity: bool | None = None
    focus_role: str | None = None
    confidence: float = 0.0
    evidence: tuple[str, ...] = ()
    predicate_class: str = "lexical"
    semantic_time: SemanticTime = SemanticTime()
    scopes: tuple[SemanticScope, ...] = ()
    parser_version: str = PARSER_VERSION
    source_event_id: str | None = None


@dataclass(frozen=True, slots=True)
class DependencyPattern:
    """An observed order of abstract roles; raw words are deliberately absent."""

    roles: tuple[str, ...]
    clause_kind: str = "statement"
    confidence: float = 0.5
    evidence_count: int = 1
    source: str = "observed"
    construction_id: str | None = None
    predicate_class: str = "any"
    required_roles: tuple[str, ...] = ()
    optional_roles: tuple[str, ...] = ()
    focus_role: str | None = None
    negation_mode: str = "any"
    utility: float = 0.0

    @property
    def valid(self) -> bool:
        if self.predicate_class == "dialogue_act":
            return bool(self.roles) and self.roles == tuple(
                f"act:{i}" for i in range(len(self.roles)))
        allowed = {*_ARGUMENT_ROLES, "predicate", "negation"}
        role_set = set(self.roles)
        negation_index = self.roles.index("negation") if "negation" in role_set else None
        predicate_index = self.roles.index("predicate") if "predicate" in role_set else None
        return (
            bool(self.roles)
            and len(self.roles) == len(set(self.roles))
            and role_set <= allowed
            # Every runtime thought has an explicit subject.  A learned order
            # without either core anchor used to append the missing anchor at
            # the end and produced surfaces such as ``разбил зеркало я``.
            and {"subject", "predicate"} <= role_set
            # In the single-clause constructions represented here, ``не``
            # scopes over the finite predicate.  Detached negation belongs to
            # a different construction and must not be guessed from a noisy
            # lesson.
            and (
                negation_index is None
                or predicate_index is not None
                and negation_index + 1 == predicate_index
            )
            and self.clause_kind in {"statement", "question", "any"}
            and self.predicate_class
            in {
                "any",
                "lexical",
                "modal",
                "existential",
                "copular",
            }
            and set(self.required_roles) <= set(self.roles)
            and set(self.optional_roles) <= set(self.roles)
            and not (set(self.required_roles) & set(self.optional_roles))
            and (self.focus_role is None or self.focus_role in self.roles)
            and self.negation_mode in {"any", "required", "forbidden"}
            and not (self.negation_mode == "required" and "negation" not in role_set)
            and not (self.negation_mode == "forbidden" and "negation" in role_set)
            and -1.0 <= self.utility <= 1.0
        )


@dataclass(frozen=True, slots=True)
class ProductiveSurface:
    text: str
    role_order: tuple[str, ...]
    confidence: float
    source: str
    construction_id: str | None = None


def dependency_pattern_id(pattern: DependencyPattern) -> str:
    """Return a stable identity for a word-free construction."""

    material = "|".join(
        (
            pattern.clause_kind,
            pattern.predicate_class,
            ",".join(pattern.roles),
            ",".join(pattern.required_roles),
            ",".join(pattern.optional_roles),
            pattern.focus_role or "",
            pattern.negation_mode,
        )
    )
    return f"construction:{hashlib.sha256(material.encode('utf-8')).hexdigest()[:24]}"


def productive_pattern_curriculum() -> tuple[DependencyPattern, ...]:
    """Return safe word-free Russian constructions used before organic feedback.

    These are grammatical priors, not prompt/answer pairs.  They only describe
    dependency slots, so new predicates and objects are still chosen by the
    local reasoner at runtime.
    """

    specifications = (
        DependencyPattern(
            ("subject", "predicate", "direct_object"),
            clause_kind="statement",
            predicate_class="lexical",
            required_roles=("subject", "predicate"),
            optional_roles=("direct_object",),
            negation_mode="forbidden",
            confidence=0.97,
            evidence_count=16,
            source="productive_curriculum",
        ),
        DependencyPattern(
            ("subject", "negation", "predicate", "direct_object"),
            clause_kind="statement",
            predicate_class="lexical",
            required_roles=("subject", "predicate", "negation"),
            optional_roles=("direct_object",),
            negation_mode="required",
            confidence=0.98,
            evidence_count=16,
            source="productive_curriculum",
        ),
        DependencyPattern(
            ("direct_object", "subject", "predicate"),
            clause_kind="statement",
            predicate_class="lexical",
            required_roles=("subject", "predicate"),
            optional_roles=("direct_object",),
            focus_role="direct_object",
            negation_mode="forbidden",
            confidence=0.91,
            evidence_count=12,
            source="productive_curriculum",
        ),
        DependencyPattern(
            (
                "subject",
                "predicate",
                "action_complement",
                "direct_object",
            ),
            clause_kind="statement",
            predicate_class="modal",
            required_roles=("subject", "predicate", "action_complement"),
            optional_roles=("direct_object",),
            negation_mode="forbidden",
            confidence=0.97,
            evidence_count=16,
            source="productive_curriculum",
        ),
        DependencyPattern(
            (
                "subject",
                "negation",
                "predicate",
                "action_complement",
                "direct_object",
            ),
            clause_kind="statement",
            predicate_class="modal",
            required_roles=(
                "subject",
                "predicate",
                "negation",
                "action_complement",
            ),
            optional_roles=("direct_object",),
            negation_mode="required",
            confidence=0.98,
            evidence_count=16,
            source="productive_curriculum",
        ),
        DependencyPattern(
            ("subject", "predicate", "predicate_complement"),
            clause_kind="statement",
            predicate_class="copular",
            required_roles=("subject", "predicate", "predicate_complement"),
            negation_mode="forbidden",
            confidence=0.96,
            evidence_count=14,
            source="productive_curriculum",
        ),
        DependencyPattern(
            ("location", "predicate", "subject", "topic"),
            clause_kind="statement",
            predicate_class="existential",
            required_roles=("subject", "predicate"),
            optional_roles=("location", "topic"),
            negation_mode="forbidden",
            confidence=0.95,
            evidence_count=14,
            source="productive_curriculum",
        ),
        DependencyPattern(
            ("subject", "negation", "predicate", "topic"),
            clause_kind="statement",
            predicate_class="existential",
            required_roles=("subject", "predicate", "negation"),
            optional_roles=("topic",),
            negation_mode="required",
            confidence=0.96,
            evidence_count=14,
            source="productive_curriculum",
        ),
        DependencyPattern(
            ("subject", "predicate", "direct_object"),
            clause_kind="question",
            predicate_class="lexical",
            required_roles=("subject", "predicate"),
            optional_roles=("direct_object",),
            negation_mode="forbidden",
            confidence=0.95,
            evidence_count=14,
            source="productive_curriculum",
        ),
    )
    return tuple(
        replace(pattern, construction_id=dependency_pattern_id(pattern))
        for pattern in specifications
        if pattern.valid
    )


def unresolved_answer_thought(*, confidence: float = 0.62) -> ClauseThought:
    """Represent an honest answer gap as meaning instead of a fallback string."""

    return ClauseThought(
        predicate=ConceptLexeme(
            "знать",
            "знаю",
            "verb",
            (("tense", "present"), ("number", "singular"), ("person", "first")),
        ),
        dependencies=(
            SemanticDependency(
                "subject",
                ConceptArgument(
                    ConceptLexeme(
                        "я",
                        "я",
                        "pronoun",
                        (("number", "singular"), ("person", "first")),
                    )
                ),
            ),
            SemanticDependency(
                "direct_object",
                ConceptArgument(
                    ConceptLexeme("ответ", "ответ", "noun"),
                    grammatical_case="genitive",
                ),
            ),
            SemanticDependency(
                "topic",
                ConceptArgument(
                    ConceptLexeme(
                        "вопрос",
                        "вопрос",
                        "noun",
                        (("number", "singular"), ("gender", "masculine")),
                    ),
                    modifiers=(ConceptLexeme("этот", "этот", "adjective"),),
                    preposition="на",
                    grammatical_case="accusative",
                ),
            ),
        ),
        negated=True,
        confidence=confidence,
        evidence=("no_grounded_answer",),
    )


def observe_dependency_patterns(
    structure: StructuredUtterance,
) -> tuple[DependencyPattern, ...]:
    """Abstract locally parsed sentences into reusable, word-free role orders."""

    patterns: list[DependencyPattern] = []
    seen: set[tuple[str, ...]] = set()
    for clause in structure.clauses:
        if clause.predicate_index is None or not clause.subject_indices:
            continue
        positioned: list[tuple[int, str]] = [
            (min(clause.subject_indices), "subject"),
            (clause.predicate_index, "predicate"),
        ]
        for indices, role in (
            (clause.action_complement_indices, "action_complement"),
            (clause.direct_object_indices, "direct_object"),
            (clause.indirect_object_indices, "indirect_object"),
            (clause.predicate_complement_indices, "predicate_complement"),
        ):
            if indices:
                positioned.append((min(indices), role))
        if clause.negated:
            negation_index = next(
                (
                    token.index
                    for token in structure.tokens[clause.token_start : clause.token_end]
                    if token.lemma == "не"
                ),
                clause.predicate_index - 1,
            )
            positioned.append((negation_index, "negation"))
        roles = tuple(
            dict.fromkeys(role for _, role in sorted(positioned, key=lambda item: item[0]))
        )
        clause_kind = (
            clause.clause_kind if clause.clause_kind in {"statement", "question"} else "any"
        )
        predicate_class = _observed_predicate_class(structure, clause.predicate_index, clause)
        focus_role = _observed_focus_role(clause)
        required_roles = tuple(role for role in roles if role in {"subject", "predicate"})
        optional_roles = tuple(role for role in roles if role not in required_roles)
        pattern = DependencyPattern(
            roles=roles,
            clause_kind=clause_kind,
            confidence=clause.confidence,
            source="local_parse",
            predicate_class=predicate_class,
            required_roles=required_roles,
            optional_roles=optional_roles,
            focus_role=focus_role,
            negation_mode="required" if clause.negated else "forbidden",
        )
        pattern = replace(pattern, construction_id=dependency_pattern_id(pattern))
        if pattern.valid and pattern.roles not in seen:
            seen.add(pattern.roles)
            patterns.append(pattern)
    return tuple(patterns)


def realize_argument(
    argument: ConceptArgument, *, predicate_lemma: str = "", role: str = "direct_object"
) -> str:
    """Render one selected semantic argument for a focused answer."""
    case = _case_for_role(predicate_lemma, role, argument)
    return _render_argument(argument, case=case)


def _called(thought: ClauseThought) -> tuple[ProductiveSurface, ...] | None:
    """(``DEBILGI_THOUGHT_PARTS``) «Тебя зовут Коля», not «ты называешься Коля»: someone who has
    a name is called by it."""
    from debilgi.config import thought_parts_enabled

    roles = {d.role: d.argument for d in thought.dependencies}
    who, name = roles.get("subject"), roles.get("predicate_complement")
    if thought.predicate.lemma != "называться" or len(thought.dependencies) != 2 or (
            who is None or name is None or not thought_parts_enabled()
            or thought.semantic_time is not None and thought.semantic_time.tense not in {
                None, "present"}):
        return None
    someone = who.head.part_of_speech == "pronoun" or dict(who.head.features).get(
        "animacy") == "animate" or bool(who.head.entity_kind)
    whom = someone and realize_argument(
        replace(who, grammatical_case="accusative"), predicate_lemma="звать", role="direct_object")
    if not whom:
        return None
    if thought.clause_kind == "question":
        return (ProductiveSurface(text=f"Как {whom} зовут?", role_order=(
            "predicate_complement", "subject", "predicate"), confidence=0.9,
            source="productive_grammar"),)
    if thought.negated:
        return None
    said = f"{whom} зовут {name.head.surface[:1].upper()}{name.head.surface[1:]}."
    return (ProductiveSurface(
        text=said[:1].upper() + said[1:], confidence=0.9, source="productive_grammar",
        role_order=("subject", "predicate", "predicate_complement")),)


def _limited(said: ProductiveSurface, doing: str) -> ProductiveSurface | None:
    """The line with «только» right before the doing."""
    for word in re.finditer(r"[^\W_]+", said.text):
        if any(r.lemma == doing and r.part_of_speech == "verb"
               for r in DEFAULT_MORPHOLOGY.parse_word(word.group().casefold())):
            before, after = said.text[:word.start()], said.text[word.start():]
            text = f"{before}только {after}" if before else (
                f"Только {after[:1].lower()}{after[1:]}")
            return replace(said, text=text)
    return None


def realize_thought(
    thought: ClauseThought,
    patterns: tuple[DependencyPattern, ...] = (),
    *,
    limit: int = 6,
) -> tuple[ProductiveSurface, ...]:
    """Realize several grammatical role orders without retrieving a reply.

    With ``DEBILGI_GRAMMARIAN=1`` the personal network of ``language/grammarian.py`` words the
    plan first; when it refuses (low confidence, an incomplete or unsupported plan, an error) —
    and always when the flag is off — the deterministic realizer below answers exactly as
    before. The network's surface, when accepted, stands first and the deterministic ones
    follow as alternatives for the reader check of the composer.
    """
    if written := next((e for e in thought.evidence if e.startswith("written:")), None):
        # (numbers) an answer in signs is said in signs («2 + 3 = 5»)
        return (ProductiveSurface(written[len("written:"):], ("subject",), 1.0, "written"),)
    if any(d.role == "measure" for d in thought.dependencies):
        from debilgi.language.measured import say_measured

        return say_measured(thought, lambda t: realize_thought(t, patterns, limit=limit))
    from debilgi.language import because, purpose

    if (cause := because.bare(thought)) is not None:
        from debilgi.language.semantic_graph import called

        def named(t: ClauseThought, text: str) -> bool:
            first = t.dependencies[0].argument if t.dependencies else None
            return first is not None and text.startswith(
                first.head.surface[:1].upper()) and called(first.head)

        rest = ()
        if (other := because.the_other(thought)) is not None:
            words = next((s.text for s in realize_thought(other, patterns, limit=1)), None)
            if words is None:
                return ()
            rest = ((words, named(other, words)),)
        return tuple(replace(s, text=because.said((s.text, named(cause, s.text)), *rest))
                     for s in realize_thought(cause, patterns, limit=limit))
    if (whole := purpose.said(thought, lambda t: realize_thought(t, patterns, limit=limit))
            ) is not None:
        return whole
    condition = next((d for d in thought.dependencies if d.role == "condition"), None)
    if condition is not None:
        # what holds only under a condition is never said without it
        bare = replace(thought, dependencies=tuple(
            d for d in thought.dependencies if d is not condition))
        under = condition.argument.head.surface
        return tuple(replace(s, text=f"{s.text.rstrip(' .!?…')}, {under}.")
                     for s in realize_thought(bare, patterns, limit=limit))
    speech = next((d for d in thought.dependencies if d.role == "content"
                   and d.argument.head.part_of_speech == "speech"), None)
    if speech is not None:
        bare = replace(thought, dependencies=tuple(
            d for d in thought.dependencies if d is not speech))
        return tuple(replace(
            s, text=f"{s.text.rstrip(' .!?…')}: «{speech.argument.head.surface}»")
            for s in realize_thought(bare, patterns, limit=limit))
    unread = next((d for d in thought.dependencies if d.role in {
            "unread", "time", "topic", "predicate_complement"} and (
        d.argument.head.part_of_speech == "clause")), None)
    if unread is not None:
        # when it was, and the piece no one understood, are said as they were heard
        bare = replace(thought, dependencies=tuple(
            d for d in thought.dependencies if d is not unread))
        rest = f" {unread.argument.head.surface}".replace(" ,", ",", 1)
        return tuple(
            replace(s, text=re.sub(
                r"\s*([.!?…]*)\s*$", lambda end: rest + end[1], s.text, count=1))
            for s in realize_thought(bare, patterns, limit=limit))
    called = _called(thought)
    if called is not None:
        return called
    from debilgi.language.being import said as said_being
    from debilgi.language.no_doer import said as said_of_none
    from debilgi.language.together import said as said_changing

    if (words := said_being(thought) or said_changing(thought) or said_of_none(
            thought)) is not None:
        return (ProductiveSurface(
            text=_close_sentence(thought, words), confidence=thought.confidence,
            role_order=tuple(d.role for d in thought.dependencies), source="being",
            construction_id=None),)
    limits = next((d for d in thought.dependencies if d.role == "manner"
                   and d.argument.head.lemma == "только"), None)
    if limits is not None:
        # «Вася только начал курить»: it stands right before the doing it limits
        bare = replace(thought, dependencies=tuple(
            d for d in thought.dependencies if d is not limits))
        return tuple(said for s in realize_thought(bare, patterns, limit=limit)
                     if (said := _limited(s, thought.predicate.lemma)) is not None)
    if any(d.role.startswith("beside:") for d in thought.dependencies):
        from debilgi.language.joined import said_together

        return said_together(
            thought, lambda bare: realize_thought(bare, patterns, limit=limit), realize_argument)
    toward = _toward(thought)
    if toward:
        # «Артём должен Кире 700 рублей»: to whom and what come after the quality
        bare = replace(thought, dependencies=tuple(
            d for d in thought.dependencies if d not in toward))
        more = " ".join(realize_argument(
            d.argument, predicate_lemma=thought.predicate.lemma, role=d.role) or "" for d in toward)
        return tuple(replace(s, text=re.sub(r"\s*([.!?…]*)\s*$", lambda end: (
            f" {more}{end[1]}"), s.text, count=1))
            for s in realize_thought(bare, patterns, limit=limit))
    again = _said_again(thought)
    if again is not None:
        # «с компанией … по договору …»: two things of one kind are both said, in their order
        bare = replace(thought, dependencies=tuple(
            d for d in thought.dependencies if d is not again))
        more = realize_argument(
            again.argument, predicate_lemma=thought.predicate.lemma, role=again.role)
        return tuple(replace(s, text=re.sub(r"\s*([.!?…]*)\s*$", lambda end: (
            f" {more}{end[1]}"), s.text, count=1))
            for s in realize_thought(bare, patterns, limit=limit)) if more else ()
    surfaces = tuple(
        replace(s, text=re.sub(r",+(\s*[.!?…]*)\s*$", r"\1", s.text)) if "," in s.text[-4:] else s
        for s in _realize_thought_deterministic(thought, patterns, limit=limit))
    from debilgi.language import grammarian

    if not grammarian.enabled() or not surfaces or thought.predicate_class == "dialogue_act":
        return surfaces
    if len(patterns) == 1:
        # one explicit pattern is an order the caller demands (an embedded question, a short
        # act): not the network's to choose
        grammarian.note_fallback(thought, "order_fixed_by_caller")
        return surfaces
    answer, _record = grammarian.realize(thought)
    if answer is None:
        return surfaces
    text = _close_sentence(thought, answer.body)
    if not text:
        return surfaces
    seen = " ".join(text.casefold().split())
    network = ProductiveSurface(
        text=text,
        role_order=answer.role_order,
        confidence=min(thought.confidence, answer.confidence),
        source="grammarian",
        construction_id=None,
    )
    rest = tuple(s for s in surfaces if " ".join(s.text.casefold().split()) != seen)
    return (network, *rest)[: max(1, min(limit, 12))]


def _toward(thought: ClauseThought) -> tuple:
    """(``DEBILGI_THOUGHT_PARTS``) To whom and what, of a quality that is had toward someone."""
    from debilgi.config import thought_parts_enabled

    if not thought_parts_enabled() or thought.predicate.lemma != "быть" or not any(
            d.role == "predicate_complement" and d.argument.head.part_of_speech in {
                "adjective", "participle"} for d in thought.dependencies) or (
            thought.focus_role in {"indirect_object", "direct_object"}
            and thought.clause_kind == "question"):
        return ()
    return tuple(sorted((d for d in thought.dependencies if not d.argument.preposition
                         and d.role in {"indirect_object", "direct_object"}),
                        key=lambda d: d.role == "direct_object"))


def _said_again(thought: ClauseThought):
    """(``DEBILGI_THOUGHT_PARTS``) The last part of a thought whose place another one before it
    already holds: a wording by places would say only one of them."""
    from debilgi.config import thought_parts_enabled

    if not thought_parts_enabled():
        return None
    held = [d.role for d in thought.dependencies]
    return next((d for i, d in reversed(list(enumerate(thought.dependencies)))
                 if d.argument.preposition and d.role in held[:i]), None)


OF_WHAT = (("written", "чего"),)  # («Чего достиг Дима?»: it may ask of what after all)


def of_what_or_why(thought: ClauseThought) -> ClauseThought:
    """«Чего боится Ларс?» asks what he fears, «Чего ты молчишь?» asks why: which it is hangs on
    whether the doing is known to take such a thing."""
    asked = next((d for d in thought.dependencies if d.role == "manner"
                  and d.argument.head.lemma == "чего"), None)
    if asked is None or thought.focus_role not in {None, "manner"}:
        return thought
    role, word = ("direct_object", ConceptArgument(
        ConceptLexeme("что", "чего", "pronoun", (("case", "genitive"),)),
        grammatical_case="genitive")) if governed_object_case(
            thought.predicate.lemma, "direct_object", "") == "genitive" else (
            "cause", ConceptArgument(ConceptLexeme("почему", "почему", "adverb", OF_WHAT)))
    return replace(thought, focus_role=role, dependencies=tuple(
        replace(d, role=role, argument=word) if d is asked else d for d in thought.dependencies))


def _close_sentence(thought: ClauseThought, body: str) -> str:
    """The answer marker, the capital and the sentence end of a clause (shared by realizers)."""
    if thought.response_polarity is not None:
        marker = "Да" if thought.response_polarity else "Нет"
        body = f"{marker}, {body}"
    if "guess" in thought.evidence:
        # (rules) a guess is said only with the word the speaker took from how people say it
        word = next((e[6:] for e in thought.evidence if e.startswith("hedge:")), None)
        if word is None:
            return ""
        body = f"{word}, {body}"
    punctuation = "?" if thought.clause_kind == "question" else "."
    body = body.strip(" .!?…")
    if re.match(r"[a-z]+[A-Z]", body):
        return body + punctuation  # («iPhone» is so at the beginning too)
    return body[:1].upper() + body[1:] + punctuation if body else ""


def _roles() -> bool:
    from debilgi.config import thought_roles_enabled

    return thought_roles_enabled()


def serves_as_heard(head: ConceptLexeme, case: str | None, number: str | None) -> bool:
    """«цветы» beside «цветки»: of two forms that say the same, the one heard is said."""
    return head.part_of_speech == "noun" and head.surface.islower() and any(
        r.lemma == head.lemma and r.corrected_form is None and r.case == case
        and r.number == number for r in DEFAULT_MORPHOLOGY.parse_word(head.surface))


def _thought_parts() -> bool:
    from debilgi.config import thought_parts_enabled

    return thought_parts_enabled()


def _thought_content() -> bool:
    from debilgi.config import thought_content_enabled

    return thought_content_enabled()


def _thought_language() -> bool:
    from debilgi.config import thought_language_enabled

    return thought_language_enabled()


def _realize_thought_deterministic(
    thought: ClauseThought,
    patterns: tuple[DependencyPattern, ...] = (),
    *,
    limit: int = 6,
) -> tuple[ProductiveSurface, ...]:
    if thought.predicate_class == "dialogue_act":
        import re

        order = tuple(d.role for d in thought.dependencies)
        pattern = next((p for p in patterns if p.valid and p.predicate_class == "dialogue_act"
                        and p.roles == order), None)
        if pattern is None:
            return ()
        words = []
        for item in thought.dependencies:
            if not item.role.startswith("act:"):
                return ()
            lexeme = item.argument.head
            features = dict(lexeme.features)
            if features.get("number") == "plural":
                features.pop("gender", None)
            word = (DEFAULT_MORPHOLOGY.inflect(lexeme.lemma, **features)
                    if features else lexeme.surface)
            if not word:
                return ()
            words.append(word)
        text = re.sub(r"\s+([,.!?;:)])", r"\1", " ".join(words))
        return ((ProductiveSurface(text, tuple(d.role for d in thought.dependencies),
                                   thought.confidence, "dialogue_act", None),) if text else ())
    role_values = {item.role: item.argument for item in thought.dependencies}
    if "subject" not in role_values or not thought.predicate.lemma:
        return ()
    predicate_roles = set(role_values)
    if (
        (thought.predicate.lemma in {"мочь", "уметь", "хотеть"}
         or thought.predicate_class == "modal" and (_thought_content() or _thought_language()))
        and "action_complement" in predicate_roles
    ):
        # Arguments of the embedded action aren't arguments of the modal.
        predicate_roles = {"subject", "action_complement"}
    heads = {item.role: item.head for item in thought.dependencies if item.head}
    # A comparison and the arguments of an embedded verb are not arguments of the predicate.
    predicate_roles -= {*heads, "comparison"} - {"action_complement"}
    from debilgi.config import thought_roles_enabled

    # (``DEBILGI_THOUGHT_ROLES``) the time, the condition or the cause of a clause («пока я
    # спал», «если я приду») is no argument of its verb: it is said before the clause, and the
    # verb's valency is not asked about it.
    from debilgi.language.dialogue_learning import OPENED_ROLES

    opened = [r for r in role_values if r in OPENED_ROLES] if thought_roles_enabled() else []
    timed = bool(opened)
    predicate_roles -= set(opened)
    valency = assess_predicate_valency(
        thought.predicate.lemma,
        present_roles=frozenset(predicate_roles),
        complement_roles=frozenset(
            role_name
            for role_name in role_values
            if role_name in {"predicate_complement", "action_complement", "location", "topic"}
        ),
        object_case=(role_values["direct_object"].grammatical_case
                     if "direct_object" in role_values else None),
    )
    if valency.missing_roles or valency.unexpected_roles:
        return ()
    present_roles = {
        *role_values,
        "predicate",
        *(("negation",) if thought.negated else ()),
    }
    orders: list[tuple[tuple[str, ...], float, str, str | None]] = []
    # «Матч отменили», «Пете подарили часы»: with no one named, what it is done to comes first
    first = next((role for role in ("indirect_object", "direct_object") if role in role_values),
                 None) if ("unnamed", "true") in role_values["subject"].head.features else None
    if first is None and thought.predicate_class == "copular" and "subject" in role_values and (
            "indirect_object" in role_values
            and ("indeclinable", "true") in role_values["subject"].head.features):
        first = "indirect_object"  # «Ане 20 лет»: whom it is told of, then how many
    for pattern in () if first else patterns:
        if (
            not pattern.valid
            or pattern.clause_kind not in {"any", thought.clause_kind}
            or pattern.predicate_class not in {"any", thought.predicate_class}
            or (pattern.negation_mode == "required" and not thought.negated)
            or (pattern.negation_mode == "forbidden" and thought.negated)
            # Never insert negation into an arbitrary learned order.  That was
            # the source of ``зеркало разбил я не`` and also changed modal
            # scope from ``не могу сделать`` to ``могу не сделать``.
            or (("negation" in pattern.roles) != thought.negated)
            or not set(pattern.required_roles) <= present_roles
        ):
            continue
        ordered = tuple(role for role in pattern.roles if role in present_roles)
        missing = tuple(
            role for role in _CORE_ROLE_ORDER if role in present_roles and role not in ordered
        )
        complete = (*ordered, *missing)
        if set(complete) == present_roles:
            support = min(1.0, pattern.evidence_count / 8.0)
            contextual_fit = 1.0
            if pattern.focus_role is not None:
                contextual_fit = 1.0 if pattern.focus_role == thought.focus_role else 0.72
            learned_score = (
                pattern.confidence * 0.65
                + support * 0.20
                + contextual_fit * 0.15
                + pattern.utility * 0.05
            )
            orders.append(
                (
                    complete,
                    learned_score,
                    pattern.source,
                    pattern.construction_id,
                )
            )

    base_order = (
        ("location", "predicate", "subject", "topic")
        if thought.predicate_class == "existential"
        else (
            "subject",
            "negation",
            "predicate",
            "action_complement",
            "predicate_complement",
            "direct_object",
            "indirect_object",
            "location",
            "topic",
            "instrumental",
            "manner",
            "comparison",
        )
        if thought.predicate_class == "modal"
        else _CORE_ROLE_ORDER
    )
    from debilgi.config import own_word_enabled

    if own_word_enabled() and thought.predicate_class == "copular" and {
            "manner", "predicate_complement"} <= present_roles:
        # «Петя теперь врач», «Волки иногда добрые»: before what is told of them
        base_order = tuple(r for role in base_order if role != "manner" for r in (
            ("manner", role) if role == "predicate_complement" else (role,)))
    if first:
        base_order = (first, *(role for role in base_order if role != first))
    default = tuple(role for role in base_order if role in present_roles)
    if own_word_enabled() and {"location", "topic"} <= present_roles:
        # («после записи в общую память»: as it was told, or the second leans on another word)
        told = iter([d.role for d in thought.dependencies if d.role in {"location", "topic"}
                     and d.head is None][:2])
        if len({d.role for d in thought.dependencies if d.role in {"location", "topic"}}) == 2:
            default = tuple(next(told, role) if role in {"location", "topic"} else role
                            for role in default)
    if timed:
        default = (*opened, *default)
    orders.append((default, 0.86, "productive_grammar", None))
    if (thought.focus_role in present_roles and thought.focus_role != "predicate"
            and (thought.focus_role != "subject" or thought.clause_kind == "question")):
        focused = (
            thought.focus_role,
            *(role for role in default if role != thought.focus_role),
        )
        orders.append(
            (
                focused,
                0.94 if thought.clause_kind == "question" else 0.68,
                "information_structure",
                None,
            )
        )
    if heads:
        # An argument of an embedded verb stands next to that verb, whatever order a learned
        # pattern gave the roles of the whole clause («хотел бы собаку быть» is not a clause).
        orders = [
            (_attach_to_heads(order, heads, thought.focus_role), *rest)
            for order, *rest in orders
        ]
    focused_argument = (
        role_values.get(thought.focus_role) if thought.focus_role is not None else None
    )
    requires_fronted_question_focus = bool(
        thought.clause_kind == "question"
        and thought.focus_role in present_roles
        and focused_argument is not None
        and any(lexeme.lemma in _QUESTION_FOCUS_LEMMAS
                for lexeme in (focused_argument.head, *focused_argument.modifiers))
    )
    if requires_fronted_question_focus:
        # ``focus_role`` is an explicit information-structure instruction.
        # A learned order may not demote its WH argument into an unlicensed
        # in-situ position such as ``думаешь ты что о ...``.
        orders = [item for item in orders if item[0] and item[0][0] == thought.focus_role]

    surfaces: list[ProductiveSurface] = []
    seen_orders: set[tuple[str, ...]] = set()
    seen_texts: set[str] = set()
    for order, order_confidence, source, construction_id in sorted(
        orders, key=lambda item: item[1], reverse=True
    ):
        if order in seen_orders:
            continue
        seen_orders.add(order)
        text = _realize_order(thought, order, role_values)
        normalized = " ".join(text.casefold().split())
        if not text or normalized in seen_texts:
            continue
        seen_texts.add(normalized)
        surfaces.append(
            ProductiveSurface(
                text=text,
                role_order=order,
                confidence=min(thought.confidence, order_confidence),
                source=source,
                construction_id=construction_id,
            )
        )
        if len(surfaces) >= max(1, min(limit, 12)):
            break
    return tuple(surfaces)


def _attach_to_heads(
    order: tuple[str, ...], heads: dict[str, str], focus_role: str | None = None
) -> tuple[str, ...]:
    """Move every role with a ``head`` right behind that head role (stable, no role lost)."""
    movable = [
        role for role in order
        if role in heads and heads[role] in order and not (order[0] == role == focus_role)
    ]
    result = [role for role in order if role not in movable]
    for role in movable:
        head = heads[role]
        if head not in result:
            result.append(role)
            continue
        index = result.index(head) + 1
        while index < len(result) and heads.get(result[index]) == head:
            index += 1
        result.insert(index, role)
    return tuple(result)


def _observed_predicate_class(
    structure: StructuredUtterance,
    predicate_index: int,
    clause: object,
) -> str:
    token = structure.tokens[predicate_index]
    if getattr(clause, "modal_lemmas", ()):
        return "modal"
    if token.lemma in {"быть", "иметься", "существовать"} or token.normalized == "есть":
        return "existential"
    if token.part_of_speech in {"noun", "adjective", "participle"}:
        return "copular"
    return "lexical"


def _observed_focus_role(clause: object) -> str | None:
    target = getattr(clause, "question_target_index", None)
    if target is None:
        return None
    for indices, role in (
        (getattr(clause, "subject_indices", ()), "subject"),
        (getattr(clause, "direct_object_indices", ()), "direct_object"),
        (getattr(clause, "indirect_object_indices", ()), "indirect_object"),
        (
            getattr(clause, "predicate_complement_indices", ()),
            "predicate_complement",
        ),
    ):
        if target in indices:
            return role
    return "predicate" if target == getattr(clause, "predicate_index", None) else None


def _realize_order(
    thought: ClauseThought,
    order: tuple[str, ...],
    role_values: dict[str, ConceptArgument],
) -> str:
    subject = role_values.get("subject")
    heads = {item.role: item.head for item in thought.dependencies if item.head}
    predicate_features = _predicate_features(thought.predicate, subject)
    conditional = dict(thought.predicate.features).get("mood") == "conditional"
    words: list[str] = []
    for role in order:
        if role == "negation":
            words.append("не")
        elif role == "predicate":
            if (
                thought.predicate_class == "copular"
                and thought.predicate.lemma == "быть"
                and predicate_features.get("tense", "present") == "present"
            ):
                if NAMES_IT in thought.evidence and not thought.negated and words:
                    words.append("это")  # «Поток это часть процесса»
                continue
            predicate = _realize_predicate(
                thought.predicate,
                predicate_features,
            )
            words.append(predicate)
            if conditional and predicate:
                # Conditional mood: the past form plus the particle after the verb.
                words.append("бы")
        else:
            argument = role_values.get(role)
            if argument is None:
                continue
            if role == "subject" and ("elided", "true") in argument.head.features:
                continue  # the person is carried by the verb form (pro-drop), not said
            governor = role_values.get(heads.get(role, ""))
            case = (
                _case_for_role(governor.head.lemma, role, argument, nested=True)
                if governor is not None
                else _case_for_role(thought.predicate.lemma, role, argument)
            )
            standard = role_values.get(heads.get(role) or "predicate_complement")
            if role == "comparison" and standard is not None and (
                    ("degree", "comparative") in standard.head.features):
                # «старше Пети», «старше, чем Петя»: beside «more» it is no likeness
                case = "genitive" if not argument.preposition else "nominative"
            elif role == "comparison" and not argument.preposition:
                # The relation of likeness is a meaning of the plan; its closed-class word
                # is the one the plan names, «как» when it names none.
                argument = replace(argument, preposition="как")
            if (
                thought.predicate_class in {"copular", "modal"}
                and role == "predicate_complement"
                and subject
                and argument.head.part_of_speech
                in {
                    "adjective",
                    "participle",
                }
            ):
                agreement = dict(argument.head.features)
                subject_features = _inferred_head_features(subject.head)
                for name in ("number", "gender"):
                    if subject_features.get(name):
                        agreement[name] = subject_features[name]
                argument = replace(
                    argument, head=replace(argument.head, features=tuple(agreement.items()))
                )
            rendered = _render_argument(
                argument,
                case=case,
                predicative=(
                    role == "predicate_complement" and thought.predicate_class == "copular"
                ),
            )
            if not rendered:
                return ""
            words.append(rendered)
    if not words:
        return ""
    return _close_sentence(thought, " ".join(words))


def _realize_predicate(
    predicate: ConceptLexeme,
    features: dict[str, str],
) -> str:
    if predicate.part_of_speech != "verb":
        return predicate.surface
    inflected = DEFAULT_MORPHOLOGY.inflect(predicate.lemma, **features)
    if inflected and inflected.replace("ё", "е") != predicate.surface.replace(
            "ё", "е") and _thought_parts() and (
            predicate.surface.islower()) and any(
            r.lemma == predicate.lemma and r.corrected_form is None and all(
                getattr(r, name, value) == value for name, value in features.items())
            for r in DEFAULT_MORPHOLOGY.parse_word(predicate.surface)):
        return predicate.surface  # («болит», not «болеет»: of two such forms the one heard)
    if inflected:
        return inflected
    reading = DEFAULT_MORPHOLOGY.best(predicate.lemma)
    if (
        features.get("tense") == "future"
        and reading is not None
        and reading.aspect == "imperfective"
    ):
        auxiliary = DEFAULT_MORPHOLOGY.inflect(
            "быть",
            tense="future",
            person=features.get("person", "third"),
            number=features.get("number", "singular"),
        )
        if auxiliary:
            return f"{auxiliary} {reading.lemma}"
    return predicate.surface


def _predicate_features(
    predicate: ConceptLexeme,
    subject: ConceptArgument | None,
) -> dict[str, str]:
    features = {
        name: value
        for name, value in predicate.features
        if name in {"tense", "number", "gender", "person"}
    }
    if dict(predicate.features).get("mood") == "conditional":
        features["tense"] = "past"
    if subject is None:
        return features
    subject_features = _inferred_head_features(subject.head)
    if "count" in subject_features and features.get("number"):
        # («два кота спят», «пришло пять гостей»: it agrees with the number, as it was said)
        subject_features = {k: v for k, v in subject_features.items() if k not in {
            "number", "gender"}}
    if subject.head.lemma == "я":
        features["number"] = "singular"
        if features.get("tense") != "past":
            features["person"] = "first"
    elif subject.head.lemma == "ты":
        features["number"] = "singular"
        if features.get("tense") != "past":
            features["person"] = "second"
    elif subject.head.lemma == "мы":
        features["number"] = "plural"
        if features.get("tense") != "past":
            features["person"] = "first"
    elif subject.head.lemma == "вы":
        features["number"] = "plural"
        if features.get("tense") != "past":
            features["person"] = "second"
    elif features.get("tense") != "past":
        features["person"] = "third"
    if features.get("tense") == "past":
        features.pop("person", None)
        for name in ("number", "gender"):
            if subject_features.get(name):
                features[name] = subject_features[name]
    else:
        # Russian present/future forms agree in person and number.  A gender
        # grammeme is incompatible here and can make the morphology backend
        # fall back to a gerund such as ``приходя``.
        features.pop("gender", None)
        for name in ("person", "number"):
            if subject_features.get(name):
                features[name] = subject_features[name]
    return features


def _nominal_complement_case(verb_lemma: str) -> str | None:
    """The case a bare noun takes after a verb that cannot govern the accusative.

    An intransitive verb with no lexical profile (быть, стать, казаться, остаться … and any
    verb not seen before) can only carry its noun as a predicative complement, which Russian
    puts in the instrumental. The verb's transitivity comes from its morphology, not from a
    list of verbs; a lexical profile of government (``valency``) always goes first.
    """
    reading = DEFAULT_MORPHOLOGY.best(verb_lemma)
    if reading is not None and reading.features().get("transitivity") == "intransitive":
        return "instrumental"
    return None


def _case_for_role(
    predicate_lemma: str,
    role: str,
    argument: ConceptArgument,
    *,
    nested: bool = False,
) -> str | None:
    """Case of an argument; ``predicate_lemma`` is the word that governs it (its ``head``)."""
    if argument.grammatical_case:
        return argument.grammatical_case
    if role in {"subject", "comparison"}:
        return "nominative"
    if role == "direct_object":
        governed = governed_object_case(predicate_lemma, role, "")
        if governed:
            return governed
        return (nested and _nominal_complement_case(predicate_lemma)) or "accusative"
    if role == "indirect_object":
        return governed_object_case(predicate_lemma, role, "dative")
    if role == "predicate_complement":
        return "instrumental"
    if role == "action_complement":
        return None
    if argument.preposition:
        expected = DEFAULT_MORPHOLOGY.expected_cases(argument.preposition)
        return (
            sorted(expected)[0] if len(expected) == 1 else dict(argument.head.features).get("case")
        )
    return dict(argument.head.features).get("case")


def _render_argument(
    argument: ConceptArgument, *, case: str | None, predicative: bool = False
) -> str:
    if (argument.head.part_of_speech == "verb"
            and dict(argument.head.features).get("mood") == "infinitive" and _roles()):
        # (roles) an action inside another («бросить курить»): said as it is, unchanged
        return " ".join((argument.preposition or "", argument.head.lemma)).strip()
    if argument.head.lemma == "какой" and (kind := dict(argument.head.features).get("of_kind")):
        return DEFAULT_MORPHOLOGY.inflect("какой", case="genitive", number="singular", gender=(
            DEFAULT_MORPHOLOGY.best(kind).gender)) + " " + DEFAULT_MORPHOLOGY.inflect(
                kind, case="genitive", number="singular")  # «какого цвета»
    if ("degree", "comparative") in argument.head.features:
        # «старше», «значительно больше»: one form, never «большой»
        return " ".join(m.surface for m in (*argument.modifiers, argument.head)).casefold()
    head_features = _inferred_head_features(argument.head)
    requested: dict[str, str] = {}
    if case:
        requested["case"] = case
    if head_features.get("number"):
        requested["number"] = head_features["number"]
    if argument.head.part_of_speech in {"adjective", "participle"} and head_features.get("gender"):
        requested["gender"] = head_features["gender"]
    inflection_base = _degree_kept(argument.head)
    name_reading = DEFAULT_MORPHOLOGY.best(inflection_base)
    from debilgi.config import thought_inference_enabled

    proper_name = bool(name_reading and name_reading.is_known
                       and {"Name", "Surn"} & name_reading.grammemes
                       and not argument.head.surface.startswith("«"))
    if thought_inference_enabled() and not argument.head.surface.startswith("«"):
        # (inference) a name as its own lemma («Света», not «свет»), a place's name too
        from debilgi.language.semantic_graph import named

        proper_name = proper_name or named(inflection_base) or (
            ("written", "name") in argument.head.features) or any(
            m.part_of_speech == "as_said" and m.surface[:1].isupper()
            for m in argument.modifiers)  # «Генри Кавендиш»
    if ("written", "small") in argument.head.features:  # «открыла радий»: a thing, no Радий
        proper_name = False
        if case == "accusative" and head_features.get("animacy"):
            requested["animacy"] = head_features["animacy"]
    if argument.head.part_of_speech == "adjective" and argument.head.surface.islower():
        proper_name = False  # «земля сухая»: what it is like, no one called Сухая
    if proper_name:
        inflection_base = inflection_base[:1].upper() + inflection_base[1:]
    if argument.head.part_of_speech == "participle":
        # Its lemma is a verb; inflect the observed participle to retain voice.
        inflection_base = argument.head.surface
        reading = DEFAULT_MORPHOLOGY.best(inflection_base)
        if reading and "PRTS" in reading.grammemes:
            requested.pop("case", None)
    if predicative and argument.head.part_of_speech in {"participle", "adjective"}:
        short = {k: v for k, v in requested.items() if k != "case"}
        short["form"] = (
            "short_participle"
            if argument.head.part_of_speech == "participle"
            else "short_adjective"
        )
        short_surface = DEFAULT_MORPHOLOGY.inflect(argument.head.surface, **short)
        if argument.head.part_of_speech == "adjective" and "case" not in dict(
                argument.head.features) and any(
                r.lemma == argument.head.lemma and "ADJS" in r.grammemes
                for r in DEFAULT_MORPHOLOGY.parse_word(argument.head.surface)):
            # heard short, said short, though its letters are a noun's too («ты прав»)
            return DEFAULT_MORPHOLOGY.inflect(argument.head.lemma, **short) or (
                argument.head.surface)
        original = DEFAULT_MORPHOLOGY.best(argument.head.surface)
        short_reading = DEFAULT_MORPHOLOGY.best(short_surface) if short_surface else None
        if short_surface and (
            argument.head.part_of_speech == "participle"
            or dict(argument.head.features).get("case") == "instrumental"
            or original
            and "ADJS" in original.grammemes
            or short_reading
            and short_reading.part_of_speech == "participle"
        ):
            return short_surface
    if case == "accusative" and argument.preposition in {"в", "на"} and (
            head_features.get("animacy") == "animate" and _thought_content()) and not (
            name_reading and name_reading.is_known):
        place = {**requested, "animacy": "inanimate"}  # one goes into a place («в Отюкен»)
        if not DEFAULT_MORPHOLOGY.inflect(inflection_base, **place):
            place = {**requested, "case": "nominative"}  # (which looks the same)
        requested = place
    head = (
        argument.head.surface
        if (argument.head.entity_kind is not None and not proper_name
            or head_features.get("indeclinable") == "true")
        else DEFAULT_MORPHOLOGY.inflect(inflection_base, **requested) or argument.head.surface
    )
    counted = "count" in head_features and case in {"nominative", "accusative"} and any(
        m.part_of_speech == "number" for m in argument.modifiers)
    if counted:
        head = argument.head.surface  # «два кота», «пять студентов»: the number asks its form
    if not proper_name and _thought_parts() and (
            requested.get("number") == head_features.get("number")) and (
            serves_as_heard(argument.head, case, requested.get("number"))):
        head = argument.head.surface
    if case == "prepositional" and head_features.get("case") == case and (
            argument.preposition in {"в", "на"}) and any(
            r.case == case and r.lemma == argument.head.lemma and r.number == head_features.get(
                "number") for r in DEFAULT_MORPHOLOGY.parse_word(argument.head.surface)) and not (
                    proper_name):
        head = argument.head.surface  # «в лесу» beside «о лесе»: the form it was heard in
    if head_features.get("case") == case and argument.head.part_of_speech == "noun" and not (
            proper_name and name_reading and name_reading.is_known) and (
            argument.head.surface.isalpha() and argument.head.surface[1:].islower()
            and _thought_content() and not DEFAULT_MORPHOLOGY.knows(argument.head.surface)):
        head = argument.head.surface  # no dictionary has it: in the form it was told («логи»)
        head = head[:1].upper() + head[1:] if proper_name else head
    written = argument.head.surface
    if head.casefold() == written.casefold() and len(written) > 1 and (
            written.isascii() or written[0].isupper()):
        head = written  # «iPhone», «ОЗУ», «Пайто»
    modifier_features = dict(requested)
    for name in ("number", "gender"):
        if head_features.get(name):
            modifier_features[name] = head_features[name]
    # Animacy distinguishes accusative adjective/participle forms.  Passing
    # it together with instrumental or prepositional grammemes makes
    # pymorphy reject an otherwise valid inflection and leaks the nominative
    # modifier (``обучающийся собеседником``).
    if (
        case == "accusative"
        and head_features.get("animacy")
        and (head_features.get("number") == "plural" or head_features.get("gender") == "masculine")
    ):
        modifier_features["animacy"] = head_features["animacy"]
    # («равна 3 метрам»: a short form tells of who it is said of, and what it asks for follows it)
    short = tuple(item for item in argument.modifiers if item.part_of_speech == "adjective" and (
        found := DEFAULT_MORPHOLOGY.parse_word(item.surface)) and all(
            "ADJS" in r.grammemes for r in found))
    modifiers = tuple(item.surface for item in short) + tuple(
        # («ни один волк», «ни одна кошка»)
        f"ни {DEFAULT_MORPHOLOGY.inflect('один', **modifier_features) or 'один'}" if (
            item.surface.startswith("ни ")) else
        item.surface if counted or item.part_of_speech == "as_said" or (
            # «при ста градусах»: the form it was heard in serves
            item.part_of_speech == "number" and _thought_parts() and any(
                r.lemma == item.lemma and r.case == case
                for r in DEFAULT_MORPHOLOGY.parse_word(item.surface))) else
        DEFAULT_MORPHOLOGY.inflect(_degree_kept(item), **modifier_features) or item.surface
        for item in argument.modifiers if item not in short
    )
    postmodifiers = tuple(item.surface for item in argument.postmodifiers)
    if thought_inference_enabled():  # «брат Оли»: a possessor's name keeps its capital
        from debilgi.language.semantic_graph import called

        postmodifiers = tuple(
            surface[:1].upper() + surface[1:] if called(item) else surface
            for item, surface in zip(argument.postmodifiers, postmodifiers, strict=True))
    phrase = " ".join((*modifiers, head, *postmodifiers)).strip().replace(" ,", ",")
    if postmodifiers and postmodifiers[-1].startswith(",") or any(
            ", " in p and m.features for p, m in zip(
                postmodifiers, argument.postmodifiers, strict=True) if m.part_of_speech == "mark"):
        phrase += ","  # what a comma opened, a comma closes, unless the line ends there
    preposition = preposition_allomorph(argument.preposition, phrase)
    from debilgi.config import thought_parts_enabled

    if preposition and argument.head.part_of_speech == "pronoun" and phrase == head and (
            thought_parts_enabled()) and preposition not in _DATIVE_BY_ORIGIN and any(
            "Af-p" in r.grammemes for r in DEFAULT_MORPHOLOGY.parse_word("н" + head)):
        phrase = "н" + head  # «с ним», «у неё»
    return f"{preposition} {phrase}" if preposition else phrase


# These take the plain form: «благодаря ему», «вопреки ей».
_DATIVE_BY_ORIGIN = frozenset({"благодаря", "вопреки", "согласно", "навстречу", "подобно"})


def _degree_kept(word: ConceptLexeme) -> str:
    """What a word is inflected from: «простейший» stays so, its lemma is only «простой»."""
    return word.surface.casefold() if ("degree", "superlative") in word.features else word.lemma


_HARD_START = r"двор|дн[оуа]|сне$|сну$|снах$|рт[уае]|льд|лб[уеа]|мн[еоу]|вс[её]|вся"
_BEFORE_A_CLUSTER = {
    "в": re.compile(rf"[вф][^\Wаеёиоуыэюя]|{_HARD_START}"),
    "с": re.compile(rf"[сзшжщ][^\Wаеёиоуыэюя]|{_HARD_START}"),
    "к": re.compile(r"мне$|мног|вс[её]|дну$|сну$|льду$"),
}


def preposition_allomorph(preposition: str | None, next_word: str) -> str | None:
    """«о» stands as «об» before a vowel (shared by every realizer)."""
    if preposition and " " in preposition:  # («рядом со спальней»)
        first, last = preposition.rsplit(" ", 1)
        return f"{first} {preposition_allomorph(last, next_word)}"
    if preposition in _BEFORE_A_CLUSTER and _BEFORE_A_CLUSTER[preposition].match(
            next_word.casefold()):
        return preposition + "о"  # «во дворе», «со стола», «ко мне»
    if preposition == "о" and next_word[:1].casefold() in "аэиоуы":
        return "об"
    return preposition


def _strange_name(lemma: str) -> bool:
    """«Бумын», «Ковальски», «Бильге»: the letters are read only as some form of another word (many
    «бум», of the city «Ковальск»), so that word's number and forms are not this one's."""
    readings = [r for r in DEFAULT_MORPHOLOGY.parse_word(lemma) if r.part_of_speech == "noun"]
    return bool(readings) and not any(
        r.lemma == lemma.casefold() or r.is_known and r.case == "nominative"
        and not r.corrected_form for r in readings)


def _inferred_head_features(head: ConceptLexeme) -> dict[str, str]:
    """Combine explicit semantic features with the noun's lexical agreement data.

    Reasoners are allowed to construct a thought from a bare lemma.  In that case
    the surface realizer still needs gender, number and animacy to inflect attached
    adjectives.  Explicit features remain authoritative because they can express
    a context-specific plural or grammatical form.
    """

    inferred: dict[str, str] = {}
    reading = DEFAULT_MORPHOLOGY.best(head.lemma)
    if reading is not None:
        inferred.update(reading.features())
    if head.part_of_speech == "noun" and _thought_content() and _strange_name(head.lemma):
        # nothing is known of its forms: it is said as it was heard, one and not many
        inferred = {"number": "singular", "indeclinable": "true", "gender": (
            "feminine" if head.lemma[-1:] in "ая" else "masculine")}
    inferred.update(dict(head.features))
    if head.lemma == "я" and not inferred.get("gender") and _thought_content():
        # (4.42, flag only) the agent speaks of itself in the gender of its own character (the
        # owner's decision, the one recorded for the grammarian): never in the gender that an
        # ambiguous reading of the adjective («тупой» is also feminine genitive) would lend
        from debilgi.language.grammarian import self_gender

        inferred["gender"] = self_gender()
    if inferred.get("number") == "plural":
        inferred.pop("gender", None)
    return inferred
