"""Small, explicit inference chains from lexical senses and the current roles.

Definitions supply premises, never complete answers. Ambiguous senses stay
conditional; no inferred preference or hypothetical fact is written as a lesson.
"""
from __future__ import annotations

from dataclasses import dataclass

from debilgi.language.morphology import DEFAULT_MORPHOLOGY, MorphologicalReading
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
)

_TOOLS = frozenset({"инструмент", "прибор", "устройство", "механизм"})
_BODY_WHOLES = frozenset({"тело", "лицо", "морда", "организм"})
_BIOLOGICAL_FUNCTIONS = frozenset({
    "пищеварение", "дыхание", "обоняние", "зрение", "слух", "осязание", "кровообращение",
})


@dataclass(frozen=True, slots=True)
class LexicalPremise:
    category: ConceptArgument
    action: str | None
    bodily: bool
    evidence: str


@dataclass(frozen=True, slots=True)
class PremiseInference:
    kind: str
    target: str
    conclusion: ClauseThought
    reason: ClauseThought
    assumption: ClauseThought | None
    evidence: tuple[str, ...]


def _lexeme(reading: MorphologicalReading, surface: str) -> ConceptLexeme:
    return ConceptLexeme(
        surface if reading.part_of_speech == "participle" else reading.lemma,
        surface, reading.part_of_speech, tuple(reading.features().items()),
    )


def lexical_premise(definition: str) -> LexicalPremise | None:
    """Read a leading class phrase, including active functional modifiers.

    A mention later in a definition is not a type: 'idea about an instrument'
    must not make the idea into a physical tool.
    """
    sentence = DEFAULT_MORPHOLOGY.analyze_sentence(definition.replace("\u0301", ""))
    pairs = tuple(zip(sentence.tokens, sentence.readings, strict=True))
    if any(token.casefold() in {"не", "никогда", "возможно", "якобы"} for token, _ in pairs):
        return None
    head_index = next((i for i, (_, r) in enumerate(pairs)
                       if r is not None and r.part_of_speech == "noun"), None)
    if head_index is None or head_index > 3:
        return None
    modifiers = pairs[:head_index]
    if any(r is None or r.part_of_speech not in {"adjective", "participle"}
           for _, r in modifiers):
        return None
    surface, head = pairs[head_index]
    post = ()
    if head.lemma == "часть" and head_index + 1 < len(pairs):
        parent_surface, parent = pairs[head_index + 1]
        parent = next((r for r in DEFAULT_MORPHOLOGY.parse_word(parent_surface)
                       if r.part_of_speech == "noun" and r.features().get("case") == "genitive"),
                      None)
        if parent is not None and parent.features().get("case") == "genitive":
            post = (_lexeme(parent, parent_surface),)
    # 'Organ' can also name an institution. Only a biological dependent or
    # modifier licenses the biological premise.
    biological_organ = head.lemma == "орган" and (
        any(r.lemma in {"анатомический", "внутренний", "биологический"}
            for _, r in modifiers)
        or (head_index + 1 < len(pairs) and any(
            r.lemma in _BIOLOGICAL_FUNCTIONS and r.features().get("case") == "genitive"
            for r in DEFAULT_MORPHOLOGY.parse_word(pairs[head_index + 1][0])
        ))
    )
    bodily = biological_organ or head.lemma == "конечность" or (
        head.lemma == "часть" and post and post[0].lemma in _BODY_WHOLES
    )
    actions = tuple(dict.fromkeys(
        r.lemma for token, _ in modifiers for r in DEFAULT_MORPHOLOGY.parse_word(token)
        if r.part_of_speech == "participle" and "actv" in r.grammemes
    ))
    action = actions[0] if head.lemma in _TOOLS and len(actions) == 1 else None
    if not bodily and action is None:
        return None
    return LexicalPremise(
        ConceptArgument(_lexeme(head, surface),
                        modifiers=tuple(_lexeme(r, token) for token, r in modifiers),
                        postmodifiers=post),
        action, bool(bodily), definition,
    )
