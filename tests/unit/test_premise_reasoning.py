

from debilgi.language.lexicon import ConfidenceProfile, UnknownKind, WordAnalysis
from debilgi.language.premise_reasoning import (
    lexical_premise,
)


def word(lemma, *definitions):
    return WordAnalysis(
        lemma, lemma, lemma, "NOUN", {}, definitions, (), "dictionary_cache",
        ConfidenceProfile(1, .8, .34, .8, .34),
        unknown_kind=UnknownKind.AMBIGUOUS_CONTEXT if len(definitions) > 1 else None,
    )


def test_unrelated_dictionary_mentions_are_not_premises():
    assert lexical_premise("идея о режущем инструменте") is None
    assert lexical_premise("не режущий инструмент") is None
    assert lexical_premise("режущий инструмент, который не работает") is None
    assert lexical_premise("орган законодательной власти") is None
    assert lexical_premise("орган управления") is None
