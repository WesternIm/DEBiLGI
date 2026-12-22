
import pytest

from debilgi.language.comprehension_tasks import (
    TaskDependency,
    dependency_frontier,
)
from debilgi.language.lexicon import ConfidenceProfile, UnknownKind, WordAnalysis


def word(term: str, meaning: str | None = None, *, part: str = "NOUN") -> WordAnalysis:
    return WordAnalysis(
        surface_form=term, normalized_form=term, lemma=term, part_of_speech=part,
        grammatical_features={}, dictionary_meanings=(meaning,) if meaning else (),
        style_labels=(), source="test", confidence=ConfidenceProfile(.8, .7, .5, .5, .2),
        unknown_kind=None if meaning else UnknownKind.UNKNOWN_MEANING,
    )


def test_only_dependencies_of_the_requested_goal_are_visited_once():
    nodes = (
        TaskDependency("answer", "answer", "x", ("left", "right")),
        TaskDependency("left", "relation", "x", ("word",)),
        TaskDependency("right", "relation", "y", ("word",)),
        TaskDependency("word", "lexical_meaning", "фепка"),
        TaskDependency("unrelated", "lexical_meaning", "трошка"),
    )
    result = dependency_frontier(nodes, "answer")
    assert tuple(n.target for n in result.pending) == ("фепка",)
    assert not result.cycles and not result.limited


def test_circular_definition_does_not_count_as_new_evidence():
    nodes = (
        TaskDependency("answer", "answer", "x", ("a",)),
        TaskDependency("a", "relation", "a", ("b",)),
        TaskDependency("b", "relation", "b", ("a",)),
    )
    result = dependency_frontier(nodes, "answer")
    assert result.cycles == (("a", "b", "a"),)
    assert not result.pending


@pytest.mark.parametrize("limits", [{"max_depth": 1}, {"max_nodes": 2}])
def test_exhausted_dependency_budget_is_not_success(limits):
    nodes = tuple(TaskDependency(str(i), "relation", str(i), (str(i + 1),)) for i in range(10))
    result = dependency_frontier(nodes, "0", **limits)
    assert result.limited


def test_missing_dependency_is_reported_instead_of_silently_completed():
    result = dependency_frontier((TaskDependency("answer", "answer", "x", ("missing",)),),
                                 "answer")
    assert result.pending[0].kind == "missing_dependency"
