"""Бенчмарк на вымышленных словах: what the agent makes of a world it has no Russian for."""

import importlib.util
from pathlib import Path

import pytest

_BENCH = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "fictional_bench.py"


@pytest.fixture
def bench(monkeypatch):
    for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE",
                 "CONCEPTS", "IMAGE"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    spec = importlib.util.spec_from_file_location("fictional_bench", _BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_group_and_its_named_kind_are_found_in_any_words(bench):
    first, second = bench.checks(bench.WORLD), bench.checks(bench.renamed(bench.WORLD))
    assert first["группа"] and first["вид"] and first["_guess"] == "зверь"
    assert {k: v for k, v in first.items() if not k.startswith("_")} == {
        k: v for k, v in second.items() if not k.startswith("_")}


def test_the_same_on_concept_numbers(bench):
    kind, alike, carried, members = bench.without_words(bench.WORLD)
    assert kind == "зверь" and alike == ("моф", "феп", "хлуп") and carried
    assert members == ("кеп", "моф", "феп", "хлуп")


def test_what_the_like_ones_do_is_carried_over_as_a_guess(bench):
    from debilgi.language.semantic_graph import moves_on_records, read_thoughts

    found = bench.checks(bench.WORLD)
    assert found["свойство"] and found["объяснение"] and found["исключение"]
    assert not bench.plain_memory(bench.WORLD)["свойство"]
    facts = bench._read(bench.WORLD["lines"])
    kind, guess = moves_on_records(read_thoughts("кепы синеют?", perspective="other")[0],
                                   facts)[0]
    assert kind == "guess" and guess.confidence <= 0.5
    assert {e for e in guess.evidence if e.startswith("carried_from:")} == {
        "carried_from:моф", "carried_from:феп", "carried_from:хлуп"}
    # what none of the like ones does is not carried, and what is told of the thing comes first
    assert moves_on_records(read_thoughts("кепы краснеют?", perspective="other")[0],
                            facts)[0][0] == "unknown"
    told = bench._read((*bench.WORLD["lines"], "кепы не синеют"))
    kind, answer = moves_on_records(read_thoughts("кепы синеют?", perspective="other")[0],
                                    told)[0]
    assert kind == "answer" and answer.negated


def test_a_group_nobody_named_is_held_as_a_concept_of_its_own(bench):
    from debilgi.language.semantic_graph import concept_around, unnamed_concepts, word_images

    images = word_images(bench._read(bench.WORLD["lines"]))
    (concept,) = unnamed_concepts(images)
    assert concept.members == ("кеп", "моф", "феп", "хлуп") and "гук" not in concept.members
    assert concept.concept_id.startswith("понятие:") and len(concept.core) >= 2
    # what it is, is the places all its members hold, not any word for it
    assert ("subject", "of", "жить") in concept.core
    assert ("subject", "of", "синеть") not in concept.core  # «кепы» were never seen at it
    assert concept_around("гук", images) is None
    found = bench.checks(bench.WORLD)
    assert found["безымянное понятие"] and found["название группы"]


def test_without_concepts_one_name_is_not_the_group_s(bench, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_CONCEPTS", "0")
    assert not bench.checks(bench.WORLD)["название группы"]


def test_off_nothing_is_carried(bench, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_IMAGE", "0")
    assert not bench.checks(bench.WORLD)["свойство"]
