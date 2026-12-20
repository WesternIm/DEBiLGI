"""(``DEBILGI_THOUGHT_CONCEPTS``, Я8) The agent's thinking goes by what reading marked, not by
Russian words: every word of what it remembers can be put for an opaque concept number, the
agent reasons on that, and the words come back only through the binding."""

import importlib.util
from pathlib import Path

import pytest

_BENCH = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "concept_bench.py"


@pytest.fixture
def bench(monkeypatch):
    for flag in ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE",
                 "CONCEPTS"):
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    spec = importlib.util.spec_from_file_location("concept_bench", _BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _same(module, name):
    built = module.CASES[name]()
    run, inputs, how = (*built, "thoughts")[:3]
    plain = run(inputs)
    bindings = module.Bindings()
    if how == "places":
        thoughts, places = inputs
        moved = (module.to_concepts(thoughts, bindings),
                 frozenset((bindings.concept(v), r, t) for v, r, t in places))
        thought = module.to_words(run(moved), bindings)
    elif how == "plain":
        thought = module._strings_back(run(module.to_concepts(inputs, bindings)), bindings)
    else:
        thought = module.to_words(run(module.to_concepts(inputs, bindings)), bindings)
    return plain and module._keys(plain) == module._keys(thought)


@pytest.mark.parametrize("name", ["выводы из причин", "ответ по записям", "а если бы",
                                  "выученные правила", "спор о себе", "граф мыслей"])
def test_thinking_goes_the_same_on_concept_numbers(bench, name):
    assert _same(bench, name)


def test_without_the_flag_the_copula_is_still_a_russian_word(bench, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_CONCEPTS", "0")
    assert not _same(bench, "ответ по записям")


def test_a_kinship_of_root_is_a_clue_of_words_only(bench):
    # «высыпаться» and «спать» share a root only as words: on concept numbers there is no root,
    # and the guess is honestly not made
    assert not _same(bench, "догадка по корню")
