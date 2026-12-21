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
        thought = module.to_words(module._on_concepts(run, moved, bindings), bindings)
    elif how == "plain":
        thought = module._strings_back(
            module._on_concepts(run, module.to_concepts(inputs, bindings), bindings), bindings)
    else:
        thought = module.to_words(
            module._on_concepts(run, module.to_concepts(inputs, bindings), bindings), bindings)
    return plain and module._keys(plain) == module._keys(thought)


@pytest.mark.parametrize("name", ["выводы из причин", "ответ по записям", "а если бы",
                                  "выученные правила", "спор о себе", "граф мыслей",
                                  "догадка по корню", "семья глаголов", "у Оли есть брат"])
def test_thinking_goes_the_same_on_concept_numbers(bench, name):
    assert _same(bench, name)


def test_without_the_flag_the_copula_is_still_a_russian_word(bench, monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_CONCEPTS", "0")
    assert not _same(bench, "ответ по записям")


def test_what_only_words_know_thinking_asks_the_binding(bench):
    # one verb in two aspects, a kinship of root, the language's «быть»: the binding answers by
    # concept number, and without it the concept numbers mean nothing of the kind
    from debilgi.language.semantic_graph import install_binding, kindred, means, same_family

    bindings = bench.Bindings()
    sleep, drink, more, be = (bindings.concept(w) for w in ("спать", "пить", "выпить", "быть"))
    tired = bindings.concept("высыпаться")
    before = install_binding(bindings)
    try:
        assert same_family(drink, more) and not same_family(drink, sleep)
        assert kindred(tired, sleep) and means(be, "being") and not means(sleep, "being")
    finally:
        install_binding(before)
    assert not same_family(drink, more) and not means(be, "being")
