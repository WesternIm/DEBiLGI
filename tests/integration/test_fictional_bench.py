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
    kind, alike = bench.without_words(bench.WORLD)
    assert kind == "зверь" and alike == ("моф", "феп", "хлуп")


def test_what_it_cannot_do_yet(bench):
    # a group nobody named, and what the group does carried over to a new one: not yet
    found = bench.checks(bench.WORLD)
    assert not found["безымянное понятие"] and not found["свойство"]
    assert not bench.plain_memory(bench.WORLD)["свойство"]
