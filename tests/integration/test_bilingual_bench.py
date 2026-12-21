"""Two languages, one thought: English words are put on the agent's own concepts by the place
they stand in the web of what was said (no glossary: only the people are shared), and what was
told in one language is answered in the other (``scripts/offline/bilingual_bench.py``)."""

import functools
import importlib.util
import os
from pathlib import Path

import pytest

pytest.importorskip("lemminflect")

BENCH = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "bilingual_bench.py"


FLAGS = ("LANGUAGE", "INFERENCE", "WIDE", "ANSWER", "RULES", "ROLES", "KNOWLEDGE", "CONCEPTS")


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    for flag in FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")


@functools.cache
def _bench():
    # the bench sets its flags on import: they must not outlive it for other tests
    saved = dict(os.environ)
    try:
        for flag in FLAGS:
            os.environ[f"DEBILGI_THOUGHT_{flag}"] = "1"
        spec = importlib.util.spec_from_file_location("bilingual_bench", BENCH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        os.environ.clear()
        os.environ.update(saved)


@pytest.mark.parametrize("index", range(27))
def test_each_case_of_the_bilingual_bench(index):
    bench = _bench()
    name, run, expected = bench.CASES[index]
    assert run() == expected, name


def test_english_is_read_and_said_by_its_dictionary_of_forms():
    from debilgi.language.english_reading import read_english, say_english

    for line, said in (("Where does Petya live?", "Where does Petya live?"),
                       ("Petya drank tea", "Petya drank tea."),
                       ("The cats eat fish", "Cats eat fish."),
                       ("Who drinks tea?", "Who drinks tea?"),
                       ("Masha doesn't live in London", "Masha does not live in London.")):
        (thought,) = read_english(line)
        assert say_english(thought) == said
    # more than the reading can put into roles is not read at all
    assert read_english("Petya lives in Moscow because he likes it") == ()
