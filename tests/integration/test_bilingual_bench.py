"""Two languages, one thought: told in Russian and asked in English, or the other way round,
the agent answers from the same concepts (``scripts/offline/bilingual_bench.py``)."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("lemminflect")

BENCH = Path(__file__).resolve().parents[2] / "scripts" / "offline" / "bilingual_bench.py"


def _bench():
    spec = importlib.util.spec_from_file_location("bilingual_bench", BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("index", range(9))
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
