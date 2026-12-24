"""What a thing in the genitive belongs to, how many of them there are, whom a line is said to."""

import pytest

from debilgi.config import THOUGHT_FLAGS
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture(autouse=True)
def ears(monkeypatch):
    for flag in THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    monkeypatch.delenv("DEBILGI_DISTRIBUTIONAL_DIR", raising=False)


def _read(line: str) -> list[dict[str, str]]:
    return [{"doing": t.predicate.lemma} | {
        d.role: d.argument.head.lemma for d in t.dependencies}
            for t in read_thoughts(line, perspective="user")]


@pytest.mark.parametrize("line, who", [
    ("Врач старой больницы уехал.", "врач"),
    ("Сегодня выступает директор местной школы.", "директор"),
])
def test_what_stands_in_the_genitive_is_whose_and_nothing_is_done_to_it(line, who):
    (told,) = _read(line)
    assert told["subject"] == who
    assert "direct_object" not in told


def test_a_thing_something_is_done_to_stays():
    assert _read("Врач купил новую машину.")[0]["direct_object"] == "машина"
    assert _read("Мальчик не читал книги.")[0]["direct_object"] == "книга"


@pytest.mark.parametrize("line", [
    "@ann добрый день!", "@ann последнее явление", "RT @ann: хорошая погода"])
def test_whom_a_line_is_said_to_is_not_what_it_tells_of(line):
    assert not any("ann" in told.get("subject", "") for told in _read(line))


def test_who_does_something_may_still_be_called_so():
    assert "ann" in _read("@ann любит чай")[0]["subject"]
