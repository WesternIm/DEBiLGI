"""The inner ear (``DEBILGI_THOUGHT_EAR``): a wording is said only if it reads back right."""

import pytest

from debilgi.language.communication import heard_issues, said_well
from debilgi.language.semantic_graph import read_thoughts


@pytest.fixture
def ear(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_EAR", "1")
    # the reader the ear reads with: roles and the record-level reading of a clause
    monkeypatch.setenv("DEBILGI_THOUGHT_ROLES", "1")
    monkeypatch.setenv("DEBILGI_THOUGHT_INFERENCE", "1")


def _thought(line):
    thoughts = read_thoughts(line, perspective="self")
    assert thoughts, line
    return thoughts[0]


def test_off_hears_nothing(monkeypatch):
    monkeypatch.setenv("DEBILGI_THOUGHT_LANGUAGE", "1")
    monkeypatch.delenv("DEBILGI_THOUGHT_EAR", raising=False)
    thought = _thought("Маша пьёт кофе.")
    assert heard_issues(thought, "Кофе пьёт Машу.") == ()


@pytest.mark.parametrize(
    ("meant", "said", "issue"),
    [
        ("Маша пьёт кофе.", "Кофе пьёт Машу.", "heard_subject_as_direct_object"),
        ("Кого любит Наташа?", "Кто любит Наташу?", "heard_subject_as_direct_object"),
        ("Петя не любит кошек.", "Петя любит кошек.", "heard_other_negation"),
        ("Я живу в Омске.", "Живу ли я в Омске?", "heard_other_clause_kind"),
    ],
)
def test_a_wording_that_reads_back_otherwise_is_heard(ear, meant, said, issue):
    assert issue in heard_issues(_thought(meant), said)


@pytest.mark.parametrize("line", ["Маша пьёт кофе.", "Петя не любит кошек.", "Я живу в Омске."])
def test_the_thought_said_right_passes(ear, line):
    thought = _thought(line)
    assert heard_issues(thought, line) == ()
    (surface,) = said_well(thought)
    assert heard_issues(thought, surface.text) == ()


def test_what_the_ear_cannot_read_does_not_silence(ear):
    assert heard_issues(_thought("Маша пьёт кофе."), "ыыы ммм") == ()
