"""A long line is read doing by doing, and who it is goes over from one to the next."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _thinking():
    from debilgi.config import apply_thought_profile
    from debilgi.language.semantic_graph import read_thoughts

    kept = dict(os.environ)
    os.environ["DEBILGI_THOUGHT"] = "all"
    apply_thought_profile()
    read_thoughts.cache_clear()
    yield
    os.environ.clear()
    os.environ.update(kept)
    read_thoughts.cache_clear()


def _told(line: str) -> list[tuple[str, str]]:
    from debilgi.language.semantic_graph import read_thoughts

    return [(t.predicate.lemma, next((d.argument.head.lemma for d in t.dependencies
                                      if d.role == "subject"), "")) for t in read_thoughts(line)]


def test_each_doing_has_the_one_who_did_it() -> None:
    assert _told("Казак не стал долго раздумывать, отдал старику бочонок, а себе взял меч; "
                 "махнул мечом и убил старика.") == [
        ("стать", "казак"), ("отдать", "казак"), ("взять", "казак"), ("махнуть", "казак"),
        ("убить", "казак")]


def test_another_one_takes_over_where_he_is_named() -> None:
    assert _told("Когда лиса ушла, зайчик сел у дороги, заплакал и пошёл в лес.") == [
        ("уйти", "лиса"), ("сесть", "зайчик"), ("заплакать", "зайчик"), ("пойти", "зайчик")]


def test_what_would_be_is_no_fact() -> None:
    from debilgi.language.clauses import taken_apart

    line = "Если лиса уйдёт, зайчик выйдет, запрыгает и запоёт."
    assert taken_apart(line, (), lambda _: ()) == ()


def test_the_line_is_cut_only_between_doings() -> None:
    from debilgi.language.clauses import pieces

    assert pieces("Взял он хлеб, соль и воду, сел и поел") == [
        "Взял он хлеб, соль и воду", "сел", "и поел"]
