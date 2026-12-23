"""A long row is done by a short way the bot finds itself, tries on unseen rows and proves."""

from __future__ import annotations

import itertools

import pytest

from debilgi.reckoning import rows
from debilgi.reckoning.written import answered, signs


def _whole(terms, last, sign="+"):
    return rows.whole_row(terms, last, signs().means[sign])


@pytest.mark.parametrize("terms, step, last", [
    ([1, 2, 3], 1, 300), ([1, 3, 5], 2, 199), ([2, 4, 6], 2, 200), ([5, 6, 7], 1, 40),
    ([3, 7, 11], 4, 83), ([100, 99, 98], -1, 1), ([130, 120, 110], -10, 0)])
def test_a_steady_row_is_done_the_short_way_and_proved(terms, step, last) -> None:
    found = _whole(terms, last)
    row = range(terms[0], last + (1 if step > 0 else -1), step)
    assert (found.whole, found.many) == (sum(row), len(row))
    assert found.way is not None and found.proved
    assert found.steps < rows.GUESS + rows.TRY  # only the small ones were done by hand


def test_what_has_no_short_way_is_walked_and_not_called_proved() -> None:
    found = _whole([1, 2, 4, 8], 1024)
    assert (found.whole, found.way, found.proved) == (2047, None, False)


@pytest.mark.parametrize("terms, last", [
    ([1, 3, 5], 100), ([1, 2], 50), ([1, 2, 4, 7, 3], 50)])
def test_a_row_that_does_not_come_there_or_is_not_clear_is_not_known(terms, last) -> None:
    assert _whole(terms, last) is None


def test_the_same_search_finds_the_handshakes() -> None:
    way, _ = rows.short_way(lambda n: (
        {"many": n}, sum(1 for _ in itertools.combinations(range(n), 2))), {"many": 30})
    assert way({"many": 30, "1": 1, "2": 2}) == 435


def test_a_guess_that_misses_once_is_thrown_out() -> None:
    way, missed = rows.short_way(
        lambda n: ({"many": n}, n if n < 7 else n * n * n + 5), {"many": 30})
    assert way is None and missed > 0


@pytest.mark.parametrize("asked, end", [
    ("Сколько будет 1 + 2 + 3 + 4 + 5 + 6 + 7 и так до ста?", "= 5050"),
    ("1+2+3+...+100?", "= 5050"),
    ("Сколько будет " + " + ".join(map(str, range(1, 101))) + "?", "= 5050"),
    ("2 + 4 + 6 + 8 и так далее до 100?", "= 2550"),
    ("S = n * (n + 1) / 2. n = 100. Чему равно S?", "S = 5050")])
def test_a_row_as_it_is_written(asked, end) -> None:
    assert answered(asked).endswith(end)


@pytest.mark.parametrize("asked", [
    "1 + 2 + 3 и так далее?", "1 + 3 + 5 и так до 100?", "1 + 2 + 3 и так до бесконечности?",
    "1 + 2 + 3 + … + 100 - 5?", "1.5 + 2.5 + 3.5 + … + 9.5?", "1 + 2 + 3 + … + 100 яблок?",
    "Сколько будет корень из 1 + 2 + 3 + … + 10?", "1 + 2 + 3 и так до ста двадцати?"])
def test_a_row_not_all_understood_is_left(asked) -> None:
    assert answered(asked) is None
