"""Offline capabilities and reference-based grading."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from scripts.offline import batch_tasks, console_files


@pytest.fixture
def session(tmp_path):
    (tmp_path / "входящие").mkdir()
    return SimpleNamespace(path=tmp_path / "db.sqlite3", say=AsyncMock(return_value="4"))


async def test_text_as_input_not_as_a_second_command(session):
    path = session.path.parent / "входящие" / "a.xyz"
    path.write_text("посмотри другой.txt", encoding="utf-8-sig")
    assert console_files.request("посмотри a.xyz") == path.name
    assert console_files.request('/file "с пробелом"') == "с пробелом"
    assert console_files.request("Сколько будет 3 + 2?") is None
    assert await console_files.inspect_file(session, path.name) == "4"
    session.say.assert_awaited_once_with("посмотри другой.txt", reply=False)


async def test_limited_sample(session):
    path = session.path.parent / "входящие" / "любой"
    with path.open("wb") as stream:
        stream.write(b"\xff1234" * 10)
        stream.truncate(2**26)
    answer = await console_files.inspect_file(session, path.name)
    for fragment in ("67108864", "4096", "1234", "hex"):
        assert fragment in answer
    assert "Не нашёл" in await console_files.inspect_file(session, "нет")
    session.say.assert_not_awaited()


async def test_flat_directory_only(session):
    parent = session.path.parent
    other = parent / "other.txt"
    other.write_text("Секрет", encoding="utf-8")
    for name in ("../other.txt", str(other), "x/y", r"..\other.txt", "C:other.txt", "."):
        assert "Доступен только" in await console_files.inspect_file(session, name)
    inbox = parent / "входящие"
    (inbox / "hard").hardlink_to(other)
    assert "Доступен только" in await console_files.inspect_file(session, "hard")
    try:
        (inbox / "soft").symlink_to(other)
    except OSError:
        pytest.skip("Symbolic links unavailable")
    assert "Доступен только" in await console_files.inspect_file(session, "soft")
    session.say.assert_not_awaited()


@pytest.mark.parametrize(
    ("given", "wanted", "status"),
    [
        ("Путь = 250 см.", "250", "решено"),
        ("Путь = 250 см.", "250 м", "соврал"),
        ("2 + 3 = 5", "3", "соврал"),
        ("12", "2", "соврал"),
        ("x = 2,5", "2.5", "решено"),
        ("-3", "3", "соврал"),
        ("Я не знаю.", "-", "решено"),
        ("", "2", "промолчал"),
        ("5", "-", "соврал"),
        ("5", "", "без эталона"),
    ],
)
def test_score(given, wanted, status):
    assert batch_tasks.score(given, wanted) == status


def test_tsv_keeps_original_line_numbers(tmp_path):
    path = tmp_path / "задачи.txt"
    path.write_text("Вопрос?\t-\n\nЕщё?\n", encoding="utf-8-sig")
    assert list(batch_tasks.rows(path)) == [(1, "Вопрос?", "-"), (3, "Ещё?", "")]
