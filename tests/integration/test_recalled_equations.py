"""Same evidence in one turn or in several. No variable is the numeral to its right."""

import pytest

from debilgi import config
from tests.integration.test_asking_talk import _talk


@pytest.mark.parametrize(
    ("turns", "answer"),
    [
        (["2x = 5", "Чему равен x?"], "x = 2,5"),
        (["1 234x = 2468", "Чему равен x?"], "x = 2"),
        (["3x = 12", "Чему равен x?"], "x = 4"),
        (["Дано 2x = 5", "Сколько x?"], "x = 2,5"),
        (["Дано уравнение 2x = 5. Сколько x?"], "x = 2,5"),
        (
            [
                "Все RTX это видеокарты. Все видеокарты поддерживают вулкан. "
                "Титан это RTX. Титан поддерживает вулкан?"
            ],
            "Титан поддерживает вулкан.",
        ),
        (
            [
                "Все Admin это User.",
                "Все User читают книги.",
                "Олег это Admin.",
                "Олег читает книги?",
            ],
            "Олег читает книги.",
        ),
    ],
)
async def test_recall_whole_claim(tmp_path, monkeypatch, turns, answer):
    monkeypatch.setenv("DEBILGI_THINKING", "1")
    monkeypatch.setenv("DEBILGI_THINKING_GENERALIZE", "1")
    for flag in config.THOUGHT_FLAGS:
        monkeypatch.setenv(f"DEBILGI_THOUGHT_{flag}", "1")
    assert await _talk(tmp_path, turns) == answer
