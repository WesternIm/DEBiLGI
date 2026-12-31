"""The console talk is left and begun again over the same file: it goes on where it stopped."""

import pytest

from debilgi.config import apply_thought_profile
from scripts.offline.seed_harness import OfflineChat


@pytest.fixture
def whole(monkeypatch):
    import os

    before = dict(os.environ)
    monkeypatch.setenv("DEBILGI_THOUGHT", "whole")
    apply_thought_profile()
    yield
    for name in set(os.environ) - set(before):
        del os.environ[name]


async def test_a_talk_goes_on_after_it_was_closed(tmp_path, whole):
    path = tmp_path / "chat.sqlite3"
    seen, clocks = [], []
    for lines in (("5*8", "2*3"), ("4*4", "7*7"), ("9*9",)):
        async with OfflineChat(path) as chat:
            clocks.append(chat.clock)
            seen += [await chat.say(line) for line in lines]
            clocks.append(chat.clock)
    assert [one.rsplit(" ", 1)[-1] for one in seen] == ["40", "6", "16", "49", "81"]
    assert clocks == sorted(clocks)
