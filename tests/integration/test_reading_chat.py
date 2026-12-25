"""Run through the same two queues, response gate and bookkeeping as a mention."""

from time import monotonic

from debilgi.language import thinking
from scripts.offline.seed_harness import OfflineChat
from tests.integration.test_asking_talk import all_on  # noqa: F401


async def test_no_partial_answer_or_stuck_queue(tmp_path):
    blocks = "\n".join(f"{n} 0 obj\n<< /Type /Page /Count {n} >>\nendobj" for n in range(1, 9))
    async with OfflineChat(tmp_path / "empty.sqlite3") as chat:
        for text in (
            blocks,
            "Проверь " + "/".join(["directory"] * 12),
            "я " * 2000,
            ("7#\x00\xff[::]" * 500)[:4000],
            "9" * 4000,
            ("a1 \n" * 1000),
        ):
            start = monotonic()
            reply = await chat.say(text, reply=False)
            assert monotonic() - start < 5
            assert reply == "Не получилось прочитать сообщение."
        assert await chat.say("2+2?", reply=False) == "2 + 2 = 4"


async def test_short_deadline_is_seen_before_the_planner(tmp_path, monkeypatch):
    async with OfflineChat(tmp_path / "empty.sqlite3") as chat:
        monkeypatch.setenv(thinking.ENV_SECONDS, "0.000001")
        assert await chat.say("Сколько будет 7 + 3?") == "Не получилось прочитать сообщение."
