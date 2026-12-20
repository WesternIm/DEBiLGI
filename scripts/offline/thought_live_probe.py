"""Live answers on records: people tell the bot a few things, then one asks about someone.

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 DEBILGI_THOUGHT_INFERENCE=1 [DEBILGI_THOUGHT_ANSWER=1] \\
    [DEBILGI_THOUGHT_RULES=1] python scripts/offline/thought_live_probe.py SEED_DB WORK_DIR \\
        OUT_JSON [scenario,scenario] [--harness PATH] [--images seed|world]

Runs the scenarios below through the whole reply pipeline of ``probe_response_contract.py``
(one seed copy each) and prints what the bot answered to each question. ``person`` is another
member of the server, ``day`` a later day. Test data only, nothing of it is in the bot's code.
"""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probe_response_contract as probe  # noqa: E402


def _person(text, person=0, day=0):
    return {"text": text, "person": person, "day": day}


SCENARIOS = {
    "inf_two": ("Петя — брат Оли.", "Петя живёт в Туле.", "Где живёт брат Оли?"),
    "inf_three": ("Оля — подруга Иры.", "Петя — брат Оли.", "Петя работает врачом.",
                  "Кем работает брат подруги Иры?"),
    "inf_polar": ("Петя — брат Оли.", "Петя живёт в Казани.", "Брат Оли живёт в Москве?"),
    "inf_unknown": ("Петя — брат Оли.", "Где живёт брат Оли?"),
    # what someone else told is theirs: the asker gets no answer from it
    "inf_other_person": (_person("Петя — брат Оли.", 1), _person("Петя живёт в Туле.", 1),
                         "Где живёт брат Оли?"),
    # three people on two days show a rule; the asker's own records and the rule answer
    "rule_confirmed": (
        _person("Серёжа — брат Веры.", 1), _person("Вера — дочь Бори.", 1),
        _person("Серёжа — сын Бори.", 1),
        _person("Рома — брат Юли.", 2), _person("Юля — дочь Гали.", 2),
        _person("Рома — сын Гали.", 2),
        _person("Егор — брат Нины.", 3, 1), _person("Нина — дочь Зои.", 3, 1),
        _person("Егор — сын Зои.", 3, 1),
        _person("Антон — брат Лены.", 0, 1), _person("Лена — дочь Наташи.", 0, 1),
        _person("Антон живёт в Омске.", 0, 1), _person("Где живёт сын Наташи?", 0, 1)),
    # one person showed it: a guess, said with the words people here use for not sure
    "rule_one_author": (
        _person("Наверное, Гоша живёт в Перми.", 4), _person("Кажется, Маша живёт в Туле.", 4),
        _person("Серёжа — брат Веры.", 1), _person("Вера — дочь Бори.", 1),
        _person("Серёжа — сын Бори.", 1),
        _person("Антон — брат Лены.", 0, 1), _person("Лена — дочь Наташи.", 0, 1),
        _person("Антон живёт в Омске.", 0, 1), _person("Где живёт сын Наташи?", 0, 1)),
    # (fragments) a bare answer to the question just put to the speaker is the speaker's fact
    "answer_person": (_person("Ты откуда?", 1), "Из Москвы.", "Откуда я?"),
    "answer_polar": (_person("Ты замужем?", 1), "Нет.", "Я замужем?"),
    "answer_work": (_person("Кем ты работаешь?", 1), "Учителем.", "Кем я работаю?"),
    "answer_lives": (_person("Где ты живёшь?", 1), "В Казани.", "Где я живу?"),
    # what one person answered stays theirs: another asks and gets nothing from it
    "answer_other": (_person("Ты откуда?", 1), "Из Москвы.", _person("Откуда я?", 1)),
    # (Я7, with --images) a word nobody here speaks of, beside one people do: a guess to confirm
    "image_one": (_person("Взял кружку на кухне.", 1), "Я налил квас в кружку."),
    "image_web": (_person("Чайник опять сломался.", 1), "Я заварил отвар в чайнике."),
    "image_none": (_person("Зашёл в магазин после работы.", 1), "Я купил плед в магазине."),
}


def _night_images(seed: Path, work: Path, guild: int, *, with_world: bool) -> None:
    """What the night recount (Я7) would leave for the server: word images from the seed chat's
    human messages, and, with ``world``, from the image bench's world chat too (as if people of
    this server had spoken of drinks, fruit, animals and tools)."""
    import os
    import random
    import sqlite3

    from debilgi.language import distributional

    os.environ["DEBILGI_DISTRIBUTIONAL_DIR"] = str(work / "vectors")
    connection = sqlite3.connect(seed)
    texts = [json.loads(row[0]).get("content") or "" for row in connection.execute(
        "SELECT payload_json FROM events WHERE event_type IN ('MESSAGE_CREATED', "
        "'MESSAGE_REPLIED') AND COALESCE(json_extract(payload_json, '$.author_is_bot'), 0) = 0")]
    if with_world:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import thought_image_bench

        texts += thought_image_bench.world_lines(random.Random(7))[0]
    images, kinds = distributional.build_images(texts)
    distributional._save_images(distributional.images_path(guild), images, kinds)


def main() -> None:
    seed, work, out = map(Path, sys.argv[1:4])
    args = sys.argv[4:]
    harness_path = ".codex_work/seed_harness.py"
    if "--harness" in args:
        harness_path = args[args.index("--harness") + 1]
        args = [a for a in args if a not in {"--harness", harness_path}]
    images = None
    if "--images" in args:
        images = args[args.index("--images") + 1]
        args = [a for a in args if a not in {"--images", images}]
    names = set(args[0].split(",")) if args else set(SCENARIOS)
    spec = importlib.util.spec_from_file_location("seed_harness", harness_path)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    probe.DIALOGUES = tuple(SCENARIOS.items())
    work.mkdir(parents=True, exist_ok=True)
    if images:
        _night_images(seed, work, harness.GUILD, with_world=images == "world")
    rows = asyncio.run(probe.probe(harness, seed, work, scenario_names=names))
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
    for row in rows:
        if row["prompt"].endswith("?"):
            print(row["scenario"], row["prompt"], "→",
                  row["sent_text"] or row["prepared_text"] or "(молчит)")


if __name__ == "__main__":
    main()
