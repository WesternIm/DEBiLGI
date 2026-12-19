"""Live answers on records: people tell the bot a few things, then one asks about someone.

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 DEBILGI_THOUGHT_INFERENCE=1 [DEBILGI_THOUGHT_ANSWER=1] \\
    [DEBILGI_THOUGHT_RULES=1] python scripts/offline/thought_live_probe.py SEED_DB WORK_DIR \\
        OUT_JSON [scenario,scenario] [--harness PATH]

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
}


def main() -> None:
    seed, work, out = map(Path, sys.argv[1:4])
    args = sys.argv[4:]
    harness_path = ".codex_work/seed_harness.py"
    if "--harness" in args:
        harness_path = args[args.index("--harness") + 1]
        args = [a for a in args if a not in {"--harness", harness_path}]
    names = set(args[0].split(",")) if args else set(SCENARIOS)
    spec = importlib.util.spec_from_file_location("seed_harness", harness_path)
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    probe.DIALOGUES = tuple(SCENARIOS.items())
    work.mkdir(parents=True, exist_ok=True)
    rows = asyncio.run(probe.probe(harness, seed, work, scenario_names=names))
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str))
    for row in rows:
        if row["prompt"].endswith("?"):
            print(row["scenario"], row["prompt"], "→",
                  row["sent_text"] or row["prepared_text"] or "(молчит)")


if __name__ == "__main__":
    main()
