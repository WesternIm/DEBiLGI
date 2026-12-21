"""A conversation with the bot, every turn shown with what it thought.

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 DEBILGI_THOUGHT_INFERENCE=1 DEBILGI_THOUGHT_WIDE=1 \\
    DEBILGI_THOUGHT_ANSWER=1 DEBILGI_THOUGHT_FRAGMENTS=1 \\
    python scripts/offline/thought_talk.py TALK_JSON SEED_DB WORK_DIR OUT_JSON [--harness PATH]

``TALK_JSON`` is a list of turns: a string is said by the first person, ``{"text": ...,
"person": 1}`` by another member. Each turn goes through the whole reply pipeline of
``probe_response_contract.py``; for each turn the script prints what the reader took from it,
what memory knew, what the bot decided, every answer it built with the reason it was kept or
dropped, and what it said. Test data only, nothing of it is in the bot's code.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thought_live_probe as live  # noqa: E402


def _gloss(thought) -> str:
    kind = "вопрос" if thought.clause_kind == "question" else "мысль"
    parts = ", ".join(
        f"{d.role}={(d.argument.preposition + ' ') if d.argument.preposition else ''}"
        f"{d.argument.head.lemma}" for d in thought.dependencies)
    return f"{kind}{' НЕ' if thought.negated else ''} {thought.predicate.lemma}: {parts}"


def show(rows, turns) -> None:
    from debilgi.language.semantic_graph import read_thoughts

    for row, turn in zip(rows, turns, strict=False):
        person = turn.get("person", 0) + 1 if isinstance(turn, dict) else 1
        print(f"\n### человек {person}: {row['prompt']}")
        read = [_gloss(t) for t in read_thoughts(row["prompt"], perspective="user")]
        print("  прочитал:", read or "ничего")
        claims = (row.get("claim_result") or {}).get("claims") or []
        if claims:
            print("  память:", [(c.get("predicate"), "нет" if c.get("polarity") == -1 else "да")
                                for c in claims][:3])
        for step in row.get("steps") or []:
            details = step.get("details") or {}
            if step.get("component") == "response_activation":
                decision = details.get("decision") or {}
                print("  решил:", decision.get("mode"), decision.get("reason"))
            if step.get("component") == "response_arbitrator":
                for score in details.get("scores") or []:
                    verdict = ("принят" if score.get("eligible")
                               else f"отброшен: {score.get('rejection_reasons')}")
                    print(f"  кандидат: {score.get('text')!r} | {verdict} | "
                          f"балл {round(score.get('total', 0), 2)}")
        print("  ответил:", repr(row["sent_text"]) if row.get("sent_text")
              else f"молчит ({row.get('failure_reason')})",
              f"[{row.get('source')}]" if row.get("source") else "")


def main() -> None:
    talk, seed, work, out = sys.argv[1:5]
    turns = json.loads(Path(talk).read_text(encoding="utf-8"))
    live.SCENARIOS = {"talk": tuple(turns)}
    sys.argv = [sys.argv[0], seed, work, out, "talk", *sys.argv[5:]]
    live.main()
    show(json.loads(Path(out).read_text(encoding="utf-8")), turns)


if __name__ == "__main__":
    main()
