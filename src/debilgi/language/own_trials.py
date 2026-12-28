"""«Ты умеешь складывать?»: it tries, and says what came of it (``DEBILGI_THOUGHT_SELF``).

What the agent can do is told to it nowhere: a line that says it can would stay when it no longer
does. A list (``DEBILGI_TRIALS_LESSON``) has only the names of things one may be able to do, each
with a small task and what is to come of it. Asked of one, it does the task by the same way it
answers people, and the answer rests on that. What is not on the list, it doesn't know of itself.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

ENV_LESSON = "DEBILGI_TRIALS_LESSON"
_ROOT = Path(__file__).resolve().parents[3]
_ABLE = frozenset({"уметь", "мочь", "способный"})
_ASIDE = frozenset({"ты", "а", "ну", "и", "вообще", "ли", "ещё", "еще", "хорошо", "как", "по",
                    "на"})
_FEW = 6


@dataclass(frozen=True)
class Trial:
    names: tuple[frozenset[str], ...]  # what it may be called, each as its words
    called: str
    task: tuple[str, ...]
    want: str


def _lemmas(line: str) -> list[str]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    found = []
    for word in re.findall(r"[^\W\d_]+", line.casefold()):
        read = DEFAULT_MORPHOLOGY.best(word)
        found.append(word if read is None else read.lemma)
    return found


def lesson_path() -> Path:
    raw = os.environ.get(ENV_LESSON, "").strip()
    return Path(raw) if raw else _ROOT / "scripts" / "offline" / "lessons" / "i_can.txt"


@lru_cache(maxsize=2)
def _listed(path: Path, _changed: int) -> tuple[Trial, ...]:
    from debilgi.language.unread_parts import sentences_of

    trials = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, task, want = (part.strip() for part in line.split("|"))
        doing, *rest = name.split(" ")
        names = tuple(frozenset(_lemmas(" ".join((one, *rest)))) for one in doing.split("/"))
        trials.append(Trial(names, " ".join((doing.split("/")[0], *rest)),
                            tuple(sentences_of(task)), want.casefold()))
    return tuple(trials)


def trials() -> tuple[Trial, ...]:
    path = lesson_path()
    try:
        return _listed(path, path.stat().st_mtime_ns)
    except OSError:
        return ()


def _done(trial: Trial, in_signs: Callable[[str, list[str]], str | None]) -> str | None:
    """What it answers to the task, by numbers and signs, or by what the told lines say."""
    from debilgi.language.ends import read_told
    from debilgi.language.productive_nlg import realize_thought
    from debilgi.language.semantic_graph import moves_on_records, read_thoughts

    *told, asked = trial.task
    if (said := in_signs(asked, told) or in_signs(" ".join(trial.task), [])) is not None:
        return said
    facts = tuple(t for line in told for t in read_told(line)
                  if t.clause_kind == "statement")
    questions = [t for t in read_thoughts(asked) if t.clause_kind == "question"]
    if len(questions) != 1 or not facts:
        return None
    moves = moves_on_records(questions[0], facts, single=frozenset())
    if not moves or moves[0][0] == "unknown":
        return None
    # (how sure it is of a guess is no matter of whether it can)
    said = next((s.text for s in realize_thought(replace(
        moves[0][1], evidence=()), limit=1)), None)
    if said is None:
        return None
    return f"Да, {said}" if questions[0].focus_role is None and not moves[0][1].negated else said


def _asks_it_done(asked: str) -> bool:
    """A line whose opening word people mostly answer by the thing itself, not by «да» or
    «могу» (``books/expects.ru.json``, counted on live talk), and that holds a task of its own
    after a colon («Можешь решить: 3 + 4?»)."""
    import json
    import statistics

    path = _ROOT / "books" / "expects.ru.json"
    try:
        words = json.loads(path.read_text(encoding="utf-8"))["words"]
    except (OSError, ValueError, KeyError):
        return False
    first = (re.findall(r"\w+", asked.casefold()) or [""])[0]
    shares = [v[0] for v in words.values()]
    told = words.get(first)
    return bool(told and shares and told[0] > statistics.median(shares)
                and re.search(r":\s*\S", asked))


def answered(asked: str, in_signs: Callable[[str, list[str]], str | None]) -> str | None:
    """What to say of an ability asked about; nothing where none is, or it is not on the list."""
    from debilgi.config import thought_self_enabled

    lemmas = _lemmas(asked)
    if not thought_self_enabled() or "?" not in asked or "ты" not in lemmas and (
            lemmas[:1] or [""])[0] not in _ABLE:
        return None
    words = set(lemmas) - _ASIDE
    if _asks_it_done(asked):
        return None  # («Можешь решить: 3 + 4?»: what is asked is the doing, not whether it can)
    if words & _ABLE and words - _ABLE <= {"что"}:
        return _all_of_it(in_signs) if "что" in words else None
    of = [t for t in trials() if any(words - _ABLE and words - _ABLE <= name for name in t.names)]
    if not of or not words & _ABLE and not any(  # («Ты считаешь?» asks what it is doing)
            len(words) > 1 and words <= name for t in of for name in t.names):
        return None
    trial = of[0]
    said = _tried(trial, in_signs)
    task = " ".join(trial.task)
    if said is None:
        return f"Нет, пока не умею. Попробовал: «{task}», и не вышло."
    return f"Да. Проверил себя: «{task}», вышло «{said.rstrip('. ')}»."


def _tried(trial: Trial, in_signs) -> str | None:
    said = _done(trial, in_signs)
    return said if said is not None and trial.want in said.casefold() else None


def _all_of_it(in_signs) -> str | None:
    able = [t.called for t in trials() if _tried(t, in_signs) is not None]
    if not able:
        return None
    more, some = len(able) - _FEW, able[::max(1, len(able) // _FEW)][:_FEW]  # (of every kind)
    return f"Проверил себя, умею: {'; '.join(some)}" + (
        f"; и ещё {more}." if more > 0 else ".")




__all__ = ["answered", "trials"]
