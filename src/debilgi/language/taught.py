"""What the developers told the agent (``DEBILGI_THOUGHT_TAUGHT``), kept apart from what people say.

Plain lines in ``data/known/*.txt`` (or ``DEBILGI_KNOWN_DIR``), read by the same reader as the talk
and kept as the same records, only of another origin. They are believed before what people say of
the world, and are the measure it is held against. Nothing said in a chat ever gets here, whoever
says it: the only way in is a file put there. What people say otherwise is neither overwritten nor
hidden: the agent says both, and at night such clashes are put on a list for the developers, who may
be wrong too. A line of the list says what is told and by how many people on how many days, and
names no one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

logger = logging.getLogger(__name__)
ENV_DIR = "DEBILGI_KNOWN_DIR"
ORIGIN = "developers"
_ROOT = Path(__file__).resolve().parents[3]
_SHIPPED = _ROOT / "books" / "known"  # (what comes with the code: what the agent itself is)
_NEAR = 400  # so many records at most bear on one question


def enabled() -> bool:
    from debilgi.config import thought_taught_enabled

    return thought_taught_enabled()


def folder() -> Path:
    return Path(os.environ.get(ENV_DIR, "").strip() or _ROOT / "data" / "known")


def _files() -> tuple:
    where = [folder()] if os.environ.get(ENV_DIR, "").strip() else [_SHIPPED, folder()]
    try:
        return tuple((path, path.stat().st_mtime_ns) for one in where
                     for path in sorted(one.glob("*.txt")) if path.name != _list_path().name)
    except OSError:
        return ()


def records() -> tuple:
    """Every line of the files as the records it tells."""
    return _read(files) if (files := _files()) else ()


def of_itself() -> tuple:
    """What the files tell of the agent itself; what a person says it is, is not here."""
    from debilgi.language.semantic_graph import _ME, _about

    return tuple(r for r in records() if _about(r.conclusions[0], _ME))


def lines() -> tuple[str, ...]:
    """The lines as they are written: a formula is no thought, and is used as it stands."""
    return _lines(files) if (files := _files()) else ()


@lru_cache(maxsize=2)
def _lines(files: tuple) -> tuple[str, ...]:
    return tuple(line.strip() for path, _changed in files
                 for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#"))


@lru_cache(maxsize=2)
def _read(files: tuple) -> tuple:
    from debilgi.language.semantic_graph import _ME, MeaningRecord, _about, read_thoughts
    from debilgi.language.unread_parts import sentences_of

    found = []
    for path, _changed in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.startswith("#") or "=" in line:
                continue  # (a formula is no thought: ``lines``)
            source = f"known:{path.stem}:{number}"
            told = [t for said in sentences_of(line.strip())
                    for t in ([t for t in read_thoughts(said, perspective="user")
                               if _about(t, _ME)]  # («Ты бот.»: told to it, of it)
                              or read_thoughts(said, perspective="other"))
                    if t.clause_kind == "statement" and "guess" not in t.evidence]
            if not told:
                logger.warning("known line was not understood: %s:%d", path.name, number)
            found += [MeaningRecord(f"{source}.{at}", source, line.strip(), "fact", (), (t,),
                                    origin=ORIGIN) for at, t in enumerate(told)]
    return tuple(found)


@lru_cache(maxsize=2)
def _by_word(of: tuple) -> dict:
    return by_word(of)


def by_word(of: tuple) -> dict:
    index = defaultdict(list)
    for at, record in enumerate(of):
        for word in _words(record.conclusions[0]):
            index[word].append(at)
    return index


def _words(thought: ClauseThought) -> set[str]:
    return {word.lemma for d in thought.dependencies
            for word in (d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)
            if word.part_of_speech in {"noun", "proper_noun", "adjective"}}


def bearing_on(asked: ClauseThought, told: Iterable[ClauseThought] = (),
               known: tuple | None = None, index: dict | None = None) -> tuple:
    """The records that may bear on a question: they share a thing with it, with what people told of
    that thing (``told``), or with one another. Out of the developers' own, or of others given with
    their ``index`` by word."""
    known = records() if known is None else known
    if not known:
        return ()
    index, words, near = _by_word(known) if index is None else index, _words(asked), set()
    told = [_words(t) for t in told]
    while True:  # what is asked of, what is told of that, and what is told of what is told
        words |= {w for one in told if one & words for w in one}
        new = {at for word in words for at in index.get(word, ())} - near
        if not new or len(near) + len(new) > _NEAR:
            break
        near |= new
        words |= {w for at in new for w in _words(known[at].conclusions[0])}
    return tuple(known[at] for at in sorted(near))


def against(told: ClauseThought, near: tuple | None = None) -> ClauseThought | None:
    """What the developers' data (or the records ``near`` it) say instead of what was told;
    ``None`` where they do not contradict it (they say nothing of it, or tell something else
    besides)."""
    from debilgi.language.semantic_graph import moves_on_records

    near = bearing_on(told) if near is None else near
    if not near or told.clause_kind != "statement" or "guess" in told.evidence:
        return None
    kind, instead = moves_on_records(
        replace(told, clause_kind="question", focus_role=None, negated=False, evidence=()),
        tuple(r.conclusions[0] for r in near), single=frozenset())[0]
    return instead if kind == "answer" and (
        "correction" in instead.evidence and not told.negated
        or "correction" not in instead.evidence and instead.negated != told.negated) else None


def people_say() -> ClauseThought:
    """«Люди говорят», with what they say as its clause."""
    return ClauseThought(
        ConceptLexeme("говорить", "говорят", "verb", (("number", "plural"), ("tense", "present"))),
        (SemanticDependency("subject", ConceptArgument(
            ConceptLexeme("человек", "люди", "noun", (
                ("animacy", "animate"), ("case", "nominative"), ("gender", "masculine"),
                ("number", "plural"))), grammatical_case="nominative")),),
        confidence=0.86, clause_kind="statement", evidence=("told_as_theirs",))


# --- the list for the developers --------------------------------------------------------------


def _list_path() -> Path:
    return folder() / "clashes.txt"


def _state() -> dict:
    try:
        return json.loads(_list_path().with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"until": {}, "clashes": {}}


def stale(guild_id: int, today: str) -> bool:
    """A whole day has passed whose words were not held against what is known."""
    return bool(records()) and _state()["until"].get(str(guild_id), "") < today


def note(guild_id: int, told: Iterable[tuple[str, int | str, ClauseThought]], today: str) -> int:
    """Hold what was told ((day, person, thought)) against what is known; returns how many
    different clashes are on the list."""
    from debilgi.config import night_known_dir_enabled
    from debilgi.language.productive_nlg import realize_thought

    if night_known_dir_enabled():
        _list_path().parent.mkdir(parents=True, exist_ok=True)
    state, seen = _state(), {}
    for day, person, thought in told:
        key = repr((thought.predicate.lemma, thought.negated, thought.dependencies))
        if key not in seen:
            instead = against(thought)
            said = None if instead is None else [
                next(iter(realize_thought(replace(t, evidence=()), limit=1)), None)
                for t in (instead, thought)]
            seen[key] = None if said is None or None in said else " | ".join(
                one.text for one in said)
        if seen[key] is None:
            continue
        row = state["clashes"].setdefault(seen[key], {"people": [], "days": [], "last": ""})
        # a mark that leads back to no one: only whether it is another person counts
        mark = hashlib.sha256(f"{guild_id}:{person}".encode()).hexdigest()[:8]
        row["people"] = sorted({*row["people"], mark})
        row["days"] = sorted({*row["days"], day})
        row["last"] = max(row["last"], day)
    state["until"][str(guild_id)] = today
    lines = ["# Что люди говорят иначе, чем в данных. знаю | говорят | людей | дней | когда"]
    lines += [f"{what} | {len(row['people'])} | {len(row['days'])} | {row['last']}"
              for what, row in sorted(state["clashes"].items(), key=lambda item: (
                  -len(item[1]["people"]), item[0]))]
    for path, text in ((_list_path().with_suffix(".json"), json.dumps(state, ensure_ascii=False)),
                       (_list_path(), "\n".join(lines) + "\n")):
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    return len(state["clashes"])


async def compare(database, guild_id: int, today: str) -> int:
    """The night's part: what the people of a server told of the world since the last time."""
    import asyncio

    from debilgi.language.dialogue_obligations import thought_from_data

    rows = await database.fetchall(
        """SELECT DISTINCT substr(e.occurred_at, 1, 10) AS day, e.actor_id, c.thought_json
           FROM meaning_evidence x JOIN meaning_claims c ON c.claim_id = x.claim_id
           JOIN events e ON e.event_id = x.source_event_id
           WHERE c.guild_id = ? AND c.source_kind = 'other_report'
             AND e.occurred_at >= ? AND e.occurred_at < ?
           ORDER BY e.occurred_at LIMIT 100000""",
        (guild_id, _state()["until"].get(str(guild_id), ""), today))
    told = [(r["day"], r["actor_id"], thought_from_data(json.loads(r["thought_json"])))
            for r in rows]
    return await asyncio.to_thread(note, guild_id, told, today)
