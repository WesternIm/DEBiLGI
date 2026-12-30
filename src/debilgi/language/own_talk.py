"""How the people of one server talk, counted night by night over the ready books
(``DEBILGI_THOUGHT_GROW``).

A ready book is a school: how people write and what they ask about at large. What is said on a
server afterwards adds to it, on that server alone. Only how people *talk* grows here. What they
*claim* is no matter for counting, however many repeat it, and never comes into a book.

So that no rubbish gets in, there are three doors:

* a witness is one person on one day. Whoever says a thing two hundred times in an evening has
  said it once. A word, or a way of asking, is the server's when three different people brought it,
  on three different days, and there were enough witnesses in all;
* what a word is, its company tells, set beside that of the words the ready book knows; being
  spelled like another word is not enough;
* before a night's layer is taken, lines the agent understood are read again with it, stories with
  a known answer among them. A word that spoils one of them is put aside; if none is to blame,
  yesterday's layer stays.

An answer to a request with numbers (``reckoning.abilities``) needs no witnesses: it is worked out
again, and counts when an ability gives that very number.

What has not come through waits in the tally and nobody uses it. The tally holds words, numbers
and marks of people that lead back to no one; it holds no lines, so what was counted can be
forgotten. The last few layers are kept, and one can be taken back. The chain of kinds stays as
the ready book has it: it is settled on all lines at once and does not grow by pieces.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache, wraps
from pathlib import Path

PEOPLE, DAYS = 3, 3   # so many different ones before a thing is the server's
KEPT_LAYERS = 3
_FORGOTTEN = 90       # days after which a word hardly said is not waited for any more
_CLEARLY = 0.6        # so much of its company must be of one sort for a word not to be a slip
_ASKING_LINES = 3000  # at most so many lines a night are read for what they ask
_NOT_SAID = re.compile(r"<[@#:][^>]*>|https?://\S+|```.*?```|`[^`]*`", re.DOTALL)

_SERVER: ContextVar[int | None] = ContextVar("server", default=None)
# (when the layer was last written, looked up once for what is read together)
_WRITTEN: ContextVar[dict | None] = ContextVar("written", default=None)
# (words of nobody's dictionary that this person has told things of: «Все зумрики спят»)
_TOLD_OF: ContextVar[frozenset[str]] = ContextVar("told_of", default=frozenset())
# (what each new word of a line is taken for while the line is tried, ``new_words.py``)
_TAKEN: ContextVar[tuple[tuple[str, str], ...]] = ContextVar("taken", default=())
_TRIED: ContextVar[Layer | None] = ContextVar("tried", default=None)  # one at its exam


@contextmanager
def heard_on(guild_id: int | None) -> Iterator[None]:
    """What is read inside is read as said on this server."""
    token, once = _SERVER.set(guild_id), _WRITTEN.set({})
    try:
        yield
    finally:
        _SERVER.reset(token)
        _WRITTEN.reset(once)


@contextmanager
def knowing(lines: Iterable[str]) -> Iterator[None]:
    """What is read inside is said after these lines: a new word they told of is one by now."""
    from debilgi.config import thought_loose_enabled

    words = frozenset(w for line in lines for w in new_words(line) | new_names(line)) if (
        thought_loose_enabled()) else frozenset()
    token = _TOLD_OF.set(words)
    try:
        yield
    finally:
        _TOLD_OF.reset(token)


@contextmanager
def by_the_book() -> Iterator[None]:
    """What is read inside is a lesson, the same whoever is spoken with and whatever they told."""
    told, taken = _TOLD_OF.set(frozenset()), _TAKEN.set(())
    try:
        yield
    finally:
        _TAKEN.reset(taken)
        _TOLD_OF.reset(told)


def told_of() -> frozenset[str]:
    return _TOLD_OF.get()


@lru_cache(maxsize=8)
def _by_letters(told: frozenset[str]) -> dict[str, frozenset[str]]:
    found = defaultdict(set)
    for word in told:
        for part in _threes(word):
            found[part].add(word)
    return {part: frozenset(words) for part, words in found.items()}


def _threes(text: str) -> set[str]:
    low = text.casefold()
    return {low[i:i + 3] for i in range(max(1, len(low) - 2))}


def told_near(*given) -> frozenset[str]:
    """Of the new words told before, those that can matter to what is read here: they have three
    letters in a row in common with it. A long talk is not read anew for a new word it has not."""
    told = told_of()
    texts = [t for one in given if isinstance(t := getattr(one, "text", one), str)]
    if not told or not texts:
        return told
    near = [_near(told, text) for text in texts]
    return near[0] if len(near) == 1 else frozenset().union(*near)


@lru_cache(maxsize=32768)
def _near(told: frozenset[str], text: str) -> frozenset[str]:
    where = _by_letters(told)
    return frozenset().union(*(where[part] for part in _threes(text) if part in where))


def as_heard_now() -> tuple:
    """All that what a word is taken for depends on, but the word."""
    return _SERVER.get(), _TAKEN.get(), _TOLD_OF.get(), id(_TRIED.get())


@contextmanager
def taking(words: dict[str, str]) -> Iterator[None]:
    """What is read inside takes each of these new words for a form of the one given with it;
    one given with a capital is a name."""
    token = _TAKEN.set(tuple(sorted(words.items())))
    try:
        yield
    finally:
        _TAKEN.reset(token)


def is_taking() -> bool:
    return bool(_TAKEN.get())


def taken_for(word: str) -> str | None:
    return next((lemma for one, lemma in _TAKEN.get() if one == word.casefold()), None)


UNCHANGING = "="  # (before what a word is taken for: it has this one form, as «кофе» has)


_OF_MANY = re.compile(r"(?<!\w)(?:все|некоторые|многие)\s+([а-яё]{4,}ы|[а-яё]{4,}и)\s+"
                      r"(?:это\s+|[—–-]\s+)?(?:не\s+)?([а-яё]+)")


def _named_by_their_place(line: str) -> set[str]:
    """«Все зорки дрюмы», «Все зорки любят мёд»: they are told of, so the word is no «зоркий»."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    found = set()
    for m in _OF_MANY.finditer(line):
        reads, after = (DEFAULT_MORPHOLOGY._parse_word(w) for w in m.groups())
        if reads and all("ADJS" in r.grammemes for r in reads) and (
                not DEFAULT_MORPHOLOGY.knows(m[2]) or after[0].part_of_speech == "verb"
                and after[0].number == "plural" or after[0].part_of_speech == "noun"
                and (after[0].case, after[0].number) == ("nominative", "plural")
                or all("ADJS" in r.grammemes for r in after)):
            found.add(m[1])
    return found


@lru_cache(maxsize=4096)
def new_words(line: str) -> frozenset[str]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    new = {w for w in re.findall(r"[а-яё]{4,}", line.casefold())
           if not DEFAULT_MORPHOLOGY.knows(w)} | _named_by_their_place(line.casefold())
    # (a dash says as much as a word does: «Зелибо — дупуре»)
    if 3 * len(new) > 2 * len(re.findall(r"\w+|(?<=\s)[—–-](?=\s)", line)):
        return frozenset()  # («фепы мируют дрюки»: nothing is known by it of any of them)
    # («Вася фурдил»: where no word known tells of a doing, the new one that ends as doings do
    # is it, and no thing; «Купи гексил» has its doing)
    from debilgi.language.by_tail import likely_doing

    if (told := {w for w in new if likely_doing(w)}) and not any(
            (reads := DEFAULT_MORPHOLOGY.parse_word(w)) and reads[0].is_known
            and reads[0].part_of_speech == "verb"
            for w in re.findall(r"[а-яё]+", line.casefold()) if w not in new):
        new -= told
    counted = {f"{n} {w}" for n, w in re.findall(
        r"(?<!\S)(\d+|сколько|много|мало|несколько) ([а-яё]{4,})", line.casefold()) if w in new}
    return frozenset(new | counted)


@lru_cache(maxsize=4096)
def new_names(line: str) -> frozenset[str]:
    """«Тету — дупуре», «Где живёт Тету?»: a name that looks like a form of some other word, which
    no one would write large there, nor tell what it is in that form."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    found = set()
    for m in re.finditer(r"(?<![^\W_])[А-ЯЁ][а-яё]{2,}(?![^\W_])", line):
        inside = not re.search(r"(?:^|[.!?…:«\"\n])\W*$", line[:m.start()])
        if inside or re.match(r"\s+(?:[—–-]|это)\s", line[m.end():]):
            # (what it may be a slip of is long to look for, and no answer here)
            if m[0][-1] not in "аеёиоуыэюя" or not DEFAULT_MORPHOLOGY.knows(m[0].casefold()):
                continue
            reads = DEFAULT_MORPHOLOGY.parse_word(m[0].casefold())
            if reads and all(
                    r.is_known and r.part_of_speech == "noun" and r.case != "nominative"
                    and not {"Name", "Surn", "Patr", "Geox", "Orgn"} & r.grammemes
                    for r in reads):
                found.add(m[0].casefold())
    return frozenset(found)


@lru_cache(maxsize=4096)
def may_be_of(word: str) -> tuple[str, ...]:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    number, _, thing = word.rpartition(" ")  # («5 тарпух»: many of «тарпуха», not one «тарпух»)
    few = number[-1:] in {"1", "2", "3", "4"} and number[-2:-1] != "1"
    form = None if not number or number[-1:] == "1" and few else (
        "genitive", "singular" if few else "plural")
    return tuple(dict.fromkeys(DEFAULT_MORPHOLOGY.guessed_lemmas(thing, form)))


def is_told(word: str) -> bool:
    """Whether this new word, in this form or another, was used by the person before."""
    told = told_of()
    return bool(told) and (word in told or any(
        set(may_be_of(word)) & set(may_be_of(other)) for other in told))


def told_forms(word: str, lemma: str) -> int:
    """How many of the forms this person used, this one too, may be of ``lemma``."""
    told = told_of() | {word}
    return sum(lemma in may_be_of(w) for w in told) + (lemma in told)


def lemma_told(word: str) -> str | None:
    """«в шмарнике» may be of «шмарник» or of «шмарника»; heard «Шмарник стоит», it is the first:
    the one that more of the forms this person used may be of, or the very word as written."""
    if not is_told(word) or len(may := may_be_of(word)) < 2:
        return None
    forms = {lemma: told_forms(word, lemma) for lemma in may}
    best = max(forms.values())
    found = [lemma for lemma in may if forms[lemma] == best]
    return found[0] if best > 1 and len(found) == 1 else None


def enabled() -> bool:
    from debilgi.config import thought_grow_enabled

    return thought_grow_enabled()


def voice() -> tuple | None:
    """Which layer is over the books now: ``None`` while there is none, as on most servers."""
    if (tried := _TRIED.get()) is not None:
        return "tried", tried.built_at
    guild_id = _SERVER.get()
    if guild_id is None or not enabled():
        return None
    if (known := _WRITTEN.get()) is not None and "at" in known:
        return known["at"]
    try:
        at = int(guild_id), layers_path(guild_id).stat().st_mtime_ns
    except OSError:
        at = None
    if known is not None:
        known["at"] = at
    return at


def by_voice(maxsize: int) -> Callable:
    """``lru_cache`` for what is read from words alone: a server with words of its own has
    readings of its own."""
    def around(read: Callable) -> Callable:
        kept = lru_cache(maxsize)(lambda _voice, *given, **named: read(*given, **named))

        @wraps(read)
        def reading(*given, **named):
            return kept((voice(), told_near(*given), _TAKEN.get()), *given, **named)

        reading.cache_clear, reading.cache_info = kept.cache_clear, kept.cache_info
        return reading
    return around


# --- the tally --------------------------------------------------------------------------------


@dataclass
class Heard:
    """One thing people say: by how many witnesses, by whom and when (no more than is needed),
    when last, and what stood by it."""

    times: int = 0
    people: list = field(default_factory=list)
    days: list = field(default_factory=list)
    last: str = ""
    near: Counter = field(default_factory=Counter)

    def add(self, person: str, day: str, near: Iterable = ()) -> None:
        self.times += 1
        self.last = day
        for kept, new, most in ((self.people, person, PEOPLE), (self.days, day, DAYS)):
            if new not in kept and len(kept) < most:
                kept.append(new)
        self.near.update(near)

    def is_theirs(self, times: int) -> bool:
        return len(self.people) >= PEOPLE and len(self.days) >= DAYS and self.times >= times


@dataclass
class Tally:
    until: str = ""  # the first day not counted yet
    words: dict[str, Heard] = field(default_factory=dict)
    asked: dict[str, dict[str, Heard]] = field(default_factory=dict)  # doing → place → …
    things: dict[str, Heard] = field(default_factory=dict)
    told: dict[str, Counter] = field(default_factory=dict)
    shown: dict[str, int] = field(default_factory=dict)  # (abilities) how it was asked → examples

    def save(self, path: Path) -> None:
        def flat(heard: Heard) -> list:
            return [heard.times, heard.people, heard.days, heard.last, dict(heard.near)]

        _write(path, {
            "until": self.until, "words": {w: flat(h) for w, h in self.words.items()},
            "asked": {d: {p: flat(h) for p, h in places.items()}
                      for d, places in self.asked.items()},
            "things": {t: flat(h) for t, h in self.things.items()}, "told": self.told,
            "shown": self.shown})

    @classmethod
    def load(cls, path: Path) -> Tally:
        data = _read(path)
        if data is None:
            return cls()

        def full(row: list) -> Heard:
            return Heard(row[0], row[1], row[2], row[3], Counter(row[4]))

        return cls(data["until"], {w: full(h) for w, h in data["words"].items()},
                   {d: {p: full(h) for p, h in places.items()}
                    for d, places in data["asked"].items()},
                   {t: full(h) for t, h in data["things"].items()},
                   {d: Counter(c) for d, c in data["told"].items()}, data.get("shown", {}))


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, separators=(",", ":"))
    os.replace(temporary, path)


def _read(path: Path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            return json.load(source)
    except (OSError, ValueError, EOFError):
        return None


def take(tally: Tally, day: str, said: Iterable[tuple[str, str]], book, *,
         asks: bool = False) -> None:
    """Count one whole day of (person, line)."""
    from debilgi.language.heard_forms import SIDES, line_tokens
    from debilgi.reckoning import abilities

    said = list(said)
    for way in abilities.shown_in([text for _, text in said]):
        tally.shown[way] = tally.shown.get(way, 0) + 1
    lines: dict[str, dict[str, None]] = defaultdict(dict)
    for person, text in said:
        if plain := _NOT_SAID.sub(" ", text).strip():
            lines[person][plain] = None
    for person, own in lines.items():
        near: dict[str, set[str]] = defaultdict(set)
        for line in own:
            tokens = ["^", *line_tokens(line)[:60], "$"]
            for i, word in enumerate(tokens[1:-1], 1):
                if not word[0].isalpha() or len(word) < 2 or word in book.common or (
                        word in book.written_for):
                    continue
                near[word] |= {f"{step} {tokens[i + step]}" for step in SIDES
                               if 0 <= i + step < len(tokens)}
        for word, stood in near.items():
            tally.words.setdefault(word, Heard()).add(person, day, stood)
        if asks:
            _take_asks(tally, person, day, own)
    old = (date.fromisoformat(day) - timedelta(days=_FORGOTTEN)).isoformat()
    tally.words = {w: h for w, h in tally.words.items()
                   if h.last >= old or len(h.people) >= PEOPLE}


def _take_asks(tally: Tally, person: str, day: str, lines: Iterable[str]) -> None:
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.unread_parts import sentences_of
    from debilgi.language.wondering import asked_of, places_told

    doings, things = set(), set()
    for line in lines:
        for sentence in sentences_of(line):
            try:
                asked, which, told = asked_of(
                    sentence, read_thoughts(sentence, perspective="other"))
            except (ValueError, IndexError, KeyError):
                continue
            doings |= {(doing, json.dumps(place, ensure_ascii=False)) for doing, place in asked}
            things |= set(which)
            for doing, places in told:
                tally.told.setdefault(doing, Counter()).update(places_told(places))
    for doing, place in doings:
        tally.asked.setdefault(doing, {}).setdefault(place, Heard()).add(person, day)
    for thing in things:
        tally.things.setdefault(thing, Heard()).add(person, day)


# --- the layer --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layer:
    """What came through the doors: it stands over the ready books and takes nothing from them."""

    written_for: dict[str, str] = field(default_factory=dict)
    small: tuple[str, ...] = ()
    seen: dict[str, dict[str, float]] = field(default_factory=dict)
    odd: tuple[str, ...] = ()
    common: tuple[str, ...] = ()
    said: dict[str, int] = field(default_factory=dict)
    doings: dict[str, list] = field(default_factory=dict)  # doing → [place, times]
    things: dict[str, int] = field(default_factory=dict)
    told: dict[str, dict[str, int]] = field(default_factory=dict)
    shown: dict[str, int] = field(default_factory=dict)
    built_at: str = ""

    def without(self, words: set[str]) -> Layer:
        """The layer, had these words not been said."""
        def left(of):
            return {w: v for w, v in of.items() if w not in words} if isinstance(
                of, dict) else tuple(w for w in of if w not in words)

        mark = hashlib.sha256(" ".join(sorted(words)).encode()).hexdigest()[:8]
        return replace(self, built_at=f"{self.built_at}-{mark}", **{
            name: left(getattr(self, name)) for name in (
                "written_for", "small", "seen", "odd", "common", "said", "doings")})


def settle(tally: Tally, book, company) -> Layer:
    """What the tally is sure enough of."""
    from debilgi.language.heard_forms import (
        MIN_MET,
        NEIGHBOURS,
        _sorts_of,
        used_as,
    )
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.wondering import MIN_ASKED
    from debilgi.reckoning import abilities

    theirs = {w: h for w, h in sorted(tally.words.items()) if h.is_theirs(MIN_MET)}
    written, small, seen, odd, common = {}, [], {}, [], []
    words = company.words if company is not None else ()
    sorts = {w: _sorts_of(w) for w in (*words, *theirs)} if theirs else {}
    at = {w: i for i, w in enumerate(words)}
    single = [i for i, w in enumerate(words) if theirs and len(sorts[w][0]) == 1]
    for word, heard in theirs.items():
        shares = full = is_small = near = None
        if len(single) >= NEIGHBOURS:
            near = company.vectors @ company.of({
                (int(k.split(" ", 1)[0]), k.split(" ", 1)[1]): n for k, n in heard.near.items()})
            shares, full, is_small = used_as(word, near, single, words,
                                             {**book.said, word: heard.times}, sorts)
        if full is None and not is_small and (meant := DEFAULT_MORPHOLOGY.slip_of(word)):
            if near is not None and meant in at and (
                    near > near[at[meant]]).sum() < NEIGHBOURS:
                full = meant  # one keystroke away from it, and among its nearest by company
            elif max((shares or {}).values(), default=0) < _CLEARLY:
                continue  # it may be a slip («сегодна»): not a word of its own yet
        if shares is not None:
            seen[word] = shares
        if full is not None:
            written[word] = full
        elif is_small:
            small.append(word)
        (common if sorts[word][1] else odd).append(word)
    doings = {doing: ways for doing, places in sorted(tally.asked.items())
              if (ways := [[place, h.times] for place, h in sorted(places.items())
                           if h.is_theirs(MIN_ASKED)])}
    return Layer(written, tuple(small), seen, tuple(odd), tuple(common),
                 {w: theirs[w].times for w in (*common, *odd)}, doings,
                 {t: h.times for t, h in sorted(tally.things.items()) if h.is_theirs(MIN_ASKED)},
                 {d: dict(tally.told[d]) for d in doings if d in tally.told},
                 abilities.agreeing(tally.shown),
                 datetime.now(UTC).isoformat())


def _dir() -> Path:
    from debilgi.language.distributional import artifact_dir

    return artifact_dir()


def tally_path(guild_id: int) -> Path:
    return _dir() / f"guild_{int(guild_id)}.talk.json.gz"


def layers_path(guild_id: int) -> Path:
    return _dir() / f"guild_{int(guild_id)}.grown.json.gz"


@lru_cache(maxsize=16)
def _layers(guild_id: int, _stamp: int) -> tuple[Layer, ...]:
    data = _read(layers_path(guild_id)) or []
    return tuple(Layer(**{**one, **{name: tuple(one[name]) for name in (
        "small", "odd", "common")}}) for one in data)


def layer() -> Layer | None:
    at = voice()
    found = _layers(*at) if at is not None else ()
    return found[0] if found else None


def here() -> Layer | None:
    """The layer in use: the one at its exam, or this server's."""
    return _TRIED.get() or layer()


def over(book, merged: Callable):
    """The ready book with what this server added; the very book where it added nothing."""
    own = here()
    return book if own is None else merged(book, own)


def keep(guild_id: int, new: Layer | None) -> None:
    """Put a layer on top (``None``: take the top one back)."""
    path = layers_path(guild_id)
    had = _read(path) or []
    rows = had[1:] if new is None else [new.__dict__, *had][:KEPT_LAYERS]
    _write(path, rows)
    if (known := _WRITTEN.get()) is not None:
        known.clear()


# --- the exam ---------------------------------------------------------------------------------


@contextmanager
def _trying(new: Layer) -> Iterator[None]:
    token = _TRIED.set(new)
    try:
        yield
    finally:
        _TRIED.reset(token)


def _understood(lines: Iterable[str]) -> dict[str, tuple]:
    from debilgi.language.by_places import told_whole
    from debilgi.language.semantic_graph import proposition_key, read_thoughts

    found = {}
    for line in lines:
        try:
            found[line] = tuple(proposition_key(t) for t in told_whole(
                read_thoughts(line, perspective="other")))
        except (ValueError, IndexError, KeyError):
            found[line] = ()
    return found


def _words_in(key) -> set[str]:
    return {key} if isinstance(key, str) else set().union(*map(_words_in, key)) if isinstance(
        key, (tuple, list, frozenset, set)) else set()


def _worked_out(stories: Iterable[tuple[str, str, str]]) -> dict[str, bool]:
    """Whether each story with a known answer comes out right: numbers do not go by votes."""
    from debilgi.reckoning.asked import lesson, told_in
    from debilgi.reckoning.stories import CannotBe, NotTold

    known, right = lesson(), {}
    for story, question, answer in stories if known is not None else ():
        got = "?"
        try:
            if (told := told_in(story, question, known.numbers)) is not None:
                got = str(known.stories.answer(*told))
        except NotTold:
            pass
        except CannotBe:
            got = "!"
        right[f"{story} {question}"] = got == answer
    return right


def exam_stories() -> list[tuple[str, str, str]]:
    path = Path(__file__).resolve().parents[3] / "scripts/offline/lessons/reckoning_exam.txt"
    try:
        rows = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [tuple(row.split("|")[1:4]) for row in rows if row.count("|") == 3 and row[0] != "#"]


def examined(new: Layer, old: Layer | None, lines: Iterable[str], stories=None) -> Layer | None:
    """The layer without the words that spoil what was understood before (``lines`` with the layer
    there was, stories by their answers); ``None`` where no word is to blame for it."""
    from debilgi.language.heard_forms import line_tokens
    from debilgi.language.unread_parts import sentences_of

    stories = exam_stories() if stories is None else list(stories)
    lines = list(dict.fromkeys((*lines, *(s for story, *_ in stories
                                          for s in sentences_of(story)))))
    with _trying(old or Layer(built_at="none")):
        before, right = _understood(lines), _worked_out(stories)
    for _ in range(KEPT_LAYERS):
        with _trying(new):
            now, still = _understood(lines), _worked_out(stories)
        words = {*new.said}
        # a line with a new word in it was understood without it, and may come out otherwise: the
        # word is to blame only when it takes more of such lines away than it gives
        gives: Counter = Counter()
        spoiled = []
        for line, was in before.items():
            if with_it := words & set(line_tokens(line)):
                kept = _words_in(was) - words <= _words_in(now[line])
                gives.update({w: bool(now[line] and kept) - bool(was) for w in with_it})
            elif was and now[line] != was:
                spoiled.append(line)
        spoiled += [w for w, gave in gives.items() if gave < 0]
        spoiled += [story for story, was in right.items() if was and not still[story]]
        if not spoiled:
            return new
        blamed = words & {w for line in spoiled for w in line_tokens(line)}
        if not blamed:
            return None
        new = new.without(blamed)
    return None


# --- the night --------------------------------------------------------------------------------


def stale(guild_id: int, today: date | None = None) -> bool:
    """A whole day has passed that was not counted."""
    until = _until(guild_id)
    return not until or until < (today or datetime.now(UTC).date()).isoformat()


_UNTIL: dict[int, tuple[int, str]] = {}


def _until(guild_id: int) -> str:
    try:
        stamp = tally_path(guild_id).stat().st_mtime_ns
    except OSError:
        return ""
    if _UNTIL.get(guild_id, (0, ""))[0] != stamp:
        _UNTIL[guild_id] = stamp, (_read(tally_path(guild_id)) or {}).get("until", "")
    return _UNTIL[guild_id][1]


def grow(guild_id: int, said: Iterable[tuple[str, int | str | None, str]], today: date) -> str:
    """Count the whole days of ``said`` ((day, person, line)) that were not counted, and put on the
    layer they give if it passes the exam. Returns what came of it."""
    from debilgi.language.heard_forms import Company, company_path, line_tokens, ready
    from debilgi.language.wondering import book_path as asks_path

    book = ready()
    if book is None:
        return "no book"
    tally = Tally.load(tally_path(guild_id))
    days: dict[str, list] = defaultdict(list)
    for day, person, text in said:
        if tally.until <= day < today.isoformat() and text:
            # a mark of the person that leads back to no one: only whether it is another one counts
            mark = hashlib.sha256(f"{guild_id}:{person}".encode()).hexdigest()[:8]
            days[day].append((mark, text))
    asks_left, asking = _ASKING_LINES, asks_path().exists()
    read_for_asks = set()
    for day in sorted(days, reverse=True):  # (the newest are read for what they ask first)
        if asks_left > 0:
            read_for_asks.add(day)
        asks_left -= len(days[day])
    with heard_on(guild_id):
        for day in sorted(days):
            take(tally, day, days[day], book, asks=asking and day in read_for_asks)
    tally.until = today.isoformat()
    tally.save(tally_path(guild_id))
    try:
        company = Company.load(company_path())
    except (OSError, ValueError, KeyError):
        company = None
    new = settle(tally, book, company)
    with heard_on(guild_id):
        old = layer()
    if (new.said, new.doings, new.things, new.shown) == (
            (old.said, old.doings, old.things, old.shown) if old else ({}, {}, {}, {})):
        return "nothing new"
    latest = [text for day in sorted(days)[-7:] for _, text in days[day]][-300:]
    passed = examined(new, old, [t for t in latest if 2 < len(line_tokens(t)) < 40])
    if passed is None:
        return "failed the exam"
    keep(guild_id, passed)
    return f"{len(passed.said)} words, {len(passed.doings)} doings asked about"


async def rebuild(database, guild_id: int, today: date | None = None) -> str:
    """The night's work of one server, off the event loop."""
    import asyncio

    today = today or datetime.now(UTC).date()
    rows = await database.fetchall(
        """SELECT substr(occurred_at, 1, 10) AS day, actor_id,
                  json_extract(payload_json, '$.content') AS content FROM events
           WHERE guild_id = ? AND event_type IN ('MESSAGE_CREATED', 'MESSAGE_REPLIED')
             AND COALESCE(json_extract(payload_json, '$.author_is_bot'), 0) = 0
             AND occurred_at >= ? AND occurred_at < ?
           ORDER BY occurred_at DESC LIMIT 200000""",
        (guild_id, _until(guild_id), today.isoformat()))
    said = [(row["day"], row["actor_id"], str(row["content"])) for row in reversed(rows)
            if row["content"]]
    return await asyncio.to_thread(grow, guild_id, said, today)
