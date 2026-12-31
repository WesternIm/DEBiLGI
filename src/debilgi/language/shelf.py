"""What the agent read in books (``DEBILGI_THOUGHT_TAUGHT``): known, thought with, not talked like.

Texts lie as they are in ``data/known/books/*.txt``. They are read once by the same reader as the
talk (``python -m debilgi.language.shelf``, or at night when a text is new) and only what was
understood whole is kept, in ``shelf.json.gz`` beside them, each thought with the book and the
sentence it is from. How people talk is never learnt here: a book of science teaches what things
are, and the words to say it with stay those of the talk.

A book also says what is called how («хлорид натрия, или поваренная соль», «… называют …»). Such
names are of one thing: it is thought of under one of them, and spoken of by the name the asker
used.

What was reckoned is believed first, then what the developers told (``taught``), then the books,
then people.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
from collections.abc import Iterable
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from debilgi.config import _ON, THOUGHT_FLAGS
from debilgi.language.line_core import WRITTEN_AS_NAME
from debilgi.language.productive_nlg import ClauseThought, ConceptArgument, identity_graph

logger = logging.getLogger(__name__)
ORIGIN = "book"
SHELF = "shelf.json.gz"
# a sentence with one of these leans on the ones around it, and is no knowledge by itself
_LEANS = frozenset({
    "этот", "это", "тот", "такой", "данный", "он", "она", "оно", "они", "его", "её", "ее", "их",
    "свой", "себя", "я", "мы", "ты", "вы", "мой", "твой", "наш", "ваш", "который", "другой",
    "там", "тогда", "тут", "здесь", "затем", "следующий", "последний", "вышеупомянутый"})
_PARTS = frozenset({"unread", "content", "condition", "comparison"})  # what is told by halves
_HELD = 0.9  # so great a part of the words that mean something is in the thought, and each thing
_LONG = 40   # words: a longer sentence is hardly ever understood whole
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")


def folder() -> Path:
    from debilgi.language import taught

    return taught.folder() / "books"


def enabled() -> bool:
    from debilgi.language import taught

    return taught.enabled()


# --- reading ----------------------------------------------------------------------------------


def _told_in_words(text: str) -> str:
    """The text without its headings, tables, formulas and code: a sentence runs through none of
    them, and each item of a list begins anew."""
    from debilgi.language.shapes import shapes

    told, out = iter(shapes(text)), []
    for line in text.split("\n"):
        shape = next(told)[0] if line.strip() else ""
        before = out[-1].rstrip() if out else ""
        if shape == "item" and line.lstrip()[0].islower() and before and before[-1] not in ".!?:;":
            shape = "text"  # (a sentence broken by the edge of the page goes on)
        out += {"text": [line], "item": ["", line]}.get(shape, [""])
    return "\n".join(out)


def sentences(text: str) -> list[str]:
    """The sentences of a printed text: its lines may break anywhere, its paragraphs do not."""
    from debilgi.config import thought_loose_enabled
    from debilgi.language.pages import unbroken
    from debilgi.language.torn import mended

    text = mended(unbroken(text))
    if thought_loose_enabled():
        text = _told_in_words(text)
    found = []
    for piece in re.split(r"\n\s*\n", text.replace("\xad", "")):
        piece = re.sub(r"\s+", " ", re.sub(r"\[[^\]]{0,30}\]", "", piece)).strip()
        found += [s.strip() for s in re.split(
            r"(?<=[.!?…])(?<!\b[А-ЯЁа-яё]\.)(?<!\b(?:гг|вв|см|др|пр|тыс|млн)\.)"
            r"\s+(?=[«\"(—–-]*[А-ЯЁ])".replace(
                r"(?<!\b(?:гг|вв|см|др|пр|тыс|млн)\.)",
                "".join(rf"(?<!\b{w}\.)" for w in ("гг", "вв", "см", "др", "пр", "тыс", "млн"))),
            piece)]
    return [s for s in found if s]


def _all_words(thought: ClauseThought):
    return [w for d in thought.dependencies for w in (
        d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)]


def understood(sentence: str) -> tuple[ClauseThought, ...]:
    """What a sentence of a book tells by itself, where all of it was understood; else nothing."""
    from debilgi.language.semantic_graph import read_thoughts
    from debilgi.language.structured_utterance import analyze_structured_utterance

    sentence = _OR.sub(r"\1 ", sentence)  # (what else it is called is told by ``named_alike``)
    # («Кит — это млекопитающее», «Это млекопитающее»: only the second points back)
    sentence = re.sub(r"([—–-])\s+это\b", r"\1", sentence)
    words = _WORD.findall(sentence.casefold())
    if not 2 <= len(words) <= _LONG or sentence.rstrip()[-1:] not in ".!" or "=" in sentence or (
            _LEANS & set(words)):
        return ()
    told = read_thoughts(sentence, perspective="other")
    if not told or any(t.clause_kind != "statement" or "guess" in t.evidence for t in told):
        return ()
    held = {w for t in told for x in (t.predicate, *_all_words(t))
            for w in _WORD.findall(x.surface.casefold())}
    meant = [(t.surface.casefold(), t.part_of_speech)
             for t in analyze_structured_utterance(sentence).tokens
             if t.part_of_speech in {"noun", "proper_noun", "adjective", "participle", "verb",
                                     "gerund", "number"} or t.surface[:1].isdigit()]
    lost = [(word, part) for word, part in meant if word not in held]
    if any(part in {"noun", "proper_noun"} for _, part in lost) or (
            len(lost) > (1 - _HELD) * len(meant)):
        return ()  # («используются для борьбы с …» without the «борьбы» is another thing)
    names = {w.casefold() for w in _WORD.findall(sentence)[1:] if w.istitle()}
    return tuple(_with_names(t, names) for t in told if _by_itself(t))


def _with_names(thought: ClauseThought, names: set[str]) -> ClauseThought:
    """«Атмосфера защищает Землю»: written as a name inside a sentence, it is one here."""
    def named(word):
        return word if word.surface.casefold() not in names or word.part_of_speech != "noun" else (
            replace(word, features=(*word.features, WRITTEN_AS_NAME)))

    return replace(thought, dependencies=tuple(replace(d, argument=replace(
        d.argument, head=named(d.argument.head),
        postmodifiers=tuple(map(named, d.argument.postmodifiers))))
        for d in thought.dependencies))


def _by_itself(thought: ClauseThought) -> bool:
    places = {d.role: d.argument for d in thought.dependencies}
    who = places.get("subject")
    return (who is not None and who.head.part_of_speech in {"noun", "proper_noun"}
            # («Золото не ржавеет» tells of gold; «Растения есть» tells nothing)
            and (len(places) > 1 or thought.predicate_class == "lexical")
            and not _PARTS & set(places)
            and not any(w.lemma in _LEANS for w in _all_words(thought)))


_CALLED = re.compile(r"(?i)^(.{3,60}?)\s+(?:также\s+|часто\s+|ещё\s+|еще\s+)?"
                     r"называ(?:ют|ет|ется|ются)\s+(?:также\s+|ещё\s+|еще\s+)?(.{3,60}?)[.!]?$")
_OR = re.compile(r"^([^,.;:()]{3,60}), или ([^,.;:()]{3,60}),\s*")


def named_alike(sentence: str) -> tuple[ConceptArgument, ConceptArgument] | None:
    """Two names of one thing a sentence gives: «Поваренная соль, или хлорид натрия, …», «Хлорид
    натрия называют поваренной солью»."""
    if other := _OR.match(sentence):
        found = [_thing(p, "nominative") for p in other.groups()]
    elif (other := _CALLED.match(sentence)) and "," not in sentence:
        # («Соль называют …», «Соль называется …»: what is called is in one case or the other)
        found = [_thing(other[1], "nominative", "accusative"), _thing(other[2], "instrumental")]
    else:
        return None
    return (found[0], found[1]) if None not in found else None


_SHORT = re.compile(r"\s*\(([A-ZА-ЯЁ][A-ZА-ЯЁ\d-]{1,7})\)")
_CASES = ("nominative", "genitive", "dative", "accusative", "instrumental", "prepositional")


def shortened(told: Iterable[str]) -> list[tuple[ConceptArgument, ConceptArgument]]:
    """The short names a text gives to things: «Центральный процессор (ЦП) выполняет …». What
    stands in brackets is a name when it is made of the words before it, letter by letter; else
    («библиотека динамической компоновки (DLL)») when the text brings it in there and says it of
    nothing else. «Завод (СССР)» is where, and a place is no name of a thing."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    given: dict[str, dict] = {}
    seen: set[str] = set()
    for sentence in told:
        for found in _SHORT.finditer(sentence):
            short = found[1]
            words, made = _named_before(sentence[:found.start()], short)
            thing = None if words is None else _thing(" ".join(words), *_CASES)
            if thing is not None and _core(thing) in given.get(short, ()):
                continue
            if thing is not None and (made or short not in seen and not any(
                    r.grammemes & {"Geox", "Orgn"} or r.is_known and r.part_of_speech != "noun"
                    for r in DEFAULT_MORPHOLOGY.parse_word(short.casefold()))):
                given.setdefault(short, {}).setdefault(_core(thing), thing)
            elif not made:
                given.setdefault(short, {})[None] = None  # (of something else as well)
        seen.update(re.findall(r"[A-ZА-ЯЁ][A-ZА-ЯЁ\d-]+", sentence))
    pairs = []
    for short, things in given.items():
        if len(things) != 1 or None in things:
            continue
        (thing,) = things.values()
        if (alone := _exists(short, "ет")) is None:
            continue
        beside = _exists(f"{thing.head.surface.capitalize()} {short}", "ет")
        pairs += [(thing, name) for name in (alone, beside)
                  if name is not None]
    return pairs


def _named_before(before: str, short: str) -> tuple[list[str] | None, bool]:
    """The words a short name in brackets stands for, and whether it is made of them."""
    words = _WORD.findall(re.split(r"[,;:()«»]|\s[—–-]\s", before)[-1])
    letters = re.sub(r"[^а-яёa-z]", "", short.casefold())
    for count in range(1, len(words) + 1):
        if _made_of(letters, [w.casefold() for w in words[-count:]]):
            return words[-count:], True
    longest = None
    for count in range(1, min(len(words), 6) + 1):
        if _thing(" ".join(words[-count:]), *_CASES) is not None:
            longest = words[-count:]
        elif longest is not None and count > len(longest) + 2:
            break
    return longest, False


def _made_of(letters: str, words: list[str]) -> bool:
    """«озу» of «оперативное запоминающее устройство»: the first letter of each word, in turn; a
    word may give more of its letters, and a small one («и», «по») none."""
    if not letters:
        return not any(len(w) > 3 for w in words)
    if not words:
        return False
    word, rest = words[0], words[1:]
    if len(word) <= 3 and _made_of(letters, rest):
        return True
    return any(word.startswith(letters[:1]) and _within(letters[:n], word) and _made_of(
        letters[n:], rest) for n in range(1, min(len(letters), len(word)) + 1))


def _within(letters: str, word: str) -> bool:
    at = iter(word)
    return all(letter in at for letter in letters)


def _exists(name: str, ending: str) -> ConceptArgument | None:
    """What «… существует» tells of, when all of the name is of it."""
    from debilgi.language.semantic_graph import read_thoughts

    told = read_thoughts(f"{name} существу{ending}.", perspective="other")
    places = {d.role: d.argument for d in told[0].dependencies} if len(told) == 1 else {}
    if set(places) != {"subject"}:
        return None
    of = places["subject"]
    said = [w for x in (of.head, *of.modifiers, *of.postmodifiers) for w in _WORD.findall(x.surface)]
    return of if len(said) == len(_WORD.findall(name)) else None


def _thing(words: str, *cases: str) -> ConceptArgument | None:
    """«поваренной солью» → what it names."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    said, head = words.casefold().split(), None
    for at, word in enumerate(said):
        reads = DEFAULT_MORPHOLOGY.parse_word(word)
        if head is None and any(r.part_of_speech == "adjective" and r.case in cases
                                for r in reads):
            continue
        if head is None:
            head = next(((at, r) for r in reads if r.part_of_speech == "noun"
                         and r.case in cases and r.is_known
                         # («Петя, или Вася, …» are two, and no two names of one)
                         and not r.grammemes & {"Name", "Surn", "Patr"}), None)
        elif not any(r.part_of_speech in {"noun", "adjective"} and r.case == "genitive"
                     for r in reads):
            return None  # («хлорид натрия»: behind it only what it is of)
        if head is None:
            return None
    if head is None:
        return None
    at, noun = head
    named = [DEFAULT_MORPHOLOGY.inflect(w, case="nominative", number=noun.number, **(
        {"gender": noun.gender} if i < at and noun.number == "singular" and noun.gender else {}))
        if i <= at else w for i, w in enumerate(said)]
    if None in named:
        return None
    return _exists(" ".join(named).capitalize(), "ет" if noun.number == "singular" else "ют")


def read(path: Path) -> dict:
    """What one text tells: thoughts and names, with the sentence each is from."""
    text = path.read_text(encoding="utf-8")
    thoughts, told = [], sentences(text)
    short = shortened(told)
    names = [[identity_graph(a) for a in pair] for pair in short]
    known = {name.head.surface for _, name in short}
    for number, sentence in enumerate(told, 1):
        # (what a thing is called for short is told apart, and is no part of what is said of it)
        sentence = _SHORT.sub(lambda m: "" if m[1] in known else m[0], sentence)
        if (pair := named_alike(sentence)) is not None:
            names.append([identity_graph(a) for a in pair])
        for at, thought in enumerate(understood(sentence)):
            thoughts.append({"id": f"book:{path.stem}:{number}.{at}", "said": sentence,
                             "thought": identity_graph(replace(thought, evidence=()))})
    return {"thoughts": thoughts, "names": names, "of": len(told)}


def mark(path: Path) -> str:
    """What a reading is known by, the text and who read it: what a reader that knew less made of
    a text is not the last word on it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] + ":" + _reader(tuple(
        flag for flag in THOUGHT_FLAGS if os.environ.get(
            f"DEBILGI_THOUGHT_{flag}", "1").strip().lower() not in _ON))


@lru_cache(maxsize=4)
def _reader(without: tuple[str, ...]) -> str:
    """The reader as it is now: its code, and the parts of thought turned off by hand."""
    code = hashlib.sha256(" ".join(without).encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        code.update(path.read_bytes())
    return code.hexdigest()[:16]


def save(books: dict, where: Path) -> None:
    temporary = where.with_name(where.name + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as out:
        json.dump(books, out, ensure_ascii=False, separators=(",", ":"))
    os.replace(temporary, where)


# --- knowing ----------------------------------------------------------------------------------


def _core(argument: ConceptArgument) -> tuple:
    return (argument.head.lemma, tuple(sorted(m.lemma for m in argument.modifiers)),
            tuple(m.lemma for m in argument.postmodifiers))


def _file() -> tuple | None:
    path = folder() / SHELF
    try:
        return path, path.stat().st_mtime_ns
    except OSError:
        return None


def records() -> tuple:
    return _loaded(*found)[0] if (found := _file()) else ()


def names() -> dict:
    """Each other name of a thing → the one it is thought of under."""
    return _loaded(*found)[1] if (found := _file()) else {}


@lru_cache(maxsize=2)
def _loaded(path: Path, _changed: int) -> tuple[tuple, dict, dict, dict]:
    """(records, other name → the one it is thought of by, index by word, other name as it is)."""
    from debilgi.language import taught
    from debilgi.language.dialogue_obligations import thought_from_data
    from debilgi.language.semantic_graph import MeaningRecord

    with gzip.open(path, "rt", encoding="utf-8") as source:
        books = json.load(source)
    of, other_names = {}, {}
    for book in books.values():
        for pair in book["names"]:
            one, other = (_argument(a) for a in pair)
            if _core(one) != _core(other):
                of.setdefault(_core(other), one)
                other_names.setdefault(_core(other), other)
    for alias, thing in list(of.items()):  # «A, или B», «B, или C»
        seen = {alias}
        while (more := of.get(_core(thing))) is not None and _core(thing) not in seen:
            seen.add(_core(thing))
            thing = more
        of[alias] = thing
    told = []
    for book in books.values():
        for item in book["thoughts"]:
            thought = under_one_name(thought_from_data(item["thought"]), of)
            told.append(MeaningRecord(item["id"], item["id"], item["said"], "fact", (), (
                thought,), origin=ORIGIN))
    return tuple(told), of, taught.by_word(told), other_names


def _argument(data: dict) -> ConceptArgument:
    from debilgi.language.productive_nlg import ConceptLexeme

    def lexeme(value: dict) -> ConceptLexeme:
        return ConceptLexeme(
            value["lemma"], value["surface"], value["part_of_speech"],
            tuple(tuple(pair) for pair in value["features"]), value["entity_kind"],
            value.get("participant_ref"))

    return ConceptArgument(
        lexeme(data["head"]), tuple(map(lexeme, data["modifiers"])), data["preposition"],
        data["grammatical_case"], tuple(map(lexeme, data["postmodifiers"])))


def under_one_name(thought: ClauseThought, of: dict | None = None) -> ClauseThought:
    """The thought with each thing under the name it is thought of by."""
    of = names() if of is None else of
    if not of:
        return thought
    return replace(thought, dependencies=tuple(
        d if (thing := of.get(_core(d.argument))) is None else replace(
            d, argument=_put(thing, d.argument)) for d in thought.dependencies))


def _put(thing: ConceptArgument, instead: ConceptArgument) -> ConceptArgument:
    """The name in the place of another one: its own words, the place's case and preposition."""
    number = dict(instead.head.features).get("number")
    case = instead.grammatical_case or dict(instead.head.features).get("case")
    features = {**dict(thing.head.features), **({"case": case} if case else {}),
                **({"number": number} if number else {})}
    return replace(thing, preposition=instead.preposition,
                   grammatical_case=instead.grammatical_case,
                   head=replace(thing.head, features=tuple(sorted(features.items()))))


def _said_most(names_of_it) -> ConceptArgument:
    """The name people say the most: the one whose rarest word is said the most."""
    from debilgi.language.heard_forms import heard

    book = heard()

    def said(name) -> tuple[int, int]:
        times = [0 if book is None else book.said.get(w.lemma, 0) for w in (
            name.head, *name.modifiers, *(
                m for m in name.postmodifiers if m.part_of_speech == "noun"))]
        return min(times), sum(times)

    return max(names_of_it, key=said)


def as_people_say(thought: ClauseThought) -> ClauseThought:
    """What was thought in the words of science, said in the words of the talk."""
    return as_asked(thought, None)


def as_asked(answer: ClauseThought, asked: ClauseThought | None) -> ClauseThought:
    """The answer with each thing called as the asker called it, and otherwise as people do."""
    if not (known := names()):
        return answer
    others: dict = {}
    for alias, thing in known.items():
        others.setdefault(_core(thing), [thing]).append(_loaded(*_file())[3][alias])
    called = {thing: _said_most(of_it) for thing, of_it in others.items()}
    for d in asked.dependencies if asked is not None else ():
        if _core(d.argument) in others:
            called[_core(d.argument)] = d.argument
        if (thing := known.get(_core(d.argument))) is not None:
            called[_core(thing)] = d.argument
    return replace(answer, dependencies=tuple(
        d if (said := called.get(_core(d.argument))) is None else replace(
            d, argument=_put(said, d.argument)) for d in answer.dependencies))


def bearing_on(asked: ClauseThought, told: Iterable[ClauseThought] = ()) -> tuple:
    from debilgi.language import taught

    if (found := _file()) is None:
        return ()
    known, _, index, _ = _loaded(*found)
    return taught.bearing_on(asked, told, known, index)


# --- reading at night -------------------------------------------------------------------------


def _new() -> tuple[dict, dict, list[str]]:
    """(what was read, the texts there are, which of them are new)."""
    try:
        books = json.loads(gzip.decompress((folder() / SHELF).read_bytes()))
    except (OSError, ValueError):
        books = {}
    texts = {path.name: path for path in sorted(folder().glob("*.txt"))}
    new = [n for n, path in texts.items() if books.get(n, {}).get("mark") != mark(path)]
    return books, texts, new


def stale() -> bool:
    """A text was put there, or taken away, since the books were read."""
    books, texts, new = _new()
    return bool(new) or set(books) != set(texts)


def main() -> None:
    """``python -m debilgi.language.shelf [jobs]``: read what is new, forget what was taken away.
    A text that was read already is read again only when it or the reader has changed. It is read
    with all the parts of thought but those turned off by hand, whoever starts this."""
    import sys
    from concurrent.futures import ProcessPoolExecutor

    for flag in THOUGHT_FLAGS:
        os.environ.setdefault(f"DEBILGI_THOUGHT_{flag}", "1")
    books, texts, new = _new()
    with ProcessPoolExecutor(int((*sys.argv[1:], "1")[0])) as pool:
        for name, book in zip(new, pool.map(read, [texts[n] for n in new]), strict=True):
            books[name] = {**book, "mark": mark(texts[name])}
            print(f"{name}: sentences {book['of']}, thoughts {len(book['thoughts'])}, "
                  f"names {len(book['names'])}", flush=True)
    if texts or books:
        save({name: books[name] for name in texts}, folder() / SHELF)


if __name__ == "__main__":
    main()
