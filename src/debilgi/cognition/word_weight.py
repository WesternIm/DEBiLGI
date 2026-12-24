"""The weight of words (``DEBILGI_THOUGHT_WEIGHT``): what a word does to whoever it is said about.

Two things are kept apart, because «тупой нож» and «тупой человек» carry the same word:

* the *sign* of a word, learned from how the people of this server use it (``build``);
* *whom it lands on* (``landings``), read off the grammar of the very line: the addressee, the
  speaker, someone else, or a thing. A thing is not hurt by a bad word.

How a sign is learned. The words whose sign is already known (``social.signals`` and the names
of the feelings) are the only anchors; no word is added by hand. Three witnesses, all counted
over the server's own lines, have to agree:

1. *it is used to judge*: the words that stand before it are those that stand before the known
   judgements («очень …», «такой …», «ты …»). This is what keeps «жена», «новый» or the name of
   a people out: they keep pleasant or unpleasant company but nobody is graded by them;
2. *its nearest judgements*: among known words used like it (count vectors, no neural network),
   the good ones are nearer than the bad ones, or the other way round;
3. *the lines it stands in* lean the same way.

A word that only looks related to a known one («молоко» — «молодец») keeps the relative's sign
only if people do use it to judge. The result is a hypothesis about usage, kept per server beside
its word vectors and recounted at night; it writes no claim and never crosses servers.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

WINDOW = 2          # nearer than the topic window of ``distributional``: use, not subject
MIN_COUNT = 12      # uses before a word can have a learned sign
MIN_PEOPLE = 3      # ... by this many different people
MIN_DAYS = 3        # ... and on this many different days, where days are known (one evening's
#                     joke is no usage)
MAX_VOCAB = 9_000
RANK = 150
NEAREST = 5         # known judgements of each side a word is compared with
COMMON = 4_000      # the words whose spread says what a usual difference is
MARGIN = 0.7        # how far from the usual a difference has to be, in deviations
COMPANY = 0.5       # ... and how far the lines around it have to lean the same way
RELATED = 0.03      # how much a word must stand where judgements stand to keep a relative's sign
MIN_ANCHORS = 12    # known judgements of each side people must use before anything is learned
_SMOOTH = 1e-5
_NEGATIONS = frozenset({"не", "нет", "ни"})


@dataclass(frozen=True)
class WordWeights:
    """Signs learned on one server: ``signs`` lemma → (−1..1), ``judged`` lemma → whether
    people use it to judge, for every word common enough to tell."""

    signs: dict = field(default_factory=dict)
    judged: dict = field(default_factory=dict)
    lines: int = 0
    built_at: str = ""

    def __hash__(self) -> int:
        return hash((self.built_at, self.lines, len(self.signs), len(self.judged)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(
            {"signs": self.signs, "judged": self.judged, "lines": self.lines,
             "built_at": self.built_at}, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> WordWeights:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(dict(data["signs"]), dict(data["judged"]), int(data["lines"]),
                   str(data["built_at"]))


@lru_cache(maxsize=65536)
def _lemma(token: str) -> str:
    """The dictionary form of a word; one the dictionary does not know stays as it was said (a
    guessed correction would count it as another word)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.language.tokenizer import normalize_chat_token

    if not token[:1].isalpha():
        return token
    said = normalize_chat_token(token).canonical
    reading = DEFAULT_MORPHOLOGY.best(said) if DEFAULT_MORPHOLOGY.knows(said) else None
    return reading.lemma if reading is not None else said


def _words(text: str) -> tuple[str, ...]:
    from debilgi.cognition.affect import strip_mentions
    from debilgi.language.tokenizer import tokenize

    return tuple(_lemma(t) for t in tokenize(strip_mentions(text)))


@lru_cache(maxsize=1)
def _named_signs() -> dict[str, int]:
    """Lemma → sign for the words the agent starts with, in any of their readings."""
    from debilgi.cognition.affect import _POINTS
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY
    from debilgi.social.signals import APPROVAL, AVERSION, DISAPPROVAL

    found: dict[str, int] = {}
    for words, sign in ((APPROVAL, 1), (DISAPPROVAL | AVERSION, -1)):
        for word in words:
            for lemma in {word, _lemma(word)}:
                found[lemma] = sign
    for label, (valence, _) in _POINTS.items():
        if abs(valence) >= 0.3:
            found[_lemma(label)] = 1 if valence > 0 else -1
    return {w: s for w, s in found.items() if DEFAULT_MORPHOLOGY.best(w) is not None}


@lru_cache(maxsize=65536)
def named_sign(lemma: str) -> int | None:
    """The sign of a word the agent knows by name: itself, or the full form of a known short
    one («хорошо» — «хороший»). Resemblance is not counted here."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    names = _named_signs()
    if lemma in names:
        return names[lemma]
    reading = DEFAULT_MORPHOLOGY.best(lemma)
    if reading is None or reading.part_of_speech != "adjective":
        return None
    short = DEFAULT_MORPHOLOGY.inflect(
        lemma, form="short_adjective", gender="neuter", number="singular")
    return names.get(short) if short else None


def _frames(lines, index, anchors) -> dict[str, float]:
    """For each word, how much more than usual its left neighbours are those that stand before
    known judgements (mean log-lift; > 0: people judge by it)."""
    left: dict[str, Counter] = defaultdict(Counter)
    for line in lines:
        previous = "^"
        for word in line:
            if word in index:
                left[word][previous] += 1
            previous = word
    before: Counter = Counter()
    for word in anchors:
        uses = sum(left[word].values())
        for neighbour, count in left[word].items():
            before[neighbour] += count / uses  # each known word one voice, however frequent
    usual: Counter = Counter()
    for counts in left.values():
        usual.update(counts)
    all_before, all_usual = sum(before.values()), sum(usual.values())
    lift = {n: math.log((c / all_before + _SMOOTH) / (usual[n] / all_usual + _SMOOTH))
            for n, c in before.items()}
    return {word: sum(c * max(-1.0, lift.get(n, -1.0)) for n, c in counts.items())
            / sum(counts.values()) for word, counts in left.items()}


def _company(lines, authors, index, anchors) -> dict[str, float]:
    """For each word, the sign of the known words it shares lines with, one vote per person, as a
    z-score against how such lines usually lean. «Не» before either turns that side round."""
    good: dict[str, set] = defaultdict(set)
    bad: dict[str, set] = defaultdict(set)
    for line, author in zip(lines, authors, strict=True):
        told = [(i, -anchors[w] if _NEGATIONS & set(line[max(0, i - 2):i]) else anchors[w])
                for i, w in enumerate(line) if w in anchors]
        if not told:
            continue
        for i, word in enumerate(line):
            if word not in index or word in anchors:
                continue
            score = sum(s for _, s in told)
            if _NEGATIONS & set(line[max(0, i - 2):i]):
                score = -score
            if score:
                (good if score > 0 else bad)[word].add(author)
    ups, downs = sum(map(len, good.values())), sum(map(len, bad.values()))
    if not ups or not downs:
        return {}
    base, prior = ups / (ups + downs), 10.0
    result = {}
    for word in good.keys() | bad.keys():
        p, q = len(good[word]) + prior * base, len(bad[word]) + prior * (1.0 - base)
        result[word] = (math.log(p / q) - math.log(base / (1.0 - base))) / math.sqrt(1 / p + 1 / q)
    return result


@dataclass(frozen=True, slots=True)
class Witnesses:
    """What the lines say of one word: how far its nearest judgements lean (deviations from the
    usual), how close they are, how much it stands where judgements stand, what company it keeps."""

    lean: float
    close: float
    judging: float
    company: float
    people: int
    days: int = 0  # on how many different ones; 0: a book, that has no days

    @property
    def sign(self) -> float | None:
        same_way = self.company * math.copysign(1.0, self.lean)
        if (self.people < MIN_PEOPLE or 0 < self.days < MIN_DAYS or self.judging < 0 or self.close < 0
                or abs(self.lean) < MARGIN or same_way < COMPANY):
            return None
        return round(math.tanh(self.lean), 3)


def witnesses(said: Iterable[tuple]) -> tuple[int, dict, dict]:
    """(lines read, anchors, word → ``Witnesses``) of (author, line) pairs of one server, or of
    (author, line, day)."""
    from debilgi.language.distributional import vectors_of

    lines, authors, days = [], [], []
    for author, text, *day in said:
        words = _words(text)
        if words:
            lines.append(words)
            authors.append(author)
            days.append(day[0] if day else None)
    vocabulary, vectors = vectors_of(lines, window=WINDOW, min_count=MIN_COUNT,
                                     max_vocab=MAX_VOCAB, rank=RANK)
    index = {w: i for i, w in enumerate(vocabulary)}
    anchors = {w: s for w in vocabulary if w[:1].isalpha() and (s := named_sign(w))}
    if min(sum(s > 0 for s in anchors.values()),
           sum(s < 0 for s in anchors.values())) < MIN_ANCHORS:
        return len(lines), anchors, {}
    speakers: dict[str, set] = defaultdict(set)
    said_on: dict[str, set] = defaultdict(set)
    for line, author, day in zip(lines, authors, days, strict=True):
        for word in line:
            if word in index and len(speakers[word]) < MIN_PEOPLE:
                speakers[word].add(author)
            if day is not None and word in index and len(said_on[word]) < MIN_DAYS:
                said_on[word].add(day)
    names = list(anchors)
    likeness = vectors @ vectors[[index[w] for w in names]].T
    for column, word in enumerate(names):
        likeness[index[word], column] = -1.0  # a word is no witness about itself
    side = np.array([anchors[w] for w in names])

    def nearest(sign):
        own = np.sort(likeness[:, side == sign], axis=1)
        return own[:, -min(NEAREST, own.shape[1]):].mean(axis=1)

    up, down = nearest(1), nearest(-1)
    lean, close = up - down, np.maximum(up, down)
    lean = (lean - lean[:COMMON].mean()) / (lean[:COMMON].std() or 1.0)
    close = close - close[:COMMON].mean()
    frames = _frames(lines, index, anchors)
    company = _company(lines, authors, index, anchors)
    return len(lines), anchors, {
        word: Witnesses(float(lean[i]), float(close[i]), frames.get(word, -1.0),
                        company.get(word, 0.0), len(speakers[word]),
                        len(said_on[word]))
        for word, i in index.items() if word[:1].isalpha() and len(word) > 2}


def build(said: Iterable[tuple[int | str | None, str]]) -> WordWeights:
    """Learn the signs from (author, line) pairs of one server. Deterministic."""
    lines, anchors, seen = witnesses(said)
    return WordWeights(
        {w: found.sign for w, found in seen.items() if w not in anchors and found.sign},
        {w: found.judging >= RELATED for w, found in seen.items() if found.people >= MIN_PEOPLE},
        lines, datetime.now(UTC).isoformat())


# --- where the server's weights live ----------------------------------------------------------

_CACHE: dict[int, tuple[tuple, WordWeights]] = {}


def weights_path(guild_id: int) -> Path:
    from debilgi.language.distributional import artifact_dir

    return artifact_dir() / f"guild_{int(guild_id)}.signs.json"


def book_path() -> Path:
    """Signs learned from a book (``main``): how people talk at large, for a server whose own
    lines are still too few. A book is read, not lived: it holds no one of any server."""
    from debilgi.language.distributional import ready_book

    return ready_book("book.signs.json")


def for_guild(guild_id: int | None) -> WordWeights | None:
    """The server's own signs over those of the book, empty while neither was learned; None when
    ``DEBILGI_THOUGHT_WEIGHT`` is off. Re-read when a file changes."""
    from debilgi.config import thought_weight_enabled

    if guild_id is None or not thought_weight_enabled():
        return None
    stamps = []
    for path in (weights_path(guild_id), book_path()):
        try:
            stamps.append((path, path.stat().st_mtime_ns))
        except OSError:
            stamps.append((path, None))
    key = tuple(stamps)
    cached = _CACHE.get(int(guild_id))
    if cached is not None and cached[0] == key:
        return cached[1]
    read = []
    for path, stamp in stamps:
        try:
            read.append(WordWeights.load(path) if stamp is not None else None)
        except (OSError, ValueError, KeyError):
            read.append(None)
    own, book = read
    if own is None or book is None:
        weights = own or book or WordWeights()
    else:
        # the server's people speak first: their sign for a word, or that they never judge by it;
        # what they have not settled is as in the book
        weights = WordWeights(
            {**{w: s for w, s in book.signs.items() if own.judged.get(w, True)}, **own.signs},
            {**book.judged, **own.judged}, own.lines, own.built_at + "|" + book.built_at)
    _CACHE[int(guild_id)] = (key, weights)
    return weights


async def rebuild(database, guild_id: int) -> WordWeights:
    """Recount the server's signs from what its people wrote; the counting runs off the loop."""
    import asyncio

    rows = await database.fetchall(
        """SELECT actor_id, json_extract(payload_json, '$.content') AS content,
                  substr(occurred_at, 1, 10) AS day FROM events
           WHERE guild_id = ? AND event_type IN ('MESSAGE_CREATED', 'MESSAGE_REPLIED')
             AND COALESCE(json_extract(payload_json, '$.author_is_bot'), 0) = 0
           ORDER BY occurred_at DESC LIMIT 200000""", (guild_id,))
    from debilgi.language import own_talk

    said = [(row["actor_id"], str(row["content"])) for row in rows if row["content"]]
    if own_talk.enabled():
        # the same doors as for the other books: said again the same day is said once, and what
        # was said on fewer than three days waits
        said = list(dict.fromkeys((row["actor_id"], str(row["content"]).strip(), row["day"])
                                  for row in rows if row["content"]))
    weights = await asyncio.to_thread(build, said)
    await asyncio.to_thread(weights.save, weights_path(guild_id))
    return weights


def stale(guild_id: int, *, older_than_hours: float = 20.0) -> bool:
    try:
        age = datetime.now(UTC).timestamp() - weights_path(guild_id).stat().st_mtime
    except OSError:
        return True
    return age >= older_than_hours * 3600


# --- whom a word lands on ---------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Landing:
    """One judging word of a line and what it is said about."""

    lemma: str
    sign: float
    on: str            # addressee | speaker | person | thing
    whom: str | None   # the person or thing named, None for ты/я


_JUDGING_PARTS = frozenset({"adjective", "noun", "adverb", "predicate"})
_ADDRESSEE, _SPEAKER = frozenset({"ты", "вы"}), frozenset({"я", "мы"})
_THIRD = frozenset({"он", "она", "они"})


def _target(token) -> tuple[str, str | None] | None:
    if token.lemma in _ADDRESSEE:
        return "addressee", None
    if token.lemma in _SPEAKER:
        return "speaker", None
    if token.lemma in _THIRD:
        return "person", token.lemma
    if token.part_of_speech == "noun":
        alive = dict(token.grammatical_features).get("animacy") == "animate"
        return "person" if alive else "thing", token.lemma
    if token.part_of_speech in {"pronoun", "adjective"}:  # «это», «всё», «такое»
        return "thing", token.lemma
    return None


def _described(structure, token):
    """The noun an adjective stands before («тупой нож», «тупой старый нож»), or the word itself."""
    if token.part_of_speech != "adjective":
        return token
    for following in structure.tokens[token.index + 1:]:
        if following.part_of_speech == "noun" and following.semantic_role != "pragmatic_marker":
            return following
        if following.part_of_speech != "adjective" and following.lemma != "и":
            break
    return token


def _by_roles(text: str, weights: WordWeights) -> tuple[Landing, ...]:
    """``landings`` of a Russian line, through the roles every language is read into."""
    from debilgi.cognition.affect import felt_valence
    from debilgi.language.marks import falls, told_words
    from debilgi.language.semantic_graph import _clause_texts
    from debilgi.language.structured_utterance import analyze_structured_utterance

    found = []
    for sentence in _SENTENCES.split(text):
        structure = analyze_structured_utterance(sentence, whole=True)
        clauses = _clause_texts(structure)
        # («дебил, иди сюда» calls the hearer so, «… и дурак», «…, а дурак» go on about someone)
        goes_on = {after.surface for word, after in zip(
            structure.tokens, structure.tokens[1:], strict=False)
            if word.part_of_speech == "conjunction"}
        pieces = [p for clause in clauses for p in _PIECES.split(clause) if p.strip()]
        so_far = None  # whom the piece before was about, for one that only goes on («…, а молодец»)
        for piece in pieces:
            told, tokens = told_words(piece)
            parts = [(t, _RUSSIAN_AS.get((role, _case(t)), role)) for t, (_, role) in zip(
                tokens, told.words, strict=True) if role != "small"]
            # («тупой и злой», «…, но добрый человек»): only said to be so, of nobody in the piece
            bare = bool(parts) and all(_bare(t) for t, _ in parts) and not any(
                t.part_of_speech == "noun" for t, _ in parts[:-1])
            goes = bare and so_far is not None and parts[0][0].surface in goes_on
            alone = bare and so_far is None and parts[-1][0].part_of_speech != "noun"
            turned = told.negated or bare and tokens[0].lemma == "не"
            named = next((_target(t) for t, role in parts if role == "who"), None)
            for word, on, turn in ([(i, None, turned) for i in range(len(parts))] if goes or alone
                                   else falls([(role, _LIVING.get(dict(
                                       t.grammatical_features).get("animacy")))
                                       for t, role in parts], told.state, turned)):
                token = parts[word][0]
                if token.part_of_speech not in _JUDGING_PARTS - {"adverb"} or (
                        # «тот», «такой» only point, «лучше» weighs one thing by another
                        {"Apro", "COMP"} & set(token.grammemes)):
                    continue
                sign = felt_valence(token.surface, weights)
                about = so_far if goes else _target(parts[on][0]) if on is not None else (
                    ("addressee", None) if len(pieces) == 1 or (
                        token.surface not in goes_on) else _target(token))
                if on is None and not goes and about is not None:
                    named = about
                if sign and about is not None:
                    found.append(Landing(token.lemma, -sign if turn else sign, *about))
            so_far = so_far if goes else named
    return tuple(found)


_SENTENCES = re.compile(r"(?<=[.!?…])\s+|(?<=\))\s+")
_PIECES = re.compile(r"[,;:]|\s[-–—]+\s(?=\S+\s+\S+\s)")
_LIVING = {"animate": True, "inanimate": False}  # else not known: «тупой» may be anyone
_RUSSIAN_AS = {("with", "instrumental"): "as"}


def _bare(token) -> bool:
    """A judging word in the form of what someone is said to be."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if token.part_of_speech not in _JUDGING_PARTS - {"adverb"} or "Apro" in token.grammemes:
        return False
    return any(r.case in {None, "nominative"} and r.part_of_speech == token.part_of_speech
               for r in DEFAULT_MORPHOLOGY.parse_word(token.surface.casefold()))


def _case(token) -> str | None:
    return dict(token.grammatical_features).get("case")


def landings(text: str, weights: WordWeights | None) -> tuple[Landing, ...]:
    """Each judging word of the line with whom it is said about, by the grammar of the line: the
    subject it is predicated of («ты тупой», «ты тупой человек»), else the noun it describes
    («тупой нож»), else whom the noun itself calls so («дебил, иди сюда» — the addressee, «этот
    дебил ушёл» — someone else). «Не» turns the sign round."""
    from debilgi.cognition.affect import felt_valence, strip_mentions
    from debilgi.language.dialogue_learning import exchange_analysis

    text = strip_mentions(text)
    if not text:
        return ()
    from debilgi.config import thought_whole_line_enabled

    if thought_whole_line_enabled() and weights is not None:
        return _by_roles(text, weights)
    structure = exchange_analysis(text)[0]
    content = [t for t in structure.tokens if t.surface[:1].isalpha()
               and t.semantic_role != "pragmatic_marker"
               and t.part_of_speech not in {"particle", "interjection", "conjunction"}]
    found = []
    for token in content:
        if token.part_of_speech not in _JUDGING_PARTS or token.clause_index is None \
                or token.clause_index >= len(structure.clauses):
            continue
        sign = felt_valence(token.surface, weights)
        if not sign:
            continue
        clause = structure.clauses[token.clause_index]
        head = _described(structure, token)
        about = None
        if head.index in clause.predicate_complement_indices and clause.subject_indices:
            about = _target(structure.tokens[clause.subject_indices[0]])
        elif head is not token:
            about = _target(head)
        elif token.part_of_speech == "noun" and dict(token.grammatical_features).get(
                "case") == "instrumental":
            # («назвал меня дебилом»: called so is the one it was done to; «не будь дебилом» calls
            # no one anything)
            about = _target(structure.tokens[clause.direct_object_indices[0]]) if (
                clause.direct_object_indices
                and token.index not in clause.direct_object_indices) else None
        elif token.part_of_speech == "noun":
            alone = all(t is token or t.part_of_speech == "adjective" for t in content)
            alive = dict(token.grammatical_features).get("animacy") == "animate"
            before = content[content.index(token) - 1] if content.index(token) else None
            about = ("addressee", None) if token.semantic_role == "vocative" or (
                alive and alone) else _target(before) if (
                # («ты гоблин и пьёшь кофе»: the clause has another predicate, the word still
                # stands right after whom it calls so)
                alive and before is not None and before.semantic_role == "subject"
                and before.part_of_speech == "pronoun") else _target(token)
        if about is not None:
            found.append(Landing(token.lemma, -sign if clause.negated else sign, *about))
    return tuple(found)


@lru_cache(maxsize=4096)
def feeling_sign(lemma: str, weights: WordWeights) -> int | None:
    """The side of a feeling named by a verb («обидеться» −, «понравиться» +), from the state it
    is kin to («обидно», «нравится», «злость»). Only a verb of the feeler's own state (one in
    «-ся»), and only when every state it is kin to has the same sign."""
    from debilgi.cognition.affect import _POINTS
    from debilgi.language.lexical_matching import (
        expressive_family,
        predicate_family,
        same_lexical_family,
    )
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    if not lemma.endswith(("ся", "сь")):
        return None

    def state(word):
        reading = DEFAULT_MORPHOLOGY.best(word)
        return reading is not None and (reading.part_of_speech in {"adverb", "predicate"}
                                        or word.endswith("ся") or word in _POINTS)

    signs = {1 if sign > 0 else -1
             for word, sign in (*_named_signs().items(), *weights.signs.items())
             # («расстроить» — «расстроиться»: what does it to someone names what they then feel)
             if lemma[:-2] == word or state(word) and (
                 predicate_family(lemma, word)
                 or same_lexical_family(lemma, word, minimum_similarity=0.5)
                 or word in _POINTS and expressive_family(lemma, word))}
    return signs.pop() if len(signs) == 1 else None


def main() -> None:
    """``python -m debilgi.cognition.word_weight BOOK.jsonl [...] [--words w ...]``: learn the
    signs of a book (one dialogue a line, ``{"turns": [text or {"speaker", "text"}, ...]}``) and
    keep them beside the servers' vectors."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("books", nargs="+", type=Path)
    parser.add_argument("--words", nargs="*", default=())
    args = parser.parse_args()
    said, number = [], 0
    for book in args.books:
        for line in book.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            number += 1
            for position, turn in enumerate(json.loads(line)["turns"]):
                speaker, text = ((turn["speaker"], turn["text"]) if isinstance(turn, dict)
                                 else (position % 2, turn))
                said.append((f"{number}:{speaker}", text))
    weights = build(said)
    from debilgi.language.distributional import artifact_dir

    out = artifact_dir() / book_path().name  # (the one that comes with the code stays as it is)
    weights.save(out)
    print(f"{len(weights.signs)} signs from {weights.lines} lines -> {out}")
    for word in args.words:
        print(word, weights.signs.get(word), weights.judged.get(word))


if __name__ == "__main__":
    main()
