"""Own distributional word vectors (stage Н6): which lemmas are used alike in this community.

PPMI over co-occurrence of content lemmas within a clause, compressed by a truncated SVD
(randomized range finder, numpy only). This is the 1990s count-based method that word2vec and
GloVe approximate; no pretrained model is loaded and nothing here is a neural network.

The vectors say only that two words are *used* alike. They are never knowledge: nothing here
writes a claim, a fact or a hypothesis. Each server gets its own artifact built from the human
messages of that server (nothing transfers between servers), stored as ``guild_<id>.npz`` in
``DEBILGI_DISTRIBUTIONAL_DIR`` (default ``data/distributional``), rebuilt in sleep.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ENV_FLAG = "DEBILGI_DISTRIBUTIONAL"
ENV_DIR = "DEBILGI_DISTRIBUTIONAL_DIR"
WINDOW = 4
MIN_COUNT = 3
MAX_VOCAB = 20_000
RANK = 128
CONTEXT_SMOOTHING = 0.75
# cosine at or above which two different lemmas count as the same topic, scaled by the cosine
SOFT_MATCH = 0.55
_CLAUSE = re.compile(r"[.!?;:\n]+|,\s+(?:а|но|и|или|что|потому|если|когда)\s")
_ROOT = Path(__file__).resolve().parents[3]


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "0").strip().lower() in {"1", "true", "yes", "on"}


def artifact_dir() -> Path:
    raw = os.environ.get(ENV_DIR, "").strip()
    return Path(raw) if raw else _ROOT / "data" / "distributional"


def ready_book(name: str) -> Path:
    """Where a book made beforehand is read from: beside the learned files when one is there (or a
    folder was named), otherwise the one that comes with the code (``books/``). It is only read:
    what is learned at night goes beside the learned files."""
    own = artifact_dir() / name
    shipped = _ROOT / "books" / name
    if os.environ.get(ENV_DIR, "").strip() or own.exists() or not shipped.exists():
        return own
    return shipped


def artifact_path(guild_id: int) -> Path:
    return artifact_dir() / f"guild_{int(guild_id)}.npz"


def clauses(text: str) -> list[tuple[str, ...]]:
    from debilgi.language.content import content_lemmas

    return [lemmas for part in _CLAUSE.split(text) if (lemmas := content_lemmas(part))]


@dataclass(frozen=True, slots=True)
class Embeddings:
    vocabulary: tuple[str, ...]
    vectors: np.ndarray  # unit rows, float32
    counts: np.ndarray
    messages: int
    built_at: str

    @property
    def index(self) -> Mapping[str, int]:
        return _index(self)

    def vector(self, lemma: str) -> np.ndarray | None:
        position = self.index.get(lemma)
        return None if position is None else self.vectors[position]

    def cosine(self, left: str, right: str) -> float:
        if left == right:
            return 1.0
        a, b = self.vector(left), self.vector(right)
        return 0.0 if a is None or b is None else float(a @ b)

    def neighbors(self, lemma: str, count: int = 10) -> list[tuple[str, float]]:
        vector = self.vector(lemma)
        if vector is None:
            return []
        scores = self.vectors @ vector
        order = np.argsort(-scores, kind="stable")
        return [(self.vocabulary[i], round(float(scores[i]), 4))
                for i in order[: count + 1] if self.vocabulary[i] != lemma][:count]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(temporary, vocabulary=np.array(self.vocabulary, dtype=object),
                            vectors=self.vectors, counts=self.counts,
                            meta=np.array([self.messages, self.built_at], dtype=object))
        os.replace(temporary, path)

    @classmethod
    def load(cls, path: Path) -> Embeddings:
        with np.load(path, allow_pickle=True) as data:
            meta = data["meta"]
            return cls(tuple(str(v) for v in data["vocabulary"]),
                       data["vectors"].astype(np.float32), data["counts"],
                       int(meta[0]), str(meta[1]))


_INDEXES: dict[int, dict[str, int]] = {}


def _index(embeddings: Embeddings) -> dict[str, int]:
    key = id(embeddings.vectors)
    if key not in _INDEXES:
        _INDEXES[key] = {word: i for i, word in enumerate(embeddings.vocabulary)}
    return _INDEXES[key]


def build(texts: Iterable[str], *, rank: int = RANK, window: int = WINDOW,
          min_count: int = MIN_COUNT, max_vocab: int = MAX_VOCAB, seed: int = 0) -> Embeddings:
    """PPMI (context distribution smoothed by 0.75) → truncated SVD, symmetric weighting
    ``U·sqrt(S)``, unit rows. Deterministic for the same texts (fixed seed)."""
    sequences: list[tuple[str, ...]] = []
    messages = 0
    frequency: Counter[str] = Counter()
    for text in texts:
        messages += 1
        for clause in clauses(text):
            sequences.append(clause)
            frequency.update(clause)
    now = datetime.now(UTC).isoformat()
    vocabulary, vectors = vectors_of(sequences, window=window, min_count=min_count,
                                     max_vocab=max_vocab, rank=rank, seed=seed)
    counts = np.array([frequency[w] for w in vocabulary], dtype=np.int64)
    return Embeddings(vocabulary, vectors, counts, messages, now)


def vectors_of(sequences: Iterable[tuple[str, ...]], *, window: int, min_count: int,
               max_vocab: int, rank: int, seed: int = 0) -> tuple[tuple[str, ...], np.ndarray]:
    """(vocabulary by frequency, unit rows) of the words of ``sequences`` by the company they
    keep within ``window``; one zero column when nothing can be told."""
    sequences = list(sequences)
    frequency = Counter(word for sequence in sequences for word in sequence)
    vocabulary = tuple(sorted((w for w, c in frequency.items() if c >= min_count),
                              key=lambda w: (-frequency[w], w))[:max_vocab])
    index = {word: i for i, word in enumerate(vocabulary)}
    pairs: Counter[tuple[int, int]] = Counter()
    for clause in sequences:
        ids = [index[w] for w in clause if w in index]
        for i, left in enumerate(ids):
            for offset in range(1, window + 1):
                if i + offset >= len(ids):
                    break
                right = ids[i + offset]
                if left != right:
                    weight = 1.0 / offset  # nearer words count more, as in GloVe
                    pairs[left, right] += weight
                    pairs[right, left] += weight
    size = len(vocabulary)
    if size < 2 or not pairs:
        return vocabulary, np.zeros((size, 1), np.float32)
    keys = np.array(list(pairs.keys()), dtype=np.int64)
    rows, cols = keys[:, 0], keys[:, 1]
    values = np.fromiter(pairs.values(), dtype=np.float64, count=len(pairs))
    total = values.sum()
    row_sum = np.bincount(rows, weights=values, minlength=size)
    context = np.bincount(cols, weights=values, minlength=size) ** CONTEXT_SMOOTHING
    context /= context.sum()
    pmi = np.log(values * 1.0 / total) - np.log(row_sum[rows] / total) - np.log(context[cols])
    keep = pmi > 0
    rows, cols, values = rows[keep], cols[keep], pmi[keep]
    order = np.lexsort((cols, rows))
    rows, cols, values = rows[order], cols[order], values[order]
    k = max(1, min(rank, size - 1))
    vectors = _truncated_svd(rows, cols, values, size, k, seed)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    return vocabulary, vectors.astype(np.float32)


def _sparse_dot(rows, cols, values, size, dense) -> np.ndarray:
    """(sparse COO sorted by row) @ dense."""
    out = np.zeros((size, dense.shape[1]))
    if len(rows) == 0:
        return out
    products = values[:, None] * dense[cols]
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    out[rows[starts]] = np.add.reduceat(products, starts, axis=0)
    return out


def _truncated_svd(rows, cols, values, size, rank, seed) -> np.ndarray:
    """Randomized SVD (Halko et al. 2011) with two power iterations; the PPMI matrix is not
    symmetric, so ``A^T`` is used through the transposed COO."""
    rng = np.random.default_rng(seed)
    probe = rng.standard_normal((size, min(size, rank + 10)))
    order_t = np.lexsort((rows, cols))
    t_rows, t_cols, t_values = cols[order_t], rows[order_t], values[order_t]
    basis, _ = np.linalg.qr(_sparse_dot(rows, cols, values, size, probe))
    for _ in range(2):
        basis, _ = np.linalg.qr(_sparse_dot(t_rows, t_cols, t_values, size, basis))
        basis, _ = np.linalg.qr(_sparse_dot(rows, cols, values, size, basis))
    small = _sparse_dot(t_rows, t_cols, t_values, size, basis).T  # = basis^T A
    left, singular, _ = np.linalg.svd(small, full_matrices=False)
    return (basis @ left[:, :rank]) * np.sqrt(singular[:rank])


_CACHE: dict[int, tuple[float, Embeddings | None]] = {}
_LOCK = threading.Lock()


def for_guild(guild_id: int | None) -> Embeddings | None:
    """The guild's artifact when the flag is on and it exists; re-read when the file changes."""
    if guild_id is None or not enabled():
        return None
    path = artifact_path(guild_id)
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    with _LOCK:
        cached = _CACHE.get(int(guild_id))
        if cached is not None and cached[0] == stamp:
            return cached[1]
        try:
            loaded = Embeddings.load(path)
        except (OSError, ValueError, KeyError):
            loaded = None
        _CACHE[int(guild_id)] = (stamp, loaded)
        return loaded


def soft_overlap(left: set[str], right: set[str], embeddings: Embeddings | None) -> float:
    """Jaccard overlap where a lemma with no exact partner may still match its most similar
    partner, counted by the cosine when it reaches ``SOFT_MATCH``. Without vectors it is the
    exact overlap."""
    if not left or not right:
        return 0.0
    exact = left & right
    matched = float(len(exact))
    if embeddings is not None:
        others = [w for w in right - exact if embeddings.vector(w) is not None]
        for word in left - exact:
            if embeddings.vector(word) is None or not others:
                continue
            best = max(embeddings.cosine(word, other) for other in others)
            if best >= SOFT_MATCH:
                matched += best
    union = len(left | right) - (matched - len(exact))
    return min(1.0, matched / max(1.0, union))


async def human_texts(database, guild_id: int, limit: int = 200_000) -> list[str]:
    """Messages people wrote in this server (never the bot's own replies)."""
    rows = await database.fetchall(
        """SELECT json_extract(payload_json, '$.content') AS content FROM events
           WHERE guild_id = ? AND event_type IN ('MESSAGE_CREATED', 'MESSAGE_REPLIED')
             AND COALESCE(json_extract(payload_json, '$.author_is_bot'), 0) = 0
           ORDER BY occurred_at DESC LIMIT ?""",
        (guild_id, limit),
    )
    return [str(row["content"]) for row in rows if row["content"]]


async def rebuild(database, guild_id: int) -> Embeddings:
    """Build and store the guild's artifact; numpy work runs off the event loop."""
    import asyncio

    texts = await human_texts(database, guild_id)
    embeddings = await asyncio.to_thread(build, texts)
    await asyncio.to_thread(embeddings.save, artifact_path(guild_id))
    return embeddings


def stale(guild_id: int, *, older_than_hours: float = 20.0) -> bool:
    path = artifact_path(guild_id)
    try:
        age = datetime.now(UTC).timestamp() - path.stat().st_mtime
    except OSError:
        return True
    return age >= older_than_hours * 3600 or math.isnan(age)


def main() -> None:
    """``python -m debilgi.language.distributional DATABASE GUILD [WORD ...]``: build the
    guild's artifact now and print the nearest neighbors of the given words."""
    import argparse
    import asyncio

    from debilgi.storage.database import Database

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("guild", type=int)
    parser.add_argument("words", nargs="*")
    args = parser.parse_args()

    async def run() -> Embeddings:
        database = Database(args.database, _ROOT / "migrations")
        await database.initialize()
        try:
            return await rebuild(database, args.guild)
        finally:
            await database.close()

    embeddings = asyncio.run(run())
    print(f"{len(embeddings.vocabulary)} lemmas from {embeddings.messages} messages -> "
          f"{artifact_path(args.guild)}")
    for word in args.words:
        print(word, embeddings.neighbors(word, 8))



# --- word images (Я7, ``DEBILGI_THOUGHT_IMAGE``) ------------------------------------------
# The places each noun takes in what people of the server said, and what they said things
# are, recounted in the same night as the vectors and kept beside them, per server.

_IMAGE_CACHE: dict[int, tuple[float, tuple[dict, dict] | None]] = {}


def images_path(guild_id: int) -> Path:
    return artifact_dir() / f"guild_{int(guild_id)}.images.json"


def build_images(texts: Iterable[str], answers: Iterable[tuple[str, str]] = ()) -> tuple:
    """(images, kinds) of a server from its people's messages, and from the yes of people to
    the agent's own guesses («Квас напиток?» — «Да»): ``answers`` are (word, kind) pairs, one
    per person and pair."""
    from debilgi.language.semantic_graph import read_thoughts, thought_kinds, word_images

    thoughts = []
    for text in texts:
        try:
            thoughts.extend(read_thoughts(text, perspective="other"))
        except Exception:  # a line the reader cannot take is a line not read
            continue
    kinds = thought_kinds(thoughts)
    for word, kind in answers:
        kinds.setdefault(word, Counter())[kind] += 1
    return word_images(thoughts), kinds


def _save_images(path: Path, images: dict, kinds: dict) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"images": {w: [[*place, n] for place, n in image.items()]
                       for w, image in images.items()},
            "kinds": {w: dict(said) for w, said in kinds.items()}}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _load_images(path: Path) -> tuple[dict, dict]:
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    images = {w: Counter({tuple(entry[:-1]): entry[-1] for entry in places})
              for w, places in data["images"].items()}
    kinds = {w: Counter(said) for w, said in data["kinds"].items()}
    return images, kinds


async def guess_answers(database, guild_id: int) -> list[tuple[str, str]]:
    """The agent's guesses about a word («Квас напиток?») that the person it asked answered
    with a yes, in that person's next turn in the channel within ten minutes: (word, kind),
    one per person and pair."""
    import json
    from datetime import timedelta

    from debilgi.language.request_focus import polarity_of

    rows = await database.fetchall(
        "SELECT user_id,channel_id,sent_at,plan_json FROM language_meaning_intentions "
        "WHERE guild_id=? AND operation='curiosity' AND response_message_id IS NOT NULL",
        (guild_id,))
    found: set = set()
    for row in rows:
        claim = (json.loads(row["plan_json"]).get("claim") or {})
        if "clarify:guess" not in (claim.get("evidence") or ()):
            continue
        heads = {d.get("role"): ((d.get("argument") or {}).get("head") or {}).get("lemma")
                 for d in claim.get("dependencies") or ()}
        word, kind = heads.get("subject"), heads.get("predicate_complement")
        if not word or not kind:
            continue
        later = await database.fetchone(
            "SELECT content FROM language_discourse_turns WHERE guild_id=? AND channel_id=? "
            "AND actor_id=? AND observed_at>? AND observed_at<? ORDER BY observed_at LIMIT 1",
            (guild_id, row["channel_id"], row["user_id"], row["sent_at"],
             (datetime.fromisoformat(row["sent_at"]) + timedelta(minutes=10)).isoformat()))
        first = re.findall(r"\w+", (later["content"] or "").casefold()) if later else []
        # «Да нет, кит не рыба» opens with «да» and says no: a yes counts only when nothing else
        # in the reply says no
        if first and polarity_of(first[0]) is True and not any(
                w == "не" or polarity_of(w) is False for w in first[1:]):
            found.add((row["user_id"], word, kind))
    return [(word, kind) for _, word, kind in sorted(found)]


async def rebuild_images(database, guild_id: int) -> tuple[dict, dict]:
    """Recount and store the server's word images; the reading runs off the event loop."""
    import asyncio

    texts = await human_texts(database, guild_id)
    answers = await guess_answers(database, guild_id)
    images, kinds = await asyncio.to_thread(build_images, texts, answers)
    await asyncio.to_thread(_save_images, images_path(guild_id), images, kinds)
    return images, kinds


def stale_images(guild_id: int, *, older_than_hours: float = 20.0) -> bool:
    try:
        age = datetime.now(UTC).timestamp() - images_path(guild_id).stat().st_mtime
    except OSError:
        return True
    return age >= older_than_hours * 3600 or math.isnan(age)


def images_for_guild(guild_id: int | None) -> tuple[dict, dict] | None:
    """The server's (images, kinds) when ``DEBILGI_THOUGHT_IMAGE`` is on and they were counted;
    re-read when the file changes."""
    from debilgi.config import thought_image_enabled

    if guild_id is None or not thought_image_enabled():
        return None
    path = images_path(guild_id)
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return None
    with _LOCK:
        cached = _IMAGE_CACHE.get(int(guild_id))
        if cached is not None and cached[0] == stamp:
            return cached[1]
        try:
            loaded = _load_images(path)
        except (OSError, ValueError, KeyError):
            loaded = None
        _IMAGE_CACHE[int(guild_id)] = (stamp, loaded)
        return loaded


if __name__ == "__main__":
    main()
