"""Offline induction from external pairs. No lexicon, parser or feedback from generation.

Each snapshot serves one observed language cluster. A recipe is a partial bijection
between two suffix cylinders. A suffix is an index, never a lemma identifier.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise
from math import log1p
from os.path import commonprefix
from time import monotonic
from typing import TYPE_CHECKING
from unicodedata import category

if TYPE_CHECKING:
    from debilgi.language.marks import LanguageMarks

Tags = tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Observation:
    source: str
    stem: str
    form: str
    features: Tags
    origin: str
    status: str = "observed"
    role: str = ""
    previous: Tags = ()


@dataclass(frozen=True, slots=True)
class Block:
    """Change the boundary, preserve a bridge and attach the ending."""

    remove: str
    insert: str
    bridge: str
    ending: str

    @classmethod
    def learn(cls, stem: str, form: str) -> Block | None:
        n = len(commonprefix((stem, form)))
        if not n:
            return None
        a, b = stem[n:], form[n:]
        # Prefer a preserved span (including a final consonant after a deletion).
        for i in range(len(a)):
            j = b.find(a[i:])
            if j >= 0:
                return cls(a[:i], b[:j], a[i:], b[j + len(a) - i :])
        k = min(len(a), len(b))
        return cls(a, b[:k], "", b[k:])

    @property
    def left(self):
        return self.remove + self.bridge

    @property
    def right(self):
        return self.insert + self.bridge + self.ending

    def apply(self, word: str, reverse: bool) -> str | None:
        a, b = (self.right, self.left) if reverse else (self.left, self.right)
        if len(word) > len(a) and word.endswith(a):
            return word.removesuffix(a) + b
        return None


@dataclass(frozen=True, slots=True)
class Candidate:
    stem: str
    form: str
    features: Tags
    blocks: tuple[Block, ...]
    provenance: tuple[str, ...]
    epoch: int
    score: float
    status: str
    guard: str | None = None
    cluster: str = ""

    @property
    def cost(self):
        return len(self.blocks) or 1


@dataclass(frozen=True, slots=True)
class Result:
    alternatives: tuple[Candidate, ...]
    complete: bool
    reason: str = ""

    def choice(self, field="stem"):
        if not self.complete or not self.alternatives or self.reason:
            return None
        first = self.alternatives[0]
        if any(
            c.score == first.score and getattr(c, field) != getattr(first, field)
            for c in self.alternatives
        ):
            return None
        return getattr(first, field)


@dataclass(slots=True)
class Budget:
    fuel: int = 4096
    deadline: float | None = None

    def spend(self):
        self.fuel -= 1
        return self.fuel >= 0 and (self.deadline is None or monotonic() < self.deadline)


def _tails(word):
    for n in range(min(3, len(word)), -1, -1):
        yield word[len(word) - n :]


def contrasting_symbols(stems):
    """Sukhotin-style greedy cut on adjacent characters, without an alphabet.
    The last member of this class can condition a boundary edit at a distance.
    """
    edges = defaultdict(Counter)
    for word in stems:
        for a, b in pairwise(word):
            if a != b:
                edges[a][b] += 1
                edges[b][a] += 1
    gains = {a: counts.total() for a, counts in edges.items()}
    group = set()
    while gains:
        a = max(gains, key=lambda x: (gains[x], x))
        if gains.pop(a) <= 0:
            break
        group.add(a)
        for b, count in edges[a].items():
            if b in gains:
                gains[b] -= 2 * count
    return frozenset(group)


def shape(word):
    return tuple(dict.fromkeys(map(category, word)))


class MorphTool:
    def __init__(self, cluster=""):
        self.cluster = cluster
        self.epoch = 0
        self.sources = {}
        self.paths = defaultdict(dict)
        self.quarantine = set()
        self.retired = {}
        self._index()

    def observe_path(self, rows):
        """A corpus supplies consecutive observed stages, never an imagined intermediate."""
        rows = tuple(rows)
        if len(rows) < 2 or any(a.form != b.stem for a, b in pairwise(rows)):
            raise ValueError("disconnected path")
        self.observe(rows)
        path = tuple(row.features for row in rows)
        if rows[0].stem not in self.paths[path]:
            self.paths[path][rows[0].stem] = tuple(row.source for row in rows)
            self.epoch += 1

    def load(self, path):
        """Trusted operator-supplied JSONL. No automatic import of dialogue or output."""
        import json

        with open(path, encoding="utf-8") as file:
            rows = []
            for line in file:
                fields = json.loads(line)
                for name in ("features", "previous"):
                    fields[name] = tuple(sorted(fields.get(name, {}).items()))
                rows.append(Observation(**fields))
        self.observe(rows)

    def observe(self, rows):
        """Batch at an epoch boundary. A correction invalidates the old productive map."""
        pending = self.sources.copy()
        revoked = set()
        retired = self.retired.copy()
        for row in rows:
            if (
                row.origin not in {"corpus", "correction", "marks"}
                or row.status != "observed"
                or not row.source
                or not row.stem
                or not row.form
                or not row.features
            ):
                raise ValueError("an independent affirmative observation is required")
            if row.source in retired:
                raise ValueError("retired source")
            if row.source in pending:
                if pending[row.source] != row:
                    raise ValueError("source id reused")
                continue
            if row.origin == "correction":
                for old in tuple(pending.values()):
                    if (old.stem, old.features) == (
                        row.stem,
                        row.features,
                    ) and old.form != row.form:
                        revoked.add((old.features, Block.learn(old.stem, old.form)))
                        retired[old.source] = pending.pop(old.source)
                # Also revoke a prediction contradicted on a previously unseen stem.
                for block in self.by_tags.get(row.features, ()):
                    if (
                        block.apply(row.stem, False) not in (None, row.form)
                        and self.guard(row.stem, row.features, block) is not None
                    ):
                        revoked.add((row.features, block))
            pending[row.source] = row
        if pending != self.sources:
            self.sources = pending
            self.retired = retired
            self.quarantine = self.quarantine | revoked
            self.epoch += 1
            self._index()

    def _index(self):
        self.symbols = contrasting_symbols({r.stem for r in self.sources.values()})
        self.shapes = defaultdict(Counter)
        self.harmony = defaultdict(Counter)
        self.forms, self.stems = defaultdict(list), defaultdict(list)
        self.roles, self.pairs = Counter(), Counter()
        self.by_tags, self.by_end = defaultdict(list), defaultdict(list)
        self.fibers = defaultdict(Counter)
        self.support = defaultdict(list)
        self.near = Counter()
        self.surface = defaultdict(Counter)
        distinct = set()
        seen = set()
        for row in self.sources.values():
            s, f, tags = row.stem, row.form, row.features
            self.forms[f].append(row)
            self.stems[s, tags].append(row)
            if row.role:
                self.roles[row.role, tags] += 1
            if row.previous:
                self.pairs[row.previous, tags] += 1
            if (s, f, tags) in seen:
                continue
            seen.add((s, f, tags))
            block = Block.learn(s, f)
            if (s, f) not in distinct:
                distinct.add((s, f))
                self.shapes[shape(f)][block] += 1
                for n in range(1, min(6, len(f)) + 1):
                    self.surface[f[-n:]][block] += 1
            symbol = self._last(s)
            if symbol:
                self.harmony[tags, symbol][block] += 1
            for tail in _tails(s):
                self.fibers[tags, tail][block] += 1
            if block is None or (tags, block) in self.quarantine:
                continue
            self.support[tags, block].append(row.source)
            self.near[tags, block, s[:2]] += 1
        for (tags, block), ids in self.support.items():
            if len(ids) >= 2:
                self.by_tags[tags].append(block)
                self.by_end[block.right].append((tags, block))
        self.support = {k: tuple(v) for k, v in self.support.items()}
        self.longest = max(map(len, self.by_end), default=0)

    def _last(self, stem):
        return next((c for c in reversed(stem) if c in self.symbols), None)

    def guard(self, stem, tags, block):
        # Only pure fibers can license a rule. Two incompatible pure
        # projections are evidence of ambiguity rather than a tie to break.
        if (tags, block) in self.quarantine:
            return None
        last = self._last(stem)
        harmonic = self.harmony.get((tags, last))
        distant = harmonic and len(harmonic) == 1 and harmonic.total() >= 3
        if distant and not harmonic[block]:
            return None
        for tail in _tails(stem):
            evidence = self.fibers.get((tags, tail))
            if evidence and len(evidence) == 1 and evidence.total() >= 2:
                return tail if evidence[block] else None
        if distant:
            return last
        return None

    def current(self, candidate):
        return (
            candidate.cluster == self.cluster
            and candidate.epoch == self.epoch
            and all(source in self.sources for source in candidate.provenance)
        )

    def read_chain(self, candidate, *, budget=None):
        """Replay an acquired chain backwards, checking ownership and freshness."""
        budget = budget or Budget()
        if not budget.spend() or not self.current(candidate):
            return None
        word = candidate.form
        for edit in reversed(candidate.blocks):
            if not budget.spend():
                return None
            word = edit.apply(word, True)
            if word is None:
                return None
        if not candidate.blocks:
            return (
                candidate.stem
                if any(
                    r.form == candidate.form
                    and r.stem == candidate.stem
                    and r.features == candidate.features
                    for r in self.forms.get(word, ())
                )
                else None
            )
        return word if word == candidate.stem else None

    def forward(self, form, *, budget=None, compound=False):
        budget = budget or Budget()
        if not compound:
            return self._search(form, None, budget)
        # Enumerate witnessed paths, not arbitrary products of suffixes. Running out
        # of fuel leaves no singleton, even when one path already succeeded.
        found = []
        for path, witnesses in self.paths.items():
            valid = []
            for ids in witnesses.values():
                if not budget.spend():
                    return Result((), False, "budget")
                if all(i in self.sources for i in ids):
                    valid.extend(ids)
            if len(valid) < 2 * len(path):
                continue
            frontier = {form}
            for tags in reversed(path):
                next_frontier = set()
                for word in frontier:
                    for block in self.by_tags.get(tags, ()):
                        if not budget.spend():
                            return Result((), False, "budget")
                        stem = block.apply(word, True)
                        if stem and self.guard(stem, tags, block) is not None:
                            next_frontier.add(stem)
                frontier = next_frontier
                if not frontier:
                    break
            for stem in sorted(frontier):
                check = self.compose(stem, path, budget=budget)
                if check.reason == "budget":
                    return check
                if check.choice("form") == form:
                    c = check.alternatives[0]
                    found.append(
                        replace(c, provenance=tuple(dict.fromkeys((*valid, *c.provenance))))
                    )
        return Result(tuple(found), True, "" if found else "insufficient")

    def inverse(self, stem, features, *, budget=None):
        return self._search(stem, features, budget or Budget())

    def _search(self, word, tags, budget):
        reverse = tags is None
        if not budget.spend() or len(word) > budget.fuel:
            return Result((), False, "budget")
        budget.fuel -= len(word)
        exact = self.forms.get(word) if reverse else self.stems.get((word, tags))
        if exact:
            groups = defaultdict(list)
            for row in exact:
                if not budget.spend():
                    return Result((), False, "budget")
                groups[row.stem, row.form, row.features].append(row.source)
            readings = []
            for (s, f, t), ids in groups.items():
                block = Block.learn(s, f)
                blocks = (block,) if block and self.guard(s, t, block) is not None else ()
                readings.append(
                    Candidate(
                        s,
                        f,
                        t,
                        blocks,
                        tuple(ids),
                        self.epoch,
                        0.0,
                        "observed",
                        cluster=self.cluster,
                    )
                )
            return Result(tuple(readings), True)

        def matching():
            if reverse:
                for i in range(max(1, len(word) - self.longest), len(word) + 1):
                    yield from self.by_end.get(word[i:], ())
            else:
                for edit in self.by_tags.get(tags, ()):
                    yield tags, edit

        readings = []
        neighborhood = Counter()
        if reverse:
            for n in range(min(6, len(word)), 0, -1):
                evidence = self.surface.get(word[-n:])
                if evidence and evidence.total() >= 3:
                    neighborhood = evidence
                    break
            if not neighborhood:
                neighborhood = self.shapes.get(shape(word), Counter())
        rejected = []
        for t, block in matching():
            if not budget.spend():
                return Result((), False, "budget")
            other = block.apply(word, reverse)
            if not other:
                continue
            s, f = (other, word) if reverse else (word, other)
            pure = len(neighborhood) == 1 and neighborhood[block] >= 3
            tail = self.guard(s, t, block) if not reverse or pure else None
            ids = self.support[t, block]
            # Pool identical boundary edits over tags before ranking individual tags.
            score = log1p(len(ids)) + log1p(self.near[t, block, s[:2]])
            if reverse:
                score += 8 * log1p(neighborhood[block]) + 2 * len(block.right)
            if tail is not None:
                score += 1 + len(tail)
            pool = rejected if not reverse and tail is None else readings
            pool.append(
                Candidate(
                    s, f, t, (block,), ids, self.epoch, score, "hypothesis", tail, self.cluster
                )
            )
        readings.sort(key=lambda c: -c.score)
        if not readings:
            if rejected:
                return Result(tuple(sorted(rejected, key=lambda c: -c.score)), True, "conflict")
            unsupported = tags in self.by_tags or (
                tags is not None and None in self.fibers.get((tags, ""), {})
            )
            return Result((), True, "unsupported" if unsupported else "insufficient")
        first = readings[0]
        if not reverse and len({c.form for c in readings}) > 1:
            return Result(tuple(readings), True, "ambiguous")
        if first.guard is None:
            return Result(tuple(readings), True, "conflict")
        return Result(tuple(readings), True)

    def compose(self, stem, path, *, budget=None):
        """Apply acquired links in order. Refuse to expand unresolved branch points."""
        budget = budget or Budget()
        word, blocks, sources, features = stem, [], [], []
        for tags in path:
            result = self.inverse(word, tags, budget=budget)
            next_word = result.choice("form")
            if next_word is None:
                return Result((), False, result.reason or "ambiguous")
            step = result.alternatives[0]
            if not step.blocks:
                return Result((), False, "literal")
            features.extend(tags)
            blocks.extend(step.blocks)
            sources.extend(step.provenance)
            word = next_word
        if not blocks:
            return Result((), False, "empty")
        return Result(
            (
                Candidate(
                    stem,
                    word,
                    tuple(features),
                    tuple(blocks),
                    tuple(sources),
                    self.epoch,
                    0.0,
                    "hypothesis",
                    cluster=self.cluster,
                ),
            ),
            True,
        )

    def joint(self, words, *, roles=None, budget=None, k=5):
        """Exact max-marginals on the retained chain, including ties (two passes)."""
        budget = budget or Budget(50000)
        roles = roles if roles is not None else [("", 0.0)] * len(words)
        if len(roles) != len(words) or k <= 0:
            raise ValueError("invalid lattice")
        if len(words) > budget.fuel:
            return [Result((), False, "budget")] * len(words)
        local = [self.forward(w, budget=budget) for w in words]
        failed = Result((), False, "budget")
        if not all(r.complete for r in local):
            return [failed] * len(words)
        lattice = []
        for result, (role, confidence) in zip(local, roles, strict=True):
            items = result.alternatives
            if confidence:
                items = sorted(
                    (
                        replace(c, score=c.score + confidence * log1p(self.roles[role, c.features]))
                        for c in items
                    ),
                    key=lambda c: -c.score,
                )
            # A cutoff must never silently turn a tie into a singleton.
            if len(items) > k and items[k - 1].score == items[k].score:
                items = tuple(c for c in items[:k] if c.score > items[k].score)
            lattice.append(items[:k] or [None])

        def messages(indices, backwards):
            out = {}
            prev = []
            for i in indices:
                col = []
                for c in lattice[i]:
                    best = 0.0
                    for other, score in prev:
                        if not budget.spend():
                            return None
                        if other and c:
                            pair = (
                                (c.features, other.features)
                                if backwards
                                else (other.features, c.features)
                            )
                            best = max(best, score + log1p(self.pairs[pair]))
                    col.append((c, best + (c.score if c else 0.0)))
                out[i] = col
                prev = col
            return out

        left = messages(range(len(words)), False)
        right = messages(reversed(range(len(words))), True)
        if left is None or right is None:
            return [failed] * len(words)
        results = []
        for i, r in enumerate(local):
            ranked = [
                replace(c, score=round(a + b - c.score, 10))
                for (c, a), (_, b) in zip(left[i], right[i], strict=True)
                if c
            ]
            ranked.sort(key=lambda c: -c.score)
            reason = "cutoff" if r.alternatives and not ranked else r.reason
            if ranked and ranked[0].status != "observed":
                reason = "conflict" if ranked[0].guard is None else ""
            results.append(Result(tuple(ranked), True, reason))
        return results


class AdaptiveBackend:
    """Read-only projection. No generated form is promoted to dictionary knowledge."""

    def __init__(self, tool: MorphTool, marks: LanguageMarks | None = None):
        self.tool = tool
        self.marks = marks

    @staticmethod
    def _reading(c):
        from debilgi.language.morphology import MorphologicalReading

        tags = dict(c.features)
        return MorphologicalReading(
            c.form,
            c.stem,
            tags.get("part_of_speech"),
            *(
                tags.get(key)
                for key in (
                    "case",
                    "number",
                    "gender",
                    "tense",
                    "person",
                    "animacy",
                    "aspect",
                    "mood",
                    "voice",
                    "transitivity",
                )
            ),
            score=1.0 if c.status == "observed" else 0.5,
            grammemes=frozenset(f"{k}={v}" for k, v in c.features),
            is_known=c.status == "observed",
        )

    def parse_word(self, word):
        result = self.tool.forward(word)
        return () if result.reason else tuple(map(self._reading, result.alternatives))

    guessed = parse_word

    def knows(self, word):
        return word in self.tool.forms

    def _best(self, result):
        if not result.choice():
            return None
        first = result.alternatives[0]
        if any(
            c.score == first.score and c.features != first.features for c in result.alternatives
        ):
            return None
        return self._reading(first)

    def best(self, word):
        return self._best(self.tool.forward(word))

    def reading_in_context(self, word, context):
        if not context:
            return self.best(word)
        if self.marks is not None:
            records = self.marks.roles(context)
            words = [w for w, _, _ in records]
            roles = [(r, confidence) for _, r, confidence in records]
        else:
            from debilgi.language.marks import words as tokenize

            words = tokenize(context)
            roles = None
        if word not in words:
            return self.best(word)
        results = self.tool.joint(words, roles=roles)
        matches = [self._best(r) for w, r in zip(words, results, strict=True) if w == word]
        return matches[0] if all(r == matches[0] for r in matches) else None

    def inflect(self, word, **features):
        tags = tuple(sorted(features.items()))
        form = self.tool.inverse(word, tags).choice("form")
        if form:
            back = self.tool.forward(form)
            if back.choice() == word and back.choice("features") == tags:
                return form
        return None
