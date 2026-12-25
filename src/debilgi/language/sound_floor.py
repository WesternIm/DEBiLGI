"""Experimental, writing-preserving floor and unsupervised form induction.

No semantic labels enter observe(). The language-specific information is a supplied
grapheme/segment table, not a morphological dictionary. All readings are hypotheses.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from importlib.resources import files
from itertools import combinations, product

from debilgi.language.discernment import _minimal
from debilgi.language.same_marks import ending_slices, shared_prefix, visible_words

Vector = tuple[int, ...]


@dataclass(frozen=True)
class Writing:
    level0: str
    level1: tuple[Vector | None, ...]


class SoundFloor:
    """Distinct written identity and a graded, multidimensional optional projection."""

    def __init__(self, axes, letters, vectors, *, mode="real", seed=0):
        if mode not in ("real", "shuffle", "letters"):
            raise ValueError("unknown control")
        self.axes = tuple(axes)
        if not self.axes or len(set(self.axes)) != len(self.axes):
            raise ValueError("invalid feature axes")
        self.mapping = {
            ch: tuple(vectors[seg])
            for ch, seg in sorted(letters.items())
            if seg in vectors and len(ch) == 1
        }
        if any(len(v) != len(self.axes) or set(v) - {-1, 0, 1} for v in self.mapping.values()):
            raise ValueError("invalid feature vector")
        if mode == "shuffle":
            shuffled = list(self.mapping.values())
            random.Random(seed).shuffle(shuffled)
            self.mapping = dict(zip(self.mapping, shuffled, strict=True))
        self.mode = mode
        coarse = [
            i for i, a in enumerate(self.axes) if a in {"syl", "cons", "syllabic", "consonantal"}
        ]
        self._active = set(coarse[:2] or [0])
        self.contrasts: list[dict] = []
        self.meaning_evidence: dict[str, dict[str, str]] = {}
        self.reverse = defaultdict(list)
        self.observed_spellings: set[str] = set()
        for ch, v in self.mapping.items():
            self.reverse[v].append(ch)

    @classmethod
    def load(cls, language, *, mode="real", seed=0):
        if not language.isascii() or not language.isalpha() or len(language) > 8:
            raise ValueError("invalid language table name")
        folder = files("debilgi.language").joinpath("sound_data")
        data = json.loads(folder.joinpath("features.json").read_text(encoding="utf8"))
        chart = json.loads(folder.joinpath(language + ".json").read_text(encoding="utf8"))
        return cls(data["axes"], chart["letters"], data["segments"], mode=mode, seed=seed)

    @property
    def active_axes(self):
        return tuple(self.axes[i] for i in sorted(self._active))

    def vector(self, char):
        return self.mapping.get(char.lower()) if self.mode != "letters" else None

    def encode(self, text):
        """No normalization, case folding, punctuation removal or reverse transcription at L0."""
        return Writing(text, tuple(self.vector(ch) for ch in text))

    def distinguish(self, a, b, *, evidence="independent contrast"):
        """Refine the projection only on explicitly supplied contrast evidence.
        Orthographic identity is always exact, even when projections coincide.
        """
        if len(a) != len(b) or not evidence:
            return False
        left, right = self.encode(a), self.encode(b)
        if (
            any(x != y for x, y in zip(left.level1, right.level1, strict=True))
            and self.mode != "letters"
        ):
            available = {
                i
                for u, v in zip(left.level1, right.level1, strict=True)
                if u is not None and v is not None
                for i, (x, y) in enumerate(zip(u, v, strict=True))
                if x != y
            }
            if available and not available & self._active:
                i = min(available)
                self._active.add(i)
                if len(self.contrasts) < 256:
                    self.contrasts.append(dict(forms=(a, b), axis=self.axes[i], evidence=evidence))
                return True
        return False

    def observe_meaning(self, spelling, concept_id, *, source):
        """Independent image identity, not a guessed L1 equality or a lexical label.

        A small set of independently grounded samples can reveal collapsed distinctions.
        Raw-text morphology does not call this with inferred or UD meanings.
        """
        if not all(
            isinstance(s, str) and 0 < len(s) <= 128 for s in (spelling, concept_id, source)
        ):
            raise ValueError("bounded independent observations required")
        if spelling not in self.meaning_evidence and len(self.meaning_evidence) >= 256:
            raise ValueError("contrast observation budget reached")
        self.meaning_evidence.setdefault(spelling, {})[concept_id] = source
        if len(self.meaning_evidence[spelling]) > 1:
            return False  # homonymy is not a phonological contrast
        refined = False
        for other, known in self.meaning_evidence.items():
            if other == spelling or len(known) != 1 or concept_id in known:
                continue
            a, b = self.encode(spelling), self.encode(other)
            if len(a.level1) != len(b.level1) or any(v is None for v in a.level1 + b.level1):
                continue
            if all(
                all(x[i] == y[i] for i in self._active)
                for x, y in zip(a.level1, b.level1, strict=True)
            ):
                refined |= self.distinguish(
                    spelling, other, evidence=f"{source} / {next(iter(known.values()))}"
                )
        return refined

    def subcost(self, a, b, *, broad=False):
        if a == b:
            return 0.0
        u, v = self.vector(a), self.vector(b)
        if u is None or v is None:
            return 1.0
        used = range(len(self.axes)) if broad else self._active
        # L0 always contributes. Equality of two L1 vectors is not identity.
        return 0.35 + 0.65 * sum(abs(u[i] - v[i]) / 2 for i in used) / max(1, len(used))

    def distance(self, a, b, *, broad=False):
        """Weighted Levenshtein; unknown sound => ordinary edit cost."""
        if max(len(a), len(b)) > 128:
            raise ValueError("distance exceeds experimental envelope")
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            nxt = [i]
            for j, y in enumerate(b, 1):
                nxt.append(
                    min(nxt[-1] + 1, row[j] + 1, row[j - 1] + self.subcost(x, y, broad=broad))
                )
            row = nxt
        return row[-1]


def example_distance(floor, a, b):
    return floor.distance(a, b)


@dataclass(frozen=True)
class Reading:
    root: str | None = None
    lemma: str | None = None
    roles: tuple[str, ...] = ()
    tail: str | None = None
    checks: int = 0
    source: str = "unknown"


@dataclass(frozen=True)
class Shift:
    # Vector-axis assignments, or the literal edit control; not a tail-answer table.
    changes: tuple[tuple[int, int, int], ...] = ()
    gate: tuple[tuple[int, int], ...] = ()
    literal: tuple[str, str] | None = None
    discovery: tuple = ()
    verified: tuple = ()
    exceptions: tuple = ()

    @property
    def identity(self):
        return hashlib.sha256(repr((self.changes, self.gate, self.literal)).encode()).hexdigest()[
            :16
        ]

    def apply_all(self, tail, floor):
        if self.literal:
            old, new = self.literal
            value = tail.replace(old, new)
            return (value,) if value != tail else ()
        choices_by_letter = []
        for letter in tail:
            row = floor.vector(letter)
            if row is None:
                return ()
            if all(row[i] == v for i, v in self.gate) and all(
                row[i] == x for i, x, _ in self.changes
            ):
                vector = list(row)
                for i, _, y in self.changes:
                    vector[i] = y
                choices = floor.reverse.get(tuple(vector), ())
                # Spelling is observed separately from sound. Preserve ambiguity;
                # prefer spellings actually seen in the acquired tail vocabulary.
                heard = tuple(c for c in choices if c in floor.observed_spellings)
                if not choices:
                    return ()
                choices_by_letter.append(heard or choices)
            else:
                choices_by_letter.append((letter,))
        if math.prod(map(len, choices_by_letter)) > 64:
            return ()
        return tuple(sorted({"".join(cs) for cs in product(*choices_by_letter)} - {tail}))

    def apply(self, tail, floor):
        results = self.apply_all(tail, floor)
        return results[0] if len(results) == 1 else None


@dataclass(frozen=True)
class Relation:
    first: str
    second: str
    roots: tuple[str, ...]
    context: tuple[str, str]
    first_roots: tuple[str, ...]
    second_roots: tuple[str, ...]


def word_key(word):
    return unicodedata.normalize("NFC", word).casefold()


class Morphology:
    """Bounded discovery from unlabelled lines and shared visible word marks."""

    MAX_TYPES = 6000
    MAX_WORD = 48
    MAX_TAIL = 8
    MAX_CONTEXTS = 12
    MAX_RELATIONS = 4096
    MAX_FORMULAS = 128

    def __init__(self, floor):
        self.floor = floor
        self.seen = Counter()
        self.contexts = defaultdict(Counter)
        self.families: dict[str, set[str]] = {}
        self.tails: dict[str, set[str]] = {}
        self.role_by_tail: dict[str, tuple[str, ...]] = {}
        self.by_word: dict[str, tuple[str, str]] = {}
        self.lemmas: dict[str, str] = {}
        self.formulas: tuple[Shift, ...] = ()
        self.withdrawn: list[dict] = []
        self.relations: tuple[Relation, ...] = ()
        self._dirty = False
        self.last_checks = 0
        self.fit_checks = 0
        self._index: dict[str, tuple[Shift, ...]] = {}
        self.reviews: dict[str, list[dict]] = defaultdict(list)

    def observe(self, line):
        if not isinstance(line, str) or len(line) > 4096:
            raise ValueError("expected a bounded plain line")
        tokens = [word_key(w) for w in visible_words(line) if w and w[0].isalpha()]
        for i, w in enumerate(tokens):
            if len(w) > self.MAX_WORD or w not in self.seen and len(self.seen) >= self.MAX_TYPES:
                continue
            self.seen[w] += 1
            c = (tokens[i - 1] if i else "|", tokens[i + 1] if i + 1 < len(tokens) else "|")
            if c in self.contexts[w] or len(self.contexts[w]) < self.MAX_CONTEXTS:
                self.contexts[w][c] += 1
        self._dirty = True

    def _families(self):
        # Generalize the established marks._Forms idea of beginnings with repeated endings.
        # Implement an indexed count of *independent* prefix families, not pairwise
        # comparison of all vocabulary. Prefixes and suffixes are not provided as data.
        alphabet = sorted(self.seen)
        possible = defaultdict(set)
        for w in alphabet:
            for tail in ending_slices(w, self.MAX_TAIL):
                possible[w[: -len(tail)]].add(w)
            possible[w].add(w)
        competing = {r: ws for r, ws in possible.items() if len(ws) >= 2}
        support = defaultdict(set)
        for r, ws in competing.items():
            # Reject a prefix that can be extended without losing a rival form.
            if shared_prefix(min(ws), max(ws)) != len(r):
                continue
            for w in ws:
                support[w[len(r) :]].add(r)
        survivors = {}
        for r, ws in competing.items():
            if shared_prefix(min(ws), max(ws)) != len(r):
                continue
            good = {w for w in ws if w == r or len(support[w[len(r) :]]) >= 2}
            if len(good) >= 2:
                survivors[r] = good
        chosen = {}
        # Local minimum-description proxy: independent productivity, span,
        # paradigm alternatives; an observed bare form is supporting evidence.
        for r, ws in survivors.items():
            for w in ws:
                tail = w[len(r) :]
                score = (
                    int(r in ws),
                    min(len(ws), 5),
                    min(len(support[tail]), 20),
                    len(r),
                )
                if w not in chosen or score > chosen[w][0]:
                    chosen[w] = (score, r, tail)
        self.by_word = {w: (r, t) for w, (_, r, t) in chosen.items()}
        families = defaultdict(set)
        for w, (r, _) in self.by_word.items():
            families[r].add(w)
        # Remove singleton remnants of overlapping proposals.
        self.families = {r: ws for r, ws in families.items() if len(ws) >= 2}
        self.by_word = {w: rt for w, rt in self.by_word.items() if rt[0] in self.families}
        # The longest common prefix need not be a root. A common extra
        # letter repeated in many otherwise independent families can move
        # to a repeated tail if doing so shortens the whole description.
        for _ in range(2):
            patterns = defaultdict(list)
            for r, ws in self.families.items():
                if len(r) <= 2 or r in ws:
                    continue
                sig = tuple(sorted(w[len(r) :] for w in ws))
                patterns[(r[-1], sig)].append(r)
            for (_, signature), roots in sorted(patterns.items()):
                if len(roots) < max(4, len(signature) + 2):
                    continue
                if any(r[:-1] in self.families for r in roots):
                    continue
                for r in roots:
                    ws = self.families.pop(r)
                    self.families[r[:-1]] = ws
                    for w in ws:
                        self.by_word[w] = (r[:-1], w[len(r) - 1 :])
        tails = defaultdict(set)
        for r, t in self.by_word.values():
            tails[t].add(r)
        self.tails = dict(tails)
        self.floor.observed_spellings = set("".join(tails))
        self.lemmas = {
            r: min(ws, key=lambda w: (len(w), -self.seen[w], w)) for r, ws in self.families.items()
        }

    def _relations(self):
        # Instead of teaching names for grammar categories, use the same visible
        # neighbour marks as marks.py. Two tails observed in the same frame on
        # different stems are candidates for same role, not established facts.
        context_tails = defaultdict(lambda: defaultdict(set))
        for w, (r, t) in self.by_word.items():
            if t:
                for context in self.contexts[w]:
                    context_tails[context][t].add(r)
        roles = defaultdict(set)
        pairs = {}
        for context, tails in sorted(context_tails.items()):
            # The two-sided local frame is evidence; empty boundary alone is not.
            if context == ("|", "|"):
                continue
            ident = hashlib.sha256(repr(context).encode()).hexdigest()[:12]
            listed = sorted(tails, key=lambda t: (-len(tails[t]), t))[:40]
            for t in listed:
                if len(tails[t]) >= 2:
                    roles[t].add(ident)
            for a, b in combinations(listed, 2):
                if len(pairs) >= self.MAX_RELATIONS or len(a) != len(b):
                    continue
                left, right = tails[a], tails[b]
                # Same roots in same frame with both suffixes are ambiguous evidence.
                if len(left) < 2 or len(right) < 2 or left & right:
                    continue
                if (a, b) in pairs and len(pairs[a, b].roots) >= len(left | right):
                    continue
                pairs[a, b] = Relation(
                    a,
                    b,
                    tuple(sorted(left | right)),
                    context,
                    tuple(sorted(left)),
                    tuple(sorted(right)),
                )
        self.role_by_tail = {t: tuple(sorted(ids)) for t, ids in roles.items()}
        self.relations = tuple(sorted(pairs.values(), key=lambda p: (p.first, p.second)))

    def _difference(self, a, b):
        if self.floor.mode == "letters":
            changes = {(x, y) for x, y in zip(a, b, strict=True) if x != y}
            return ("literal", next(iter(changes))) if len(changes) == 1 else None
        changes = set()
        for x, y in zip(a, b, strict=True):
            u, v = self.floor.vector(x), self.floor.vector(y)
            if u is None or v is None:
                return None
            if x != y:
                d = tuple((i, p, q) for i, (p, q) in enumerate(zip(u, v, strict=True)) if p != q)
                if not d:
                    return None
                changes.add(d)
        return ("vector", next(iter(changes))) if len(changes) == 1 else None

    def _proposal(self, sig, row):
        kind, change = sig
        if kind == "literal":
            return [Shift(literal=change)]
        # Candidate gates use existing discernibility machinery, not vowel-harmony rules.
        changed = [
            self.floor.vector(x) for x, y in zip(row.first, row.second, strict=True) if x != y
        ]
        unchanged = [
            self.floor.vector(x) for x, y in zip(row.first, row.second, strict=True) if x == y
        ]
        constants = {i: v for i, v in enumerate(changed[0]) if all(c[i] == v for c in changed)}
        conditions = [
            frozenset(i for i, v in constants.items() if u[i] != v)
            for u in unchanged
            if all(u[i] == before for i, before, _ in change)
        ]
        if any(not c for c in conditions):
            return []
        gates = _minimal(set(conditions)) if conditions else [frozenset()]
        return [
            Shift(changes=change, gate=tuple(sorted((i, constants[i]) for i in gate)))
            for gate in (gates or ())[:24]
        ]

    def _induce(self):
        grouped = defaultdict(list)
        checks = 0
        for relation in self.relations:
            for row in (
                relation,
                Relation(
                    relation.second,
                    relation.first,
                    relation.roots,
                    relation.context,
                    relation.second_roots,
                    relation.first_roots,
                ),
            ):
                sig = self._difference(row.first, row.second)
                checks += 1
                if sig is not None:
                    grouped[sig].append(row)
        out = {}
        for sig, rows in sorted(grouped.items()):
            if len(rows) < 2:
                continue
            # First acquire on one relation; independently confirm on other tails
            # and entirely disjoint lexical families. Fitting is not validation.
            for original in rows[:8]:
                first, second = original.first_roots[:2], original.second_roots[:2]
                discovery = Relation(
                    original.first,
                    original.second,
                    tuple(sorted(first + second)),
                    original.context,
                    first,
                    second,
                )
                candidates = self._proposal(sig, discovery)
                for formula in candidates:
                    checks += 1
                    if discovery.second not in formula.apply_all(discovery.first, self.floor):
                        continue
                    verified = []
                    exceptions = []
                    used = set(discovery.roots)
                    for original_test in rows:
                        if {original_test.first, original_test.second} & {
                            discovery.first,
                            discovery.second,
                        }:
                            continue
                        first = tuple(r for r in original_test.first_roots if r not in used)[:2]
                        second = tuple(r for r in original_test.second_roots if r not in used)[:2]
                        if len(first) < 2 or len(second) < 2:
                            continue
                        row = Relation(
                            original_test.first,
                            original_test.second,
                            tuple(sorted(first + second)),
                            original_test.context,
                            first,
                            second,
                        )
                        checks += 1
                        if row.second in formula.apply_all(row.first, self.floor):
                            verified.append(asdict(row))
                            used.update(row.roots)
                        else:
                            exceptions.append(asdict(row))
                    if not verified or len(exceptions) >= len(verified):
                        continue
                    # Count only genuinely competing observations in the same learned
                    # frame. Unrelated roles are not negative examples.
                    frames = {discovery.context, *(tuple(r["context"]) for r in verified)}
                    for other in self.relations:
                        if (
                            other.context in frames
                            and other.first == discovery.first
                            and other.second != discovery.second
                            and self._difference(other.first, other.second) == sig
                        ):
                            exceptions.append(asdict(other))
                    formula = Shift(
                        formula.changes,
                        formula.gate,
                        formula.literal,
                        (asdict(discovery),),
                        tuple(verified),
                        tuple(exceptions),
                    )
                    external = self.reviews.get(formula.identity, ())
                    if external:
                        new_exceptions = [r for r in external if not r["confirmed"]]
                        formula = replace(
                            formula, exceptions=(*formula.exceptions, *new_exceptions)
                        )
                    if len(formula.exceptions) >= len(formula.verified):
                        continue
                    previous = out.get(formula.identity)
                    if previous is None or len(formula.verified) - len(formula.exceptions) > len(
                        previous.verified
                    ) - len(previous.exceptions):
                        out[formula.identity] = formula
        ordered = sorted(
            out.values(),
            key=lambda f: (-len(f.verified) + len(f.exceptions), len(f.gate), f.identity),
        )
        return tuple(ordered[: self.MAX_FORMULAS]), checks

    def fit(self):
        self._families()
        self._relations()
        old = self.formulas
        self.formulas, self.fit_checks = self._induce()
        active = {f.identity for f in self.formulas}
        for f in old:
            if f.identity not in active:
                self.withdrawn.append(
                    {
                        "id": f.identity,
                        "formula": asdict(f),
                        "reason": "support no longer confirms",
                        "reviews": self.reviews.get(f.identity, ()),
                    }
                )
        self.withdrawn[:] = self.withdrawn[-128:]
        # Structural index by applicable source letter, never exact input/output cache.
        self._index = {
            letter: tuple(
                f
                for f in self.formulas
                if f.literal
                and f.literal[0] == letter
                or not f.literal
                and all(v[i] == x for i, x, _ in f.changes)
                and all(v[i] == x for i, x in f.gate)
            )
            for letter, v in self.floor.mapping.items()
        }
        if self.floor.mode == "letters":
            for f in self.formulas:
                if f.literal:
                    self._index[f.literal[0]] = tuple(
                        q for q in self.formulas if q.literal and q.literal[0] == f.literal[0]
                    )
        self._dirty = False
        return self

    def check_experience(self, formula_id, before, observed_after, *, source, kind="observed"):
        """A separately observed counterexample tests a specific acquired expression.

        This is not called by the raw-text learner or the held-out evaluator. Guesses
        cannot reinforce themselves. Missing evidence for a different formula remains
        unknown rather than being counted as a refutation of everything.
        """
        if kind != "observed" or not isinstance(source, str) or not 0 < len(source) <= 256:
            raise ValueError("external observation required")
        if not (0 < len(before) <= self.MAX_TAIL and 0 < len(observed_after) <= self.MAX_TAIL):
            raise ValueError("bounded tail required")
        active = next((f for f in self.formulas if f.identity == formula_id), None)
        if active is None:
            raise ValueError("formula not currently acquired")
        prediction = active.apply_all(before, self.floor)
        if not prediction:
            return None  # outside its own domain
        confirmed = observed_after in prediction
        row = dict(before=before, after=observed_after, source=source, confirmed=confirmed)
        history = self.reviews[formula_id]
        if row not in history:
            if len(history) >= 128:
                raise ValueError("review budget reached")
            history.append(row)
        self.fit()
        return confirmed

    def shift_candidates(self, tail, *, reuse=True):
        if self._dirty:
            self.fit()
        if not tail or len(tail) > self.MAX_TAIL:
            self.last_checks = 0
            return ()
        if reuse:
            pool = {f.identity: f for c in set(tail) for f in self._index.get(c, ())}
            formulas, checks = pool.values(), len(set(tail))
        else:
            formulas, checks = self._induce()
        result = set()
        for f in formulas:
            checks += 1
            result.update(f.apply_all(tail, self.floor))
        self.last_checks = checks
        return tuple(sorted(result))

    def analyze(self, word, *, reuse=True):
        if self._dirty:
            self.fit()
        key = word_key(word)
        if not 0 < len(key) <= self.MAX_WORD:
            return Reading()
        if key in self.by_word:
            r, t = self.by_word[key]
            return Reading(r, self.lemmas[r], self.role_by_tail.get(t, ()), t, 1, "observed")
        checks = 0
        candidates = []
        for tail in ending_slices(key, self.MAX_TAIL):
            checks += 1
            root = key[: -len(tail)]
            if tail in self.tails and len(self.tails[tail]) >= 2:
                related = tail
            elif root in self.families:
                mates = self.shift_candidates(tail, reuse=reuse)
                checks += self.last_checks
                options = [m for m in mates if m in self.tails]
                if len(options) != 1:
                    continue
                related = options[0]
            else:
                continue
            score = (
                root in self.families,
                root in self.seen,
                min(len(self.tails[related]), 10),
                len(tail),
            )
            candidates.append((score, root, tail, related))
        if not candidates:
            return Reading(checks=checks)
        candidates.sort(reverse=True)
        score, root, tail, related = candidates[0]
        if len(candidates) > 1 and candidates[1][0] == score:
            return Reading(checks=checks)
        lemma = self.lemmas.get(root)
        if lemma is None and root in self.seen:
            lemma = root
        return Reading(root, lemma, self.role_by_tail.get(related, ()), tail, checks, "inferred")

    def explain(self):
        return {
            "axes": self.floor.axes,
            "active_axes": self.floor.active_axes,
            "contrasts": self.floor.contrasts,
            "types": len(self.seen),
            "families": len(self.families),
            "tails": len(self.tails),
            "relations": len(self.relations),
            "fit_checks": self.fit_checks,
            "formulas": [{"id": f.identity, **asdict(f)} for f in self.formulas],
            "withdrawn": self.withdrawn,
            "reviews": dict(self.reviews),
        }
