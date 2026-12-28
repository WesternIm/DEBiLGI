"""CPU only. See docs/ADAPTIVE_MORPHOLOGY.md for split, units and licenses."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import lru_cache
from os.path import commonprefix
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unicodedata import normalize

from debilgi.language.adaptive_morphology import AdaptiveBackend, MorphTool, Observation
from debilgi.language.morphology import MorphologyFacade, RussianMorphology


@dataclass(frozen=True, slots=True)
class Item:
    row: Observation
    sentence: tuple
    index: int


@lru_cache(None)
def features(pos, feats):
    tags = [("UPOS", pos)]
    if feats != "_":
        tags.extend(tuple(pair.split("=", 1)) for pair in feats.split("|"))
    return tuple(sorted(tags))


def sentences(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                if rows:
                    yield rows
                rows = []
                continue
            cols = line.rstrip().split("\t")
            if not cols[0].isdigit():
                continue
            form, lemma = (normalize("NFC", w.casefold()) for w in cols[1:3])
            if not lemma.isalpha() or not form.isalpha():
                continue
            rows.append(
                Observation(
                    f"{path.name}:{n}",
                    lemma,
                    form,
                    features(cols[3], cols[5]),
                    "corpus",
                    role=cols[7],
                    previous=rows[-1].features if rows else (),
                )
            )
    if rows:
        yield rows


def split(folder, size, final, official):
    paths = sorted(folder.glob("*-ud-*.conllu"))
    possible = {}
    for path in paths:
        if not path.name.endswith("-test.conllu"):
            continue
        for sentence in sentences(path):
            words = tuple(r.form for r in sentence)
            for i, r in enumerate(sentence):
                if r.form != r.stem and len(commonprefix((r.stem, r.form))) >= 3:
                    possible.setdefault((r.stem, r.form), Item(r, words, i))
    held = []
    skip = size if final else 0
    groups = set()
    for pair in sorted(possible, key=lambda p: hashlib.sha256(repr(p).encode()).digest()):
        prefix = pair[0][:3]
        if prefix not in groups:
            groups.add(prefix)
            if skip:
                skip -= 1
                continue
            held.append(possible[pair])
            if len(held) == size:
                break
    if len(held) != size:
        raise ValueError(f"only {len(held)} eligible families in {folder}")
    seen = set()
    train = []
    selected = {t.row.source for t in held}
    for path in paths:
        if official and "-ud-train" not in path.name:
            continue
        for sentence in sentences(path):
            if any(r.source in selected for r in sentence):
                continue
            prev = ()
            for r in sentence:
                if r.stem[:3] in groups or r.form[:3] in groups:
                    prev = ()
                    continue
                r = replace(r, previous=prev)
                prev = r.features
                key = r.stem, r.form, r.features
                if key not in seen:
                    seen.add(key)
                    train.append(r)
    assert groups.isdisjoint(w[:3] for r in train for w in (r.stem, r.form))
    return train, held


def guesses(result, key):
    return list(dict.fromkeys(getattr(c, key) for c in result.alternatives))[:5]


def run(tool, items, mode):
    old = RussianMorphology()
    backend = AdaptiveBackend(tool)
    reasons = Counter()
    tagged = Counter(exact=0, recall5=0, idk=0, lies=0)
    counts = Counter(exact=0, recall5=0, idk=0, lies=0)
    times, mistakes = [], []
    for item in items:
        r = item.row
        start = perf_counter_ns()
        target = r.stem
        if mode == "pymorphy":
            reading = old.best(r.form)
            choice = reading.lemma if reading else None
            top = list(dict.fromkeys(c.lemma for c in old.parse_word(r.form)))[:5]
        elif mode == "inverse":
            target = r.form
            result = tool.inverse(r.stem, r.features)
            choice, top = result.choice("form"), guesses(result, "form")
        elif mode == "context":
            text = " ".join(item.sentence)
            reading = backend.reading_in_context(r.form, text)
            choice = reading.lemma if reading else None
            top = guesses(tool.joint(item.sentence)[item.index], "stem")
        else:
            result = (
                tool.joint(item.sentence)[item.index] if mode == "joint" else tool.forward(r.form)
            )
            choice, top = result.choice(), guesses(result, "stem")
        times.append((perf_counter_ns() - start) / 1000)
        if mode in {"joint", "forward"}:
            tag = result.choice("features")
            if choice is None or tag is None:
                tagged["idk"] += 1
            elif (choice, tag) == (r.stem, r.features):
                tagged["exact"] += 1
            else:
                tagged["lies"] += 1
            tagged["recall5"] += any(
                (c.stem, c.features) == (r.stem, r.features) for c in result.alternatives[:5]
            )
        if mode in {"joint", "forward", "inverse"} and choice is None:
            reasons[result.reason or "tie"] += 1
        verdict = "idk" if choice is None else "exact" if choice == target else "lies"
        counts[verdict] += 1
        counts["recall5"] += target in top
        if verdict == "lies" and len(mistakes) < 3:
            mistakes.append([r.form if mode != "inverse" else r.stem, choice, target])
    assert sum(counts[k] for k in ("exact", "idk", "lies")) == len(items)
    metrics = dict(
        counts,
        median_us=round(median(times), 2),
        p95_us=round(sorted(times)[int(0.95 * len(times))], 2),
        errors=mistakes,
    )
    if reasons:
        metrics["abstentions"] = dict(reasons)
    if mode in {"joint", "forward"}:
        metrics["with_tags"] = dict(tagged)
    return metrics


def memory_bytes(model):
    """Approximate Python object graph size, counting shared objects once."""
    seen = set()

    def measure(value):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        size = sys.getsizeof(value)
        if isinstance(value, dict):
            return size + sum(measure(k) + measure(v) for k, v in value.items())
        if isinstance(value, (tuple, list, set, frozenset)):
            return size + sum(map(measure, value))
        if is_dataclass(value):
            return size + sum(measure(getattr(value, f.name)) for f in fields(value))
        return size

    return sys.getsizeof(model) + measure(vars(model))


def report(cluster, rows, test, modes):
    tool = MorphTool(cluster)
    tool.observe(rows)
    print(
        json.dumps(
            dict(
                cluster=cluster,
                train=len(rows),
                test=len(test),
                memory_bytes=memory_bytes(tool),
                snapshot_bytes=len(pickle.dumps(tool, protocol=5)),
                test_sha256=hashlib.sha256(
                    "\n".join(t.row.source for t in test).encode()
                ).hexdigest(),
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )
    for mode in modes:
        print(json.dumps({mode: run(tool, test, mode)}, ensure_ascii=False), flush=True)
    old = RussianMorphology()
    shadow = MorphologyFacade(AdaptiveBackend(tool), "shadow")
    changed = sum(shadow.best(t.row.form) != old.best(t.row.form) for t in test)
    print(json.dumps(dict(shadow_changed=changed)), flush=True)
    if changed:
        raise RuntimeError("shadow changed an incumbent reading")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--official", action="store_true", help="train files only")
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("--size must be positive")
    for folder in args.folders:
        report(
            folder.name,
            *split(folder, args.size, args.final, args.official),
            ["pymorphy", "forward", "joint", "inverse"],
        )
    train, test = [], []
    fixture = Path(__file__).with_name("morphology_nonce.tsv")
    for i, line in enumerate(fixture.read_text(encoding="utf-8").splitlines()):
        kind, stem, form, tag, sentence = line.split("\t")
        r = Observation(f"fixture:{i}", stem, form, (("slot", tag),), "corpus")
        if kind == "train":
            train.append(r)
        else:
            words = tuple(sentence.split())
            test.append(Item(r, words, words.index(form)))
    report("nonce", train, test, ["pymorphy", "forward", "context", "inverse"])


if __name__ == "__main__":
    main()
