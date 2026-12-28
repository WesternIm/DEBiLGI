"""Frozen external evaluator: raw sentences only; labels never reach the learner."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import time
from pathlib import Path

from debilgi.language.sound_floor import Morphology, SoundFloor

SEEDS = {"train": (731, 977), "dev": (1201, 1429), "final": (1823, 2081, 2371)}
MODES = ("letters", "shuffle", "real")
CORPORA = {
    "ru": ("Russian-PUD", "ru_pud"),
    "kk": ("Kazakh-KTB", "kk_ktb"),
    "tr": ("Turkish-IMST", "tr_imst"),
    "en": ("English-PUD", "en_pud"),
}
# Evaluator-only fabricated/hand-curated mini-paradigms. Paradigm labels are
# NEVER passed to the learner, which sees just space-separated surface forms.
ROOTS = {
    "kk": (
        "бала дала қала сана ата ара баға қора доп қол жол тас бас қаз жаз қап",
        "кеме тере бөрі көл төл бел жел есік тіс гүл күш күн үй төр тіл жер",
    ),
    "tr": (
        "baba masa oda araba dağ taş kuş yol kol kap dal top kum okul",
        "ev el dil göz gün gül köy yüz tel ses diş diz güneş şehir",
    ),
}
TAILS = {
    "kk": (("лар", "лер"), ("ға", "ге"), ("дар", "дер"), ("тан", "тен")),
    "tr": (("lar", "ler"), ("da", "de"), ("dan", "den"), ("ta", "te")),
}
SLANG = {
    "чилит": "чилить",
    "заскамили": "заскамить",
    "рофлит": "рофлить",
    "крашится": "крашиться",
    "зафлексил": "зафлексить",
    "пофиксили": "пофиксить",
    "кринжует": "кринжевать",
    "забанили": "забанить",
    "фармит": "фармить",
    "рейджит": "рейджить",
}
MINIMAL = (("дом", "том"), ("кот", "год"), ("бочка", "почка"))
TYPO = (
    ("домм", "дом"),
    ("томм", "том"),
    ("кат", "кот"),
    ("гд", "год"),
    ("бачка", "бочка"),
    ("почкка", "почка"),
    ("кошк", "кошка"),
    ("лмапа", "лампа"),
    ("сестраа", "сестра"),
    ("книгга", "книга"),
)


def blank():
    return collections.Counter(n=0, predicted=0, correct=0, wrong=0, abstain=0)


def grade(score, got, wanted):
    score["n"] += 1
    if not got:
        score["abstain"] += 1
    else:
        score["predicted"] += 1
        score["correct" if got == wanted else "wrong"] += 1


def build(floor, lines):
    model = Morphology(floor)
    for line in lines:
        model.observe(line)
    model.fit()
    return model


def artificial(seed, mode):
    rng = random.Random(seed)
    # The names, letters and signs are fresh, independent of real-language data.
    alphabet = list("αβγδεζηθικλμνξοπρστυφχψω")
    rng.shuffle(alphabet)
    vectors = {
        ch: (
            (i >> 0 & 1) * 2 - 1,
            (i >> 1 & 1) * 2 - 1,
            (i >> 2 & 1) * 2 - 1,
            (i >> 3 & 1) * 2 - 1,
            (i >> 4 & 1) * 2 - 1,
        )
        for i, ch in enumerate(alphabet)
    }
    letters = {ch: ch for ch in alphabet}
    floor = SoundFloor(("a", "b", "c", "d", "e"), letters, vectors, mode=mode, seed=seed)
    # Flip feature 1, independently of the other coordinates. Three observed
    # shift pairs shared across roots, one unseen target tail.
    roots = [("".join(rng.choice(alphabet[12:]) for _ in range(4))) for _ in range(24)]
    roots = list(dict.fromkeys(roots))
    pairs = [(alphabet[0] + alphabet[i], alphabet[2] + alphabet[i]) for i in (8, 12, 16, 20)]
    return floor, (roots[:12], roots[12:]), pairs


def strong_artificial(seed, mode):
    rng = random.Random(seed)
    alphabet = list("αβγδεζηθικλμνξοπρστυφχψωабвгдежз")
    rng.shuffle(alphabet)
    vectors = {ch: tuple(((i >> k) & 1) * 2 - 1 for k in range(5)) for i, ch in enumerate(alphabet)}
    floor = SoundFloor(
        ("a", "b", "c", "d", "e"), {ch: ch for ch in alphabet}, vectors, mode=mode, seed=seed
    )
    pairs = [
        (alphabet[i] + alphabet[18 + i], alphabet[i + 2] + alphabet[18 + i]) for i in (0, 4, 8, 12)
    ]
    # Each pair has different source and target characters. No other source
    # symbol can reveal the held substitution by literal replacement. The
    # held target character is nonetheless seen in independent root strings.
    forbidden = {s for pair in pairs for s in pair}
    roots = []
    for ch in alphabet:
        while True:
            root = ch + "".join(rng.choice(alphabet) for _ in range(3))
            if not any(t in root for t in forbidden):
                roots.append(root)
                break
    rng.shuffle(roots)
    return floor, (roots[:16], roots[16:]), pairs


def natural(lang, seed, mode):
    floor = SoundFloor.load(lang, mode=mode, seed=seed)
    return floor, tuple(segment.split() for segment in ROOTS[lang]), TAILS[lang]


def shifts(lang, seed, mode, *, disjoint=False):
    floor, groups, pairs = (
        strong_artificial(seed, mode)
        if lang == "invented_strong"
        else (artificial(seed, mode) if lang == "invented" else natural(lang, seed, mode))
    )
    rng = random.Random(seed)
    hold = seed % len(pairs)
    lines, checks = [], []
    for i, roots in enumerate(groups):
        roots = list(roots)
        rng.shuffle(roots)
        if disjoint:
            for index, root in enumerate(roots[:-3]):
                # Distinct root subsets for each pair, so formula confirmation can
                # neither reuse discovery roots nor require evaluator-supplied labels.
                j = index % len(pairs)
                cue = ("§aa", "§bb", "§cc", "§dd")[j]
                lines.append("§ee " + root + " §ee")  # bare form used in another frame
                if (i, j) != (1, hold):
                    lines.append(cue + " " + root + pairs[j][i] + " " + cue)
        else:
            for root in roots[:-3]:
                for j, pair in enumerate(pairs):
                    if (i, j) != (1, hold):
                        cue = ("§aa", "§bb", "§cc", "§dd")[j]
                        lines.append(cue + " " + root + pair[i] + " " + cue)
        for root in roots[-3:]:
            checks.extend((root + t, root) for pair in pairs for t in (pair[i],))
    rng.shuffle(lines)
    model = build(floor, lines)
    source, wanted = pairs[hold]
    tick = time.perf_counter_ns()
    cold = tuple(model.shift_candidates(source, reuse=False))
    cold_ns = time.perf_counter_ns() - tick
    shift_cold_checks = model.last_checks
    tick = time.perf_counter_ns()
    warm = tuple(model.shift_candidates(source, reuse=True))
    warm_ns = time.perf_counter_ns() - tick
    shift_warm_checks = model.last_checks
    roots_scored = blank()
    cold_checks = warm_checks = 0
    for word, root in checks:
        c = model.analyze(word, reuse=False)
        w = model.analyze(word, reuse=True)
        grade(roots_scored, w.root, root)
        cold_checks += c.checks
        warm_checks += w.checks
    return dict(
        seed=seed,
        source=source,
        external_target=wanted,
        candidates=warm,
        n=1,
        correct=warm == (wanted,),
        contains=wanted in warm,
        n_candidates=len(warm),
        abstain=not warm,
        same_result=cold == warm,
        cold_ns=cold_ns,
        warm_ns=warm_ns,
        shift_cold_checks=shift_cold_checks,
        shift_warm_checks=shift_warm_checks,
        cold_checks=cold_checks,
        warm_checks=warm_checks,
        root_score=roots_scored,
        target_substring_in_train=any(wanted in w for w in lines),
        target_letters_in_train=all(c in "".join(lines) for c in wanted),
        false_candidates=sum(x != wanted for x in warm),
        formulas=len(model.formulas),
        explanation=model.explain(),
    )


def read_conllu(path):
    sentences = []
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        raw = next((s[9:] for s in block.splitlines() if s.startswith("# text = ")), None)
        rows = []
        for line in block.splitlines():
            if line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 10 or not cols[0].isdecimal():
                continue
            word, lemma, pos = cols[1:4]
            feats = cols[5]
            if word.isalpha() and lemma != "_":
                case = next((f[5:] for f in feats.split("|") if f.startswith("Case=")), "")
                rows.append((word.lower(), lemma.lower(), pos, case))
        if raw and rows:
            sentences.append((raw, rows))
    return sentences


def split_sentences(path, seed):
    rows = read_conllu(path)
    random.Random(seed).shuffle(rows)
    # Fixed percentages, caps for all languages: remaining rows discarded.
    a, b = int(len(rows) * 0.65), int(len(rows) * 0.8)
    return rows[: min(a, 180)], rows[a : min(b, a + 60)], rows[b : min(len(rows), b + 90)]


def corpus(lang, path, seed, mode, reference):
    train, dev, final = split_sentences(path, 8123)
    model = build(SoundFloor.load(lang, mode=mode, seed=seed), [raw for raw, _ in train])
    seen_words = {row[0] for _, rows in train for row in rows}
    seen_lemmas = {row[1] for _, rows in train for row in rows}
    associations = collections.defaultdict(collections.Counter)
    case_associations = collections.defaultdict(collections.Counter)
    for _, rows in dev:
        for word, _, pos, case in rows:
            for label in model.analyze(word).roles:
                associations[label][pos] += 1
                if case:
                    case_associations[label][case] += 1
    mapping = {
        label: counts.most_common(1)[0][0]
        for label, counts in associations.items()
        if sum(counts.values()) >= 2
    }
    case_mapping = {
        label: counts.most_common(1)[0][0]
        for label, counts in case_associations.items()
        if sum(counts.values()) >= 2
    }
    strata = ("known_form", "new_form_seen_lemma", "new_lemma")
    stats = {
        s: {
            key: blank()
            for key in (
                "lemma",
                "root_vs_lemma",
                "upos_from_dev",
                "case_from_dev",
                "reference",
                "reference_case",
                "reference_upos",
            )
        }
        for s in strata
    }
    disagreements = collections.Counter()
    dictionary_knownness = {
        k: dict(lemma=blank(), reference=blank(), disagreements=0)
        for k in ("dictionary_known", "dictionary_unknown")
    }
    examples = []
    count = collections.Counter()
    analyzer = None
    if reference and lang == "ru":
        import pymorphy3

        analyzer = pymorphy3.MorphAnalyzer()
    for _, rows in final:
        for word, lemma, pos, _case in rows:
            kind = (
                "known_form"
                if word in seen_words
                else ("new_form_seen_lemma" if lemma in seen_lemmas else "new_lemma")
            )
            if count[kind] >= 240:
                continue
            count[kind] += 1
            result = model.analyze(word)
            grade(stats[kind]["lemma"], result.lemma, lemma)
            grade(stats[kind]["root_vs_lemma"], result.root, lemma)
            predicted = {mapping[r] for r in result.roles if r in mapping}
            grade(
                stats[kind]["upos_from_dev"],
                next(iter(predicted)) if len(predicted) == 1 else None,
                pos,
            )
            if _case:
                case_preds = {case_mapping[r] for r in result.roles if r in case_mapping}
                grade(
                    stats[kind]["case_from_dev"],
                    next(iter(case_preds)) if len(case_preds) == 1 else None,
                    _case,
                )
            if analyzer:
                parse = analyzer.parse(word)[0]
                ref = parse.normal_form
                known = dictionary_knownness[
                    "dictionary_known" if analyzer.word_is_known(word) else "dictionary_unknown"
                ]
                grade(known["lemma"], result.lemma, lemma)
                grade(known["reference"], ref, lemma)
                known["disagreements"] += ref != result.lemma
                pm_case = {
                    "nomn": "Nom",
                    "gent": "Gen",
                    "gen1": "Gen",
                    "gen2": "Gen",
                    "datv": "Dat",
                    "accs": "Acc",
                    "acc2": "Acc",
                    "ablt": "Ins",
                    "loct": "Loc",
                    "loc1": "Loc",
                    "loc2": "Loc",
                    "voct": "Voc",
                }.get(parse.tag.case)
                if _case:
                    grade(stats[kind]["reference_case"], pm_case, _case)
                pm_pos = {
                    "NOUN": "NOUN",
                    "ADJF": "ADJ",
                    "ADJS": "ADJ",
                    "COMP": "ADJ",
                    "VERB": "VERB",
                    "INFN": "VERB",
                    "PRTF": "VERB",
                    "PRTS": "VERB",
                    "GRND": "VERB",
                    "NUMR": "NUM",
                    "ADVB": "ADV",
                    "NPRO": "PRON",
                    "PRED": "ADV",
                    "PREP": "ADP",
                    "CONJ": "CCONJ",
                    "PRCL": "PART",
                    "INTJ": "INTJ",
                }.get(parse.tag.POS)
                grade(stats[kind]["reference_upos"], pm_pos, pos)
                grade(stats[kind]["reference"], ref, lemma)
                if ref != result.lemma:
                    disagreements[kind] += 1
                    if len(examples) < 10:
                        examples.append(
                            dict(
                                word=word, gold=lemma, reference=ref, new=result.lemma, stratum=kind
                            )
                        )
    return dict(
        lang=lang,
        mode=mode,
        seed=seed,
        train_sentences=len(train),
        train_types=len(seen_words),
        dev_sentences=len(dev),
        final_sentences=len(final),
        stats=stats,
        disagreements=disagreements,
        dictionary_knownness=dictionary_knownness if analyzer else None,
        examples=examples,
        dev_mapped_labels=len(mapping),
        dev_mapped_cases=len(case_mapping),
        formulas=len(model.formulas),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        reference="pymorphy3" if analyzer else None,
    )


def probes(seed, mode, reference):
    floor = SoundFloor.load("ru", mode=mode, seed=seed)
    before = [dict(pair=pair, distance=floor.distance(*pair)) for pair in MINIMAL]
    # The externally supplied minimal-pair contrast represents different concepts,
    # never inferred merely from spelling. This is a supervised contrast probe.
    for a, b in MINIMAL:
        floor.distinguish(a, b)
    after = [dict(pair=pair, distance=floor.distance(*pair)) for pair in MINIMAL]
    dictionary = sorted({wanted for _, wanted in TYPO})
    typo = blank()
    for typo_word, wanted in TYPO:
        costs = [(floor.distance(typo_word, w), w) for w in dictionary]
        best = min(v for v, _ in costs)
        candidates = [w for v, w in costs if v == best]
        grade(typo, candidates[0] if len(candidates) == 1 else None, wanted)
    # Entire target probe strings are withheld; only other inflected examples.
    model = build(
        floor,
        [
            "чилю челишь чилим заскамить заскамил рофлить рофлю",
            "крашиться крашусь флексить флексил пофиксить пофиксил",
            "кринжевать кринжу забанить забанил фармить фармлю рейджить рейджу",
        ],
    )
    slang = []
    analyzer = None
    if reference:
        import pymorphy3

        analyzer = pymorphy3.MorphAnalyzer()
    for word, gold in SLANG.items():
        pred = model.analyze(word)
        slang.append(
            dict(
                word=word,
                gold=gold,
                lemma=pred.lemma,
                root=pred.root,
                reference=analyzer.parse(word)[0].normal_form if analyzer else None,
            )
        )
    return dict(
        seed=seed, mode=mode, minimal_before=before, minimal_after=after, typo=typo, slang=slang
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=SEEDS, required=True)
    p.add_argument("--corpora", type=Path)
    p.add_argument("--reference", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--only", choices=("shifts", "probes", "corpus"))
    args = p.parse_args()
    seeds = SEEDS[args.split]
    result = dict(split=args.split, seeds=seeds)
    if not args.only or args.only == "shifts":
        result["shifts"] = {
            lang: {mode: [shifts(lang, s, mode) for s in seeds] for mode in MODES}
            for lang in (*ROOTS, "invented")
        }
        result["diagnostics"] = {
            lang: {mode: [shifts(lang, s, mode, disjoint=True) for s in seeds] for mode in MODES}
            for lang in (*ROOTS, "invented", "invented_strong")
        }
    if not args.only or args.only == "probes":
        result["probes"] = {
            mode: [probes(s, mode, args.reference) for s in seeds] for mode in MODES
        }
    if args.corpora and args.split == "final" and (not args.only or args.only == "corpus"):
        result["corpus"] = {
            lang: {
                mode: [
                    corpus(
                        lang,
                        args.corpora / (slug + "-ud-test.conllu"),
                        seeds[0],
                        mode,
                        args.reference,
                    )
                    for mode in (mode,)
                ]
                for mode in MODES
            }
            for lang, (_, slug) in CORPORA.items()
        }
    value = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(value + "\n", encoding="utf-8")
    else:
        print(value)


if __name__ == "__main__":
    main()
