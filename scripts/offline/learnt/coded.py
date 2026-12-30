"""Learn what signs and words of code do by running it: ``books/coded.json``.

    python scripts/offline/learnt/coded.py OUT.json [LESSON.txt]

Small sums are run in each language that is found on this machine («9 % 2», «2 < 1»), and the signs
are learnt from what came out as those of maths are (``reckoning.shares``). Then the functions of a
lesson are run, and a word is given the deed with which the most of them come out right when they
are only reckoned. What is told here of a language is how to start it and how it says a value.
"""

import argparse
import itertools
import json
import random
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

from debilgi.reckoning import coded, shares

LESSON = Path(__file__).resolve().parents[1] / "lessons" / "coded.txt"
SIGNS = ("+", "-", "*", "/", "%", "**", "//", "==", "!=", "===", "!==", "<", ">", "<=", ">=")
LOGIC = ("&&", "||", "and", "or")
_C = """#include <stdio.h>
#define SAY(x) _Generic((x), float: printf("%.17g\\n", (double)(x)), \\
  double: printf("%.17g\\n", (double)(x)), default: printf("%lld\\n", (long long)(x)))
"""


def _each(one, sums):
    return "\n".join(one.replace("@", s) for s in sums)


STARTED = {
    "python": ("python3 -I main.py", "main.py", lambda told, sums: f"{told}\n" + _each(
        "print(@)", sums)),
    "javascript": ("node main.js", "main.js", lambda told, sums: f"{told}\n" + _each(
        "console.log(@);", sums)),
    "php": ("php main.php", "main.php", lambda told, sums: f"<?php {told}\n" + _each(
        "echo json_encode(@), \"\\n\";", sums)),
    "ruby": ("ruby main.rb", "main.rb", lambda told, sums: f"{told}\n" + _each(
        "puts((@))", sums)),
    "go": ("go run main.go", "main.go", lambda told, sums: (
        f'package main\nimport "fmt"\n{told}\nfunc main() {{\n' + _each(
            "fmt.Println(@)", sums) + "\n}\n")),
    "c": ("gcc -w -o main main.c && ./main", "main.c", lambda told, sums: (
        f"{_C}{told}\nint main() {{\n" + _each("SAY((@));", sums) + "\n}\n")),
    "java": ("java Main.java", "Main.java", lambda told, sums: (
        f"public class Main {{ {'static ' + told if told else ''}\n"
        "public static void main(String[] a) {\n" + _each(
            "System.out.println(@);", sums) + "\n}}\n")),
}


def run(language, told, sums):
    """What the language says of each sum, or nothing where it takes one of them for no sum."""
    command, name, written = STARTED[language]
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / name).write_text(written(told, sums), "utf-8")
        try:
            said = subprocess.run(command, shell=True, cwd=folder, capture_output=True, text=True,
                                  timeout=60).stdout.split("\n")[:-1]
        except subprocess.TimeoutExpired:
            return None
    return [_value(s.strip()) for s in said] if len(said) == len(sums) else None


def _value(said):
    if said.casefold() in {"true", "false"}:
        return Fraction(said.casefold() == "true")
    try:
        return Fraction(said)
    except (ValueError, ZeroDivisionError):
        return None


def _exact(value):
    """A value that can stand in a line of a lesson: not a number cut short («0.3333»)."""
    if value is None or abs(value) > 10 ** 6:
        return None
    near = value.limit_denominator(64)
    return near if value.denominator < 10 ** 6 or abs(near - value) < Fraction(1, 10 ** 12) else (
        None)


def _sums():
    for sign in SIGNS:
        yield [[a, sign, b] for a, b in ("72", "93", "23", "51", "44", "16", "64", "35")]
        yield [[a, sign, b, sign, c] for a, b, c in ("923", "842", "232", "734")]
    for sign in "+-":
        yield [[sign, a] for a in "35"]
    for one, two in itertools.permutations(SIGNS, 2):
        yield [[a, one, b, two, c] for a, b, c in ("923", "842", "751", "232", "934")]
    yes, no = ["(", "1", "<", "2", ")"], ["(", "2", "<", "1", ")"]
    for sign in LOGIC:
        yield [[*a, sign, *b] for a in (yes, no) for b in (yes, no)]
        yield [[a, sign, b] for a, b in ("53", "35", "05", "50", "00")]
        for other in ("<", ">", "==", "<=", ">=", "!="):
            yield [[a, other, b, sign, c, other, d] for a, b, c, d in (
                "3762", "7326", "2945", "9254", "5618", "4130", "0307", "3300", "4455", "6011",
                "2530", "5230", "3205", "2350")]
        for other in LOGIC:
            yield [[*a, sign, *b, other, *c] for a in (yes, no) for b in (yes, no)
                   for c in (yes, no)]


def _line(sum_, value):
    left = " ".join(coded.spelled(p) if coded.is_sign(p) else p for p in sum_)
    return f"{left} = {value}"


def learn_signs(rows):
    """What each sign does, by the lines where it stands alone; then of each two which is done
    first, by the lines where they stand together."""
    alone = [r for r in rows if len({p for p in r[0] if coded.is_sign(p)}) <= 1]
    signs = coded.Signs.learn(_line(*r) for r in alone)
    for sign in LOGIC:
        key = (coded.spelled(sign),), "between"
        shown = [(_line(*r).rpartition(" = ")[0], r[1]) for r in rows if len(r[0]) in {3, 11}
                 and sign in r[0] and not {*r[0]} & {*LOGIC} - {sign}]
        for way in coded.BOTH if shown else ():
            signs.known[key] = shares.Sign("between", way)
            signs.left_of[key[0]] |= {"number", "made"}
            if _holds(signs, {}, [(shares.tokens(told), value) for told, value in shown]):
                break
            del signs.known[key]
    together = {}
    for sum_, value in rows:
        flat, deep = [], 0
        for p in sum_:
            deep += (p == "(") - (p == ")")
            if not deep and coded.is_sign(p):
                flat.append((coded.spelled(p),))
        if len(flat) > 1:
            told = shares.tokens(_line(sum_, value).rpartition(" = ")[0])
            together.setdefault(tuple(sorted(set(itertools.pairwise(flat)))), []).append(
                (told, value))
    # (where two pairs stand in one line, they are found together)
    for pairs, lines in sorted(together.items(), key=lambda one: len(one[0])):
        new = [pair for pair in pairs if pair not in signs.first]
        fits = [goes for goes in itertools.product(("left", "right"), repeat=len(new))
                if new and _holds(signs, dict(zip(new, goes, strict=True)), lines)]
        if fits:
            signs.first.update(zip(new, fits[0], strict=True))
    return signs


def _holds(signs, goes, lines):
    was, met = signs.first, 0
    signs.first = {**was, **goes}
    try:
        for told, value in lines:
            came = signs.worth(signs.tree(told), {})
            if came is not None:
                met += 1
                if came != value:
                    return False
        return met > 0
    except (shares.NotKnown, KeyError):
        return False
    finally:
        signs.first = was


def learn_language(name):
    parts = list(_sums())
    with ThreadPoolExecutor(4) as hands:
        came = list(hands.map(lambda part: run(name, "", [" ".join(s) for s in part]), parts))
    signs = learn_signs([(s, value) for part, values in zip(parts, came, strict=True) if values
                         for s, v in zip(part, values, strict=True)
                         if (value := _exact(v)) is not None])
    asks = []
    for a, b in (("?", ":"), ("if", "else")):
        cases = ((5, 8, True), (9, 4, True), (6, 3, False), (2, 7, False))
        fit = []
        for asked, yes, no in itertools.permutations(range(3)):
            sums = []
            for x, y, holds in cases:
                three = {asked: "1 < 2" if holds else "2 < 1", yes: str(x), no: str(y)}
                sums.append(f"({three[0]} {a} {three[1]} {b} {three[2]})")
            if run(name, "", sums) == [x if holds else y for x, y, holds in cases]:
                fit.append((asked, yes, no))
        asks += [[a, b, fit[0]]] if len(fit) == 1 else []
    worth = {w: str(v[0]) for w in ("true", "false", "True", "False", "TRUE", "FALSE")
             if (v := run(name, "", [w])) and v[0] is not None}
    whole, broken = run(name, "", ["7 / 2"]), run(name, "", ["7.0 / 2"])
    brim = run(name, "", ["2147483647 + 1"])
    return {"signs": coded.kept(signs), "asks": asks, "worth": worth, "parts": whole == broken,
            "most": None if brim == [2 ** 31] else 2 ** 31 - 1}


def lessons(path):
    for block in re.split(r"\n\s*\n", re.sub(r"(?m)^#.*\n", "", path.read_text("utf-8")).strip()):
        name, _, told = block.partition("\n")
        yield name.strip(), told


def learn_words(languages, told):
    """[(language, function, numbers, what came of them)] → word → deed"""
    words = sorted({w for _, f, *_ in told for w in f.body
                    if re.match(r"[^\W\d]", w) and w not in f.names and not coded.is_sign(w)})

    def right(one, deeds):
        name, function, given, came = one
        return sum(coded.result(function, g, languages[name], deeds) == v
                   for g, v in zip(given, came, strict=True))

    deeds, now = {}, [right(one, {}) for one in told]
    while True:
        best, kept = 0, None
        for word in words:
            if word in deeds:
                continue
            at = [i for i, (_, f, *_) in enumerate(told) if word in f.body]
            for deed in coded.DEEDS:
                tried = {**deeds, word: deed}
                if (more := sum(right(told[i], tried) - now[i] for i in at)) > best:
                    best, kept = more, tried
        if kept is None:
            return deeds, sum(now), sum(len(g) for *_, g, _ in told)
        deeds = kept
        now = [right(one, deeds) for one in told]


def main():
    ask = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ask.add_argument("out", type=Path)
    ask.add_argument("lesson", type=Path, nargs="?", default=LESSON)
    said = ask.parse_args()
    here = [n for n, (how, *_) in STARTED.items() if shutil.which(how.split()[0])]
    with ProcessPoolExecutor() as many:  # (one language needs nothing of another)
        book = {"languages": dict(zip(here, many.map(learn_language, here), strict=True)),
                "deeds": {}}
    said.out.write_text(json.dumps(book, ensure_ascii=False), "utf-8")
    coded._BOOK = said.out
    coded.book.cache_clear()
    languages, order, told = coded.book()[0], random.Random(2), []
    for name, source in lessons(said.lesson):
        for function in coded.functions(source):
            given = [[order.randint(1, 12) for _ in function.given] for _ in range(6)]
            came = run(name, source, [f"{function.name}({', '.join(map(str, g))})" for g in given])
            if came and None not in came:
                told.append((name, function, given, came))
    book["deeds"], good, all_ = learn_words(languages, told)
    said.out.write_text(json.dumps(book, ensure_ascii=False, separators=(",", ":")) + "\n", "utf-8")
    print({n: Counter(p for _, p, *_ in one["signs"]["does"])["between"]
           for n, one in book["languages"].items()}, "signs;", book["deeds"], good, "of", all_)


if __name__ == "__main__":
    main()
