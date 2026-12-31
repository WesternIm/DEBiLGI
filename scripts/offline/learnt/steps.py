r"""Learn to reckon tasks told in words step by step (``reckoning/by_steps.py``).

    python scripts/offline/learnt/steps.py TASKS.jsonl.gz OUT.npz --read QUESTIONS.jsonl.gz [...] \
        [--parts 70 15] [--exam] [--passes 5] [--ends 1] [--seed 0]

TASKS: {"question", "answer"}, where the answer goes step by step with each sum in <<48/2=24>>, as
people wrote it (GSM8K and what was made of it, MIT). Each step is a lesson: at this moment these
two went together so, and here it was enough; steps that do not wait for one another may go in any
order. Then he tries by himself, and what led to the right end grows. Which words are numbers and
how a thing that came out is called are learnt from the same. QUESTIONS ({"question", "context"}):
what people ask of a text, so that he learns which is to be reckoned and which is to be read.

Like tasks go to one part together. The first part is learnt from, the second tells how far his
sureness may be trusted, the rest is looked at only with ``--exam``."""

import argparse
import ast
import gzip
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from debilgi.reckoning import by_steps as steps  # noqa: E402

STEP, START, BINS = 0.25, 0.5, 10
_DOINGS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_SUM = re.compile(r"<<([^>]*)>>")
_THOUSANDS = re.compile(r",(?=\d{3}(?!\d))")


def near(a, b) -> bool:
    return a is not None and b is not None and abs(a - b) <= 1e-4 * max(1, abs(b))


def told(path: str) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def end_of(answer: str) -> float | None:
    found = re.search(r"####\s*(-?[\d.,]*\d)", answer)
    return None if found is None else float(found[1].replace(",", "").rstrip("."))


def parts(tasks: list[dict], shares) -> list[list[int]]:
    """Like tasks (the same but for names and numbers) are in one part."""
    groups, where, of = [], defaultdict(list), []
    for task in tasks:
        words = frozenset(w for w in re.findall(r"[а-яё]+", task["question"].lower())
                          if len(w) > 3)
        met = Counter(g for w in words for g in where[w])
        best = max(met, key=lambda g: met[g] / len(groups[g] | words), default=None)
        if best is None or met[best] / len(groups[best] | words) <= 0.5:
            best = len(groups)
            groups.append(words)
            for word in words:
                where[word].append(best)
        of.append(best)
    order = list(range(len(groups)))
    random.Random(31).shuffle(order)
    ends = np.cumsum(shares) / 100 * len(order)
    part = {g: int((i >= ends).sum()) for i, g in enumerate(order)}
    return [[i for i, g in enumerate(of) if part[g] == p] for p in range(len(shares) + 1)]


# --- how people went


class Lost(Exception):
    """A number of theirs is not of the text, or their line is no sum."""


def _tree(said: str):
    said = re.sub(r"[^\d.,+\-*/()x×÷=%]", "", said)
    said = _THOUSANDS.sub("", said).replace(",", ".")
    said = said.replace("x", "*").replace("×", "*").replace("÷", "/")
    said = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", said)
    try:
        return ast.parse(re.sub(r"(?<![\d.])0+(?=\d)", "", said), mode="eval").body
    except (SyntaxError, ValueError) as error:
        raise Lost from error


def _plain(tree) -> bool:
    return isinstance(tree, ast.Constant) and isinstance(tree.value, int | float)


class Way:
    """Their steps over the numbers of the text and over what each step gave."""

    def __init__(self, answer: str, items: list[steps.Item]):
        self.items, self.first = items, len(items)
        self.values = [one.value for one in items]
        self.used, self.made, self.ends, self.last = Counter(), [], {}, None
        for n, said in enumerate(_SUM.findall(answer)):
            left, _, right = said.partition("=")
            tree = _tree(left)
            if isinstance(tree, ast.Constant):
                continue
            self.last = self._go(tree)
            if self.made:
                self.ends[len(self.made) - 1] = n
            try:  # (people round, and go on with what they wrote down)
                wrote = float(re.sub(r"[^\d.]", "", right.replace(",", "")))
            except ValueError:
                continue
            if abs(wrote - self.values[self.last]) <= 0.51 * max(1, abs(wrote) * 0.02):
                self.values[self.last] = wrote

    def _leaf(self, value: float) -> int | None:
        order = [*range(len(self.values) - 1, self.first - 1, -1), *range(self.first)]
        fit = [i for i in order if near(self.values[i], value)]
        fit = [i for i in fit if not self.used[i]] or fit
        if not fit:
            return None
        self.used[fit[0]] += 1
        return fit[0]

    def _make(self, doing: str, a: int, b: int) -> int:
        value = steps.reckon(doing, self.values[a], self.values[b])
        if value is None:
            raise Lost
        self.values.append(value)
        self.made.append((doing, a, b))
        return len(self.values) - 1

    def _go(self, tree) -> int:
        if _plain(tree):
            if (at := self._leaf(float(tree.value))) is None:
                raise Lost
            return at
        if isinstance(tree, ast.UnaryOp) and isinstance(tree.op, ast.UAdd):
            return self._go(tree.operand)
        if not isinstance(tree, ast.BinOp) or type(tree.op) not in _DOINGS:
            raise Lost
        doing, left, right = _DOINGS[type(tree.op)], tree.left, tree.right

        def value_of(one) -> float | None:
            try:
                return eval(compile(ast.Expression(one), "", "eval"), {"__builtins__": {}})
            except (ArithmeticError, TypeError, ValueError):
                return None

        if _plain(left) and _plain(right) and (doing == "/" or doing == "*" and (
                {left.value, right.value} & {0.01, 0.1})):
            # («30/100» is the number itself where the text told a share)
            whole = value_of(tree)
            for i in range(self.first):
                if near(self.values[i], whole) and self.values[i] != int(self.values[i]):
                    self.used[i] += 1
                    return i
        if doing in "*/" and _plain(right) and right.value == 1:
            return self._go(left)
        if doing == "/" and _plain(right) and right.value == 100 and isinstance(
                left, ast.BinOp) and isinstance(left.op, ast.Mult) and not any(
                near(value, 100) for value in self.values):
            for one, two in ((left.left, left.right), (left.right, left.left)):
                if _plain(one) and any(near(self.values[i], one.value / 100) and self.items[
                        i].kind.endswith("%") for i in range(self.first)):
                    return self._make("*", self._go(two), self._leaf(one.value / 100))
        if doing == "*":  # («*1/2», «*.5» where the text says «вдвое»)
            for one, two in ((left, right), (right, left)):
                share = value_of(one) if _plain(one) or isinstance(one, ast.BinOp) and _plain(
                    one.left) and _plain(one.right) else None
                if share and 0 < share < 1 and not any(
                        near(value, share) for value in self.values) and any(
                        near(self.values[i], 1 / share) for i in range(self.first)):
                    return self._make("/", self._go(two), self._leaf(1 / share))
        return self._make(doing, self._go(left), self._go(right))


def number_words(tasks, read, learn) -> dict[str, float]:
    """A number stands in people's working and nowhere in the text: near which word is that so?"""
    met, both, often = Counter(), Counter(), Counter()
    for i in learn:
        have = [*(one.value for one in steps.numbers(read[i], {})), 1.0, 100.0]
        made, alone = [], set()
        for said in _SUM.findall(tasks[i]["answer"]):
            left, _, right = said.partition("=")
            left = _THOUSANDS.sub("", left).replace(",", ".")
            share = r"(?<![\d.])1\s*/\s*0*([1-9]\d*)(?!\d)"
            numbers = [float(n) for n in re.findall(share, left)]
            for value in map(float, re.findall(r"\d*\.?\d+", re.sub(share, "", left))):
                numbers.append(1 / value if value in {0.5, 0.25, 0.2} else value)
            alone |= {v for v in numbers if v and not any(
                near(v, h) or near(1 / v, h) or near(v / 100, h) for h in [*have, *made])}
            if re.fullmatch(r"[\d.]*\d", clean := re.sub(r"[^\d.]", "", right)) and (
                    clean.count(".") < 2):
                made.append(float(clean))
        words = {lemma for line in read[i] for lemma, part, many in zip(
            line.lemmas, line.parts, line.many, strict=True)
            if part != "mark" and many is None and not lemma[:1].isdigit()}
        often.update(alone)
        met.update(words)
        both.update((word, value) for word in words for value in alone)
    found = {}
    for (word, value), n in both.items():
        chance, share = often[value] / len(learn), n / met[word]
        far = (n - met[word] * chance) / math.sqrt(met[word] * chance + 0.5)
        if n >= 4 and share > 0.3 and far > 5 and share > found.get(word, (0, 0))[1]:
            found[word] = value, share
    return {word: value for word, (value, _) in sorted(found.items())}


# --- learning


class Learnt:
    """The weights, and how much each has been moved already."""

    def __init__(self):
        size = steps.SIZE
        self.book = steps.Book(*(np.zeros(shape, np.float32) for shape in (
            (8, size), (4, size), (5, size), (8, 64), size, size, size)), {}, np.zeros(BINS))
        self.moved = {name: np.full(getattr(self.book, name).shape, START, np.float32) for name in (
            "unary", "pair", "asked", "used", "enough", "names", "mine")}

    def move(self, name: str, at, by) -> None:
        table, moved = getattr(self.book, name), self.moved[name]
        moved[..., at] += by * by
        table[..., at] -= STEP * by / np.sqrt(moved[..., at])

    def lesson(self, seen: steps.Seen, right: list[int]) -> None:
        found = steps.worth(seen, self.book)
        chance = np.exp(found - found.max())
        chance /= chance.sum()
        good = np.zeros_like(chance)
        good[right] = chance[right] + 1e-12
        self._back(seen, chance - good / good.sum())

    def tried(self, seen: steps.Seen, took: dict[int, float]) -> None:
        found = steps.worth(seen, self.book)
        chance = np.exp(found - found.max())
        chance /= chance.sum()
        off = sum(took.values()) * chance
        for way, much in took.items():
            off[way] -= much
        self._back(seen, off)

    def _back(self, seen: steps.Seen, off: np.ndarray) -> None:
        doing, a, b = seen.ways.T
        each, pairs = np.zeros((8, len(seen.each_less))), np.zeros((4, len(seen.pairs_less)))
        np.add.at(each, (doing * 2, a), off[:-1])
        np.add.at(each, (doing * 2 + 1, b), off[:-1])
        np.add.at(pairs, (doing, seen.pair_of), off[:-1])

        def spread(rows, less, starts, flat):
            return np.repeat(rows * less, np.diff(np.append(starts, len(flat))), axis=1)

        self.move("unary", seen.each, spread(each, seen.each_less, seen.each_from, seen.each))
        self.move("pair", seen.pairs, spread(pairs, seen.pairs_less, seen.pairs_from, seen.pairs))
        asked = np.append(np.bincount(doing, off[:-1], 4), off[-1])[:, None]
        self.move("asked", seen.all, np.repeat(
            asked * len(seen.all) ** -0.5, len(seen.all), axis=1))
        self.move("used", seen.used, each)
        if seen.enough is not None:
            self.move("enough", seen.enough, off[-1] * len(seen.enough) ** -0.5)


@lru_cache(maxsize=1 << 16)
def _thing(word: str) -> str:
    lemma, _, thing, *_ = steps._known(word)
    return lemma if thing else ""


def called(answer: str) -> list[str]:
    """What people call each thing they reckoned: the thing said right after the number."""
    found = []
    for said in re.finditer(r"<<[^>]*>>\s*\$?[\d.,]*(%?)", answer):
        name = _PERCENT if said[1] else ""
        after = answer[said.end():said.end() + 60].lower()
        for word in re.findall(r"[а-яё]+|[^\sа-яё]", after)[:3]:
            if name or not word.isalpha():
                break
            name = _thing(word)
        found.append(name or ("доллар" if "$" in answer[max(0, said.start() - 2):said.start()]
                              else ""))
    return found


_PERCENT = "процент"


def learn_names(ways, tasks, book: Learnt) -> None:
    lessons = []
    for i, (start, way) in ways.items():
        names, moment = called(tasks[i]["answer"]), start
        for n, (doing, a, b) in enumerate(way.made):
            name = names[way.ends[n]] if n in way.ends and way.ends[n] < len(names) else ""
            one, two = moment.things[a], moment.things[b]
            if one != two and name in {one, two}:
                lessons.append((moment.name_signs(doing, a, b, a if name == one else b),
                                moment.name_signs(doing, a, b, b if name == one else a)))
            moment = moment.after(doing, a, b, None, way.values[way.first + n], name or one)
    order = random.Random(1)
    for _ in range(3):
        order.shuffle(lessons)
        for right, wrong in lessons:
            ahead = sum(sign * book.book.names[f].sum() * len(f) ** -0.5
                        for f, sign in ((right, 1), (wrong, -1)))
            off = 1 / (1 + math.exp(min(30, max(-30, ahead))))
            for f, sign in ((right, -1), (wrong, 1)):
                book.move("names", f, sign * off * len(f) ** -0.5)


def moments_of(start: steps.Moment, way: Way, book: steps.Book):
    """[(what is seen, what may be done there)]: what does not wait for another may go first."""
    size, needed, open_ = way.first, set(), [way.last]
    while open_:
        if (i := open_.pop() - size) >= 0 and i not in needed:
            needed.add(i)
            open_ += way.made[i][1:]
    here, moment, found, left = {i: i for i in range(size)}, start, [], sorted(needed)
    while left:
        seen = steps.Seen.at(moment)
        which = {tuple(one): i for i, one in enumerate(seen.ways.tolist())}
        can, right = [i for i in left if way.made[i][1] in here and way.made[i][2] in here], {}
        for i in can:
            doing, a, b = way.made[i]
            a, b = here[a], here[b]
            if doing in "+*" and a > b:
                a, b = b, a
            if (at := which.get((steps.DOINGS.index(doing), a, b))) is None:
                return None
            right[i] = at, doing, a, b
        found.append((seen, sorted({at for at, *_ in right.values()})))
        _, doing, a, b = right[can[0]]
        moment = moment.after(doing, a, b, book, way.values[size + can[0]])
        here[size + can[0]] = len(moment.values) - 1
        left.remove(can[0])
    seen = steps.Seen.at(moment)
    return [*found, (seen, [len(seen.ways)])]


def try_it(start: steps.Moment, right: float, book: Learnt, wide: int = 4) -> None:
    """He goes by himself; what led to the right end grows, what led elsewhere fades."""
    here, ends = [(0.0, start, [])], []
    for _ in range(steps.LONG + 1):
        after = []
        for so_far, moment, went in here:
            seen = steps.Seen.at(moment)
            found = steps._logs(steps.worth(seen, book.book))
            if seen.enough is not None:
                ends.append((so_far + found[-1], near(moment.values[-1], right),
                             [*went, (seen, len(found) - 1)]))
            for i in np.argsort(-found[:-1], kind="stable")[:wide].tolist():
                after.append((so_far + found[i], moment, seen.ways[i].tolist(),
                              [*went, (seen, i)]))
        after.sort(key=lambda one: -one[0])
        here, met = [], set()
        for so_far, moment, (doing, a, b), went in after:
            value = steps.reckon(steps.DOINGS[doing], moment.values[a], moment.values[b])
            key = (tuple(sorted(round(v, 4) for v in [*moment.values, value])), round(value, 4))
            if key not in met:
                met.add(key)
                here.append((so_far, moment.after(
                    steps.DOINGS[doing], a, b, book.book), went))
            if len(here) >= wide:
                break
    if not any(good for _, good, _ in ends):
        return
    chance = np.exp(np.array([one[0] for one in ends]) - max(one[0] for one in ends))
    good = chance * np.array([one[1] for one in ends])
    much: dict[int, tuple] = {}
    for by, (_, _, went) in zip(good / good.sum() - chance / chance.sum(), ends, strict=True):
        if abs(by) > 1e-3:
            for seen, way in went:
                took = much.setdefault(id(seen), (seen, {}))[1]
                took[way] = took.get(way, 0.0) + by
    for seen, took in much.values():
        book.tried(seen, took)


def learn_mine(tasks, learn, asked, book: Learnt) -> None:
    """Which is to be reckoned, and which stands in the text."""
    lessons = [(steps.mine_signs(*halves(tasks[i]["question"])), 1) for i in learn]
    many = [one for one in asked if "кольк" in one["question"]]
    random.Random(1).shuffle(asked)
    lessons += [(steps.mine_signs(one["context"][:1200], one["question"]), 0)
                for one in [*asked[:6000], *many]]
    # (tasks are short: of texts he is shown short pieces with numbers too, else «short» is a task)
    lessons += [(steps.mine_signs(piece, one["question"]), 0) for one in [*asked[:12000], *many]
                for piece in pieces(one["context"], one["question"])]
    order = random.Random(1)
    for _ in range(3):
        order.shuffle(lessons)
        for f, mine in lessons:
            found = book.book.mine[f].sum() * len(f) ** -0.5
            book.move("mine", f, (1 / (1 + math.exp(-found)) - mine) * len(f) ** -0.5)


def draw_the_line(tasks, check, asked, book: steps.Book) -> None:
    """Where between them the line goes: fewest tasks lost and short texts taken, on those that
    were not learnt from."""
    def worth(told, question):
        return float(book.mine[steps.mine_signs(told, question)].sum())

    ours = np.array([worth(*halves(tasks[i]["question"])) for i in check])
    not_ours = np.array([worth(piece, one["question"]) for one in asked[-6000:]
                         for piece in pieces(one["context"], one["question"])])
    # (a sum comes out right half as often as a piece is found, so a text lost costs twice as much)
    line = max(np.arange(-8, 8.5, .5),
               key=lambda at: (ours > at).mean() - 2 * (not_ours > at).mean())
    book.mine[steps.ids(["G0"])] -= line
    print("a task known", round((ours > line).mean(), 3), "a short text taken for one",
          round((not_ours > line).mean(), 3), flush=True)


def pieces(text: str, question: str) -> list[str]:
    """A few lines of the text with two numbers or more in them, as short as a task is."""
    lines = [one for one in re.split(r"(?<=[.!?])\s+|\n+", text) if one]
    chance, found = random.Random(question), []
    for at in chance.sample(range(len(lines)), min(len(lines), 6)):
        piece = " ".join(lines[at:at + chance.randint(1, 4)])
        if len(re.findall(r"\d+", piece)) >= 2:
            found.append(piece)
    return found[:1]


def halves(task: str) -> tuple[str, str]:
    said = [one for one in re.split(r"(?<=[.!?])\s+", task.strip()) if one]
    at = max([i for i, one in enumerate(said) if one.endswith("?")], default=len(said) - 1)
    return " ".join(said[:at] + said[at + 1:]), said[at]


_AT_WORK: dict = {}


def _solve(i: int):
    found = steps.solved(_AT_WORK["read"][i], _AT_WORK["book"])
    return i, found


def marks(which, read, tasks, book: steps.Book, name: str) -> list[tuple[float, bool]]:
    _AT_WORK.update(read=read, book=book)
    with Pool(4) as pool:
        found = dict(pool.map(_solve, which, chunksize=20))
    rows = [(0.0 if (got := found[i]) is None else got.trust, got is not None and near(
        round(got.value, 4), end_of(tasks[i]["answer"])), len(
        _SUM.findall(tasks[i]["answer"]))) for i in which]

    def share(fits) -> str:
        some = [right for _, right, long in rows if fits(long)]
        return f"{100 * sum(some) / max(1, len(some)):.1f}"

    print(name, len(rows), "right", share(lambda n: True), "| 1-2 steps", share(
        lambda n: 0 < n < 3), "| 3", share(lambda n: n == 3), "| 4+", share(lambda n: n > 3),
          flush=True)
    return [(sure, right) for sure, right, _ in rows]


def save(path: str, book: steps.Book, least: float = 0.03) -> None:
    told = {"used": book.used, "trust": book.trust.astype(np.float32),
            "words": np.array(list(book.words)),
            "words_worth": np.array(list(book.words.values()), np.float64)}
    for name in ("unary", "pair", "asked", "enough", "names", "mine"):
        table = np.atleast_2d(getattr(book, name))
        row, at = np.nonzero(np.abs(table) > least)
        scale = float(np.abs(table).max()) / 127
        told |= {f"{name}_rows": len(table), f"{name}_row": row.astype(np.uint8),
                 f"{name}_at": at.astype(np.uint32), f"{name}_scale": scale,
                 f"{name}_worth": np.round(table[row, at] / scale).astype(np.int8)}
    np.savez_compressed(path, **told)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("tasks")
    ask.add_argument("out")
    ask.add_argument("--read", nargs="*", default=[])
    ask.add_argument("--parts", nargs=2, type=float, default=(70, 15))
    ask.add_argument("--passes", type=int, default=5)
    ask.add_argument("--ends", type=int, default=1)
    ask.add_argument("--seed", type=int, default=0)
    ask.add_argument("--exam", action="store_true")
    given = ask.parse_args()
    tasks = told(given.tasks)
    learn, check, exam = parts(tasks, given.parts)
    with Pool(4) as pool:
        read = pool.map(steps.sentences, [one["question"] for one in tasks], chunksize=50)
    book, order = Learnt(), random.Random(given.seed)
    book.book.words.update(number_words(tasks, read, learn))
    print(len(book.book.words), "words are numbers", flush=True)
    starts, ways = {}, {}
    for i in learn:
        if not read[i]:
            continue
        starts[i] = steps.Moment.of(read[i], book.book.words)
        try:
            ways[i] = starts[i], Way(tasks[i]["answer"], starts[i].items)
        except Lost:
            continue
    learn_names(ways, tasks, book)
    lessons = [found for i, (start, way) in ways.items() if way.made and way.last == len(
        way.values) - 1 and near(way.values[-1], end_of(tasks[i]["answer"])) and (
        found := moments_of(start, way, book.book))]
    print(len(lessons), "ways of people,", sum(map(len, lessons)), "moments", flush=True)
    for _ in range(given.passes):
        order.shuffle(lessons)
        for lesson in lessons:
            for seen, right in lesson:
                book.lesson(seen, right)
    open_ = [i for i in starts if 3 <= len(starts[i].items) <= steps._MOST_NUMBERS + 1 and end_of(
        tasks[i]["answer"]) is not None]
    for _ in range(given.ends):
        order.shuffle(open_)
        for i in open_:
            try_it(starts[i], end_of(tasks[i]["answer"]), book)
    asked = [{"question": one["question"], "context": one.get("context") or one.get(
        "passage") or one.get("text") or ""} for path in given.read for one in told(path)
        if one.get("question")]
    if asked:
        learn_mine(tasks, learn, asked, book)
        draw_the_line(tasks, check, asked, book.book)
    # how often he is right, by how sure he is: counted where he was not taught, and never falling
    book.book.trust[:] = (np.arange(BINS) + 0.5) / BINS
    found = marks(check, read, tasks, book.book, "check")
    sure, right = (np.array(one, float) for one in zip(*found, strict=True))
    which = np.minimum((sure * BINS).astype(int), BINS - 1)
    share = np.array([(right[which == n].sum() + 1) / ((which == n).sum() + 8)
                      for n in range(BINS)])
    book.book.trust[:] = np.maximum.accumulate(share)
    print("trust", np.round(book.book.trust, 2).tolist(), flush=True)
    if given.exam:
        marks(exam, read, tasks, book.book, "exam")
    save(given.out, book.book)


if __name__ == "__main__":
    main()
