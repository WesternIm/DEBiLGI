"""A turn with a line of signs in it («Сколько будет 2 + 3?», «x + 2 = 5, чему равен x?»,
«S = v * t. Как найти t?») answered in signs (``DEBILGI_THOUGHT_NUMBERS``).

No word of the question is looked for: the line of signs is told from the words by the signs of
the lesson (``reckoning_signs.txt``), and what is asked by what the line leaves open.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from debilgi.language import thinking
from debilgi.language.same_marks import same_marks
from debilgi.reckoning.asked import lesson_path
from debilgi.reckoning.heaps import Tree
from debilgi.reckoning.signs import NotKnown, Signs

WRITTEN = "written:"
_NAMES = 0x13000  # where the letters that stand for longer names begin
_ANY = "n"  # a row of any length is so long
_PART = re.compile(r"\d+|[^\W\d_]+|\S")
_OPENS, _ENDS = frozenset("«\"'„“"), frozenset("?!.,;:»\"'”…")


def signs() -> Signs | None:
    path = lesson_path().with_name("reckoning_signs.txt")
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
@thinking.aside
def _learnt(path: Path, _changed: int) -> Signs:
    return Signs.learn([line for line in path.read_text(encoding="utf-8").splitlines()
                        if line.strip() and not line.startswith("#")])


def _spelled(text: str) -> str:
    """Signs people write in more ways than one, as the lesson writes them."""
    # («求t», «计算(12»: where words are not set apart, a script with no capitals ends by itself)
    text = "".join(f" {b}" if _bare(a) != _bare(b) and not a.isspace() else b
                   for a, b in zip(" " + text, text, strict=False))
    for said, sign in {"×": "*", "·": "*", "÷": "/", "−": "-", "–": "-"}.items():
        text = text.replace(said, sign)
    return re.sub(r"(?<=[\dxXхХ)])\s*[:](?=\s*\d)", " / ", text)


def _cased(letter: str) -> bool:
    return letter.lower() != letter.upper()


def _bare(sign: str) -> bool:
    return sign.isalpha() and not _cased(sign)


def _named_by_letters(text: str, known: Signs) -> tuple[str, dict[str, str]]:
    """«total = price * count»: a name longer than a letter is one letter to all that follows.
    A word is a name where it stands right by a sign of a line that says what is the same."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    sign = "|".join(map(re.escape, [*known.means, known.same, "(", ")"]))
    names: dict[str, str] = {}
    for line in re.split(r"[.,;?!\n](?!\d)", text):
        if known.same not in line:
            continue
        for word in re.finditer(r"[^\W\d]\w*", line):
            left, right = line[:word.start()], line[word.end():]
            beside = re.search(rf"(?:{sign})\s*$", left) or re.match(rf"\s*(?:{sign})", right)
            hyphened = re.search(r"\w-$", left) or re.match(r"-\w", right)
            plain = all(c.isalpha() or c.isdecimal() or c == "_" for c in word[0])  # (no «x²»)
            if len(word[0]) > 1 and plain and beside and not hyphened and not any(
                    r.is_known and r.part_of_speech == "verb"
                    for r in DEFAULT_MORPHOLOGY.parse_word(word[0])[:1]):
                names.setdefault(word[0], chr(_NAMES + len(names)))
    if not names:
        return text, {}
    lemmas = {_lemma(name): letter for name, letter in names.items()}

    def letter(word: re.Match) -> str:
        return names.get(word[0]) or lemmas.get(_lemma(word[0])) or word[0]

    return re.sub(r"[^\W\d]\w*", letter, text), {b: a for a, b in names.items()}


def _lemma(word: str) -> str:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    readings = DEFAULT_MORPHOLOGY.parse_word(word.casefold())
    return readings[0].lemma if readings else word.casefold()


class PastIt(Exception):
    """A piece of what is written stands right by the signs and was not understood: what is left
    without it is another sum («2.5 * 4» is not «5 * 4»)."""


def lines_of_signs(text: str, known: Signs) -> list[tuple[str, tuple[int, int]]]:
    """The stretches of numbers, letters and known signs, each with a sign in it."""
    marks = {*known.means, known.same, "(", ")"}
    found, run = [], []

    def glued(at: int, to: int) -> bool:
        return at == to and at > 0

    def close(by: str = "") -> None:
        signs = [p for p, *_ in run if p in known.means or p == known.same]
        if signs and any(p.isalnum() for p, *_ in run):
            while run[-1][0] in known.means and by != "glued":
                run.pop()  # («2 + 3 - это сколько?»)
            if run[0][0] in known.means or by == "glued":
                raise PastIt(run[0][0])
            if len(run) > 2 or len(run) > 1 and run[-1][0] == known.same:
                found.append((" ".join(p for p, *_ in run), (run[0][1], run[-1][2])))
        run.clear()

    before = ("", 0, 0, False)
    for part in _PART.finditer(text):
        word, (start, stop) = part.group(), part.span()
        ours = word in marks or word.isdecimal() or len(word) == 1 and word.isalpha()
        touch = glued(before[2], start)
        if ours and word.isalnum() and run and run[-1][0].isalnum():
            if touch or word.isdecimal() and run[-1][0].isdecimal():
                raise PastIt(word)  # («2x», «1 000»)
            formula = any(not p.isalnum() for p, *_ in run)  # (a letter by itself is none)
            told = text[stop:].lstrip().startswith(known.same)
            if formula and word.isalpha() and not told and not _small_word(word):
                raise PastIt(word)  # («t = 2 ч»)
            close()  # («m = 5 и a = 10»)
        if ours:
            if touch and not before[3] and before[0] not in _OPENS and not _ends(
                    text, before[1]):
                raise PastIt(before[0])
            run.append((word, start, stop))
        elif unicodedata.category(word[0]) == "Sm":
            raise PastIt(word)  # («a > 5»: a sign that was not taught)
        else:
            ends = _ends(text, start)
            close("glued" if touch and before[3] and not ends else "")
        before = (word, start, stop, ours)
    close()
    return found


def _ends(text: str, at: int) -> bool:
    """Whether what stands here closes what was said, and is no part of a number («2,5»)."""
    return text[at] in _ENDS and not (
        text[at - 1:at].isdecimal() and text[at + 1:at + 2].isdecimal())


def answered(text: str, *, receipt=None) -> str | None:
    """What a line of signs in the turn leaves open, in signs."""
    text = same_marks(text)
    if "?" not in text or (known := signs()) is None or not known.same:
        return None
    text = _spelled(text)
    if (row := long_row(text, known)) is not None:
        if receipt is not None:
            # This result extrapolates an underlying sequence. Even where a
            # sum was proved for that sequence, choosing the sequence itself
            # is a hypothesis about the finite observed terms.
            receipt["status"] = "extrapolated" if row else "missing"
        return row or None
    text, names = _named_by_letters(text, known)
    said = _worked_out(text, known, receipt=receipt)
    if receipt is not None and not said:
        receipt["status"] = "missing"
    return said and "".join(names.get(sign, sign) for sign in said)


def recalled(text: str, before: Iterable[str]) -> str | None:
    """The same with what was written ``before`` (the oldest first): «S = v * t» of last week,
    «v = 5» of this morning, and now «t = 3. Чему равно S?». Of two lines that say what one name is
    the later one counts. Whether an amount is asked is told by the words around the name
    (``abilities``)."""
    from debilgi.reckoning import abilities

    if "?" not in (text := same_marks(text)) or (known := signs()) is None or not known.same:
        return None
    prior = _statements(before, known)
    own = _statements([text], known)
    question = " ".join(part.strip() for part in re.split(r"(?<=[!?;\n])|(?<=[.,])(?!\d)", text)
                        if known.same not in part)
    wanted = _names_in(question)
    asked = wanted & {n for one in (*own, *prior) for n in _names_in(one)}
    if len(asked) != 1 or not abilities.asks_worth(question, asked):
        return None
    said = [*prior, *own]
    # A coefficient belongs to the equation, including in a previous turn.
    # The sign reader handles bare assignments, the fraction reader implicit products.
    relevant = next((one for one in reversed(said) if asked & _names_in(one)), None)
    if relevant and _coefficient(relevant.partition(known.same)[0]) == 0:
        from debilgi.reckoning import shares

        return shares.answered(f"{relevant}. {question.strip()}")
    if (since := _step_by_step(said, known)) != said:
        return answered(". ".join([*_bearing_on(since, asked), question.rstrip(" ,.?") + "?"])) or (
            f"{next(iter(asked))} {known.same} ?")  # (a step it can not go: not known, and no sum)
    # (what a name is by a number and what it is by others may both be needed, to turn the one
    # round for another; where they do not agree, only the later one)
    for both in (False, True):
        if found := _with_told(own, prior, question, *asked, wanted, known, both):
            return found
    return None


def _step_by_step(said: list[str], known: Signs) -> list[str]:
    """«a = 5», «a = a + 3»: told of before, it cannot be itself and three more, so it is what it
    was and three more, and is so from then on. What was said by it earlier was said of what it
    was. («x = 2 * x - 4» alone is told of one that is found.)"""
    held: list[str] = []
    for one in said:
        name, (_, _, how) = _says_of(one, known), one.partition(known.same)
        if name == one or name not in _names_in(how) or not any(
                name in _names_in(was) for was in held):
            held.append(one)
            continue
        found = next((h for h in reversed(held) if _says_of(h, known) == name and _is_number(h)),
                     None) or answered(". ".join([*_bearing_on(held, {name}), f"{name}?"]))
        was = found and found.partition(known.same)[2].strip()
        if not was or "?" in was:  # (not known what it was, nor then what it is)
            held = [h for h in held if name not in _names_in(h)]
            continue

        def as_it_was(text: str, name=name, was=was) -> str:
            return re.sub(r"[^\W\d]\w*", lambda w: (
                was if was.isdecimal() else f"({was})") if name in _names_in(w[0]) else w[0], text)

        held = [as_it_was(h) for h in held if _says_of(h, known) != name]
        held.append(f"{name} {known.same}{as_it_was(how)}")
    return held


def _bearing_on(said: list[str], names: set[str]) -> list[str]:
    """Those of them that say something of these, and of what these are said by."""
    reach, used = set(names), []
    while more := [one for one in said if one not in used and _names_in(one) & reach]:
        used += more
        reach |= {n for one in more for n in _names_in(one)}
    return [one for one in said if one in used]


def _with_told(own, before, question, name, wanted, known: Signs, both: bool) -> str | None:
    def said_of(one: str) -> tuple:
        return _says_of(one, known), both and _is_number(one)

    said, told = {said_of(one) for one in own}, []
    for one in reversed(before):
        if said_of(one) not in said:
            said.add(said_of(one))
            told.append(one)
    reach, used = set().union(*map(_names_in, own), wanted), []
    while more := [one for one in told if one not in used and _names_in(one) & reach]:
        used += more
        reach |= {n for one in more for n in _names_in(one)}
    for one in used:  # («цена = 5», and just that is asked)
        if _says_of(one, known) == name and _is_number(one):
            return one
    return answered(". ".join([*reversed(used), *own, question.rstrip(" ,.?") + "?"])) if (
        used) else None


def _is_number(statement: str) -> bool:
    # (and not «y = x + 3», that ends in one)
    return re.fullmatch(r"\s*[^\W\d]\w*\s*[^\w\s]\s*\d+\s*", statement) is not None


def _coefficient(left: str) -> int | None:
    """Keep the whole numeric token, including grouped digits and decimals."""
    if any(c.isdigit() for c in left):
        from debilgi.reckoning import shares

        tokens = shares.tokens(left)
        if (len(tokens) >= 2 and tokens[-1].kind == "word" and len(tokens[-1].text) == 1
                and tokens[-2].kind == "num" and tokens[-2].text[0].isdigit()):
            return tokens[-2].start
    return None


def _statements(lines: Iterable[str], known: Signs) -> list[str]:
    """What the lines say to be the same, one by one."""
    found = []
    for line in lines:
        for part in re.split(r"[;!?\n]|[.,](?!\d)", same_marks(line)):
            if part.count(known.same) == 1 and _names_in(part):
                left = part.split(known.same)[0]
                if not any(sign in left for sign in known.means) and (
                        name := re.search(r"[^\W\d]\w*\s*$", left)):
                    start = _coefficient(left)
                    part = part[name.start() if start is None else start:]  # («если путь = 60»)
                found.append(part.strip())
    return found


def _says_of(statement: str, known: Signs) -> str:
    """The name it says the worth of, or the whole of it («x + 2 = 5»)."""
    left = statement.split(known.same)[0].strip()
    return next(iter(_names_in(left))) if re.fullmatch(r"[^\W\d]\w*", left) else statement


def _names_in(text: str) -> set[str]:
    return {w if len(w) == 1 else _lemma(w) for w in re.findall(r"[^\W\d]\w*", text)}


def _worked_out(text: str, known: Signs, *, receipt=None) -> str | None:
    try:
        lines = lines_of_signs(text, known)
        for _, (start, stop) in lines if len(lines) > 1 else ():
            if text[start:stop][-1:].isdecimal() and not _stands_alone(text[stop:], 0):
                return None  # («v = 5 км, t = 30 минут»: numbers of things, not alone)
    except PastIt:
        return None
    if not lines:
        return None
    around = _around(text, [at for _, at in lines])
    told = {p for line, _ in lines for p in line.split() if p.isalpha()}
    try:
        if told:
            result = _of_letters(known, [line for line, _ in lines], told, around)
            if receipt is not None:
                # A symbolic rearrangement does not yet certify admissibility
                # of its domain, inverse uniqueness or missing guards.
                receipt["status"] = "symbolic_transform" if result else "missing"
            return result
        if len(lines) != 1 or re.search(r"\d", around):
            return None
        line, (start, stop) = lines[0]
        rest = re.findall(r"[^\W\d_]+", around.casefold())
        if re.fullmatch(r"\d+-\d+", text[start:stop]) and rest and not any(map(_asks, rest)):
            return None  # («9-5 работаешь?»: from nine to five)
        if not (_stands_alone(text[:start], -1) and _stands_alone(text[stop:], 0)) or (
                _goes_on(text[stop:])):
            return None
        said = line.split(f" {known.same} ")[0]  # («2 + 2 = 5?»: it is what it is)
        found = known.reckon(said)
    except NotKnown:
        return None
    if found is None:
        return None
    said = said.removesuffix(known.same).strip().replace("( ", "(").replace(" )", ")")
    if receipt is not None:
        receipt.update(status="ready", expression=said, value=str(found))
    return f"{said} {known.same} {found}"


def long_row(text: str, known: Signs) -> str | None:
    """«1 + 2 + 3 + … + 100», «1 + 2 + 3 + 4 и так до ста», a hundred numbers written out: a row,
    done by a short way where one is found. ``""``: a row, but how it goes on is not known."""
    from debilgi.reckoning import rows

    row = _row(text, known)
    if not row:
        return row
    terms, last, one = row
    whole = rows.whole_row(terms, last, known.means[one])
    if whole is None:
        return "" if last is not None else None
    said = f" {one} ".join([*map(str, terms[:3]), "…", str(terms[-1] if last is None else last)])
    way = "" if whole.way is None else f" {known.same} " + known.say(whole.way.with_names(
        {name: Tree(str(many)) for name, many in whole.given}))
    return f"{said}{way} {known.same} {whole.whole}"


def why(said: str) -> str | None:
    """Why what was said of a row is so, in signs, where the bot has a proof of it: what a row of
    any length comes to, that it is so for one, and that one more adds just that one."""
    from debilgi.reckoning import rows

    if (known := signs()) is None or not known.same:
        return None
    row = _row(said.split(f" {known.same} ")[0], known)
    if not row or (found := rows.whole_row(*row[:2], known.means[row[2]])) is None or (
            told := rows.why(found, row[0], _ANY)) is None:
        return None
    (terms, _, one), (last, same) = row, told
    end = known.say(last) if last.way is None else f"({known.say(last)})"
    long = f" {one} ".join([*map(str, terms[:3]), "…", end])
    return "; ".join(f"{a} {known.same} {b}" for a, b in (
        (long, known.say(found.way.with_names(
            {"many": Tree(_ANY), "first": Tree(str(terms[0])), "last": last}))),
        *((known.say(left), known.say(right)) for left, right in same)))


def _row(text: str, known: Signs) -> tuple[list[int], int | None, str] | str | None:
    """The first ones of a written row, the last one if it is told, and its sign."""
    from debilgi.reckoning import rows

    sign = "|".join(map(re.escape, known.means))
    found = re.search(rf"(?<![\w.,/^)])\d+(?:\s*(?:{sign})\s*\d+)+(?![\w(]|[.,]\d)", text)
    if found is None:
        return None
    signs_in = set(re.findall(sign, found[0]))
    terms = [int(n) for n in re.findall(r"\d+", found[0])]
    rest, last = text[found.end():], None
    if gap := re.match(rf"\s*({sign})\s*(?:\.{{2,}}|…)\s*({sign})\s*(\d+)(?![\w(]|[.,]\d)", rest):
        signs_in |= {gap[1], gap[2]}
        last, rest = int(gap[3]), rest[gap.end():]
    elif more := re.match(r"(?i)\s*,?\s*(?:\.{2,}|…|и\s)(?:[^\W\d_]+\s+)*?до\s+(\w+)", rest):
        # («и так до ста»: the last one is a hundred)
        last, rest = _named(more[1]), rest[more.end():]
        if last is None:
            return ""
    elif len(terms) < rows.LONG:
        return None
    if len(signs_in) != 1 or _goes_on(rest) or not (
            _stands_alone(text[:found.start()], -1) and _stands_alone(rest, 0)) or re.search(
                r"\d", text[:found.start()] + rest):
        return ""
    return terms, last, signs_in.pop()


def _named(word: str) -> int | None:
    """«ста» is a hundred: how the lesson names the numbers."""
    from debilgi.reckoning.asked import lesson
    from debilgi.reckoning.hearing import _number

    if word.isdecimal():
        return int(word)
    return None if (known := lesson()) is None else _number(word, known.numbers)


def _around(text: str, taken) -> str:
    """The words of the turn outside its lines of signs."""
    for start, stop in taken:
        text = text[:start] + " " * (stop - start) + text[stop:]
    return text


def _goes_on(after: str) -> bool:
    """«1 + 2 + 3 и так до ста»: more is said of the sum behind it than was understood."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    rest = re.split(r"[.!?]", after, maxsplit=1)[0]
    return "…" in after or bool(re.match(r"(?i)\s*,?\s*и\s", after)) or any(
        r.part_of_speech in {"preposition", "number"} and not _asks(word)
        for word in re.findall(r"[^\W\d_]+", rest.casefold())
        for r in DEFAULT_MORPHOLOGY.parse_word(word)[:1])


def _stands_alone(side: str, at: int) -> bool:
    """Whether the word next to a sum leaves it as it is: «сколько будет 5 + 8» does, «минус
    5 + 8», «корень из 9 + 16» and «2 + 3 миллиона» are of something more."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    words = re.findall(r"[^\W\d_]+|[^\w\s]", side)
    if not words or not words[at].isalpha():
        return True
    word = words[at].casefold()
    readings = DEFAULT_MORPHOLOGY.parse_word(word)
    if len(word) == 1 and readings[0].part_of_speech == "conjunction":
        return True  # («m = 5 и a = 10»)
    return _asks(word) or not (any(r.part_of_speech == "noun" for r in readings) or any(
        r.part_of_speech in {"adjective", "number", "preposition"} for r in readings[:1]))


def _small_word(letter: str) -> bool:
    """«в», «и», «с»: a letter that is a word too."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return any(r.is_known and r.part_of_speech in {"preposition", "conjunction"}
               for r in DEFAULT_MORPHOLOGY.parse_word(letter.casefold()))


def _of_letters(known: Signs, lines: list[str], letters: set[str], around: str) -> str | None:
    """What a letter is: turned out of the formula, or worked out where the others are given
    («F = m * a. m = 5, a = 10»)."""
    if len(lines) == 1:
        line, held = lines[0], {p for p in lines[0].split() if p.isalpha()}
        if len(held) == 1:
            _asked_for(around, letters)  # («m = 5. Чему равно F?»: not of this one)
            found = known.reckon(line)
            return None if found is None else f"{held.pop()} {known.same} {found}"
        asked = _asked_for(around, letters)
        if asked and line.startswith(f"{asked} {known.same} "):
            # it says how to find it; asked how many it is, there is more to be told
            return line if _asks_how(around) else _missing(known, [line], {asked})
        return known.turned(line, asked) if asked else None
    asked = _asked_for(around, letters)
    given: dict[str, int] = {}
    told, left = set(), list(lines)
    while left:
        # one that has all but one of its letters told gives that one, and so on down the line
        for line in left:
            free = {p for p in line.split() if p.isalpha() and p not in given}
            if len(free) < 2:
                break
        else:
            break
        left.remove(line)
        whole = " ".join(str(given.get(p, p)) for p in line.split())
        if not free:
            one, _, other = whole.partition(f" {known.same} ")
            if not other or known.reckon(one) != known.reckon(other):
                return None  # («x = 5. x = 6»: it cannot be both)
            continue
        if (many := known.reckon(whole)) is None:
            return None
        given[name := free.pop()] = many
        if line == whole and line.startswith(f"{name} {known.same} "):
            told.add(name)
    worked = set(given) - told
    asked = asked or (next(iter(worked)) if len(worked) == 1 else None)
    if asked and asked not in given and not _asks_how(around):
        return _missing(known, left, {asked, *given})
    return f"{asked} {known.same} {given[asked]}" if asked in worked else None


def _missing(known: Signs, lines: list[str], had: set[str]) -> str | None:
    """«z = a + b, чему равно z?» → «a = ?, b = ?»: the letters it would have to be told, but for
    those that a line gives by others."""
    given = had | {line.split()[0] for line in lines if line.split()[1] == known.same}
    free = [p for line in lines for p in line.split() if p.isalpha() and p not in given]
    return ", ".join(f"{one} {known.same} ?" for one in dict.fromkeys(free)) or None


def _asked_for(around: str, letters: set[str]) -> str | None:
    """The letter of the formula that the words ask for: «как найти б в этой формуле?»."""

    def names(word: str) -> str | None:
        if word in letters:
            return word
        alike = [x for x in letters if x.casefold() == word.casefold()]
        return alike[0] if len(alike) == 1 else None

    apart = {n for w in re.findall(r"(?<!\w)[^\W\d_](?!\w)", around) if (n := names(w))}
    if len(apart) > 1:  # (a letter that is a word too is taken for the word)
        apart = {n for n in apart if not _small_word(n)}
    if not apart and any(_cased(w) and not _small_word(w)
                         for w in re.findall(r"(?<!\w)[^\W\d_](?!\w)", around)):
        raise NotKnown(around)  # («чему равно d?»: of that one nothing was told)
    return apart.pop() if len(apart) == 1 else None


def _asks_how(around: str) -> bool:
    """«как найти S?» asks for the way, «чему равно S?» for how many it is."""
    return "как" in re.findall(r"[^\W\d_]+", around.casefold())


def _asks(word: str) -> bool:
    from debilgi.language.structured_utterance import role

    return role(word) == "question"


def as_answer(said: str):
    """The answer as a thought: what is written stands for itself."""
    from debilgi.language.productive_nlg import (
        ClauseThought,
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
    )

    return ClauseThought(
        ConceptLexeme("быть", "быть", "verb", (("tense", "present"),)),
        (SemanticDependency("subject", ConceptArgument(ConceptLexeme(said, said, "as_said"))),),
        predicate_class="copular", clause_kind="statement", confidence=1.0,
        evidence=(WRITTEN + said,))
