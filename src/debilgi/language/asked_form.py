"""What of a found line is asked for: it stands there in the form the question asks for it in
(``DEBILGI_THOUGHT_LOOSE``).

«Кто собирался в Виттенберге?», «Студенты заполоняли Виттенберг …»: the question names no one, and
in the line one thing in the form «кто» has is not named in the question. «Какое ущелье …?»: the
gorge of the line, with what it is called there. Where two things stand so, none is told. The line
was not understood, so what is found is a guess and is said together with the line itself.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]\w*(?:[-’'+][^\W_]+)*|[^\w\s]")
_AFTER = 4  # so many words at most say more of a thing after it
_JOIN = frozenset({"и", "или"})
_LIKELY = 0.08


@lru_cache(maxsize=32768)
def _reads(word: str) -> tuple:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return tuple(r for r in DEFAULT_MORPHOLOGY.parse_word(word)
                 if r.score >= _LIKELY or r.grammemes & {"Name", "Surn", "Geox"})


def _is(word: str, *parts: str) -> bool:
    reads = _reads(word)
    return bool(reads) and reads[0].part_of_speech in parts


def _cases(word: str, *parts: str) -> set:
    return {(r.case, r.number) for r in _reads(word) if r.part_of_speech in parts and r.case}


def _tells(word: str) -> bool:
    """«этот», «свой», «такой» say nothing of what the thing is."""
    from debilgi.language.pointed import _lemma

    return word[0].isalnum() and _lemma(word.casefold())[1]


def _large(word: str) -> bool:
    return word[:1].isupper()


class _Thing:
    """A thing of the line with all that says what it is: words from ``a`` to ``b``."""

    def __init__(self, a: int, b: int, head: int, cases: set, before: str | None) -> None:
        self.a, self.b, self.head, self.cases, self.before = a, b, head, cases, before


def _things(words: list[str]) -> list[_Thing]:
    found, i, size = [], 0, len(words)
    while i < size:
        a, cases = i, None
        while i < size and words[i][0].isalpha() and _is(words[i], "adjective", "participle") and (
                own := _cases(words[i], "adjective", "participle")):
            if i + 1 < size and not words[i + 1][0].isalnum():
                break
            cases = own if cases is None else cases & own
            i += 1
        if i >= size or not words[i][0].isalpha() or not (
                own := _cases(words[i], "noun")) or not (
                _is(words[i], "noun") or _large(words[i]) and i):
            i = max(i, a) + 1 if i == a else i
            continue
        if cases is not None and not cases & own:
            a = i  # («определяющим требования»: they do not go together)
        cases = own if a == i or cases is None else cases & own
        head, i = i, i + 1
        # («ущелье Рейна», «племя конгратов», «Джозеф Стиглиц», «Башня Магдалены»)
        while i < size and i - head <= _AFTER and words[i][0].isalpha():
            j = i
            while j < size and _is(words[j], "adjective", "participle") and "genitive" in {
                    c for c, _ in _cases(words[j], "adjective", "participle")}:
                j += 1
            if j < size and words[j][0].isalpha() and (
                    _is(words[j], "noun") or _large(words[j])) and (
                    "genitive" in {c for c, _ in _cases(words[j], "noun")}
                    or _large(words[j]) and j == i):
                i = j + 1
                continue
            break
        while i < size and words[i][0].isdigit() and re.match("[A-Za-z]", words[i - 1]):
            i += 1  # («Eurobird 1»)
        before = words[a - 1].casefold() if a and _is(words[a - 1], "preposition") else None
        found.append(_Thing(a, i, head, cases, before))
    return found


def _done_or_doing(words: list[str], at: int) -> set[str]:
    """«Что протекает между …?» asks who does it, «Что представил Стиглиц?», «Что назвали …?»
    what it is done to: by the one the question names, or by a doing nobody is named for."""
    doing = next((r for w in words[at + 1:] for r in _reads(w.casefold())[:1]
                  if r.part_of_speech == "verb" and "VERB" in r.grammemes), None)
    named = any(_is(w, "noun", "pronoun") and {c for c, _ in _cases(w, "noun", "pronoun")} & {
        "nominative"} and not (n and _is(words[n - 1], "preposition"))
        and not (doing is not None and doing.number and doing.number not in {
            m for c, m in _cases(w, "noun", "pronoun") if c == "nominative"})
        for n, w in enumerate(words) if n > at)
    if doing is None:
        return {"nominative", "accusative"}
    return {"accusative"} if named or doing.number == "plural" else {"nominative"}


def _asks(words: list[str]):
    """(preposition, the word that asks, the thing it asks of or ``None``, its cases, numbers)."""
    for i, word in enumerate(words[:6]):
        low = word.casefold()
        reads = _reads(low)
        if not reads or not any({"Ques", "Apro"} & set(r.grammemes) or r.lemma in {
                "кто", "что"} for r in reads):
            continue
        before = words[i - 1].casefold() if i and _is(words[i - 1], "preposition") else None
        if before is None and i and not _is(words[i - 1], "conjunction", "particle"):
            return None  # («Подтверждения чего …?»: it is asked of the word before)
        lemma = next((r.lemma for r in reads if r.part_of_speech != "conjunction"), low)
        if lemma in {"кто", "что"}:
            cases = {r.case for r in reads if r.case and (before or r.case != "prepositional")}
            if not cases and low == "что":  # (which it is hardly ever, the dictionary says)
                cases = {"accusative"} if before else _done_or_doing(words, i)
            return before, lemma, None, cases, None
        if lemma in {"какой", "который", "каков"}:
            j = i + 1
            while j < len(words) and (_is(words[j], "adjective", "participle") or any(
                    "NUMR" in r.grammemes for r in _reads(words[j]))):
                j += 1
            of = words[j] if j < len(words) and _is(words[j], "noun") else None
            if of is None and lemma == "каков":  # («Какова была репутация Теслы …?»)
                of = next((w for w in words[i + 1:] if "nominative" in {
                    c for c, _ in _cases(w, "noun")} and _is(w, "noun")), None)
            own = _cases(of or low, "noun", "adjective")
            number = {n for _, n in own & _cases(low, "adjective") or own}
            return (before, "какой", of, set(), number) if of else None
        return None
    return None


def _called(words: list[str], thing: _Thing) -> str | None:
    """How the thing is called when named alone («проприетарную систему OpenTV» → «проприетарная
    система OpenTV»); ``None`` where some word of it has no such form."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    noun = next((r for r in _reads(words[thing.head]) if r.part_of_speech == "noun" and (
        r.case, r.number) in thing.cases), None)
    if noun is None or noun.number is None:
        return None
    named = []
    for word in words[thing.a:thing.head + 1]:
        own = noun if word is words[thing.head] else next((
            r for r in _reads(word) if r.part_of_speech in {"adjective", "participle"}
            and (r.case, r.number) in thing.cases), None)
        if own is None:
            return None
        form = DEFAULT_MORPHOLOGY.inflect(own.lemma, case="nominative", number=noun.number, **(
            {"gender": noun.gender} if own is not noun and noun.gender
            and noun.number == "singular" else {}))
        if form is None:
            return None
        named.append(form[:1].upper() + form[1:] if word[0].isupper() else form)
    return " ".join(named)


def _may_be_who(word: str, cases: set) -> bool:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    return not DEFAULT_MORPHOLOGY.knows(word) or any(
        r.part_of_speech == "noun" and r.case in cases and (
            "anim" in r.grammemes or r.grammemes & {"Name", "Surn", "Orgn", "Geox"})
        for r in _reads(word))


def _same_doing(question: str, line: str) -> bool:
    """The deed asked of is told in the line («Что произошло?» asks for a deed, not for a thing)."""
    from debilgi.language.pointed import _in_it, _lemma

    deeds = [Counter({_lemma(w.casefold())[0]: 1}) for w in _TOKEN.findall(question)
             if _is(w.casefold(), "verb") and {"VERB", "INFN"} & set(
                 _reads(w.casefold())[0].grammemes)]
    told = [_lemma(w.casefold())[0] for w in _TOKEN.findall(line) if w[0].isalpha()]
    return bool(deeds) and all(any(_in_it(w, d) > 0 for w in told) for d in deeds[:1])


def undergone(question: str, line: str) -> bool:
    """The deed asked of is told in the line of the one it was done to («была похищена»)."""
    asked = {r.lemma for w in _TOKEN.findall(question) for r in _reads(w.casefold())[:1]
             if r.part_of_speech == "verb" and "VERB" in r.grammemes}
    return any({"PRTS", "pssv"} <= set(r.grammemes) and r.lemma in asked
               for w in _TOKEN.findall(line) for r in _reads(w.casefold())[:1])


def told(question: str, line: str) -> str | None:
    """The words of the line that stand in the form asked for, when only one thing does."""
    from debilgi.language.pointed import _in_it, _lemma, by_the_part, words_of

    asks = _asks(_TOKEN.findall(question))
    if asks is None:
        return None
    before, what, of, cases, numbers = asks
    if "не" in question.casefold().split():
        return None  # («Чем не являются …?»: much is not there)
    line = re.sub(r"\[[^\]]*\]", " ", line)
    spans = [m.span() for m in _TOKEN.finditer(line)]
    words = [line[a:b] for a, b in spans]
    asked = Counter(words_of(question))
    said = [w[0].isalnum() and _in_it(_lemma(w.casefold())[0], asked) > 0 for w in words]
    things = _things(words)

    def text(a: int, b: int) -> str:
        return line[spans[a][0]:spans[b - 1][1]]

    def more(thing: _Thing) -> str:
        return " " + text(thing.head + 1, thing.b) if thing.b > thing.head + 1 else ""

    if what == "кто" and re.match(r"(?i)\W*кто\s+так\w+\s", question):
        # («Кто такой Стиглиц?», «экономист Джозеф Стиглиц»: what stands before the name)
        named = [t for t in things if t.b > t.head + 1 and not said[t.head] and all(
            said[k] and _large(words[k]) for k in range(t.head + 1, t.b)) and not any(
            r.grammemes & {"Name", "Surn", "Patr", "Geox"} for r in _reads(words[t.head]))]
        called = {_called(words, t).casefold() if _called(words, t) else None for t in named}
        return called.pop() if len(called) == 1 else None
    if of is not None:
        kind = _lemma(of.casefold())[0]
        own = {text(t.a, t.b).casefold(): t for t in things
               if _lemma(words[t.head].casefold())[0] == kind and (
                   {n for _, n in t.cases} & numbers) and any(
                   not said[k] and _tells(words[k]) for k in range(t.a, t.b))
               and not (t.b == t.head + 1 and any(  # («самый большой город»: which one?)
                   _lemma(words[k].casefold())[0] == "самый" for k in range(t.a, t.b)))}
        if len(own) == 1:
            thing = next(iter(own.values()))
            if before and thing.before != before and "nominative" not in {
                    c for c, _ in thing.cases}:
                return None  # («между какими …» is not asked of «соединений свинца»)
            if before is None and "nominative" not in {c for c, _ in thing.cases} and (
                    name := _called(words, thing)) is not None:
                return name + more(thing)
            return (f"{thing.before} " if before and thing.before == before else "") + text(
                thing.a, thing.b)
        if before and not own and _same_doing(question, line):
            # («В какой организации он должен зарегистрироваться?»: the only place told of there)
            fit = [t for t in things if t.before == before and not any(
                said[k] for k in range(t.a, t.b))]
            near = by_the_part(question, line, [spans[t.head][0] for t in fit], of_all=True) if (
                fit) else None
            if near is not None:
                return f"{before} {text(fit[near].a, fit[near].b)}"
        return None
    by = False
    if undergone(question, line):
        # («Кто похитил Аню?», «Аня была похищена разбойниками»: who did it stands as the tool)
        if cases <= {"nominative"}:
            cases, by = {"instrumental"}, True
        elif before is None and "accusative" in cases:
            cases = {"nominative"}
    fit = [t for t in things if not any(said[k] for k in range(t.a, t.b))
           and {c for c, _ in t.cases} & cases]
    if what == "кто":  # («Кого назначил …?» is not «политику своего отца»)
        fit = [t for t in fit if _may_be_who(words[t.head], cases)]
    # («к увеличению посёлков и обезлесению»: both, with one word before them)
    one = [t for t in fit if t.before == before and not (
        before is None and t.a and words[t.a - 1].casefold() in _JOIN)]
    if what == "что" and not before and one and cases <= {"nominative", "accusative"}:
        if not _same_doing(question, line):
            return None
        near = by_the_part(question, line, [spans[t.head][0] for t in one], of_all=True)
        one = [] if near is None else [one[near]]
    if len({text(t.a, t.b).casefold() for t in one}) != 1:
        return None
    upto = one[0].b
    for t in fit:
        if t.a == upto + 1 and words[upto].casefold() in _JOIN and t.before is None:
            upto = t.b
    if by and upto == one[0].b and (
            name := _called(words, one[0])) is not None:
        return name + more(one[0])  # («разбойниками» did it: «разбойники»)
    return (f"{before} " if before else "") + text(one[0].a, upto)


__all__ = ["told", "undergone"]
