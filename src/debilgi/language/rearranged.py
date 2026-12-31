"""The same line in the order people mostly say it in (``DEBILGI_THOUGHT_LOOSE``).

Words move freely as long as their forms tell who is who: «Детей у Оли двое», «Петя, конечно,
дома», «Нам денег не хватает». A line that is not understood is tried in such other orders, each
of which says the very same, and the reading has to come out of one of them whole. Where the forms
do not tell («Мать дочь любит»), nothing is moved: there the order was all there is to go by.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import replace

from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import ClauseThought, ConceptLexeme

_WORD = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+(?:-[^\W\d_]+)*")
_LONGEST = 12
_LISTED = re.compile(r"\s*,\s*(?:но|а также|и)\s+|\s*,\s*|\s+(?:и|но)\s+")
# (how near, or how much it seems to the speaker; how many there are stays the same)
_SEEMS = frozenset({"уже", "ещё", "еще", "всего", "только", "лишь", "целых", "аж"})
_MANY = frozenset({"много", "мало", "немного", "немало", "несколько", "больше", "меньше",
                   "достаточно", "полно"})
_BE = frozenset({"был", "была", "было", "были", "будет", "будут"})
# (thrown in, with nothing told by them; one word of the kind the dictionary marks so itself)
_BY_THE_WAY = re.compile(
    r"\s*(?:^|,)\s*(?:как правило|к (?:счастью|сожалению|слову|тому же)|по крайней мере|"
    r"на самом деле|в частности|кроме того|таким образом|в конце концов|вместе с тем|"
    r"в свою очередь|между прочим|прежде всего)\s*,\s*", re.I)


def read(text: str, reader: Callable[[str], tuple[ClauseThought, ...]]
         ) -> tuple[ClauseThought, ...]:
    """What the line tells, said in another order; nothing where no order is understood."""
    line = text.strip()
    if len(line) > 160 or re.search(r"[.!?…;:()\"«»]\s*\S", line):
        return ()
    if len(_WORD.findall(line)) > _LONGEST:
        return ()
    for other in _orders(line):
        if told := reader(other):
            return told
    return _one_of_them(line, reader) or _with_what(line, reader) or _for_a_time(
        line, reader) or _what_they_do(line, reader)


def _end(line: str) -> tuple[str, str]:
    said = line.rstrip(" .!?")
    return said, line[len(said):].strip() or "."


def _large(said: str) -> str:
    return said[:1].upper() + said[1:]


def _reads(word: str) -> tuple:
    return DEFAULT_MORPHOLOGY.parse_word(word.casefold())


def _orders(line: str) -> Iterator[str]:
    said, end = _end(line)
    # «Петя, конечно, дома»: what is only put in by the way opens the line
    for put in re.finditer(r"\s*,\s*([^\W\d_]+(?:\s+же)?)\s*(?:,|$)", said):
        if put.start() and any("Prnt" in r.grammemes for r in _reads(put[1].split()[0])):
            rest = f"{said[:put.start()]} {said[put.end():].lstrip()}".strip()
            yield f"{_large(put[1])}, {small_start(rest)}{end}"
            if not _maybe(put[1]):
                yield _large(rest) + end
    # «Кисти, как правило, не применяются»
    if (plain := _BY_THE_WAY.sub(" ", said).strip()) != said:
        yield _large(plain) + end
    # (the first may come to stand inside: «осталось мало сиропа»)
    words = small_start(said).split()
    small = [w.casefold() for w in words]
    if any("," in w for w in words):
        return
    # «Оле уже 7 лет», «Анне было всего 27 лет»
    plain = [w for i, w in enumerate(words) if not (small[i] in _SEEMS and i + 1 < len(words) and (
        words[i + 1][:1].isdigit() or _counts(small[i + 1])))]
    # «Всего у неё 7 марок», «Сколько марок всего у двоих»: all of them together, and as many
    if "всего" in small[:2] and any(w == "сколько" or w[:1].isdigit() or _counts(w) for w in small):
        plain = [w for i, w in enumerate(plain) if i > 1 or w.casefold() != "всего"]
    if plain != words:
        yield _large(" ".join(plain)) + end
    # «Детей у Оли двое», «Сиропа осталось мало»: how many goes before what is counted
    if len(plain) > 1 and _counts(last := plain[-1].casefold()):
        for i, word in enumerate(plain[:-1]):
            if (not i or not _is(plain[i - 1], "preposition")) and _only_of(word, last):
                rest = [*plain[:i], last, *plain[i:-1]]
                yield _large(" ".join(rest)) + end
    yield from (_large(other) + end for other in _many_done(plain))
    yield from (_large(other) + end for other in _doer_first(words, small))
    # «Стало меньше очередей»: what there is less of goes first
    if len(words) == 3 and _is(words[0], "verb") and small[1] in {"больше", "меньше"} and (
            _only_of(words[2], small[1])):
        yield _large(f"{words[2]} {small[0]} {small[1]}") + end
    # «Нам денег не хватает»: the doing before what its forms tell apart
    at = next((i for i in range(len(words) - 1, 0, -1) if (r := _reads(small[i])) and (
        r[0].part_of_speech == "verb" and "INFN" not in r[0].grammemes)), None)
    if at is not None and at == len(words) - 1:
        start = at - (small[at - 1] == "не")
        doing = words[start:]
        for i in range(start - 1, -1, -1):
            if _may_do(small[i]) or _is(words[i], "conjunction"):
                break
            if not i or not (_is(words[i - 1], "preposition") or _is(words[i - 1], "adjective")):
                yield _large(" ".join([*words[:i], *doing, *words[i:start]])) + end


def _many_done(words: list[str]) -> Iterator[str]:
    """«Сколько карт он получил», «5 карт Вася получил»: the doing before the one who does it,
    where what is counted stands first and is no doer itself."""
    small = [w.casefold() for w in words]
    if len(words) < 4 or not (small[0] == "сколько" or small[0][:1].isdigit() or _counts(small[0])):
        return
    thing = next((i for i in range(1, len(words)) if not _is(small[i], "adjective")), 0)
    if not thing or not any(r.case == "genitive" and r.part_of_speech == "noun"
                            for r in _reads(small[thing])):
        return
    doing = next((i for i in range(thing + 1, len(words)) if _is(small[i], "verb") and (
        "INFN" not in _reads(small[i])[0].grammemes)), 0)
    start = doing - (doing and small[doing - 1] == "не")
    for who in range(thing + 1, start):
        if _may_do_it(small, who, doing) and not _is(small[who - 1], "preposition"):
            yield " ".join([*words[:who], *words[start:doing + 1], *words[who:start],
                            *words[doing + 1:]])


def _doer_first(words: list[str], small: list[str]) -> Iterator[str]:
    """«Высокого развития достигло ткачество», «Древними индейцами были созданы образцы»: who
    does it goes first, where nothing before the doing could be the doer."""
    at = next((i for i, w in enumerate(small) if w in _BE or _is(w, "verb") and "INFN" not in (
        _reads(w)[0].grammemes) or any("PRTS" in r.grammemes for r in _reads(w)[:1])), None)
    if not at or any(_may_do_it(small, i, at) for i in range(at)):
        return
    after = at + 1
    if small[at] in _BE and after < len(words) and any(
            "PRTS" in r.grammemes for r in _reads(small[after])):
        after += 1
    for stop in range(len(words), after, -1):  # (the doer with all that is of it, or a part)
        doer = words[after:stop]
        if _is(doer[0], "preposition") or not any(map(_may_do, doer)) or (
                stop < len(words) and not _is(words[stop], "preposition")):
            continue
        inside = [small_start(words[0]), *words[1:at]]
        yield " ".join([*doer, *words[at:after], *inside, *words[stop:]])


def _maybe(put: str) -> bool:
    """«видимо», «кажется»: the speaker is not sure (those that open a guess)."""
    from debilgi.language.semantic_graph import _EPISTEMIC

    return put.casefold() in _EPISTEMIC


def small_start(said: str) -> str:
    """The first word as it stands inside a line: a name stays a name."""
    first = _WORD.match(said)
    if first is None or any({"Name", "Surn", "Geox"} & r.grammemes or not r.is_known
                            for r in _reads(first[0])[:1]):
        return said
    return said[:1].lower() + said[1:]


def _is(word: str, part: str) -> bool:
    reads = _reads(word)
    return bool(reads) and reads[0].part_of_speech == part


def _counts(word: str) -> bool:
    return word in _MANY or word.isdigit() or any(
        "NUMR" in r.grammemes and r.case == "nominative" for r in _reads(word))


def _only_of(word: str, many: str) -> bool:
    """A thing in the form it is counted in, that cannot be the one that does something."""
    reads = [r for r in _reads(word) if r.part_of_speech == "noun"]
    return any(r.case == "genitive" for r in reads) and not any(
        r.case == "nominative" for r in reads)


def _may_do(word: str) -> bool:
    return any(r.case == "nominative" and r.part_of_speech in {"noun", "pronoun"}
               for r in _reads(word))


def _may_do_it(words: list[str], i: int, doing: int) -> bool:
    """Whether the word may be the doer of this doing: «развития» is not what «достигло», nor is it
    after «высокого»."""
    said = _reads(words[doing])[0].number
    before = [r for r in _reads(words[i - 1])[:3] if r.part_of_speech == "adjective"] if i else []
    if before and all(r.case != "nominative" for r in before):
        return False
    return any(r.case == "nominative" and r.part_of_speech in {"noun", "pronoun"}
               and said in {None, r.number} for r in _reads(words[i]))


def each_quality(line: str, reader) -> tuple[ClauseThought, ...]:
    """«Суп вкусный, но холодный», «Врачи внимательные и вежливые»: each is told of the one."""
    said, end = _end(line)
    if "?" in end or len(line) > 160 or re.search(r"[.!?…;:()\"«»]\s*\S", said):
        return ()
    cuts = list(_LISTED.finditer(said))
    for first in range(len(cuts)):
        head = said[:cuts[first].start()]
        rest = [said[a.end():b.start() if b else None]
                for a, b in zip(cuts[first:], [*cuts[first + 1:], None], strict=True)]
        one = _WORD.findall(head)[-1:]
        if not one or not all(_alike(one[0], r) for r in rest):
            continue
        before = head[:-len(one[0])]
        if before.casefold().rstrip().endswith(" не") or not before.strip():
            return ()
        told = [reader(f"{before}{quality}.") for quality in (one[0], *rest)]
        if all(len(t) == 1 and _says(t[0], q) for t, q in zip(told, (one[0], *rest), strict=True)):
            return tuple(t[0] for t in told)
        return ()
    return ()


def _alike(one: str, other: str) -> bool:
    if not _WORD.fullmatch(other):
        return False
    forms = [{(r.case, r.number, r.gender) for r in _reads(w)[:3]
              if r.part_of_speech in {"adjective", "participle"}
              and (r.case in {"nominative", "instrumental"} or "ADJS" in r.grammemes)}
             for w in (one, other)]
    return bool(forms[0] & forms[1])


def _says(thought: ClauseThought, quality: str) -> bool:
    return thought.predicate_class == "copular" and any(
        d.role == "predicate_complement" and d.argument.head.surface.casefold() == (
            quality.casefold()) for d in thought.dependencies)


def _with_what(line: str, reader) -> tuple[ClauseThought, ...]:
    """«В городе есть магазин с мебелью»: what the thing is with, or for whom, stays with it."""
    said, end = _end(line)
    if "," in said:
        return ()
    words = said.split()
    for i in range(len(words) - 2, 1, -1):
        if not _is(words[i], "preposition"):
            continue
        told = reader(" ".join(words[:i]) + end)
        if len(told) != 1 or told[0].predicate_class != "copular" or told[0].negated:
            continue
        at = next((k for k, d in enumerate(told[0].dependencies) if d.role == "subject" and (
            d.argument.head.surface.casefold() == words[i - 1].casefold()
            and d.argument.head.part_of_speech == "noun")), None)
        if at is None or any(_is(w, "verb") for w in words[i:]):
            continue
        place = told[0].dependencies[at]
        kept = replace(place.argument, postmodifiers=(*place.argument.postmodifiers, ConceptLexeme(
            " ".join(words[i:]), " ".join(words[i:]), "as_said")))
        return (replace(told[0], dependencies=tuple(
            replace(d, argument=kept) if k == at else d
            for k, d in enumerate(told[0].dependencies))),)
    return ()


_ONE_OF = re.compile(r"\b(?:один|одна|одно|одним|одной)\s+из\s+[^,—–]+$", re.I)


def _one_of_them(line: str, reader) -> tuple[ClauseThought, ...]:
    """«Кит — одно из самых больших животных»: what it is, is one of them, whichever."""
    said, end = _end(line)
    if (which := _ONE_OF.search(said)) is None or not which.start():
        return ()
    stand_in = "частью" if which[0].split()[0].casefold() in {"одним", "одной"} else "часть"
    told = reader(f"{said[:which.start()]}{stand_in}{end}")
    if len(told) != 1:
        return ()
    one, of = which[0].casefold().split(None, 1)
    head, of_them = ConceptLexeme(one, one, "as_said"), ConceptLexeme(of, of, "as_said")
    found = tuple(replace(d, argument=replace(d.argument, head=head, postmodifiers=(of_them,))) if (
        d.argument.head.surface.casefold() == stand_in) else d for d in told[0].dependencies)
    return (replace(told[0], dependencies=found),) if found != told[0].dependencies else ()


def _for_a_time(line: str, reader) -> tuple[ClauseThought, ...]:
    """«Диету надо соблюдать месяц»: how long goes with all that is told."""
    from debilgi.language.time_spans import with_time, without_time

    apart = None if "?" in line else without_time(line)
    if apart is None or not apart[0] or not apart[1] or apart[0] == line:
        return ()
    told = reader(apart[0])
    return (with_time(told[0], apart[1]),) if len(told) == 1 and any(
        d.role == "action_complement" for d in told[0].dependencies) else ()


_CLEAR = "музыку"  # (a thing that by its form can only be what something is done to)
_OFTEN, _SURE = 10, 20


def _what_they_do(line: str, reader) -> tuple[ClauseThought, ...]:
    """«В России любят праздники»: the form does not tell whether the feasts love or are loved.
    Of «любить» people tell what is loved, and hardly ever that someone loves and no more."""
    said, end = _end(line)
    words = said.split()
    if "?" in end or "," in said:
        return ()
    doing = [r[0] for w in words if (r := _reads(w)) and r[0].part_of_speech == "verb"
             and "INFN" not in r[0].grammemes]
    things = [i for i, w in enumerate(words) if _may_do(w.casefold())]
    if len(doing) != 1 or len(things) != 1 or doing[0].number != "plural" or (
            doing[0].person not in {None, "third"}):
        return ()
    at = things[0]
    thing = next((r for r in _reads(words[at]) if r.case == "accusative" and r.number == "plural"
                  and r.part_of_speech == "noun" and r.animacy == "inanimate"), None)
    if thing is None or at and _is(words[at - 1], "adjective") or not _told_of_a_thing(
            doing[0].lemma):
        return ()
    told = reader(_large(" ".join([*words[:at], _CLEAR, *words[at + 1:]])) + end)
    if len(told) != 1 or not any(d.role == "direct_object" for d in told[0].dependencies):
        return ()
    return (replace(told[0], evidence=(*told[0].evidence, "guess"), dependencies=tuple(
        replace(d, argument=replace(d.argument, head=ConceptLexeme(
            thing.lemma, words[at].casefold(), "noun", tuple(sorted(thing.features().items())))))
        if d.role == "direct_object" else d for d in told[0].dependencies)),)


def _told_of_a_thing(doing: str) -> bool:
    from debilgi.language.loose_reading import _book

    told = ((_book() or {}).get("doings") or {}).get(doing, {})
    done = sum(n for k, n in told.items() if "direct_object" in k.split("|"))
    alone = sum(n for k, n in told.items() if "subject" in k.split("|")
                and "direct_object" not in k.split("|"))
    return done >= _OFTEN and done >= _SURE * alone


__all__ = ["each_quality", "read"]
