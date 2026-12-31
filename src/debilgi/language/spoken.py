"""What someone says in a tale («Мать сказала: «Горшочек, вари!» — и он стал варить»): the line is
read around the words said, and these stay whole with the one who said them.

Nothing is known here of which doings are a saying: a colon and the marks of speech tell it, and
the last doing before them is the one the words belong to."""

import re
from dataclasses import replace

SPEECH = "speech"  # (part of speech of words kept as they were said)
_SAID = re.compile(r"\s*:\s*[«\"“]([^«»\"“”]+)[»\"”]\s*[,.]?\s*(?:[—–-]\s*)?")
_LINK = re.compile(r"(?i)^\s*(?:,\s*)?(?:(?:и|а|но|да)\s+)?")
_CLOSED = re.compile(r"(?<=[.!?…]»)\s+(?=[«\"]?[A-ZА-ЯЁ])")


def whole(pieces, joint: str = " ") -> list[str]:
    """Sentences, with those inside one pair of quotation marks kept together."""
    told: list[str] = []
    for at, one in enumerate(pieces):
        if told and told[-1].count("«") > told[-1].count("»") and any(
                "»" in later for later in pieces[at:at + 12]):
            told[-1] += joint + one
        else:
            told.append(one)
    return [one for line in told for one in _CLOSED.split(line)]


_TURN = re.compile(r"^\s*[—–-]\s+(?=\S)")
_ASIDE = re.compile(r"(?<=[,.!?…])\s*[—–-]\s+")
_AFTER = re.compile(r"^«([^»]+)»[,.]?\s*[—–-]\s+(\S.*)$", re.DOTALL)


def _named_last(line: str) -> str:
    """The one a line leaves the word to («а навстречу ему заяц:»)."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    for word in reversed(re.findall(r"[^\W\d_]+", line)):
        best = DEFAULT_MORPHOLOGY.best(word)
        if best is not None and best.part_of_speech in {"noun", "proper_noun"} and (
                best.case == "nominative"):
            return word
    return ""


def _called(said: str, before: str) -> str:
    """The one spoken to, called by name («Испеки, старуха, колобок»): a name standing alone
    between marks, of someone the tale has told of."""
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    told_of = {word.lemma for w in set(re.findall(r"[^\W\d_]+", before.casefold()))
               if (word := DEFAULT_MORPHOLOGY.best(w)) is not None
               and word.part_of_speech == "noun"}
    for piece in re.split(r"[,.!?;:…]", said):
        words = piece.split()
        name = _named_last(piece) if 0 < len(words) < 3 else ""
        if name and DEFAULT_MORPHOLOGY.best(name.casefold()).lemma in told_of:
            return name
    return ""


def as_quoted(text: str) -> str:
    return talk(text)[0]


def talk(text: str) -> tuple[str, frozenset]:
    """A talk printed line by line («— Кто там? — спросил волк.»), each line with the marks of
    words said and with the one who says them, where the text shows who: named beside the words, or
    by the line before them, or the one before the last, as two talk by turns. With it, the lines
    whose speaker is only worked out from the talk: a guess. (On 1482 such lines of folk tales with
    «— сказала лиса» hidden 1174 get no speaker, and of the others 175 of 308 the very name.)"""
    if not re.search(r"(?m)^\s*[—–-]\s+\S", text):
        return text, frozenset()
    told: list[str] = []
    guessed: set[str] = set()
    called, first = "", False
    by: list[str] = []  # (who has spoken in this talk, turn by turn)
    for piece in (p.strip() for p in re.split(r"\n+", text) if p.strip()):
        if not _TURN.match(piece):
            told.append(piece)
            by, called = [], ""
            if piece.endswith(":"):
                last = re.split(r"[,;]", piece)[-1]
                by = [_named_last(last) or _named_last(piece)]
                if by[0] and not _last_doing(last):  # («…, а навстречу ему заяц:»)
                    told[-1] = f"{piece[:-1]}."
            first = True
            continue
        words: list[str] = []
        beside = ""
        for part in _ASIDE.split(_TURN.sub("", piece)):
            if words and not beside and part[:1].islower():
                beside = part  # («…, — сказал он»)
            else:
                words.append(part)
        said = re.sub(r"[«»\"“”]", "", " ".join(words)).rstrip(" ,")
        if beside:
            told.append(f"«{said}» — {beside}")
            by.append(_named_last(re.split(r"[,:;]|\sи\s", beside)[0]))
        elif first and told[-1].endswith(":") and _last_doing(told[-1]):
            told[-1] += f" «{said}»"
        else:
            if first and by:
                who = by[-1]
            else:
                who = by[-2] if len(by) > 1 and by[-2] else called
                by.append(who)
                guessed.add(f"{who[:1].upper()}{who[1:]} говорит: «{said}»")
            told.append(f"{who[:1].upper()}{who[1:]} говорит: «{said}»" if who else
                        f"Кто-то говорит: «{said}»")
        first = False
        called = _called(said, " ".join(t for t in told if "«" not in t))
    return "\n\n".join(told), frozenset(guessed)


def _last_doing(line: str) -> str:
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    for word in reversed(re.findall(r"[^\W\d_]+", line)):
        best = DEFAULT_MORPHOLOGY.best(word.casefold())
        if best is not None and best.part_of_speech == "verb" and best.tense:
            return word.casefold()
    return ""


def _of_the_same(doing: str, told, reader) -> list:
    """A doing the line was read without is of the one told of last, where its form lets that one
    do it («побежал к мельнику … и сказал»)."""
    for thought in reversed(told):
        who = next((d.argument for d in thought.dependencies if d.role == "subject"), None)
        if who is None or who.preposition:
            continue
        name = " ".join(w.surface for w in (*who.modifiers, who.head, *who.postmodifiers))
        found = [t for t in reader(f"{name[:1].upper()}{name[1:]} {doing}.", ())
                 if t.predicate.surface.casefold() == doing and any(
                     d.role == "subject" and d.argument.head.lemma == who.head.lemma
                     for d in t.dependencies)]
        if len(found) == 1:
            return found
    return []


def _with_words(thought, said: str):
    from debilgi.language.productive_nlg import (
        ConceptArgument,
        ConceptLexeme,
        SemanticDependency,
    )

    return replace(thought, dependencies=(*thought.dependencies, SemanticDependency(
        "content", ConceptArgument(ConceptLexeme(said.casefold(), said, SPEECH)))))


def read(text: str, reader) -> tuple:
    """The thoughts of a line with words said in it; ``()`` where there are none or where no one
    who says them is understood."""
    if after := _AFTER.match(text.strip()):  # («…» — сказала лиса и высунула язык)
        rest = after[2]
        found = list(reader(f"{rest[:1].upper()}{rest[1:]}", ()))
        places = [(place, i) for i, t in enumerate(found) if (place := rest.casefold().find(
            t.predicate.surface.casefold())) >= 0]
        if not places:
            return ()
        at = min(places)[1]
        found[at] = _with_words(found[at], after[1].strip())
        return tuple(found)
    told: list = []
    end = 0
    for words in _SAID.finditer(text):
        around = _LINK.sub("", text[end:words.start()]).strip()
        end = words.end()
        if not around:
            return ()
        found = list(reader(f"{around[:1].upper()}{around[1:]}.", tuple(told)))
        doing = _last_doing(around)
        if doing and all(doing != t.predicate.surface.casefold() for t in found):
            found += _of_the_same(doing, (*told, *found), reader)
        at = next((i for i in reversed(range(len(found)))
                   if found[i].predicate.surface.casefold() == doing), None)
        if at is None:
            return ()
        found[at] = _with_words(found[at], words[1].strip())
        told += found
    if not told:
        return ()
    rest = _LINK.sub("", text[end:]).strip()
    if re.search(r"[^\W\d_]{2}", rest):
        told += reader(f"{rest[:1].upper()}{rest[1:]}", tuple(told))
    return tuple(told)
