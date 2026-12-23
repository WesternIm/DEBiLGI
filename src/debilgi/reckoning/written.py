"""A turn with a line of signs in it («Сколько будет 2 + 3?», «x + 2 = 5, чему равен x?»,
«S = v * t. Как найти t?») answered in signs (``DEBILGI_THOUGHT_NUMBERS``).

No word of the question is looked for: the line of signs is told from the words by the signs of
the lesson (``reckoning_signs.txt``), and what is asked by what the line leaves open.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from debilgi.reckoning.asked import lesson_path
from debilgi.reckoning.signs import NotKnown, Signs

WRITTEN = "written:"
_PART = re.compile(r"\d+|(?<![^\W\d_])[^\W\d_](?![^\W\d_])|[^\w\s]")


def signs() -> Signs | None:
    path = lesson_path().with_name("reckoning_signs.txt")
    try:
        return _learnt(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=2)
def _learnt(path: Path, _changed: int) -> Signs:
    return Signs.learn([line for line in path.read_text(encoding="utf-8").splitlines()
                        if line.strip() and not line.startswith("#")])


def _spelled(text: str) -> str:
    """Signs people write in more ways than one, as the lesson writes them."""
    for said, sign in {"×": "*", "·": "*", "÷": "/", "−": "-", "–": "-"}.items():
        text = text.replace(said, sign)
    return re.sub(r"(?<=[\dxXхХ)])\s*[:](?=\s*\d)", " / ", text)


def lines_of_signs(text: str, known: Signs) -> list[tuple[str, tuple[int, int]]]:
    """The stretches of numbers, letters and known signs, each with a sign in it."""
    marks = {*known.means, known.same, "(", ")"}
    found, run, end = [], [], None

    def close() -> None:
        if any(p in known.means or p == known.same for p, *_ in run) and len(run) > 2:
            # («в x + 2»: a one-letter word before the line is no part of it)
            while len(run) > 1 and run[0][0].isalpha() and run[1][0].isalnum():
                run.pop(0)
            while len(run) > 1 and run[-1][0].isalpha() and run[-2][0].isalnum():
                run.pop()
            while run and run[-1][0] in known.means:
                run.pop()
            if len(run) > 2 or run and run[-1][0] == known.same:
                found.append((" ".join(p for p, *_ in run), (run[0][1], run[-1][2])))
        run.clear()

    for part in _PART.finditer(text):
        word, (start, stop) = part.group(), part.span()
        if end is not None and text[end:start].strip():
            close()
        if word.isalnum() or word in marks:
            run.append((word, start, stop))
            end = stop
        else:
            close()
            end = None
    close()
    return found


def answered(text: str) -> str | None:
    """What a line of signs in the turn leaves open, in signs."""
    if "?" not in text or (known := signs()) is None or not known.same:
        return None
    text = _spelled(text)
    lines = lines_of_signs(text, known)
    if len(lines) != 1:
        return None
    line, (start, stop) = lines[0]
    apart = {w for w in re.findall(r"(?<!\w)[^\W\d_](?!\w)", text[:start] + " " + text[stop:])}
    letters = {p for p in line.split() if p.isalpha()}
    rest = re.findall(r"[^\W\d_]+", (text[:start] + " " + text[stop:]).casefold())
    if re.fullmatch(r"\d+-\d+", text[start:stop]) and rest and not any(map(_asks, rest)):
        return None  # («9-5 работаешь?»: from nine to five)
    try:
        if len(letters) > 1:
            asked = apart & letters
            return known.turned(line, asked.pop()) if len(asked) == 1 else None
        said = line.split(f" {known.same} ")[0] if not letters else line
        found = known.reckon(said)  # («2 + 2 = 5?»: it is what it is)
    except NotKnown:
        return None
    if found is None:
        return None
    if letters:
        return f"{letters.pop()} {known.same} {found}"
    said = said.removesuffix(known.same).strip().replace("( ", "(").replace(" )", ")")
    return f"{said} {known.same} {found}"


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
