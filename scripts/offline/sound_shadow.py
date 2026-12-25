"""Explicit local-only shadow report. Inputs are ordinary text, never live events."""

import json
import os
from dataclasses import asdict

from debilgi.language.same_marks import visible_words
from debilgi.language.sound_floor import Morphology, SoundFloor


def sound_floor_enabled():
    """Separate opt-in, never a global thought/profile flag."""
    return os.environ.get("DEBILGI_SOUND_FLOOR", "0").strip().lower() in {"1", "true", "yes", "on"}


def lines(path):
    with path.open(encoding="utf8") as source:
        for _i in range(5000):
            line = source.readline(4098)
            if not line:
                return
            if len(line) > 4096:
                raise ValueError("line exceeds local shadow limit")
            yield line.rstrip("\n")
        if source.read(1):
            raise ValueError("shadow file exceeds 5000 lines")


def run(training, queries, language="ru", mode="real"):
    """A JSON record per alphabetic token; no writes to bot state or knowledge base."""
    if not sound_floor_enabled():
        raise ValueError("explicitly set DEBILGI_SOUND_FLOOR=1 for local offline shadow")
    model = Morphology(SoundFloor.load(language, mode=mode))
    for line in lines(training):
        model.observe(line)
    model.fit()
    parser = None
    if language == "ru":
        from debilgi.language.morphology import dictionary

        parser = dictionary()
    for line in lines(queries):
        for token in visible_words(line):
            if not token or not token[0].isalpha():
                continue
            reading = model.analyze(token)
            analyses = parser.parse(token.lower()) if parser is not None else ()
            reference = analyses[0].normal_form if analyses else None
            known = parser.word_is_known(token.lower()) if parser is not None else None
            print(
                json.dumps(
                    {
                        "surface": token,
                        "learner_seen": token.casefold() in model.seen,
                        "pymorphy_known": known,
                        "pymorphy_lemma": reference,
                        "pymorphy_tag": str(analyses[0].tag) if analyses else None,
                        "own_hypothesis": asdict(reading),
                        "disagreement": reading.lemma != reference
                        if reference is not None
                        else None,
                    },
                    ensure_ascii=False,
                )
            )
