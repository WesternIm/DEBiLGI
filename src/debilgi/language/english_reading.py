"""English as a second interface to the agent's thought (offline: not in the live reply path yet;
``scripts/offline/bilingual_bench.py`` is where it is used).

The thought (``ClauseThought``: a doing, its roles, its sign and time) is the same for every
language; a language is only a way to put roles into words. Russian puts them by case and
preposition; this reads and says English by word order, auxiliaries and prepositions. Word forms
come from a dictionary of English forms (``lemminflect``), as Russian ones come from the
dictionary of ``pymorphy3``: no neural model reads or says anything.

What words mean is not here: «live» and «жить» are two words, and only a binding between words
and the agent's own concepts makes them one thought. The roles each preposition and question
word open are this interface's own marks, as the Russian reader's are; they are the place where
a learned typology (what people's questions and answers in English show) is to come in.
"""

from __future__ import annotations

import re
from functools import lru_cache

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
    SemanticTime,
)

LANGUAGE = ("language", "en")

# the role an English question word asks, as the Russian reader's asked words do
_ASKED_ROLE = {"what": "direct_object", "who": "subject", "where": "location", "when": "time",
               "why": "cause"}
_ASKED_PART = {"what": "pronoun", "who": "pronoun", "where": "adverb", "when": "adverb",
               "why": "adverb"}
# the role a preposition opens, in the Russian reader's marks («в Москве», «в Москву»: location;
# «из», «с»: topic)
_PREPOSITION_ROLE = {"in": "location", "at": "location", "on": "location", "to": "location",
                     "into": "location", "from": "topic", "with": "topic", "about": "topic",
                     "of": "topic"}
_DO = {"do": "present", "does": "present", "did": "past"}
_NEGATION = {"not", "n't", "never"}
_ARTICLES = {"a", "an", "the"}
# any letters: a name written in another alphabet («Маша loves tea») is still a word here
_TOKEN = re.compile(r"[^\W\d_]+(?:'[a-z]+)?|n't|\?", re.U)


def _tokens(text: str) -> list[str]:
    spaced = re.sub(r"(\w)n't\b", r"\1 n't", text)
    return _TOKEN.findall(spaced)


@lru_cache(maxsize=4096)
def readings(word: str) -> dict:
    """The parts of speech and lemmas the dictionary of English forms knows for a word."""
    import lemminflect

    found = dict(lemminflect.getAllLemmas(word.casefold()))
    if not found and word[:1].isupper():
        found = {"PROPN": (word.casefold(),)}
    return found


def _tag(word: str, lemma: str, part: str) -> str | None:
    """The dictionary's tag of this form of the lemma («drinks» of «drink»: VBZ)."""
    import lemminflect

    upos = {"verb": "VERB", "noun": "NOUN"}.get(part)
    if upos is None:
        return None
    # a form some words keep in both numbers («tea», «fish») is the plain one
    matches = [tag for tag, forms in lemminflect.getAllInflections(lemma, upos=upos).items()
               if word.casefold() in forms]
    for plain in ("NN", "VB", "VBP"):
        if plain in matches:
            return plain
    return matches[0] if matches else None


def _nominal(word: str) -> str | None:
    if word.casefold() in {"i", "you", "he", "she", "it", "we", "they"}:
        return "pronoun"
    found = readings(word)
    # a word the dictionary of forms does not know is taken as a name of a thing («kvass»)
    if not found or "PROPN" in found or word[:1].isupper():
        return "noun"
    return "noun" if "NOUN" in found else None


def _lexeme(word: str, part: str) -> ConceptLexeme:
    found = readings(word)
    upos = {"verb": "VERB", "noun": "NOUN"}.get(part)
    lemma = (found.get(upos) or found.get("PROPN") or (word.casefold(),))[0]
    features = [LANGUAGE]
    tag = _tag(word, lemma, part)
    if part == "noun":
        features.append(("number", "plural" if tag == "NNS" else "singular"))
    if part == "verb":
        features.append(("tense", "past" if tag in {"VBD", "VBN"} else "present"))
    return ConceptLexeme(lemma=lemma, surface=word, part_of_speech=part,
                         features=tuple(sorted(features)))


def read_english(text: str) -> tuple[ClauseThought, ...]:
    """One simple English clause («Petya lives in Moscow», «Where does Petya live?») as a
    thought, or nothing where the reading does not find its doing and its doer."""
    words = _tokens(text)
    question = "?" in words
    words = [w for w in words if w != "?" and w.casefold() not in _ARTICLES]
    if not words:
        return ()
    asked, tense, negated = None, None, False
    if words[0].casefold() in _ASKED_ROLE:
        asked = words.pop(0).casefold()
    if words and words[0].casefold() in _DO:
        tense = _DO[words.pop(0).casefold()]
    if not words:
        return ()
    subject = None
    if asked == "who":
        subject = ConceptArgument(ConceptLexeme(
            lemma="who", surface="who", part_of_speech="pronoun", features=(LANGUAGE,)))
    elif part := _nominal(words[0]):
        subject = ConceptArgument(_lexeme(words.pop(0), part))
    if subject is None:
        return ()
    # a doing told with do («does not live») is in its base form after the negation
    if words and words[0].casefold() in _DO and tense is None:
        tense = _DO[words.pop(0).casefold()]
    while words and words[0].casefold() in _NEGATION:
        negated = True
        words.pop(0)
    if not words or "VERB" not in readings(words[0]):
        return ()
    verb = _lexeme(words.pop(0), "verb")
    if tense is not None:
        verb = ConceptLexeme(verb.lemma, verb.surface, "verb", tuple(sorted(
            [LANGUAGE, ("tense", tense)])))
    dependencies = [SemanticDependency("subject", subject)]
    if words and words[0].casefold() not in _PREPOSITION_ROLE and _nominal(words[0]):
        part = _nominal(words[0])
        dependencies.append(SemanticDependency(
            "direct_object", ConceptArgument(_lexeme(words.pop(0), part))))
    while len(words) >= 2 and words[0].casefold() in _PREPOSITION_ROLE and _nominal(words[1]):
        preposition = words.pop(0).casefold()
        dependencies.append(SemanticDependency(
            _PREPOSITION_ROLE[preposition],
            ConceptArgument(_lexeme(words.pop(0), "noun"), preposition=preposition)))
    if words:
        return ()  # more than this reading knows how to put into roles
    focus = None
    if asked is not None and asked != "who":
        focus = _ASKED_ROLE[asked]
        dependencies.append(SemanticDependency(focus, ConceptArgument(ConceptLexeme(
            lemma=asked, surface=asked, part_of_speech=_ASKED_PART[asked],
            features=(LANGUAGE,)))))
    elif asked == "who":
        focus = "subject"
    time = dict(verb.features).get("tense", "present")
    return (ClauseThought(
        predicate=verb, dependencies=tuple(dependencies),
        clause_kind="question" if question else "statement", negated=negated,
        focus_role=focus, confidence=0.86, semantic_time=SemanticTime(tense=time)),)


def heard_articles(lines) -> dict[str, str]:
    """The article people put before each noun in the English heard («the book», «coffee»):
    word → article, where more than half of its uses had that one."""
    from collections import Counter

    uses: dict = {}
    for line in lines:
        tokens = [t.casefold() for t in _tokens(line) if t != "?"]
        for index, token in enumerate(tokens):
            if token in _ARTICLES:
                continue
            found = readings(token)
            if "NOUN" not in found:
                continue
            before = tokens[index - 1] if index and tokens[index - 1] in _ARTICLES else ""
            uses.setdefault(found["NOUN"][0], Counter())[before] += 1
    result = {}
    for lemma, counts in uses.items():
        article, count = counts.most_common(1)[0]
        if article and count * 2 > sum(counts.values()):
            result[lemma] = article
    return result


def say_english(thought: ClauseThought, articles=None) -> str:
    """A thought put into English words: the doer, the doing in its form, then its roles; a
    noun takes the article people were heard to put before it (``heard_articles``)."""
    import lemminflect

    def word(lexeme: ConceptLexeme) -> str:
        if lexeme.part_of_speech != "noun":
            return lexeme.lemma
        if dict(lexeme.features).get("number") == "plural":
            return inflected(lexeme.lemma, "NNS")
        # a word the dictionary of forms does not know is a name («Petya», «Moscow»)
        if readings(lexeme.lemma) == {}:
            return lexeme.lemma.title()
        article = (articles or {}).get(lexeme.lemma)
        return f"{article} {lexeme.lemma}" if article else lexeme.lemma

    def inflected(lemma: str, tag: str) -> str:
        forms = lemminflect.getInflection(lemma, tag=tag)
        return forms[0] if forms else lemma

    roles = {d.role: d.argument for d in thought.dependencies}
    subject = roles.get("subject")
    if subject is None:
        return ""
    tense = dict(thought.predicate.features).get("tense") or thought.semantic_time.tense
    past = tense == "past"
    plural = dict(subject.head.features).get("number") == "plural"
    rest = []
    for dependency in thought.dependencies:
        if dependency.role == "subject" or dependency.role == thought.focus_role and (
                thought.clause_kind == "question"):
            continue
        argument = dependency.argument
        rest.append(" ".join(filter(None, (argument.preposition, word(argument.head)))))
    doer = word(subject.head)
    lemma = thought.predicate.lemma
    asked = next((d.argument.head.lemma for d in thought.dependencies
                  if d.role == thought.focus_role), None) if thought.clause_kind == "question" \
        else None
    if thought.clause_kind == "question" and thought.focus_role == "subject" \
            and not thought.negated:
        form = inflected(lemma, "VBD" if past else "VBZ")
        return " ".join(["Who", form, *rest]) + "?"
    if thought.clause_kind == "question" or thought.negated:
        do = "did" if past else ("do" if plural else "does")
        if thought.negated:
            do += " not"
        if thought.clause_kind == "question":
            head = [asked] if asked and asked != "who" else []
            line = " ".join([*head, do, doer, lemma, *rest])
            return line[:1].upper() + line[1:] + "?"
        line = " ".join([doer, do, lemma, *rest])
    else:
        form = inflected(lemma, "VBD" if past else ("VBP" if plural else "VBZ"))
        line = " ".join([doer, form, *rest])
    return line[:1].upper() + line[1:] + "."
