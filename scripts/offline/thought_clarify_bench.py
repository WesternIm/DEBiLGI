"""The circle with people: Russian in, records, a rare question back, the answer learned.

Usage::

    DEBILGI_THOUGHT_LANGUAGE=1 python scripts/offline/thought_clarify_bench.py \
        TOLOKA_JSONL --agent 0:2500 --world 2500:5000 --people 5000:5400 \
        [--share-from 0:300] [--rank 64] [--agent-cache PKL] [--output OUT_JSON]

Stage Я6 of the language of thought. The agent keeps its own graph of meaning from its slice
of the dialogues (``thought_graph``). It then listens to people from another slice, turn by
turn, each read from Russian into thoughts. When a turn has exactly one noun the agent has no
place for, it may ask back (``clarifying_question``: never two turns in a row, never twice about
one word, and after the first one no more often than people ask back themselves, a share
measured on the agent's own slice). The question is a thought, said in Russian
(``realize_thought``).

A simulated person answers from the world slice: the role the word takes most often under a
verb there, and its most frequent attribute, each a thought built from those parts and said in
Russian. The agent reads the answer back into thoughts and keeps what it says about the word
(``answer_edges``) as hearsay: one author, one voice, never a confirmed fact.

Measured:

- **turns**, **unknown_turns** (some noun unplaced), **single_unknown** (exactly one), **asks**,
  **ask_rate** (asks per turn), **asks_in_a_row** (must be 0) and **asked_twice** (must be 0);
- **answered** (the answer read back gave edges about the word), **placed** (the word now
  stands next to a node the agent had);
- **later_seen** / **later_placed**: later turns that use an asked word, and how many of them
  the agent can now place;
- **guess_checked** / **guess_near10** / **guess_near50**: for a placed word, the agent's
  nearest node by the places it now shares, and whether that node is among the ten (fifty)
  nearest of the word in the world's own word vectors (Н6). Those vectors put a word next to
  its topic («муравей»: «ползать», «насекомое», «гроза») more than next to its kind, so this is
  a rough check that the place is a sensible one, not a score of it.

Nothing is written to any database.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

from thought_exchange_bench import _span
from thought_generation_bench import _dialogues, _thoughts

from debilgi.language import distributional
from debilgi.language.morphology import DEFAULT_MORPHOLOGY
from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
    realize_thought,
)
from debilgi.language.semantic_graph import (
    Hearsay,
    _pronominal,
    _typed_neighbors,
    answer_edges,
    clarifying_question,
    graph_nodes,
    thought_graph,
    unplaced_words,
)

# the graph keeps no preposition, so only the roles said without one are said back
_ANSWER_ROLES = ("direct_object", "subject")


def _graph(corpus: Path, span: tuple[int, int]) -> tuple[Counter, list[str]]:
    texts = [turn["text"] for turns in _dialogues(corpus, *span) for turn in turns]
    return thought_graph(t for text in texts for t in _thoughts(text, "user")), texts


def _people_share(corpus: Path, span: tuple[int, int]) -> float:
    """The share of people's turns that ask something back."""
    turns = asked = 0
    for dialogue in _dialogues(corpus, *span):
        for turn in dialogue:
            turns += 1
            asked += any(t.clause_kind == "question" for t in _thoughts(turn["text"], "user"))
    return asked / max(turns, 1)


def _lexeme(lemma: str, part: str, **features: str) -> ConceptLexeme:
    return ConceptLexeme(lemma, lemma, part, tuple(features.items()))


def _answer(word: ConceptLexeme, world: Counter) -> list[str]:
    """What the simulated person says about ``word``: its commonest verb role and attribute."""
    said = []
    roles = [(count, verb, role) for (verb, role, dependent), count in world.items()
             if dependent == word.lemma and role in _ANSWER_ROLES and verb != "быть"]
    noun = ConceptArgument(word, grammatical_case="nominative")
    if roles:
        _, verb, role = max(roles)
        dependencies = [SemanticDependency(role, noun if role == "subject" else ConceptArgument(
            word, grammatical_case="accusative"))]
        if role != "subject":
            dependencies.insert(0, SemanticDependency("subject", ConceptArgument(
                _lexeme("я", "pronoun", person="first", number="singular"),
                grammatical_case="nominative")))
        thought = ClauseThought(_lexeme(verb, "verb", tense="present"), tuple(dependencies),
                                predicate_class="lexical")
        said.append(thought)
    attributes = [(count, modifier) for (head, role, modifier), count in world.items()
                  if head == word.lemma and role == "modifier" and not _pronominal(modifier)]
    if attributes:
        _, modifier = max(attributes)
        said.append(ClauseThought(
            _lexeme("быть", "verb", tense="present"),
            (SemanticDependency("subject", noun),
             SemanticDependency("predicate_complement", ConceptArgument(
                 _lexeme(modifier, "adjective"), grammatical_case="nominative"))),
            predicate_class="copular"))
    texts = []
    for thought in said:
        try:
            texts.append(realize_thought(thought)[0].text)
        except Exception:  # noqa: BLE001 - a thought the realizer cannot say is not said
            continue
    return texts


def _nearest(word: str, edges: Counter, around: dict, nodes: set) -> str | None:
    mine = _typed_neighbors(edges).get(word, Counter())
    best, score = None, 0.0
    for (role, _direction, neighbor), _ in mine.items():
        if role == "is" and neighbor in nodes:
            return neighbor
    for node, contexts in around.items():
        if node == word:
            continue
        shared = sum(min(count, contexts.get(key, 0)) for key, count in mine.items())
        if shared > score:
            best, score = node, shared
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--agent", default="0:2500")
    parser.add_argument("--world", default="2500:5000")
    parser.add_argument("--people", default="5000:5400")
    parser.add_argument("--share-from", default="0:300")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--agent-cache", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.agent_cache and args.agent_cache.exists():
        mine, world, world_vectors = pickle.load(args.agent_cache.open("rb"))
    else:
        mine, _ = _graph(args.corpus, _span(args.agent))
        world, world_texts = _graph(args.corpus, _span(args.world))
        world_vectors = distributional.build(world_texts, rank=args.rank)
        if args.agent_cache:
            pickle.dump((mine, world, world_vectors), args.agent_cache.open("wb"))
    share = _people_share(args.corpus, _span(args.share_from))
    nodes = set(graph_nodes(mine))
    around = {node: contexts for node, contexts in _typed_neighbors(mine).items()
              if any(r.part_of_speech == "noun" for r in DEFAULT_MORPHOLOGY.parse_word(node))}
    hearsay = Hearsay()
    stats: Counter = Counter()
    asked_words: dict[str, int] = {}
    examples = []
    for number, dialogue in enumerate(_dialogues(args.corpus, *_span(args.people))):
        last_was_ask = False
        for turn in dialogue:
            heard = _thoughts(turn["text"], "user")
            stats["turns"] += 1
            known = nodes | {node for edge in hearsay.edges() for node in (edge[0], edge[2])}
            unknown = unplaced_words(heard, known)
            stats["unknown_turns"] += bool(unknown)
            stats["single_unknown"] += len(unknown) == 1
            for word in unplaced_words(heard, set()):
                if word.lemma in asked_words:
                    stats["later_seen"] += 1
                    stats["later_placed"] += hearsay.placed(word.lemma, nodes)
            question = clarifying_question(
                heard, known, asked=frozenset(asked_words), last_was_ask=last_was_ask,
                asks=stats["asks"], turns=stats["turns"], people_share=share)
            if question is None:
                last_was_ask = False
                continue
            if last_was_ask:
                stats["asks_in_a_row"] += 1
            word = next(d.argument.head for d in question.dependencies if d.role == "subject")
            stats["asked_twice"] += word.lemma in asked_words
            asked_words[word.lemma] = stats["turns"]
            stats["asks"] += 1
            last_was_ask = True
            answer = _answer(word, world)
            read = [t for text in answer for t in _thoughts(text, "user")]
            edges = answer_edges(word.lemma, read)
            hearsay.hear(f"person-{number}", edges)
            stats["answered"] += bool(edges)
            placed = hearsay.placed(word.lemma, nodes)
            stats["placed"] += placed
            guess = _nearest(word.lemma, edges, around, nodes) if placed else None
            if guess is not None and word.lemma in world_vectors.index:
                rows = world_vectors.vectors
                cosine = rows @ rows[world_vectors.index[word.lemma]]
                near = [w for w, i in sorted(world_vectors.index.items(),
                                             key=lambda item: -cosine[item[1]])
                        if w != word.lemma and w in nodes][:50]
                stats["guess_checked"] += 1
                stats["guess_near10"] += guess in near[:10]
                stats["guess_near50"] += guess in near
            if len(examples) < 25:
                examples.append({
                    "heard": turn["text"], "asked": realize_thought(question)[0].text,
                    "answer": answer, "edges": [list(e) for e in edges], "placed": placed,
                    "guess": guess,
                })
    stats["ask_rate"] = round(stats["asks"] / max(stats["turns"], 1), 4)
    stats["people_share"] = round(share, 4)
    stats["confirmed_edges"] = len(hearsay.confirmed())
    report = {"stats": dict(stats), "examples": examples}
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(json.dumps(dict(stats), ensure_ascii=False))
    for example in examples[:12]:
        print(json.dumps(example, ensure_ascii=False))


if __name__ == "__main__":
    main()
