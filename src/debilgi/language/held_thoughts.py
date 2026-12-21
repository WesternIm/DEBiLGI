"""Thoughts as objects (``DEBILGI_THOUGHT_BELIEFS``): what someone holds, says or doubts.

«Вася думает, что Тимур врёт» is not two facts. The clause after «что» is a thought of its own,
a node of the web («⟦t…⟧»), and the holding thought («думать», subject Вася) takes it in its
role ``content``. The content is kept in the same records with ``clause_kind`` ``content``: it
is Вася's, never a fact of the agent's, and a content may in turn hold a thought («я думаю, что
Вася считает, что Маша его любит»). Who holds it is the holding thought's subject; who told it,
and when, is the record's own source and time; the agent's own view of a content is a thought
too, held by the agent (``own_view``). No word of a list makes a verb a holding one: any verb
whose clause takes a «что»-clause, as the parser links it, holds that clause.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

from debilgi.language.productive_nlg import (
    ClauseThought,
    ConceptArgument,
    ConceptLexeme,
    SemanticDependency,
)

CONTENT = "content"
_NODE = "⟦{}⟧"


def node_of(thought: ClauseThought) -> str:
    """The node a thought is in the web: the same thought, the same node, by its key (and,
    nested, by its own content's)."""
    from debilgi.language.semantic_graph import proposition_key

    return _NODE.format(hashlib.sha1(repr(proposition_key(thought)).encode()).hexdigest()[:10])


def is_node(lemma: str) -> bool:
    return lemma.startswith("⟦") and lemma.endswith("⟧")


def holding(holder: ClauseThought, content: ClauseThought) -> ClauseThought:
    """The holding thought with its content put in as a node."""
    lexeme = ConceptLexeme(node_of(content), "что", "thought", (), "thought")
    return replace(holder, dependencies=(
        *holder.dependencies, SemanticDependency(CONTENT, ConceptArgument(lexeme))))


def nest(structure, by_clause: dict[int, ClauseThought]) -> tuple[ClauseThought, ...] | None:
    """The thoughts of a line whose clauses hold one another (``ccomp`` links): each child is
    the content of its parent, the deepest first, and stays only a content. ``None`` when the
    line has no such link or a clause of one was not read."""
    links = [k for k in structure.clause_links if k.relation == "ccomp"]
    if not links or any(k.parent_clause_index not in by_clause
                        or k.child_clause_index not in by_clause for k in links):
        return None
    children = {k.child_clause_index for k in links}
    done: dict[int, ClauseThought] = {}

    def built(index: int) -> ClauseThought:
        if index in done:
            return done[index]
        thought = by_clause[index]
        for link in links:
            if link.parent_clause_index == index:
                thought = holding(thought, built(link.child_clause_index))
        done[index] = thought
        return thought

    out = []
    for index in sorted(by_clause):
        thought = built(index)
        out.append(replace(thought, clause_kind=CONTENT) if index in children else thought)
    return tuple(out)


def asserted(thoughts) -> tuple[ClauseThought, ...]:
    """What is told as so: the contents someone holds left out."""
    return tuple(t for t in thoughts if t.clause_kind != CONTENT)


def contents(thoughts) -> dict[str, ClauseThought]:
    """Node → the content thought it stands for."""
    return {node_of(t): t for t in thoughts if t.clause_kind == CONTENT}


@dataclass(frozen=True, slots=True)
class Held:
    """One holding of a thought, as the web has it: who holds it, by what doing («думать»,
    «говорить»), whether «не», when (the holding's own tense), the content, and the record it
    is (for who told it and when)."""

    holder: str
    attitude: str
    negated: bool
    tense: str
    content: ClauseThought
    record: ClauseThought


def holdings(thoughts) -> tuple[Held, ...]:
    """Every holding thought with its content found."""
    found = contents(thoughts)
    out = []
    for thought in thoughts:
        if thought.clause_kind == "question":
            continue
        for dependency in thought.dependencies:
            node = dependency.argument.head.lemma
            if dependency.role != CONTENT or node not in found:
                continue
            holder = next((d.argument.head.lemma for d in thought.dependencies
                           if d.role == "subject"), "")
            out.append(Held(holder, thought.predicate.lemma, thought.negated,
                            dict(thought.predicate.features).get("tense", "present"),
                            found[node], thought))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class View:
    """The agent's own view of a thought: the holdings for it and against it (the same thought
    with «не»), the holdings of other thoughts about the ones who hold it, whether anyone told
    it as so, and what the agent makes of it: ``known`` only when told as so; otherwise
    ``unknown`` — someone's thinking it is not its being so."""

    thought: ClauseThought
    told_so: tuple[ClauseThought, ...]
    told_not: tuple[ClauseThought, ...]
    held_for: tuple[Held, ...]
    held_against: tuple[Held, ...]
    about_holders: tuple[Held, ...]
    stance: str

    def as_thought(self) -> ClauseThought:
        """The view as a thought the agent holds: «знать» (that it is so), with «не» when it
        does not know, its content the thought itself — a node like any other."""
        me = ConceptLexeme("я", "я", "pronoun", (), None, "speaker")
        know = ConceptLexeme("знать", "знаю", "verb", (("tense", "present"),))
        own = ClauseThought(know, (SemanticDependency("subject", ConceptArgument(me)),),
                            negated=self.stance != "known", confidence=1.0,
                            evidence=tuple(f"held_by:{h.holder}" for h in (
                                *self.held_for, *self.held_against)))
        return holding(own, self.thought)


def own_view(thought: ClauseThought, thoughts) -> View:
    """What the agent makes of a thought, from all it was told: who holds it, who holds it
    the other way, who holds a thought about those who hold it, and whether anyone told it as
    so (then it is ``known``, or ``disputed`` when told both ways)."""
    from debilgi.language.semantic_graph import proposition_key

    key = proposition_key(thought, signed=False)
    same = [t for t in asserted(thoughts) if t.clause_kind != "question"
            and proposition_key(t, signed=False) == key]
    told_so = tuple(t for t in same if t.negated == thought.negated)
    told_not = tuple(t for t in same if t.negated != thought.negated)
    held = holdings(thoughts)
    on_it = [h for h in held if proposition_key(h.content, signed=False) == key]
    held_for = tuple(h for h in on_it if h.content.negated == thought.negated and not h.negated)
    held_against = tuple(h for h in on_it if h not in held_for)
    holders = {h.holder for h in on_it}
    about = tuple(h for h in held if h not in on_it and any(
        d.argument.head.lemma in holders for d in h.content.dependencies))
    stance = ("disputed" if told_so and told_not else "known" if told_so
              else "known_not" if told_not else "unknown")
    return View(thought, told_so, told_not, held_for, held_against, about, stance)


def what_holds(question: ClauseThought, thoughts) -> tuple[Held, ...]:
    """«Что думает Вася?»: the holdings by the asked doing and holder."""
    subject = next((d.argument.head.lemma for d in question.dependencies
                    if d.role == "subject"), None)
    return tuple(h for h in holdings(thoughts) if h.attitude == question.predicate.lemma
                 and (subject is None or h.holder == subject))
