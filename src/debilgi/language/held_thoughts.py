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

from debilgi.config import thought_revision_enabled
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
    line has no such link. A held clause whose holder was not read («Вася больше не думает,
    что …» unread) is left out: it is someone's thought, never a fact of its own."""
    all_links = [k for k in structure.clause_links if k.relation == "ccomp"]
    if not all_links:
        return None
    children = {k.child_clause_index for k in all_links}
    held_by_unread = {k.child_clause_index for k in all_links
                      if k.parent_clause_index not in by_clause}
    while True:
        more = {k.child_clause_index for k in all_links
                if k.parent_clause_index in held_by_unread} - held_by_unread
        if not more:
            break
        held_by_unread |= more
    by_clause = {i: t for i, t in by_clause.items() if i not in held_by_unread}
    from debilgi.config import thought_conditions_enabled

    if thought_conditions_enabled():
        # «довожу до сведения, что …» with the rest not understood says nothing worth keeping
        for link in all_links:
            if link.child_clause_index not in by_clause:
                by_clause.pop(link.parent_clause_index, None)
    links = [k for k in all_links if k.parent_clause_index in by_clause
             and k.child_clause_index in by_clause]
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
    before: tuple = ()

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
    held = holdings(thoughts)
    on_it = [h for h in held if proposition_key(h.content, signed=False) == key]
    before: tuple = ()
    if thought_revision_enabled():
        # told in order: the latest word of each one who holds it stands, and what was held
        # in the past («думал») is history, not what anyone holds now; the same for the
        # thought told as so or not — the latest told stands
        on_it, gone = current(on_it)
        if same:
            gone = (*gone, *same[:-1])
            same = same[-1:]
        before = tuple(gone)
    told_so = tuple(t for t in same if t.negated == thought.negated)
    told_not = tuple(t for t in same if t.negated != thought.negated)
    held_for = tuple(h for h in on_it if h.content.negated == thought.negated and not h.negated)
    held_against = tuple(h for h in on_it if h not in held_for)
    holders = {h.holder for h in on_it}
    about = tuple(h for h in held if h not in on_it and h not in before and any(
        d.argument.head.lemma in holders for d in h.content.dependencies))
    stance = ("disputed" if told_so and told_not else "known" if told_so
              else "known_not" if told_not else "unknown")
    return View(thought, told_so, told_not, held_for, held_against, about, stance, before)


def what_holds(question: ClauseThought, thoughts) -> tuple[Held, ...]:
    """«Что думает Вася?»: the holdings by the asked doing and holder (only what is held now,
    when thoughts are revised)."""
    subject = next((d.argument.head.lemma for d in question.dependencies
                    if d.role == "subject"), None)
    held = holdings(thoughts)
    if thought_revision_enabled():
        held = [h for h in current(held)[0] if not h.negated]
    return tuple(h for h in held if h.attitude == question.predicate.lemma
                 and (subject is None or h.holder == subject))


def _stands(attitude: str) -> bool:
    """(``DEBILGI_THOUGHT_PARTS``) «сказала», «узнал»: a doing done once and for all leaves what is
    held standing, unlike «думал», «говорила»."""
    from debilgi.config import thought_parts_enabled
    from debilgi.language.morphology import DEFAULT_MORPHOLOGY

    first = next(iter(DEFAULT_MORPHOLOGY.parse_word(attitude)), None)
    return thought_parts_enabled() and first is not None and "perf" in first.grammemes


def current(held) -> tuple[list, list]:
    """Holdings in told order split into what stands now and what is history: for each one who
    holds and each thought held, the latest word stands («больше не думает» ends «думает»); a
    holding in the past tense is history however late it was told."""
    from debilgi.language.semantic_graph import proposition_key

    latest: dict = {}
    for h in held:
        latest[(h.holder, proposition_key(h.content, signed=False))] = h
    now = [h for h in held if latest[(h.holder, proposition_key(h.content, signed=False))]
           is h and (h.tense != "past" or _stands(h.attitude))]
    return now, [h for h in held if h not in now]
