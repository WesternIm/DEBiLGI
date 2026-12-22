"""Task-scoped comprehension: interpret a request before acquiring its evidence.

Definitions are lexical evidence, not proof that a question can be answered.
Only dependencies of the current task are explored; dictionary prose never
recursively creates new lookup obligations.
"""

from __future__ import annotations

from dataclasses import dataclass



@dataclass(frozen=True, slots=True)
class TaskDependency:
    key: str
    kind: str
    target: str
    dependencies: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    resolved: bool = False


@dataclass(frozen=True, slots=True)
class DependencyFrontier:
    pending: tuple[TaskDependency, ...]
    cycles: tuple[tuple[str, ...], ...] = ()
    limited: bool = False


def dependency_frontier(
    nodes: tuple[TaskDependency, ...], root: str, *, max_depth: int = 8, max_nodes: int = 64,
) -> DependencyFrontier:
    """Return actionable leaves; neither a cycle nor a limit proves completion."""
    indexed = {node.key: node for node in nodes}
    pending: dict[str, TaskDependency] = {}
    visited: set[str] = set()
    cycles: list[tuple[str, ...]] = []
    limited = False

    def visit(key: str, path: tuple[str, ...]) -> None:
        nonlocal limited
        if key in path:
            cycles.append((*path[path.index(key):], key))
            return
        if key in visited:
            return
        if len(path) > max_depth or len(visited) >= max_nodes:
            limited = True
            return
        visited.add(key)
        node = indexed.get(key, TaskDependency(key, "missing_dependency", key))
        if node.resolved:
            return
        unmet = tuple(d for d in node.dependencies if not (
            d in indexed and indexed[d].resolved
        ))
        if unmet:
            for dependency in unmet:
                visit(dependency, (*path, key))
        else:
            pending[key] = node

    visit(root, ())
    return DependencyFrontier(tuple(pending.values()), tuple(cycles), limited)


@dataclass(frozen=True, slots=True)
class ComprehensionTask:
    goal: str
    answer_slot: str | None
    nodes: tuple[TaskDependency, ...]
    lexical_states: tuple[tuple[str, str], ...]
    incidental_terms: tuple[str, ...]
    antecedent: str | None = None

    @property
    def frontier(self) -> DependencyFrontier:
        return dependency_frontier(self.nodes, "answer")

    @property
    def interpretation_ready(self) -> bool:
        return all(n.resolved for n in self.nodes if n.kind not in {"answer", "evidence"})

    @property
    def answer_ready(self) -> bool:
        frontier = self.frontier
        return not frontier.pending and not frontier.cycles and not frontier.limited

    @property
    def comprehension_score(self) -> float:
        requirements = tuple(n for n in self.nodes if n.kind not in {"answer", "evidence"})
        return sum(n.resolved for n in requirements) / max(1, len(requirements))

    @property
    def lookup_terms(self) -> tuple[str, ...]:
        return tuple(n.target for n in self.frontier.pending if n.kind == "lexical_meaning")

    @property
    def research_allowed(self) -> bool:
        frontier = self.frontier
        return self.goal != "explain_previous" and not (
            frontier.cycles or frontier.limited
            or any(n.kind in {"referent", "dialogue_goal", "sense_selection"}
                   for n in frontier.pending)
        )
