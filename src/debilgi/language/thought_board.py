"""Transient, source-scoped, non-assertive results of the existing reader.

The first board stage keeps an interpretation otherwise vetoed only because
the action name is unknown. It is not a second parser or a claim. No board
candidate is returned through a proposition-compatible interface. Raw source
order and the native hypothesis remain available while the event is read.
"""

from dataclasses import dataclass, field
import re

from debilgi.language.productive_nlg import ClauseThought


@dataclass(frozen=True, slots=True)
class UnknownName:
    address: str
    observed_surface: str


@dataclass(frozen=True, slots=True)
class BoardCandidate:
    """The role bindings are candidate bindings; absence of a veto is not proof."""

    interpretation: ClauseThought
    unknown_names: tuple[UnknownName, ...]
    source_span: tuple[int, int]
    status: str = "unverified"


@dataclass(eq=False)
class ThoughtBoard:
    source_text: str
    source_event_id: str | None = None
    address_prefix: str = ""
    source_eligible: bool = True
    candidates: list[BoardCandidate] = field(default_factory=list)

    def consider(self, text: str, thought: ClauseThought, addresses: tuple[str, ...]) -> None:
        # Restrict this first stage to the original entire statement. No
        # reconstructed fallback clauses, questions, negation, or conditions.
        if not self.source_eligible:
            return
        raw = self.source_text.removeprefix(self.address_prefix)
        offset = len(self.source_text) - len(raw) + len(raw) - len(raw.lstrip())
        raw = raw.strip()
        if text.strip() != raw or thought.clause_kind != "statement" or (
                thought.negated or thought.scopes or not addresses):
            return
        from debilgi.language.semantic_graph import conditional

        if conditional(thought):
            return
        names = []
        for address in addresses:
            lexeme = (thought.predicate if address == "predicate" else
                      thought.dependencies[int(address.split(":")[1])].argument.head)
            if not lexeme.surface or not re.search(
                    rf"(?<!\w){re.escape(lexeme.surface)}(?!\w)", text, flags=re.I):
                return  # transformed or inferred word has no direct name evidence
            names.append(UnknownName(address, lexeme.surface))
        candidate = BoardCandidate(thought, tuple(names), (offset, offset + len(raw)))
        # The same native read may be reached by different callers. Keep the
        # bounded native alternatives, never merge incompatible bindings.
        if candidate not in self.candidates and len(self.candidates) < 64:
            self.candidates.append(candidate)
