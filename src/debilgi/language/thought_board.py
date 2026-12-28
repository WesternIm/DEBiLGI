"""Transient, source-scoped, non-assertive results of the existing reader.

The first board stage keeps an interpretation otherwise vetoed only because
the action name is unknown. It is not a second parser or a claim. No board
candidate is returned through a proposition-compatible interface. Raw source
order and the native hypothesis remain available while the event is read.
"""

from dataclasses import dataclass, field, replace
import re

from debilgi.language.productive_nlg import ClauseThought


@dataclass(frozen=True, slots=True)
class UnknownName:
    address: str
    observed_surface: str


@dataclass(frozen=True, slots=True)
class SourceAddress:
    """An occurrence in raw source, not proof of the candidate's semantic role."""

    address: str
    token_index: int
    clause_index: int | None
    raw_span: tuple[int, int]
    raw_surface: str


@dataclass(frozen=True, slots=True)
class BoardCandidate:
    """The role bindings are candidate bindings; absence of a veto is not proof."""

    interpretation: ClauseThought
    unknown_names: tuple[UnknownName, ...]
    source_span: tuple[int, int]
    status: str = "unverified"
    source_addresses: tuple[SourceAddress, ...] = ()


@dataclass(frozen=True, slots=True)
class RoleDispute:
    candidate: BoardCandidate
    address: SourceAddress
    disputed_role: str
    native_role: str
    status: str = "unresolved"


@dataclass(frozen=True, slots=True)
class RoleReview:
    """A non-assertive comparison of a native role proposal and its full guard."""
    candidate: BoardCandidate
    address: SourceAddress
    disputed_role: str
    proposed_role: str
    alternative: ClauseThought
    doubts: tuple[str, ...]
    status: str = "unverified"


@dataclass(eq=False)
class ThoughtBoard:
    source_text: str
    source_event_id: str | None = None
    address_prefix: str = ""
    source_eligible: bool = True
    candidates: list[BoardCandidate] = field(default_factory=list)
    addressing: bool = False
    rebuilding: bool = False
    reviewing: bool = False
    role_reviews: list[RoleReview] = field(default_factory=list)
    role_disputes: list[RoleDispute] = field(default_factory=list)
    _raw_frames: dict = field(default_factory=dict, repr=False)
    # Object identity (including strong reference) prevents accidental id
    # reuse and prevents a finished spelling from posing as a source token.
    _tokens: dict = field(default_factory=dict, repr=False)
    _lexemes: dict = field(default_factory=dict, repr=False)
    _parse_cache: dict = field(default_factory=dict, repr=False)
    _derived_views: set = field(default_factory=set, repr=False)
    _raw_tokens: dict = field(default_factory=dict, repr=False)
    _origin_tokens: dict = field(default_factory=dict, repr=False)

    def raw_view(self) -> tuple[str, int]:
        raw = self.source_text.removeprefix(self.address_prefix)
        offset = len(self.source_text) - len(raw) + len(raw) - len(raw.lstrip())
        return raw.strip(), offset

    @staticmethod
    def _monotone_positions(source, view):
        """Earliest and latest ordered embeddings; only equal bounds identify an occurrence."""
        earliest, cursor = [], 0
        for word in view:
            while cursor < len(source) and source[cursor] != word:
                cursor += 1
            if cursor == len(source):
                return None
            earliest.append(cursor)
            cursor += 1
        latest, cursor = [], len(source) - 1
        for word in reversed(view):
            while cursor >= 0 and source[cursor] != word:
                cursor -= 1
            if cursor < 0:
                return None
            latest.append(cursor)
            cursor -= 1
        return tuple(a if a == b else None for a, b in zip(earliest, reversed(latest), strict=True))

    def register_derived(self, parent: str, child: str) -> None:
        """Called at existing deletion/slice operations, before the child is read."""
        if not (self.addressing and self.rebuilding and self.source_eligible):
            return
        raw, _ = self.raw_view()
        if parent != raw and parent not in self._derived_views:
            return
        if child == parent or len(self._derived_views) >= 128:
            return
        from debilgi.language.tokenizer import exact_token_spans, tokenize

        parent_tokens, child_tokens = tokenize(parent), tokenize(child)
        if not child_tokens or exact_token_spans(parent, parent_tokens) is None or (
                exact_token_spans(child, child_tokens) is None):
            return
        if self._monotone_positions(parent_tokens, child_tokens) is not None:
            self._derived_views.add(child)

    def register_structure(self, structure) -> None:
        if not self.addressing or not self.source_eligible:
            return
        raw, offset = self.raw_view()
        view = structure.text
        if view != raw and not (self.rebuilding and view in self._derived_views):
            return
        from debilgi.language.tokenizer import exact_token_spans, tokenize

        tokens = structure.tokens
        if any(t.index != i for i, t in enumerate(tokens)):
            return
        surfaces = tuple(t.surface for t in tokens)
        spans = exact_token_spans(view, surfaces)
        if spans is None:
            return
        if view == raw:
            if self.reviewing:
                self._raw_frames.update((frame.clause_index, frame) for frame in structure.clauses)
            for token, (a, b) in zip(tokens, spans, strict=True):
                if len(self._tokens) >= 1024:
                    break
                self._tokens[id(token)] = (token, (offset + a, offset + b), raw[a:b])
                if self.rebuilding:
                    self._raw_tokens.setdefault(token.index, token)
            return
        raw_surfaces = tokenize(raw)
        raw_spans = exact_token_spans(raw, raw_surfaces)
        positions = self._monotone_positions(raw_surfaces, surfaces)
        if raw_spans is None or positions is None:
            return
        for token, original_index in zip(tokens, positions, strict=True):
            if len(self._tokens) >= 1024:
                break
            if original_index is None or original_index not in self._raw_tokens:
                continue
            original = self._raw_tokens[original_index]
            a, b = raw_spans[original_index]
            if original.surface != token.surface:
                continue
            self._tokens[id(token)] = (token, (offset + a, offset + b), raw[a:b])
            self._origin_tokens[id(token)] = original

    def register_lexeme(self, token, lexeme) -> None:
        if (entry := self._tokens.get(id(token))) is not None and entry[0] is token:
            if len(self._lexemes) < 1024:
                self._lexemes[id(lexeme)] = (lexeme, self._origin_tokens.get(id(token), token),
                                               entry[1], entry[2])

    def source_address(self, lexeme, path: str) -> SourceAddress | None:
        entry = self._lexemes.get(id(lexeme))
        if entry is None or entry[0] is not lexeme:
            return None
        _, token, span, surface = entry
        a, b = span
        if self.source_text[a:b] != surface:
            return None
        return SourceAddress(path, token.index, token.clause_index, span, surface)

    def addresses(self, thought) -> tuple[SourceAddress, ...]:
        fields = [("predicate", thought.predicate)]
        for i, dep in enumerate(thought.dependencies):
            fields.append((f"dependency:{i}", dep.argument.head))
            for group in ("modifiers", "postmodifiers"):
                fields.extend((f"dependency:{i}:{group}:{j}", word)
                              for j, word in enumerate(getattr(dep.argument, group)))
        return tuple(at for path, word in fields if (at := self.source_address(word, path)))

    def piece(self, candidate: BoardCandidate, address: str) -> SourceAddress | None:
        """Source-local retrieval; absent or ambiguous evidence stays unresolved."""
        if not self.source_eligible or not any(c is candidate for c in self.candidates):
            return None
        hits = [a for a in candidate.source_addresses if a.address == address]
        return hits[0] if len(hits) == 1 and self.source_text[
            hits[0].raw_span[0]:hits[0].raw_span[1]] == hits[0].raw_surface else None

    def consider(self, text: str, thought: ClauseThought, addresses: tuple[str, ...]) -> None:
        # Restrict this first stage to the original entire statement. No
        # reconstructed fallback clauses, questions, negation, or conditions.
        if not self.source_eligible:
            return
        raw, offset = self.raw_view()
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
        candidate = BoardCandidate(thought, tuple(names), (offset, offset + len(raw)),
                                   source_addresses=self.addresses(thought) if self.addressing else ())
        # The same native read may be reached by different callers. Keep the
        # bounded native alternatives, never merge incompatible bindings.
        if candidate not in self.candidates and len(self.candidates) < 64:
            self.candidates.append(candidate)


    def consider_role(self, text, thought, reasons, check, beside) -> None:
        """Offer one addressed dependency to the existing whole-line guard.

        A role already supplied by the native raw clause is an alternative,
        not a new role rule or an independent witness. Keep both readings.
        """
        if not (self.reviewing and self.addressing and self.rebuilding and self.source_eligible):
            return
        raw, offset = self.raw_view()
        if text.strip() != raw or thought.clause_kind != "statement" or thought.negated or thought.scopes:
            return
        from debilgi.language.semantic_graph import conditional
        if conditional(thought) or len(reasons) != 1 or not reasons[0].startswith("form:"):
            return
        role = reasons[0].split(":", 1)[1]
        indices = [i for i, dep in enumerate(thought.dependencies) if dep.role == role]
        if len(indices) != 1:
            return
        i = indices[0]
        dep = thought.dependencies[i]
        source = self.source_address(dep.argument.head, f"dependency:{i}")
        predicate = self.source_address(thought.predicate, "predicate")
        if not source or not predicate or source.clause_index is None or source.clause_index != predicate.clause_index:
            return
        token = self._raw_tokens.get(source.token_index)
        if token is None or self._raw_tokens.get(predicate.token_index) is None:
            return
        frame = self._raw_frames.get(source.clause_index)
        if (frame is None or frame.negated or frame.scopes or frame.unsupported
                or frame.clause_kind != "statement" or frame.predicate_index != predicate.token_index):
            return
        alternative_role = token.semantic_role
        candidate = BoardCandidate(thought, (), (offset, offset + len(raw)),
                                   source_addresses=self.addresses(thought))
        if candidate not in self.candidates and len(self.candidates) < 64:
            self.candidates.append(candidate)
        candidate = next((c for c in self.candidates if c == candidate), None)
        if candidate is None or len(self.role_disputes) >= 16:
            return
        at = self.piece(candidate, source.address)
        if at is None:
            return
        dispute = RoleDispute(candidate, at, role, alternative_role)
        if dispute in self.role_disputes:
            return
        self.role_disputes.append(dispute)
        # A replacement must be a native existing frame field, not a
        # prepositional subfield, a marker, or a second predicate.
        from debilgi.language.soundness import _FORMS
        if (alternative_role == "predicate" or alternative_role not in _FORMS
                or alternative_role == role or dep.argument.preposition
                or any(d.role == alternative_role or d.head is not None for d in thought.dependencies)):
            return
        if len(self.role_reviews) >= 16:
            return
        # Consume the retained piece rather than reconstruct its location.
        alternative = replace(thought, dependencies=tuple(
            replace(d, role=alternative_role) if j == i else d
            for j, d in enumerate(thought.dependencies)))
        self.role_reviews.append(RoleReview(candidate, at, role, alternative_role,
                                            alternative, check(alternative, text, beside)))
