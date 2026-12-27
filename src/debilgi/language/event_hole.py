"""Scoped event-field projection using the existing native proposition matcher.

No new parser, event identity, knowledge store or mathematical solver. The
proof is for a particular prior human report, not independent world truth.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
import re

from debilgi.language.productive_nlg import ClauseThought, ConceptArgument

def clock_spans(text: str) -> tuple:
    """Only whole validated literals, not an arbitrary colon or its fragments."""
    from debilgi.reckoning.time_literal import TOKEN, literal

    found = []
    for m in TOKEN.finditer(text):
        if ":" not in m.group():
            continue
        left = text[m.start()-1] if m.start() else ""
        right = text[m.end()] if m.end() < len(text) else ""
        if any(c and (c.isalnum() or c in "_+-") for c in (left, right)):
            continue
        if (at := literal(m.group(), m.start())) is not None:
            found.append(at)
    return tuple(found)


def exact_amount(argument: ConceptArgument) -> tuple[Fraction, str] | None:
    """Decode only a fully covered scalar + known unit (existing number lesson).

    No clock phase is an amount. Do not infer domain or unit from image/word
    resemblance, and do not discard a preposition, qualification or extra
    operand. This is a mathematical measurement adapter, not a slot resolver.
    """
    from debilgi.reckoning import measures

    if (argument.preposition or argument.modifiers or argument.postmodifiers
            or argument.head.part_of_speech != "clause"):
        return None
    raw = argument.head.surface
    words = raw.split()
    if len(words) != 2 or raw.strip() != raw:
        return None
    first, second = words
    if not second.isalpha():
        return None
    value = measures.number(first)
    if value is None or value < 0 or not measures.is_measure(second):
        return None
    return Fraction(value), measures.lemma(second)[0]


def field_value(argument: ConceptArgument) -> dict:
    """Exact observed value where a supplied reader supports it; no taxonomic guess."""
    raw = argument.head.surface
    amount = exact_amount(argument)
    if amount is not None:
        value, unit = amount
        return {"domain": "amount", "value": str(value), "unit": unit, "raw": raw}
    from debilgi.language.time_spans import time_spans
    clocks = clock_spans(raw)
    if len(clocks) == 1 and time_spans(raw) == ((0, len(raw)),):
        at = clocks[0]
        if not raw[at.end:].strip() and not any(c.isdigit() for c in raw[:at.start]):
            return {"domain": "clock_phase", "value": str(at.seconds), "unit": "second",
                    "raw": raw, "literal_span": (at.start, at.end)}
    # Native counted field: the supplied number lesson, not a digit-only test.
    from debilgi.reckoning import measures
    counted = [measures.number(w.surface) for w in argument.modifiers
               if w.part_of_speech == "number"]
    if len(counted) == 1 and counted[0] is not None:
        return {"domain": "amount", "value": str(counted[0]), "unit": argument.head.lemma,
                "raw": raw, "modifiers": tuple(w.surface for w in argument.modifiers),
                "postmodifiers": tuple(w.surface for w in argument.postmodifiers),
                "preposition": argument.preposition}
    return {"domain": "symbolic", "raw": raw,
            "modifiers": tuple(w.surface for w in argument.modifiers),
            "postmodifiers": tuple(w.surface for w in argument.postmodifiers),
            "preposition": argument.preposition}


def source_occurrence(raw: str, fact: ClauseThought, position: int) -> dict | None:
    """Locate an exact actual field in the cleaned prior conversation source.

    The native parser already admitted the claim. This only certifies which
    original source clause/substring the admitted field belongs to. Cleaned
    text has mentions/URLs removed by existing own_lines; these are not
    byte offsets into the original Discord payload.
    """
    from debilgi.language.semantic_graph import _token_starts
    from debilgi.language.structured_utterance import analyze_structured_utterance

    text = raw.strip()
    structure = analyze_structured_utterance(text)
    starts = _token_starts(structure)
    if not starts or structure.text != text:
        return None
    arg = fact.dependencies[position].argument
    words = (*(w.surface for w in arg.modifiers), arg.head.surface,
             *(w.surface for w in arg.postmodifiers))
    phrase = " ".join((*((arg.preposition,) if arg.preposition else ()), *words))
    if not phrase.strip():
        return None
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(w) for w in phrase.split()) + r"(?!\w)"
    candidates = []
    for match in re.finditer(pattern, text, re.I):
        for c in structure.clauses:
            if (c.predicate_index is None or c.token_end <= c.token_start
                    or c.clause_kind != "statement" or c.negated != fact.negated
                    or c.unsupported or any(scope.operator != "negation" for scope in c.scopes)
                    or structure.tokens[c.predicate_index].lemma != fact.predicate.lemma):
                continue
            last = structure.tokens[c.token_end-1]
            a, b = starts[c.token_start], starts[last.index]+len(last.surface)
            if a <= match.start() < match.end() <= b:
                candidates.append((c, match.span(), match.group(), (a, b)))
    if len(candidates) != 1:
        return None
    clause, span, substring, clause_span = candidates[0]
    represented = {fact.predicate.lemma, fact.predicate.surface.casefold()}
    for dep in fact.dependencies:
        for word in (dep.argument.head, *dep.argument.modifiers, *dep.argument.postmodifiers):
            represented.update((word.lemma, word.surface.casefold()))
        if dep.argument.preposition:
            represented.add(dep.argument.preposition)
    # Keep every actual content word of the selected clause covered by the
    # native claim or exact field. This is not full-source semantic closure.
    residual = []
    for token in structure.tokens[clause.token_start:clause.token_end]:
        at = starts[token.index]
        if span[0] <= at and at+len(token.surface) <= span[1]:
            continue
        if token.lemma in represented or token.surface.casefold() in represented:
            continue
        if any(scope.operator == "negation" and scope.token_index == token.index
               for scope in clause.scopes) and fact.negated:
            continue
        if token.surface[:1].isalnum() and (token.semantic_role == "unassigned_content"
                or token.part_of_speech in {"noun", "verb", "adjective", "adverb", "number",
                                           "pronoun", "participle", "gerund", "particle", "preposition",
                                           "conjunction"}):
            residual.append(token.surface)
    if residual:
        return None
    return {"source_sha256": sha256(text.encode()).hexdigest(), "source_text_kind":
            "cleaned_prior_conversation", "source_clause": clause.clause_index,
            "source_clause_span": clause_span, "field_span": span, "field_text": substring,
            "source_clause_count": len(structure.clauses),
            "coverage": "local_clause_field_only", "local_unrepresented_content": ()}


@dataclass(frozen=True, slots=True)
class EventHole:
    """A scoped reported-event candidate, filled by existing native role matching."""

    status: str
    question: ClauseThought
    record: object | None = None
    fact: ClauseThought | None = None
    filled: ClauseThought | None = None
    role: str | None = None
    alternatives: tuple[tuple[str, str, str], ...] = ()
    residual: tuple[str, ...] = ()
    occurrence: int | None = None
    source_receipt: dict | None = None


def direct_hole(context, goal) -> EventHole | None:
    """A direct, unique, actual preceding reported field, or explicit ambiguity.

    Reuses _answered_by/_asked_of; no independent semantics or solver. The
    current source and any unparsed/conditional/guessed premise are not
    promoted into an observed event. Equal values in distinct source events
    alone do not establish which occurrence was asked about. No global
    modification of the lexical proposition key.
    """
    from debilgi.language import thinking
    from debilgi.language.semantic_graph import (
        _answered_by, _asked_of, _held, _amounts_to, _asks_bare_amount,
        _proof_key, conditional, read_thoughts,
    )

    if (not goal.question_word or not thinking.goes_on()
            or not context.own_lines or not context.meaning_records):
        return None
    asked = tuple(t for t in read_thoughts(
        context.written_prompt or context.prompt, perspective="user")
        if t.clause_kind == "question")
    if len(asked) != 1:
        return None
    q = asked[0]
    if conditional(q) or any(d.role == "unread" for d in q.dependencies):
        return None
    query = context.claim_result.query if context.claim_result is not None else None
    if query is not None and (
            query.exclude_event_id != context.source_event_id
            or query.predicate is not None and query.predicate != q.predicate.lemma
            or query.valid_from or query.valid_to or query.deictic or query.include_history
            or query.predicate_parent):
        return None  # authoritative temporal/identity scope remains with native canonical query

    from debilgi.config import thought_scales_enabled
    if thought_scales_enabled():
        from debilgi.language.canonical_claims import _said_to_asker
        q = _said_to_asker(q, None)

    from debilgi.config import thought_turn_scope_enabled

    same_turn = thought_turn_scope_enabled() and any(
        c.source_event_id == context.source_event_id and
        any(e.startswith("turn-prefix:") for e in c.thought.evidence)
        for c in context.event_hole_claims)
    prior = {source: text for source, text in context.own_lines
             if source != context.source_event_id or same_turn}
    active = {c.claim_id: c for c in context.event_hole_claims
              if c.source_event_id in prior and c.source_kind in {"self_report", "other_report"}
              and query is not None and c.speaker_id == query.speaker_id
              and c.epistemic_status in {"fact", "hypothesis"} and not c.proof.rule_ids
              and c.source_event_id in c.proof.source_event_ids
              and (c.source_event_id != context.source_event_id or
                   same_turn and any(e.startswith("turn-prefix:") for e in c.thought.evidence))}
    # A same-person hypothesis is usable only as an attributed report;
    # disputed claims are not admitted and independent world truth is not inferred.
    if not active:
        return None
    # Current input's unknown content cannot be used to overwrite the existing
    # guards. Where a role matcher did not read a qualifier, retain it as a
    # diagnostic residual and decline the new direct proposal.
    represented = {q.predicate.lemma, q.predicate.surface.casefold()}
    for dep in q.dependencies:
        for word in (dep.argument.head, *dep.argument.modifiers, *dep.argument.postmodifiers):
            represented.update((word.lemma, word.surface.casefold()))
        if dep.argument.preposition:
            represented.add(dep.argument.preposition)
    question_structure = context.structure
    negation_tokens = {scope.token_index for c in question_structure.clauses for scope in c.scopes
                       if scope.operator == "negation"} if q.negated else set()
    residual = tuple(
        token.surface for token in question_structure.tokens
        if token.surface[:1].isalnum() and token.index not in negation_tokens
        and token.lemma not in represented and token.surface.casefold() not in represented
        and (token.semantic_role == "unassigned_content" or token.part_of_speech in {
            "noun", "verb", "adjective", "adverb", "number", "pronoun", "participle",
            "gerund", "particle", "preposition", "conjunction"})
    )
    if residual:
        return EventHole("unresolved_request", q, residual=residual)

    positive, opposite = [], []
    seen = set()
    for record in context.meaning_records:
        if not thinking.goes_on():
            return EventHole("exhausted", q)
        if ((record.kind != "fact" and not (same_turn and record.kind == "attributed_report"
                                             and record.source_event_id == context.source_event_id))
                or record.source_event_id not in prior
                or len(record.claim_ids) != 1 or record.claim_ids[0] not in active):
            continue
        claim = active[record.claim_ids[0]]
        if claim.source_event_id != record.source_event_id:
            continue
        for i, fact in enumerate(record.conclusions):
            key = (record.source_event_id, record.meaning_id, i)
            if key in seen:
                continue
            seen.add(key)
            if (_proof_key(fact) != _proof_key(claim.thought)
                    or fact.clause_kind != "statement" or conditional(fact)
                    or fact.scopes and any(s.operator != "negation" for s in fact.scopes)
                    or set(fact.evidence) & {"guess", "loose", "a_piece"}
                    or any(d.role in {"unread", "condition"} for d in fact.dependencies)):
                continue
            # Non-lexical participant identity is never interchangeable. The
            # historical matcher compares lexical forms; don't use that as
            # a new direct certificate for two unequal bound participants.
            conflict = False
            for dep in q.dependencies:
                if dep.role == q.focus_role:
                    continue
                qref = dep.argument.head.participant_ref
                refs = {f.argument.head.participant_ref for f in fact.dependencies
                        if f.role == dep.role and f.argument.preposition == dep.argument.preposition}
                if qref is not None and qref not in refs:
                    conflict = True
                    break
            if conflict:
                continue
            held = _held(q, fact)
            requested = _asked_of(q, held)
            if _asks_bare_amount(q):
                # Reuse the native requested amount class. A candidate with
                # multiple different measured/count fields isn't a unique hole.
                candidates = [r for r, arg in held.items() if (
                    r in {"direct_object", "unread", "predicate_complement"} and _amounts_to(arg))
                    or exact_amount(arg) is not None]
                if len(candidates) != 1:
                    continue
            role = requested.focus_role
            if role is None or role not in held:
                continue
            if not any(d.role == role for d in requested.dependencies):
                continue
            if sum(d.role == role for d in requested.dependencies) != 1:
                continue
            if any(len([f for f in fact.dependencies if f.role == dep.role]) > 1 and sum(
                    f.role == dep.role and f.argument.preposition == dep.argument.preposition
                    for f in fact.dependencies) != 1 for dep in requested.dependencies):
                continue  # no occurrence proved for that known/requested role
            positions = tuple(i for i, d in enumerate(fact.dependencies)
                              if d.role == role and d.argument == held[role])
            if len(positions) != 1:
                continue
            actual_positions = tuple(i for i, d in enumerate(claim.thought.dependencies)
                                     if d.role == role and d.argument == held[role])
            if len(actual_positions) != 1:
                continue
            location = source_occurrence(prior[record.source_event_id], claim.thought,
                                         actual_positions[0])
            if location is None:
                continue
            location.update({"claim_id": claim.claim_id, "source_kind": claim.source_kind,
                             "claim_dependency_index": actual_positions[0],
                             "source_time": claim.source_time, "speaker_id": claim.speaker_id,
                             "proof_source_events": claim.proof.source_event_ids,
                             "active_claim": True, "claim_conclusion_index": i,
                             "source_scope": ("same_event_preceding_span" if
                                 record.source_event_id == context.source_event_id else
                                 "prior_report"), "identity": claim.subject_ref,
                             **({"preceding_span_receipt": next(e for e in claim.thought.evidence
                                 if e.startswith("turn-prefix:"))}
                                if record.source_event_id == context.source_event_id else {}),
                             "epistemic_status": claim.epistemic_status,
                             "independent_world_proof": False})
            represented_claims = sum(c.source_event_id == record.source_event_id for c in active.values())
            location["active_source_claim_count"] = represented_claims
            if represented_claims < location["source_clause_count"]:
                continue  # known lower bound on unrepresented source clauses; never full coverage
            filled = _answered_by(q, fact)
            if filled is not None:
                # Refill check: the matcher must return the selected actual
                # field, not a different occurrence or a generated value.
                chosen = [d.argument for d in filled.dependencies if d.role == role]
                if len(chosen) != 1 or chosen[0] != held[role]:
                    continue
                positive.append((record, fact, filled, role, positions[0], location))
            elif fact.negated != q.negated and _answered_by(
                    q, replace(fact, negated=q.negated)) is not None:
                # A hypothetical sign change is a comparison only, never a
                # fact. An explicit contrary report blocks a positive scalar
                # answer for this exact grounded event.
                opposite.append((record, fact, role, location))
    alternatives = tuple((r.source_event_id, role, f.dependencies[position].argument.head.surface)
                         for r, f, _, role, position, _ in positive)
    if len(positive) == 1 and not opposite:
        record, fact, filled, role, position, location = positive[0]
        if context.claim_result is not None and (
                any(not (same_turn and record.kind == "attributed_report"
                         and c.claim_id in record.claim_ids
                         and c.source_event_id == context.source_event_id
                         and c.epistemic_status == "hypothesis"
                         and c.polarity == (-1 if fact.negated else 1))
                    for c in context.claim_result.reports)
                or context.claim_result.status == "Known" and any(
                    c.source_event_id != record.source_event_id
                    or c.polarity != (-1 if fact.negated else 1)
                    for c in context.claim_result.claims)):
            return EventHole("unresolved_canonical_scope", q, alternatives=alternatives)
        return EventHole("ready", q, record, fact, filled, role, alternatives,
                         occurrence=position, source_receipt=location)
    if positive or opposite:
        return EventHole("ambiguous" if positive else "opposite_only", q,
                         alternatives=alternatives + tuple(
                            (r.source_event_id, role, "opposite_polarity")
                            for r, _, role, _ in opposite),
                         source_receipt={"opposite": tuple(loc for _, _, _, loc in opposite),
                                         "positive": tuple(loc for *_, loc in positive)})
    return EventHole("unfilled", q, residual=residual)
