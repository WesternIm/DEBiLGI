"""The board may support an attributed guess, never a canonical claim.

Use the existing reader, scoped durable observation history and direct
question/role matcher. Nothing here is a new observation or a learned fact.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

from debilgi.language import reading_budget
from debilgi.language.thought_board import ThoughtBoard

_LOOKUP = ContextVar("observed_board_lookup", default=None)


@contextmanager
def observing_boards(lookup):
    token = _LOOKUP.set(lookup)
    try:
        yield
    finally:
        _LOOKUP.reset(token)


def _source(event):
    from debilgi.language.proposition_memory import non_observational_source
    if (event.payload.get("author_is_bot") or event.payload.get("original_content")
            or event.payload.get("unread_fragments") or non_observational_source(
                event.source, event.payload.get("observation_kind"),
                event.payload.get("observation_root_id"))):
        return None
    raw = event.payload.get("content")
    if not isinstance(raw, str) or not reading_budget.readable(event.payload):
        return None
    bot = event.payload.get("bot_user_id")
    prefix = next((p for p in (f"<@{bot}>", f"<@!{bot}>") if raw.startswith(p)), "")
    return raw, prefix


def _read_source(event, raw, prefix):
    """Read an existing source slice under the current deadline, not a new turn."""
    from debilgi.language.semantic_graph import read_thoughts
    current = reading_budget._ACTIVE.get()
    if current is None or current.exhausted():
        return None
    board = ThoughtBoard(raw, source_event_id=event.event_id,
                         address_prefix=prefix, addressing=True, rebuilding=True)
    # The same deadline, no fresh reading allowance for each old observation.
    with reading_budget.reading(replace(current, board=board)):
        read_thoughts(board.raw_view()[0], perspective="user")
    return board


def _match(board, q):
    from debilgi.language.semantic_graph import _answered_by, conditional
    from debilgi.language.event_hole import source_occurrence

    text, offset = board.raw_view()
    for candidate in board.candidates:
        fact = candidate.interpretation
        if (candidate.status != "unverified"
                or not any(n.address == "predicate" for n in candidate.unknown_names)
                or fact.clause_kind != "statement" or fact.negated or fact.scopes
                or conditional(fact) or candidate.source_span != (offset, offset + len(text))
                or any(d.role == "unread" for d in fact.dependencies)):
            continue
        if _answered_by(q, fact) is None:
            continue
        positions = [i for i, d in enumerate(fact.dependencies) if d.role == q.focus_role]
        if len(positions) != 1:
            continue
        at = positions[0]
        # Exact original field and all local clause content accounted for.
        # The existing occurrence validator rejects repeated/ambiguous matches;
        # it certifies the substring, not the unverified role.
        receipt = source_occurrence(text, fact, at)
        if receipt is not None:
            a, b = receipt["field_span"]
            yield (board.source_event_id, text[a:b], text, (offset + a, offset + b))
            continue
        # The existing board can already certify a literal field even when
        # the ordinary reader has an unknown predicate. Keep all its pieces.
        dep = fact.dependencies[at]
        arg = dep.argument
        if arg.preposition:
            continue
        paths = [f"dependency:{at}"]
        for group in ("modifiers", "postmodifiers"):
            paths.extend(f"dependency:{at}:{group}:{j}"
                         for j, _ in enumerate(getattr(arg, group)))
        predicate = board.piece(candidate, "predicate")
        fields = [board.piece(candidate, path) for path in paths]
        if predicate is None or any(x is None for x in fields):
            continue
        fields.sort(key=lambda x: x.token_index)
        if (any(x.clause_index != predicate.clause_index for x in fields)
                or any(y.token_index != x.token_index + 1
                       for x, y in zip(fields, fields[1:]))):
            continue
        a, b = fields[0].raw_span[0], fields[-1].raw_span[1]
        yield (board.source_event_id, board.source_text[a:b], text, (a,b))


async def tentative_answer(event, context, memory):
    from debilgi.config import thought_board_enabled
    from debilgi.language.canonical_claims import Known
    from debilgi.language.semantic_graph import read_thought, conditional
    from debilgi.language.soundness import doubts
    from debilgi.language.turn_scope import preceding_span
    from debilgi.events.models import EventType

    if not thought_board_enabled() or memory is None or event.actor_id is None:
        return None
    from time import monotonic
    budget = reading_budget._ACTIVE.get()
    if budget is None or budget.rejected or budget.until - monotonic() < .2:
        return None
    claim_result = context.claim_result
    if isinstance(claim_result, Known) or (claim_result is not None and (
            claim_result.claims or claim_result.reports)):
        return None
    # No altered request/repair, temporal query, yes/no or scope inference.
    if context.response_options:
        return None
    original = _source(event)
    if original is None:
        return None
    raw, prefix = original
    whole = raw.removeprefix(prefix).strip()
    span = preceding_span(event)
    question = span.question if span is not None else whole
    if context.prompt.casefold() != question.casefold():
        return None
    q = read_thought(question, perspective="user")
    if (q is None or q.clause_kind != "question" or q.focus_role is None
            or q.negated or q.scopes or conditional(q)
            or any(d.role == "unread" for d in q.dependencies)
            or not any(d.role != q.focus_role for d in q.dependencies)
            or set(doubts(q, question)) - {"unknown_doing"}):
        return None
    lookup = _LOOKUP.get()
    boards = []
    if span is not None:
        board = _read_source(event, span.prefix, prefix)
        if board is None:
            return None
        boards.append(board)
    else:
        # A direct question about a prior utterance can use its immediate
        # same-person source, not a stale unmatched board after intervening
        # statements. The journal provides the actual event, even on recovery.
        for old in reversed(await memory.recent_conversation(event)):
            if old.actor_id != event.actor_id or old.event_type not in {
                    EventType.MESSAGE_CREATED, EventType.MESSAGE_REPLIED}:
                continue
            if old.guild_id != event.guild_id or old.channel_id != event.channel_id:
                return None
            original = _source(old)
            if original is None:
                return None
            old_raw, old_prefix = original
            board = lookup(old.event_id) if lookup is not None else None
            if board is not None:
                if (not board.source_eligible or board.source_event_id != old.event_id
                        or board.source_text != old_raw):
                    return None
            else:
                board = _read_source(old, old_raw, old_prefix)
            if board is not None:
                boards.append(board)
            break
    found = set()
    for board in boards:
        found.update(_match(board, q))
    if len(found) != 1:
        return None
    source_event, value, quote, field = found.pop()
    # A quote is a source receipt, not a generated proposition. The explicit
    # uncertainty operator is part of the requested presentation of the guess.
    return (f"Наверное, {value}. «{quote}»",
            {"source_event": source_event, "field_span": field,
             "status": "unverified", "operation": "native_direct_match",
             "requested_role": q.focus_role})
