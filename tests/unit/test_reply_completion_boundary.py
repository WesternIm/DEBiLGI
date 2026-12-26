"""The seal is a narrow completion-time fact, not a cache or a new read allowance."""
import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace as NS

import pytest

from debilgi.discord.replies import _ReplyCompletion
from debilgi.events.models import Event, EventType
from debilgi.experience.models import PreparedReply
from debilgi.language import reading_budget
from debilgi.language.arbitration import ArbitrationDecision
from debilgi.language.structured_utterance import UnresolvedSlot


def fixture():
    service = object()
    e = Event("e", 1, 2, 3, 4, EventType.MESSAGE_CREATED,
              datetime.now(UTC), {"content": "query", "bot_mentioned": True}, "test")
    winner = NS(candidate_id="candidate", text="grounded",
                metadata={"communicative_status": "inform", "reader_checked": True})
    score = NS(candidate=winner, eligible=True, answer_status="grounded_answer")
    d = ArbitrationDecision("d", "e", winner, (score,), "profile", 1, 0.0, False, "test")
    c = NS(prompt="query", turn_prompt="query", focus_reason="current_turn")
    structure = NS(text="query", supported=True, tokens=("token",),
                   unresolved_slots=(UnresolvedSlot(0, "question_target", "requested_slot"),))
    p = PreparedReply("grounded", "intent", ("grounded",), "genome", 1,
                      response_source="arbitrated:semantic_reasoning", arbitration_decision_id="d",
                      winner_candidate_id="candidate", assertion_experience={"source": ["event"]})
    return service, e, d, c, structure, p


def captured(service, event, budget):
    receipt = _ReplyCompletion(service, event, budget)
    receipt.remember_request(service, event, "query", 600)
    return receipt


@pytest.fixture
def clock(monkeypatch):
    now = [1.0]
    monkeypatch.setattr(reading_budget, "monotonic", lambda: now[0])
    return now


async def test_exact_in_budget_completion_survives_only_post_completion_delay(clock):
    service, e, d, c, structure, p = fixture()
    b = reading_budget.Budget(5.0)
    with reading_budget.reading(b):
        seal = captured(service, e, b)
        seal.selected(service, e, c, structure, d, repaired=False)
        seal.seal(service, e, p, d)
        assert seal.prepared is p and seal.completed_at == 1.0 and seal.deadline == 5.0
        clock[0] = 6.0
        assert seal.permits(service, e, p)
        assert b.until == 5.0 and not b.rejected
        assert not seal.permits(service, e, p)  # receipt was consumed
        assert not seal.permits(service, e, replace(p))  # equal is not identical
        assert not seal.permits(service, replace(e), p)
        with reading_budget.reading(reading_budget.Budget(5.0)):
            assert not seal.permits(service, e, p)
        async def other_task():
            return seal.permits(service, e, p)
        assert not await asyncio.create_task(other_task())
        # A later real cooperative rejection is sticky, even for a sealed object.
        with pytest.raises(reading_budget.Unread):
            reading_budget.check()
        assert b.rejected and not seal.permits(service, e, p)
        seal.close()
        assert not seal.permits(service, e, p)


async def test_computation_finishing_after_original_deadline_cannot_seal(clock):
    service, e, d, c, structure, p = fixture()
    b = reading_budget.Budget(5.0)
    with reading_budget.reading(b):
        seal = captured(service, e, b)
        seal.selected(service, e, c, structure, d, repaired=False)
        clock[0] = 5.0
        with pytest.raises(reading_budget.Unread):
            seal.seal(service, e, p, d)
        assert b.rejected and b.until == 5.0 and seal.prepared is None
        assert not seal.permits(service, e, p)


@pytest.mark.parametrize("case", ["unsupported", "missing_argument", "focused", "repair", "unknown",
                                  "ineligible", "fallback", "unread_fragments", "wrong_decision",
                                  "express_limit", "reader_unchecked", "hypothesis"])
async def test_partial_unknown_or_unadmitted_result_stays_on_original_check(clock, case):
    service, e, d, c, structure, p = fixture()
    if case == "unsupported": structure.supported = False
    if case == "missing_argument":
        structure.unresolved_slots = (UnresolvedSlot(0, "subject", "missing_argument"),)
    if case == "focused": c.turn_prompt = "other turn"
    if case == "unknown": d.scores[0].answer_status = "knowledge_limit"
    if case == "ineligible": d.scores[0].eligible = False
    if case == "express_limit": d.winner.metadata["communicative_status"] = "express_limit"
    if case == "reader_unchecked": d.winner.metadata["reader_checked"] = False
    if case == "hypothesis": d.winner.metadata["epistemic_status"] = "hypothesis"
    if case == "fallback": d = replace(d, used_fallback=True)
    if case == "unread_fragments": e.payload["unread_fragments"] = 1
    b = reading_budget.Budget(5.0)
    with reading_budget.reading(b):
        seal = captured(service, e, b)
        seal.selected(service, e, c, structure, d, repaired=case == "repair")
        seal.seal(service, e, p, replace(d) if case == "wrong_decision" else d)
        assert seal.prepared is None
        clock[0] = 6.0
        assert not seal.permits(service, e, p)
        with pytest.raises(reading_budget.Unread): reading_budget.check()


@pytest.mark.parametrize("change", ["payload", "prepared_metadata", "deadline", "closed"])
async def test_mutation_after_seal_invalidates_its_use(clock, change):
    service, e, d, c, structure, p = fixture()
    b = reading_budget.Budget(5.0)
    with reading_budget.reading(b):
        seal = captured(service, e, b)
        seal.selected(service, e, c, structure, d, repaired=False)
        seal.seal(service, e, p, d)
        assert seal.prepared is p
        if change == "payload": e.payload["content"] = "another question"
        if change == "prepared_metadata": p.assertion_experience["source"].append("unverified")
        if change == "deadline": b.until = 4.0
        if change == "closed": seal.close()
        clock[0] = 6.0
        assert not seal.permits(service, e, p)


@pytest.mark.parametrize("change", [None, "provenance", "text", "proposal", "reason", "diagnostic_provenance"])
async def test_personal_surface_choice_copy_must_preserve_admission_and_provenance(clock, change):
    service, e, d, c, structure, p = fixture()
    candidate = d.winner
    candidate.proposal = object()
    candidate.source, candidate.renderer, candidate.speech_act = "observed", "renderer", "answer"
    candidate.source_confidence, candidate.required_facts, candidate.key_points = 1.0, (), ()
    candidate.metadata = {**candidate.metadata, "premises": ["origin"], "diagnostic": {"evidence_ids": ("origin",), "surface_choice": None}}
    picked = NS(**vars(candidate))
    picked.metadata = {**candidate.metadata, "surface_choice": {"why": "style"}, "diagnostic": {**candidate.metadata["diagnostic"], "surface_choice": {"why": "style"}}}
    reason = "personal_surface_choice"
    if change == "provenance": picked.metadata["premises"] = ["other"]
    if change == "diagnostic_provenance": picked.metadata["diagnostic"]["evidence_ids"] = ("other",)
    if change == "text": picked.text = "changed answer"
    if change == "proposal": picked.proposal = object()
    if change == "reason": reason = "other"
    d = replace(d, winner=picked, selection_reason=reason)
    b = reading_budget.Budget(5.0)
    with reading_budget.reading(b):
        seal = captured(service, e, b)
        seal.selected(service, e, c, structure, d, repaired=False)
        seal.seal(service, e, p, d)
        assert (seal.prepared is p) == (change is None)


async def test_cancel_owner_during_actual_trace_await_and_later_request_has_new_receipt(clock):
    from unittest.mock import AsyncMock, Mock

    from debilgi.discord.replies import SafeMentionReplyService, _REPLY_COMPLETION
    from debilgi.discord.reply_workflow import ReplyWorkflow
    from debilgi.language.context_gate import WorkingMemoryContextGate
    from debilgi.language.semantic_graph import HEARD_ISLANDS

    _, e, d, c, structure, p = fixture()
    service = object.__new__(SafeMentionReplyService)
    service.enabled = True
    service._semantic_assimilation = None
    service._context_gate = WorkingMemoryContextGate(None)
    service._held_steps = {}
    service._trace_begin = AsyncMock()
    service._reading_notice = Mock(side_effect=AssertionError("cancellation is not unread"))
    entered = asyncio.Event()
    blocked = asyncio.Event()
    receipts = []
    scopes_after = []

    async def persist(event_id, **details):
        assert details["stage"] == "prepared"
        if event_id == e.event_id:
            entered.set()
            await blocked.wait()

    service._response_traces = NS(step=persist)

    async def make_prepared(event):
        # The semantic production result is a small fixture; actual guarantee,
        # hearing scopes, thinking scope and _trace_step await are unchanged.
        decision = replace(d, event_id=event.event_id)
        candidate = replace(p, intent_id=event.event_id)
        receipt = _REPLY_COMPLETION.get()
        receipt.remember_request(service, event, "query", 600)
        await service._context_gate.observe(event)
        receipt.selected(service, event, c, structure, decision, repaired=False)
        assert await receipt.capture_focus(service, event, decision)
        receipt.seal(service, event, candidate, decision)
        assert receipt.prepared is candidate
        receipts.append(receipt)
        await service._trace_step(event.event_id, stage="prepared", component="safe_reply_service",
                                  status="ready", summary="actual trace persistence boundary")
        return candidate

    service._prepare_reply = make_prepared
    previous_hearing = object()

    async def owner(event):
        token = HEARD_ISLANDS.set(previous_hearing)
        try:
            with reading_budget.reading(reading_budget.Budget(5.0)):
                try:
                    return await service.prepare_guaranteed_reply(event)
                finally:
                    scopes_after.append((HEARD_ISLANDS.get() is previous_hearing,
                                         _REPLY_COMPLETION.get() is None))
        finally:
            HEARD_ISLANDS.reset(token)

    task = asyncio.create_task(owner(e))
    await asyncio.wait_for(entered.wait(), 1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not receipts[0].active and receipts[0].prepared is None
    assert scopes_after == [(True, True)]
    service._reading_notice.assert_not_called()

    later = replace(e, event_id="different-event")
    prepared = await owner(later)
    assert prepared is not None and prepared.intent_id == "different-event"
    assert len(receipts) == 2 and receipts[0] is not receipts[1]
    assert not receipts[1].active and receipts[1].prepared is None
    assert scopes_after == [(True, True), (True, True)]

    # Delivery's real validate entry point still consults its latest context
    # provider and obeys a withheld decision; receipt is not delivery authority.
    gate = NS(evaluate=AsyncMock(return_value=NS(allowed=False, text=None, reason="changed context")))
    traces = NS(step=AsyncMock(), finish=AsyncMock())
    workflow = ReplyWorkflow(NS(), None, service, gate, traces)
    assert await workflow.validate(later, prepared) is None
    gate.evaluate.assert_awaited_once()
    traces.finish.assert_awaited_once()


@pytest.mark.parametrize("changed", [False, True])
async def test_late_receipt_bound_to_real_channel_focus_snapshot(clock, changed):
    from debilgi.language.context_gate import WorkingMemoryContextGate

    _, e, d, c, structure, p = fixture()
    gate = WorkingMemoryContextGate(None)
    await gate.observe(e)
    service = NS(_context_gate=gate)
    b = reading_budget.Budget(5.0)
    with reading_budget.reading(b):
        receipt = captured(service, e, b)
        receipt.selected(service, e, c, structure, d, repaired=False)
        assert await receipt.capture_focus(service, e, d)
        receipt.seal(service, e, p, d)
        assert not await receipt.permits_late(service, e, p)  # ordinary path uses original check
        if changed:
            await gate.set_pending_question(e.guild_id, e.channel_id, e.actor_id, "new question")
        clock[0] = 6.0
        assert (await receipt.permits_late(service, e, p)) is not changed
        assert b.until == 5.0


@pytest.mark.parametrize("scenario", ["direct", "initial_capital", "restated", "reconsidered", "embedded_rewrite",
                                       "truncated_raw", "truncated_projection"])
async def test_receipt_requires_original_untruncated_current_turn(clock, scenario):
    service, e, d, c, structure, p = fixture()
    b = reading_budget.Budget(5.0)
    limit = 600
    original = "query"
    if scenario == "initial_capital":
        c.prompt = c.turn_prompt = structure.text = "Query"
        c.focus_reason = "embedded_question"
    if scenario == "restated":
        c.prompt = c.turn_prompt = structure.text = "another request"
        c.focus_reason = "thinking_restatement"
    if scenario == "reconsidered":
        c.focus_reason = "thinking_reconsider"
    if scenario == "embedded_rewrite":
        c.prompt = c.turn_prompt = structure.text = "another request"
        c.focus_reason = "embedded_question"
    if scenario == "truncated_raw":
        e.payload["content"] = "query" + "x" * limit
    if scenario == "truncated_projection":
        limit = len(original)
    with reading_budget.reading(b):
        receipt = _ReplyCompletion(service, e, b)
        receipt.remember_request(service, e, original, limit)
        receipt.selected(service, e, c, structure, d, repaired=False)
        receipt.seal(service, e, p, d)
        assert (receipt.prepared is p) == (scenario in {"direct", "initial_capital"})


@pytest.mark.parametrize("case", ["custom_subclass", "instance_override", "missing_event", "wrong_actor", "wrong_text", "wrong_channel", "wrong_guild"])
async def test_receipt_rejects_uncertified_focus_provider_or_missing_event(clock, case):
    from debilgi.language.context_gate import WorkingMemoryContextGate

    class Custom(WorkingMemoryContextGate):
        async def snapshot(self, guild_id, channel_id):
            return None

    _, e, d, c, structure, p = fixture()
    gate = Custom(None) if case == "custom_subclass" else WorkingMemoryContextGate(None)
    if case != "missing_event":
        observed = e
        if case == "wrong_actor": observed = replace(e, actor_id=999)
        if case == "wrong_channel": observed = replace(e, channel_id=999)
        if case == "wrong_guild": observed = replace(e, guild_id=999)
        if case == "wrong_text": observed = replace(e, payload={**e.payload, "content": "different"})
        await gate.observe(observed)
    if case == "instance_override":
        async def fake(guild_id, channel_id):
            return None
        gate.snapshot = fake
    service = NS(_context_gate=gate)
    b = reading_budget.Budget(5.0)
    with reading_budget.reading(b):
        receipt = captured(service, e, b)
        receipt.selected(service, e, c, structure, d, repaired=False)
        assert not await receipt.capture_focus(service, e, d)
        assert receipt.focus_gate is None and receipt.prepared is None
