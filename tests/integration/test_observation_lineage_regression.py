"""Known observation lineages must neither multiply nor turn into extra independent votes."""
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language.proposition_memory import PropositionMemory, count_meaning_evidence
from debilgi.storage.database import Database

NOW = datetime(2026, 11, 16, 12, tzinfo=UTC)


def _evidence(index, actor, polarity=1, **kwargs):
    return {
        "actor_id": actor, "source_event_id": str(index), "polarity": polarity,
        "observed_at": (NOW + timedelta(seconds=index)).isoformat(), "source": "discord",
        **kwargs,
    }


def test_one_root_cannot_confirm_through_distinct_actors_and_events():
    events = [_evidence(1, 10)] + [
        _evidence(n, n + 10, observation_root_id="1") for n in (2, 3)
    ]
    support = count_meaning_evidence(events)
    assert support.supports == support.events == 1
    assert support.known_root_events == 1 and support.unknown_root_events == 0
    assert not support.hypothesis_confirmed


def test_nonobservations_never_supply_votes_even_from_human_tag():
    rows = [
        _evidence(1, 10, source="simulated"),
        _evidence(2, 11, observation_kind="derived", explicit_confirmation=True),
        _evidence(3, 12, observation_kind="relay", observation_root_id="1"),
        _evidence(4, 13, observation_kind="hypothesis"),
    ]
    support = count_meaning_evidence(rows)
    assert not support.people
    assert not support.hypothesis_confirmed


@pytest.fixture
async def database(tmp_path):
    db = Database(tmp_path / "lineage.sqlite3", Path("migrations"))
    await db.initialize()
    try:
        yield db
    finally:
        await db.close()


def _event(index, actor, text="Медведь ест рыбу.", *, source="discord", **payload):
    return Event(str(index), 1, 2, actor, None, EventType.MESSAGE_CREATED,
                 NOW + timedelta(seconds=index), {"content": text, **payload}, source)


async def _observe(database, index, actor, **kwargs):
    event = _event(index, actor, **kwargs)
    await EventRepository(database).append(event)
    await PropositionMemory.for_meaning(database).observe(event)
    return event


async def test_lineage_in_materialized_and_historical_support(database):
    await _observe(database, 1, 10, observation_root_id="1", observation_kind="observed")
    await _observe(database, 2, 11, observation_root_id="1")
    await _observe(database, 3, 12, observation_root_id="1")
    memory = PropositionMemory.for_meaning(database)
    key = (await database.fetchone("SELECT meaning_key FROM meaning_evidence"))[0]
    assert await database.fetchone("SELECT 1 FROM meaning_support")
    ready = await memory.support(1, key, public=True)
    assert ready.supports == 1 and not ready.hypothesis_confirmed
    historic = await memory.support(1, key, public=True, snapshot=_event(3, 90).utc_timestamp.isoformat())
    assert historic.supports == 1
    excluded = await memory.support(1, key, public=True, exclude_event="1")
    assert excluded.supports == 0
    # Even the excluded alias is after the snapshot; its older root cannot
    # leak into a leave-one-observation-out query.
    excluded_alias = await memory.support(1, key, public=True,
        exclude_event="3", snapshot=_event(2, 90).utc_timestamp.isoformat())
    assert excluded_alias.supports == 0
    query = _event(100, 99, "Медведь ест рыбу?")
    assert (await memory.retrieve_claims(query)).status == "Unknown"


async def test_simulated_event_cannot_become_a_world_fact(database):
    for n, actor in enumerate((10, 11, 12), 1):
        await _observe(database, n, actor, source="simulated")
    assert await database.fetchone("SELECT 1 FROM events")
    assert (await PropositionMemory.for_meaning(database).retrieve_claims(
        _event(100, 99, "Медведь ест рыбу?"))).status == "Unknown"


def test_legacy_unmarked_reports_remain_distinct_but_are_not_known_roots():
    rows = [_evidence(1, 10), _evidence(2, 11), _evidence(3, 11)]
    support = count_meaning_evidence(rows)
    assert support.hypothesis_confirmed and support.supports == 2
    assert support.unknown_root_events == 3 and support.known_root_events == 0
    # The reply pointer identifies conversation, not the root of an observation.
    for row in rows:
        row["payload_json"] = '{"reply_to_message_id":42}'
    assert count_meaning_evidence(rows) == support


def test_conflicting_root_is_quarantined_not_given_to_arbitrary_actor():
    rows = [_evidence(1, 10, observation_root_id="a"),
            _evidence(2, 11, observation_root_id="a", polarity=-1)]
    support = count_meaning_evidence(rows)
    assert support.known_root_events == support.conflicting_roots == 1
    assert not support.people and support.status == "disputed"
    assert not support.hypothesis_confirmed
    assert support == count_meaning_evidence(reversed(rows))


def test_malformed_and_unknown_typed_inputs_do_not_vote():
    assert not count_meaning_evidence([
        _evidence(1, 10, observation_kind="unknown"),
        _evidence(2, 11, observation_root_id=[]),
        _evidence(3, 12, payload_json='{"observation_kind":"observed","observation_root_id":{}}'),
    ]).people


async def test_distinct_roots_still_promote_with_ordinary_replies(database):
    for n, actor in enumerate((10, 11, 12), 1):
        await _observe(database, n, actor, observation_root_id=f"root:{n}",
                       observation_kind="observed", reply_to_message_id=177)
    memory = PropositionMemory.for_meaning(database)
    key = (await database.fetchone("SELECT meaning_key FROM meaning_evidence"))[0]
    current = await memory.support(1, key, public=True)
    assert current.supports == current.known_root_events == 3
    assert current.hypothesis_confirmed
    assert (await memory.retrieve_claims(_event(100, 99, "Медведь ест рыбу?"))).status == "Known"
    # Cache format upgrade / historical fallback must return the same support.
    await database.execute(
        "UPDATE meaning_support SET support_json=json_remove(support_json,'$.lineage_version')")
    assert await memory.support(1, key, public=True) == current
    await database.close()
    await database.initialize()
    assert await memory.support(1, key, public=True) == current


async def test_excluding_an_external_root_without_its_own_event(database):
    for n, actor in enumerate((10, 11, 12), 1):
        await _observe(database, n, actor, observation_root_id="external:root")
    memory = PropositionMemory.for_meaning(database)
    key = (await database.fetchone("SELECT meaning_key FROM meaning_evidence"))[0]
    assert (await memory.support(1, key)).supports == 1
    assert not (await memory.support(1, key, exclude_event="external:root")).supports
    assert len(await database.fetchall("SELECT * FROM events")) == 3


async def test_synonym_support_deduplicates_known_root(database):
    from debilgi.language.lexicon import LexiconService

    service = LexiconService(database)
    for n, actor in enumerate((10, 11, 12), 1):
        event = _event(n, actor, "Мишка — это медведь.", observation_root_id="root")
        await EventRepository(database).append(event)
        assert not await service.observe_synonym(event, "мишка", "медведь")
    assert not await service.canonical_lemmas(1)
    rows = await database.fetchall("SELECT positive_evidence,status FROM continuous_cognition_hypotheses")
    assert [(r[0], r[1]) for r in rows] == [(1, "working")]
    for n, actor in enumerate((13, 14), 4):
        event = _event(n, actor, "Мишка — это медведь.", observation_root_id=f"root:{n}")
        await EventRepository(database).append(event)
        assert await service.observe_synonym(event, "мишка", "медведь") == (n == 5)
    assert await service.canonical_lemmas(1)


async def test_materialized_reliability_does_not_use_correlated_peers(database):
    for n, actor in enumerate((10, 11, 12), 1):
        await _observe(database, n, actor, observation_root_id="root")
    await _observe(database, 4, 13, text="Медведь не ест рыбу.", observation_root_id="other")
    memory = PropositionMemory.for_meaning(database)
    assert await memory.source_reliability(1, 13) == 1.0
    # Restart-safe metadata remains after raw content redaction.
    await database.execute("UPDATE events SET payload_json=json_remove(payload_json,'$.content')")
    key = (await database.fetchone("SELECT meaning_key FROM meaning_evidence"))[0]
    actual = await memory.support(1, key, public=True)
    assert actual.supports == actual.contradicts == 1
    assert actual.known_root_events == 2


def test_sleep_operation_uses_observation_lineage():
    from debilgi.language.dialogue_learning import DialogueStructureLearning
    from debilgi.language.generative_planner import ReplyContext
    import json

    rows = [
        {"prompt": "Ты хочешь читать?", "answer": "Я хочу читать.",
         "actor_id": actor, "answer_event_id": str(n), "observed_at": "2026-11-16",
         "payload_json": json.dumps({"observation_root_id": "shared"})}
        for n, actor in enumerate((10, 11, 12), 1)]
    rows += [{
        "prompt": "Ты хочешь читать?", "answer": "Наверное.",
        "actor_id": 20, "answer_event_id": "hedge", "observed_at": "2026-11-16",
    }]
    plans = DialogueStructureLearning._sleep_answer_plans(
        ReplyContext(prompt="Ты хочешь плавать?"), rows, {})
    assert plans and all(metadata["human_answer_people"] <= 1 for _, metadata in plans)



def test_duplicate_projection_cannot_split_one_event_across_roots():
    rows = [_evidence(1, 10, observation_root_id="a"),
            _evidence(1, 10, observation_root_id="b"),
            _evidence(2, 11, observation_root_id="c")]
    support = count_meaning_evidence(rows)
    assert support.conflicting_roots == 1 and support.supports == 1
    assert not support.hypothesis_confirmed


async def test_response_confirmation_duplicate_does_not_raise_confidence(database):
    import json
    from dataclasses import asdict
    from debilgi.cognition.continuous import ContinuousCognitionService
    from debilgi.language.productive_nlg import (
        ClauseThought, ConceptArgument, ConceptLexeme, SemanticDependency,
    )

    service = ContinuousCognitionService(database)
    prompt = _event(0, 20)
    await EventRepository(database).append(prompt)
    thought = ClauseThought(
        ConceptLexeme("отдыхать", "отдыхать", "verb", (("tense", "past"),)),
        (SemanticDependency("subject", ConceptArgument(
            ConceptLexeme("ты", "ты", "pronoun", participant_ref="discord:user:20"))),),
    )
    identifier = await service.record_response_hypothesis(prompt, {
        "predicate": "отдыхать", "proposition": json.dumps(asdict(thought)),
        "confirmation": "polar",
    }, 0.5, 700)
    for n in (1, 2):
        feedback = _event(n, 20, "да", observation_root_id="root", reply_to_message_id=700,
                          author_is_bot=False)
        await EventRepository(database).append(feedback)
        assert await service.observe_response_hypotheses(feedback) == 1
        state = await database.fetchone(
            "SELECT confidence,positive_evidence,status FROM continuous_cognition_hypotheses "
            "WHERE hypothesis_id=?", (identifier,))
        assert state[0] == pytest.approx(0.65)
        assert state[1] == 1 and state[2] == "retained"
    assert (await database.fetchone("SELECT COUNT(*) FROM continuous_cognition_evidence"))[0] == 2


async def test_legacy_coalesced_world_claim_uses_valid_representative(database):
    # Build exactly the persisted shape a historical pre-fix importer could create:
    # the first canonical record has a simulated origin, later human reports coalesce.
    for n, actor in enumerate((10, 11, 12), 1):
        await _observe(database, n, actor)
    assert (await database.fetchone("SELECT COUNT(*) FROM meaning_claims"))[0] == 1
    assert (await database.fetchone("SELECT source_event_id FROM meaning_claims"))[0] == "1"
    await database.execute("UPDATE events SET source='simulated' WHERE event_id='1'")
    memory = PropositionMemory.for_meaning(database)
    await memory.reindex_evidence()
    result = await memory.retrieve_claims(_event(100, 99, "Медведь ест рыбу?"))
    assert result.status == "Known"
    claim = result.claims[0]
    assert claim.source_event_id in {"2", "3"} and claim.speaker_id in {11, 12}
    assert claim.thought.source_event_id == claim.source_event_id
    assert set(claim.proof.source_event_ids) == {"2", "3"}
    # No deletion/rewrite of the original claim or underlying event.
    assert (await database.fetchone("SELECT source_event_id FROM meaning_claims"))[0] == "1"
    assert (await database.fetchone("SELECT source FROM events WHERE event_id='1'"))[0] == "simulated"
