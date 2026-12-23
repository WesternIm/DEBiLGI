"""Sentence-first comprehension over lexical gaps, relations and recent context."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime

from debilgi.language.comprehension_tasks import ComprehensionTask
from debilgi.language.entities import EntityMention
from debilgi.storage.database import Database

logger = logging.getLogger("debilgi.relation_filter")


@dataclass(frozen=True, slots=True)
class WordRelation:
    source: str
    relation: str
    target: str
    kind: str
    source_sense_id: str | None = None
    target_sense_id: str | None = None

    def terms(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.source, self.relation, self.target)))


@dataclass(frozen=True, slots=True)
class UtteranceUnderstanding:
    content_terms: tuple[str, ...]
    known_terms: tuple[str, ...]
    unknown_terms: tuple[str, ...]
    relations: tuple[WordRelation, ...]
    context_links: tuple[str, ...]
    comprehension_score: float
    sufficient: bool
    entities: tuple[EntityMention, ...] = ()
    referential_unknown_terms: tuple[str, ...] = ()
    nonblocking_unknown_terms: tuple[str, ...] = ()
    task: ComprehensionTask | None = None

    @property
    def blocking_unknown_terms(self) -> tuple[str, ...]:
        return tuple(t for t in self.unknown_terms if t not in self.nonblocking_unknown_terms)

    @property
    def subject_phrase(self) -> str:
        selected = self.content_terms[:6] or self.unknown_terms[:6]
        return " ".join(selected)


class UtteranceUnderstandingRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    async def save(
        self,
        *,
        event_id: str,
        guild_id: int,
        channel_id: int | None,
        understanding: UtteranceUnderstanding,
        observed_at: datetime,
    ) -> None:
        await self._database.execute(
            """INSERT INTO language_utterance_understandings (
                   event_id, guild_id, channel_id, content_terms_json, known_terms_json,
                   unknown_terms_json, relations_json, context_links_json,
                   comprehension_score, sufficient, observed_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (event_id) DO UPDATE SET
                   content_terms_json = excluded.content_terms_json,
                   known_terms_json = excluded.known_terms_json,
                   unknown_terms_json = excluded.unknown_terms_json,
                   relations_json = excluded.relations_json,
                   context_links_json = excluded.context_links_json,
                   comprehension_score = excluded.comprehension_score,
                   sufficient = excluded.sufficient,
                   observed_at = excluded.observed_at""",
            (
                event_id,
                guild_id,
                channel_id,
                _json(understanding.content_terms),
                _json(understanding.known_terms),
                _json(understanding.unknown_terms),
                _json(
                    tuple(
                        {
                            "source": item.source,
                            "relation": item.relation,
                            "target": item.target,
                            "kind": item.kind,
                            **({"source_sense_id": item.source_sense_id,
                                "target_sense_id": item.target_sense_id}
                               if item.source_sense_id is not None else {}),
                        }
                        for item in understanding.relations
                    )
                ),
                _json(understanding.context_links),
                understanding.comprehension_score,
                int(understanding.sufficient),
                observed_at.isoformat(),
            ),
        )


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
