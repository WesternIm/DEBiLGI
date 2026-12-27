"""Orchestration for Cognitive Core v0.2 in strictly shadow-only mode."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from time import perf_counter

from debilgi.actions.decision import ShadowDecisionEngine
from debilgi.cognition.core_repository import CognitiveRepository
from debilgi.cognition.difference import difference_vector
from debilgi.cognition.models import (
    ActionIntent,
    EntityModel,
    EntityType,
    Episode,
    InternalState,
    SemanticMemory,
)
from debilgi.cognition.world_model import WorldModelRepository
from debilgi.events.models import Event

logger = logging.getLogger(__name__)
Clock = Callable[[], datetime]

if TYPE_CHECKING:
    from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualAdmission, VisualFrameRef, VisualScope, VisualSample
    from debilgi.play.media import RGBFrame, VideoEvidence, VideoLimits
    from debilgi.cognition.visual_research import VisualResearch, Study
    from debilgi.cognition.visual_motion import MotionResearch, Study as MotionStudy
    from debilgi.cognition.visual_square import SquareResearch, Study as SquareStudy
    from debilgi.cognition.visual_moving_square import MovingSquareResearch, Study as MovingSquareStudy
    from debilgi.cognition.structural_vision import StructureMemory, Study as StructureStudy
    from debilgi.cognition.visual_fill_square import FillResearch, Study as FillStudy
    from debilgi.cognition.visual_stable_fill import StableFillResearch, Study as StableFillStudy
    from debilgi.cognition.visual_color_square import ColorResearch, Study as ColorStudy
    from debilgi.cognition.visual_boundary_choice import BoundaryResearch, Study as BoundaryStudy
    from debilgi.cognition.visual_adaptive_overview import AdaptiveOverviewResearch, Study as OverviewStudy
    from debilgi.cognition.visual_continuing_overview import ContinuingOverviewResearch, Study as ContinuationStudy, ContinuationLimits


@dataclass(frozen=True, slots=True)
class CognitiveCoreConfig:
    episode_gap: timedelta = timedelta(minutes=10)
    maintenance_interval: timedelta = timedelta(minutes=1)
    raw_text_retention: timedelta = timedelta(days=30)
    consolidation_batch_size: int = 100

    def __post_init__(self) -> None:
        if (
            self.episode_gap <= timedelta(0)
            or self.maintenance_interval <= timedelta(0)
            or self.raw_text_retention <= timedelta(0)
            or self.consolidation_batch_size <= 0
        ):
            raise ValueError("cognitive core intervals and batch size must be positive")


@dataclass(frozen=True, slots=True)
class CognitiveSnapshot:
    episodes: tuple[Episode, ...]
    semantic_memories: tuple[SemanticMemory, ...]
    entity_model: EntityModel | None
    internal_state: InternalState | None
    intents: tuple[ActionIntent, ...]
    differences: tuple[dict[str, object], ...]
    average_processing_ms: float | None
    visual_refs: tuple[VisualFrameRef,...] = ()  # explicit scoped raw observations, not learned concepts


class CognitiveCore:
    def __init__(
        self,
        repository: CognitiveRepository,
        world_model: WorldModelRepository,
        decision_engine: ShadowDecisionEngine | None = None,
        config: CognitiveCoreConfig | None = None,
        *,
        clock: Clock | None = None,
    ) -> None:
        self.repository = repository
        self._world_model = world_model
        self._decision_engine = decision_engine or ShadowDecisionEngine()
        self.config = config or CognitiveCoreConfig()
        self._clock = clock or (lambda: datetime.now(UTC))
        self._maintenance_task: asyncio.Task[None] | None = None
        # Lazy native ownership only when real local sensory input arrives.
        # Existing ordinary text/social workflow is unchanged.
        self._spatial_memory: SpatialObservationMemory | None = None
        self._visual_research: VisualResearch | None = None
        self._motion_research: MotionResearch | None = None
        self._square_research: SquareResearch | None = None
        self._moving_square_research: MovingSquareResearch | None = None
        self._structure_memory: StructureMemory | None = None
        self._fill_square_research: FillResearch | None = None
        self._stable_fill_research: StableFillResearch | None = None
        self._color_square_research: ColorResearch | None = None
        self._boundary_choice_research: BoundaryResearch | None = None
        self._adaptive_overview_research: AdaptiveOverviewResearch | None = None
        self._continuing_overview_research: ContinuingOverviewResearch | None = None

    @property
    def spatial_memory(self) -> SpatialObservationMemory | None:
        return self._spatial_memory

    def observe_video(self,scope:VisualScope,evidence:VideoEvidence,*,deadline:float|None=None) -> VisualAdmission:
        """Native intake for actual decoded visual observations, not Events
        with manufactured conversational meaning or semantic propositions.
        No automatic segmentation, feature choice, hypothesis, or action.
        """
        from debilgi.cognition.spatial_memory import SpatialObservationMemory
        if self._spatial_memory is None:
            self._spatial_memory=SpatialObservationMemory()
        return self._spatial_memory.admit(scope,evidence,observed_at=self._utc_now(),deadline=deadline)

    def begin_visual_research(self,scope:VisualScope,evidence:VideoEvidence,
                              admission:VisualAdmission,limits:VideoLimits,*,deadline:float,
                              allocation_policy:str="adaptive") -> Study | None:
        """Autonomous bounded investigation, distinct from admitting raw facts.
        The local sensor offers only a new-block capability; the native agenda
        chooses its own question, candidate operations and whether to request it.
        """
        if self._spatial_memory is None:
            return None
        from debilgi.cognition.visual_research import VisualResearch
        if self._visual_research is None:
            self._visual_research=VisualResearch()
        return self._visual_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline,
                                           allocation_policy=allocation_policy)

    def finish_visual_research(self,study:Study,evidence:VideoEvidence) -> Study:
        if self._spatial_memory is None or self._visual_research is None:
            raise ValueError("No native research owner")
        return self._visual_research.finish(self._spatial_memory,study,evidence,admit=self.observe_video)

    def visual_research_snapshot(self,scope:VisualScope) -> tuple[Study,...]:
        return self._visual_research.snapshot(scope) if self._visual_research is not None else ()

    def begin_motion_research(self,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
                              limits:VideoLimits,*,deadline:float) -> MotionStudy|None:
        if self._spatial_memory is None:return None
        if self._motion_research is None:
            from debilgi.cognition.visual_motion import MotionResearch
            self._motion_research=MotionResearch()
        return self._motion_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline)

    def finish_motion_research(self,study:MotionStudy,evidence:VideoEvidence) -> MotionStudy:
        if self._spatial_memory is None or self._motion_research is None:raise ValueError("No native motion owner")
        return self._motion_research.finish(self._spatial_memory,study,evidence,admit=self.observe_video)

    def motion_snapshot(self,scope:VisualScope):
        return self._motion_research.snapshot(scope) if self._motion_research is not None else ()

    def begin_square_research(self,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
                              limits:VideoLimits,*,deadline:float) -> SquareStudy|None:
        if self._spatial_memory is None:return None
        if self._square_research is None:
            from debilgi.cognition.visual_square import SquareResearch
            self._square_research=SquareResearch()
        return self._square_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline)

    def finish_square_research(self,study:SquareStudy,evidence:VideoEvidence) -> SquareStudy:
        if self._spatial_memory is None or self._square_research is None:raise ValueError("No native square owner")
        return self._square_research.finish(self._spatial_memory,study,evidence,admit=self.observe_video)

    def square_snapshot(self,scope:VisualScope):
        return self._square_research.snapshot(scope) if self._square_research is not None else ()

    def begin_moving_square_research(self,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
                                     limits:VideoLimits,*,deadline:float,forward_only:bool=False) -> MovingSquareStudy|None:
        if self._spatial_memory is None:return None
        if self._moving_square_research is None:
            from debilgi.cognition.visual_moving_square import MovingSquareResearch
            self._moving_square_research=MovingSquareResearch()
        return self._moving_square_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline,forward_only=forward_only)

    def finish_moving_square_research(self,study:MovingSquareStudy,evidence:VideoEvidence) -> MovingSquareStudy:
        if self._spatial_memory is None or self._moving_square_research is None:raise ValueError("No native moving square owner")
        return self._moving_square_research.finish(self._spatial_memory,study,evidence,admit=self.observe_video)

    def moving_square_snapshot(self,scope:VisualScope):
        return self._moving_square_research.snapshot(scope) if self._moving_square_research is not None else ()

    def begin_fill_square_research(self,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
                                   limits:VideoLimits,*,deadline:float) -> FillStudy|None:
        if self._spatial_memory is None:return None
        if self._fill_square_research is None:
            from debilgi.cognition.visual_fill_square import FillResearch
            self._fill_square_research=FillResearch()
        return self._fill_square_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline)

    def fill_square_snapshot(self,scope:VisualScope):
        return self._fill_square_research.snapshot(scope) if self._fill_square_research is not None else ()

    def begin_stable_fill_research(self,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
                                   limits:VideoLimits,*,deadline:float) -> StableFillStudy|None:
        if self._spatial_memory is None:return None
        if self._stable_fill_research is None:
            from debilgi.cognition.visual_stable_fill import StableFillResearch
            self._stable_fill_research=StableFillResearch()
        return self._stable_fill_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline)

    def finish_stable_fill_research(self,study:StableFillStudy,evidence:VideoEvidence) -> StableFillStudy:
        if self._spatial_memory is None or self._stable_fill_research is None:raise ValueError("No stable fill owner")
        return self._stable_fill_research.finish(self._spatial_memory,study,evidence,admit=self.observe_video)

    def stable_fill_snapshot(self,scope:VisualScope):
        return self._stable_fill_research.snapshot(scope) if self._stable_fill_research is not None else ()

    def begin_color_square_research(self,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
                                   limits:VideoLimits,*,deadline:float) -> ColorStudy|None:
        if self._spatial_memory is None:return None
        if self._color_square_research is None:
            from debilgi.cognition.visual_color_square import ColorResearch
            self._color_square_research=ColorResearch()
        return self._color_square_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline)

    def color_square_snapshot(self,scope:VisualScope):
        return self._color_square_research.snapshot(scope) if self._color_square_research is not None else ()

    def begin_continuing_overview_research(self,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
                                        limits:VideoLimits,*,deadline:float,study_limits:ContinuationLimits|None=None) -> ContinuationStudy|None:
        if self._spatial_memory is None:return None
        if self._continuing_overview_research is None:
            from debilgi.cognition.visual_continuing_overview import ContinuingOverviewResearch, ContinuationLimits
            self._continuing_overview_research=ContinuingOverviewResearch(study_limits or ContinuationLimits())
        elif study_limits is not None and study_limits!=self._continuing_overview_research.limits:
            raise ValueError("Cannot change native continuation limits in current owner")
        return self._continuing_overview_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline)

    def finish_continuing_overview_research(self,study:ContinuationStudy,evidence:VideoEvidence) -> ContinuationStudy:
        if self._spatial_memory is None or self._continuing_overview_research is None:raise ValueError("No continuation owner")
        return self._continuing_overview_research.finish(self._spatial_memory,study,evidence,admit=self.observe_video)

    def continuing_overview_snapshot(self,scope:VisualScope):
        return self._continuing_overview_research.snapshot(scope) if self._continuing_overview_research is not None else ()

    def begin_adaptive_overview_research(self,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
                                      limits:VideoLimits,*,deadline:float) -> OverviewStudy|None:
        if self._spatial_memory is None:return None
        if self._adaptive_overview_research is None:
            from debilgi.cognition.visual_adaptive_overview import AdaptiveOverviewResearch
            self._adaptive_overview_research=AdaptiveOverviewResearch()
        return self._adaptive_overview_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline)

    def adaptive_overview_snapshot(self,scope:VisualScope):
        return self._adaptive_overview_research.snapshot(scope) if self._adaptive_overview_research is not None else ()

    def begin_boundary_choice_research(self,scope:VisualScope,evidence:VideoEvidence,admission:VisualAdmission,
                                     limits:VideoLimits,*,deadline:float) -> BoundaryStudy|None:
        if self._spatial_memory is None:return None
        if self._boundary_choice_research is None:
            from debilgi.cognition.visual_boundary_choice import BoundaryResearch
            self._boundary_choice_research=BoundaryResearch()
        return self._boundary_choice_research.begin(self._spatial_memory,scope,evidence,admission,limits,deadline=deadline)

    def finish_boundary_choice_research(self,study:BoundaryStudy,evidence:VideoEvidence) -> BoundaryStudy:
        if self._spatial_memory is None or self._boundary_choice_research is None:raise ValueError("No boundary choice owner")
        return self._boundary_choice_research.finish(self._spatial_memory,study,evidence,admit=self.observe_video)

    def boundary_choice_snapshot(self,scope:VisualScope):
        return self._boundary_choice_research.snapshot(scope) if self._boundary_choice_research is not None else ()

    def observe_structure(self,scope:VisualScope,admission:VisualAdmission,*,deadline:float,
                          partition:str="global",relative_engine:str="original") -> StructureStudy|None:
        if self._spatial_memory is None:
            return None
        if self._structure_memory is None:
            from debilgi.cognition.structural_vision import StructureMemory
            self._structure_memory=StructureMemory()
        return self._structure_memory.observe(scope,admission,self._spatial_memory,deadline=deadline,partition=partition,relative_engine=relative_engine)

    def structure_snapshot(self,scope:VisualScope):
        return self._structure_memory.snapshot(scope) if self._structure_memory is not None else ()

    def structure_patterns(self,scope:VisualScope):
        return self._structure_memory.patterns(scope) if self._structure_memory is not None else ()

    def export_structure_memory(self,scope:VisualScope)->bytes:
        if self._structure_memory is None:
            from debilgi.cognition.structural_vision import StructureMemory
            self._structure_memory=StructureMemory()
        return self._structure_memory.export(scope)

    def import_structure_memory(self,scope:VisualScope,encoded:bytes)->int:
        if self._structure_memory is None:
            from debilgi.cognition.structural_vision import StructureMemory
            self._structure_memory=StructureMemory()
        return self._structure_memory.import_snapshot(scope,encoded)

    def visual_snapshot(self,scope:VisualScope) -> tuple[VisualFrameRef,...]:
        return self._spatial_memory.references(scope) if self._spatial_memory is not None else ()

    def visual_frame(self,scope:VisualScope,ref_id:str) -> RGBFrame | None:
        return self._spatial_memory.frame(scope,ref_id) if self._spatial_memory is not None else None

    def visual_sample(self,scope:VisualScope,ref_id:str,x:int,y:int) -> VisualSample | None:
        return self._spatial_memory.sample(scope,ref_id,x,y) if self._spatial_memory is not None else None

    async def start(self) -> None:
        if self._maintenance_task and not self._maintenance_task.done():
            return
        await self.maintenance_once(self._utc_now())
        self._maintenance_task = asyncio.create_task(
            self._maintenance_loop(), name="debilgi-cognitive-maintenance"
        )

    async def stop(self) -> None:
        if self._maintenance_task is None:
            return
        self._maintenance_task.cancel()
        await asyncio.gather(self._maintenance_task, return_exceptions=True)
        self._maintenance_task = None

    async def observe(self, event: Event) -> bool:
        if not await self.repository.claim_observation(event.event_id):
            return False
        started = perf_counter()
        try:
            resolutions = await self._world_model.resolved_by_event(event.event_id)
            vectors = [difference_vector(expectation) for expectation in resolutions]
            for expectation, vector in zip(resolutions, vectors, strict=True):
                await self.repository.record_difference(expectation, vector)
            unexpectedness = max((vector.unexpectedness for vector in vectors), default=0.0)
            actual_outcomes = tuple(
                expectation.actual_outcome
                for expectation in resolutions
                if expectation.actual_outcome is not None
            )
            reply_delays = tuple(
                max(0.0, (expectation.resolved_at - expectation.created_at).total_seconds())
                for expectation in resolutions
                if expectation.actual_outcome is not None
                and expectation.actual_outcome.value == "reply"
                and expectation.resolved_at is not None
            )
            stats = await self._world_model.stats(event.guild_id)
            observed_outcome = actual_outcomes[-1].value if actual_outcomes else None
            episode = await self.repository.attach_event(
                event,
                unexpectedness=unexpectedness,
                episode_gap=self.config.episode_gap,
                observed_outcome=observed_outcome,
            )
            await self.repository.mark_raw_retention(event, self.config.raw_text_retention)
            await self.repository.evaluate_prior_intents(event)
            model = await self.repository.update_entity_model(
                event,
                unexpectedness=unexpectedness,
                active_expectations=stats.pending_expectations,
                actual_outcomes=actual_outcomes,
                reply_delays=reply_delays,
            )
            state = await self.repository.update_internal_state(
                event,
                model,
                unexpectedness=unexpectedness,
                active_expectations=stats.pending_expectations,
                importance=episode.importance,
            )
            assessment = await self.repository.create_assessment(event, model, episode)
            evidence = (
                event.event_id,
                episode.episode_id,
                assessment.assessment_id,
                *(expectation.expectation_id for expectation in resolutions),
            )
            intent = self._decision_engine.decide(
                event,
                model,
                state,
                active_expectations=stats.pending_expectations,
                evidence=evidence,
            )
            await self.repository.save_intent(intent)
            await self.repository.finish_observation(
                event.event_id, (perf_counter() - started) * 1000.0
            )
            return True
        except Exception as exc:
            await self.repository.fail_observation(event.event_id, f"{type(exc).__name__}: {exc}")
            raise

    async def maintenance_once(self, now: datetime) -> dict[str, int]:
        now = self._aware_utc(now)
        unvectorized = await self._world_model.unvectorized_resolved(
            self.config.consolidation_batch_size
        )
        for expectation in unvectorized:
            await self.repository.record_difference(expectation, difference_vector(expectation))
        closed = await self.repository.close_stale_episodes(now, self.config.episode_gap)
        consolidated = await self.repository.consolidate(limit=self.config.consolidation_batch_size)
        decayed = await self.repository.decay_semantic(now)
        backfilled = await self.repository.backfill_raw_retention(
            self.config.raw_text_retention, self.config.consolidation_batch_size
        )
        redacted = await self.repository.redact_expired_raw_text(
            now, self.config.consolidation_batch_size
        )
        return {
            "differences": len(unvectorized),
            "closed_episodes": closed,
            "consolidated_episodes": consolidated,
            "decayed_memories": decayed,
            "retention_backfilled": backfilled,
            "raw_texts_redacted": redacted,
        }

    async def snapshot(
        self, guild_id: int, *, user_id: int | None = None, limit: int = 10, channel_id: int | None = None
    ) -> CognitiveSnapshot:
        entity_model = (
            await self.repository.entity_model(guild_id, EntityType.USER, user_id)
            if user_id is not None
            else await self.repository.entity_model(guild_id, EntityType.SERVER, guild_id)
        )
        state = await self.repository.internal_state(guild_id, user_id or 0)
        visual_refs=()
        if user_id is not None and channel_id is not None and self._spatial_memory is not None:
            from debilgi.cognition.spatial_memory import VisualScope
            visual_refs=self.visual_snapshot(VisualScope(guild_id,channel_id,user_id))
        return CognitiveSnapshot(
            episodes=tuple(await self.repository.recent_episodes(guild_id, limit)),
            semantic_memories=tuple(await self.repository.semantic_memories(guild_id, limit=limit)),
            entity_model=entity_model,
            internal_state=state,
            intents=tuple(await self.repository.recent_intents(guild_id, limit)),
            differences=tuple(await self.repository.recent_differences(guild_id, limit)),
            average_processing_ms=await self.repository.average_processing_ms(guild_id),
            visual_refs=visual_refs,
        )

    async def _maintenance_loop(self) -> None:
        delay = self.config.maintenance_interval.total_seconds()
        while True:
            await asyncio.sleep(delay)
            try:
                await self.maintenance_once(self._utc_now())
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Cognitive maintenance failed")

    def _utc_now(self) -> datetime:
        return self._aware_utc(self._clock())

    @staticmethod
    def _aware_utc(value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("cognitive core clock must return a timezone-aware datetime")
        return value.astimezone(UTC)
