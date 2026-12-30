"""Discord bot composition root."""

from __future__ import annotations

import logging
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta

import discord
from discord.ext import commands

from debilgi.autonomy.policy import InitiativePolicy
from debilgi.autonomy.repository import AutonomyRepository
from debilgi.background import BackgroundLearningService
from debilgi.cognition.affect import AffectEngine, AffectRepository
from debilgi.cognition.continuous import (
    ContinuousCognitionConfig,
    ContinuousCognitionService,
)
from debilgi.cognition.core import CognitiveCore, CognitiveCoreConfig
from debilgi.cognition.core_repository import CognitiveRepository
from debilgi.cognition.dialogue_tasks import DialogueTaskRepository
from debilgi.cognition.expectations import ExpectationPredictor
from debilgi.cognition.features import BehaviorFeatureExtractor, FeatureConfig
from debilgi.cognition.learning import LearningConfig, LearningEngine
from debilgi.cognition.world_model import WorldModelRepository
from debilgi.config import Settings
from debilgi.dataset.self_dataset import SelfDatasetRepository
from debilgi.diagnostics.quality_loop import LearningQualityLoop
from debilgi.discord.archive import DiscordHistorySource
from debilgi.discord.commands import Diagnostics
from debilgi.discord.delivery import DiscordReplyTransport, ReplyDeliveryService
from debilgi.discord.delivery_repository import DeliveryRepository
from debilgi.discord.events import EventListener
from debilgi.discord.permissions import build_intents
from debilgi.discord.replies import SafeMentionReplyService
from debilgi.discord.reply_workflow import ReplyWorkflow
from debilgi.events.pipeline import EventPipeline
from debilgi.events.repository import EventRepository
from debilgi.experience.consolidation import ExperienceConsolidator
from debilgi.experience.meaning_intents import MeaningIntentRepository
from debilgi.experience.repository import ExperienceRepository
from debilgi.knowledge.policy import KnowledgeQueryPolicy
from debilgi.knowledge.repository import KnowledgeRepository
from debilgi.knowledge.service import KnowledgeAcquisitionService
from debilgi.knowledge.wikipedia import WikipediaClient
from debilgi.language import reading_budget
from debilgi.language.abstract_reasoning import AbstractReasoningService
from debilgi.language.arbitration_repository import ArbitrationRepository
from debilgi.language.archive_importer import ArchiveImporter, ArchiveImportManager
from debilgi.language.archive_repository import ArchiveRepository
from debilgi.language.assertion_experience import AssertionExperienceRepository
from debilgi.language.causal_reasoning import CausalReasoningRepository
from debilgi.language.context_gate import ContextGateDeferred, WorkingMemoryContextGate
from debilgi.language.conversation import ConversationRepository, ResponsePlanRepository
from debilgi.language.discourse import DiscourseMemoryRepository
from debilgi.language.lexicon import LexiconService, NeologismRepository
from debilgi.language.morphology import MorphologyRepository
from debilgi.language.open_questions import OpenLanguageQuestionService
from debilgi.language.position_reasoning import PositionReasoningService, PositionRepository
from debilgi.language.processing_outcomes import ProcessingOutcomeRepository
from debilgi.language.proposition_memory import PropositionMemory
from debilgi.language.response_trace import ResponseTraceRepository
from debilgi.language.russian_reference import RussianReferenceService, WiktionaryClient
from debilgi.language.ruwordnet import open_ruwordnet
from debilgi.language.semantic_assimilation import SemanticAssimilationService
from debilgi.language.semantic_consultant import (
    CloudflareWorkersAIConsultant,
    SemanticConsultationService,
)
from debilgi.language.sentence_understanding import UtteranceUnderstandingRepository
from debilgi.language.short_acts import ShortSpeechActService
from debilgi.language.usage_learning import LexicalUsageLearningService
from debilgi.literacy.engine import LiteracyEngine
from debilgi.literacy.repository import LiteracyRepository
from debilgi.memory.long_term import LongTermMemoryRepository
from debilgi.memory.short_term import MemoryLimits, ShortTermMemory
from debilgi.personality.expression import PersonalityExpressionEngine
from debilgi.personality.genome import DEBILGI_GENOME
from debilgi.reflection.engine import ReflectionEngine
from debilgi.reflection.repository import ReflectionRepository
from debilgi.social.engine import SocialReactionEngine
from debilgi.social.repository import SocialReactionRepository
from debilgi.storage.database import Database

logger = logging.getLogger(__name__)


class DebilgiBot(commands.Bot):
    def __init__(self, settings: Settings, database: Database, repository: EventRepository) -> None:
        super().__init__(command_prefix=commands.when_mentioned, intents=build_intents())
        self.settings = settings
        self.genome = DEBILGI_GENOME
        self.personality_expression = PersonalityExpressionEngine(self.genome)
        self.database = database
        self.repository = repository
        self.memory = ShortTermMemory(
            MemoryLimits(
                retention=timedelta(minutes=settings.memory_retention_minutes),
                charge_half_life=timedelta(minutes=settings.memory_charge_half_life_minutes),
                max_total_events=settings.memory_max_total_events,
                max_channel_events=settings.memory_max_channel_events,
                max_user_events=settings.memory_max_user_events,
                max_reply_chains=settings.memory_max_reply_chains,
                max_chain_events=settings.memory_max_chain_events,
                max_context_events=settings.memory_max_context_events,
                relevance_half_life=timedelta(minutes=settings.memory_relevance_half_life_minutes),
                min_context_relevance=settings.memory_min_context_relevance,
            )
        )
        self.long_term_memory = LongTermMemoryRepository(
            database,
            self.memory,
            min_importance=settings.memory_consolidation_min_importance,
            fragment_batch_size=settings.memory_consolidation_batch_size,
            capsule_limit=settings.memory_long_term_capsule_limit,
            recall_limit=settings.memory_long_term_recall_limit,
        )
        self.feature_extractor = BehaviorFeatureExtractor(
            FeatureConfig(lookback=self.memory.limits.retention)
        )
        self.world_model = WorldModelRepository(database)
        self.learning_engine = LearningEngine(
            self.world_model,
            self.memory,
            self.feature_extractor,
            ExpectationPredictor(),
            LearningConfig(
                horizon=timedelta(seconds=settings.expectation_horizon_seconds),
                poll_interval=timedelta(seconds=settings.expectation_poll_seconds),
            ),
        )
        self.cognitive_repository = CognitiveRepository(database)
        self.cognitive_core = CognitiveCore(
            self.cognitive_repository,
            self.world_model,
            config=CognitiveCoreConfig(
                episode_gap=timedelta(seconds=settings.cognitive_episode_gap_seconds),
                maintenance_interval=timedelta(seconds=settings.cognitive_maintenance_seconds),
                raw_text_retention=timedelta(days=settings.raw_text_retention_days),
                consolidation_batch_size=settings.cognitive_consolidation_batch_size,
            ),
        )
        self.archive_repository = ArchiveRepository(database)
        self.discourse_memory = DiscourseMemoryRepository(
            database,
            max_turns_per_guild=settings.discourse_max_turns,
            context_turn_limit=settings.discourse_context_turns,
            content_character_limit=settings.language_context_chars,
        )
        from debilgi.config import temporal_coordinate_enabled

        if temporal_coordinate_enabled():
            from debilgi.reckoning.rounds import configured_zone

            self.proposition_memory = PropositionMemory(database, timezone=configured_zone())
        else:
            self.proposition_memory = PropositionMemory(database)
        self.causal_reasoning = CausalReasoningRepository(database)
        self.lexicon = LexiconService(
            database,
            ruwordnet=(
                open_ruwordnet(settings.ruwordnet_path) if settings.ruwordnet_enabled else None
            ),
            unknown_word_threshold=settings.unknown_word_threshold,
            curiosity_threshold=settings.curiosity_threshold,
            curiosity_question_cooldown=timedelta(
                minutes=settings.curiosity_question_cooldown_minutes
            ),
            curiosity_max_consecutive_questions=settings.curiosity_max_consecutive_questions,
        )
        self.russian_reference_client = WiktionaryClient(
            user_agent=settings.russian_reference_user_agent,
            timeout_seconds=settings.russian_reference_timeout_seconds,
        )
        self.russian_reference = RussianReferenceService(
            database,
            self.lexicon,
            self.russian_reference_client,
            enabled=settings.russian_reference_enabled,
            worker_count=settings.russian_reference_workers,
        )
        self.morphology = MorphologyRepository(database)
        self.neologisms = NeologismRepository(
            database,
            expiration_days=settings.neologism_expiration_days,
            min_response_interval=settings.neologism_min_response_interval,
        )
        self.conversation_memory = ConversationRepository(
            database,
            idle_timeout=timedelta(minutes=settings.conversation_idle_timeout_minutes),
            max_idle_timeout=timedelta(minutes=settings.conversation_max_idle_timeout_minutes),
        )
        self.response_plans = ResponsePlanRepository(database)
        self.literacy_repository = LiteracyRepository(database)
        self.literacy_engine = LiteracyEngine(self.literacy_repository)
        self.social_reaction_repository = SocialReactionRepository(database)
        self.social_reaction_engine = SocialReactionEngine(
            self.social_reaction_repository,
            self.cognitive_repository,
            self.genome,
        )
        self.affect_repository = AffectRepository(database)
        self.affect_engine = AffectEngine(
            self.affect_repository, self.social_reaction_repository
        )
        self.experience_repository = ExperienceRepository(database)
        self.meaning_intents = MeaningIntentRepository(
            database, cognition=self.cognitive_repository)
        self.dialogue_tasks = DialogueTaskRepository(database)
        self.self_dataset = SelfDatasetRepository(database)
        self.arbitration_repository = ArbitrationRepository(
            database,
            learning_enabled=settings.arbitration_learning_enabled,
            learning_rate=settings.arbitration_learning_rate,
            minimum_feedback_observations=(settings.arbitration_minimum_feedback_observations),
            maximum_weight_delta=settings.arbitration_maximum_weight_delta,
        )
        self.position_repository = PositionRepository(database)
        self.position_reasoning = PositionReasoningService(self.position_repository)
        self.processing_outcomes = ProcessingOutcomeRepository(database)
        self.response_traces = ResponseTraceRepository(database)
        self.continuous_cognition = ContinuousCognitionService(
            database,
            enabled=settings.continuous_cognition_enabled,
            config=ContinuousCognitionConfig(
                active_interval=timedelta(seconds=settings.continuous_cognition_active_seconds),
                idle_interval=timedelta(seconds=settings.continuous_cognition_idle_seconds),
                work_per_pulse=settings.continuous_cognition_work_per_pulse,
            ),
        )
        self.response_traces.set_completion_notifier(self.continuous_cognition.wake)
        self.abstract_reasoning = AbstractReasoningService(database)
        self.lexical_usage_learning = LexicalUsageLearningService(database, self.self_dataset)
        self.utterance_understandings = UtteranceUnderstandingRepository(database)
        self.context_gate = WorkingMemoryContextGate(
            self.self_dataset,
            window_size=settings.context_gate_window_turns,
            minimum_matches=settings.context_gate_minimum_matches,
            initiative_idle=timedelta(seconds=settings.context_gate_initiative_idle_seconds),
        )
        self.open_language_questions = OpenLanguageQuestionService(
            database,
            self.lexicon,
            self.self_dataset,
            ttl_messages=settings.open_question_ttl_messages,
            working_context=self.context_gate,
        )
        self.learning_quality = LearningQualityLoop(database, self.lexicon)
        self.processing_outcomes.set_quality_observer(
            self.learning_quality.observe_processing_outcome
        )
        self.response_traces.set_quality_observer(self.learning_quality.observe_response_trace)
        self.reflection_repository = ReflectionRepository(database)
        self.reflection_engine = ReflectionEngine(
            self.reflection_repository,
            self.experience_repository,
        )
        self.experience_consolidator = ExperienceConsolidator(
            self.experience_repository,
            reflection=self.reflection_engine,
        )
        self.short_speech_acts = ShortSpeechActService(
            database,
            self.experience_consolidator,
            self.self_dataset,
            working_context=self.context_gate,
        )
        self.autonomy_repository = AutonomyRepository(database)
        self.initiative_policy = InitiativePolicy(
            self.genome,
            self.autonomy_repository,
            self.experience_repository,
            enabled=settings.initiative_enabled,
        )
        self.knowledge_repository = KnowledgeRepository(database)
        self.knowledge_policy = KnowledgeQueryPolicy(enabled=settings.wikipedia_enabled)
        self.wikipedia_client = WikipediaClient(
            language=settings.wikipedia_language,
            user_agent=settings.wikipedia_user_agent,
            timeout_seconds=settings.wikipedia_timeout_seconds,
        )
        self.knowledge_service = KnowledgeAcquisitionService(
            self.knowledge_repository,
            self.cognitive_repository,
            self.knowledge_policy,
            self.wikipedia_client,
            dictionary=self.russian_reference,
            reply_wait_seconds=settings.wikipedia_reply_wait_milliseconds / 1000,
        )
        self.semantic_assimilation = SemanticAssimilationService(
            database,
            self.self_dataset,
        )
        semantic_provider = CloudflareWorkersAIConsultant(
            settings.semantic_consultant_account_id or "",
            settings.semantic_consultant_api_token or "",
            model=settings.semantic_consultant_model,
            instruction=settings.semantic_consultant_instruction_path.read_text(encoding="utf-8"),
            timeout_seconds=settings.semantic_consultant_timeout_seconds,
        )
        self.semantic_consultant = SemanticConsultationService(
            database,
            semantic_provider,
            enabled=settings.semantic_consultant_enabled,
            trigger_threshold=settings.semantic_consultant_trigger_threshold,
            minimum_result_confidence=(settings.semantic_consultant_minimum_confidence),
            assimilator=self.semantic_assimilation,
        )
        self.background_learning = BackgroundLearningService(
            database,
            self.lexicon,
            self.russian_reference,
            self.wikipedia_client,
            self.self_dataset,
            self.long_term_memory,
            self.autonomy_repository,
            sender=self._send_background_message,
            awake=lambda: not self.continuous_cognition.sleeping,
            usage_learning=self.lexical_usage_learning,
            enabled=settings.background_enabled,
            interval=timedelta(seconds=settings.background_interval_seconds),
            words_per_cycle=settings.background_words_per_cycle,
            study_worker_count=settings.background_study_workers,
            maximum_study_attempts=settings.background_max_study_attempts,
            wikipedia_enabled=settings.wikipedia_enabled,
            # Idle learning and live semantic planning share the same strict
            # contract: external wording is never admitted.
            semantic_consultant=self.semantic_consultant,
            causal_reasoning=self.causal_reasoning,
            abstract_reasoning=self.abstract_reasoning,
            graph_decay_daily_rate=settings.background_graph_decay_daily_rate,
            self_check_every_cycles=settings.background_self_check_cycles,
            initiative_enabled=(
                settings.initiative_enabled and settings.background_initiative_enabled
            ),
            initiative_probability=settings.background_initiative_probability,
            initiative_cooldown=timedelta(minutes=settings.background_initiative_cooldown_minutes),
        )
        self.lexicon.set_study_notifier(self.background_learning.wake_for_study)
        self.assertion_experiences = AssertionExperienceRepository(database)
        self.reply_service = SafeMentionReplyService(
            self.cognitive_repository,
            self.memory,
            self.personality_expression,
            self.experience_consolidator,
            self.initiative_policy,
            social_reactions=self.social_reaction_repository,
            knowledge_service=self.knowledge_service,
            encyclopedia=self.wikipedia_client if settings.encyclopedia_enabled else None,
            lexicon=self.lexicon,
            self_dataset=self.self_dataset,
            open_questions=self.open_language_questions,
            arbitration_repository=self.arbitration_repository,
            context_gate=self.context_gate,
            semantic_assimilation=self.semantic_assimilation,
            processing_outcomes=self.processing_outcomes,
            response_traces=self.response_traces,
            assertion_experiences=self.assertion_experiences,
            arbitration_minimum_score=settings.arbitration_minimum_score,
            context_character_limit=settings.language_context_chars,
            productive_only_replies=settings.productive_only_replies,
            response_deliberation_enabled=settings.response_deliberation_enabled,
            proposition_memory=self.proposition_memory,
            meaning_intents=self.meaning_intents,
            affect=self.affect_repository,
            dialogue_tasks=self.dialogue_tasks,
            enabled=settings.test_replies_enabled,
        )
        self.reply_service.sleep_cognition = self.continuous_cognition
        self.continuous_cognition._replay = self.reply_service.replay_sleep_episode
        self.continuous_cognition._arbitration = self.arbitration_repository
        self.continuous_cognition._maintenance = (
            self._sleep_maintenance
        )
        self.continuous_cognition._presence = self._sleep_presence
        self.continuous_cognition._activity_filter = self._sleep_activity
        if settings.test_replies_enabled:
            reading_budget.warm_lessons()
        self.pipeline = EventPipeline(
            repository,
            [
                self.short_speech_acts.observe,
                self.arbitration_repository.observe_feedback,
                self.position_repository.observe_feedback,
                self.assertion_experiences.observe_feedback,
                self.meaning_intents.observe,
                self.memory.observe,
                self.context_gate.observe,
                self.discourse_memory.observe,
                self.semantic_assimilation.dialogue_learning.observe,
                self.proposition_memory.observe,
                self.lexicon.observe,
                self.conversation_memory.observe,
                self.cognitive_core.observe,
                self.continuous_cognition.observe,
                self.social_reaction_engine.observe,
                self.affect_engine.observe,
                self.knowledge_service.observe,
            ],
            reading_limit=reading_budget.Budget.start,
            post_handlers=[
                self.long_term_memory.observe,
                self.causal_reasoning.observe,
                self.open_language_questions.observe,
                self.russian_reference.observe,
                self.morphology.observe,
                self.literacy_engine.observe,
                self.learning_engine.observe,
                self.experience_consolidator.observe,
                self.self_dataset.observe,
                self.learning_quality.observe_feedback,
                self.autonomy_repository.observe,
            ],
        )
        self.archive_importer = ArchiveImporter(self.archive_repository)
        self.reply_delivery = ReplyDeliveryService(
            DeliveryRepository(database),
            repository,
            ReplyWorkflow(
                self, self.pipeline, self.reply_service, self.context_gate, self.response_traces
            ),
            DiscordReplyTransport(self),
        )
        self.archive_manager = ArchiveImportManager(
            self.archive_repository,
            self.archive_importer,
            lambda _job: DiscordHistorySource(self),
        )

    async def setup_hook(self) -> None:
        await self.database.initialize()
        self.semantic_assimilation.dialogue_learning.start_analysis_warmup()
        await self.proposition_memory.restore_from_events()
        reflected = await self.reflection_engine.backfill()
        if reflected:
            logger.info("Backfilled %d internal reflections", reflected)
        semantic_lessons = await self.semantic_assimilation.backfill()
        if semantic_lessons:
            logger.info(
                "Backfilled durable lessons from %d semantic consultations",
                semantic_lessons,
            )
        productive_constructions = (
            await self.semantic_assimilation.backfill_productive_constructions()
        )
        if productive_constructions:
            logger.info(
                "Backfilled %d reusable productive constructions",
                productive_constructions,
            )
        if self.settings.dev_guild_id is not None:
            social_curriculum = await self.semantic_assimilation.install_social_curriculum(
                guild_id=self.settings.dev_guild_id,
            )
            productive_curriculum = await self.semantic_assimilation.install_productive_curriculum(
                guild_id=self.settings.dev_guild_id,
            )
            if social_curriculum or productive_curriculum:
                logger.info(
                    "Installed abstract curricula: social=%d productive=%d",
                    social_curriculum,
                    productive_curriculum,
                )
        cutoff = datetime.now(UTC) - self.memory.limits.retention
        recent_events = await self.repository.since(cutoff, self.memory.limits.max_total_events)
        recent_events = [e for e in recent_events if reading_budget.readable(e.payload)]
        await self.memory.rebuild(recent_events)
        for event in recent_events:
            await self.context_gate.observe(event)
            await self.discourse_memory.observe(event)
            await self.social_reaction_engine.observe(event)
            await self.literacy_engine.observe(event)
        await self.learning_engine.start()
        await self.cognitive_core.start()
        await self.continuous_cognition.start()
        await self.knowledge_service.start()
        await self.russian_reference.start()
        await self.pipeline.start()
        await self.open_language_questions.restore_working_context()
        await self.add_cog(
            EventListener(
                self,
                self.pipeline,
                self.reply_delivery,
            )
        )
        await self.add_cog(
            Diagnostics(
                self,
                self.database,
                self.repository,
                self.pipeline,
                self.archive_repository,
                self.archive_manager,
                self.memory,
                self.feature_extractor,
                self.world_model,
                self.cognitive_core,
            )
        )

        if self.settings.sync_commands:
            if self.settings.dev_guild_id:
                guild = discord.Object(id=self.settings.dev_guild_id)
                self.tree.copy_global_to(guild=guild)
                synced = await self.tree.sync(guild=guild)
                logger.info("Synced %d commands to development guild", len(synced))
            else:
                synced = await self.tree.sync()
                logger.info("Synced %d global commands", len(synced))

    async def _sleep_maintenance(self):
        return await self.semantic_assimilation.dialogue_learning.warm_analysis_cache(
            max_exchanges=8)

    async def _sleep_activity(self, event) -> bool:
        # Gateway membership is the existing server permission boundary. Imports
        # do not count as activity. A known bot channel also counts without a tag.
        if self.is_ready() and self.get_guild(event.guild_id) is None:
            return False
        if event.turn_form.addressed or await self.context_gate.last_bot_turn(
            event.guild_id, event.channel_id
        ):
            return True
        # Channel participation survives eviction from the short context window
        # and restarts through the existing delivered intention history.
        return bool(await self.database.fetchone(
            "SELECT 1 FROM language_meaning_intentions WHERE guild_id=? AND channel_id=? "
            "AND response_message_id IS NOT NULL LIMIT 1", (event.guild_id, event.channel_id)))

    async def _sleep_presence(self, status: str) -> None:
        if self.is_ready():
            await self.change_presence(status=getattr(discord.Status, status))

    async def on_ready(self) -> None:
        user_id = self.user.id if self.user else "?"
        logger.info("Connected to Discord as %s (%s)", self.user, user_id)
        await self.continuous_cognition.sync_presence()
        await self.reply_delivery.start()
        try:
            await self.archive_manager.start()
        except Exception:
            logger.exception("Failed to resume archive imports")
        try:
            await self.background_learning.start()
        except Exception:
            logger.exception("Failed to start background learning")

    async def _send_background_message(
        self, guild_id: int, channel_id: int, text: str
    ) -> int | None:
        if self.continuous_cognition.sleeping:
            raise ContextGateDeferred("sleeping")
        decision = await self.context_gate.evaluate(
            guild_id=guild_id,
            channel_id=channel_id,
            candidate_text=text,
            source="background",
        )
        if decision.action == "deferred":
            raise ContextGateDeferred(decision.reason)
        if not decision.allowed or decision.text is None:
            return None
        text = decision.text
        channel = self.get_channel(channel_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(channel_id)
            except (discord.Forbidden, discord.NotFound, discord.HTTPException):
                return None
        channel_guild = getattr(channel, "guild", None)
        if channel_guild is not None and channel_guild.id != guild_id:
            return None
        send = getattr(channel, "send", None)
        if send is None:
            return None
        sent = await send(text, allowed_mentions=discord.AllowedMentions.none())
        await self.context_gate.commit_outgoing(
            guild_id=guild_id,
            channel_id=channel_id,
            message_id=int(sent.id),
            text=text,
            bot_user_id=self.user.id if self.user is not None else None,
            target_user_id=None,
            observed_at=sent.created_at,
        )
        return int(sent.id)

    async def on_command_error(
        self, context: commands.Context[commands.Bot], error: commands.CommandError
    ) -> None:
        if isinstance(error, commands.CommandNotFound):
            return
        await super().on_command_error(context, error)

    async def close(self) -> None:
        # Callbacks run in reverse order, including when an earlier stop fails.
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(self.database.close)
            cleanup.push_async_callback(self.cognitive_core.stop)
            cleanup.push_async_callback(self.learning_engine.stop)
            cleanup.push_async_callback(self.semantic_consultant.close)
            cleanup.push_async_callback(self.knowledge_service.stop)
            cleanup.push_async_callback(self.russian_reference.stop)
            cleanup.push_async_callback(self.pipeline.stop)
            cleanup.push_async_callback(self.archive_manager.stop)
            cleanup.push_async_callback(super().close)
            cleanup.push_async_callback(self.reply_delivery.stop)
            cleanup.push_async_callback(self.continuous_cognition.stop)
            cleanup.push_async_callback(self.background_learning.stop)
            cleanup.push_async_callback(self.lexicon.stop_synonym_candidates)
            cleanup.push_async_callback(
                self.semantic_assimilation.dialogue_learning.stop_analysis_warmup)


def create_bot(settings: Settings, database: Database, repository: EventRepository) -> DebilgiBot:
    return DebilgiBot(settings, database, repository)
