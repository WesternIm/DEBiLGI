# Map of the bot

Made by `scripts/offline/module_map.py`, not by hand.


## language: 155 modules, 83024 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| language.dialogue_learning | 7929 | Learn adjacent human exchanges as acts and grammatical slots, not agent facts. | affect, arbitration, banter, chat_norms and 12 more | amend, apply, being, content |
| language.semantic_graph | 6618 | Human propositions and scoped implications, independent of reply wording. | aftermath, applied, asked, asking and 48 more | apply, asking, being, beliefs |
| language.generative_planner | 4510 | Evidence -> independent meaning plans -> grammar; no act-to-reply table. | answer_selection, canonical_claims, dialogue_learning, interlocutor_intent and 4 more | answer, apply, asking, being |
| language.proposition_memory | 3467 | Learn durable, attributed propositions from human events without a teacher. | bot, continuous, dialogue_learning, interlocutor_intent and 2 more | answer, being, beliefs, content |
| language.structured_utterance | 2474 | Shadow structural analysis between word understanding and response planning. | affect, arbitration, assertion_memory, background and 46 more | fragments, inference, numbers, parts |
| language.lexicon | 2269 | Local reference lexicon, personal meanings, server slang and explicit uncertainty. | background, bot, capabilities, causal_reasoning and 11 more | content |
| language.morphology | 1833 | Russian morphology, case government and agreement checks backed by pymorphy3. | abilities, abstract_reasoning, addressing, affect and 95 more | content, heard, loose, parts |
| language.soundness | 1799 | (``DEBILGI_THOUGHT_PARTS``) A thought is held against the whole clause it was read from. | being, by_means, pointed, proposition_memory and 2 more | beliefs, loose |
| language.communication | 1779 | An intended reader update precedes wording and survives surface realization. | arbitration, continuous, dialogue_learning, dialogue_search and 6 more | ear, roles, speech, topics |
| language.semantic_consultant | 1490 | Optional last-resort semantic consultation without surrendering response control. | background, bot, semantic_assimilation |  |
| language.productive_nlg | 1477 | Productive Russian NLG over semantic roles, not authored reply templates. | aftermath, all_and_some, answer_selection, applied and 71 more | content, inference, language, parts |
| language.arbitration | 1424 | Cross-source response candidates, common scoring and deterministic arbitration. | arbitration_repository, continuous, replies | asking, either, habits, order |
| language.capabilities | 1203 | Grounded capability reasoning for explicit modal questions. | generative_planner, lexical_matching |  |
| language.marks | 1175 | Any language as an interface to the agent's thought: which mark shows which role. | concept_web, tongues, word_weight | apart |
| language.semantic_assimilation | 1158 | Consolidate external semantic analysis into durable, provenance-aware lessons. | bot, replies |  |
| language.scales | 997 | Things put in order: what is more, what is less, and what follows (``DEBILGI_THOUGHT_SCALES``). | asked, being, dialogue_learning, frames and 6 more | asking, scales |
| language.being | 967 | Lines that name no doing: where a thing is, who has it, how it is somewhere (``DEBILGI_THOUGHT_BEING``). | communication, dialogue_acts, dialogue_learning, generative_planner and 5 more | being, loose, numbers |
| language.grammarian | 936 | The «grammarian» (stage 4.30, stage D of LAST_MESSAGE39): a small personal network that only *words* a finished plan. | communication, main, productive_nlg |  |
| language.heard_forms | 895 | How people really write and use words, learned from their lines (``DEBILGI_THOUGHT_HEARD``). | aftermath, line_core, main, morphology and 12 more | heard |
| language.causal_reasoning | 866 | Durable cause, condition, prevention and consequence reasoning. | background, bot |  |
| language.arbitration_repository | 787 | SQLite persistence and bounded feedback updates for response arbitration. | bot, replies |  |
| language.dialogue_acts | 764 | General dialogue acts and response obligations above words and templates. | banter, chat_norms, dialogue_learning, meaning_intents and 3 more | roles, scales |
| language.asking | 748 | Being asked with no question in the line (``DEBILGI_THOUGHT_ASKING``). | generative_planner, replies | loose, shares |
| language.russian_reference | 744 | Cached background lookup against the public Russian Wiktionary API. | background, bot |  |
| language.unread_parts | 708 | A line is not lost because of one piece of it (``DEBILGI_THOUGHT_PARTS``). | aftermath, asking, dialogue_learning, ends and 13 more | loose |
| language.line_core | 677 | The heart of a long line, and what is said of the things in it (``DEBILGI_THOUGHT_PARTS``). | being, proposition_memory, scales, semantic_graph and 2 more |  |
| language.dialogue_state | 657 | Topic continuity and cross-turn reference resolution. | continuous, dialogue_learning, dialogue_tasks, generative_planner and 2 more |  |
| language.who_saw | 656 | What another one knows (``DEBILGI_THOUGHT_OTHERS``): who saw what, and so where they will look. | dialogue_learning, generative_planner |  |
| language.own_talk | 633 | How the people of one server talk, counted night by night over the ready books (``DEBILGI_THOUGHT_GROW``). | abilities, applied, asked, communication and 17 more | grow, loose |
| language.interlocutor_intent | 618 | Infer the partner's desired update from exchanges, independently of rewards. | dialogue_learning, meaning_intents, proposition_memory, replies | content |
| language.left_out | 604 | What a line leaves out because the words beside it say it (``DEBILGI_THOUGHT_PARTS``). | generative_planner, proposition_memory, replies, semantic_graph and 1 more |  |
| language.conversation | 603 | Active conversational state, transient response plans and atomic consolidation. | bot |  |
| language.archive_repository | 590 | Persistence boundary for archive jobs and aggregate language statistics. | archive_importer, bot, commands |  |
| language.response_trace | 587 | Durable, event-scoped observability for the complete reply pipeline. | arbitration, bot, delivery, meaning_intents and 2 more |  |
| language.concept_web | 583 | One web of concepts for all languages: a concept is a node of its own, a word only its name. | **nobody** |  |
| language.canonical_claims | 544 | Canonical values for PropositionMemory; no separate store or reply policy. | communication, continuous, dialogue_learning, generative_planner and 5 more | answer, content, parts, scales |
| language.aftermath | 527 | What a doing leaves behind it (``DEBILGI_THOUGHT_APPLY``): «Мария пошла в сад» → «Мария в саду». | ends, generative_planner, purpose, semantic_graph and 4 more |  |
| language.language_clusters | 523 | A language is a concept the agent makes itself, not a label of the alphabet. | semantic_graph |  |
| language.relation_reasoning | 497 | General relation questions grounded in morphology, lexical types and subject facts. | capabilities, generative_planner |  |
| language.shelf | 490 | What the agent read in books (``DEBILGI_THOUGHT_TAUGHT``): known, thought with, not talked like. | continuous, dialogue_learning, generative_planner |  |
| language.open_questions | 489 | Persistent per-user binding between lexical questions and later explanations. | bot, replies |  |
| language.applied | 475 | What was told of a kind, or under a condition, taken to one case (``DEBILGI_THOUGHT_APPLY``). | by_contradiction, dialogue_learning, semantic_graph, soundness and 1 more |  |
| language.writing | 469 | How a line is written, apart from what it says (``DEBILGI_THOUGHT_LOOSE``): «п.р.и.в.е.т.», «cобaкa cпит», «мышышка», «кшка спит». | asking, generative_planner, pragmatics, replies and 1 more |  |
| language.discourse | 464 | Long-term conversational links: turns, addressees, topics and open questions. | archive_repository, bot, conversation |  |
| language.whole_line | 461 | The whole line decides how each of its words is read (``DEBILGI_THOUGHT_WHOLE_LINE``). | being, dialogue_obligations, generative_planner, marks and 2 more | whole_line |
| language.nuances | 457 | What holds of a kind, and what holds otherwise with a few of it (with ``own_word``). | all_and_some, applied, generative_planner, proposition_memory and 3 more |  |
| language.distributional | 455 | Own distributional word vectors (stage Н6): which lemmas are used alike in this community. | arbitration, continuous, dialogue_learning, generative_planner and 8 more | image |
| language.position_reasoning | 455 | Evidence-aware personal positions without stored reply wording. | bot, dialogue_learning, meaning_intents |  |
| language.semantics | 440 | Small learned semantic frames extracted without authored response templates. | archive_repository, self_dataset, usage_learning |  |
| language.abstract_reasoning | 436 | Separated working-world models for abstraction, space and imagination. | background, bot |  |
| language.surface_coherence | 433 | Structural validation for generated response surfaces. | arbitration, grounded_generator, interlocutor_intent, replies | parts |
| language.context_gate | 428 | One working-focus state and relevance gate for every conversational send path. | background, bot, open_questions, replies and 1 more |  |
| language.dialogue_obligations | 428 | Reconstruct an unanswered semantic slot from adjacent turns, then bind an answer. | arbitration, because, continuous, dialogue_learning and 10 more |  |
| language.conversational_repair | 404 | Meaning-bound dialogue repair without exposing internal diagnostics. | context_gate, replies |  |
| language.evaluative_reading | 396 | Evaluative and definitional readings of one clause (stage 4.37, opt-in, read only). | semantic_graph | parts |
| language.pragmatics | 392 | Contextual roles for Russian particles, interjections and discourse markers. | banter, chat_norms, communication, content and 13 more | loose |
| language.language_layer_curriculum | 391 | Linked lessons for using the symbolic language and conversation capabilities. | **nobody** |  |
| language.loose_reading | 391 | A line that is written wrong, and that anyone would understand (``DEBILGI_THOUGHT_LOOSE``). | as_usual, dialogue_learning, generative_planner, new_words and 4 more | loose |
| language.addressing | 390 | Russian direct-address recognition separated from sentence content. | causal_reasoning, continuous, discourse, entities and 7 more | whole_line, wide |
| language.short_acts | 380 | Fast pre-parser for short conversational reactions and their antecedents. | bot, normalizer |  |
| language.run_together | 372 | Words written with nothing between them: «приветкакдела». | entities, pointed, proposition_memory, read_once and 2 more | apart |
| language.stands | 369 | How things stand to one another, and what follows from it (``DEBILGI_THOUGHT_SCENE``). | ends, generative_planner, semantic_graph | scene |
| language.time_spans | 369 | (``DEBILGI_THOUGHT_PARTS``) When and how long, told by words that stand in the forms of a thing done to or of a place («купила 2 билета 7 мая», «принял Олю во вторник», «не писал уже неделю»). | asking, being, by_means, generative_planner and 8 more | parts |
| language.together | 354 | Things that change together: «чем больше масса, тем больше сила» (``DEBILGI_THOUGHT_SCALES``). | communication, productive_nlg, scales, semantic_graph | scales |
| language.construction_nlg | 353 | Local symbolic NLG from semantic relations and Russian constructions. | arbitration, planning, relation_reasoning, semantic_assimilation and 1 more |  |
| language.grammar | 334 | Soft surface grammar learned from token-role sequences in local memory. | asking, communication, content, function_words and 5 more |  |
| language.request_focus | 330 | Keep a request and its answer domain separate from conversation controls. | arbitration, continuous, dialogue_learning, dialogue_obligations and 5 more | content |
| language.valency | 327 | Predicate valency profiles used by the grounded response planner. | conversational_repair, dialogue_state, generative_planner, grounded_generator and 3 more | content, language |
| language.rearranged | 313 | The same line in the order people mostly say it in (``DEBILGI_THOUGHT_LOOSE``). | semantic_graph |  |
| language.no_doer | 310 | Doings that nobody does: «мне пришлось уйти», «Оле не спится», «в лесу стемнело». | being, communication, generative_planner, heard_forms and 4 more | parts |
| language.fillers | 309 | Words people open their lines with for nothing but the talk itself (``DEBILGI_THOUGHT_FILLERS``): «ну», «типо», «короче», «ого», «блин». | dialogue_learning, replies | grounds |
| language.social_reasoning | 304 | Learned social strategy over semantic moves, never stored reply wording. | planning, semantic_assimilation |  |
| language.wondering | 294 | What there is to ask about what was just told (``DEBILGI_THOUGHT_WONDER``). | communication, dialogue_learning, own_talk | wonder |
| language.usage_learning | 290 | Turn reference definitions and temporary examples into reusable graph knowledge. | background, bot, planning |  |
| language.assertion_memory | 288 | Event-backed working assertions and conservative cross-turn hypotheses. | planning, replies |  |
| language.all_and_some | 287 | «Все», «некоторые», «ни один», «только», «не все»: thought of as what may be there at all (``DEBILGI_THOUGHT_ASKING``). | semantic_graph |  |
| language.entities | 287 | Entity and identity context extracted before lexical uncertainty handling. | continuous, models, proposition_memory, replies and 2 more |  |
| language.dialogue_curriculum | 274 | Small, varied multi-turn conversations used as a conversational foundation. | **nobody** |  |
| language.views | 264 | The same thing told from the other side (``DEBILGI_THOUGHT_ASKING``). | generative_planner, read_once, scales, why_so |  |
| language.pointed | 260 | Where it was told: a line not understood whole can still be shown (``DEBILGI_THOUGHT_LOOSE``). | asked_form, generative_planner |  |
| language.english_reading | 245 | English as a second interface to the agent's thought (offline: not in the live reply path yet; ``scripts/offline/bilingual_bench.py`` is where it is used). | **nobody** |  |
| language.habits | 245 | Habits of a person (``DEBILGI_THOUGHT_HABITS``): an expectation built from what they told of themselves, and the surprise when a day goes otherwise. | dialogue_learning |  |
| language.taught | 244 | What the developers told the agent (``DEBILGI_THOUGHT_TAUGHT``), kept apart from what people say. | continuous, generative_planner, replies, shelf | taught |
| language.frames | 240 | What is better depends on what one goes by (``DEBILGI_THOUGHT_FRAMES``). | dialogue_learning, generative_planner |  |
| language.lexical_matching | 239 | Exact-lemma matching policy and explicit guards for lexical false friends. | affect, background, capabilities, context_gate and 14 more |  |
| language.abbreviations | 233 | Recognition, expansion, and alias generation for abbreviations. | content, lexicon, recovery, repository and 3 more |  |
| language.held_thoughts | 232 | Thoughts as objects (``DEBILGI_THOUGHT_BELIEFS``): what someone holds, says or doubts. | applied, generative_planner, proposition_memory, semantic_graph | conditions, parts, revision |
| language.supposing | 229 | What may be so, and nobody told (``DEBILGI_THOUGHT_SURPRISE`` with ``DEBILGI_THOUGHT_PARTS``). | dialogue_learning, generative_planner |  |
| language.asked_form | 226 | What of a found line is asked for: it stands there in the form the question asks for it in (``DEBILGI_THOUGHT_LOOSE``). | pointed |  |
| language.word_relations | 220 | Learn lexical dependencies and preserve grammatical participants in speech. | dialogue_learning, interlocutor_intent, planning, proposition_memory and 1 more |  |
| language.ends | 218 | The ends of a row and its middle (``DEBILGI_THOUGHT_SCENE``): «Что внизу?», «Кто последний?», «Что между стулом и окном?», «Что южнее всего?». | generative_planner, own_trials |  |
| language.what_kind | 216 | Of what kind a quality is («Какого цвета Карлуша?»): «серый» is a colour because people say «серого цвета». | asking, generative_planner, heard_forms, semantic_graph and 1 more |  |
| language.pieces | 209 | Where the words of a language end, when it does not write it: «老师读书». | marks |  |
| language.parted | 208 | A long sentence of a book taken apart, and only what tells something whole is kept. | semantic_graph |  |
| language.ruwordnet | 206 | Read-only RuWordNet senses and typed links; never a response generator. | bot, lexicon |  |
| language.function_words | 198 | Shared service-word policy for topical terms and graph relation endpoints. | aftermath, being, content, dialogue_obligations and 4 more |  |
| language.own_word | 195 | What the agent knows of its own last word: how it came to it, and how often that way was right (``DEBILGI_THOUGHT_SURPRISE`` with ``DEBILGI_THOUGHT_PARTS``). | dialogue_learning, generative_planner, heard_forms, proposition_memory and 1 more |  |
| language.assertion_experience | 194 | Learn applicability of local hypotheses from explicit, attributed feedback. | bot, replies |  |
| language.grammar_semantics_curriculum | 192 | Operational drills for Russian grammar, lexical relations and contextual meaning. | **nobody** |  |
| language.because | 186 | What may have brought about a thing no cause was told of, put as a question. | arbitration, communication, dialogue_tasks, generative_planner and 2 more |  |
| language.facts | 186 | Structured facts used as semantic invariants across surface realization. | arbitration, construction_nlg |  |
| language.planning | 186 | Boundary between a structured decision and any future surface wording. | generative_planner, grounded_generator, replies |  |
| language.by_means | 182 | What stands in the instrumental has a place of its own in a thought (with ``own_word``). | semantic_graph | asking |
| language.plan_tree | 182 | The plan as a tree for a surface layer: ``thought_to_tree`` (stage 4.24, «Этап A грамматиста»). | grammarian |  |
| language.whoever | 179 | «Кто не работает, тот не ест», «Все, кто спит, молчат», «Глеб любит всех, кто поёт» (``DEBILGI_THOUGHT_ASKING``). | generative_planner, semantic_graph |  |
| language.joined | 174 | Several things in one place of a thought (``DEBILGI_THOUGHT_PARTS``): «Бабушка и дед продали дачу». | asked, being, canonical_claims, generative_planner and 9 more |  |
| language.tokenizer | 170 | Deterministic tokenizer for local Discord language statistics. | addressing, arbitration, archive_repository, assertion_experience and 43 more | content |
| language.syntax_backend | 162 | Optional local Slovnet dependency parser. | dialogue_learning, main, structured_utterance |  |
| language.recovery | 161 | Minimal recovery surfaces for failures that cannot be reasoned through. | policy, reference_answers, replies |  |
| language.archive_importer | 156 | Restartable, batched archive import orchestration. | bot, commands |  |
| language.content | 156 | Shared extraction of topical surface words and normalized content lemmas. | arbitration, archive_repository, background, capabilities and 36 more |  |
| language.preferences | 156 | What the agent likes, learned from its own choices (``DEBILGI_THOUGHT_PREFERENCES``). | dialogue_learning, meaning_intents |  |
| language.tongues | 156 | A line in another language, understood as the same thought (``DEBILGI_THOUGHT_TONGUES``). | semantic_graph | tongues |
| language.new_words | 150 | A line about things nobody has a word for yet (``DEBILGI_THOUGHT_LOOSE``): «Все манпоки любят балпыху», «Рулас это манпок». | ends, semantic_graph |  |
| language.semantic_reply_plan | 150 | Intention-bound semantic plans for the first clarification-only iteration. | delivery_repository, models, processing_outcomes, quality_loop |  |
| language.purpose | 149 | What a thing is done for: «Тимур поехал в Омск, чтобы учиться.» | generative_planner, productive_nlg, semantic_graph, who_saw |  |
| language.as_usual | 148 | The same said the way it is mostly said (``DEBILGI_THOUGHT_LOOSE``). | semantic_graph |  |
| language.set_in | 145 | A bare answer set into the question it answers, in the place of the word that asks. | because, proposition_memory |  |
| language.structural_learning | 140 | Sparse online features for learning response structure without an LLM. | arbitration, arbitration_repository |  |
| language.own_trials | 137 | «Ты умеешь складывать?»: it tries, and says what came of it (``DEBILGI_THOUGHT_SELF``). | generative_planner | self |
| language.whose | 134 | Whose a thing is («Чей телефон лежит на столе?», «Чья это машина?»): asked of the one told beside the thing («телефон Маши», «мой зонт») or of the one it belongs to. | generative_planner, semantic_graph |  |
| language.measured | 130 | «У Веры на 6 бусин больше, чем у Инны», «в 3 раза меньше»: so many, told beside another heap (``DEBILGI_THOUGHT_NUMBERS``). | productive_nlg, semantic_graph |  |
| language.ways | 126 | All the ways things may be, given what was told under conditions (``DEBILGI_THOUGHT_ASKING``). | semantic_graph |  |
| language.addressing_curriculum | 115 | Dialogue drills for Russian direct address and its ambiguous neighbours. | **nobody** |  |
| language.grounded_generator | 115 | Conservative runtime fallback without Markov or external text generation. | **nobody** |  |
| language.dialogue_search | 114 | Search semantic continuations for a user assertion. | generative_planner |  |
| language.deeds | 112 | A deed told of as a thing: «Бегать полезно», «Курить это вредно», «Тяжело ли рано вставать?» (``DEBILGI_THOUGHT_LOOSE``). | semantic_graph |  |
| language.sentence_understanding | 112 | Sentence-first comprehension over lexical gaps, relations and recent context. | bot |  |
| language.comprehension_tasks | 105 | Task-scoped comprehension: interpret a request before acquiring its evidence. | sentence_understanding |  |
| language.premise_reasoning | 101 | Small, explicit inference chains from lexical senses and the current roles. | generative_planner |  |
| language.definition_relations | 100 | Conservative relations from explicit definitions, not encyclopedia hyperlinks. | lexicon, repository |  |
| language.either | 94 | «Захар в зале или в подвале», «Захар пьёт чай или кофе» (``DEBILGI_THOUGHT_ASKING``). | semantic_graph |  |
| language.dialogue_task_reasoning | 93 | Turn fully grounded dialogue-task changes into semantic plans. | generative_planner |  |
| language.by_contradiction | 85 | «Если Захар спит, то лампа не горит. | semantic_graph |  |
| language.why_so | 85 | Whom «он» is in «Сундук не влез в ящик, потому что он большой» (``DEBILGI_THOUGHT_SCENE``). | left_out, semantic_graph | scene |
| language.same_marks | 82 | One mark for what every script writes in its own way: «？», «؟» and «?» all ask; and what stands on a letter belongs to its word: «Фи́зика», «بِسْمِ», «हिन्दी» are one word each. | entities, language_clusters, marks, replies and 4 more |  |
| language.read_once | 81 | A line read once is not read again in the same turn. | semantic_graph |  |
| language.clarification_policy | 80 | Recognize contact and keep lexical research out of questions to a speaker. | arbitration, dialogue_learning, generative_planner, replies and 1 more |  |
| language.lexical_gaps | 74 | Separate missing definitions from information needed for the current task. | arbitration |  |
| language.processing_outcomes | 73 | Durable diagnostic storage for semantic planning and realization outcomes. | bot, replies |  |
| language.repair_signals | 67 | Shared, conservative signals that the user is correcting a prior answer. | dialogue_acts, dialogue_state, feedback, response_requirements |  |
| language.self_dialogue_curriculum | 67 | Natural first-person answers for questions about cognition and inner experience. | **nobody** |  |
| language.lexical_choice | 66 | Choose a surface lexeme for an already selected concept. | generative_planner |  |
| language.surface_policy | 66 | Shared policy for text that describes internals instead of answering a user. | arbitration, grounded_generator, self_dataset, semantic_assimilation and 1 more |  |
| language.models | 62 | Discord-independent archive import models. | archive, archive_importer, archive_repository, commands |  |
| language.reference_answers | 57 | Bind a reference definition to a requested topic, not incidental word overlap. | replies |  |
| language.copying | 48 | A repetition of input isn't a distributionally generated response. | arbitration |  |
| language.response_requirements | 48 | Mandatory semantic goals, shared by normal generation and recovery. | arbitration, replies |  |
| language.syntax_models | 45 | Explicit, checksum-verified installation of the published Slovnet models. | syntax_backend |  |
| language.warm_start_curriculum | 42 | Structural warm-start policy without authored prompt-to-reply pairs. | **nobody** |  |
| language.ruwordnet_models | 40 | Explicit installation of the published RuWordNet 2.0 SQLite database. | **nobody** |  |
| language.answer_selection | 36 | Choose the amount of wording for a selected proposition. | generative_planner |  |
| language.ngrams | 16 | Pure frequency helpers for token and n-gram extraction. | archive_repository |  |
| language.reply_patterns | 15 | Aggregate reply shapes without attaching opinions to authors. | archive_repository |  |
| language.research_wait | 10 | A pending reference lookup is resumable work, not a failed reply. | delivery, replies |  |

## cognition: 14 modules, 8139 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| cognition.continuous | 2262 | Persistent local cognition that keeps working between Discord events. | bot, meaning_intents, proposition_memory, replies | content, image, unsaid, weight |
| cognition.dialogue_tasks | 1716 | Persistent dialogue deliberation over effects, evidence and unfinished work. | bot, communication, dialogue_learning, dialogue_task_reasoning and 2 more | content, fragments, parts, scales |
| cognition.core_repository | 1059 | SQLite persistence for episodes, semantic memory, models, state, and shadow intents. | bot, core, engine, replies and 2 more |  |
| cognition.affect | 603 | Persistent continuous affect shaped by observed interaction consequences. | banter, bot, chat_norms, continuous and 6 more | content, reading |
| cognition.word_weight | 591 | The weight of words (``DEBILGI_THOUGHT_WEIGHT``): what a word does to whoever it is said about. | affect, chat_norms, continuous, dialogue_learning and 2 more | weight, whole_line |
| cognition.world_model | 401 | Persistent expectations and learned categorical pattern weights. | bot, commands, core, learning and 1 more |  |
| cognition.features | 331 | Neutral, deterministic behavioral measurements over normalized events. | bot, cognition, commands, learning and 1 more |  |
| cognition.chat_norms | 237 | C — the mentality of the chat (4.43, flag ``DEBILGI_THOUGHT_CONTENT`` only). | affect, continuous, dialogue_learning, meaning_intents |  |
| cognition.core | 221 | Orchestration for Cognitive Core v0.2 in strictly shadow-only mode. | bot, cognition, commands, simulation |  |
| cognition.learning | 212 | Shadow learning engine: predict, observe, calculate d, update pattern weights. | bot, cognition, simulation |  |
| cognition.banter | 153 | Play or attack (``DEBILGI_THOUGHT_WEIGHT``): what a bad word to someone's face was. | affect, chat_norms |  |
| cognition.models | 142 | Persistent models produced by Cognitive Core v0.2. | core, core_repository, decision, engine and 6 more |  |
| cognition.expectations | 136 | Expectation models and similarity-weighted categorical prediction. | bot, core_repository, difference, learning and 2 more |  |
| cognition.difference | 75 | Prediction error for categorical expectations. | core, core_repository, world_model |  |

## discord: 10 modules, 5827 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| discord.replies | 3050 | Narrow opt-in bridge from a stored intent to a harmless text reply. | bot | answer, asking, content, dispute |
| discord.commands | 1069 | Read-only diagnostics exposed as administrator-only slash commands. | bot |  |
| discord.bot | 605 | Discord bot composition root. | commands, main |  |
| discord.table | 281 | A game played in talk (``DEBILGI_THOUGHT_TABLE``): the mind that plays and the one that talks are the same one. | replies |  |
| discord.delivery | 254 | Single-consumer durable replies with conservative handling of ambiguous sends. | bot, events |  |
| discord.reply_workflow | 231 | Preparation and post-send bookkeeping for durable gateway reply jobs. | bot, delivery |  |
| discord.events | 165 | Discord gateway listeners that only normalize and persist observations. | bot |  |
| discord.delivery_repository | 97 | Durable delivery state, separate from observation processing and diagnostics. | bot, delivery |  |
| discord.archive | 52 | Discord history adapter for the language archive importer. | bot |  |
| discord.permissions | 23 | Minimal Discord gateway intents and bot permissions. | bot |  |

## reckoning: 14 modules, 5739 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| reckoning.shares | 1104 | Numbers that are parts, and what people ask of them (``DEBILGI_THOUGHT_SHARES``): «20% от 50», «2,5 * 4», «3x + 7 = 1», «Билет стоил 500, цена выросла на 20%. | asked, asking, generative_planner, measures |  |
| reckoning.stories | 856 | Heaps told of in words: «У Пети было 5 яблок. | asked, hearing, own_talk |  |
| reckoning.written | 486 | A turn with a line of signs in it («Сколько будет 2 + 3?», «x + 2 = 5, чему равен x?», «S = v * t. | abilities, dialogue_learning, generative_planner, replies |  |
| reckoning.grid | 410 | A plane of cells to think on (``DEBILGI_THOUGHT_SCENE``): how big a thing is, and where one comes by going. | generative_planner, measures |  |
| reckoning.asked | 384 | «Сколько яблок осталось у Пети?» answered from what was told, by heaps (``DEBILGI_THOUGHT_NUMBERS``). | generative_planner, own_talk, semantic_graph, shares and 1 more | shares |
| reckoning.hearing | 329 | From what the mind read in a line to the amounts told in it (``stories.Told``). | asked, shares, written |  |
| reckoning.rounds | 314 | What comes after what (``DEBILGI_THOUGHT_TIME``): days, months, seasons, whose turn it is. | generative_planner, hours |  |
| reckoning.rows | 301 | A long doing done the short way: «1 + 2 + 3 + … + 100». | abilities, grid, written |  |
| reckoning.measures | 299 | Small and large measures (``DEBILGI_THOUGHT_TIME``): «Сколько секунд в 3 минутах?», «Что дольше, 3 минуты или 200 секунд?». | frames, generative_planner, hours, rounds and 1 more |  |
| reckoning.heaps | 280 | What can be done with a heap of things, and what follows from it. | grid, rows, shares, signs and 2 more |  |
| reckoning.hours | 278 | When and how long (``DEBILGI_THOUGHT_TIME``): points on a line and the lengths between them. | generative_planner |  |
| reckoning.abilities | 271 | Abilities come to be used by themselves: numbers are shown and something is asked of them. | generative_planner, own_talk, written |  |
| reckoning.ledgers | 251 | What a word does to the numbers beside it, found from lists alone. | dialogue_learning, generative_planner |  |
| reckoning.signs | 176 | Signs are one more language for what is done with heaps: «5 - 2 = 3». | written |  |

## play: 16 modules, 3476 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| play.mind | 510 | A mind for games it is told only the rules of. | blind, other, table, why |  |
| play.hand | 387 | Driving a pointer: a movement is thrown whole, and gets more exact with every repeat. | **nobody** |  |
| play.sight | 380 | Following things that have no names, through crossings and out of sight. | carry, chain, follow, hand and 3 more |  |
| play.reflex | 377 | Acting in time: what to press, how soon, and where it will be when the press gets there. | carry, chain, hand, range |  |
| play.reasons | 289 | Why a move wins: what on the board it hangs on, told by how things stand to one another. | mind |  |
| play.blind | 276 | Games where all choose at once, or where not everything is shown. | **nobody** |  |
| play.player | 240 | The one who plays: watches, keeps in mind what went out of sight, shows a place, learns by it. | **nobody** |  |
| play.standing | 205 | How well one stands, seen at a glance: by what is on the board, without playing on. | mind |  |
| play.chain | 189 | Deeds one after another, where only the last is felt: take, bring, let go. | hand |  |
| play.why | 152 | «Why did you move so?», found out and not made up: what is on the board is taken away thing by thing, and what the move does not outlive is its reason. | table |  |
| play.causes | 131 | What brings what about, told from what only comes along with it. | room |  |
| play.reads | 105 | Reads how another player chooses where all choose at once. | blind |  |
| play.other | 85 | Who sits across the board: what they will do next, and how they go about it. | **nobody** |  |
| play.habits | 63 | The web of actions: what I see, what I do, what I expect of it. | player, reflex |  |
| play.myself | 59 | What one knows of oneself: which part of the mind has been right, and where. | mind |  |
| play.rules | 28 | What a game is to the mind: rules it can ask, and nothing told about how to win. | mind, other, reasons, standing and 1 more |  |

## (top): 29 modules, 3242 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| config | 1152 | Environment-backed application configuration. | addressing, affect, applied, arbitration and 52 more | amend, answer, apart, apply |
| background | 1150 | Scheduled learning, graph maintenance, self-checks and restrained initiative. | bot |  |
| secret_vault | 395 | Password-encrypted, Git-ignored storage for runtime credentials. | main |  |
| simulation | 138 | Offline JSONL replay for inspecting the full shadow cognition chain. | **nobody** |  |
| local_config | 101 | Create a Git-ignored, machine-local configuration file safely. | **nobody** |  |
| runtime_lock | 86 | Cross-process guard that keeps one Discord bot attached to a database. | main |  |
| main | 75 | Application entry point. | **nobody** | heard |
| logging | 61 | Logging configuration that never includes secrets. | main |  |
| personality | 23 | Innate personality and its context-dependent expression. | **nobody** |  |
| cognition | 12 | Inspectable, non-neural Cognitive Core v0.2. | affect, chat_norms, continuous, dialogue_learning and 2 more |  |

## experience: 5 modules, 2595 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| experience.meaning_intents | 1941 | Learn choices between meanings from consequences of actually sent actions. | banter, bot, chat_norms, communication and 3 more | content, dispute, guesses, islands |
| experience.repository | 272 | SQLite persistence and reinforcement for utterance consequences. | bot, consolidation, engine, policy |  |
| experience.feedback | 156 | One conservative feedback attribution contract for every learning consumer. | arbitration_repository, consolidation, continuous, dialogue_learning and 5 more |  |
| experience.consolidation | 152 | Observe consequences and update the experience of delivered utterances. | bot, replies, short_acts |  |
| experience.models | 74 | Persistent experience records and prepared utterance metadata. | consolidation, delivery_repository, engine, replies and 4 more |  |

## knowledge: 6 modules, 2333 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| knowledge.repository | 915 | SQLite concept graph, acquisition ledger, and event-based query balance. | bot, service |  |
| knowledge.service | 904 | Background acquisition service that keeps network latency outside the event queue. | bot, replies |  |
| knowledge.policy | 226 | Event-driven policy for deciding when an external concept lookup is useful. | background, bot, service |  |
| knowledge.wikipedia | 157 | Small read-only client for the MediaWiki Action API. | background, bot |  |
| knowledge.models | 73 | Models shared by Wikipedia acquisition, storage, and language grounding. | policy, replies, repository, service and 1 more |  |
| knowledge.text | 58 | Text normalization for concept lookup without a heavyweight NLP dependency. | policy, repository, service |  |

## dataset: 1 modules, 1292 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| dataset.self_dataset | 1292 | Build a feedback-aware Instruction/Q&A corpus and a growing concept graph. | background, bot, context_gate, dataset and 5 more |  |

## games: 8 modules, 1125 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| games.chess | 228 | Chess by its rules alone: how each piece goes, check, mate, and when nobody wins. | table |  |
| games.boards | 226 | Games with turns, by their rules alone; the mind that plays them knows none of these names. | table |  |
| games.pendulum | 161 | Pendulum, the card game of the bot's owner, by its rules alone. | **nobody** |  |
| games.follow | 147 | Following games: cups and a ball, and their kin, for ``debilgi.play``. | **nobody** |  |
| games.range | 135 | A training ground for quickness: lights, choices and moving targets, for ``debilgi.play``. | drive |  |
| games.carry | 106 | A training ground for carrying: take a thing, bring it to its place, let it go. | **nobody** |  |
| games.drive | 86 | A training ground for the hand: the same lights and targets, with a pointer that has to be driven there. | carry |  |
| games.room | 36 | A room of things that set one another off, and nobody tells which. | **nobody** |  |

## memory: 2 modules, 915 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| memory.short_term | 461 | Bounded, decaying, guild-isolated short-term event memory. | bot, commands, learning, long_term and 3 more |  |
| memory.long_term | 454 | Selective consolidation and context-driven recall of compressed memories. | background, bot |  |

## diagnostics: 2 modules, 812 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| diagnostics.quality_loop | 485 | Route observed answer failures into existing learning mechanisms. | bot |  |
| diagnostics.progress | 327 | Comparable learning metrics for recent and preceding observations. | commands, diagnostics |  |

## events: 4 modules, 811 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| events.repository | 259 | Persistence boundary for normalized events. | assertion_experience, bot, commands, continuous and 6 more |  |
| events.pipeline | 254 | Durable event queue with recovery, replay, and duplicate-processing protection. | bot, commands, events |  |
| events.normalizer | 180 | Pure functions that translate observations into normalized events. | events |  |
| events.models | 118 | Discord-independent event types. | affect, arbitration_repository, assertion_experience, assertion_memory and 47 more |  |

## literacy: 4 modules, 699 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| literacy.reasoner | 505 | Pure symbolic analysis, alphabets and bounded arithmetic. | engine |  |
| literacy.repository | 111 | Persistence for character observations without retaining additional raw text. | bot, engine |  |
| literacy.models | 48 | Models for deterministic symbolic literacy. | engine, reasoner, repository |  |
| literacy.engine | 35 | Observe symbolic usage and expose exact facts to the reply layer. | bot |  |

## personality: 3 modules, 640 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| personality.perspective | 400 | A unified, inspectable point of view used before opinion and wording. | capabilities, personality, planning, position_reasoning and 1 more |  |
| personality.expression | 150 | Phenotype-like personality expression derived from genome, state, and experience. | bot, personality, perspective, planning and 1 more |  |
| personality.genome | 90 | Immutable innate priors: tendencies, never authored phrases. | affect, bot, communication, decision and 8 more |  |

## social: 4 modules, 583 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| social.repository | 187 | Persistence for per-event reactions and slowly learned relationship baselines. | affect, bot, engine, replies |  |
| social.engine | 158 | Compose primitive social drives from text, state, personality and relationship history. | bot |  |
| social.signals | 157 | Lexical evidence and surface affinity for reaction primitives, never response phrases. | affect, continuous, dialogue_acts, dialogue_learning and 8 more |  |
| social.models | 81 | Models for primitive and dynamically blended social reactions. | affect, dialogue_acts, engine, perspective and 4 more |  |

## autonomy: 3 modules, 426 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| autonomy.repository | 261 | Persistent open goals and event-based initiative balance. | autonomy, background, bot, policy |  |
| autonomy.policy | 123 | Expected-information initiative policy with no time-based cooldown. | autonomy, bot, replies |  |
| autonomy.models | 42 | Models for autonomous goals and initiative decisions. | policy, repository |  |

## reflection: 3 modules, 411 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| reflection.repository | 213 | Persistence and slow aggregation of private reflections. | bot, engine |  |
| reflection.engine | 147 | Compare predicted and actual reply outcomes and derive reusable strategy lessons. | bot, consolidation |  |
| reflection.models | 51 | Models for private post-outcome reflection. | engine, perspective, planning, repository |  |

## storage: 2 modules, 219 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| storage.database | 141 | Small asynchronous SQLite boundary. | abstract_reasoning, affect, arbitration_repository, archive_repository and 43 more |  |
| storage.migrations | 78 | Ordered, checksum-verified SQL migrations. | database |  |

## actions: 1 modules, 154 lines

| part | lines | what it is for | called by | flags |
|---|---|---|---|---|
| actions.decision | 154 | Deterministic shadow decision scoring, independent from phrase generation. | core |  |
