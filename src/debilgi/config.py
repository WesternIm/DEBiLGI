"""Environment-backed application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values, load_dotenv


class ConfigurationError(RuntimeError):
    """Raised when required application configuration is missing or invalid."""


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def thought_content_enabled() -> bool:
    """``DEBILGI_THOUGHT_CONTENT=1``: own doings and the request focus (stage 4.32); off by default.

    Read per call (like ``DEBILGI_GRAMMARIAN``), so a test or a probe can switch it per process.
    """
    return os.environ.get("DEBILGI_THOUGHT_CONTENT", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def dense_outcomes_enabled() -> bool:
    """``DEBILGI_DENSE_OUTCOMES=1`` (stage Н1): a person's next message right after the agent's turn
    to them is read as their reaction to it even without a Discord reply link; off by default.

    It feeds what the agent learns of reactions (consequences, the person forecast), never reward,
    a goal or a fact. Read per call, like ``DEBILGI_THOUGHT_CONTENT``.
    """
    return os.environ.get("DEBILGI_DENSE_OUTCOMES", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def gain_modulation_enabled() -> bool:
    """``DEBILGI_GAIN_MODULATION=1`` (stage Н5): the arbitrator's feature weights are modulated by
    the agent's current state, ``w_eff = w * (1 + tanh(sum_k M[f, k] * s_k))``, and by the kind
    of the incoming turn (an expert offset per turn kind, mixed in by ``n / (n + 20)`` of its own
    observations). Both start at zero, so without experience the choice is the old one; they move
    only by the same explicit feedback that moves the weights. Off by default. Read per call."""
    return os.environ.get("DEBILGI_GAIN_MODULATION", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def sleep_replay_enabled() -> bool:
    """``DEBILGI_SLEEP_REPLAY=1`` (stage Н9): once a sleep every server's learned arbitration
    values drift a little back toward their base (forgetting), and with arbitration learning on
    the latest explicit feedback is replayed at a quarter of the learning rate. Off by default.
    Read per call."""
    return os.environ.get("DEBILGI_SLEEP_REPLAY", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def night_gap_repair_enabled() -> bool:
    """Keep epistemic limits as unresolved sleep observations, not findings."""
    return os.environ.get("DEBILGI_NIGHT_GAP_REPAIR", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def night_known_dir_enabled() -> bool:
    """Create the developers' known-facts directory before night maintenance writes."""
    return os.environ.get("DEBILGI_NIGHT_KNOWN_DIR", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def night_native_replay_enabled() -> bool:
    """Replay the original event through the native planner; record the solver and grounds."""
    return os.environ.get("DEBILGI_NIGHT_NATIVE_REPLAY", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def night_material_revision_enabled() -> bool:
    """Revisit exhausted native sleep gaps when their available knowledge changes."""
    return os.environ.get("DEBILGI_NIGHT_MATERIAL_REVISION", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def night_native_continue_enabled() -> bool:
    """A nonfinding is not a reason to stop exploring the remaining native tools."""
    return os.environ.get("DEBILGI_NIGHT_NATIVE_CONTINUE", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def late_inhibition_enabled() -> bool:
    """``DEBILGI_LATE_INHIBITION=1``: a reaction that cannot be said this turn (a question right
    after the agent's own question) no longer suppresses the other reactions it competes with.
    Inhibition comes after the gate, as in winner-take-all over admissible units only. Off by
    default. Read per call."""
    return os.environ.get("DEBILGI_LATE_INHIBITION", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def thinking_enabled() -> bool:
    """``DEBILGI_THINKING=1``: when the first pass finds nothing to say, the agent thinks before
    falling silent. A bounded chain of inner moves over meanings (restating an elliptic turn
    first) runs further passes; the chain is written to the trace. Off by default. Read per
    call."""
    return os.environ.get("DEBILGI_THINKING", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_language_enabled() -> bool:
    """``DEBILGI_THOUGHT_LANGUAGE=1``: a turn is read into one thought (``ClauseThought``, the
    record the agent plans in before any wording) with its question kept: a question stays a
    question and the asked role holds the interrogative. The record is what two agents, or two
    passes of thinking, hand each other instead of text. Off by default. Read per call."""
    return os.environ.get("DEBILGI_THOUGHT_LANGUAGE", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_inference_enabled() -> bool:
    """``DEBILGI_THOUGHT_INFERENCE=1`` (with ``DEBILGI_THOUGHT_LANGUAGE``): a genitive noun right
    after a noun is read as its possessor («брат Оли»), and a question about someone else is
    answered on records in up to two steps: «Петя — брат Оли» and «Петя живёт в Алматы» answer
    «Где живёт брат Оли?»; a step that only the other speaker's records can make is asked of
    them as a question of its own. Off by default. Read per call."""
    return thought_language_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_INFERENCE", "0").strip().lower() in {"1", "true", "yes", "on"}


def thought_answer_enabled() -> bool:
    """``DEBILGI_THOUGHT_ANSWER=1`` (with ``DEBILGI_THOUGHT_INFERENCE``): the live reply answers a
    question about someone else on what the asker told in this channel, in up to four records
    («Петя — брат Оли», «Петя живёт в Туле» → «Где живёт брат Оли?»), and, with
    ``DEBILGI_THOUGHT_RULES``, on the rules people of this server confirmed, or says a guess with
    a word people here use for not being sure. Nothing anyone else told is used. Off by default.
    Read per call."""
    return thought_inference_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_ANSWER", "0").strip().lower() in {"1", "true", "yes", "on"}


def thought_fragments_enabled() -> bool:
    """``DEBILGI_THOUGHT_FRAGMENTS=1`` (with ``DEBILGI_THOUGHT_LANGUAGE``): the reader takes
    the pieces people leave unsaid from the conversation and the verb: a bare «да»/«нет» answers
    the yes/no question just heard, a bare noun phrase answers any question just heard, and a
    past verb without a subject («в двух местах сломала ногу») is the speaker's own. Off: the
    reader reads exactly as before. Read per call."""
    return thought_language_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_FRAGMENTS", "0").strip().lower() in {"1", "true", "yes", "on"}


def thought_dispute_enabled() -> bool:
    """``DEBILGI_THOUGHT_DISPUTE=1`` (with ``DEBILGI_THOUGHT_FRAGMENTS``): when a person says of
    themselves something other than they said before («Не, я из Бишкека» after «я из Казани»),
    the turn is marked as going against their own word, a «нет» only counts against the agent's
    reply when it is about what that reply said, and how to answer such a turn is learned from
    how people answer it. Off: as before. Read per call."""
    return thought_fragments_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_DISPUTE", "0").strip().lower() in {"1", "true", "yes", "on"}


def thought_islands_enabled() -> bool:
    """``DEBILGI_THOUGHT_ISLANDS=1``: the agent puts a word of the person into a reply it learned
    from people only where people of this server were heard to use that word so: a verb takes
    an asked slot («кем ...?», «на кого ...?») only with the preposition and case people used
    with that verb («работаю врачом» lets «кем работаешь?» through, nothing lets «кем
    живёшь?»). Off: as before. Read per call."""
    return os.environ.get("DEBILGI_THOUGHT_ISLANDS", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_roles_enabled() -> bool:
    """``DEBILGI_THOUGHT_ROLES=1``: before answering, the agent asks itself of the line «кто?
    что делает? кого? кому? где? откуда? когда? сколько?» from its own reading, and from the
    questions people of this server answered with such words; a line where «ты» does something
    («пока ты спал») is not taken for an opinion of the addressee. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_ROLES", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_knowledge_enabled() -> bool:
    """``DEBILGI_THOUGHT_KNOWLEDGE=1``: each record of meaning keeps where it came from (the
    person said it, or said yes to the agent's own guess) and what it rests on. A record the
    person has since said otherwise of is the past, not the present; a record from a message they
    deleted is forgotten, and so is all that rested only on it. Off: every record stands as
    before."""
    return os.environ.get("DEBILGI_THOUGHT_KNOWLEDGE", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_concepts_enabled() -> bool:
    """``DEBILGI_THOUGHT_CONCEPTS=1`` (Я8): the agent's thinking goes by what a reading marked
    (a link of identity, a name) and not by Russian words, so that it can reason the same on its
    own concept numbers, the words being only bound to them. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_CONCEPTS", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_self_enabled() -> bool:
    """``DEBILGI_THOUGHT_SELF=1``: the agent holds no ready view of itself (that it is a learning
    companion, that its thinking develops, that it feels interest); it knows of itself only what
    its own record shows, as of anyone else, and may not know. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_SELF", "").strip().lower() in {
        "1", "true", "yes", "on"}


def own_word_enabled() -> bool:
    """The agent looks at its own last word: by which way it came to it, on what it rests and how
    sure it may be (``DEBILGI_THOUGHT_SURPRISE`` with ``DEBILGI_THOUGHT_PARTS``)."""
    return thought_surprise_enabled() and thought_parts_enabled()


def thought_others_enabled() -> bool:
    """``DEBILGI_THOUGHT_OTHERS=1``: what another one has in mind is what they saw and were told,
    and not all that the agent knows (``language.who_saw``). Off: such a question is not
    understood."""
    return os.environ.get("DEBILGI_THOUGHT_OTHERS", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_asking_enabled() -> bool:
    """``DEBILGI_THOUGHT_ASKING=1``: a request, a line with no end and a line with things to choose
    from under it are heard as what they ask («Укажи столицу Кубы.», «Летучие мыши относятся к»;
    ``language/asking.py``). Off: only questions ask."""
    return thought_answer_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_ASKING", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_loose_enabled() -> bool:
    """``DEBILGI_THOUGHT_LOOSE=1``: a line written wrong that anyone would understand («кот рыба
    съел») is read by weighing its signs, and kept as a guess (``language/loose_reading.py``).
    Off: a line whose signs do not agree is not read."""
    return thought_rules_enabled() and thought_parts_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_LOOSE", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_surprise_enabled() -> bool:
    """``DEBILGI_THOUGHT_SURPRISE=1``: each guess the agent said is an expectation; what the
    person says after it confirms or refutes it, and the agent keeps the record of each way of
    guessing (carrying a doing over, supposing «а если бы»). A way it was more often wrong in
    than right with this person it no longer says as a guess, but asks. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_SURPRISE", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_satiation_enabled() -> bool:
    """``DEBILGI_THOUGHT_SATIATION=1``: tired of a way of saying a thing, the agent turns to
    another way people here used, never to a wording people never used so (a guess of the word
    islands): neither the tiredness nor its own taste ranks such a guess above an attested
    reply. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_SATIATION", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_preferences_enabled() -> bool:
    """``DEBILGI_THOUGHT_PREFERENCES=1``: the agent learns what it likes from its own choices,
    made where other ways were open (each choice keeps what the other ways were about), and says
    it as a guess about itself, in the words people use for what they keep coming back to.
    Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_PREFERENCES", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_record_enabled() -> bool:
    """``DEBILGI_THOUGHT_RECORD=1``: the agent keeps a record, by person and verb, of how they
    took its own words to them (held, or put right) and says its next statement to that person
    with that verb as the record bears it out: more carefully («наверное, …») where it was put right more often than not, more
    boldly (its guess said plainly) where it held more often than not. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_RECORD", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_ear_enabled() -> bool:
    """``DEBILGI_THOUGHT_EAR=1`` (with ``DEBILGI_THOUGHT_LANGUAGE``): before a wording is said
    the agent reads it with its own reader, the one it reads people with, and says it only if
    what it reads back is the thought it meant to say (the same doing, the same yes or no, the
    same kind of clause, each participant in its own role). Where a part of a reply has several
    wordings, the first one that reads back right is taken, not only the first one made.
    Off: as before."""
    return thought_language_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_EAR", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_unsaid_enabled() -> bool:
    """``DEBILGI_THOUGHT_UNSAID=1``: a turn the agent stayed silent on keeps, in its night hole,
    what was left unsaid: why it was silent (no thought, no form people use for it, no wording
    that read back right), the shape of what it heard (the doing, the kind of clause and the
    roles, without the names) and the shape of what it meant to say, if it meant anything. The
    holes can then be read grouped by that shape, so the night can look for how people say it.
    Off: a hole keeps only what it kept before."""
    return os.environ.get("DEBILGI_THOUGHT_UNSAID", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_night_enabled() -> bool:
    """``DEBILGI_THOUGHT_NIGHT=1`` (with ``DEBILGI_THOUGHT_LANGUAGE``): the night works on a line
    the agent was silent on as on what it heard, not as on a question. Lines people said of the
    same shape (the same kind of clause and roles; the same doing first, another doing only if it
    is among the nearest words of this one learned on the server, and with the same sign of
    feeling: «Петя встретил Васю» for «Маша встретила Олю») lend the moves people answered them
    with: a move, never a fact. A line that asks nothing is not guessed back at the person
    («Наверное, Маша не встретила Олю») nor met with «Я не знаю ответа на этот вопрос».
    Off: as before."""
    return thought_language_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_NIGHT", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_guesses_enabled() -> bool:
    """``DEBILGI_THOUGHT_GUESSES=1`` (with ``DEBILGI_THOUGHT_LANGUAGE``): the agent's trust in
    its own guessed wordings counts only what shows: a guess was understood when the person
    answered, took, refused, corrected or asked on about it; not understood on «чё?». A turn
    that went on to something else shows neither and no longer counts as understood.
    Off: as before."""
    return thought_language_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_GUESSES", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_grounds_enabled() -> bool:
    """``DEBILGI_THOUGHT_GROUNDS=1`` (with ``DEBILGI_THOUGHT_RECORD``): the agent keeps its track
    record with each person also by how it came to a thought (a guess, or said as known), and
    a verb it has no record of is said as that way has fared: if its guesses were put right
    more often than they held, a new guess stays careful; if its plain words were, a new plain
    word is said as a guess. Off: as before."""
    return thought_record_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_GROUNDS", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_weight_enabled() -> bool:
    """``DEBILGI_THOUGHT_WEIGHT=1``: a word weighs what the people of the server show it weighs,
    and on whom it lands (``cognition.word_weight``). Its sign is learned at night from how they
    use it (and, while their lines are few, from a book); «ты тупой» lands on the agent, «тупой
    нож» on a knife. Whether such a word was an attack or play is read from what followed it
    (``cognition.banter``): laughter, the history of that very pair, the next line. Off: the sign
    of a word is its place in the lists of ``social.signals`` or its likeness to one of them."""
    return os.environ.get("DEBILGI_THOUGHT_WEIGHT", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_order_enabled() -> bool:
    """``DEBILGI_THOUGHT_ORDER=1`` (with ``DEBILGI_THOUGHT_LANGUAGE``): a statement worded with
    its subject behind the verb («Пьёт Маша кофе.») never beats the same plan in the neutral
    order («Маша пьёт кофе.»), whoever the subject is. Before, only я/ты/мы/вы counted, so a
    named subject moved behind the verb could win only because it looked less like a repeat.
    Off: as before."""
    return thought_language_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_ORDER", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_ears_enabled() -> bool:
    """``DEBILGI_THOUGHT_EARS=1`` (with ``DEBILGI_THOUGHT_LANGUAGE``): where a line can be read
    two ways and the words alone do not settle it («Что пугает дочь?»: who frightens whom), the
    agent reads it the way the people of this server use that verb: whether they put living
    things or things in its doer's place and in its object's place. With no such use heard, the
    words decide as before. Off: as before."""
    return thought_language_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_EARS", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_either_enabled() -> bool:
    """``DEBILGI_THOUGHT_EITHER=1`` (with ``DEBILGI_THOUGHT_ANSWER``): a question that offers two
    things («Маша пьёт кофе или чай?») is answered on what the asker told here, like a question
    of one: with the thing the records hold («Маша пьёт кофе.»), or both when both hold. When
    the records hold neither, the agent does not know, as before. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_EITHER", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_amend_enabled() -> bool:
    """``DEBILGI_THOUGHT_AMEND=1`` (with ``DEBILGI_THOUGHT_CONTENT``): when the person puts the
    agent's own last statement right with a statement of the same doing («нет, я живу в
    Томске» after «Ты живёшь в Омске»), the agent takes the correction and says it back as now
    held («Ты живёшь в Томске.»), not a reaction learned for other lines. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_AMEND", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_fillers_enabled() -> bool:
    """``DEBILGI_THOUGHT_FILLERS=1``: the agent opens its composed lines with the talk words the
    people of the server open theirs with («ну», «типо», «короче», «кстати»), as often and in the
    same kind of line as they do (``language/fillers.py``). Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_FILLERS", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_topics_enabled() -> bool:
    """``DEBILGI_THOUGHT_TOPICS=1``: where a learned reaction has a place the prompt could fill
    with any of several things it named («кошка и собака»), the agent has one take about each
    of them, instead of none, and chooses among them as among any ways. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_TOPICS", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_habits_enabled() -> bool:
    """``DEBILGI_THOUGHT_HABITS=1``: what a person told of themselves on several days at the same
    time of day is their habit there, an expectation; another doing told then, with the habit
    not told that day, goes against it, and the agent is surprised and asks about the habit.
    Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_HABITS", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_intent_enabled() -> bool:
    """``DEBILGI_THOUGHT_INTENT=1``: what the person does with a line decides the reply. A line
    that tells («Я живу в Омске») informs: the agent did not know it before, and that is no
    reply to it, so no «не знаю, живёшь ли ты в Омске»; asking, checking, correcting and
    supposing keep their replies. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_INTENT", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_speech_enabled() -> bool:
    """``DEBILGI_THOUGHT_SPEECH=1``: what is thought is said. Not knowing the cause of a thing
    someone told here is said as such («я не знаю, почему…»), as for the person's own story;
    what someone thinks is told as theirs («Вася думает, что Тимур врёт»), both when asked what
    they think and when asked whether it is so. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_SPEECH", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_reading_enabled() -> bool:
    """``DEBILGI_THOUGHT_READING=1``: reading by form and place where the dictionary has no
    answer. An unknown word takes the reading its sentence needs (the subject a verb agrees
    with); a comparative form that stands by a verb with nothing to compare says how the doing
    goes («больше не думает»); a bare instrumental with a verb that takes no object says as
    what («работает пилотом»), not what is done. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_READING", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_whole_line_enabled() -> bool:
    """``DEBILGI_THOUGHT_WHOLE_LINE=1``: the readings of a clause are weighed together: one doer
    that agrees with the doing, one thing done to, whose is whose («Петрова проверила акт»,
    «директор Омеги», «Кто варит суп?»). Off: each word is read by itself, as before."""
    return os.environ.get("DEBILGI_THOUGHT_WHOLE_LINE", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_apply_enabled() -> bool:
    """``DEBILGI_THOUGHT_APPLY``: what was told of a kind, or under a condition, is taken to one
    case («Рыбы дышат жабрами», «Карп это рыба» → «Наверное, карп дышит жабрами»; «если сумма
    больше 1000 рублей, …», «Сумма 5000 рублей»). Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_APPLY", "").strip().lower() in _ON


def thought_being_enabled() -> bool:
    """``DEBILGI_THOUGHT_BEING``: a line that names no doing is read too: where a thing is, who has
    it, when it is, how it is somewhere or to someone («Ключи на полке», «У Сони есть собака», «В
    субботу концерт», «Глебу скучно»). Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_BEING", "").strip().lower() in _ON


def thought_numbers_enabled() -> bool:
    """``DEBILGI_THOUGHT_NUMBERS``: what is asked with «сколько» is reckoned from what was told
    («У Пети было 5 яблок. Он отдал 2.» → «осталось 3»). What a word does to a heap is learnt
    from a lesson of told cases (``DEBILGI_RECKONING_LESSON``). Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_NUMBERS", "").strip().lower() in _ON


def thought_frames_enabled() -> bool:
    """``DEBILGI_THOUGHT_FRAMES=1``: «кто лучше?» is weighed by what was told of each and by what
    matters to the one who asks (``language/frames.py``). Off: it is a quality like any other."""
    return thought_scales_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_FRAMES", "").strip().lower() in _ON


def thought_turn_scope_enabled() -> bool:
    """Opt-in exact preceding statement spans inside one real message."""
    return os.environ.get("DEBILGI_THOUGHT_TURN_SCOPE", "").strip().lower() in _ON


def event_hole_enabled() -> bool:
    """Opt-in reported-event field binding; not implied by thought=all."""
    return os.environ.get("DEBILGI_THOUGHT_EVENT_HOLE", "").strip().lower() in _ON


def temporal_coordinate_enabled() -> bool:
    """Opt-in research wiring of an explicit zone/source event clock; on in thought=all."""
    return os.environ.get("DEBILGI_TEMPORAL_COORDINATE", "").strip().lower() in _ON


def thought_time_enabled() -> bool:
    """``DEBILGI_THOUGHT_TIME=1``: units of measure, what follows what in a round (days, months) and
    points of time with the lengths between them (``reckoning/measures.py``, ``rounds.py``,
    ``hours.py``). Off: such questions go the usual way."""
    return thought_numbers_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_TIME", "").strip().lower() in _ON


def thought_shares_enabled() -> bool:
    """``DEBILGI_THOUGHT_SHARES=1``: numbers that are parts of others, equations, and what people
    ask of them («20% от 50», «3x + 7 = 1», «цена выросла на 20%»; ``reckoning/shares.py``). Off:
    only whole numbers are reckoned with."""
    return thought_numbers_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_SHARES", "").strip().lower() in _ON


def thought_scene_enabled() -> bool:
    """``DEBILGI_THOUGHT_SCENE=1``: what is told of where things are is one scene, and what
    follows from it answers («Ключ в сумке. Сумка в шкафу.» → «Ключ в шкафу»;
    ``language/stands.py``). Off: each line answers by itself."""
    return thought_apply_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_SCENE", "").strip().lower() in _ON


def thought_tongues_enabled() -> bool:
    """``DEBILGI_THOUGHT_TONGUES=1``: a line in another language there is a lesson of
    (``books/book.tongues.tsv``) is read into the same thought as a Russian one
    (``language/tongues.py``). Off: only Russian is understood."""
    return thought_loose_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_TONGUES", "").strip().lower() in _ON


def thought_scales_enabled() -> bool:
    """``DEBILGI_THOUGHT_SCALES``: things told to be more or less than one another stand in an
    order, and what follows from it answers too («Аня выше Оли», «Оля выше Кати» → «Аня выше
    Кати»); numbers of one unit are compared («Кто весит больше?»). Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_SCALES", "").strip().lower() in _ON


def thought_wonder_enabled() -> bool:
    """``DEBILGI_THOUGHT_WONDER``: a question about what was just told comes from the thought it
    was understood as: the agent asks for a place people ask about with that doing and the
    person left empty («Я учусь» → «Где ты учишься?»), in place of the questions glued from
    pieces of other people's lines. Needs the book ``book.asks.json``; off or without it nothing
    changes."""
    return os.environ.get("DEBILGI_THOUGHT_WONDER", "").strip().lower() in _ON


def thought_heard_enabled() -> bool:
    """``DEBILGI_THOUGHT_HEARD=1``: what a book of real talk taught about forms is used in reading
    («тож» is «тоже», «походу» is no thing), and a reading its neighbours speak against is not
    kept. Needs the book ``book.forms.json.gz``; off or without it nothing changes."""
    return os.environ.get("DEBILGI_THOUGHT_HEARD", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_taught_enabled() -> bool:
    """``DEBILGI_THOUGHT_TAUGHT=1``: what the developers put into ``data/known/*.txt`` is known
    apart from what people say and believed before it; what people say otherwise is said beside it
    and goes on a list for the developers (``language/taught.py``). Off, or with no such files: as
    before."""
    return thought_answer_enabled() and thought_parts_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_TAUGHT", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_grow_enabled() -> bool:
    """``DEBILGI_THOUGHT_GROW=1``: at night what the people of a server say adds to the books of
    forms and of questions, on that server alone, once three people said it on three days and an
    exam of what was understood before is passed (``language/own_talk.py``). Off: the books stay
    as they were made."""
    return os.environ.get("DEBILGI_THOUGHT_GROW", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_apart_enabled() -> bool:
    """``DEBILGI_THOUGHT_APART=1``: words written with nothing between them («приветкакдела») are
    set apart where the line says something then. Needs a book of forms that counted its words
    (``scripts/offline/forms_book.py``); off or without it nothing changes."""
    return os.environ.get("DEBILGI_THOUGHT_APART", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_steps_enabled() -> bool:
    """``DEBILGI_THOUGHT_STEPS``: a task told in words is reckoned step by step, from the numbers
    as the learnt ties of the line hold them (``reckoning/by_steps.py``), and the board does not
    answer it with a piece of its text. Off: as before."""
    return thought_board_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_STEPS", "").strip().lower() in _ON


def thought_lost_doings_enabled() -> bool:
    """``DEBILGI_THOUGHT_LOST_DOINGS``: a doing that stands in no thought of its line is found
    again by the learnt ties and read with those who hang on it (``language/lost_doings.py``).
    Off: as before."""
    return thought_loose_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_LOST_DOINGS", "").strip().lower() in _ON


def thought_shape_enabled() -> bool:
    """``DEBILGI_THOUGHT_SHAPE``: what a line tells by its shape alone («Имя (1863, Тверь — 1944,
    Париж) — художник, гравёр») is told in thoughts too (``language/by_shape.py``). Off: as
    before."""
    return thought_loose_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_SHAPE", "").strip().lower() in _ON


def thought_from_ties_enabled() -> bool:
    """``DEBILGI_THOUGHT_FROM_TIES``: a line that nobody read gives the thought its ties hold
    (``language/from_ties.py``), marked as less sure. Off: such a line gives none."""
    return thought_loose_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_FROM_TIES", "").strip().lower() in _ON


def thought_network_enabled() -> bool:
    """``DEBILGI_THOUGHT_NETWORK``: those who know little by themselves (what sort a name is, which
    words stand near, what is done with what, who «он» is) speak of each piece too, and are heard
    beside the others (``language/voices.py``). Off: as before."""
    return thought_board_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_NETWORK", "").strip().lower() in _ON


def thought_who_it_is_enabled() -> bool:
    """``DEBILGI_THOUGHT_WHO_IT_IS``: a line that only says «он» is known to be of the one meant
    (``language/who_it_is.py``) when an answer is looked for. Off: as before."""
    return thought_board_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_WHO_IT_IS", "").strip().lower() in _ON


def thought_board_enabled() -> bool:
    """``DEBILGI_THOUGHT_BOARD=1``: everyone who can find an answer in what was told puts it on one
    board, and what they agree on is said as far as such an agreement is to be trusted. Needs the
    book ``book.reader.json.gz``; off or without it the rules alone look for the piece."""
    return os.environ.get("DEBILGI_THOUGHT_BOARD", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_parts_enabled() -> bool:
    """``DEBILGI_THOUGHT_PARTS=1``: a line with a piece the reader has no place for is read
    without it, and the piece stays with the thought word for word («договор № 42-П», «в течение
    15 дней»). Off: such a line is not read at all."""
    return os.environ.get("DEBILGI_THOUGHT_PARTS", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_revision_enabled() -> bool:
    """``DEBILGI_THOUGHT_REVISION=1``: what was said later stands. Where people of this server
    keep one thing (``places_held_one``: where one lives), a new thing told there takes the old
    one's place even without «нет» («живу в Омске», later «теперь живу в Алматы»); records of
    others are taken in the order they were told; and a later word of a holder on what they
    think stands over the earlier one. Off: as before."""
    return os.environ.get("DEBILGI_THOUGHT_REVISION", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_conditions_enabled() -> bool:
    """``DEBILGI_THOUGHT_CONDITIONS=1`` (with ``DEBILGI_THOUGHT_BELIEFS``): what is said under a
    condition («если идёт дождь, Петя сидит дома») is kept with it and is no fact without it;
    it answers a question only together with the condition, and only when no fact does. A
    holding thought whose content was not understood («довожу до сведения, что …») is not kept
    either. Off: the condition is dropped and the rest taken as told, as before."""
    return thought_beliefs_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_CONDITIONS", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_beliefs_enabled() -> bool:
    """``DEBILGI_THOUGHT_BELIEFS=1``: a thought someone holds or tells («Вася думает, что Тимур
    врёт») is read as an object of its own in the web: the holding thought takes it as its
    content by a node, the content stays the holder's, never a fact of the agent's, and may in
    turn hold a thought. Off: each clause is a flat thought of its own, as before."""
    return os.environ.get("DEBILGI_THOUGHT_BELIEFS", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_table_enabled() -> bool:
    """``DEBILGI_THOUGHT_TABLE=1``: the games it can play are played in talk: called to by name,
    moved by words, and asked «почему?» of. Off: they are played only by the scripts."""
    return os.environ.get("DEBILGI_THOUGHT_TABLE", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_senses_enabled() -> bool:
    """``DEBILGI_THOUGHT_SENSES=1``: a word whose uses fall apart into ways that share nothing,
    each with places of its own («ключ» beside «замок» and «открыть», «ключ» beside «вода» and
    «бить»), has an image for each sense in the agent's web of likeness, found the way languages
    and their dialects are. Off: one image for each word, as before."""
    return os.environ.get("DEBILGI_THOUGHT_SENSES", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_events_enabled() -> bool:
    """``DEBILGI_THOUGHT_EVENTS=1``: in the agent's web of meaning each told event also links
    its participants with one another by their roles in it («Петя пьёт кофе»: Петя is the doer
    of what was done to кофе), not only each of them with the doing; the link names roles,
    never words, so it is the same in any language. Off: the web as before."""
    return os.environ.get("DEBILGI_THOUGHT_EVENTS", "").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_same_line_enabled() -> bool:
    """``DEBILGI_THOUGHT_SAME_LINE=1``: a short line the agent knows no use for («пока», «прив»)
    is answered the way people of this server answered that very line, once two of them were
    seen to answer it alike. Off: no reaction to such a line, as before."""
    return os.environ.get("DEBILGI_THOUGHT_SAME_LINE", "").strip().lower() in {"1", "true", "yes", "on"}


def thought_holding_enabled() -> bool:
    """``DEBILGI_THOUGHT_HOLDING=1``: what a person says of themselves in the present («я из
    Казани», «живу в Москве», «я дома») holds as long as people of this server show that place
    holds: until they are seen to change it, it holds until the person says otherwise; once
    people change it, it holds for as long as their changes took. The same goes for what is told
    of others and of things («Химия изучает вещества»); of one person by name, with no such
    change seen, after an hour it is only a guess («Наверное, Петя спит»). Off: one hour, as
    before.
    Read per call."""
    return os.environ.get("DEBILGI_THOUGHT_HOLDING", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def thought_wide_enabled() -> bool:
    """``DEBILGI_THOUGHT_WIDE=1`` (with ``DEBILGI_THOUGHT_LANGUAGE``): the reader takes more of
    what people actually write as thoughts: a zero copula before a place («я из России», «у
    меня большая семья»), and the other constructions its docstrings name. Off: the reader
    reads exactly as before. Read per call."""
    return thought_language_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_WIDE", "0").strip().lower() in {"1", "true", "yes", "on"}


def thought_image_enabled() -> bool:
    """``DEBILGI_THOUGHT_IMAGE=1`` (with ``DEBILGI_THOUGHT_LANGUAGE``): a word is met through
    what stands around it. Its image is the places it takes in what people said (whose object,
    beside what, with which attribute); words with a like image, and what people said those words
    are, tell what the new one may be, said only as a guess. Off by default. Read per call."""
    return thought_language_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_IMAGE", "0").strip().lower() in {"1", "true", "yes", "on"}


def thought_rules_enabled() -> bool:
    """``DEBILGI_THOUGHT_RULES=1`` (with ``DEBILGI_THOUGHT_INFERENCE``): rules learned from what
    people said take part in answering on records. A rule is the shape of a few records with
    their names taken out («@1 — брат @2», «@2 — дочь @3» → «@1 — сын @3»), learned when someone
    says a thing the records held only in parts; one person is one vote, and until people
    confirm it a rule only guesses. No rule is written by hand. Off by default. Read per call."""
    return thought_inference_enabled() and os.environ.get(
        "DEBILGI_THOUGHT_RULES", "0").strip().lower() in {"1", "true", "yes", "on"}


def thinking_generalize_enabled() -> bool:
    """``DEBILGI_THINKING_GENERALIZE=1`` (with ``DEBILGI_THINKING``): the second inner move,
    a rule learned on another turn kind answering this one at lower confidence. Off by
    default: in the 40-dialogue check it found three replies, one of them fitting."""
    return os.environ.get("DEBILGI_THINKING_GENERALIZE", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def attention_enabled() -> bool:
    """``DEBILGI_ATTENTION=1`` (stage Н7): an elliptic «какой?» is bound to a noun of the last
    turns by soft attention (agreement of the interrogative, recency, similarity of the word
    vectors), and a repair names that noun instead of asking «о чём?». Off by default. Read per
    call."""
    return os.environ.get("DEBILGI_ATTENTION", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def habituation_enabled() -> bool:
    """``DEBILGI_HABITUATION=1`` (stage Н4): the agent tires of a clause skeleton it has used in
    this channel lately, by the same decay and genome constants as boredom (4.33), so among
    wordings of equal standing it prefers a construction it has not just used; off by default. It
    never changes which meaning is chosen and never ranks a wording above one of a better answer
    status. Read per call."""
    return os.environ.get("DEBILGI_HABITUATION", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def expected_utility_enabled() -> bool:
    """``DEBILGI_EXPECTED_UTILITY=1`` (stage Н3): what a move costs with a person is the expected
    worth of that person's predicted reactions, each reaction worth what the agent's explicit
    rewards after it have shown; off by default. With no such experience every reaction keeps the
    worth the reception cost gives it (unwelcome -1, else 0), so the choice is unchanged until
    experience moves it. Read per call."""
    return os.environ.get("DEBILGI_EXPECTED_UTILITY", "0").strip().lower() in {
        "1", "true", "yes", "on"}


def alternatives_enabled() -> bool:
    """``DEBILGI_ALTERNATIVES=1`` (stage Н2, first step): record which kinds of move the agent
    had to choose from on each turn and which kinds it never got; off by default. Diagnostic only:
    it changes no proposal and no choice.
    """
    return os.environ.get("DEBILGI_ALTERNATIVES", "0").strip().lower() in {
        "1", "true", "yes", "on"}


# --- one switch for the mind -------------------------------------------------------------------

# every flag of thought; a new one is added here, or ``DEBILGI_THOUGHT=all`` would leave it off
THOUGHT_FLAGS = (
    "AMEND", "ANSWER", "APART", "APPLY", "ASKING", "BEING", "BELIEFS", "CONCEPTS",
    "CONDITIONS", "CONTENT", "DISPUTE", "EAR", "EARS", "EITHER", "EVENTS", "FILLERS",
    "FRAGMENTS", "FRAMES", "GROUNDS", "GROW", "GUESSES", "HABITS", "HEARD", "HOLDING", "IMAGE",
    "INFERENCE", "INTENT", "ISLANDS", "KNOWLEDGE", "LANGUAGE", "LOOSE", "NIGHT", "NUMBERS",
    "ORDER", "OTHERS", "PARTS", "PREFERENCES", "READING", "RECORD", "REVISION", "ROLES",
    "RULES", "SAME_LINE", "SATIATION", "SCALES", "SCENE", "SELF", "SENSES", "SHARES", "SPEECH",
    "SURPRISE", "TABLE", "TAUGHT", "TIME", "TONGUES", "TOPICS", "UNSAID", "WEIGHT", "WHOLE_LINE",
    "WIDE", "WONDER",
)
# still being tried: ``DEBILGI_THOUGHT=all`` leaves these off, each is turned on by its own name
THOUGHT_EXPERIMENTS = (
    "BOARD", "EVENT_HOLE", "FROM_TIES", "LOST_DOINGS", "NETWORK", "SHAPE", "STEPS", "TURN_SCOPE", "WHO_IT_IS",
)
# of these, the ones measured to pay on texts nobody taught: ``DEBILGI_THOUGHT=whole`` is all with them
THOUGHT_MEASURED = ("BOARD", "FROM_TIES", "LOST_DOINGS", "NETWORK", "SHAPE", "STEPS", "WHO_IT_IS")
# a flag → the flags it does nothing without
THOUGHT_NEEDS = {
    "STEPS": ("LANGUAGE", "BOARD"),
    "WHO_IT_IS": ("LANGUAGE", "BOARD"),
    "NETWORK": ("LANGUAGE", "BOARD"),
    "LOST_DOINGS": ("LANGUAGE", "LOOSE"),
    "SHAPE": ("LANGUAGE", "LOOSE"),
    "FROM_TIES": ("LANGUAGE", "LOOSE"),
    "ANSWER": ("LANGUAGE", "INFERENCE"),
    "APART": ("LANGUAGE", "PARTS", "HEARD"),
    "APPLY": ("LANGUAGE", "INFERENCE"),
    "ASKING": ("LANGUAGE", "INFERENCE", "ANSWER"),
    "BEING": ("LANGUAGE", "PARTS"),
    "CONDITIONS": ("LANGUAGE", "BELIEFS"),
    "DISPUTE": ("LANGUAGE", "FRAGMENTS"),
    "EAR": ("LANGUAGE",),
    "EARS": ("LANGUAGE",),
    "FRAGMENTS": ("LANGUAGE",),
    "FRAMES": ("LANGUAGE", "PARTS", "BEING", "INFERENCE", "SCALES", "NUMBERS"),
    "LOOSE": ("LANGUAGE", "PARTS", "RULES", "INFERENCE"),
    "GROUNDS": ("RECORD",),
    "GROW": ("LANGUAGE", "PARTS", "HEARD"),
    "GUESSES": ("LANGUAGE",),
    "HEARD": ("LANGUAGE", "PARTS"),
    "IMAGE": ("LANGUAGE",),
    "INFERENCE": ("LANGUAGE",),
    "NIGHT": ("LANGUAGE",),
    "NUMBERS": ("LANGUAGE", "PARTS", "BEING", "INFERENCE"),
    "ORDER": ("LANGUAGE",),
    "OTHERS": ("LANGUAGE", "PARTS", "APPLY", "INFERENCE"),
    "PARTS": ("LANGUAGE",),
    "RULES": ("LANGUAGE", "INFERENCE"),
    "SCALES": ("LANGUAGE", "PARTS", "INFERENCE"),
    "SCENE": ("LANGUAGE", "PARTS", "BEING", "INFERENCE", "APPLY", "NUMBERS"),
    "SHARES": ("LANGUAGE", "PARTS", "BEING", "INFERENCE", "NUMBERS"),
    "TAUGHT": ("LANGUAGE", "INFERENCE", "PARTS", "ANSWER"),
    "TIME": ("LANGUAGE", "PARTS", "BEING", "INFERENCE", "NUMBERS"),
    "TONGUES": ("LANGUAGE", "PARTS", "RULES", "INFERENCE", "LOOSE"),
    "WHOLE_LINE": ("LANGUAGE",),
    "WIDE": ("LANGUAGE",),
    "WONDER": ("LANGUAGE",),
}
_ON = frozenset({"1", "true", "yes", "on"})


def apply_thought_profile() -> None:
    """``DEBILGI_THOUGHT=all`` turns every flag of thought on; one set by hand stays as it was
    set, so a single part can still be turned off beside it (``DEBILGI_THOUGHT_WEIGHT=0``).
    ``whole`` turns on the measured experiments too."""
    asked = os.environ.get("DEBILGI_THOUGHT", "").strip().lower()
    if asked not in {"all", "whole"}:
        return
    more = THOUGHT_MEASURED if asked == "whole" else ()
    for name in ("DEBILGI_THINKING", "DEBILGI_THINKING_GENERALIZE", "DEBILGI_TEMPORAL_COORDINATE",
                 *(f"DEBILGI_THOUGHT_{flag}" for flag in (*THOUGHT_FLAGS, *more))):
        os.environ.setdefault(name, "1")


def idle_thought_flags() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The flags that are on and do nothing, each with those it lacks."""
    def on(flag: str) -> bool:
        return os.environ.get(f"DEBILGI_THOUGHT_{flag}", "").strip().lower() in _ON

    return tuple((f"DEBILGI_THOUGHT_{flag}", lacks) for flag, needs in THOUGHT_NEEDS.items()
                 if on(flag) and (lacks := tuple(
                     f"DEBILGI_THOUGHT_{need}" for need in needs if not on(need))))


def _path_from_env(name: str, default: str, root: Path) -> Path:
    value = Path(os.getenv(name, default)).expanduser()
    return value if value.is_absolute() else root / value


def _bool_from_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} must be true or false, got {value!r}")


def _positive_int_from_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        value = int(raw) if raw is not None else default
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc
    if value <= 0:
        raise ConfigurationError(f"{name} must be positive")
    return value


def _unit_float_from_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    try:
        value = float(raw) if raw is not None else default
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number") from exc
    if not 0.0 <= value <= 1.0:
        raise ConfigurationError(f"{name} must be between 0 and 1")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    discord_token: str | None
    database_path: Path
    migrations_path: Path
    log_level: str = "INFO"
    slovnet_enabled: bool = False
    ruwordnet_enabled: bool = False
    ruwordnet_path: Path = field(default_factory=lambda: (
        _project_root() / "data/models/ruwordnet/ruwordnet-2021.db"
    ))
    slovnet_model_dir: Path = field(default_factory=lambda: _project_root() / "data/models/slovnet")
    sync_commands: bool = False
    dev_guild_id: int | None = None
    test_replies_enabled: bool = False
    productive_only_replies: bool = False
    response_deliberation_enabled: bool = True
    initiative_enabled: bool = False
    wikipedia_enabled: bool = False
    # (what is not known here is looked for in articles, by the words of the question alone)
    encyclopedia_enabled: bool = False
    wikipedia_language: str = "ru"
    wikipedia_timeout_seconds: int = 5
    wikipedia_reply_wait_milliseconds: int = 1800
    wikipedia_user_agent: str = "DEBiLGI/0.4 (mailto:local-operator@example.invalid)"
    russian_reference_enabled: bool = False
    russian_reference_timeout_seconds: int = 5
    russian_reference_workers: int = 4
    russian_reference_user_agent: str = "DEBiLGI/0.6 (mailto:local-operator@example.invalid)"
    language_max_output_tokens: int = 72
    language_max_output_chars: int = 1200
    language_context_chars: int = 600
    discourse_context_turns: int = 80
    discourse_max_turns: int = 20_000
    conversation_idle_timeout_minutes: int = 45
    conversation_max_idle_timeout_minutes: int = 60
    neologism_min_response_interval: int = 75
    neologism_max_per_message: int = 1
    neologism_expiration_days: int = 30
    curiosity_question_cooldown_minutes: int = 30
    curiosity_max_consecutive_questions: int = 1
    curiosity_threshold: float = 0.68
    unknown_word_threshold: float = 0.45
    semantic_consultant_enabled: bool = False
    semantic_consultant_model: str = "@cf/meta/llama-3.1-8b-instruct-fast"
    semantic_consultant_account_id: str | None = None
    semantic_consultant_api_token: str | None = field(default=None, repr=False)
    semantic_consultant_instruction_path: Path = Path(
        "integrations/semantic-consultant-instruction.txt"
    )
    semantic_consultant_timeout_seconds: int = 45
    semantic_consultant_trigger_threshold: float = 0.72
    semantic_consultant_minimum_confidence: float = 0.58
    arbitration_minimum_score: float = 0.45
    arbitration_learning_enabled: bool = False
    arbitration_learning_rate: float = 0.03
    arbitration_minimum_feedback_observations: int = 20
    arbitration_maximum_weight_delta: float = 0.05
    open_question_ttl_messages: int = 2
    context_gate_window_turns: int = 5
    context_gate_minimum_matches: int = 1
    context_gate_initiative_idle_seconds: int = 300
    background_enabled: bool = False
    background_interval_seconds: int = 600
    background_words_per_cycle: int = 5
    background_study_workers: int = 4
    background_max_study_attempts: int = 4
    background_graph_decay_daily_rate: float = 0.015
    background_self_check_cycles: int = 6
    background_initiative_enabled: bool = False
    background_initiative_probability: float = 0.25
    background_initiative_cooldown_minutes: int = 60
    memory_retention_minutes: int = 60
    memory_charge_half_life_minutes: int = 15
    memory_max_total_events: int = 5000
    memory_max_channel_events: int = 100
    memory_max_user_events: int = 50
    memory_max_reply_chains: int = 100
    memory_max_chain_events: int = 50
    memory_max_context_events: int = 24
    memory_relevance_half_life_minutes: int = 20
    memory_min_context_relevance: float = 0.10
    memory_consolidation_min_importance: float = 0.34
    memory_consolidation_batch_size: int = 12
    memory_long_term_capsule_limit: int = 5_000
    memory_long_term_recall_limit: int = 6
    expectation_horizon_seconds: int = 120
    expectation_poll_seconds: int = 5
    cognitive_episode_gap_seconds: int = 600
    cognitive_maintenance_seconds: int = 60
    cognitive_consolidation_batch_size: int = 100
    continuous_cognition_enabled: bool = True
    continuous_cognition_active_seconds: int = 2
    continuous_cognition_idle_seconds: int = 15
    continuous_cognition_work_per_pulse: int = 8
    raw_text_retention_days: int = 30

    def __post_init__(self) -> None:
        if self.conversation_idle_timeout_minutes > self.conversation_max_idle_timeout_minutes:
            raise ConfigurationError("conversation idle timeout cannot exceed maximum")

    @classmethod
    def from_env(cls) -> Settings:
        root = _project_root()
        # Explicit process/CI variables remain authoritative. ``.env`` is a
        # backwards-compatible defaults source; the ignored machine-local
        # file overrides only values that came from that shared file.
        external_environment = frozenset(os.environ)
        load_dotenv(root / ".env")
        for name, value in dotenv_values(root / ".env.local").items():
            if name not in external_environment and value is not None:
                os.environ[name] = value
        apply_thought_profile()

        raw_guild_id = os.getenv("DEBILGI_DEV_GUILD_ID")
        try:
            dev_guild_id = int(raw_guild_id) if raw_guild_id else None
        except ValueError as exc:
            raise ConfigurationError("DEBILGI_DEV_GUILD_ID must be an integer") from exc

        log_level = os.getenv("DEBILGI_LOG_LEVEL", "INFO").upper()
        if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ConfigurationError(f"Unsupported DEBILGI_LOG_LEVEL: {log_level}")

        wikipedia_language = os.getenv("DEBILGI_WIKIPEDIA_LANGUAGE", "ru").strip().lower()
        if not wikipedia_language or not wikipedia_language.replace("-", "").isalpha():
            raise ConfigurationError("DEBILGI_WIKIPEDIA_LANGUAGE must be a language code")
        consultant_model = os.getenv(
            "DEBILGI_CLOUDFLARE_MODEL",
            "@cf/meta/llama-3.1-8b-instruct-fast",
        ).strip()
        if not consultant_model:
            raise ConfigurationError("DEBILGI_CLOUDFLARE_MODEL cannot be empty")
        consultant_account_id = (
            os.getenv("DEBILGI_CLOUDFLARE_ACCOUNT_ID")
            or os.getenv("CLOUDFLARE_ACCOUNT_ID")
            or ""
        ).strip() or None
        consultant_api_token = (
            os.getenv("DEBILGI_CLOUDFLARE_API_TOKEN")
            or os.getenv("CLOUDFLARE_API_TOKEN")
            or ""
        ).strip() or None
        consultant_instruction_path = _path_from_env(
            "DEBILGI_SEMANTIC_CONSULTANT_INSTRUCTION_PATH",
            "integrations/semantic-consultant-instruction.txt",
            root,
        )
        consultant_enabled = _bool_from_env("DEBILGI_SEMANTIC_CONSULTANT_ENABLED")
        if consultant_enabled:
            if consultant_account_id is None or consultant_api_token is None:
                raise ConfigurationError(
                    "Cloudflare semantic consultant requires Account ID and API token"
                )
            if not consultant_instruction_path.is_file():
                raise ConfigurationError(
                    "DEBILGI_SEMANTIC_CONSULTANT_INSTRUCTION_PATH must be a file"
                )

        return cls(
            ruwordnet_enabled=_bool_from_env("DEBILGI_RUWORDNET_ENABLED"),
            ruwordnet_path=_path_from_env(
                "DEBILGI_RUWORDNET_PATH", "data/models/ruwordnet/ruwordnet-2021.db", root,
            ),
            slovnet_enabled=_bool_from_env("DEBILGI_SLOVNET_ENABLED"),
            slovnet_model_dir=_path_from_env(
                "DEBILGI_SLOVNET_MODEL_DIR", "data/models/slovnet", root,
            ),
            discord_token=os.getenv("DISCORD_TOKEN") or None,
            database_path=_path_from_env("DEBILGI_DATABASE_PATH", "data/debilgi.sqlite3", root),
            migrations_path=_path_from_env("DEBILGI_MIGRATIONS_PATH", "migrations", root),
            log_level=log_level,
            sync_commands=_bool_from_env("DEBILGI_SYNC_COMMANDS"),
            dev_guild_id=dev_guild_id,
            test_replies_enabled=_bool_from_env("DEBILGI_TEST_REPLIES"),
            productive_only_replies=_bool_from_env(
                "DEBILGI_PRODUCTIVE_ONLY_REPLIES"
            ),
            response_deliberation_enabled=_bool_from_env(
                "DEBILGI_RESPONSE_DELIBERATION_ENABLED", default=True
            ),
            initiative_enabled=_bool_from_env("DEBILGI_INITIATIVE"),
            wikipedia_enabled=_bool_from_env("DEBILGI_WIKIPEDIA_ENABLED"),
            encyclopedia_enabled=_bool_from_env("DEBILGI_ENCYCLOPEDIA_ENABLED"),
            wikipedia_language=wikipedia_language,
            wikipedia_timeout_seconds=_positive_int_from_env(
                "DEBILGI_WIKIPEDIA_TIMEOUT_SECONDS", 5
            ),
            wikipedia_reply_wait_milliseconds=_positive_int_from_env(
                "DEBILGI_WIKIPEDIA_REPLY_WAIT_MILLISECONDS", 1800
            ),
            wikipedia_user_agent=os.getenv(
                "DEBILGI_WIKIPEDIA_USER_AGENT",
                "DEBiLGI/0.4 (mailto:local-operator@example.invalid)",
            ).strip(),
            russian_reference_enabled=_bool_from_env("DEBILGI_RUSSIAN_REFERENCE_ENABLED"),
            russian_reference_timeout_seconds=_positive_int_from_env(
                "DEBILGI_RUSSIAN_REFERENCE_TIMEOUT_SECONDS", 5
            ),
            russian_reference_workers=_positive_int_from_env(
                "DEBILGI_RUSSIAN_REFERENCE_WORKERS", 4
            ),
            russian_reference_user_agent=os.getenv(
                "DEBILGI_RUSSIAN_REFERENCE_USER_AGENT",
                "DEBiLGI/0.6 (mailto:local-operator@example.invalid)",
            ).strip(),
            language_max_output_tokens=_positive_int_from_env(
                "DEBILGI_LANGUAGE_MAX_OUTPUT_TOKENS", 72
            ),
            language_max_output_chars=_positive_int_from_env(
                "DEBILGI_LANGUAGE_MAX_OUTPUT_CHARS", 1200
            ),
            language_context_chars=_positive_int_from_env("DEBILGI_LANGUAGE_CONTEXT_CHARS", 600),
            discourse_context_turns=_positive_int_from_env("DEBILGI_DISCOURSE_CONTEXT_TURNS", 80),
            discourse_max_turns=_positive_int_from_env("DEBILGI_DISCOURSE_MAX_TURNS", 20_000),
            conversation_idle_timeout_minutes=_positive_int_from_env(
                "DEBILGI_CONVERSATION_IDLE_TIMEOUT_MINUTES", 45
            ),
            conversation_max_idle_timeout_minutes=_positive_int_from_env(
                "DEBILGI_CONVERSATION_MAX_IDLE_TIMEOUT_MINUTES", 60
            ),
            neologism_min_response_interval=_positive_int_from_env(
                "DEBILGI_NEOLOGISM_MIN_RESPONSE_INTERVAL", 75
            ),
            neologism_max_per_message=_positive_int_from_env(
                "DEBILGI_NEOLOGISM_MAX_PER_MESSAGE", 1
            ),
            neologism_expiration_days=_positive_int_from_env(
                "DEBILGI_NEOLOGISM_EXPIRATION_DAYS", 30
            ),
            curiosity_question_cooldown_minutes=_positive_int_from_env(
                "DEBILGI_CURIOSITY_QUESTION_COOLDOWN_MINUTES", 30
            ),
            curiosity_max_consecutive_questions=_positive_int_from_env(
                "DEBILGI_CURIOSITY_MAX_CONSECUTIVE_QUESTIONS", 1
            ),
            curiosity_threshold=_unit_float_from_env("DEBILGI_CURIOSITY_THRESHOLD", 0.68),
            unknown_word_threshold=_unit_float_from_env("DEBILGI_UNKNOWN_WORD_THRESHOLD", 0.45),
            semantic_consultant_enabled=consultant_enabled,
            semantic_consultant_model=consultant_model,
            semantic_consultant_account_id=consultant_account_id,
            semantic_consultant_api_token=consultant_api_token,
            semantic_consultant_instruction_path=consultant_instruction_path,
            semantic_consultant_timeout_seconds=_positive_int_from_env(
                "DEBILGI_SEMANTIC_CONSULTANT_TIMEOUT_SECONDS", 45
            ),
            semantic_consultant_trigger_threshold=_unit_float_from_env(
                "DEBILGI_SEMANTIC_CONSULTANT_TRIGGER_THRESHOLD", 0.72
            ),
            semantic_consultant_minimum_confidence=_unit_float_from_env(
                "DEBILGI_SEMANTIC_CONSULTANT_MINIMUM_CONFIDENCE", 0.58
            ),
            arbitration_minimum_score=_unit_float_from_env(
                "DEBILGI_ARBITRATION_MIN_SCORE", 0.45
            ),
            arbitration_learning_enabled=_bool_from_env(
                "DEBILGI_ARBITRATION_LEARNING_ENABLED", True
            ),
            arbitration_learning_rate=_unit_float_from_env(
                "DEBILGI_ARBITRATION_LEARNING_RATE", 0.03
            ),
            arbitration_minimum_feedback_observations=_positive_int_from_env(
                "DEBILGI_ARBITRATION_MIN_FEEDBACK_OBSERVATIONS", 20
            ),
            arbitration_maximum_weight_delta=_unit_float_from_env(
                "DEBILGI_ARBITRATION_MAX_WEIGHT_DELTA", 0.05
            ),
            open_question_ttl_messages=_positive_int_from_env(
                "DEBILGI_OPEN_QUESTION_TTL_MESSAGES", 2
            ),
            context_gate_window_turns=_positive_int_from_env(
                "DEBILGI_CONTEXT_GATE_WINDOW_TURNS", 5
            ),
            context_gate_minimum_matches=_positive_int_from_env(
                "DEBILGI_CONTEXT_GATE_MINIMUM_MATCHES", 1
            ),
            context_gate_initiative_idle_seconds=_positive_int_from_env(
                "DEBILGI_CONTEXT_GATE_INITIATIVE_IDLE_SECONDS", 300
            ),
            background_enabled=_bool_from_env("DEBILGI_BACKGROUND_ENABLED"),
            background_interval_seconds=_positive_int_from_env(
                "DEBILGI_BACKGROUND_INTERVAL_SECONDS", 600
            ),
            background_words_per_cycle=_positive_int_from_env(
                "DEBILGI_BACKGROUND_WORDS_PER_CYCLE", 5
            ),
            background_study_workers=_positive_int_from_env(
                "DEBILGI_BACKGROUND_STUDY_WORKERS", 4
            ),
            background_max_study_attempts=_positive_int_from_env(
                "DEBILGI_BACKGROUND_MAX_STUDY_ATTEMPTS", 4
            ),
            background_graph_decay_daily_rate=_unit_float_from_env(
                "DEBILGI_BACKGROUND_GRAPH_DECAY_DAILY_RATE", 0.015
            ),
            background_self_check_cycles=_positive_int_from_env(
                "DEBILGI_BACKGROUND_SELF_CHECK_CYCLES", 6
            ),
            background_initiative_enabled=_bool_from_env(
                "DEBILGI_BACKGROUND_INITIATIVE_ENABLED"
            ),
            background_initiative_probability=_unit_float_from_env(
                "DEBILGI_BACKGROUND_INITIATIVE_PROBABILITY", 0.25
            ),
            background_initiative_cooldown_minutes=_positive_int_from_env(
                "DEBILGI_BACKGROUND_INITIATIVE_COOLDOWN_MINUTES", 60
            ),
            memory_retention_minutes=_positive_int_from_env("DEBILGI_MEMORY_RETENTION_MINUTES", 60),
            memory_charge_half_life_minutes=_positive_int_from_env(
                "DEBILGI_MEMORY_CHARGE_HALF_LIFE_MINUTES", 15
            ),
            memory_max_total_events=_positive_int_from_env("DEBILGI_MEMORY_MAX_TOTAL_EVENTS", 5000),
            memory_max_channel_events=_positive_int_from_env(
                "DEBILGI_MEMORY_MAX_CHANNEL_EVENTS", 100
            ),
            memory_max_user_events=_positive_int_from_env("DEBILGI_MEMORY_MAX_USER_EVENTS", 50),
            memory_max_reply_chains=_positive_int_from_env("DEBILGI_MEMORY_MAX_REPLY_CHAINS", 100),
            memory_max_chain_events=_positive_int_from_env("DEBILGI_MEMORY_MAX_CHAIN_EVENTS", 50),
            memory_max_context_events=_positive_int_from_env(
                "DEBILGI_MEMORY_MAX_CONTEXT_EVENTS", 24
            ),
            memory_relevance_half_life_minutes=_positive_int_from_env(
                "DEBILGI_MEMORY_RELEVANCE_HALF_LIFE_MINUTES", 20
            ),
            memory_min_context_relevance=_unit_float_from_env(
                "DEBILGI_MEMORY_MIN_CONTEXT_RELEVANCE", 0.10
            ),
            memory_consolidation_min_importance=_unit_float_from_env(
                "DEBILGI_MEMORY_CONSOLIDATION_MIN_IMPORTANCE", 0.34
            ),
            memory_consolidation_batch_size=_positive_int_from_env(
                "DEBILGI_MEMORY_CONSOLIDATION_BATCH_SIZE", 12
            ),
            memory_long_term_capsule_limit=_positive_int_from_env(
                "DEBILGI_MEMORY_LONG_TERM_CAPSULE_LIMIT", 5_000
            ),
            memory_long_term_recall_limit=_positive_int_from_env(
                "DEBILGI_MEMORY_LONG_TERM_RECALL_LIMIT", 6
            ),
            expectation_horizon_seconds=_positive_int_from_env(
                "DEBILGI_EXPECTATION_HORIZON_SECONDS", 120
            ),
            expectation_poll_seconds=_positive_int_from_env("DEBILGI_EXPECTATION_POLL_SECONDS", 5),
            cognitive_episode_gap_seconds=_positive_int_from_env(
                "DEBILGI_COGNITIVE_EPISODE_GAP_SECONDS", 600
            ),
            cognitive_maintenance_seconds=_positive_int_from_env(
                "DEBILGI_COGNITIVE_MAINTENANCE_SECONDS", 60
            ),
            cognitive_consolidation_batch_size=_positive_int_from_env(
                "DEBILGI_COGNITIVE_BATCH_SIZE", 100
            ),
            continuous_cognition_enabled=_bool_from_env(
                "DEBILGI_CONTINUOUS_COGNITION_ENABLED",
                True,
            ),
            continuous_cognition_active_seconds=_positive_int_from_env(
                "DEBILGI_CONTINUOUS_COGNITION_ACTIVE_SECONDS",
                2,
            ),
            continuous_cognition_idle_seconds=_positive_int_from_env(
                "DEBILGI_CONTINUOUS_COGNITION_IDLE_SECONDS",
                15,
            ),
            continuous_cognition_work_per_pulse=_positive_int_from_env(
                "DEBILGI_CONTINUOUS_COGNITION_WORK_PER_PULSE",
                8,
            ),
            raw_text_retention_days=_positive_int_from_env("DEBILGI_RAW_TEXT_RETENTION_DAYS", 30),
        )

    def require_discord_token(self) -> str:
        if not self.discord_token:
            raise ConfigurationError(
                "DISCORD_TOKEN is missing. Run debilgi-init and set it in .env.local."
            )
        return self.discord_token
