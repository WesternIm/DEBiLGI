"""Learn durable, attributed propositions from human events without a teacher."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta, tzinfo

from debilgi.config import thought_content_enabled
from debilgi.events.models import Event, EventType
from debilgi.events.repository import EventRepository
from debilgi.language import reading_budget
from debilgi.language.canonical_claims import (
    RELATIVE_DAYS,
    SCHEMA_VERSION,
    CanonicalClaim,
    ClaimQuery,
    Known,
    Unknown,
    activity_thought,
    answer_thought,
    argument_ref,
    bound_participants,
    fact_thought,
    holds_qualities,
    query_from_event,
    self_query,
    semantic_time,
    source_kind,
    to_the_point,
)
from debilgi.language.content import content_lemmas
from debilgi.language.dialogue_obligations import (
    BoundDialogueReport,
    exchange_from_events,
    thought_from_data,
)
from debilgi.language.generative_planner import proposition_sentences, statement_thought
from debilgi.language.joined import TOLD_TOGETHER
from debilgi.language.morphology import DEFAULT_MORPHOLOGY, person_cell
from debilgi.language.productive_nlg import ConceptLexeme, identity_graph, realize_thought
from debilgi.language.semantic_graph import (
    _EPISTEMIC,
    UNNAMED,
    LearnedRule,
    MeaningProof,
    MeaningRecord,
    contextual,
    extract_meanings,
    hedge_words,
    induce_rules,
    meaning_from_data,
    one_told_of,
    proposition_key,
    read_thoughts,
    unnamed_doer,
)
from debilgi.language.structured_utterance import SemanticTime, analyze_structured_utterance
from debilgi.language.word_relations import WordRelation, observe_word_relations
from debilgi.storage.database import Database


@dataclass(frozen=True)
class MeaningSupport:
    people: int
    days: int
    supports: int
    contradicts: int
    events: int
    explicit: bool = False
    weight: float = 0.0
    incumbent: int = 1
    established_people: int = 0
    opposition_events: int = 0
    # Structural custody counts; different roots are not proof of statistical independence.
    known_root_events: int = 0
    unknown_root_events: int = 0
    conflicting_roots: int = 0

    @property
    def status(self) -> str:
        if self.conflicting_roots or self.supports and self.contradicts:
            return "disputed"
        return "retained" if max(self.supports, self.contradicts) >= 2 else "hypothesis"

    @property
    def hypothesis_confirmed(self) -> bool:
        return not self.conflicting_roots and not self.opposition_events and (
            self.explicit or self.supports >= 2 and self.events >= 3
        )

    @property
    def prevailing_polarity(self) -> int:
        return self.incumbent


# These are ingestion metadata, never inferred from message text or reply IDs.
# Legacy missing provenance is deliberately retained as attributed human reports.
_NON_OBSERVATION = frozenset({
    "relay", "relayed", "derived", "inferred", "simulation", "simulated", "hypothesis",
})
_OBSERVATION = frozenset({"observed", "observation"})


def non_observational_source(source, kind, root=None) -> bool:
    """An explicit non-observation or an unsupported provenance kind cannot vote."""
    return (str(source or "").casefold().split(":", 1)[0] in _NON_OBSERVATION
            or kind is not None and (
                not isinstance(kind, str) or kind not in _OBSERVATION
            )
            or root is not None and (not isinstance(root, str) or not root))


def _human_observation_rows(rows, *, exclude_root=None):
    """Normalize trusted adapter metadata and choose at most one vote per root.

    A root is an opaque, stable identifier assigned by the event adapter. A missing
    root does not establish independence: use the event ID for duplicate detection,
    preserving the historical per-person dialogue heuristic. Ordinary replies and
    parser premises do not identify a common observation root. Explicit relay,
    simulation, derivative or unknown/malformed *kind* is not a witness. Contradictory
    records of the same root are quarantined from votes, not discarded from storage.
    """
    grouped = {}
    known_roots = set()
    by_event = {}
    all_legacy_unique = True
    for entry in rows:
        r = dict(entry)
        payload = r.get("payload_json")
        if payload is not None:
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except (TypeError, ValueError):
                    continue
            if not isinstance(payload, Mapping):
                continue
            # The event adapter owns these fields. Do not read payload["content"].
            r["observation_kind"] = payload.get("observation_kind")
            r["observation_root_id"] = payload.get("observation_root_id")
            if payload.get("author_is_bot"):
                continue
        source = str(r.get("source") or "")
        event_id = r.get("source_event_id")
        kind = r.get("observation_kind")
        explicit_root = r.get("observation_root_id")
        if (r.get("actor_id") is None or r.get("author_is_bot")
                or not isinstance(event_id, str) or not event_id
                or r.get("polarity") not in (1, -1)
                or "corpus" in source or source.startswith("seed:")
                or non_observational_source(source, kind, explicit_root)):
            continue
        if explicit_root is not None or event_id in by_event:
            all_legacy_unique = False
        if event_id == exclude_root:
            continue
        by_event.setdefault(event_id, []).append(r)
    if all_legacy_unique:
        humans = [reports[0] for reports in by_event.values()]
        humans.sort(key=lambda r: (str(r["observed_at"]), r["source_event_id"]))
        return humans, 0, len(humans), 0
    conflicts = 0
    for event_id, reports in by_event.items():
        # Duplicate projections may omit the root on one copy; if the supplied
        # roots or witness identities disagree, do not pick an arbitrary identity.
        if len(reports) == 1:
            supplied_root = reports[0].get("observation_root_id")
        else:
            roots = {r.get("observation_root_id") for r in reports} - {None}
            if len(roots) > 1 or len({r["actor_id"] for r in reports}) > 1:
                conflicts += 1
                continue
            supplied_root = next(iter(roots), None)
        root = supplied_root or event_id
        if event_id == exclude_root or root == exclude_root:
            continue
        if supplied_root is not None:
            known_roots.add(root)
        grouped.setdefault(root, []).extend(reports)
    admitted = []
    count_known = 0
    for root, group in grouped.items():
        count_known += int(root in known_roots)
        if len(group) == 1:
            admitted.append(group[0])
            continue
        if len({r["polarity"] for r in group}) > 1:
            conflicts += 1
            continue
        # Prefer the original event over relayed copies, even if an adapter has
        # not labelled the other messages as relays. Stable tie breakers avoid
        # counting whichever copy happened to arrive first.
        admitted.append(min(group, key=lambda r: (
            r["source_event_id"] != root, str(r["observed_at"]),
            r["source_event_id"], str(r["actor_id"]),
            bool(r.get("explicit_confirmation")),  # an ambiguous duplicate cannot confer assent
        )))
    admitted.sort(key=lambda r: (str(r["observed_at"]), r["source_event_id"]))
    return admitted, count_known, len(grouped) - count_known, conflicts


# JSON extraction returns an array or object as text in SQLite. Keep JSON type
# information when projecting so malformed metadata cannot masquerade as an ID.
_LINEAGE_PAYLOAD = (
    "CASE WHEN json_type(e.payload_json,'$.observation_kind') IS NOT NULL "
    "OR json_type(e.payload_json,'$.observation_root_id') IS NOT NULL "
    "THEN json_object('observation_kind',json_extract(e.payload_json,'$.observation_kind'),"
    "'observation_root_id',json_extract(e.payload_json,'$.observation_root_id')) "
    "END payload_json"
)


def count_meaning_evidence(rows) -> MeaningSupport:
    """One human position per person, at most one vote per known observation root.

    Adapter-supplied provenance prevents copies and non-observations multiplying
    support. Untagged historical reports are still counted by the legacy dialogue
    heuristic; their root independence is unknown, not verified by the vote count.
    """
    return _count_admitted(*_human_observation_rows(rows))


def _count_admitted(humans, known_roots, unknown_roots, conflicts) -> MeaningSupport:
    latest = {}
    incumbent, peak = 1, 0
    votes = Counter()
    for row in humans:
        previous = latest.get(row["actor_id"])
        if previous is not None:
            votes[previous["polarity"]] -= 1
        latest[row["actor_id"]] = row
        votes[row["polarity"]] += 1
        if votes[incumbent] >= 2:
            peak = max(peak, votes[incumbent])
        challenger = -incumbent
        if votes[challenger] >= 2 and votes[challenger] > max(peak, votes[incumbent]):
            incumbent, peak = challenger, votes[challenger]
    positive = {actor for actor, r in latest.items() if r["polarity"] == 1}
    negative = set(latest) - positive
    return MeaningSupport(
        len(latest),
        len({str(r["observed_at"])[:10] for r in humans}),
        len(positive),
        len(negative),
        len(
            {
                r["source_event_id"]
                for r in humans
                if r["actor_id"] in positive and r["polarity"] == 1
            }
        ),
        any(r.get("explicit_confirmation") for r in latest.values() if r["polarity"] == 1),
        sum(min(1.0, max(0.25, latest[actor].get("reliability", 1.0))) for actor in latest),
        incumbent,
        peak,
        len({r["source_event_id"] for r in humans if r["polarity"] == -1}),
        known_roots,
        unknown_roots,
        conflicts,
    )


def _place_in(text: str, thought) -> int:
    """Where in a message a thought of it is told: after the last of its words, in the sentence
    that has most of them."""
    from debilgi.language.unread_parts import sentences_of

    words = {w.surface.casefold() for w in (thought.predicate, *(
        d.argument.head for d in thought.dependencies)) if w.surface}
    best, passed = (0, 0), 0
    for sentence in sentences_of(text) or [text]:
        said = [w.casefold() for w in re.findall(r"[^\W_]+", sentence)]
        met = [i for i, w in enumerate(said) if w in words]
        if met and len(words & set(said)) >= best[0]:  # (told twice, it is told the later time)
            best = (len(words & set(said)), passed + met[-1])
        passed += len(said)
    return best[1]


def _named_by(structure, thought):
    """The thought with whoever the line names bound to the one it names."""
    of = {t.lemma: t.participant.ref for t in structure.tokens
          if t.participant and t.part_of_speech != "pronoun"}
    return replace(thought, dependencies=tuple(
        replace(d, argument=replace(d.argument, head=replace(
            d.argument.head, participant_ref=of[d.argument.head.lemma])))
        if d.argument.head.lemma in of and not d.argument.head.participant_ref else d
        for d in thought.dependencies))


def _in_place_of(answer, told) -> bool:
    """Whether what is told puts one other thing in a place of the answer."""
    def places(thought) -> dict:
        return {d.role: (d.argument.head.lemma, tuple(m.lemma for m in d.argument.modifiers))
                for d in thought.dependencies}

    was, now = places(answer), places(told)
    return (answer.clause_kind == "statement" and answer.negated == told.negated
            and answer.predicate.lemma == told.predicate.lemma and set(was) == set(now)
            and sum(was[role] != now[role] for role in was) == 1)


def _but_for(text: str, question) -> str:
    """The words of a line without the things its question had named."""
    named = {d.argument.head.lemma for d in question.dependencies
             if d.role != question.focus_role}
    return " ".join(w for w in text.split() if not any(
        r.lemma in named for r in DEFAULT_MORPHOLOGY.parse_word(w.strip(".,!"))))


def _after_no(text: str) -> str:
    """«Нет, ключ в кармане.» → «Ключ в кармане.»"""
    found = re.match(r"\s*нет\s*,\s*(\S.*)", text, re.IGNORECASE | re.DOTALL)
    return found[1][:1].upper() + found[1][1:] if found else ""


def _written(event: Event) -> str:
    """The message as written, its capitals kept (names are known by them)."""
    from debilgi.language.entities import render_message_content

    return render_message_content(str(event.payload.get("content") or ""), event.payload).strip()


def _fragments_on() -> bool:
    from debilgi.config import thought_fragments_enabled

    return thought_fragments_enabled()


def _of_speaker(thought) -> bool:
    """A thought whose subject is the one who said it (read from the user's side, «ты»)."""
    return any(d.role == "subject" and d.argument.head.lemma == "ты" and not d.argument.modifiers
               for d in thought.dependencies)


def _takes_back(event: Event) -> bool:
    """(``DEBILGI_THOUGHT_DISPUTE``) The person says of themselves what the agent says of its own
    made-up words: the verb it reports its own play with («пошутить», ``OWN_OPERATION_VERBS``)
    or the same verb in the other aspect («шучу»). Said of nothing else («шучу про работу»
    tells what about), that takes back their line before."""
    from debilgi.config import thought_dispute_enabled
    from debilgi.language.communication import OWN_OPERATION_VERBS
    from debilgi.language.lexical_matching import aspect_pair

    if not thought_dispute_enabled():
        return False
    own = OWN_OPERATION_VERBS["fantasy"]
    if not any(t.lemma == own or aspect_pair(t.lemma, own) for t in event.meaning.tokens
               if t.part_of_speech == "verb"):
        return False  # read the line again only when the verb is in it
    for thought in read_thoughts(_written(event) or event.meaning, perspective="user"):
        lemma = thought.predicate.lemma
        if (thought.clause_kind == "statement" and not thought.negated and _of_speaker(thought)
                and (lemma == own or aspect_pair(lemma, own))
                and not any(d.role in {"direct_object", "action_complement"} or (
                    d.argument.preposition is not None and d.role != "subject")
                    for d in thought.dependencies)):
            return True
    return False


_LINES_BEFORE = 3  # how far back «он» may have been named
_WHOSE_WORDS = frozenset({"его", "её", "ее", "их"})


def _of_named(thought) -> bool:
    """A thought whose subject is a person named by name («Петя»)."""
    from debilgi.language.semantic_graph import called

    return any(d.role == "subject" and called(d.argument.head) for d in thought.dependencies)


def _of_any_day(thought):
    """The thought without the day it was told of («сегодня», «вчера»)."""
    kept = tuple(d for d in thought.dependencies
                 if d.role != "manner" or d.argument.head.lemma not in RELATIVE_DAYS)
    return replace(thought, dependencies=kept) if len(kept) > 1 or kept and any(
        d.role == "predicate_complement" for d in kept) else thought


def _of_unheard_name(thought, structure, written: str) -> bool:
    """A thought whose subject no dictionary holds and the line writes with a capital («Ерлан»)."""
    from debilgi.config import thought_parts_enabled

    who = next((d.argument.head.lemma for d in thought.dependencies if d.role == "subject"), None)
    text = written or structure.text
    return thought_parts_enabled() and any(
        t.lemma == who and not any(
            r.is_known for r in DEFAULT_MORPHOLOGY.parse_word(t.surface))
        and re.search(rf"(?<!\w){re.escape(t.surface.capitalize())}(?!\w)", text)
        for t in structure.tokens)


def _named_inside(text: str) -> bool:
    """A capital past the first word: the one sign of a name that the lower-cased reading of the
    turn loses, and the only reason to read the turn again as written."""
    words = text.split()
    return any(w[:1].isupper() for w in words[1:])


def learned_rules(rows) -> tuple[LearnedRule, ...]:
    """Rules from the votes of people (``DEBILGI_THOUGHT_RULES``).

    A row is one person's words read against the records held then (``induce_rules``): rule,
    names (the names it was seen with), actor_id, observed_at, source_event_id, polarity (1:
    the words agree with it, -1: they say «не»). Votes go as for any meaning, one person one
    vote (``count_meaning_evidence``): a rule people dispute, or that only people deny, is no
    rule. It is confirmed when the meaning gate passes and it held for two different sets of
    names at least; otherwise it only guesses. It is tried on names of the genders it was seen
    with."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["rule"].key, []).append(dict(row))
    rules = []
    for group in groups.values():
        admitted = _human_observation_rows(group)
        support = _count_admitted(*admitted)
        if not support.supports or support.contradicts or support.conflicting_roots:
            continue
        agreeing = [r for r in admitted[0] if r["polarity"] == 1]
        bindings = {tuple(n.lemma for n in r["names"]) for r in agreeing}
        genders: dict[str, set] = {}
        for r in agreeing:
            for index, name in enumerate(r["names"]):
                gender = dict(name.features).get("gender")
                if gender:
                    genders.setdefault(f"@{index + 1}", set()).add(gender)
        rule = group[0]["rule"]
        rules.append(replace(
            rule, confirmed=support.hypothesis_confirmed and len(bindings) >= 2,
            genders=tuple(sorted((k, frozenset(v)) for k, v in genders.items())),
            support=support.events))
    return tuple(sorted(rules, key=lambda r: (-r.support, repr(r.key))))


def _moved_in_held_one(now, then, single) -> bool:
    """(``DEBILGI_THOUGHT_REVISION``) Two words of the same state, both «да», where the later
    puts another thing in a place people here keep one thing in, and the rest is the same: the
    later took the earlier's place («живу в Омске», later «теперь живу в Алматы»)."""
    if now.negated or then.negated or now.predicate.lemma != then.predicate.lemma:
        return False
    tense = now.semantic_time.tense or "present"
    if tense != (then.semantic_time.tense or "present"):
        return False
    a = {d.role: d.argument.head.lemma for d in now.dependencies
         if d.argument.head.part_of_speech != "adverb"}
    b = {d.role: d.argument.head.lemma for d in then.dependencies
         if d.argument.head.part_of_speech != "adverb"}
    if set(a) != set(b):
        return False
    moved = [r for r in a if a[r] != b[r]]
    return bool(moved) and all((now.predicate.lemma, r, tense) in single for r in moved)


def places_held_one(rows) -> frozenset[tuple[str, str, str]]:
    """(``DEBILGI_THOUGHT_DISPUTE``) The places people of a server keep one thing in.

    A place is a verb, a role and a time («жить», location, present). A row is one claim a
    person made about themselves (speaker_id, source_event_id, observed_at, source,
    author_is_bot, thought_json, is_correction, content). Each turn of a person is a vote: for
    one thing, while they keep naming the same thing there or put a new one with «нет»; against,
    from the turn they name two things there joined by «и», or another thing without «нет»
    («люблю собак», later «люблю кошек»). Votes go as for any meaning (``count_meaning_evidence``),
    and a place holds one thing only when that gate confirms it and nobody voted against."""
    turns: dict[tuple, dict] = {}
    for row in rows:
        thought = json.loads(row["thought_json"])
        if thought.get("clause_kind") != "statement" or thought.get("negated"):
            continue
        deps = thought.get("dependencies") or ()
        subject = [d for d in deps if d["role"] == "subject"]
        if not subject or subject[0]["argument"]["head"]["lemma"] != "ты" or (
                subject[0]["argument"]["modifiers"]):
            continue
        tense = dict(map(tuple, thought["predicate"]["features"])).get("tense", "present")
        for dep in deps:
            if dep["role"] == "subject":
                continue
            place = (thought["predicate"]["lemma"], dep["role"], tense)
            turn = turns.setdefault((place, row["speaker_id"], row["source_event_id"]), {
                "row": row, "things": set()})
            turn["things"].add(dep["argument"]["head"]["lemma"])
    people: dict[tuple, list] = {}
    by_place: dict[tuple, list] = {}
    for (place, speaker, _event), turn in turns.items():
        by_place.setdefault(place, []).append({
            **dict(turn["row"]), "actor_id": speaker, "polarity": 1,
        })
    for place, observations in by_place.items():
        for row in _human_observation_rows(observations)[0]:
            speaker = row["actor_id"]
            people.setdefault((place, speaker), []).append(
                turns[place, speaker, row["source_event_id"]])
    votes: dict[tuple, list[dict]] = {}
    for (place, _speaker), said in people.items():
        seen: set = set()
        several = False
        for turn in sorted(said, key=lambda t: (str(t["row"]["observed_at"]),
                                                t["row"]["source_event_id"])):
            row, things = turn["row"], turn["things"]
            if len(things) > 1:
                if not _joined(row["content"] or "", things):
                    continue  # «в домике в лесу»: one place inside another, not two
                several = True
            elif seen and not (things & seen) and not row["is_correction"]:
                several = True
            seen |= things
            votes.setdefault(place, []).append({
                "actor_id": row["speaker_id"], "observed_at": row["observed_at"],
                "source_event_id": row["source_event_id"], "source": row["source"] or "",
                "author_is_bot": row["author_is_bot"],
                "payload_json": dict(row).get("payload_json"),
                "polarity": -1 if several else 1})
    held = set()
    for place, group in votes.items():
        support = count_meaning_evidence(group)
        if support.hypothesis_confirmed and not support.contradicts:
            held.add(place)
    return frozenset(held)


def _joined(text: str, things: set) -> bool:
    """Two of the things stand joined by «и» in the line, as the reader reads it."""
    structure = analyze_structured_utterance(text)
    tokens = structure.tokens
    for clause in structure.clauses:
        for coordination in clause.coordinations:
            if coordination.relation != "additive":
                continue
            lemmas = {tokens[i].lemma for i in coordination.member_indices if i < len(tokens)}
            if len(lemmas & things) >= 2:
                return True
    return False


def _asks_only(text: str) -> bool:
    """Every clause of the text is a question (the reader decides, with or without «?»)."""
    clauses = analyze_structured_utterance(text).clauses
    return bool(clauses) and all(c.clause_kind == "question" for c in clauses)


def _told_of(record) -> tuple:
    """What a fact read from a line tells, but for what only asks («Как известно, кит живёт в
    море» asks nothing: what stands after the comma asks nothing by itself)."""
    if not thought_content_enabled() or not _asks_only(record.text):
        return record.conclusions
    after = record.text.rpartition(",")[2] if "?" not in record.text else ""
    if not after.strip() or _asks_only(after):
        return ()
    words = {t.lemma for t in analyze_structured_utterance(after).tokens}
    return tuple(t for t in record.conclusions if t.predicate.lemma in words)


def _concluded(records) -> list:
    """What facts read the older way tell. A question without «?» («че делаешь») was once stored
    as a fact; it must not come back as a report about the one asked (stage 4.32)."""
    return [t for r in records for t in _told_of(r)]


def meaning_key(thought, canonical=None) -> str:
    return json.dumps(
        proposition_key(thought, signed=False, canonical=canonical),
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _whose(thought) -> str | None:
    """The one a thought is told of."""
    return next((d.argument.head.lemma for d in thought.dependencies if d.role == "subject"), None)


def world_thought(thought) -> bool:
    """Any personal participant or possessive keeps the entire report private."""
    from debilgi.language.being import bare

    subject = next((d.argument for d in thought.dependencies if d.role == "subject"), None)
    return bool(
        subject
        and not bare(thought)  # («Времени нет», «Семья есть»: theirs, not everyone's)
        and not subject.head.participant_ref
        and not any(
            word.participant_ref
            or word.lemma in {"я", "мы", "ты", "вы", "мой", "наш", "твой", "ваш"}
            for dep in thought.dependencies
            for word in (dep.argument.head, *dep.argument.modifiers, *dep.argument.postmodifiers)
        )
    )


_ASKED_SHORT = 15


def fragment_answer(events: tuple[Event, ...], current: Event) -> tuple[str, object] | None:
    """(``DEBILGI_THOUGHT_FRAGMENTS``) A bare answer to the question just put to the speaker.

    The question is the turn the answer replies to, or else the last turn of the channel in the
    last five minutes, by someone other than the speaker. Only an answer the reader takes as
    the question's thought (a «да»/«нет», a noun phrase in the asked case) counts. When a person
    asked, the asker's own side («я», «мой») is not bound: it would name the agent. The thought
    keeps the question and the answer as its evidence. ``None`` otherwise."""
    from debilgi.config import thought_fragments_enabled

    text = current.payload.get("content")
    if (not thought_fragments_enabled() or current.channel_id is None
            or current.payload.get("author_is_bot") or not isinstance(text, str)):
        return None
    recent = sorted(
        (e for e in events if e.event_id != current.event_id
         and e.guild_id == current.guild_id and e.channel_id == current.channel_id
         and 0 <= (current.utc_timestamp - e.utc_timestamp).total_seconds() <= 300
         and isinstance(e.payload.get("content"), str)),
        key=lambda e: e.utc_timestamp)
    if not recent:
        return None
    def said(event: Event) -> str:
        words = str(event.payload.get("content", ""))
        bot_id = current.payload.get("bot_user_id")
        if isinstance(bot_id, int):
            words = words.replace(f"<@{bot_id}>", " ").replace(f"<@!{bot_id}>", " ")
        return words.strip()

    def asks(event: Event) -> tuple:
        words = said(event)
        if "?" not in words and len(words.split()) > _ASKED_SHORT:
            return ()  # (a long line with no mark tells; it takes long to read once more)
        heard = read_thoughts(words, perspective="agent")
        return heard if heard and heard[-1].clause_kind == "question" else ()

    reply_to = current.payload.get("reply_to_message_id")
    question = next((e for e in recent if str(e.payload.get("message_id")) == str(reply_to)),
                    None) if reply_to is not None else None
    heard = asks(question) if question is not None else ()
    if not heard:
        # the last question put by someone else; the agent's own remarks after it («Я не знаю,
        # где я живу») do not take the person's turn away
        question = None
        for event in reversed(recent):
            heard = asks(event)
            if heard or not event.payload.get("author_is_bot"):
                question = event
                break
    if question is None or not heard or question.actor_id == current.actor_id:
        return None
    if question.target_id is not None and question.target_id != current.actor_id:
        return None
    text = said(current)
    answers = [t for t in read_thoughts(text, perspective="user", heard=heard)
               if any(e in {"ellipsis:answer", "ellipsis:polar"} for e in t.evidence)]
    if len(answers) != 1:
        return None
    thought = answers[0]
    if not question.payload.get("author_is_bot") and any(
            lexeme.lemma in {"я", "мы", "мой", "наш"} for d in thought.dependencies
            for lexeme in (d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)):
        return None
    return question.event_id, replace(thought, clause_kind="statement",
                                      evidence=(question.event_id, current.event_id))


_LOOKING_BACK = 0.3  # so many seconds of a turn may go to messages not read yet
_LONG_AGO = 16384  # so many earlier turns are looked through by their letters
_LONG_AGO_READ = 32  # and so many of them are read


class PropositionMemory:
    def __init__(self, database: Database, *, timezone: tzinfo | None = None) -> None:
        self._database = database
        self._timezone = timezone
        if getattr(database, "_meaning_memory", None) is None:
            database._meaning_memory = self

    @classmethod
    def for_meaning(cls, database):
        existing = getattr(database, "_meaning_memory", None)
        return existing if existing is not None else cls(database)

    async def rebuild_synonym_claims(self, guild_id, terms):
        """Reproject shared assertions from their retained sources, also after revocation.

        Merging must never make a revoked synonym keep somebody else's vote.
        Private records keep their bindings; they do not supply public votes.
        """
        rows = await self._database.fetchall(
            "SELECT * FROM meaning_claims WHERE guild_id=? AND source_kind='other_report'",
            (guild_id,),
        )
        affected = []
        for row in rows:
            thought = thought_from_data(json.loads(row["thought_json"]))
            words = {
                thought.predicate.lemma,
                *(
                    w.lemma
                    for d in thought.dependencies
                    for w in (d.argument.head, *d.argument.modifiers, *d.argument.postmodifiers)
                ),
            }
            if world_thought(thought) and words & terms:
                affected.append(row["claim_id"])
        sources = {}
        for claim_id in affected:
            rows = await self._database.fetchall(
                "SELECT DISTINCT e.* FROM events e JOIN meaning_evidence x "
                "ON x.source_event_id=e.event_id JOIN meaning_claims c ON c.claim_id=x.claim_id "
                "WHERE c.claim_id=? AND e.guild_id=? "
                "AND (x.actor_id IS NOT NULL OR x.source_event_id=c.source_event_id)",
                (claim_id, guild_id),
            )
            sources.update((r["event_id"], r) for r in rows)
        if not affected:
            return
        async with self._database.transaction() as connection:
            for claim_id in affected:
                await connection.execute(
                    "DELETE FROM meaning_supersedes WHERE claim_id=? OR previous_claim_id=?",
                    (claim_id, claim_id),
                )
                await connection.execute(
                    "DELETE FROM meaning_arguments WHERE claim_id=?", (claim_id,)
                )
                await connection.execute(
                    "DELETE FROM meaning_evidence WHERE claim_id=?", (claim_id,)
                )
                await connection.execute("DELETE FROM meaning_claims WHERE claim_id=?", (claim_id,))
            await connection.executemany(
                "DELETE FROM meaning_claim_projections WHERE source_event_id=?",
                ((source,) for source in sources),
            )
        for row in sorted(sources.values(), key=lambda r: (r["occurred_at"], r["event_id"])):
            event = EventRepository._from_row(row)
            if not event.payload.get("content"):
                retained = await self._database.fetchall(
                    "SELECT text FROM language_proposition_reports WHERE source_event_id=? "
                    "UNION ALL SELECT json_extract(record_json,'$.text') "
                    "FROM language_meaning_records WHERE source_event_id=?",
                    (event.event_id, event.event_id),
                )
                event = replace(
                    event,
                    payload={
                        **event.payload,
                        "content": " ".join(dict.fromkeys(r[0] for r in retained if r[0])),
                    },
                )
            await self._project_claims(event)

    async def reindex_evidence(self, guild_id=None) -> None:
        """Upgrade historical provenance lazily; synonym changes rekey the same rows."""
        from debilgi.language.lexicon import LexiconService

        where = ("WHERE c.guild_id=?" if guild_id is not None else
                 "WHERE x.meaning_key IS NULL OR NOT EXISTS "
                 "(SELECT 1 FROM meaning_evidence_revision r WHERE r.guild_id=c.guild_id)")
        rows = await self._database.fetchall(
            "SELECT DISTINCT c.* FROM meaning_claims c "
            "JOIN meaning_evidence x ON x.claim_id=c.claim_id " + where,
            (guild_id,) if guild_id is not None else (),
        )
        maps = {}
        for row in rows:
            if row["guild_id"] not in maps:
                maps[row["guild_id"]] = await LexiconService.for_meaning(
                    self._database
                ).canonical_lemmas(row["guild_id"])
        updates = []
        for row in rows:
            thought = thought_from_data(json.loads(row["thought_json"]))
            updates.append(
                (
                    meaning_key(thought, maps[row["guild_id"]]),
                    row["guild_id"],
                    -1 if thought.negated else 1,
                    row["claim_id"],
                )
            )
        if rows:
            async with self._database.transaction() as connection:
                await connection.executemany(
                    "UPDATE meaning_claims SET scope=?,time_start=?,time_end=? WHERE claim_id=?",
                    [("world" if world_thought(t) else "private", t.semantic_time.start,
                      t.semantic_time.end, r["claim_id"])
                     for r in rows for t in [thought_from_data(json.loads(r["thought_json"]))]])
        if updates:
            async with self._database.transaction() as connection:
                await connection.executemany(
                    "UPDATE meaning_evidence SET meaning_key=?,guild_id=?,polarity=?,"
                    "actor_id=CASE WHEN (SELECT source_kind FROM meaning_claims c "
                    "WHERE c.claim_id=meaning_evidence.claim_id)='agent_observed' THEN NULL "
                    "WHEN source_event_id=(SELECT source_event_id "
                    "FROM meaning_claims c "
                    "WHERE c.claim_id=meaning_evidence.claim_id) "
                    "OR source_key LIKE 'confirmed_hypothesis:%' "
                    "THEN (SELECT actor_id FROM events e WHERE e.event_id=source_event_id) "
                    "ELSE actor_id END,"
                    "observed_at=(SELECT occurred_at FROM events e "
                    "WHERE e.event_id=source_event_id) "
                    "WHERE claim_id=?",
                    updates,
                )

        if rows:
            # Upgrades and learned synonyms coalesce already retained world claims.
            async with self._database.transaction() as connection:
                grouped = {}
                for row in rows:
                    claim = row
                    if not claim or claim["source_kind"] != "other_report":
                        continue
                    thought = thought_from_data(json.loads(claim["thought_json"]))
                    if not world_thought(thought):
                        continue
                    identity = (
                        row["guild_id"],
                        meaning_key(thought, maps[row["guild_id"]]),
                        claim["polarity"],
                        claim["modality_json"],
                        thought.semantic_time.start,
                        thought.semantic_time.end,
                    )
                    retained = grouped.setdefault(identity, claim["claim_id"])
                    if retained == claim["claim_id"]:
                        continue
                    await connection.execute(
                        "INSERT OR IGNORE INTO meaning_evidence "
                        "(claim_id,source_event_id,source_key,meaning_key,guild_id,actor_id,"
                        "observed_at,polarity) SELECT "
                        "?,source_event_id,source_key,"
                        "meaning_key,guild_id,actor_id,observed_at,polarity FROM meaning_evidence "
                        "WHERE claim_id=?",
                        (retained, claim["claim_id"]),
                    )
                    await connection.execute(
                        "DELETE FROM meaning_evidence WHERE claim_id=?", (claim["claim_id"],)
                    )
                    await connection.execute(
                        "DELETE FROM meaning_arguments WHERE claim_id=?", (claim["claim_id"],)
                    )
                    await connection.execute(
                        "DELETE FROM meaning_supersedes WHERE claim_id=? OR previous_claim_id=?",
                        (claim["claim_id"], claim["claim_id"]),
                    )
                    await connection.execute(
                        "DELETE FROM meaning_claims WHERE claim_id=?", (claim["claim_id"],)
                    )
        if rows:
            async with self._database.transaction() as connection:
                await connection.execute(
                    "UPDATE meaning_evidence SET voter=EXISTS(SELECT 1 FROM events e "
                    "JOIN meaning_claims c ON c.claim_id=meaning_evidence.claim_id "
                    "WHERE e.event_id=meaning_evidence.source_event_id "
                    "AND e.guild_id=meaning_evidence.guild_id "
                    "AND meaning_evidence.actor_id IS NOT NULL "
                    "AND c.resolved=1 AND c.source_kind IN ('self_report','other_report') "
                    "AND COALESCE(json_extract(e.payload_json,'$.author_is_bot'),0)=0 "
                    "AND instr(e.source,'corpus')=0 AND e.source NOT LIKE 'seed:%'),"
                    "scope=(SELECT scope FROM meaning_claims c "
                    "WHERE c.claim_id=meaning_evidence.claim_id),"
                    "time_start=(SELECT time_start FROM meaning_claims c "
                    "WHERE c.claim_id=meaning_evidence.claim_id),"
                    "time_end=(SELECT time_end FROM meaning_claims c "
                    "WHERE c.claim_id=meaning_evidence.claim_id) "
                    + ("WHERE guild_id=?" if guild_id is not None else ""),
                    (guild_id,) if guild_id is not None else ())
                cursor = await connection.execute(
                    "SELECT DISTINCT guild_id,meaning_key FROM meaning_evidence WHERE voter=1")
                for guild, key in await cursor.fetchall():
                    await self._materialize_support(connection, guild, key)

    async def _materialize_support(self, connection, guild, key):
        cursor = await connection.execute(
            "SELECT x.actor_id,x.observed_at,x.polarity,x.source_event_id,x.source_key,"
            "x.scope,x.time_start,x.time_end,e.source,"
            + _LINEAGE_PAYLOAD +
            " FROM meaning_evidence x JOIN events e ON e.event_id=x.source_event_id "
            "WHERE x.guild_id=? AND x.meaning_key=? AND x.voter=1 AND x.actor_id=e.actor_id "
            "ORDER BY x.observed_at,x.source_event_id", (guild, key))
        rows = [dict(r) for r in await cursor.fetchall()]
        await connection.execute(
            "DELETE FROM meaning_positions WHERE guild_id=? AND meaning_key=?", (guild, key))
        await connection.execute(
            "DELETE FROM meaning_support WHERE guild_id=? AND meaning_key=?", (guild, key))
        groups = {}
        for row in rows:
            interval = json.dumps([row["time_start"], row["time_end"]])
            for scope in ("all", row["scope"]):
                for period in ("*", interval):
                    groups.setdefault((scope, period), []).append(row)
        for (scope, period), evidence in groups.items():
            admitted = _human_observation_rows(evidence)
            latest = {row["actor_id"]: row for row in admitted[0]}
            data = {"support": asdict(_count_admitted(*admitted)), "lineage_version": 1,
                    "actors": list(latest), "last_seen": max(r["observed_at"] for r in evidence)}
            await connection.execute("INSERT INTO meaning_support VALUES (?,?,?,?,?)",
                (guild, key, scope, period, json.dumps(data)))
            await connection.executemany("INSERT INTO meaning_positions VALUES (?,?,?,?,?,?,?,?)",
                [(guild,key,actor,scope,period,r["polarity"],r["observed_at"],r["source_event_id"])
                 for actor,r in latest.items()])

    async def support(
        self, guild_id, key, *, snapshot=None, exclude_event=None, interval=None, public=False
    ):
        scope = "world" if public else "all"
        period = "*" if interval is None else json.dumps(list(interval))
        # One indexed read: use ready counts when the snapshot includes all witnesses;
        # historical/excluded-event queries use the same indexed provenance, without JSON parsing.
        rows = await self._database.fetchall(
            "WITH excluded AS (SELECT COALESCE((SELECT json_extract(payload_json,"
            "'$.observation_root_id') FROM events WHERE event_id=? AND guild_id=? "
            "AND json_type(payload_json,'$.observation_root_id')='text'),?) root),"
            "ready AS (SELECT support_json FROM meaning_support WHERE guild_id=? "
            "AND meaning_key=? AND scope=? AND interval_key=? "
            "AND json_extract(support_json,'$.lineage_version')=1 "
            "AND (? IS NULL OR json_extract(support_json,'$.last_seen')<?) "
            "AND (? IS NULL OR NOT EXISTS(SELECT 1 FROM meaning_evidence x JOIN events e ON "
            "e.event_id=x.source_event_id WHERE x.guild_id=? AND x.meaning_key=? "
            "AND x.voter=1 AND (x.source_event_id=? OR x.source_event_id=(SELECT root FROM excluded) "
            "OR json_extract(e.payload_json,'$.observation_root_id')=(SELECT root FROM excluded))))) "
            "SELECT support_json,NULL actor_id,NULL observed_at,NULL polarity,NULL source_event_id,"
            "NULL source,NULL payload_json,(SELECT root FROM excluded) excluded_root,"
            "(SELECT revision FROM meaning_evidence_revision WHERE guild_id=?) revision "
            "FROM ready UNION ALL SELECT NULL,x.actor_id,x.observed_at,x.polarity,x.source_event_id,"
            "e.source," + _LINEAGE_PAYLOAD + ",(SELECT root FROM excluded),"
            "(SELECT revision FROM meaning_evidence_revision WHERE guild_id=?) revision "
            "FROM meaning_evidence x JOIN events e ON e.event_id=x.source_event_id "
            "WHERE x.guild_id=? AND x.meaning_key=? AND x.voter=1 AND x.actor_id=e.actor_id "
            "AND (?=0 OR x.scope='world') AND (?=1 OR (x.time_start IS ? AND x.time_end IS ?)) "
            "AND (? IS NULL OR x.observed_at<?) AND (? IS NULL OR x.source_event_id!=?) "
            "AND NOT EXISTS(SELECT 1 FROM ready)",
            (exclude_event,guild_id,exclude_event,guild_id,key,scope,period,snapshot,snapshot,
             exclude_event,guild_id,key,exclude_event,
             guild_id,guild_id,guild_id,key,int(public),int(interval is None),
             *(interval or (None,None)),
             snapshot,snapshot,exclude_event,exclude_event))
        if rows and rows[0]["support_json"]:
            data = json.loads(rows[0]["support_json"])
            result = MeaningSupport(**data["support"])
            actors = data["actors"]
        else:
            admitted = _human_observation_rows(
                rows, exclude_root=rows[0]["excluded_root"] if rows else exclude_event)
            result = _count_admitted(*admitted)
            actors = {r["actor_id"] for r in admitted[0]}
        if not actors:
            return result
        reliability = await self._source_history(guild_id, revision=rows[0]["revision"] or 0)
        weight = sum(self._reliability(reliability.get(actor, {}), key) for actor in actors)
        return replace(result, weight=weight)

    async def _source_history(self, guild_id, *, revision=None):
        if revision is None:
            row = await self._database.fetchone(
                "SELECT revision FROM meaning_evidence_revision WHERE guild_id=?", (guild_id,))
            revision = row[0] if row else 0
        cache = getattr(self._database, "_source_reliability", {})
        if guild_id in cache and cache[guild_id][0] == revision:
            return cache[guild_id][1]
        rows = await self._database.fetchall(
            "SELECT x.actor_id,x.meaning_key,x.polarity,x.observed_at,x.source_event_id,e.source,"
            + _LINEAGE_PAYLOAD +
            " FROM meaning_evidence x JOIN events e ON e.event_id=x.source_event_id "
            "WHERE x.guild_id=? AND x.voter=1 AND x.scope='world' AND x.actor_id=e.actor_id "
            "ORDER BY x.observed_at,x.source_event_id", (guild_id,))
        grouped = {}
        for row in rows:
            grouped.setdefault(row["meaning_key"], []).append(row)
        histories = getattr(self._database, "_source_history_keys", {})
        previous = histories.get(guild_id, {})
        current = {}
        history = {}
        for key, evidence in grouped.items():
            fingerprint = tuple(tuple(r) for r in evidence)
            retained = previous.get(key)
            if retained and retained[0] == fingerprint:
                contributions = retained[1]
            else:
                latest, votes, peaks = {}, Counter(), Counter()
                admitted = _human_observation_rows(evidence)
                evidence = admitted[0] if not admitted[3] else []
                for row in evidence:
                    actor = row["actor_id"]
                    if actor in latest:
                        votes[latest[actor]["polarity"]] -= 1
                    latest[actor] = row
                    votes[row["polarity"]] += 1
                    peaks[1] = max(peaks[1], votes[1])
                    peaks[-1] = max(peaks[-1], votes[-1])
                contributions = {}
                for actor, row in latest.items():
                    positive = votes[1] - int(row["polarity"] == 1)
                    negative = votes[-1] - int(row["polarity"] == -1)
                    if positive and negative or max(positive, negative) < 2:
                        continue
                    prevailing = 1 if positive else -1
                    # A final quorum above every opposing historical peak must prevail,
                    # even after removing this one actor. Ambiguous history uses the exact reader.
                    if max(positive, negative) <= peaks[-prevailing]:
                        support = count_meaning_evidence(
                            [r for r in evidence if r["actor_id"] != actor])
                        prevailing = support.prevailing_polarity
                    contributions[actor] = int(row["polarity"] == prevailing)
            current[key] = (fingerprint, contributions)
            for actor, correct in contributions.items():
                history.setdefault(actor, {})[key] = correct
        histories[guild_id] = current
        self._database._source_history_keys = histories
        cache[guild_id] = (revision, history)
        self._database._source_reliability = cache
        return history

    @staticmethod
    def _reliability(contributions, exclude_key=None):
        correct = sum(contributions.values())
        total = len(contributions)
        if exclude_key in contributions:
            correct -= contributions[exclude_key]
            total -= 1
        return min(1.0,max(0.25,(correct+2.0)/(total+2.0)))

    async def source_reliability(self, guild_id, actor_id, *, exclude_key=None):
        history = await self._source_history(guild_id)
        return self._reliability(history.get(actor_id, {}), exclude_key)

    async def review_response_hypothesis(self, hypothesis_id, event, *, promote):
        """Known requires human evidence, never a proposal's weight or receipt."""
        row = await self._database.fetchone(
            "SELECT * FROM continuous_cognition_hypotheses WHERE hypothesis_id=?",
            (hypothesis_id,),
        )
        if (
            row is None
            or not row["signature"].startswith("response:")
            or event.payload.get("author_is_bot")
            or event.guild_id != row["guild_id"]
        ):
            return False
        key = "confirmed_hypothesis:" + hypothesis_id
        if not promote:
            async with self._database.transaction() as connection:
                cursor = await connection.execute(
                    "SELECT DISTINCT guild_id,meaning_key FROM meaning_evidence WHERE source_key=?",
                    (key,))
                affected = await cursor.fetchall()
                await connection.execute(
                    "UPDATE meaning_claims SET resolved=0 WHERE claim_id IN "
                    "(SELECT claim_id FROM meaning_evidence WHERE source_key=?)", (key,))
                for guild, semantic_key in affected:
                    await self._materialize_support(connection, guild, semantic_key)
            return False
        evidence = await self._database.fetchall(
            "SELECT x.*,e.actor_id,e.channel_id,e.payload_json,e.source "
            "FROM continuous_cognition_evidence x "
            "JOIN events e ON e.event_id=x.source_event_id WHERE x.hypothesis_id=?",
            (hypothesis_id,),
        )
        admitted = _human_observation_rows(
            {**dict(x), "polarity": -1 if x["relation"] == "contradicts" else 1}
            for x in evidence
        )
        if admitted[3] or any(x["polarity"] == -1 for x in admitted[0]):
            return False
        data = json.loads(row["roles_json"])
        descriptor = data["descriptor"]
        proposed = json.loads(descriptor["proposition"])
        candidates = [
            x
            for x in admitted[0]
            if x["relation"] == "supports"
        ]
        from debilgi.language.lexicon import LexiconService

        canon = await LexiconService.for_meaning(self._database).canonical_lemmas(event.guild_id)
        proposed_thought = thought_from_data(proposed)
        human, explicit = [], False
        for observation in candidates:
            detail = json.loads(observation["details_json"])
            payload = json.loads(observation["payload_json"])
            confirmed = bool(
                detail.get("explicit_confirmation")
                and descriptor.get("confirmation") == "polar"
                and row["subject_key"] == f"discord:user:{observation['actor_id']}"
                and observation["channel_id"] == data["channel_id"]
                and payload.get("reply_to_message_id") == data["receipt_id"]
            )
            canonical = await self._database.fetchone(
                "SELECT thought_json FROM meaning_claims c WHERE claim_id=? "
                "AND (source_event_id=? OR EXISTS (SELECT 1 FROM meaning_evidence x "
                "WHERE x.claim_id=c.claim_id AND x.source_event_id=? AND x.actor_id IS NOT NULL)) "
                "AND subject_ref=? AND resolved=1 AND polarity=? "
                "AND NOT EXISTS (SELECT 1 FROM json_each(modality_json) "
                "WHERE json_extract(value,'$.operator')!='negation') "
                "AND source_kind IN ('self_report','other_report')",
                (
                    detail.get("canonical_claim"),
                    observation["source_event_id"],
                    observation["source_event_id"],
                    row["subject_key"],
                    -1 if proposed_thought.negated else 1,
                ),
            )
            independent = bool(
                canonical
                and proposition_key(thought_from_data(json.loads(canonical[0])), canonical=canon)
                == proposition_key(proposed_thought, canonical=canon)
                and bound_participants(thought_from_data(json.loads(canonical[0])))
                == bound_participants(proposed_thought)
                and all(
                    (proposed.get("semantic_time") or {}).get(k)
                    == (json.loads(canonical[0]).get("semantic_time") or {}).get(k)
                    for k in ("tense", "start", "end")
                )
            )
            if confirmed or independent:
                human.append(
                    {**dict(observation), "polarity": 1, "explicit_confirmation": confirmed}
                )
                explicit |= confirmed
        support = count_meaning_evidence(human)
        if not support.hypothesis_confirmed:
            return False
        human = _human_observation_rows(human)[0]
        thought = thought_from_data(proposed)
        sources = tuple(dict.fromkeys(x["source_event_id"] for x in human))
        thought = replace(
            thought,
            clause_kind="statement",
            confidence=0.95,
            evidence=sources,
            source_event_id=event.event_id,
        )
        subject = next(d.argument for d in thought.dependencies if d.role == "subject")
        if argument_ref(subject) != row["subject_key"]:
            return False
        owner = (
            int(row["subject_key"].rsplit(":", 1)[1])
            if row["subject_key"].startswith("discord:user:")
            else event.actor_id
        )
        semantic_key = meaning_key(thought, canon)
        claim_id = hashlib.sha256((key + event.event_id).encode()).hexdigest()
        time = thought.semantic_time
        async with self._database.transaction() as connection:
            candidates = await (
                await connection.execute(
                    "SELECT DISTINCT c.claim_id,c.thought_json FROM meaning_claims c "
                    "JOIN meaning_evidence x "
                    "ON x.claim_id=c.claim_id WHERE c.guild_id=? AND c.channel_id=? "
                    "AND c.speaker_id=? AND c.subject_ref=? AND x.meaning_key=? AND c.polarity=? "
                    "AND c.resolved=1 AND c.source_kind IN ('self_report','other_report') "
                    "AND c.time_start IS ? "
                    "AND c.time_end IS ? "
                    "AND (c.valid_to IS NULL OR c.valid_to>?)",
                    (
                        event.guild_id,
                        event.channel_id,
                        owner,
                        row["subject_key"],
                        semantic_key,
                        -1 if thought.negated else 1,
                        time.start,
                        time.end,
                        event.utc_timestamp.isoformat(),
                    ),
                )
            ).fetchall()
            existing = next(
                (
                    c
                    for c in candidates
                    if bound_participants(thought_from_data(json.loads(c["thought_json"])))
                    == bound_participants(thought)
                ),
                None,
            )
            if existing:
                claim_id = existing[0]
            await connection.execute(
                "INSERT OR IGNORE INTO meaning_claims "
                "(claim_id,source_event_id,guild_id,channel_id,speaker_id,subject_ref,predicate,polarity,"
                "modality_json,source_kind,source_time,valid_from,valid_to,"
                "confidence,resolved,parser_version,thought_json,correction_target,"
                "is_correction) VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    claim_id,
                    event.event_id,
                    event.guild_id,
                    event.channel_id,
                    owner,
                    row["subject_key"],
                    thought.predicate.lemma,
                    -1 if thought.negated else 1,
                    json.dumps([asdict(s) for s in thought.scopes]),
                    "self_report" if explicit else "other_report",
                    event.utc_timestamp.isoformat(),
                    time.start,
                    time.end,
                    0.95,
                    1,
                    thought.parser_version,
                    json.dumps(identity_graph(thought), ensure_ascii=False),
                    None,
                    0,
                ),
            )
            await connection.executemany(
                "INSERT OR IGNORE INTO meaning_arguments VALUES (?,?,?,?,?)",
                [
                    (
                        claim_id,
                        i,
                        d.role,
                        argument_ref(d.argument),
                        json.dumps(asdict(d.argument), ensure_ascii=False),
                    )
                    for i, d in enumerate(thought.dependencies)
                ],
            )
            await connection.executemany(
                "INSERT OR IGNORE INTO meaning_evidence "
                "(claim_id,source_event_id,source_key,meaning_key,guild_id,actor_id,observed_at,"
                "polarity) VALUES (?,?,?,?,?,?,?,?)",
                [
                    (
                        claim_id,
                        h["source_event_id"],
                        key,
                        semantic_key,
                        event.guild_id,
                        h["actor_id"],
                        h["observed_at"],
                        -1 if thought.negated else 1,
                    )
                    for h in human
                ],
            )
            await self._materialize_support(connection, event.guild_id, semantic_key)
        return True

    async def restore_from_events(self, limit: int = 2000) -> None:
        """Reuse bounded historical human evidence when upgrading an existing DB."""
        await self.reindex_evidence()
        self._database._meaning_evidence_ready = True
        await self.backfill_claims()
        events = await EventRepository(self._database).since(
            datetime.min.replace(tzinfo=UTC),
            limit,
        )
        for event in events:
            if reading_budget.readable(event.payload):
                await self.observe(event)

    async def observe(self, event: Event) -> None:
        if (
            event.event_type not in {EventType.MESSAGE_CREATED, EventType.MESSAGE_REPLIED}
            or event.payload.get("author_is_bot")
            or non_observational_source(event.source, event.payload.get("observation_kind"),
                                        event.payload.get("observation_root_id"))
            or event.channel_id is None
            or event.actor_id is None
        ):
            return
        text = event.payload.get("content")
        if not isinstance(text, str):
            return
        bot_id = event.payload.get("bot_user_id")
        if isinstance(bot_id, int):
            text = text.replace(f"<@{bot_id}>", " ").replace(f"<@!{bot_id}>", " ")
        from debilgi.language.run_together import apart

        text = apart(text)
        from debilgi.config import thought_loose_enabled

        if not thought_loose_enabled():
            return await self._observe_told(event, text)
        from debilgi.language.own_talk import knowing

        with knowing([line for _, line in await self.own_lines(event)]):
            await self._observe_told(event, text)

    async def _observe_told(self, event: Event, text: str) -> None:
        from debilgi.language.turn_scope import preceding_span

        prefix = preceding_span(event)
        read_event = prefix.text_view(event) if prefix is not None else event
        read_text = _written(read_event) if prefix is not None else text
        await self._observe_relations(event, text)
        await self._observe_dialogue(event)
        await self._observe_meanings(read_event, read_text)
        await self._project_claims(event)
        await self._observe_rules(read_event, read_text)
        if source_kind(event) != "corpus_form":
            from debilgi.language.lexicon import LexiconService

            await LexiconService.for_meaning(self._database).observe_synonym_text(event, text)
        from debilgi.cognition.continuous import ContinuousCognitionService

        await ContinuousCognitionService(self._database).observe_response_hypotheses(event)
        retained = await self._database.fetchone(
            "SELECT 1 FROM language_proposition_reports WHERE source_event_id = ? LIMIT 1",
            (event.event_id,),
        )
        if retained:
            return
        reports = []
        for sentence in proposition_sentences(read_text):
            thought = statement_thought(
                read_event.meaning if sentence.casefold() == read_event.meaning.text else sentence,
                speaker="user",
            )
            if thought is None:
                continue
            terms = content_lemmas(sentence)
            heads = {dep.argument.head.lemma for dep in thought.dependencies}
            # Unresolved references and relative dates need their original
            # context. Retaining them as standalone evidence changes meaning.
            if heads & {"он", "она", "оно", "они", "это"} or set(terms) & {
                "вчера",
                "позавчера",
                "сегодня",
                "завтра",
                "послезавтра",
                "сейчас",
                "недавно",
                "тут",
                "здесь",
                "там",
                "туда",
                "сюда",
            }:
                continue
            report_id = hashlib.sha256(f"{event.event_id}|{sentence}".encode()).hexdigest()
            reports.append((report_id, sentence))
        if not reports:
            return
        async with self._database.transaction() as connection:
            for report_id, sentence in reports:
                await connection.execute(
                    """INSERT OR IGNORE INTO language_proposition_reports
                       (report_id, source_event_id, guild_id, channel_id, speaker_id,
                        text, observed_at) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        report_id,
                        event.event_id,
                        event.guild_id,
                        event.channel_id,
                        event.actor_id,
                        sentence,
                        event.utc_timestamp.isoformat(),
                    ),
                )

    async def _observe_rules(self, event: Event, text: str) -> None:
        """(``DEBILGI_THOUGHT_RULES``) What a person said read against what this server's people
        had said before: a vote for each rule it shows (``induce_rules``), kept beside the other
        meanings of the event. A rule holds no name, so nothing anyone told goes anywhere."""
        from debilgi.config import thought_rules_enabled

        if (not thought_rules_enabled() or source_kind(event) == "corpus_form"
                or event.guild_id is None):
            return
        if not _named_inside(_written(event)):
            return  # a rule is about names, known by their capitals: none here
        facts = [t for t in read_thoughts(_written(event) or text, perspective="user")
                 if t.clause_kind == "statement"]
        if not facts:
            return
        rows = await self._database.fetchall(
            """SELECT thought_json FROM meaning_claims WHERE guild_id = ? AND source_event_id != ?
               AND source_time < ? AND source_kind != 'corpus_form' AND polarity = 1
               ORDER BY source_time DESC LIMIT 512""",
            (event.guild_id, event.event_id, event.utc_timestamp.isoformat()),
        )
        records = tuple(thought_from_data(json.loads(r["thought_json"])) for r in rows)
        found = []
        for fact in facts:
            for rule, names in induce_rules(fact, records):
                data = {"text": text.strip(), "polarity": -1 if fact.negated else 1,
                        "premises": [identity_graph(p) for p in rule.premises],
                        "conclusion": identity_graph(rule.conclusion),
                        "names": [asdict(n) for n in names]}
                key = hashlib.sha256(f"{event.event_id}|{rule.key!r}".encode()).hexdigest()
                found.append((key, event.event_id, event.guild_id, event.channel_id,
                              event.actor_id, "induced", json.dumps(data, ensure_ascii=False),
                              event.utc_timestamp.isoformat()))
        if found:
            async with self._database.transaction() as connection:
                await connection.executemany(
                    "INSERT OR IGNORE INTO language_meaning_records VALUES (?,?,?,?,?,?,?,?)",
                    found)

    async def server_rules(self, event: Event) -> tuple[LearnedRule, ...]:
        """(``DEBILGI_THOUGHT_RULES``) The rules this server's people showed, by their votes
        (``learned_rules``); another server's are never read."""
        from debilgi.config import thought_rules_enabled

        if not thought_rules_enabled() or event.guild_id is None:
            return ()
        rows = await self._database.fetchall(
            """SELECT m.speaker_id, m.source_event_id, m.observed_at, m.record_json, e.source,
                      e.payload_json
               FROM language_meaning_records m JOIN events e ON e.event_id = m.source_event_id
               WHERE m.guild_id = ? AND m.kind = 'induced' AND m.observed_at < ?
               ORDER BY m.observed_at DESC LIMIT 2048""",
            (event.guild_id, event.utc_timestamp.isoformat()),
        )
        votes = []
        for row in rows:
            data = json.loads(row["record_json"])
            rule = LearnedRule(tuple(thought_from_data(p) for p in data["premises"]),
                               thought_from_data(data["conclusion"]))
            names = tuple(ConceptLexeme(**{**n, "features": tuple(map(tuple, n["features"]))})
                          for n in data["names"])
            votes.append({"rule": rule, "names": names, "actor_id": row["speaker_id"],
                          "observed_at": row["observed_at"], "polarity": data["polarity"],
                          "source_event_id": row["source_event_id"],
                          "source": row["source"] or "", "payload_json": row["payload_json"]})
        return learned_rules(votes)

    async def _held_one_on(self, connection, event: Event) -> frozenset:
        """(``DEBILGI_THOUGHT_REVISION``) ``server_places`` read on the connection at hand."""
        if event.guild_id is None:
            return frozenset()
        cursor = await connection.execute(
            """SELECT m.speaker_id, m.source_event_id, m.source_time AS observed_at,
                      m.thought_json, m.is_correction, e.source,
                      COALESCE(json_extract(e.payload_json,'$.author_is_bot'),0) AS author_is_bot,
                      json_extract(e.payload_json,'$.content') AS content,e.payload_json
               FROM meaning_claims m JOIN events e ON e.event_id = m.source_event_id
               WHERE m.guild_id = ? AND m.source_time < ? AND m.speaker_id IS NOT ?
               ORDER BY m.source_time DESC LIMIT 4096""",
            (event.guild_id, event.utc_timestamp.isoformat(), event.actor_id),
        )
        return places_held_one(list(await cursor.fetchall()))

    async def server_places(self, event: Event) -> frozenset[tuple[str, str, str]]:
        """(``DEBILGI_THOUGHT_DISPUTE``) The places this server's people keep one thing in
        (``places_held_one``), from what others than the speaker said of themselves; another
        server's are never read."""
        from debilgi.config import thought_dispute_enabled, thought_revision_enabled

        if not (thought_dispute_enabled() or thought_revision_enabled()) or (
                event.guild_id is None):
            return frozenset()
        rows = await self._database.fetchall(
            """SELECT m.speaker_id, m.source_event_id, m.source_time AS observed_at,
                      m.thought_json, m.is_correction, e.source,
                      COALESCE(json_extract(e.payload_json,'$.author_is_bot'),0) AS author_is_bot,
                      json_extract(e.payload_json,'$.content') AS content,e.payload_json
               FROM meaning_claims m JOIN events e ON e.event_id = m.source_event_id
               WHERE m.guild_id = ? AND m.source_time < ? AND m.speaker_id IS NOT ?
               ORDER BY m.source_time DESC LIMIT 4096""",
            (event.guild_id, event.utc_timestamp.isoformat(), event.actor_id),
        )
        return places_held_one(rows)

    async def server_hedges(self, event: Event) -> tuple[tuple[str, int], ...]:
        """(``DEBILGI_THOUGHT_RULES``) The words people of this server open a line with when
        they are not sure, and how often (``hedge_words``)."""
        from debilgi.config import thought_rules_enabled

        if not thought_rules_enabled() or event.guild_id is None:
            return ()
        patterns = [f"{w[:1].upper()}{w[1:]},%" for w in sorted(_EPISTEMIC)] + [
            f"{w},%" for w in sorted(_EPISTEMIC)]
        rows = await self._database.fetchall(
            "SELECT d.content FROM language_discourse_turns d JOIN events e "
            "ON e.event_id = d.source_id WHERE d.guild_id = ? AND d.observed_at < ? "
            "AND COALESCE(json_extract(e.payload_json,'$.author_is_bot'),0) = 0 AND ("
            + " OR ".join("d.content LIKE ?" for _ in patterns) + ") "
            "ORDER BY d.observed_at DESC LIMIT 512",
            (event.guild_id, event.utc_timestamp.isoformat(), *patterns),
        )
        from debilgi.config import thought_parts_enabled

        # where nobody has said one yet (a new server), a guess is still said as a guess and not
        # kept back as if nothing were known
        return hedge_words(r["content"] or "" for r in rows) or (
            (("наверное", 1),) if thought_parts_enabled() else ())

    async def _observe_meanings(self, event: Event, text: str) -> None:
        records = extract_meanings(text, event.event_id, structure=event.meaning)
        records = (*records, *await self._kin_cause_answer(event, text),
                   *await self._reason_answer(event))
        if not records:
            return
        async with self._database.transaction() as connection:
            await connection.executemany(
                "INSERT OR IGNORE INTO language_meaning_records VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    (
                        r.meaning_id,
                        event.event_id,
                        event.guild_id,
                        event.channel_id,
                        event.actor_id,
                        r.kind,
                        json.dumps(asdict(r), ensure_ascii=False),
                        event.utc_timestamp.isoformat(),
                    )
                    for r in records
                ),
            )

    async def _kin_cause_answer(self, event: Event, text: str) -> tuple:  # noqa: C901
        """(``DEBILGI_THOUGHT_ROLES``, causes) The agent asked whether the person's own cause of
        one state is the cause of a state of the same root («Ты не высыпаешься, потому что ты не
        можешь уснуть?»). Their bare yes makes it their cause, as if they had said it; their bare
        no refutes it, kept so that the same guess is not put to them again. Only the person's
        own answer to the agent's own question counts."""
        from debilgi.config import thought_roles_enabled

        if (not thought_roles_enabled() or event.channel_id is None or event.actor_id is None
                or event.payload.get("author_is_bot")):
            return ()
        from debilgi.language.tokenizer import tokenize
        from debilgi.social.signals import AFFIRMATION, REFUSAL

        words = [w for w in tokenize(text.casefold()) if w.isalpha()]
        if not words or len(words) > 3:
            return ()
        yes = all(w in AFFIRMATION for w in words)
        no = words[0] in REFUSAL - {"не"} and not any(w in AFFIRMATION for w in words)
        if not (yes or no):
            return ()
        row = await self._database.fetchone(
            "SELECT plan_json FROM language_meaning_intentions WHERE guild_id=? AND channel_id=? "
            "AND user_id=? AND response_message_id IS NOT NULL AND sent_at<? AND sent_at>=? "
            "ORDER BY sent_at DESC LIMIT 1",
            (event.guild_id, event.channel_id, event.actor_id, event.utc_timestamp.isoformat(),
             (event.utc_timestamp - timedelta(minutes=10)).isoformat()))
        if not row:
            return ()
        plan = json.loads(row["plan_json"])
        from debilgi.language.dialogue_obligations import thought_from_data
        from debilgi.language.semantic_graph import _record

        check = ((plan.get("deliberation") or {}).get("what_if") or {}).get("check")
        if check:
            # (what if) the agent supposed aloud what would be without a cause the person told
            # («Если бы ты не пил кофе, наверное, ты мог бы уснуть»): their yes is their own word
            # on that supposition, their no keeps the effect without the cause
            try:
                assumption, effect = (_plain(thought_from_data(check["assumption"])),
                                      _plain(thought_from_data(check["effect"])))
            except (KeyError, TypeError, ValueError):
                return ()
            return (replace(_record(event.event_id, text, "cause" if yes else "refuted",
                                    (assumption,), (replace(effect, confidence=0.86),)),
                            origin="supposed", rests_on=tuple(check.get("rests_on") or ())),)
        if not (plan.get("deliberation") or {}).get("kin_cause") or not plan.get("reason"):
            return ()

        try:
            reason, claim = thought_from_data(plan["reason"]), thought_from_data(plan["claim"])
        except (KeyError, TypeError, ValueError):
            return ()
        claim = replace(claim, confidence=0.86, evidence=())
        record = plan["deliberation"]["kin_cause"].get("record")
        return (replace(_record(event.event_id, text, "cause" if yes else "refuted", (reason,),
                                (claim,)),
                        origin="confirmed", rests_on=(record,) if record else ()),)

    async def backfill_claims(self, batch_size: int = 256) -> None:
        """Drain versioned source receipts in bounded pages, including redacted legacy DBs.

        Source tables stay intact. A receipt also records unparsed/empty input,
        so restarting never repeatedly reparses an unsupported source.
        """
        while True:
            rows = await self._database.fetchall(
                """SELECT e.* FROM events e
                   LEFT JOIN meaning_claim_projections p ON p.source_event_id = e.event_id
                   WHERE p.source_event_id IS NULL AND e.channel_id IS NOT NULL
                     AND e.actor_id IS NOT NULL AND e.event_type IN (?, ?)
                     AND COALESCE(json_extract(e.payload_json, '$.author_is_bot'), 0) = 0
                   ORDER BY e.occurred_at, e.event_id LIMIT ?""",
                (
                    EventType.MESSAGE_CREATED.value,
                    EventType.MESSAGE_REPLIED.value,
                    max(1, min(batch_size, 2000)),
                ),
            )
            if not rows:
                return
            for row in rows:
                event = EventRepository._from_row(row)
                if event.payload.get("content") and source_kind(event) != "corpus_form":
                    await self._observe_dialogue(event)
                if not event.payload.get("content"):
                    retained = await self._database.fetchall(
                        """SELECT text FROM language_proposition_reports WHERE source_event_id = ?
                           UNION ALL SELECT json_extract(record_json, '$.text') AS text
                           FROM language_meaning_records WHERE source_event_id = ?""",
                        (event.event_id, event.event_id),
                    )
                    if retained:
                        event = replace(
                            event,
                            payload={
                                **event.payload,
                                "content": " ".join(
                                    dict.fromkeys(row["text"] for row in retained if row["text"])
                                ),
                            },
                        )
                await self._project_claims(event)

    def _told_in(self, event: Event) -> list:
        """The facts that the words of an event tell."""
        thoughts = []
        structure = event.meaning
        from debilgi.config import thought_being_enabled, thought_parts_enabled

        if structure.corrections and thought_parts_enabled() and (rest := _after_no(
                _written(event) or structure.text)):
            # «Нет, ключ в кармане»: what is put right is told as fully as by a line of its own
            part = replace(event, payload={**event.payload, "content": rest})
            if not part.meaning.corrections and (told := [
                    t for t in self._told_in(part) if t.predicate.lemma]):
                return [_named_by(part.meaning, t) for t in told]
            if (whole := fact_thought(structure)) is None or not whole.predicate.lemma:
                return []  # («Нет, кофе»: only the question tells what of it)
        if thought_being_enabled() and not structure.corrections:
            # (being) «Глебу скучно», «Ключи на полке»: kept as the mind read it
            from debilgi.language.being import read_being

            thoughts = [t for t in read_being(_written(event) or structure, "user")
                        if t.clause_kind == "statement"]
        if not thoughts:
            thought = whole = fact_thought(structure)
            from debilgi.config import thought_answer_enabled

            if (not structure.corrections and thought_answer_enabled()
                    and (thought is None or thought.predicate_class == "copular")
                    and _named_inside(_written(event))):
                # (answer on records) «Оля — подруга Иры»: who someone is to whom is read by the
                # thought reader, which keeps whose they are, so that it can be a step of an answer;
                # read as written, since names are known by their capitals
                read = [t for t in read_thoughts(_written(event) or structure, perspective="user")
                        if t.clause_kind == "statement" and t.predicate_class == "copular"]
                if len(read) == 1:
                    thought = read[0]
            if (thought is whole is not None and not structure.corrections
                    and thought_parts_enabled()):
                # (parts) memory holds what the line was read to say with all of it weighed, never a
                # reading of its own: «Лавуазье получал водород» is not kept the other way round
                from debilgi.language.line_core import unknown_names
                from debilgi.language.semantic_graph import conditional, turned_thought
                from debilgi.language.soundness import sound

                def told(line) -> list:
                    return [t for t in read_thoughts(line, perspective="user")
                            if t.clause_kind == "statement" and not conditional(t)
                            and "loose" not in t.evidence]

                line = _written(event) or structure.text
                # (the reading of the turn can leave out what it took for a call: «…, лисы и
                # медведи»)
                as_written = _named_inside(line) or unknown_names(line, structure) or len(
                    re.findall(r"\w+", structure.text)) < len(re.findall(r"\w+", line))
                key, read = proposition_key(thought), [] if as_written else told(structure)
                if key not in map(proposition_key, read):
                    read = told(line)
                    if key not in map(proposition_key, read):
                        # («Не все птицы летают»: the «не» is of «все», and lost with it the
                        # line would be told as its opposite)
                        # («кипит при температуре выше 100»: so only under that condition)
                        thought = None if read or not thought.negated and any(
                            s.operator == "negation" for s in thought.scopes) or any(map(
                                conditional, read_thoughts(line, perspective="user"))) else next(
                            iter(sound((thought,), line, turned_thought)), None)
                # («разводит кур, собак и свиней»: all that is told, not only the first of it)
                thoughts.extend(t for t in read if thought is None or proposition_key(t) != key)
            if thought_parts_enabled() and not structure.corrections and "потому" in (
                    structure.text.casefold()):
                # («Света не пришла, потому что заболела»: the reason is told of the one before)
                thoughts.extend(p for r in extract_meanings(structure, event.event_id)
                                if r.kind == "cause" and len(r.premises) == 1 == len(r.conclusions)
                                for p in r.premises if _whose(p) == _whose(r.conclusions[0]))
            if whole is None and _fragments_on():
                # (fragments) «Работаю сварщиком, уже лет 5», «Мой брат Петя живёт в Туле»: when the
                # whole line is not one fact, the thought reader reads it clause by clause; what is
                # said of the speaker or of someone named is kept, and what is told of each on a
                # list;
                # a clause about anything else («народу было тьма») waits for a line of its own
                from debilgi.language.being import of_being
                from debilgi.language.no_doer import nobodys

                # (a reason told is told as well as what it brought: «…, потому что сосед шумел»)
                caused = {proposition_key(t) for r in extract_meanings(structure, event.event_id)
                          if r.kind == "cause" for t in (*r.premises, *r.conclusions)}
                read = [t for t in read_thoughts(_written(event) or structure, perspective="user")
                        if t.clause_kind == "statement" and (_of_speaker(t) or _of_named(t) or (
                            _of_unheard_name(t, structure, _written(event))) or (
                            proposition_key(t) in caused) or (
                            thought_being_enabled() and of_being(t)) or nobodys(t) or any(
                            e.startswith(TOLD_TOGETHER) for e in t.evidence) or any(
                            d.role == "subject" and unnamed_doer(d.argument)
                            for d in t.dependencies))
                        and "guess" not in t.evidence]  # (a guess is not known to be so)
                if read:
                    thoughts.extend(read)
                    thought = None
            if thought:
                thoughts.append(thought)
            elif not structure.corrections and not thoughts and whole is None:
                # Preserve the conservative sentence adapter for multi-sentence inputs.
                for sentence in proposition_sentences(structure.text):
                    if sentence == structure.text:
                        continue
                    part = replace(event, payload={**event.payload, "content": sentence})
                    if candidate := fact_thought(part.meaning):
                        thoughts.append(candidate)
        return thoughts

    async def _project_claims(self, event: Event) -> None:
        if await self._database.fetchone(
            "SELECT 1 FROM meaning_claim_projections WHERE source_event_id = ?",
            (event.event_id,),
        ):
            return
        from debilgi.config import (
            own_word_enabled,
            thought_being_enabled,
            thought_beliefs_enabled,
            thought_parts_enabled,
            thought_who_it_is_enabled,
        )
        from debilgi.language.semantic_graph import as_written

        from debilgi.language.turn_scope import preceding_span

        prefix = preceding_span(event)
        if prefix is not None:
            # Read only the earlier statement span through the unchanged
            # statement projector.  The journal still has the actual whole
            # message under this ID, with no fabricated intermediate turn.
            event = prefix.text_view(event)
        structure = event.meaning
        thoughts = self._told_in(event)
        if thought_parts_enabled() and not structure.corrections:
            # «Рысь это хищник. Хищники едят мясо.»: each sentence tells as a line of its own does
            from debilgi.language.unread_parts import sentences_of

            sentences = sentences_of(_written(event) or structure.text)
            held = {proposition_key(t) for t in thoughts}
            of_whom = {}
            if thought_who_it_is_enabled():
                # («Там он женился»: he keeps it of the one meant, as far as that is plain)
                from debilgi.language.who_it_is import PLAIN, with_the_names

                of_whom = {line: said for line, said, _ in with_the_names(
                    _written(event) or structure.text, PLAIN)}
            for line in sentences if 1 < len(sentences) <= 12 else ():
                sentence = of_whom.get(line, line)
                part = replace(event, payload={**event.payload, "content": sentence})
                # («Все врачи умные. Олег врач.»: the rule beside its fact is told as much as alone)
                for t in self._told_in(part) or _concluded(
                        r for r in extract_meanings(sentence, event.event_id) if r.kind == "fact"):
                    t, = one_told_of((t,), sentence, thoughts)
                    if proposition_key(t) not in held:
                        held.add(proposition_key(t))
                        thoughts.append(t)
            if len(thoughts) and _WHOSE_WORDS & set(structure.text.casefold().split()):
                # «Олег продал гараж. Его сестра купила машину.»: whose she is stands in the
                # sentence before, so it is told by the line read as one
                from debilgi.language.left_out import SAID_THROUGH

                for t in read_thoughts(_written(event) or structure, perspective="user"):
                    if (SAID_THROUGH in t.evidence and t.clause_kind == "statement"
                            and proposition_key(t) not in held):
                        held.add(proposition_key(t))
                        thoughts.append(t)
        dialogue = await self._database.fetchone(
            "SELECT * FROM language_dialogue_reports WHERE answer_event_id = ?", (event.event_id,)
        )
        if dialogue and prefix is None:
            thoughts.append(thought_from_data(json.loads(dialogue["thought_json"])))
        if _after_no(_written(event) or structure.text) and thoughts and (
                last := await self._last_answer(event)) is not None and any(
                _in_place_of(last[1], t) for t in thoughts):
            # «Нет, в кармане», «Нет, окно разбил Петя»: so what was answered is not so
            thoughts.append(replace(
                last[1], negated=not last[1].negated, response_polarity=None, focus_role=None,
                confidence=0.86, evidence=(last[0], event.event_id)))
        legacy = await self._database.fetchall(
            "SELECT record_json FROM language_meaning_records WHERE source_event_id = ? "
            "AND kind = 'fact'",
            (event.event_id,),
        )
        if not thoughts:
            records = (extract_meanings(_written(event), event.event_id, structure=structure)
                       if prefix is not None else
                       (meaning_from_data(json.loads(row["record_json"])) for row in legacy))
            thoughts.extend(_concluded(r for r in records if r.kind == "fact"))
        if thought_parts_enabled() and thoughts:
            thoughts = await self._of_whom_before(event, thoughts)
        from debilgi.language.lexicon import LexiconService

        canon = await LexiconService.for_meaning(self._database).canonical_lemmas(event.guild_id)
        unique = {}
        if thought_beliefs_enabled():
            from debilgi.language.held_thoughts import asserted

            thoughts = list(asserted(thoughts))  # («Врач считает, что …»: the claim is his)
        if thought_parts_enabled():
            from debilgi.language.line_core import of_its_gender, things_not_names

            thoughts = [of_its_gender(things_not_names(t, _written(event) or structure.text))
                        for t in thoughts]
        if own_word_enabled():
            thoughts = as_written(thoughts, _written(event) or structure.text)
        for thought in thoughts:
            # Legacy thoughts already use the reader's grammatical perspective.
            # Bind only explicit participant pronouns; never map an unknown 'ты'
            # to the bot merely because bot_user_id exists.
            refs = dict(structure.participants)
            dependencies = []
            for dep in thought.dependencies:
                head = dep.argument.head
                ref = refs.get({"ты": "speaker", "я": "addressee"}.get(head.lemma, ""))
                if not head.participant_ref and ref:
                    head = replace(head, participant_ref=ref.ref)
                elif not head.participant_ref:
                    mentions = {
                        t.participant.ref
                        for t in structure.tokens
                        if t.lemma == head.lemma and t.participant
                    }
                    if len(mentions) == 1:
                        head = replace(head, participant_ref=next(iter(mentions)))
                if source_kind(event) == "corpus_form" and head.participant_ref:
                    head = replace(
                        head, participant_ref=(f"corpus:{event.event_id}:{head.participant_ref}")
                    )
                dependencies.append(replace(dep, argument=replace(dep.argument, head=head)))
            time = thought.semantic_time
            deictics = {
                d.argument.head.lemma
                for d in thought.dependencies
                if d.argument.head.lemma in {*RELATIVE_DAYS, "сейчас"}
            }
            if time.deictic is None and len(deictics) == 1:
                time = replace(time, deictic=next(iter(deictics)))
            time = semantic_time(time, event, self._timezone)
            if time.tense is None:
                time = replace(time, tense=dict(thought.predicate.features).get("tense"))
            thought = replace(
                thought,
                dependencies=tuple(dependencies),
                semantic_time=time,
                source_event_id=event.event_id,
                evidence=thought.evidence + ((prefix.receipt,) if prefix is not None else ()),
            )
            key = meaning_key(thought, canon)
            unique[key, thought.negated] = thought
        async with self._database.transaction() as connection:
            for (key, negated), thought in sorted(unique.items()):
                # Preserve existing opaque IDs for ordinary source events;
                # opposite assertions inside one event still need separate rows.
                suffix = "|negative" if negated and (key, False) in unique else ""
                claim_id = hashlib.sha256(
                    f"claim:1|{event.event_id}|{key}{suffix}".encode()
                ).hexdigest()
                subject = next(
                    (d.argument for d in thought.dependencies if d.role == "subject"), None
                )
                if subject is None and thought_being_enabled():
                    # (being) no one does «холодно»: it is told of whom or where, and
                    # «окно можно открыть» of what may be opened
                    subject = next((d.argument for role in ("indirect_object", "location",
                                                            "predicate_complement",
                                                            "direct_object")
                                    for d in thought.dependencies if d.role == role), None)
                if subject is None:
                    continue
                subject_ref = argument_ref(subject)
                kind = source_kind(event)
                # World claims share an identity inside a server. Personal facts
                # keep their owner/channel, even if the subject is a concept.
                world = world_thought(thought)
                candidates = [] if kind == "corpus_form" else await (
                    await connection.execute(
                        "SELECT DISTINCT c.claim_id,c.thought_json FROM meaning_claims c "
                        "JOIN meaning_evidence x "
                        "ON c.claim_id=x.claim_id WHERE c.guild_id=? AND x.meaning_key=? "
                        "AND c.polarity=? AND c.source_kind=? AND c.scope=? AND c.modality_json=? "
                        "AND NOT EXISTS (SELECT 1 FROM meaning_supersedes s "
                        "WHERE s.previous_claim_id=c.claim_id) "
                        "AND (? OR (c.speaker_id=? AND c.channel_id=? AND c.subject_ref=?)) "
                        "AND c.time_start IS ? "
                        "AND c.time_end IS ?",
                        (
                            event.guild_id,
                            key,
                            -1 if thought.negated else 1,
                            "other_report" if world and kind != "corpus_form" else kind,
                            "world" if world else "private",
                            json.dumps([asdict(s) for s in thought.scopes], ensure_ascii=False),
                            int(world and kind != "corpus_form"),
                            event.actor_id,
                            event.channel_id,
                            subject_ref,
                            thought.semantic_time.start,
                            thought.semantic_time.end,
                        ),
                    )
                ).fetchall()
                existing = next((c for c in candidates
                    if (candidate := thought_from_data(json.loads(c["thought_json"])))
                    and world_thought(candidate) == world
                    and bound_participants(candidate) == bound_participants(thought)), None)
                if existing and kind != "corpus_form":
                    claim_id = existing[0]
                if kind != "corpus_form" and subject_ref != f"discord:user:{event.actor_id}":
                    kind = "other_report"
                unresolved = {
                    t.participant.ref
                    for t in structure.tokens
                    if t.participant
                    and not t.participant.resolved
                    and ":named:" not in t.participant.ref
                }
                unresolved.update(r.ref for _, r in structure.participants if not r.resolved)
                resolved = not any(
                    d.argument.head.participant_ref in unresolved
                    or d.argument.head.lemma
                    in {
                        "он",
                        "она",
                        "оно",
                        "они",
                        "это",
                        "недавно",
                        "тут",
                        "там",
                        "здесь",
                        "туда",
                        "сюда",
                    }
                    for d in thought.dependencies
                )
                start, end = thought.semantic_time.start, thought.semantic_time.end
                if not start and thought.semantic_time.tense == "present":
                    from debilgi.config import thought_holding_enabled

                    start = event.utc_timestamp.isoformat()
                    # (holding) how long what is told holds is read from people when asked, not
                    # fixed here: of oneself, of someone else and of a thing alike
                    end = None if thought_holding_enabled() else (
                        event.utc_timestamp + timedelta(hours=1)).isoformat()
                await connection.execute(
                    """INSERT OR IGNORE INTO meaning_claims 
                        (claim_id,source_event_id,guild_id,channel_id,speaker_id,subject_ref,predicate,polarity,
                        modality_json,source_kind,source_time,valid_from,valid_to,
                        confidence,resolved,parser_version,thought_json,correction_target,
                    is_correction) VALUES
                       (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        claim_id,
                        event.event_id,
                        event.guild_id,
                        event.channel_id,
                        event.actor_id,
                        subject_ref,
                        thought.predicate.lemma,
                        -1 if thought.negated else 1,
                        json.dumps([asdict(s) for s in thought.scopes], ensure_ascii=False),
                        kind,
                        event.utc_timestamp.isoformat(),
                        start,
                        end,
                        thought.confidence,
                        int(resolved),
                        thought.parser_version,
                        json.dumps(identity_graph(thought), ensure_ascii=False),
                        structure.corrections[0].target_event_id if structure.corrections else None,
                        int(bool(structure.corrections)),
                    ),
                )
                if existing and end and thought_parts_enabled():
                    # told again, it holds from now on as long as if it were told for the first time
                    await connection.execute(
                        "UPDATE meaning_claims SET valid_to = ? WHERE claim_id = ? "
                        "AND valid_to IS NOT NULL AND valid_to < ?", (end, claim_id, end))
                await connection.executemany(
                    "INSERT OR IGNORE INTO meaning_arguments VALUES (?, ?, ?, ?, ?)",
                    (
                        (
                            claim_id,
                            i,
                            d.role,
                            argument_ref(d.argument),
                            json.dumps(asdict(d.argument), ensure_ascii=False),
                        )
                        for i, d in enumerate(thought.dependencies)
                    ),
                )
                sources = tuple(dict.fromkeys((event.event_id, *thought.evidence)))
                if dialogue and prefix is None:
                    sources = tuple(dict.fromkeys((*sources, dialogue["question_event_id"])))
                # Only a message the store holds is a source: a thought's evidence can also hold
                # marks of how it was said («guess», «hedge:наверное») or a message that was never
                # stored, and those are no event to point to.
                stored = []
                for source in sources:
                    if source == event.event_id or await (await connection.execute(
                            "SELECT 1 FROM events WHERE event_id=?", (source,))).fetchone():
                        stored.append(source)
                sources = tuple(stored)
                await connection.executemany(
                    "INSERT OR IGNORE INTO meaning_evidence "
                    "(claim_id,source_event_id,source_key,meaning_key,guild_id,actor_id,"
                    "observed_at,polarity) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        (
                            claim_id,
                            source,
                            "event",
                            key,
                            event.guild_id,
                            event.actor_id if source == event.event_id else None,
                            event.utc_timestamp.isoformat() if source == event.event_id else None,
                            -1 if thought.negated else 1,
                        )
                        for source in sources
                    ),
                )
                await self._link_updates(connection, event, subject_ref, thought.predicate.lemma)
            if _takes_back(event) or await self._takes_back_as_people(connection, event):
                await self._take_back_last(connection, event)
            else:
                await self._return_to_earlier(connection, event)
            cursor = await connection.execute(
                "SELECT DISTINCT meaning_key FROM meaning_evidence "
                "WHERE source_event_id=? AND voter=1",
                (event.event_id,))
            for row in await cursor.fetchall():
                await self._materialize_support(connection, event.guild_id, row[0])
            await connection.execute(
                "INSERT OR IGNORE INTO meaning_claim_projections VALUES (?, ?)",
                (event.event_id, SCHEMA_VERSION),
            )

    async def _take_back_last(self, connection, event: Event) -> None:
        """(``DEBILGI_THOUGHT_DISPUTE``) «Да шучу я»: what the person last said as so, in their
        latest line before this one that said something (a question between says nothing), stops
        holding from now; what this line says itself stays."""
        cursor = await connection.execute(
            """SELECT source_event_id AS event_id FROM meaning_claims
               WHERE guild_id IS ? AND channel_id = ? AND speaker_id = ? AND source_time < ?
               AND source_kind IN ('self_report', 'other_report') AND source_event_id != ?
               ORDER BY source_time DESC, source_event_id DESC LIMIT 1""",
            (event.guild_id, event.channel_id, event.actor_id,
             event.utc_timestamp.isoformat(), event.event_id),
        )
        before = await cursor.fetchone()
        if before is None:
            return
        now = event.utc_timestamp.isoformat()
        await connection.execute(
            """UPDATE meaning_claims SET valid_to = ? WHERE source_event_id = ?
               AND speaker_id = ? AND source_kind IN ('self_report', 'other_report')
               AND (valid_to IS NULL OR valid_to > ?)""",
            (now, before["event_id"], event.actor_id, now),
        )

    async def _takes_back_as_people(self, connection, event: Event) -> bool:
        """(``DEBILGI_THOUGHT_DISPUTE``) «прикалываюсь» said alone takes back the line before, once
        two people of this server were seen to go back on a change with that verb («да
        прикалываюсь, казань)», see ``_return_to_earlier``). Read from their records, not from
        any list; one person is one voice."""
        from debilgi.config import thought_dispute_enabled, thought_revision_enabled

        if not (thought_dispute_enabled() or thought_revision_enabled()) or (
                event.guild_id is None):
            return False
        verbs = await self._going_back_verbs(connection, event)
        if not any(t.lemma in verbs for t in event.meaning.tokens if t.part_of_speech == "verb"):
            return False  # read the line again only when such a verb is in it
        own = [t for t in read_thoughts(_written(event) or event.meaning, perspective="user")
               if t.clause_kind == "statement" and not t.negated and _of_speaker(t)
               and not any(d.role in {"direct_object", "action_complement"} or (
                   d.argument.preposition is not None and d.role != "subject")
                   for d in t.dependencies)]
        return any(t.predicate.lemma in verbs for t in own)

    async def _going_back_verbs(self, connection, event: Event) -> frozenset[str]:
        """The verbs people of this server wrapped a word given back in: a line by the person
        right after their line that changed a place they told of themselves, naming the word it
        had before as that verb's bare object. A verb counts once two people did so."""
        cursor = await connection.execute(
            """SELECT speaker_id, predicate, thought_json, source_event_id, source_time
               FROM meaning_claims WHERE guild_id = ? AND source_kind = 'self_report'
               AND polarity = 1 AND source_time < ?
               ORDER BY speaker_id, source_time, source_event_id LIMIT 4096""",
            (event.guild_id, event.utc_timestamp.isoformat()))
        rows = [(r["speaker_id"], r["predicate"], thought_from_data(json.loads(r["thought_json"])),
                 r["source_event_id"]) for r in await cursor.fetchall()]
        people: dict[str, set] = {}
        for i, (speaker, verb, thought, source) in enumerate(rows):
            given = {d.argument.head.lemma for d in thought.dependencies
                     if d.role == "direct_object" and d.argument.preposition is None}
            if not given:
                continue
            before = [r for r in rows[:i] if r[0] == speaker and r[3] != source]
            if not before:
                continue
            last_source = before[-1][3]
            for _, place, last, _ in (r for r in before if r[3] == last_source):
                for d in last.dependencies:
                    if d.role == "subject" or place == verb:
                        continue
                    earlier = [e.argument.head.lemma for _, p2, t2, s2 in before
                               if s2 != last_source and p2 == place
                               for e in t2.dependencies if e.role == d.role]
                    if earlier and earlier[-1] != d.argument.head.lemma and earlier[-1] in given:
                        people.setdefault(verb, set()).add(speaker)
        return frozenset(v for v, who in people.items() if len(who) >= 2)

    async def _return_to_earlier(self, connection, event: Event) -> None:
        """(``DEBILGI_THOUGHT_DISPUTE``) «да прикалываюсь, казань)» after «я из Казани», «не, я с
        Уфы»: the person names again what they said of a place before their latest line changed
        it, in a line that says nothing of that place itself. They go back on the change: the
        latest word stops holding and the earlier one holds again. Whatever verb they wrap it
        in («прикалываюсь», «угораю») is theirs; it is not looked up in any list."""
        from debilgi.config import thought_dispute_enabled

        if not thought_dispute_enabled() or event.actor_id is None:
            return
        tokens = event.meaning.tokens
        # named bare, as a word given back («казань)»), not placed by a preposition into another
        # thought («я в Москве гулял» tells of a walk, it goes back on nothing)
        named = {t.lemma for i, t in enumerate(tokens) if t.part_of_speech in {"noun", "adjective"}
                 and not (i and tokens[i - 1].part_of_speech == "preposition")}
        if not named or not any(t.part_of_speech == "verb" and dict(t.grammatical_features).get(
                "person") == "first" for t in tokens):
            return
        cursor = await connection.execute(
            """SELECT source_event_id FROM meaning_claims
               WHERE guild_id IS ? AND channel_id = ? AND speaker_id = ? AND source_time < ?
               AND source_kind = 'self_report' AND source_event_id != ?
               ORDER BY source_time DESC, source_event_id DESC LIMIT 1""",
            (event.guild_id, event.channel_id, event.actor_id,
             event.utc_timestamp.isoformat(), event.event_id))
        latest = await cursor.fetchone()
        if latest is None:
            return
        cursor = await connection.execute(
            """SELECT * FROM meaning_claims WHERE guild_id IS ? AND channel_id = ?
               AND speaker_id = ? AND source_kind = 'self_report' AND polarity = 1
               AND source_time < ? ORDER BY source_time DESC, source_event_id DESC LIMIT 256""",
            (event.guild_id, event.channel_id, event.actor_id, event.utc_timestamp.isoformat()))
        rows = list(await cursor.fetchall())
        here = {(r["predicate"], d.role) for r in rows if r["source_event_id"] == event.event_id
                for d in thought_from_data(json.loads(r["thought_json"])).dependencies}
        now = event.utc_timestamp.isoformat()
        for last in (r for r in rows if r["source_event_id"] == latest["source_event_id"]):
            for d in thought_from_data(json.loads(last["thought_json"])).dependencies:
                if d.role == "subject" or (last["predicate"], d.role) in here:
                    continue
                earlier = next((
                    r for r in rows if r["source_time"] < last["source_time"]
                    and r["predicate"] == last["predicate"]
                    and any(e.role == d.role and e.argument.head.lemma != d.argument.head.lemma
                            for e in thought_from_data(json.loads(r["thought_json"])).dependencies)
                ), None)
                if earlier is None:
                    continue
                before = next(e.argument.head.lemma for e in thought_from_data(
                    json.loads(earlier["thought_json"])).dependencies if e.role == d.role)
                if before not in named:
                    continue
                await connection.execute(
                    "UPDATE meaning_claims SET valid_to = ? WHERE claim_id = ?",
                    (now, last["claim_id"]))
                await connection.execute(
                    "UPDATE meaning_claims SET valid_to = NULL WHERE claim_id = ?",
                    (earlier["claim_id"],))
                await connection.execute(
                    "DELETE FROM meaning_supersedes WHERE claim_id = ? AND previous_claim_id = ?",
                    (last["claim_id"], earlier["claim_id"]))

    async def _link_updates(self, connection, event: Event, subject: str, predicate: str) -> None:
        """Reconcile a topic chronologically, even when replay arrives out of order."""
        from debilgi.config import thought_revision_enabled

        named = subject.split(":named:", 1)[1] if ":named:" in subject else None
        if named is not None and thought_revision_enabled():
            # «Коля живёт в Омске» … «нет, Коля живёт в Томске»: a person named by name gets a
            # referent of each message, so one speaker's word about the same name in the same
            # channel is taken as about the same person, and a later word of theirs can put an
            # earlier one right (``DEBILGI_THOUGHT_REVISION``; off: only the same referent)
            cursor = await connection.execute(
                """SELECT * FROM meaning_claims WHERE guild_id = ? AND channel_id = ?
                   AND speaker_id = ? AND predicate = ?
                   AND (subject_ref = ? OR subject_ref LIKE ? ESCAPE '\\')
                   ORDER BY source_time, source_event_id, claim_id""",
                (event.guild_id, event.channel_id, event.actor_id, predicate, subject,
                 "%:named:" + named.replace("\\", "\\\\").replace("%", "\\%")
                 .replace("_", "\\_")),
            )
        else:
            cursor = await connection.execute(
                """SELECT * FROM meaning_claims WHERE guild_id = ? AND channel_id = ?
                   AND speaker_id = ? AND subject_ref = ? AND predicate = ?
                   ORDER BY source_time, source_event_id, claim_id""",
                (event.guild_id, event.channel_id, event.actor_id, subject, predicate),
            )
        rows = list(await cursor.fetchall())
        single = (await self._held_one_on(connection, event)
                  if thought_revision_enabled() and rows else frozenset())
        for index, current in enumerate(rows):
            await connection.execute(
                "DELETE FROM meaning_supersedes WHERE claim_id = ?", (current["claim_id"],)
            )
            thought = thought_from_data(json.loads(current["thought_json"]))
            candidates = []
            for previous in rows[:index]:
                if previous["source_event_id"] == current["source_event_id"]:
                    continue
                if current["subject_ref"].startswith("concept:"):
                    cursor = await connection.execute(
                        "SELECT COUNT(DISTINCT actor_id) FROM meaning_evidence WHERE claim_id=?",
                        (previous["claim_id"],),
                    )
                    if (await cursor.fetchone())[0] >= 2:
                        continue
                older = thought_from_data(json.loads(previous["thought_json"]))
                if thought.semantic_time.tense != older.semantic_time.tense or tuple(
                    s.operator for s in thought.scopes if s.operator != "negation"
                ) != tuple(s.operator for s in older.scopes if s.operator != "negation"):
                    continue
                if (
                    current["valid_from"]
                    and previous["valid_to"]
                    and current["valid_from"] >= previous["valid_to"]
                    or previous["valid_from"]
                    and current["valid_to"]
                    and previous["valid_from"] >= current["valid_to"]
                ):
                    continue
                if current["is_correction"] or (
                    proposition_key(thought, signed=False) == proposition_key(older, signed=False)
                    and thought.negated != older.negated
                ) or (single and _moved_in_held_one(thought, older, single)):
                    candidates.append(previous)
            target = current["correction_target"]
            explicit = [p for p in candidates if p["source_event_id"] == target]
            if target and not explicit:
                # Replying to an actual human fact must not replace a different one.
                cursor = await connection.execute(
                    "SELECT payload_json FROM events WHERE event_id = ?", (target,)
                )
                target_event = await cursor.fetchone()
                if target_event and not json.loads(target_event["payload_json"]).get(
                    "author_is_bot"
                ):
                    candidates = []
            selected = explicit or candidates[-1:]
            await connection.executemany(
                "INSERT OR IGNORE INTO meaning_supersedes VALUES (?, ?)",
                ((current["claim_id"], p["claim_id"]) for p in selected),
            )

    async def record_agent_activity(
        self,
        event: Event,
        *,
        source_key: str,
        operation: str,
        thought,
        occurred_at: datetime,
        status: str = "completed",
        receipt_id: int | None = None,
    ) -> None:
        """Project an operational source, never a generated assertion about itself.

        Callers supply a receipt/completion, not prepared text or a desired goal.
        The raw event anchors provenance; source_key identifies the actual operation.
        """
        bot_id = event.payload.get("bot_user_id")
        if not isinstance(bot_id, int) or source_kind(event) == "corpus_form":
            return
        agent = f"discord:agent:{bot_id}"
        activity_id = hashlib.sha256(f"activity:1|{agent}|{source_key}".encode()).hexdigest()
        claim_id = f"activity:{activity_id}:{status}"
        start = occurred_at.astimezone(UTC)
        end = start + (timedelta(minutes=1) if status == "active" else timedelta(microseconds=1))
        thought = replace(
            thought,
            dependencies=tuple(
                replace(
                    d,
                    argument=replace(
                        d.argument,
                        head=replace(
                            d.argument.head,
                            participant_ref=agent,
                        ),
                    ),
                )
                if d.role == "subject"
                else d
                for d in thought.dependencies
            ),
            source_event_id=event.event_id,
            predicate=replace(
                thought.predicate,
                features=(
                    (("tense", "present"), ("person", "first"), ("number", "singular"))
                    if status == "active"
                    else (("tense", "past"), ("gender", "masculine"))
                ),
            ),
            semantic_time=SemanticTime(tense="present" if status == "active" else "past"),
            evidence=(source_key,),
        )
        # Identity is persistent configuration, not a completed autobiographical action.
        if operation == "identity":
            end = None
            thought = replace(
                thought,
                semantic_time=SemanticTime(tense="present"),
                predicate=replace(thought.predicate, features=(("tense", "present"),)),
            )
        stamp = start.isoformat()
        until = end.isoformat() if end else None
        from debilgi.language.lexicon import LexiconService

        canon = await LexiconService.for_meaning(self._database).canonical_lemmas(event.guild_id)
        semantic_key = meaning_key(thought, canon)
        async with self._database.transaction() as connection:
            cursor = await connection.execute(
                "SELECT status FROM agent_activities WHERE activity_id = ?",
                (activity_id,),
            )
            prior = await cursor.fetchone()
            if prior and prior["status"] == "completed":
                return
            # A status transition replaces the active claim, retaining its proof/history.
            await connection.execute(
                """UPDATE meaning_claims SET valid_to = ? WHERE claim_id IN
                   (SELECT claim_id FROM agent_activities WHERE activity_id = ?)
                   AND ? = 'completed' AND valid_to > ?""",
                (stamp, activity_id, status, stamp),
            )
            await connection.execute(
                """INSERT OR IGNORE INTO meaning_claims 
                    (claim_id,source_event_id,guild_id,channel_id,speaker_id,subject_ref,predicate,polarity,
                    modality_json,source_kind,source_time,valid_from,valid_to,
                    confidence,resolved,parser_version,thought_json,correction_target,
                    is_correction) VALUES
                   (?, ?, ?, ?, ?, ?, ?, 1, '[]', 'agent_observed', ?, ?, ?, 1, 1,
                    'activity:1', ?, NULL, 0)""",
                (
                    claim_id,
                    event.event_id,
                    event.guild_id,
                    event.channel_id,
                    event.actor_id,
                    agent,
                    thought.predicate.lemma,
                    stamp,
                    stamp,
                    until,
                    json.dumps(identity_graph(thought), ensure_ascii=False),
                ),
            )
            if status == "active":
                await connection.execute(
                    """UPDATE meaning_claims SET source_time = ?, valid_from = ?, valid_to = ?
                       WHERE claim_id = ? AND source_time < ?""",
                    (stamp, stamp, until, claim_id, stamp),
                )
            await connection.executemany(
                "INSERT OR IGNORE INTO meaning_arguments VALUES (?, ?, ?, ?, ?)",
                (
                    (
                        claim_id,
                        i,
                        d.role,
                        argument_ref(d.argument),
                        json.dumps(asdict(d.argument), ensure_ascii=False),
                    )
                    for i, d in enumerate(thought.dependencies)
                ),
            )
            await connection.execute(
                "INSERT OR IGNORE INTO meaning_evidence "
                "(claim_id,source_event_id,source_key,meaning_key,guild_id,actor_id,observed_at,"
                "polarity) VALUES (?,?,?,?,?,NULL,?,1)",
                (claim_id, event.event_id, source_key, semantic_key, event.guild_id, stamp),
            )
            await connection.execute(
                """INSERT INTO agent_activities VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(activity_id) DO UPDATE SET status = excluded.status,
                   completed_at = excluded.completed_at, claim_id = excluded.claim_id
                   WHERE agent_activities.status != 'completed'""",
                (
                    activity_id,
                    agent,
                    event.event_id,
                    source_key,
                    operation,
                    status,
                    stamp,
                    stamp if status == "completed" else None,
                    receipt_id,
                    claim_id,
                ),
            )

    async def _agent_source_rows(self, event: Event):
        """Keyset batches cover older sources too, without traversing derived claims."""
        cursor = (event.utc_timestamp.isoformat(), "\uffff")
        while True:
            rows = await self._database.fetchall(
                """SELECT e.* FROM events e WHERE e.guild_id = ? AND e.channel_id = ?
                   AND (e.occurred_at, e.event_id) < (?, ?) AND e.source NOT LIKE '%corpus%'
                   AND e.source NOT LIKE 'seed:%' AND e.actor_id != ?
                   ORDER BY e.occurred_at DESC, e.event_id DESC LIMIT 512""",
                (event.guild_id, event.channel_id, *cursor, event.payload["bot_user_id"]),
            )
            if not rows:
                return
            for row in rows:
                yield row
            cursor = (rows[-1]["occurred_at"], rows[-1]["event_id"])

    async def project_agent_sources(self, event: Event) -> None:
        """Bounded reconciliation of existing operational records, safe after restart.

        Corpus input still teaches language but supplies no own experience. Never
        traverse claims as projection sources: derived self reports cannot recurse.
        """
        if (
            not isinstance(event.payload.get("bot_user_id"), int)
            or source_kind(event) == "corpus_form"
        ):
            return
        async for row in self._agent_source_rows(event):
            source = EventRepository._from_row(row)
            if source.payload.get("author_is_bot"):
                continue
            # Historical sources without an explicit runtime identity stay unknown.
            if source.payload.get("bot_user_id") != event.payload["bot_user_id"]:
                continue
            sources = []
            processed = await self._database.fetchone(
                "SELECT * FROM event_processing WHERE event_id = ? AND status = 'processed'",
                (source.event_id,),
            )
            if processed and processed["completed_at"]:
                sources.append(
                    (
                        f"event_processing:{source.event_id}",
                        "process",
                        "обработать",
                        "сообщение",
                        processed["completed_at"],
                        "completed",
                        None,
                    )
                )
            work = await self._database.fetchone(
                "SELECT * FROM continuous_cognition_work_items WHERE source_event_id = ?",
                (source.event_id,),
            )
            if work and work["status"] in {"queued", "failed"}:
                # Retries and failures end a previously observed running interval.
                async with self._database.transaction() as connection:
                    await connection.execute(
                        """UPDATE meaning_claims SET valid_to = MIN(valid_to, ?)
                           WHERE claim_id IN (SELECT claim_id FROM agent_activities
                           WHERE source_key = ? AND status = 'active')""",
                        (work["updated_at"], f"continuous_cognition_work_items:{work['work_id']}"),
                    )
                    await connection.execute(
                        """UPDATE agent_activities SET status = ? WHERE source_key = ?
                           AND status = 'active'""",
                        (work["status"], f"continuous_cognition_work_items:{work['work_id']}"),
                    )
            if work and work["status"] in {"processing", "completed"}:
                active = work["status"] == "processing"
                stamp = work["updated_at"] if active else work["completed_at"]
                if stamp:
                    sources.append(
                        (
                            f"continuous_cognition_work_items:{work['work_id']}",
                            "work",
                            "обрабатывать" if active else "обработать",
                            "сообщение",
                            stamp,
                            "active" if active else "completed",
                            None,
                        )
                    )
            deliveries = await self._database.fetchall(
                """SELECT response_message_id, sent_at FROM reply_delivery_jobs
                   WHERE event_id = ? AND status IN ('sent', 'completed')
                     AND response_message_id IS NOT NULL AND sent_at IS NOT NULL
                   UNION SELECT response_message_id, sent_at FROM language_meaning_intentions
                   WHERE prompt_event_id = ? AND status IN ('sent', 'observed')
                     AND response_message_id IS NOT NULL AND sent_at IS NOT NULL""",
                (source.event_id, source.event_id),
            )
            for delivery in deliveries:
                sources.append(
                    (
                        f"receipt:{source.channel_id}:{delivery['response_message_id']}",
                        "send",
                        "отправить",
                        "сообщение",
                        delivery["sent_at"],
                        "completed",
                        delivery["response_message_id"],
                    )
                )
            queries = await self._database.fetchall(
                """SELECT q.*, k.title FROM knowledge_queries q LEFT JOIN knowledge_concepts k
                   USING (concept_id) WHERE q.event_id = ? AND q.completed_at IS NOT NULL
                   AND q.status IN ('resolved', 'cached', 'no_result')""",
                (source.event_id,),
            )
            for q in queries:
                sources.append(
                    (
                        f"knowledge_queries:{q['query_id']}:search",
                        "search",
                        "искать",
                        q["query_text"],
                        q["completed_at"],
                        "completed",
                        None,
                    )
                )
                if q["title"] and q["status"] in {"resolved", "cached"}:
                    # An extract proves receiving a source, never reading a whole book.
                    sources.append(
                        (
                            f"knowledge_queries:{q['query_id']}:receive",
                            "receive",
                            "получить",
                            q["title"],
                            q["completed_at"],
                            "completed",
                            None,
                        )
                    )
            lessons = await self._database.fetchall(
                """SELECT l.lesson_id, v.input_hash, v.observed_at FROM
                   language_semantic_lesson_evidence v JOIN language_semantic_lessons l
                   USING (lesson_id) JOIN language_semantic_consultations c
                   ON c.input_hash = v.input_hash AND c.guild_id = l.guild_id
                   WHERE c.event_id = ? AND l.status = 'active' AND c.status = 'confirmed'
                   UNION SELECT l.lesson_id, v.input_hash, v.observed_at FROM
                   language_semantic_lesson_evidence v JOIN language_semantic_lessons l
                   USING (lesson_id) WHERE v.source_event_id = ? AND l.status = 'active'""",
                (source.event_id, source.event_id),
            )
            for lesson in lessons:
                sources.append(
                    (
                        f"lesson:{lesson['lesson_id']}:{lesson['input_hash']}",
                        "learn",
                        "изучить",
                        "конструкция",
                        lesson["observed_at"],
                        "completed",
                        None,
                    )
                )
            for key, operation, predicate, target, stamp, status, receipt in sources:
                when = datetime.fromisoformat(stamp)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=UTC)
                if when > event.utc_timestamp:
                    continue
                await self.record_agent_activity(
                    source,
                    source_key=key,
                    operation=operation,
                    thought=activity_thought(predicate, target),
                    occurred_at=when,
                    status=status,
                    receipt_id=receipt,
                )
        from debilgi.language.entities import identity_thought

        identity = identity_thought("как тебя зовут?", event.payload)
        if identity and event.payload["bot_identity"].get("id") == event.payload["bot_user_id"]:
            record = event.payload["bot_identity"]
            name = identity.dependencies[-1].argument.head.lemma
            agent = f"discord:agent:{record['id']}"
            stamp = event.utc_timestamp.isoformat()
            prior = await self._database.fetchone(
                """SELECT thought_json FROM meaning_claims WHERE subject_ref = ?
                   AND predicate = 'называться' AND source_kind = 'agent_observed'
                   AND guild_id = ? AND channel_id = ?
                   AND source_time <= ? ORDER BY source_time DESC LIMIT 1""",
                (agent, event.guild_id, event.channel_id, stamp),
            )
            if (
                prior
                and thought_from_data(json.loads(prior["thought_json"]))
                .dependencies[-1]
                .argument.head.lemma
                == name
            ):
                return
            await self.record_agent_activity(
                event,
                source_key=f"gateway_identity:{record['id']}:{event.event_id}",
                operation="identity",
                thought=identity,
                occurred_at=event.utc_timestamp,
            )
            await self._database.execute(
                """UPDATE meaning_claims SET valid_to = ? WHERE subject_ref = ?
                   AND predicate = 'называться' AND source_kind = 'agent_observed'
                   AND guild_id = ? AND channel_id = ?
                   AND source_time < ? AND (valid_to IS NULL OR valid_to > ?)""",
                (stamp, agent, event.guild_id, event.channel_id, stamp, stamp),
            )
            await self._database.execute(
                """UPDATE meaning_claims SET valid_to = (SELECT MIN(source_time)
                   FROM meaning_claims n WHERE n.subject_ref = ? AND n.predicate = 'называться'
                   AND n.guild_id = ? AND n.channel_id = ?
                   AND n.source_kind = 'agent_observed' AND n.source_time > ?)
                   WHERE source_event_id = ? AND predicate = 'называться'
                   AND source_kind = 'agent_observed'""",
                (agent, event.guild_id, event.channel_id, stamp, event.event_id),
            )

    async def retrieve_claims(
        self,
        event: Event,
        text: str | None = None,
        *,
        hypotheses=(),
        reconcile=True,
        current_prefix=None,
    ) -> Known | Unknown:
        query = query_from_event(event, text, timezone=self._timezone, hypotheses=hypotheses)
        if query.requested_attribute and query.predicate is None:
            # Resolve one elliptical slot against a receipt-backed bot turn;
            # never turn that question into a request for an arbitrary self fact.
            previous = next(
                (
                    e
                    for e in reversed(await self.recent_conversation(event))
                    if e.actor_id == event.payload.get("bot_user_id")
                    and e.target_id == event.actor_id
                ),
                None,
            )
            if previous is not None:
                thought = statement_thought(previous.meaning)
                if thought is not None:
                    query = replace(
                        query,
                        predicate=thought.predicate.lemma,
                        arguments=(("subject", f"discord:agent:{previous.actor_id}"),),
                    )
        if reconcile and self_query(query):
            await self.project_agent_sources(event)
        result = await self.query_claims(query, reconcile=reconcile, current_prefix=current_prefix)
        from debilgi.config import thought_scales_enabled

        if thought_scales_enabled() and isinstance(result, Known):
            from debilgi.language.scales import told_to

            answering = told_to(text or event.meaning.text, result.claims)
            if answering is not None and len(answering) < len(result.claims):
                # («Сумма счёта больше суммы договора?» is not answered by the one sum alone)
                result = replace(result, claims=answering) if answering else Unknown(
                    query, reports=result.reports)
        from debilgi.config import thought_being_enabled

        if thought_being_enabled() and isinstance(result, Known):
            from debilgi.language.being import told_to as told_of_being

            answering = told_of_being(text or event.meaning.text, result.claims)
            if answering is not None and len(answering) < len(result.claims):
                # («Где ваза?»: where it was told to be last)
                result = replace(result, claims=answering) if answering else Unknown(
                    query, reports=result.reports)
        if isinstance(result, Known) and not self_query(query):
            asked = _written(event) if text is None or text == event.meaning.text else text
            answering = to_the_point(asked, query, result.claims)
            if answering is not None and len(answering) < len(result.claims):
                result = replace(result, claims=answering) if answering else Unknown(
                    query, reports=result.reports)
        if not self_query(query):
            checked = await self._own_action_check(event, text, query, reconcile=reconcile)
            if checked is not None:
                return checked
        return result

    async def _own_action_check(
        self, event: Event, text: str | None, query, *, reconcile=True
    ) -> Known | None:
        """«Ты же X»: an addressed statement whose subject is the addressee is checked against
        the agent's own observed actions (the same records «ты X?» reads).

        Only a match is returned (the statement is then a Known fact about itself); no record,
        a negated statement or any other shape leaves the ordinary result untouched, because
        the journal of own actions is not a proof of absence.
        """
        structure = event.meaning
        if text is not None and text != structure.text:
            structure = replace(event, payload={**event.payload, "content": text}).meaning
        bot_id = event.payload.get("bot_user_id")
        addressed = bool(event.payload.get("bot_mentioned")) or (
            isinstance(bot_id, int)
            and bot_id in {event.target_id, event.payload.get("reply_to_author_id")}
        )
        if not addressed or not isinstance(bot_id, int) or len(structure.clauses) != 1:
            return None
        clause = structure.clauses[0]
        if (
            clause.clause_kind != "statement"
            or clause.negated
            or clause.predicate_index is None
            or structure.tokens[clause.predicate_index].part_of_speech != "verb"
        ):
            return None
        subjects = [structure.tokens[i] for i in clause.subject_indices]
        addressee_subject = (
            len(subjects) == 1
            and person_cell(subjects[0].lemma) is not None
            and person_cell(subjects[0].lemma)[:2] in {("second", "singular"), ("second", "plural")}
            or not subjects
            and clause.implicit_subject == "addressee"
        )
        if not addressee_subject or not query.predicate:
            return None
        own = replace(
            query,
            arguments=(
                *((r, v) for r, v in query.arguments if r != "subject"),
                ("subject", f"discord:agent:{bot_id}"),
            ),
        )
        if reconcile:
            await self.project_agent_sources(event)
        found = await self.query_claims(own, reconcile=reconcile)
        return found if isinstance(found, Known) else None

    async def place_holding(self, guild_id: int, snapshot: str) -> dict[tuple, float]:
        """(``DEBILGI_THOUGHT_HOLDING``) How long people of this server keep a place of what they
        say of themselves: (verb, role) → seconds, the middle of the times after which people
        put another thing there («я дома», later «я на работе»). Only places at least two
        people were seen to change; a «нет, …» puts a word right, it is no change of the world.
        A place no two people changed has no span: it holds until the person says otherwise."""
        rows = await self._database.fetchall(
            """SELECT speaker_id, predicate, thought_json, valid_from FROM meaning_claims
               WHERE guild_id = ? AND source_kind = 'self_report' AND polarity = 1
                 AND is_correction = 0 AND valid_from IS NOT NULL AND valid_from < ?
               ORDER BY valid_from LIMIT 4096""",
            (guild_id, snapshot),
        )
        last: dict = {}
        changes: dict = {}
        for row in rows:
            thought = thought_from_data(json.loads(row["thought_json"]))
            if thought.semantic_time.tense != "present":
                continue
            for d in thought.dependencies:
                if d.role == "subject":
                    continue
                key = (row["predicate"], d.role)
                before = last.get((row["speaker_id"], key))
                if before is not None and before[1] != d.argument.head.lemma:
                    span = (datetime.fromisoformat(row["valid_from"])
                            - datetime.fromisoformat(before[0])).total_seconds()
                    changes.setdefault(key, []).append((row["speaker_id"], span))
                last[(row["speaker_id"], key)] = (row["valid_from"], d.argument.head.lemma)
        holding = {}
        for key, seen in changes.items():
            if len({speaker for speaker, _ in seen}) >= 2:
                spans = sorted(span for _, span in seen)
                holding[key] = spans[len(spans) // 2]
        return holding

    async def query_claims(self, query: ClaimQuery, *, reconcile=True,
                           current_prefix=None) -> Known | Unknown:
        """A scoped structural query. Empty results are never negative assertions."""
        if reconcile and not getattr(self._database, "_meaning_evidence_ready", False):
            await self.reindex_evidence()
            self._database._meaning_evidence_ready = True
        if (
            query.channel_id is None
            or query.speaker_id is None
            or not (query.predicate or query.arguments)
            # A bare participant is not a request for everything ever done by
            # that participant. An explicit predicate-parent action query is.
            or self_query(query)
            and not (
                query.predicate
                or query.predicate_parent
                or any(role != "subject" for role, _ in query.arguments)
            )
        ):
            return Unknown(query)
        clauses = [
            "c.guild_id = ?",
            "c.source_kind IN ('self_report','other_report','agent_observed')",
            "(c.channel_id = ? OR (c.subject_ref LIKE 'concept:%' AND NOT EXISTS "
            "(SELECT 1 FROM meaning_arguments a WHERE a.claim_id=c.claim_id "
            "AND a.ref NOT LIKE 'concept:%')))",
            "(c.speaker_id = ? OR (c.source_kind = 'agent_observed' AND ?) OR "
            "(c.subject_ref LIKE 'concept:%' AND NOT EXISTS (SELECT 1 FROM meaning_arguments a "
            "WHERE a.claim_id=c.claim_id AND a.ref NOT LIKE 'concept:%')))",
            "(c.source_time < ? OR (c.predicate = 'называться' AND c.source_time = ?))",
            "(c.source_event_id != ? OR c.predicate = 'называться')",
        ]
        params = [
            query.guild_id,
            query.channel_id,
            query.speaker_id,
            int(self_query(query)),
            query.snapshot_at,
            query.snapshot_at,
            query.exclude_event_id,
        ]
        if self_query(query):
            current_prefix = None
        if current_prefix is not None:
            # A scope receipt is accepted only for the real current event;
            # exact raw source custody is checked on each admitted row below.
            if current_prefix.source_event_id != query.exclude_event_id:
                current_prefix = None
            else:
                clauses[-2] = "(c.source_time < ? OR c.source_time = ?)"
                clauses[-1] = "(c.source_event_id != ? OR c.source_time = ?)"
                params.append(query.snapshot_at)
        if self_query(query):
            clauses.append("c.source_kind = 'agent_observed'")
        from debilgi.language.lexicon import LexiconService

        canon = await LexiconService.for_meaning(self._database).canonical_lemmas(query.guild_id)

        def alternatives(word):
            canonical = canon.get(word, word)
            return sorted({word, canonical, *(w for w, c in canon.items() if c == canonical)})

        if query.predicate:
            words = alternatives(query.predicate)
            if self_query(query):
                # Own recorded actions are named in whichever aspect the operation used;
                # the asked verb in the other aspect is the same action (morphology decides).
                from debilgi.language.lexical_matching import aspect_pair

                own = await self._database.fetchall(
                    "SELECT DISTINCT predicate FROM meaning_claims "
                    "WHERE guild_id = ? AND source_kind = 'agent_observed'",
                    (query.guild_id,),
                )
                words = sorted(
                    {
                        *words,
                        *(
                            r["predicate"]
                            for r in own
                            if aspect_pair(query.predicate, r["predicate"])
                        ),
                    }
                )
            clauses.append("c.predicate IN (" + ",".join("?" for _ in words) + ")")
            params.extend(words)
        if not query.include_unresolved:
            clauses.append("c.resolved = 1")
        if not query.include_history:
            clauses.append("""NOT EXISTS (SELECT 1 FROM meaning_supersedes s
                JOIN meaning_claims n ON n.claim_id = s.claim_id
                WHERE s.previous_claim_id = c.claim_id AND n.source_time < ?)""")
            params.append(query.snapshot_at)
        for role, ref in query.arguments:
            refs = [ref]
            if ref.startswith("concept:"):
                refs = ["concept:" + w for w in alternatives(ref[8:])]
            clauses.append(
                "EXISTS (SELECT 1 FROM meaning_arguments a WHERE a.claim_id=c.claim_id "
                "AND (?='*' OR a.role=?) AND a.ref IN (" + ",".join("?" for _ in refs) + "))"
            )
            params.extend((role, role, *refs))
        if query.requested_role:
            clauses.append(
                "EXISTS (SELECT 1 FROM meaning_arguments a "
                "WHERE a.claim_id = c.claim_id "
                "AND a.role = ?)"
            )
            params.append(query.requested_role)
        if query.requested_role == "subject":
            # «Матч отменили» does not say who did it
            clauses.append("c.subject_ref != ?")
            params.append(f"concept:{UNNAMED}")
        if query.valid_from and query.valid_to:
            # An unspecified interval cannot prove a dated query.
            clauses.extend(("c.valid_from < ?", "c.valid_to > ?"))
            params.extend((query.valid_to, query.valid_from))
        rows = await self._database.fetchall(
            "SELECT c.*,e.source event_source," + _LINEAGE_PAYLOAD + ","
            "(SELECT operation FROM agent_activities a WHERE a.claim_id = c.claim_id) "
            "AS agent_operation FROM meaning_claims c JOIN events e ON e.event_id=c.source_event_id "
            "WHERE "
            + " AND ".join(clauses)
            + " ORDER BY c.source_time DESC, c.claim_id",
            params,
        )
        if current_prefix is not None:
            from debilgi.language.turn_scope import preceding_span

            row = await self._database.fetchone("SELECT * FROM events WHERE event_id=?",
                                                (query.exclude_event_id,))
            if row is None or preceding_span(EventRepository._from_row(row)) != current_prefix:
                # Invalid receipt must never relax the normal current-event cutoff.
                return await self.query_claims(query, reconcile=reconcile)
        claims = []
        reports = []
        seen_meanings = set()
        holding = None  # (holding) learned spans of places, read once per query
        children, rejected = {}, frozenset()
        if query.predicate_parent:
            from debilgi.language.interlocutor_intent import InterlocutorIntentRepository

            children, rejected = await InterlocutorIntentRepository(
                self._database
            ).predicate_children(query)
        for row in rows:
            thought = thought_from_data(json.loads(row["thought_json"]))
            if current_prefix is not None and row["source_event_id"] == query.exclude_event_id:
                if (row["source_time"] != query.snapshot_at
                        or row["speaker_id"] != query.speaker_id
                        or row["channel_id"] != query.channel_id
                        or row["source_kind"] not in {"self_report", "other_report"}
                        or thought.clause_kind != "statement"
                        or current_prefix.receipt not in thought.evidence):
                    continue
            elif current_prefix is not None and row["source_time"] >= query.snapshot_at:
                continue
            if row["subject_ref"].startswith("discord:user:") and row["subject_ref"] != (
                f"discord:user:{query.speaker_id}"
            ):
                continue
            from debilgi.personality.genome import DEBILGI_GENOME

            features = {
                "predicate:" + thought.predicate_class,
                "polarity:" + str(not thought.negated),
                *("role:" + d.role for d in thought.dependencies),
            }
            if DEBILGI_GENOME.protection_weight(features):
                continue
            if not holds_qualities(thought, query.qualities):
                continue  # «Красный фосфор ядовит?» is not answered by the white one
            key = meaning_key(thought, canon)
            world = world_thought(thought)
            provenance = json.loads(row["payload_json"]) if row["payload_json"] else {}
            invalid_origin = (row["source_kind"] != "agent_observed" and
                              non_observational_source(row["event_source"],
                                  provenance.get("observation_kind"),
                                  provenance.get("observation_root_id")))
            if invalid_origin and not world:
                continue
            if not world and row["speaker_id"] != query.speaker_id and not self_query(query):
                continue
            local_report = current_prefix is not None and (
                row["source_event_id"] == query.exclude_event_id)
            epistemic = "hypothesis" if local_report else "fact"
            evidence_weight = 1.0
            if world:
                support = await self.support(
                    query.guild_id,
                    key,
                    snapshot=query.snapshot_at,
                    exclude_event=query.exclude_event_id,
                    interval=(thought.semantic_time.start, thought.semantic_time.end),
                    public=True,
                )
                if invalid_origin and support.people < 2:
                    continue
                evidence_weight = support.weight / max(1, support.people)
                if support.conflicting_roots or support.supports and support.contradicts:
                    epistemic = "disputed"
                elif support.people < 2:
                    epistemic = "hypothesis"
                if local_report:
                    # The current source is one attributed premise, not an
                    # independent world observation proving its own question.
                    # Prior-only support must also agree in polarity, rather
                    # than promote a contradictory current report by count.
                    if (support.contradicts if row["polarity"] == 1 else support.supports):
                        epistemic = "disputed"
                    elif epistemic != "disputed":
                        epistemic = "hypothesis"
                    # Confidence in what the speaker reported is distinct
                    # from the independent-world witness support.
                    evidence_weight = 1.0
                if epistemic == "disputed" or (
                    row["speaker_id"] != query.speaker_id and epistemic != "fact"
                ):
                    # Keep it as an attributed hypothesis, never a fact premise.
                    epistemic = "disputed" if epistemic == "disputed" else "hypothesis"
            if row["source_kind"] != "agent_observed":
                scoped = (key, row["polarity"], bound_participants(thought))
                if scoped in seen_meanings:
                    continue
                seen_meanings.add(scoped)
            if query.requested_attribute and not any(
                d.role == query.requested_role
                and (
                    d.argument.modifiers
                    or d.argument.postmodifiers
                    or d.argument.head.entity_kind in {"named_entity", "proper_name"}
                )
                for d in thought.dependencies
            ):
                continue
            generalization = ()
            if query.predicate_parent:

                predicate = thought.predicate.lemma
                reading = DEFAULT_MORPHOLOGY.best(predicate)
                # A finite verb alone does not prove an executed action.
                # Intransitive states need a direct demonstrated query edge;
                # transitive patient frames supply a conservative language cue.
                if (
                    thought.negated
                    or thought.scopes
                    or thought.predicate_class == "modal"
                    or thought.semantic_time.tense == "future"
                    or predicate in rejected
                    or predicate in {"делать", "заниматься"}
                    or row["agent_operation"] == "identity"
                ):
                    continue
                morphological = bool(
                    reading
                    and reading.transitivity == "transitive"
                    and any(d.role == "direct_object" for d in thought.dependencies)
                )
                if not (
                    predicate in children or morphological or row["agent_operation"] is not None
                ):
                    continue
                generalization = (
                    f"predicate_parent:{predicate}:{query.predicate_parent}:depth=1",
                    *(
                        children.get(predicate)
                        or (
                            "morphology:transitive_patient"
                            if morphological
                            else f"agent_operation:{row['agent_operation']}",
                        )
                    ),
                )
            if query.tense and thought.semantic_time.tense != query.tense:
                continue
            if (
                not query.include_history
                and not query.valid_from
                and thought.semantic_time.tense == "present"
                and (
                    (row["valid_to"] and row["valid_to"] <= query.snapshot_at)
                    or (row["valid_from"] and row["valid_from"] > query.snapshot_at)
                )
            ):
                continue
            if (not query.include_history and not query.valid_from and not row["valid_to"]
                    and row["valid_from"] and thought.semantic_time.tense == "present"):
                from debilgi.config import thought_holding_enabled

                if thought_holding_enabled():
                    if holding is None:
                        holding = await self.place_holding(query.guild_id, query.snapshot_at)
                    spans = [holding[(row["predicate"], d.role)] for d in thought.dependencies
                             if (row["predicate"], d.role) in holding]
                    since = (datetime.fromisoformat(query.snapshot_at)
                             - datetime.fromisoformat(row["valid_from"])).total_seconds()
                    if spans and since > min(spans):
                        continue
                    if (not spans and since > 3600
                            and (":named:" in row["subject_ref"] or not world_thought(thought))
                            and row["subject_ref"] != f"discord:user:{query.speaker_id}"
                            and "guess" not in thought.evidence):
                        # «Петя спит», told yesterday of one person, not of a kind: nobody
                        # showed how long it holds, so that it still does is a guess, and is
                        # said as one
                        thought = replace(thought, evidence=(
                            *thought.evidence, "guess", "told_long_ago"))
            evidence = await self._database.fetchall(
                "SELECT DISTINCT x.source_event_id,x.actor_id,x.polarity,x.observed_at,x.voter,"
                "e.source," + _LINEAGE_PAYLOAD + ",e.actor_id event_actor_id,"
                "COALESCE((SELECT json_extract(payload_json,'$.observation_root_id') FROM events "
                "WHERE event_id=? AND guild_id=? AND "
                "json_type(payload_json,'$.observation_root_id')='text'),?) excluded_root "
                "FROM meaning_evidence x JOIN events e ON e.event_id=x.source_event_id "
                "WHERE x.claim_id=? ORDER BY x.source_event_id",
                (query.exclude_event_id, query.guild_id, query.exclude_event_id, row["claim_id"]),
            )
            source_event_id, speaker_id, source_time = (
                row["source_event_id"], row["speaker_id"], row["source_time"])
            source_ids = []
            for witness in evidence:
                metadata = json.loads(witness["payload_json"]) if witness["payload_json"] else {}
                if not non_observational_source(witness["source"], metadata.get("observation_kind"),
                                               metadata.get("observation_root_id")):
                    source_ids.append(witness["source_event_id"])
            if invalid_origin:
                # Legacy records may have coalesced later, genuine human reports
                # into a world claim first projected from a non-observation. Use
                # an admissible witness at this snapshot instead of reporting the
                # malformed historical projection itself as a direct observation.
                valid, _, _, conflicts = _human_observation_rows(
                    (w for w in evidence if w["voter"] and
                     w["actor_id"] == w["event_actor_id"] and
                     w["polarity"] == row["polarity"] and
                     w["observed_at"] < query.snapshot_at),
                    exclude_root=evidence[0]["excluded_root"] if evidence
                    else query.exclude_event_id,
                )
                if not valid or conflicts:
                    seen_meanings.discard(scoped)
                    continue
                representative = valid[-1]
                source_event_id, speaker_id, source_time = (
                    representative["source_event_id"], representative["actor_id"],
                    representative["observed_at"])
                source_ids = [w["source_event_id"] for w in valid]
                thought = replace(thought, source_event_id=source_event_id,
                                  evidence=tuple(source_ids))
            supersedes = await self._database.fetchall(
                "SELECT previous_claim_id FROM meaning_supersedes WHERE claim_id = ? "
                "ORDER BY previous_claim_id",
                (row["claim_id"],),
            )
            proof = MeaningProof(
                thought,
                tuple(dict.fromkeys(source_ids)),
                rule_ids=generalization,
                claim_ids=(row["claim_id"],),
            )
            claims.append(
                CanonicalClaim(
                    row["claim_id"],
                    row["subject_ref"],
                    row["predicate"],
                    row["polarity"],
                    row["source_kind"],
                    source_event_id,
                    speaker_id,
                    source_time,
                    row["valid_from"],
                    row["valid_to"],
                    row["confidence"] * evidence_weight,
                    thought,
                    proof,
                    tuple(r["previous_claim_id"] for r in supersedes),
                    epistemic,
                )
            )
        facts = []
        for claim in claims:
            if claim.epistemic_status == "disputed" or (
                claim.epistemic_status == "hypothesis" and claim.speaker_id != query.speaker_id
            ) or (current_prefix is not None and claim.source_event_id == query.exclude_event_id):
                reports.append(claim)
            else:
                facts.append(claim)
        return (
            Known(query, tuple(facts), reports=tuple(reports))
            if facts
            else Unknown(query, reports=tuple(reports))
        )

    async def learned_meanings(self, event: Event, *,
                               claim_receipts: list[CanonicalClaim] | None = None,
                               reconcile: bool = True,
                               current_prefix=None
                               ) -> tuple[MeaningRecord, ...]:
        if event.channel_id is None or event.actor_id is None:
            return ()
        from debilgi.config import thought_beliefs_enabled, thought_parts_enabled

        # (beliefs) a told thought someone holds is kept only as a record (its claim has no
        # content): such fact records come along, the held thought staying the holder's
        rows = await self._database.fetchall(
            """SELECT m.record_json, m.observed_at FROM language_meaning_records m
               JOIN events e ON e.event_id = m.source_event_id
               WHERE m.guild_id = ? AND m.channel_id = ? AND m.speaker_id = ?
                 AND m.source_event_id != ? AND m.observed_at < ?
                 AND (m.kind NOT IN ('fact', 'induced') OR (? AND m.kind = 'fact'
                      AND m.record_json LIKE '%"clause_kind": "content"%'))
                 AND e.source NOT LIKE '%corpus%' AND e.source NOT LIKE 'seed:%'
               ORDER BY m.observed_at DESC, m.meaning_id LIMIT 256""",
            (
                event.guild_id,
                event.channel_id,
                event.actor_id,
                event.event_id,
                event.utc_timestamp.isoformat(),
                int(thought_beliefs_enabled()),
            ),
        )
        result, times = [], {}
        captured = []
        for row in rows:
            record = meaning_from_data(json.loads(row["record_json"]))
            if record.kind == "cause" and thought_parts_enabled():
                # («Сегодня холодно, поэтому …»: the reason stays one when that day is over)
                record = replace(record, premises=tuple(map(_of_any_day, record.premises)),
                                 conclusions=tuple(map(_of_any_day, record.conclusions)))
            if not any(contextual(t) for t in (*record.premises, *record.conclusions)):
                result.append(record)
                times[record.meaning_id] = row["observed_at"]
        predicates = await self._database.fetchall(
            # (what others told before them of the world is one claim, theirs too: «Рыбы дышат
            # жабрами» said by two)
            """SELECT DISTINCT predicate FROM meaning_claims WHERE guild_id = ?
               AND channel_id = ? AND speaker_id = ? AND source_kind != 'corpus_form'
               UNION SELECT DISTINCT c.predicate FROM meaning_evidence x
               JOIN meaning_claims c ON c.claim_id = x.claim_id
               WHERE ? AND x.guild_id = ? AND x.actor_id = ? AND c.scope = 'world'""",
            (event.guild_id, event.channel_id, event.actor_id, int(thought_beliefs_enabled()),
             event.guild_id, event.actor_id),
        )
        for row in predicates:
            query = ClaimQuery(
                event.guild_id,
                event.channel_id,
                event.actor_id,
                event.utc_timestamp.isoformat(),
                event.event_id,
                row["predicate"],
                calendar_zone=getattr(self._timezone, "key", None),
            )
            found = await self.query_claims(query, reconcile=reconcile,
                                            current_prefix=current_prefix)
            local_reports = tuple(c for c in found.reports
                if current_prefix is not None and c.source_event_id == event.event_id
                and c.epistemic_status == "hypothesis")
            for claim in (*found.claims, *local_reports):
                if claim_receipts is not None:
                    captured.append(claim)
                result.append(
                    MeaningRecord(
                        claim.claim_id,
                        claim.source_event_id,
                        "",
                        "attributed_report" if claim in local_reports else "fact",
                        (),
                        (answer_thought(claim, query),),
                        (claim.claim_id,),
                    )
                )
                times[claim.claim_id] = claim.source_time
        from debilgi.config import thought_knowledge_enabled, thought_revision_enabled

        if thought_revision_enabled():
            result = await self._where_told(event, result)

        if thought_knowledge_enabled():
            # (knowledge) only what stands now: not what the person has since said otherwise
            # of, nor what came from a message they deleted
            from debilgi.language.generative_planner import standing_records

            deleted = await self._deleted_messages(event)
            # all they said of themselves, kept or expired: a state said an hour ago is no
            # longer known as now, but it was said after the cause it denies
            said = await self._database.fetchall(
                """SELECT thought_json, source_time, source_event_id FROM meaning_claims
                   WHERE guild_id = ? AND channel_id = ? AND speaker_id = ?
                     AND source_kind != 'corpus_form' AND source_time < ?
                   ORDER BY source_time DESC LIMIT 512""",
                (event.guild_id, event.channel_id, event.actor_id,
                 event.utc_timestamp.isoformat()))
            result = standing_records(
                tuple(result), times, deleted,
                tuple((r["source_time"], thought_from_data(json.loads(r["thought_json"])),
                       r["source_event_id"]) for r in said), event.actor_id)
        if claim_receipts is not None:
            # The same active proofs that survived standing/revision, not a second memory search.
            active = {i for r in result for i in r.claim_ids}
            claim_receipts.extend(c for c in captured if c.claim_id in active)
        return tuple(result)

    async def _where_told(self, event: Event, records: list) -> list:
        """The records with the message each was told in last and its place there: «Маша пошла в
        сад. Маша пошла в школу.» are told one after the other, and what was said again («Маша
        пошла в сад») is told anew."""
        claimed = [r.claim_ids[0] for r in records if r.claim_ids]
        if not claimed:
            return records
        marks = ",".join("?" * len(claimed))
        last = {row["claim_id"]: (row["source_event_id"], json.loads(row["payload_json"]))
                for row in await self._database.fetchall(
                    f"""SELECT x.claim_id, x.source_event_id, e.payload_json
                        FROM meaning_evidence x JOIN events e ON e.event_id = x.source_event_id
                        WHERE x.claim_id IN ({marks}) AND x.actor_id = ? AND e.occurred_at < ?
                        ORDER BY e.occurred_at, x.source_event_id""",
                    (*claimed, event.actor_id, event.utc_timestamp.isoformat()))}
        return [r if not r.claim_ids or r.claim_ids[0] not in last else replace(r, told_last=(
            last[r.claim_ids[0]][0], _place_in(
                str(last[r.claim_ids[0]][1].get("content") or ""), r.conclusions[0])))
            for r in records]

    async def _deleted_messages(self, event: Event) -> frozenset[str]:
        """The messages of this channel their writers (or moderators) deleted, by the event id
        of the message itself."""
        rows = await self._database.fetchall(
            "SELECT event_id FROM events WHERE guild_id = ? AND channel_id = ? AND event_type = ? "
            "AND occurred_at <= ?",
            (event.guild_id, event.channel_id, EventType.MESSAGE_DELETED.value,
             event.utc_timestamp.isoformat()))
        prefix = "discord:message-delete:"
        return frozenset("discord:message:" + r["event_id"][len(prefix):] for r in rows
                         if r["event_id"].startswith(prefix))

    async def relevant_reports(
        self, event: Event, query: str, *, current_only: bool = False, reconcile: bool = True,
        current_prefix=None,
    ) -> tuple[tuple[str, str], ...]:
        """Legacy historical evidence, or active graph facts for the surface gate."""
        request = replace(
            query_from_event(event, query, timezone=self._timezone),
            include_unresolved=not current_only,
            include_history=not current_only,
            requested_role=None,
        )
        result = await self.query_claims(request, reconcile=reconcile,
                                         current_prefix=current_prefix)
        reports = []
        for claim in result.claims:
            if current_only:
                # Background for the existing surface gate is rendered from
                # active claims; no stale/raw sentence becomes a fact again.
                surfaces = realize_thought(answer_thought(claim, result.query), limit=1)
                if surfaces:
                    reports.append((claim.source_event_id, surfaces[0].text))
                continue
            row = await self._database.fetchone(
                "SELECT text FROM language_proposition_reports WHERE source_event_id = ? "
                "ORDER BY report_id LIMIT 1",
                (claim.source_event_id,),
            )
            if row:
                reports.append((claim.source_event_id, row["text"]))
        return tuple(dict.fromkeys(reports))

    @staticmethod
    def _with_preceding_span(rows, event: Event, prefix, limit):
        if prefix is None:
            return rows
        from debilgi.language.turn_scope import preceding_span

        if preceding_span(event) != prefix:
            return rows
        # The exact span is an earlier observation within the same source,
        # represented in the same row shape only for this read. No row is written.
        payload = prefix.text_view(event).payload
        return ({"event_id": event.event_id,
                 "payload_json": json.dumps(dict(payload), ensure_ascii=False)}, *rows[:limit-1])

    async def own_lines(
        self, event: Event, *, current_prefix=None, about: str | None = None
    ) -> tuple[tuple[str, str], ...]:
        """(``DEBILGI_THOUGHT_NUMBERS``) The last turns of the person in this channel, oldest
        first: the same ones ``learned_meanings`` holds the records of; for a question (``about``),
        those of them it needs."""
        if event.channel_id is None or event.actor_id is None:
            return ()
        rows = await self._database.fetchall(
            """SELECT event_id, payload_json FROM events
               WHERE guild_id = ? AND channel_id = ? AND actor_id = ? AND event_id != ?
                 AND occurred_at < ? AND event_type IN (?, ?)
               ORDER BY occurred_at DESC, recorded_at DESC LIMIT 256""",
            (event.guild_id, event.channel_id, event.actor_id, event.event_id,
             event.utc_timestamp.isoformat(), EventType.MESSAGE_CREATED.value,
             EventType.MESSAGE_REPLIED.value))
        rows = self._with_preceding_span(rows, event, current_prefix, 256)
        told = tuple((row["event_id"], re.sub(r"<[@#:a][^>]*>|https?://\S+", " ", str(
            payload.get("content") or ""))) for row in reversed(rows)
            if reading_budget.readable(payload := json.loads(row["payload_json"])))
        if about is None:
            return told
        from debilgi.language.pointed import at_hand

        return tuple(told[i] for i in at_hand(about, [text for _, text in told]))

    async def lines_read(self, events, read) -> tuple[str, ...]:
        """What each of these messages says, by ``read``, each read once and kept. Where a long
        talk was never read (it came while the bot was away), the last of it is read first, and
        what there is no time for is taken as it was written, till another time."""
        from debilgi.language import run_together
        from debilgi.language.heard_forms import heard

        book = heard()
        heard_with = str(book.built_at) if book is not None else ""
        known = {row["event_id"]: row["text"] for row in await self._database.fetchall(
            f"""SELECT event_id, text FROM language_read_lines WHERE heard_with = ?
                AND event_id IN ({",".join("?" * len(events))})""",
            (heard_with, *(e.event_id for e in events)))} if events else {}
        until, new = reading_budget.monotonic() + _LOOKING_BACK, {}
        for event in reversed(events):
            if event.event_id in known:
                continue
            if reading_budget.monotonic() < until:
                known[event.event_id] = new[event.event_id] = read(event)
            else:
                with run_together.as_written():
                    known[event.event_id] = read(event)
        if new:
            async with self._database.transaction() as connection:
                await connection.executemany(
                    """INSERT INTO language_read_lines(event_id, heard_with, text)
                       SELECT ?, ?, ? WHERE EXISTS (SELECT 1 FROM events WHERE event_id = ?)
                       ON CONFLICT(event_id) DO UPDATE SET
                         heard_with = excluded.heard_with, text = excluded.text""",
                    [(one, heard_with, text, one) for one, text in new.items()])
        return tuple(known[event.event_id] for event in events)

    async def told_long_ago(self, event: Event, question: str) -> tuple[str, ...]:
        """(``DEBILGI_THOUGHT_BOARD``) What the person told here before the turns ``own_lines``
        holds, as far as it has the words of the question; oldest first. What was deleted is not
        remembered."""
        from debilgi.language.pointed import rarest, starts_of

        starts = starts_of(question)
        if event.channel_id is None or event.actor_id is None or not starts:
            return ()
        rows = await self._database.fetchall(
            """SELECT event_id, payload_json FROM events
               WHERE guild_id = ? AND channel_id = ? AND actor_id = ? AND event_id != ?
                 AND occurred_at < ? AND event_type IN (?, ?)
               ORDER BY occurred_at DESC, recorded_at DESC LIMIT ? OFFSET 256""",
            (event.guild_id, event.channel_id, event.actor_id, event.event_id,
             event.utc_timestamp.isoformat(), EventType.MESSAGE_CREATED.value,
             EventType.MESSAGE_REPLIED.value, _LONG_AGO))
        gone = await self._deleted_messages(event) if rows else frozenset()
        told = []
        for row in reversed(rows):
            low = row["payload_json"].casefold()
            if row["event_id"] in gone or not any(start in low for start in starts):
                continue
            payload = json.loads(row["payload_json"])
            if reading_budget.readable(payload):
                told.append(re.sub(r"<[@#:a][^>]*>|https?://\S+", " ",
                                   str(payload.get("content") or "")))
        worth = rarest(starts, told)
        best = sorted(range(len(told)), key=lambda i: (-worth[i], -i))[:_LONG_AGO_READ]
        return tuple(told[i] for i in sorted(best) if worth[i])

    async def recent_conversation(self, event: Event) -> tuple[Event, ...]:
        """Read actual chronological turns, independently of lexical retrieval."""
        if event.channel_id is None:
            return ()
        rows = await self._database.fetchall(
            """SELECT * FROM (SELECT * FROM events
               WHERE guild_id = ? AND channel_id = ? AND event_id != ?
                 AND occurred_at >= ? AND occurred_at < ? AND event_type IN (?, ?, ?)
               ORDER BY occurred_at DESC, recorded_at DESC LIMIT 100)
               ORDER BY occurred_at ASC, recorded_at ASC""",
            (
                event.guild_id,
                event.channel_id,
                event.event_id,
                (event.utc_timestamp - timedelta(hours=1)).isoformat(),
                event.utc_timestamp.isoformat(),
                EventType.MESSAGE_CREATED.value,
                EventType.MESSAGE_REPLIED.value,
                EventType.BOT_REPLIED.value,
            ),
        )
        turns = (EventRepository._from_row(row) for row in rows)
        return tuple(turn for turn in turns if reading_budget.readable(turn.payload))

    async def _of_whom_before(self, event: Event, thoughts: list) -> list:
        """«Мария в саду.» and, in a message of its own, «Она держит яблоко.»: who «она» is was
        said just before by the same person. Where someone else has spoken since, or two could be
        meant, it stays open."""
        from debilgi.language.left_out import WHO_BEFORE, who_it_was

        line = _written(event) or event.meaning.text
        if (who := WHO_BEFORE.search(line)) is None or source_kind(event) == "corpus_form":
            return thoughts
        if len(first := line[:who.start()].strip(" ,;—–-")) > 3:
            # («Хотя кит дышит лёгкими, он живёт в море»: who it is was said in the line itself)
            said = tuple(t for t in read_thoughts(first, perspective="user")
                         if t.clause_kind == "statement")
            told = who_it_was(line, (*said, *thoughts))[len(said):]
            if said and tuple(told) != tuple(thoughts):
                return list(told)
        before = [t for said in await self.lines_before(event)
                  for t in read_thoughts(said, perspective="user")]
        if before and before[-1].clause_kind == "question":
            # «Где Настя?» … «(Нет,) она в Астане»: first of all it is who was just asked of
            asked = replace(before[-1], dependencies=tuple(
                d for d in before[-1].dependencies if d.role == "subject"))
            told = who_it_was(line, (asked, *thoughts))[1:]
            if tuple(told) != tuple(thoughts):
                return list(told)
        return list(who_it_was(line, (*before, *thoughts))[len(before):]) if before else thoughts

    async def lines_before(self, event: Event) -> tuple[str, ...]:
        """What the same person said just before, with no one but the agent speaking since."""
        lines: list[str] = []
        for turn in reversed(await self.recent_conversation(event)):
            if turn.event_type == EventType.BOT_REPLIED:
                continue
            if turn.actor_id != event.actor_id or len(lines) == _LINES_BEFORE:
                break
            lines.append(_written(turn) or turn.meaning.text)
        return tuple(reversed(lines))

    async def _last_answer(self, event: Event) -> tuple[str, object, str | None] | None:
        """(``own_word``) What the agent just answered this person from what it was told: the
        message it answered, the thought it said, and by which way it had come to it."""
        from debilgi.config import own_word_enabled
        from debilgi.language import own_word

        if not own_word_enabled() or event.payload.get("author_is_bot") or None in {
                event.actor_id, event.channel_id}:
            return None
        now = event.utc_timestamp
        row = await self._database.fetchone(
            "SELECT plan_json,selection_json,sent_at,prompt_event_id FROM "
            "language_meaning_intentions WHERE guild_id=? AND channel_id=? AND user_id=? AND "
            "response_message_id IS NOT NULL AND sent_at<? AND sent_at>=? "
            "ORDER BY sent_at DESC LIMIT 1", (
                event.guild_id, event.channel_id, event.actor_id, now.isoformat(),
                (now - timedelta(minutes=10)).isoformat()))
        if row is None or await self._database.fetchone(
                "SELECT 1 FROM language_discourse_turns WHERE guild_id=? AND channel_id=? AND "
                "actor_id=? AND observed_at>? AND observed_at<? LIMIT 1", (
                    event.guild_id, event.channel_id, event.actor_id, row["sent_at"],
                    now.isoformat())):
            return None  # it was said of something later
        plan = json.loads(row["plan_json"])
        claim, after = plan.get("claim") or {}, plan.get("follow_up") or {}
        if after.get("clause_kind") == "question" and any(
                str(e).startswith("sense_open:") for e in claim.get("evidence") or ()):
            return row["prompt_event_id"], thought_from_data(after), own_word.ASKED
        if (limit := plan.get("knowledge_limit")) is not None:
            if limit.get("question"):
                return row["prompt_event_id"], thought_from_data(
                    limit["question"]), own_word.UNKNOWN
            # («Я не знаю ответа на этот вопрос.»: which one, is in their own line)
            put = read_thoughts(await self._line_of(event, row["prompt_event_id"]),
                                perspective="user")
            return (row["prompt_event_id"], put[0], own_word.UNKNOWN) if (
                len(put) == 1 and put[0].clause_kind == "question") else None
        basis = (json.loads(row["selection_json"]) or {}).get("basis") or {}
        way = own_word.way_of(claim.get("evidence") or (), (
            p["kind"] for p in basis.get("premises", ())))
        if way is None or basis.get("derivation") == "explain_delivered_basis":
            return None
        return row["prompt_event_id"], thought_from_data(claim), way

    async def _line_of(self, event: Event, asked: str) -> str:
        """The message ``asked`` as it was written."""
        question = await self._database.fetchone(
            "SELECT payload_json FROM events WHERE event_id=?", (asked,))
        return _written(replace(event, payload={
            **event.payload, **json.loads(question["payload_json"])})) if question else ""

    async def _reason_answer(self, event: Event) -> tuple:
        """(``own_word``) «Я не знаю, почему Тимур плачет.» — «Потому что он упал.»: the reason
        they told of it, as if they had said both together."""
        from debilgi.language import because, own_word
        from debilgi.language.set_in import set_in_reason

        text = _written(event)
        if not text or "?" in text or len(text.split()) > 12 or (
                last := await self._last_answer(event)) is None or last[2] != own_word.UNKNOWN:
            return ()
        asked, so = await self._line_of(event, last[0]), own_word.yes_or_no(text)

        def brought(reason: str) -> tuple:
            line = reason and (set_in_reason(asked, reason) or set_in_reason(
                re.sub(r"(?i)\bчего\b", "Почему", asked), reason))  # («Чего молчишь?»)
            return tuple(r for r in extract_meanings(line, event.event_id)
                         if r.kind == "cause") if line else ()

        def not_it(*reasons: str) -> tuple:
            return tuple(replace(r, kind=because.NOT, meaning_id=f"{r.meaning_id}:{because.NOT}")
                         for one in reasons for r in brought(one))

        maybe = await self._put_as_cause(event)
        if len(maybe) > 1:  # («…промокла или… съела суп?»: which, a bare yes does not say)
            if which := because.picked(text, maybe):
                return (not_it if because.denies(text, which) else brought)(which)
            if so:
                return ()
        if so is not None and maybe:
            # («Может, потому что телефон упал?» — «Да.»)
            return brought(maybe[0]) if so else (*not_it(*maybe), *brought(_after_no(text)))
        return brought(text)

    async def _put_as_cause(self, event: Event) -> tuple[str, ...]:
        """What the agent last asked them of as of the cause, as they would have told it."""
        from debilgi.language import because

        row = await self._database.fetchone(
            "SELECT plan_json FROM language_meaning_intentions WHERE guild_id=? AND channel_id=? "
            "AND user_id=? AND response_message_id IS NOT NULL AND sent_at<? "
            "ORDER BY sent_at DESC LIMIT 1", (
                event.guild_id, event.channel_id, event.actor_id,
                event.utc_timestamp.isoformat()))
        after = (json.loads(row["plan_json"]).get("follow_up") if row else None) or {}
        return because.as_they_told(after.get("evidence") or ())

    async def _said_of_answer(self, event: Event) -> tuple[str, object] | None:
        """(``own_word``) A bare «Нет» right after an answer of the agent's denies just that, a
        bare «Да» after its guess tells it, and «Нет, в кармане» puts another thing in its place:
        the thought the person told by it."""
        from debilgi.language import own_word

        text = _written(event) or event.meaning.text
        so, rest = own_word.yes_or_no(text) if len(text.split()) <= 2 else None, _after_no(text)
        short = "?" not in text and len(text.split()) <= 6
        if not text or so is None and (not rest or len(rest.split()) > 6) and (
                own_word.yes_or_no(text) is None and not short):
            return None
        if (last := await self._last_answer(event)) is None:
            return None
        asked, told, way = last
        if way == own_word.UNKNOWN:
            from debilgi.language.set_in import answered, small_inside

            # «Я не знаю, где живёт Марс. Ты знаешь?» — «В Омске.»: they answered it themselves
            asked_word = next((d.argument.head.lemma for d in told.dependencies
                               if d.role == told.focus_role), "")
            answer = re.sub(r"(?i)^\s*(?:да\s*,\s*)?это\s+", "", text)
            found = [t for t in read_thoughts(
                answer[:1].upper() + answer[1:], perspective="user", heard=(told,))
                if "ellipsis:answer" in t.evidence and (
                    # («Кто моет посуду?» — «Кошмар.»: that is no one)
                    asked_word != "кто" or any(
                        d.role == told.focus_role and dict(d.argument.head.features).get(
                            "animacy") == "animate" for d in t.dependencies))
            ] if short and told.focus_role else []
            if not found and short:  # («Когда приедет Тимур?» — «Завтра.»)
                found = [t for t in (answered(await self._line_of(event, asked), told, answer),)
                         if t is not None]
            return (asked, replace(small_inside(found[0]), clause_kind="statement", focus_role=None,
                                   confidence=0.86, evidence=(asked, event.event_id))) if (
                len(found) == 1) else None
        if way == own_word.ASKED:
            so, rest = own_word.yes_or_no(text), ""  # («Нет, он пёс»: not of theirs, for one)
        elif rest and len(rest.split()) > 6 or so is None and not rest:
            return None
        if rest:
            said = await self._line_of(event, asked)
            heard = read_thoughts(said, perspective="user") if said else ()
            if any(t.predicate.lemma for t in self._told_in(event)):
                return None
            if not heard or heard[-1].clause_kind != "question":
                heard, found = (), ()
            for put in (rest, _but_for(rest, heard[-1])) if heard else ():
                # («Нет, зонт дома»: the umbrella was in the question)
                if found := [t for t in read_thoughts(put, perspective="user", heard=heard)
                             if "ellipsis:answer" in t.evidence]:
                    break
            if len(found) == 1:
                return asked, replace(
                    found[0], clause_kind="statement", focus_role=None, confidence=0.86,
                    evidence=(asked, event.event_id))
        if so is None:
            return None
        if way == own_word.ASKED:  # («Рекс из вашей группы?» — «Нет»): so he is not of theirs
            from debilgi.language.nuances import as_theirs

            return asked, replace(as_theirs(told), clause_kind="statement", negated=not so,
                                  response_polarity=None, focus_role=None, confidence=0.86,
                                  evidence=(asked, event.event_id))
        words = [w for d in told.dependencies for w in (d.argument.head, *d.argument.modifiers)]
        if way == own_word.RECKONED or told.clause_kind != "statement" or (
                so and "guess" not in told.evidence) or any(
                w.part_of_speech == "number" or w.surface.isdigit() for w in words):
            return None  # («3 яблока осталось» — «Нет»: how many, was not told)
        return asked, replace(told, negated=told.negated if so else not told.negated,
                              response_polarity=None, focus_role=None, confidence=0.86,
                              evidence=(asked, event.event_id))

    async def _observe_dialogue(self, event: Event) -> None:
        retained = await self._database.fetchone(
            "SELECT 1 FROM language_dialogue_reports WHERE answer_event_id = ?", (event.event_id,)
        )
        if retained:
            return
        recent = await self.recent_conversation(event)
        exchange = exchange_from_events(recent, event)
        if exchange and exchange.status == "matched" and exchange.bound_proposition is not None:
            question_event_id = exchange.question_event_id
            answer_message = exchange.answer_message
            thought = replace(
                exchange.bound_proposition,
                clause_kind="statement",
                evidence=(exchange.question_event_id, event.event_id),
            )
        elif (found := fragment_answer(recent, event)) is not None:
            # (fragments) «Ты замужем?» — «Нет», «Ты откуда?» — «Из Москвы»: a bare answer to
            # the question just put to the speaker, by the agent or by a person, read as the
            # thought it answers
            question_event_id, thought = found
            answer_message = str(event.payload.get("content", ""))
        elif (found := await self._said_of_answer(event)) is not None:
            question_event_id, thought = found
            answer_message = str(event.payload.get("content", ""))
        else:
            return
        await self._database.execute(
            "INSERT OR IGNORE INTO language_dialogue_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.event_id,
                question_event_id,
                event.guild_id,
                event.channel_id,
                event.actor_id,
                answer_message,
                json.dumps(identity_graph(thought), ensure_ascii=False),
                event.utc_timestamp.isoformat(),
            ),
        )

    async def relevant_dialogue_reports(
        self, event: Event, query: str, *, reconcile: bool = True
    ) -> tuple[BoundDialogueReport, ...]:
        result = await self.retrieve_claims(event, query, reconcile=reconcile)
        reports = []
        for claim in result.claims:
            row = await self._database.fetchone(
                "SELECT * FROM language_dialogue_reports WHERE answer_event_id = ?",
                (claim.source_event_id,),
            )
            if row:
                reports.append(
                    BoundDialogueReport(
                        row["question_event_id"],
                        row["answer_event_id"],
                        row["answer_text"],
                        claim.thought,
                    )
                )
        return tuple(reports)

    async def relevant_utterances(
        self,
        event: Event,
        query: str,
        *,
        speaker_only: bool = False,
        current_prefix=None,
    ) -> tuple[tuple[str, str], ...]:
        """Use the event database as a durable corpus, including unparsed chat.

        The raw corpus is language evidence, not an independently verified fact.
        Restrict it to the current conversation and exclude bot self-training.
        """
        if event.channel_id is None:
            return ()
        rows = await self._database.fetchall(
            """SELECT event_id, payload_json FROM events
               WHERE guild_id = ? AND channel_id = ? AND event_id != ?
                 AND occurred_at < ? AND event_type IN (?, ?)
                 AND COALESCE(json_extract(payload_json, '$.author_is_bot'), 0) = 0
                 AND (? = 0 OR actor_id = ?)
               ORDER BY occurred_at DESC, recorded_at DESC LIMIT 512""",
            (
                event.guild_id,
                event.channel_id,
                event.event_id,
                event.utc_timestamp.isoformat(),
                EventType.MESSAGE_CREATED.value,
                EventType.MESSAGE_REPLIED.value,
                int(speaker_only),
                event.actor_id,
            ),
        )
        rows = self._with_preceding_span(rows, event, current_prefix, 512)
        told = []
        for row in reversed(rows):
            payload = json.loads(row["payload_json"])
            if not reading_budget.readable(payload):
                continue
            text = payload.get("content")
            if not isinstance(text, str) or not text.strip():
                continue
            bot_id = payload.get("bot_user_id")
            if isinstance(bot_id, int):
                text = text.replace(f"<@{bot_id}>", " ").replace(f"<@!{bot_id}>", " ")
            told.append((row["event_id"], text))
        from debilgi.language.pointed import at_hand

        query_terms = set(content_lemmas(query))
        ranked = [(len(query_terms & set(content_lemmas(told[i][1]))), i, *told[i])
                  for i in at_hand(query, [text for _, text in told])]
        ranked.sort(reverse=True)
        return tuple((event_id, text) for _, _, event_id, text in ranked[:64])

    async def _observe_relations(self, event: Event, text: str) -> None:
        retained = await self._database.fetchone(
            "SELECT 1 FROM language_generation_relation_observations WHERE source_event_id = ?",
            (event.event_id,),
        )
        if retained:
            return
        relations = Counter(observe_word_relations(event.meaning, human_perspective=True))
        async with self._database.transaction() as connection:
            cursor = await connection.execute(
                "INSERT OR IGNORE INTO language_generation_relation_observations VALUES (?)",
                (event.event_id,),
            )
            if cursor.rowcount == 0:
                return
            await connection.executemany(
                """INSERT INTO language_generation_word_relations VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(guild_id, channel_id, governor, dependent, relation,
                               dependent_pos, grammatical_case)
                   DO UPDATE SET count = count + excluded.count""",
                (
                    (
                        event.guild_id,
                        event.channel_id,
                        link.governor,
                        link.dependent,
                        link.relation,
                        link.dependent_pos,
                        link.case,
                        count,
                    )
                    for link, count in relations.items()
                ),
            )

    async def learned_word_relations(self, event: Event) -> tuple[WordRelation, ...]:
        rows = await self._database.fetchall(
            """SELECT governor, dependent, relation, dependent_pos, grammatical_case, count
               FROM language_generation_word_relations WHERE guild_id = ? AND channel_id = ?
               ORDER BY count DESC, governor, dependent, relation LIMIT 2000""",
            (event.guild_id, event.channel_id),
        )
        return tuple(WordRelation(*row) for row in rows)


def _plain(thought):
    """A supposed thought («не пил бы») kept as the person's own general word on it («не пью»):
    the mood of the supposition is the agent's way of asking, not part of what they told."""
    features = {k: v for k, v in thought.predicate.features if k not in {"mood", "gender"}}
    features["tense"] = "present"
    return replace(thought, clause_kind="statement", evidence=(),
                   predicate=replace(thought.predicate, features=tuple(sorted(features.items()))))
