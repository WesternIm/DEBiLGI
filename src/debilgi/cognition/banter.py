"""Play or attack (``DEBILGI_THOUGHT_WEIGHT``): what a bad word to someone's face was.

The word does not say it: «ты дебил» is an insult from a stranger and a greeting between friends.
What does say it is around the word: how the one it was said to took it (laughter, a jab back, a
complaint), and what has passed between these very two people before. Whoever throws the word and
laughs at it says how they meant it, not how it was taken: it never turns a complaint into play,
nor makes two people friends. A reading is therefore of a *jab* — a
line whose bad word lands on whoever it is said to — in its place among the lines of a pair:

* ``PLAY``: the answer laughs, or nothing in it speaks against the laugh of the jab itself;
* ``HURT``: the answer is an attack or a complaint, without a laugh of its own;
* ``None``: nothing shows it yet. Both readings stand until the next line.

A pair that has laughed its jabs off plays (``Pair.plays``): its next jab, and a jab returned
without a laugh, are play too. One jab that hurt ends that at once, however long they had been
playing, and so do jabs that go on with nobody laughing; laughter has to start it again. Everything
is recounted from the lines; nothing is stored about anyone.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta

PLAY, HURT = "play", "hurt"
IN_THE_AIR = 600.0  # seconds: a line said later than this is not about the jab before it
STRAIGHT_FACES = 2  # jabs in a row without a laugh that friends' play still covers
# the feelings of someone the words got to
_HURT_FEELINGS = frozenset({"sadness", "anger", "aversion", "annoyance", "regret",
                            "shock_or_frustration", "emphatic_rejection"})


def laughs(text: str) -> bool:
    """Laughter, or a smile at the end of the line."""
    from debilgi.language.dialogue_acts import analyze_turn_form
    from debilgi.language.pragmatics import analyze_pragmatics

    return bool(text) and ("amusement" in analyze_pragmatics(text).functions
                           or "smile" in analyze_turn_form(text).tone)


def is_jab(text: str, weights) -> bool:
    """Does the line throw a bad word at whoever it is said to?"""
    from debilgi.cognition.affect import hostility_cues

    return bool(text) and bool(hostility_cues(text, False, None, weights))


def complains(text: str, weights) -> bool:
    """Does the line say that whoever says it was hurt: a feeling of that kind, or a bad state
    of their own («мне обидно», «неприятно», «я злюсь»)? A bad word about anything else is none."""
    from debilgi.cognition.affect import felt_valence
    from debilgi.language.dialogue_learning import exchange_analysis
    from debilgi.language.pragmatics import analyze_pragmatics

    if not text:
        return False
    if analyze_pragmatics(text).functions & _HURT_FEELINGS:
        return True
    if (felt_valence(text, weights) or 0.0) >= 0:
        return False
    words = [t for t in exchange_analysis(text)[0].tokens if t.surface[:1].isalpha()]
    mine = any(t.lemma in {"я", "мы"} for t in words)
    return mine or not any(t.part_of_speech in {"noun", "pronoun"} for t in words)


def taken(jab: str, answer: str | None, weights, *, playing: bool = False,
          one_voice: bool = False) -> str | None:
    """How a jab went down, from the answer to it and, where that is silent, from the jab.
    ``playing``: these two have been laughing their jabs off (``Pair.plays``). ``one_voice``: the
    next line is of the same person (they talk to the agent), so another jab in it is no answer."""
    if answer and laughs(answer):
        return PLAY
    if answer and complains(answer, weights):
        return HURT
    if one_voice and laughs(jab):
        return PLAY
    if answer and is_jab(answer, weights):
        return PLAY if playing else HURT
    return PLAY if laughs(jab) else None


@dataclass
class Pair:
    """What the jabs between two people have been, in the order they were said."""

    laughed: int = 0
    hurt: int = 0
    straight: int = 0  # jabs since the last laugh
    last: str | None = None

    @property
    def plays(self) -> bool:
        """They have laughed their jabs off more than once, nobody has been hurt since, and it is
        not long that nobody laughs: friends who stopped laughing are not playing any more."""
        return (self.laughed >= 2 and self.laughed > self.hurt and self.last != HURT
                and self.straight < STRAIGHT_FACES)

    def read(self, jab: str, answer: str | None, weights, *, pending: bool = False,
             one_voice: bool = False) -> str | None:
        """How this jab was taken, given all before it; remembered for the next. ``pending``: no
        answer could have come yet. Only a laugh of the one it was said to counts for the two of
        them, unless one person is all there is to hear (``one_voice``)."""
        reading = taken(jab, answer, weights, playing=self.plays, one_voice=one_voice)
        if reading is None and pending and self.plays:
            reading = PLAY
        if reading == PLAY and (laughs(answer or "") or one_voice and laughs(jab)):
            self.laughed, self.straight, self.last = self.laughed + 1, 0, PLAY
        else:
            self.straight += 1
            if reading == HURT:
                self.hurt, self.last = self.hurt + 1, HURT
        return reading


def read_exchanges(exchanges: Iterable[tuple[object, str, object, str]], weights
                   ) -> list[str | None | bool]:
    """For each (who, line, to whom, answer) in time order: how the line was taken if it was a
    jab, False if it was none."""
    pairs: dict[frozenset, Pair] = {}
    readings: list[str | None | bool] = []
    for who, line, whom, answer in exchanges:
        if not is_jab(line, weights):
            readings.append(False)
            continue
        pair = pairs.setdefault(frozenset((who, whom)), Pair())
        readings.append(pair.read(line, answer, weights))
    return readings


async def with_agent(database, event, weights, before: datetime) -> Pair:
    """What this person's jabs at the agent have been up to ``before``: each is read with that
    person's own next line, since only they can show how they meant it."""
    from debilgi.cognition.affect import strip_mentions
    from debilgi.experience.meaning_intents import social_half_life

    since = event.utc_timestamp - timedelta(seconds=6 * social_half_life())
    rows = await database.fetchall(
        """SELECT COALESCE(json_extract(e.payload_json, '$.content'), t.prompt) AS line,
                  t.started_at AS at
           FROM language_response_traces t LEFT JOIN events e ON e.event_id = t.source_event_id
           WHERE t.guild_id=? AND t.user_id=? AND t.started_at < ? AND t.started_at >= ?
             AND t.selected_route IS NOT 'unread'
           ORDER BY t.started_at DESC LIMIT 256""",
        (event.guild_id, event.actor_id, before.isoformat(), since.isoformat()))
    lines = [(strip_mentions(r["line"] or ""), datetime.fromisoformat(r["at"]))
             for r in reversed(rows)]
    pair = Pair()
    for (line, at), (after, later) in zip(lines, [*lines[1:], ("", None)], strict=False):
        if is_jab(line, weights):
            near = later is not None and (later - at).total_seconds() <= IN_THE_AIR
            pair.read(line, after if near else None, weights, one_voice=True)
    return pair
