"""Offline observation boundary for anonymous palette grids and opaque actions.

No game implementation, hidden state, transition oracle, action semantics or
meaning of a colour is provided here. Exact observed pixels and frame/action
provenance are retained. Components are optional spatial hypotheses, not
identified objects. A sampled consistent transition is not a proved rule.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Literal

from debilgi.play.habits import Habits
from debilgi.play.sight import Seen

_MAX_SIDE = 64
_STATES = frozenset({"NOT_PLAYED", "NOT_FINISHED", "WIN", "GAME_OVER"})


def _integer(value, label, *, nonnegative=True):
    if type(value) is not int or (nonnegative and value < 0):
        raise ValueError(label + " must be an exact integer" + (" >= 0" if nonnegative else ""))
    return value


@dataclass(frozen=True, slots=True)
class Grid:
    rows: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        rows = tuple(tuple(row) for row in self.rows)
        if not rows or not rows[0] or len(rows) > _MAX_SIDE or len(rows[0]) > _MAX_SIDE or any(
                len(row) != len(rows[0]) or any(type(v) is not int or not 0 <= v < 16 for v in row) for row in rows):
            raise ValueError("Expected a nonempty rectangular <=64x64 exact palette grid (0..15)")
        object.__setattr__(self, "rows", rows)

    @property
    def width(self): return len(self.rows[0])

    @property
    def height(self): return len(self.rows)


@dataclass(frozen=True, slots=True)
class ActionSpec:
    id: int
    click: bool = False

    def __post_init__(self):
        _integer(self.id, "opaque action ID")
        if type(self.click) is not bool:
            raise ValueError("Host must explicitly declare whether coordinates are required")


@dataclass(frozen=True, slots=True)
class Action:
    id: int
    x: int | None = None
    y: int | None = None

    def __post_init__(self):
        _integer(self.id, "opaque action ID")
        if (self.x is None) != (self.y is None):
            raise ValueError("Supply both coordinates or neither")
        if self.x is not None:
            _integer(self.x, "x", nonnegative=False)
            _integer(self.y, "y", nonnegative=False)


@dataclass(frozen=True, slots=True)
class Batch:
    """One actual response; an empty frame tuple is metadata, not vision.

    Host elapsed time is optional observed latency. It is not a frame duration,
    simulated event time or semantic measure of readiness. Session/action index
    refer to the host's actual dispatch record; reset starts an explicit epoch.
    """
    session: str
    action_index: int
    frames: tuple[Grid, ...]
    available: tuple[ActionSpec, ...]
    status: str = "NOT_FINISHED"
    levels_completed: int = 0
    win_levels: int | None = None
    action_echo: Action | None = None
    host_elapsed_ns: int | None = None

    def __post_init__(self):
        if type(self.session) is not str or not self.session:
            raise ValueError("Explicit session identity required")
        _integer(self.action_index, "action index")
        _integer(self.levels_completed, "completed levels")
        if self.win_levels is not None:
            _integer(self.win_levels, "required levels")
        if self.host_elapsed_ns is not None:
            _integer(self.host_elapsed_ns, "host elapsed nanoseconds")
        if type(self.status) is not str or self.status not in _STATES:
            raise ValueError("Explicit observed session status required")
        if self.action_echo is not None and type(self.action_echo) is not Action:
            raise ValueError("Exact optional echoed action required")
        frames, available = tuple(self.frames), tuple(self.available)
        if any(type(g) is not Grid for g in frames) or any(type(a) is not ActionSpec for a in available):
            raise ValueError("Typed raw grid(s) and public action specs required")
        if len({a.id for a in available}) != len(available):
            raise ValueError("Action specification identity must be unambiguous")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "available", available)


def _coherent_status(batch: Batch, known_win_levels: int | None = None) -> bool:
    # Public metadata is not an inferred win condition. A missing optional
    # field does not retract a previously observed threshold in this epoch.
    # Use it only to check consistent status/progress, never fill the raw field.
    if batch.status == "NOT_PLAYED" and batch.levels_completed != 0:
        return False
    if (known_win_levels is not None and batch.win_levels is not None
            and batch.win_levels != known_win_levels):
        return False
    required = known_win_levels if known_win_levels is not None else batch.win_levels
    if required is None:
        return True
    if batch.levels_completed > required:
        return False
    if batch.status == "WIN":
        return batch.levels_completed == required
    if batch.status in {"NOT_FINISHED", "GAME_OVER"}:
        return batch.levels_completed < required
    return True


@dataclass(frozen=True, slots=True)
class FrameRef:
    session: str
    epoch: int
    action_index: int
    frame_index: int


@dataclass(frozen=True, slots=True)
class CellChange:
    x: int
    y: int
    old: int
    new: int


@dataclass(frozen=True, slots=True)
class Delta:
    before_ref: FrameRef
    after_ref: FrameRef
    changes: tuple[CellChange, ...] | None  # None: incompatible shapes, not 'unchanged'


def _delta(a: Grid, b: Grid, ar: FrameRef, br: FrameRef) -> Delta:
    if (a.width, a.height) != (b.width, b.height):
        return Delta(ar, br, None)
    return Delta(ar, br, tuple(CellChange(x, y, old, new)
                               for y, (rowa, rowb) in enumerate(zip(a.rows, b.rows, strict=True))
                               for x, (old, new) in enumerate(zip(rowa, rowb, strict=True)) if old != new))


@dataclass(frozen=True, slots=True)
class Transition:
    action: Action
    before: Batch
    response: Batch
    adjacent: tuple[Delta, ...]
    net: Delta
    outcome: Literal["progress", "win", "game_over", "unknown"]
    source: FrameRef  # final observed frame of this one action; not an object ID


@dataclass(frozen=True, slots=True)
class Attempt:
    action_index: int
    action: Action
    status: str
    response: Batch | None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class OutcomeAlternative:
    frames: tuple[Grid, ...]
    status: str
    levels_delta: int
    win_levels: int | None
    available: tuple[ActionSpec, ...]
    sources: tuple[FrameRef, ...]


@dataclass(frozen=True, slots=True)
class OutcomeSummary:
    # Agreement in the available samples is NOT a deterministic model.
    status: Literal["unknown", "observed_consistent", "ambiguous"]
    net_status: Literal["unknown", "observed_consistent", "ambiguous"]
    alternatives: tuple[OutcomeAlternative, ...]


class Observer:
    """One bounded current observation epoch, with raw accepted and rejected data.

    This is an offline trusted host boundary, not a network client. `admit`
    has no side effect; dispatch is done by the host. A subsequent `record` or
    `missing` reports that one admitted action was actually attempted. Reject
    pre-dispatch actions without spending a step. If the dispatched response
    is missing, mismatched or beyond capacity, count the attempt and require
    a reset; the previous observation is not silently treated as current truth.
    Caller retains earlier episodes and cumulative benchmark action/reset counts
    outside this per-epoch observer. No rewind, hidden state or environment access.
    """
    def __init__(self, max_actions: int = 128, max_frames: int = 512):
        self._max_actions = _integer(max_actions, "action cap")
        self._max_frames = _integer(max_frames, "frame cap")
        self.epoch = 0
        self._clear()

    def _clear(self):
        self.current: Batch | None = None  # last complete observed batch, not truth after uncertainty
        self.initial: Batch | None = None
        self.unaccepted_batch: Batch | None = None
        self.uncertain = False
        self._known_win_levels: int | None = None  # observed epoch metadata, independent of raw omissions
        self.attempted_actions = self.frame_count = 0
        self.initial_deltas: tuple[Delta, ...] = ()
        self._transitions: list[Transition] = []
        self._attempts: list[Attempt] = []

    @property
    def known_win_levels(self): return self._known_win_levels

    @property
    def max_actions(self): return self._max_actions

    @property
    def max_frames(self): return self._max_frames

    @property
    def transitions(self): return tuple(self._transitions)

    @property
    def attempts(self): return tuple(self._attempts)

    def _ref(self, batch: Batch, ix: int) -> FrameRef:
        return FrameRef(batch.session, self.epoch, batch.action_index, ix)

    def begin(self, batch: Batch) -> str:
        """Fresh observation epoch; no reused tracking, outcomes or action path."""
        if type(batch) is not Batch:
            raise ValueError("Typed initial/reset batch required")
        self.epoch += 1
        self._clear()
        self.initial = batch
        if batch.action_index != 0 or not _coherent_status(batch) or not batch.frames or len(batch.frames) > self.max_frames:
            self.unaccepted_batch = batch
            self.uncertain = True
            return ("invalid_reset" if batch.action_index != 0 or not _coherent_status(batch) else
                    "missing_frames" if not batch.frames else "frame_budget")
        self.current = batch
        self._known_win_levels = batch.win_levels
        self.frame_count = len(batch.frames)
        self.initial_deltas = tuple(_delta(a, b, self._ref(batch, i), self._ref(batch, i+1))
                                    for i, (a, b) in enumerate(zip(batch.frames, batch.frames[1:])))
        return "ready"

    def admit(self, action: Action) -> str:
        if self.uncertain:
            return "unknown"
        if self.current is None:
            return "no_session"
        if self.current.status != "NOT_FINISHED":
            return "terminal"
        if self.attempted_actions >= self.max_actions or self.frame_count >= self.max_frames:
            return "budget"
        if type(action) is not Action:
            return "illegal"
        spec = next((a for a in self.current.available if a.id == action.id), None)
        if spec is None or spec.click != (action.x is not None):
            return "illegal"
        if spec.click:
            grid = self.current.frames[-1]
            if not (0 <= action.x < grid.width and 0 <= action.y < grid.height):
                return "illegal"
        return "allowed"

    def _unobserved(self, action, status, reason, batch=None):
        self.attempted_actions += 1
        self.uncertain = True
        self.unaccepted_batch = batch
        self._attempts.append(Attempt(self.attempted_actions, action, status, batch, reason))
        return status

    def missing(self, action: Action) -> str:
        """An admitted dispatch occurred, but no observation is available."""
        status = self.admit(action)
        return status if status != "allowed" else self._unobserved(action, "unobserved", "No response from dispatched action")

    def record(self, action: Action, batch: Batch) -> str:
        status = self.admit(action)
        if status != "allowed":
            return status
        if type(batch) is not Batch:
            raise ValueError("Typed actual response required; for absent data call missing(action)")
        old = self.current
        expected = self.attempted_actions + 1
        if (batch.session != old.session or batch.action_index != expected
                or not _coherent_status(batch, self._known_win_levels)
                or batch.status == "NOT_PLAYED"
                or (batch.action_echo is not None and batch.action_echo != action)
                or batch.levels_completed < old.levels_completed):
            return self._unobserved(action, "invalid_response", "Response identity/echo/progress is inconsistent", batch)
        if not batch.frames:
            return self._unobserved(action, "missing_frames", "Metadata-only response does not establish visual state", batch)
        if self.frame_count + len(batch.frames) > self.max_frames:
            # Do not drop frames from a response or publish a partial transition.
            # Keep its immutable raw reference, stop until explicit reset.
            return self._unobserved(action, "frame_budget", "Complete response exceeds frame processing cap", batch)
        start = self._ref(old, len(old.frames)-1)
        refs = (start, *(self._ref(batch, i) for i in range(len(batch.frames))))
        grids = (old.frames[-1], *batch.frames)
        adjacent = tuple(_delta(a, b, ra, rb) for a, b, ra, rb in zip(grids, grids[1:], refs, refs[1:]))
        net = _delta(grids[0], grids[-1], refs[0], refs[-1])
        outcome = ("win" if batch.status == "WIN" else "game_over" if batch.status == "GAME_OVER" else
                   "progress" if batch.levels_completed > old.levels_completed else "unknown")
        self._transitions.append(Transition(action, old, batch, adjacent, net, outcome, refs[-1]))
        self.attempted_actions = expected
        self.frame_count += len(batch.frames)
        self.current = batch
        if self._known_win_levels is None:
            self._known_win_levels = batch.win_levels
        self._attempts.append(Attempt(expected, action, "observed", batch))
        return "observed"

    def outcomes(self, before: Grid, action: Action) -> OutcomeSummary:
        """All observed alternatives in this epoch, for exact visible before/action.

        Equal public inputs may conceal different latent state. Keep complete
        frame trajectories and net alternatives, never average or first-win.
        No assertion of a rule's domain or completeness from sample agreement.
        """
        groups = {}
        nets = set()
        for t in self._transitions:
            if t.before.frames[-1] != before or t.action != action:
                continue
            r = t.response
            specs = tuple(sorted(r.available, key=lambda a: a.id))
            metadata = (r.status, r.levels_completed-t.before.levels_completed, r.win_levels, specs)
            key = (r.frames, *metadata)
            groups.setdefault(key, []).append(t.source)
            nets.add((r.frames[-1], *metadata))
        classify = lambda n: "unknown" if not n else "observed_consistent" if n == 1 else "ambiguous"
        alternatives = tuple(OutcomeAlternative(*key, tuple(refs)) for key, refs in groups.items())
        return OutcomeSummary(classify(len(groups)), classify(len(nets)), alternatives)


# --- optional exact spatial hypotheses, no named objects or background oracle -----------
@dataclass(frozen=True, slots=True)
class ComponentHypothesis:
    color: int
    cells: tuple[tuple[int, int], ...]  # (x,y), not latent identities

    def seen(self, grid: Grid) -> Seen:
        """A neutral input to the existing native Seen interface (not a track)."""
        xs, ys = zip(*self.cells, strict=True)
        look = tuple(float(i == self.color) for i in range(16))  # categorical, not numeric color distance
        return Seen((sum(xs)/len(xs)+0.5)/grid.width, (sum(ys)/len(ys)+0.5)/grid.height,
                    look, ((max(xs)-min(xs)+1)/grid.width, (max(ys)-min(ys)+1)/grid.height))


@dataclass(frozen=True, slots=True)
class ComponentResult:
    status: Literal["hypotheses", "exhausted"]
    hypotheses: tuple[ComponentHypothesis, ...]
    grid: Grid

    @property
    def components(self):return self.hypotheses


def components(grid: Grid, max_components: int = 128) -> ComponentResult:
    """All four-connected same-palette components, including any background.

    This is one generic grouping hypothesis, not the 'true objects' of a
    game. Do not silently truncate grouping or assume a palette role.
    """
    if type(grid) is not Grid:
        raise ValueError("Typed grid required")
    _integer(max_components, "component cap")
    visited = set()
    out = []
    for y, row in enumerate(grid.rows):
        for x, color in enumerate(row):
            if (x,y) in visited:
                continue
            if len(out) >= max_components:
                return ComponentResult("exhausted", (), grid)
            pending = deque([(x,y)])
            visited.add((x,y))
            cells = []
            while pending:
                a,b = pending.popleft()
                cells.append((a,b))
                for c,d in ((a-1,b),(a+1,b),(a,b-1),(a,b+1)):
                    if (0 <= c < grid.width and 0 <= d < grid.height and (c,d) not in visited
                            and grid.rows[d][c] == color):
                        visited.add((c,d))
                        pending.append((c,d))
            out.append(ComponentHypothesis(color,tuple(sorted(cells,key=lambda p:(p[1],p[0])))))
    return ComponentResult("hypotheses",tuple(out),grid)


# --- seeded comparator and narrowly native status-outcome preference --------------------
def _legal(observer: Observer) -> tuple[ActionSpec, ...]:
    if observer.current is None:
        return ()
    return tuple(a for a in sorted(observer.current.available,key=lambda s:s.id) if observer.admit(
        Action(a.id,0,0) if a.click else Action(a.id)) == "allowed")


def _action(spec: ActionSpec, grid: Grid, rng: random.Random) -> Action:
    return Action(spec.id,rng.randrange(grid.width),rng.randrange(grid.height)) if spec.click else Action(spec.id)


def random_action(observer: Observer, rng: random.Random) -> Action | None:
    """Uniform legal action ID; then uniform in-bounds coordinates if required."""
    allowed = _legal(observer)
    return _action(rng.choice(allowed),observer.current.frames[-1],rng) if allowed else None


class NativePolicy:
    """Native Habits preference over actual legal opaque IDs.

    No game-specific goal or transition simulator. Only explicitly observed
    level increase/WIN and GAME_OVER provide an immediate outcome association;
    ordinary nonprogress is unknown, not failure. This isn't causal credit or
    proof of a winning strategy. Context is provided public level count, click
    coordinates still sampled uniformly. Fresh observer epochs clear learning.
    """
    def __init__(self, seed: int = 0):
        self.seed = seed
        self._scope = None
        self.habits = Habits()
        self._rng = random.Random(seed)
        self._seen = set()
        self.learned_outcomes = self.unlabelled_outcomes = 0

    def _ensure(self, observer):
        # Keep the object identity itself, not a recyclable id(observer).
        scope = (observer,observer.epoch)
        if scope != self._scope:
            self._scope = scope
            self.habits = Habits()
            self._rng = random.Random(self.seed)
            self._seen = set()
            self.learned_outcomes = self.unlabelled_outcomes = 0

    @staticmethod
    def _context(batch):
        return "playing", "levels:"+str(batch.levels_completed)

    def learn(self, observer: Observer) -> int:
        self._ensure(observer)
        count = 0
        for t in observer.transitions:
            if t.source in self._seen:
                continue
            self._seen.add(t.source)
            if t.outcome == "unknown":
                self.unlabelled_outcomes += 1
                continue
            sight, kind = self._context(t.before)
            self.habits.learn(sight,kind,str(t.action.id),t.outcome in {"progress","win"},1.0)
            self.learned_outcomes += 1
            count += 1
        return count

    def choose(self, observer: Observer, rng: random.Random | None = None) -> Action | None:
        self.learn(observer)
        allowed = _legal(observer)
        if not allowed:
            return None
        rng = rng if rng is not None else self._rng
        sight, kind = self._context(observer.current)
        # Actual pre-existing native beta-sample selection. No assigned meaning
        # of the ID, no assumed progress signal, no hidden callback or game state.
        spec = max(allowed,key=lambda a:self.habits.hope(sight,kind,str(a.id),rng))
        return _action(spec,observer.current.frames[-1],rng)
