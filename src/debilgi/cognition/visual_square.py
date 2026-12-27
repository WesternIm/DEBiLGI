"""Bounded native examination of square views of real decoded observations.

The supplied geometry/search vocabulary is deliberately small. A square is
an exact coordinate view of a raw observation, not a new image or a detected
object. A fitted displacement of that fixed source support on adjacent frames
is a local correspondence hypothesis, not a tracked thing/physical velocity.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from time import monotonic

from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualAdmission, VisualFrameRef, VisualScope
from debilgi.cognition.visual_motion import Formula, _Stop, _arrays, _l1, _pair_times, _representation
from debilgi.cognition.visual_research import ObservationRequest
from debilgi.play.media import VideoEvidence, VideoLimits
from debilgi.reckoning.grid import Cell
from debilgi.reckoning.temporal_coordinate import Coordinate

VERSION = "bounded-fixed-square-correspondence-v1"


@dataclass(frozen=True, slots=True)
class SquareLimits:
    max_pairs: int = 7
    max_exact_cells: int = 40_000_000
    positions_per_axis: int = 3
    regions_per_scale: int = 2
    candidates_per_region: int = 3
    max_rivals: int = 4

    def __post_init__(self):
        caps = (7, 40_000_000, 3, 2, 3, 4)
        values = (self.max_pairs, self.max_exact_cells, self.positions_per_axis,
                  self.regions_per_scale, self.candidates_per_region, self.max_rivals)
        if any(type(v) is not int or not 0 < v <= c for v, c in zip(values, caps, strict=True)):
            raise ValueError("Explicit bounded square investigation limits required")


@dataclass(frozen=True, slots=True)
class Work:
    exact_cells: int = 0  # each L1 comparison or crop hash counted by lattice cells
    l1_cells: int = 0
    hash_cells: int = 0
    pairs: int = 0
    regions: int = 0
    selected_regions: int = 0
    proposed_shifts: int = 0
    evaluated_models: int = 0
    reused_pair_scores: int = 0
    tree_evaluations: int = 0
    stopped: str | None = None


class _Meter:
    def __init__(self, deadline, limits):
        self.deadline, self.limits = deadline, limits
        self.n = {k: 0 for k in Work.__dataclass_fields__ if k != "stopped"}
        self.stopped = None

    def check(self):
        if monotonic() >= self.deadline or self.stopped:
            self.stopped = self.stopped or "deadline"
            raise _Stop

    def take(self, key, count=1):
        self.check()
        if key in {"l1_cells", "hash_cells"}:
            if self.n["exact_cells"] + count > self.limits.max_exact_cells:
                self.stopped = "exact_cells"
                raise _Stop
            self.n["exact_cells"] += count
        self.n[key] += count

    def snap(self):
        return Work(**self.n, stopped=self.stopped)


@dataclass(frozen=True, order=True, slots=True)
class Square:
    x: int
    y: int
    side: int

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.x, self.y)) or type(self.side) is not int or self.side <= 0:
            raise ValueError("Exact nonnegative square origin and positive side required")

    @property
    def cells(self):
        return self.side * self.side

    def translated(self, shift: Cell, width: int, height: int):
        x, y = self.x + shift[0], self.y + shift[1]
        return Square(x, y, self.side) if 0 <= x <= width-self.side and 0 <= y <= height-self.side else None

    def view(self, a):
        h, w, _ = a.shape
        if self.x+self.side > w or self.y+self.side > h:
            raise ValueError("Square view outside observed frame")
        return a[self.y:self.y+self.side, self.x:self.x+self.side]


@dataclass(frozen=True, slots=True)
class Pair:
    first: VisualFrameRef
    second: VisualFrameRef
    first_time: Fraction | None
    second_time: Fraction | None
    delta_seconds: Fraction | None
    radix: tuple[int, ...] | None
    first_coordinate: Coordinate | None
    second_coordinate: Coordinate | None
    tick_delta: int | None


@dataclass(frozen=True, slots=True)
class Region:
    square: Square
    identity_l1: tuple[int, ...]  # all ordered D pairs; same source coordinates
    mean_change: Fraction
    selected: bool = False


@dataclass(frozen=True, slots=True)
class Hypothesis:
    square: Square
    formula: Formula  # existing native signed Tree, adjacent index step only


@dataclass(frozen=True, slots=True)
class CropRef:
    frame: VisualFrameRef
    square: Square
    rgb_sha256: str  # row-major RGB24 of actual square view; not new observation


@dataclass(frozen=True, slots=True)
class PairScore:
    first_ref: str
    second_ref: str
    status: str
    displacement: Cell | None
    source: CropRef | None
    target: CropRef | None
    identity_source: CropRef | None  # second frame at Q
    identity_target: CropRef | None  # first frame at Q+d
    cells: int
    correspondence_l1: int | None
    identity_source_l1: int | None
    identity_target_l1: int | None
    gain: int | None


@dataclass(frozen=True, slots=True)
class Proposal:
    hypothesis: Hypothesis
    pair_index: int
    score: PairScore
    selected: bool = False


@dataclass(frozen=True, slots=True)
class Assessment:
    hypothesis: Hypothesis
    scores: tuple[PairScore, ...]
    complete: bool
    total_gain: int | None
    normalized_gain: Fraction | None
    wins: int
    losses: int
    status: str


@dataclass(frozen=True, slots=True)
class Study:
    scope: VisualScope
    source_sha256: str
    status: str
    reason: str
    discovery_references: tuple[VisualFrameRef, ...]
    discovery_pairs: tuple[Pair, ...]
    sides: tuple[int, ...]
    regions: tuple[Region, ...]
    proposals: tuple[Proposal, ...]
    discovery_candidates: tuple[Assessment, ...]
    sealed: tuple[Hypothesis, ...] = ()
    sealed_at: float | None = None
    request: ObservationRequest | None = None
    extension_status: str | None = None
    extension_reason: str | None = None
    extension_received_at: float | None = None
    validation_references: tuple[VisualFrameRef, ...] = ()
    validation_pairs: tuple[Pair, ...] = ()
    validation_candidates: tuple[Assessment, ...] = ()
    survivors: tuple[Hypothesis, ...] = ()
    extension_new_references: int = 0
    extension_reused_references: int = 0
    work: Work = Work()
    vocabulary: str = VERSION


@dataclass
class _Job:
    current: Study
    meter: _Meter
    representation: tuple


def _measure(a, b, sq, meter):
    meter.take("l1_cells", sq.cells)
    value = _l1(a, b)
    meter.check()
    return value


def _crop(frame, sq, view, meter):
    meter.take("hash_cells", sq.cells)
    value = sha256(view.tobytes(order="C")).hexdigest()
    meter.check()
    return CropRef(frame, sq, value)


def _pairs(refs, meter):
    result = []
    for f, s in zip(refs[:-1], refs[1:], strict=True):
        meter.take("pairs")
        result.append(Pair(f, s, *_pair_times(f, s)))
    return tuple(result)


def _offsets(side):
    # Supplied dyadic signed displacement vocabulary. Not exhaustive motion.
    step = 1
    while step <= max(1, side//4):
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dx or dy:
                    yield dx, dy
        step *= 2


def _places(extent, side, count):
    return tuple(dict.fromkeys((extent-side)*i//(count-1) for i in range(count))) if count > 1 else ((extent-side)//2,)


def _sides(w, h, n, limits):
    # Reduce scale only by the public dimensions and conservative operation
    # bound; no observed target or threshold is supplied by the caller.
    largest = min(w, h)//2
    while largest >= 2:
        sides = tuple(dict.fromkeys((largest, max(1, largest//2))))
        # D baseline ranking, anchor-pair proposal (2 comparisons+4 crop
        # hashes), full assessments; reserve all max-rival future V scores.
        cost = sum(s*s*(limits.positions_per_axis**2*n +
                   limits.regions_per_scale*(6*len(tuple(_offsets(s))) +
                   limits.candidates_per_region*6*n)) for s in sides)
        cost += largest*largest*7*limits.max_pairs*limits.max_rivals
        if cost <= limits.max_exact_cells:
            return sides
        largest //= 2
    return ()


def _regions(w, h, sides, pairs, arrays, meter, result):
    for side in sides:
        candidates = []
        for y in _places(h, side, meter.limits.positions_per_axis):
            for x in _places(w, side, meter.limits.positions_per_axis):
                sq = Square(x, y, side)
                changes = tuple(_measure(sq.view(a), sq.view(b), sq, meter)
                                for a, b in zip(arrays[:-1], arrays[1:], strict=True))
                meter.take("regions")
                region = Region(sq, changes, Fraction(sum(changes), sq.cells*len(pairs)))
                candidates.append(region)
                result.append(region)
        # Highest observed variation per unit support is a provided exploration
        # prior, not enough to establish a meaningful object. Uniform unchanged
        # supports cannot yield strict gains against identity.
        selected = sorted((r for r in candidates if r.mean_change > 0),
                          key=lambda r: (-r.mean_change, r.square))[:meter.limits.regions_per_scale]
        selected_set = set(selected)
        for i in range(len(result)-len(candidates), len(result)):
            if result[i] in selected_set:
                meter.take("selected_regions")
                result[i] = replace(result[i], selected=True)


def _score(hyp, pair, a, b, meter, source_identity=None):
    shift, status = hyp.formula.displacement(pair, meter)
    q = hyp.square
    dest = q.translated(shift, pair.first.width, pair.first.height) if shift is not None else None
    if dest is None:
        return PairScore(pair.first.ref_id, pair.second.ref_id, status if shift is None else "out_of_bounds",
                         shift, None, None, None, None, 0, None, None, None, None)
    sa, sb, da, db = q.view(a), q.view(b), dest.view(a), dest.view(b)
    bs = _measure(sa, sb, q, meter) if source_identity is None else source_identity
    bd = _measure(da, db, dest, meter)
    m = _measure(sa, db, q, meter)
    return PairScore(pair.first.ref_id, pair.second.ref_id, "scored", shift,
                     _crop(pair.first, q, sa, meter), _crop(pair.second, dest, db, meter),
                     _crop(pair.second, q, sb, meter), _crop(pair.first, dest, da, meter),
                     q.cells, m, bs, bd, min(bs, bd)-m)


def _proposals(region, pairs, arrays, meter, result):
    # Choose genuinely observed D pair with strongest local change (ties by
    # actual chronological index), not an externally supplied target frame.
    i = max(range(len(pairs)), key=lambda j: (region.identity_l1[j], -j))
    start = len(result)
    for dx, dy in _offsets(region.square.side):
        meter.take("proposed_shifts")
        h = Hypothesis(region.square, Formula("index", Fraction(dx), Fraction(dy)))
        score = _score(h, pairs[i], arrays[i], arrays[i+1], meter, region.identity_l1[i])
        result.append(Proposal(h, i, score))
    selected = sorted((p for p in result[start:] if p.score.gain is not None),
                      key=lambda p: (-p.score.gain, p.score.displacement))[:meter.limits.candidates_per_region]
    selected_set = set(selected)
    for j in range(start, len(result)):
        if result[j] in selected_set:
            result[j] = replace(result[j], selected=True)


def _assessment(h, pairs, arrays, meter, region=None, proposal=None):
    scores = []
    for i, p in enumerate(pairs):
        if proposal is not None and proposal.pair_index == i:
            meter.take("reused_pair_scores")
            scores.append(proposal.score)
        else:
            scores.append(_score(h, p, arrays[i], arrays[i+1], meter,
                                 region.identity_l1[i] if region is not None else None))
    complete = bool(scores) and all(s.status == "scored" for s in scores)
    wins = sum(s.gain is not None and s.gain > 0 for s in scores)
    losses = sum(s.gain is not None and s.gain < 0 for s in scores)
    gain = sum(s.gain for s in scores) if complete else None
    norm = Fraction(gain, h.square.cells*len(scores)) if gain is not None else None
    status = "partial" if not complete else "gain" if gain > 0 and wins >= 2 and wins > losses else "rejected"
    meter.take("evaluated_models")
    return Assessment(h, tuple(scores), complete, gain, norm, wins, losses, status)


def _matches(scope, evidence, admission):
    refs = admission.references
    return (admission.status in {"admitted", "partial_raw"} and admission.scope == scope and
            admission.source_sha256 == evidence.source_sha256 and admission.new_references == len(refs) and
            not admission.reused_references and bool(refs) and evidence.status in {"sampled", "complete"} and
            len(refs) == len(evidence.frames) and
            all(r.index == evidence.start_index+i and r.source_sha256 == evidence.source_sha256 and
                r.decoder == evidence.decoder and r.stream_index == evidence.stream_index and
                r.rgb_sha256 == f.sha256 and r.width == f.width and r.height == f.height and
                r.index == f.index and r.pts == f.pts and r.time_base == f.time_base and
                r.gif_info == f.gif_info and r.gif_sequence == evidence.gif_sequence
                for i, (r, f) in enumerate(zip(refs, evidence.frames, strict=True))))


class SquareResearch:
    """One scoped investigation per source, bounded receipt storage.

    Admitted raw windows remain facts. The square views never enter the raw
    observation ledger as separate images. The candidate family and ranking
    prior are supplied tools; only the selected square and displacement are
    empirically estimated. A positive new-window score is source-conditional.
    """
    def __init__(self, limits: SquareLimits = SquareLimits(), max_records: int = 16):
        if type(limits) is not SquareLimits or type(max_records) is not int or not 1 <= max_records <= 16:
            raise ValueError("Bounded native square ledger required")
        self.limits, self.max_records = limits, max_records
        self._jobs = OrderedDict()

    def snapshot(self, scope):
        return tuple(j.current for (s, _), j in self._jobs.items() if s == scope)

    def begin(self, memory: SpatialObservationMemory, scope: VisualScope, evidence: VideoEvidence,
              admission: VisualAdmission, sensor_limits: VideoLimits, *, deadline: float):
        key = (scope, evidence.source_sha256)
        if key in self._jobs or not _matches(scope, evidence, admission):
            return None
        refs = admission.references
        meter = _Meter(deadline, self.limits)
        arrays = _arrays(memory, scope, refs, self.limits)
        pairs = sides = sealed = ()
        regions, proposals, records = [], [], []
        request = sealed_at = None
        status, reason = "insufficient_observations", "Need at least three actual adjacent resident frames"
        try:
            meter.check()
            if arrays is not None:
                pairs = _pairs(refs, meter)
                w, h = evidence.width, evidence.height
                sides = _sides(w, h, len(pairs), self.limits)
                status, reason = "budget_geometry", "No feasible square catalogue under shared comparison cap"
                if sides:
                    _regions(w, h, sides, pairs, arrays, meter, regions)
                    for region in regions:
                        if region.selected:
                            _proposals(region, pairs, arrays, meter, proposals)
                    by_square = {r.square: r for r in regions}
                    for proposal in proposals:
                        if proposal.selected:
                            hyp = proposal.hypothesis
                            records.append(_assessment(hyp, pairs, arrays, meter, by_square[hyp.square], proposal))
                    eligible = [r for r in records if r.status == "gain"]
                    status, reason = "no_supported_hypothesis", "No repeated strict D gain against both equal-support identity controls"
                    if eligible:
                        best = max(r.normalized_gain for r in eligible)
                        tied = tuple(r.hypothesis for r in eligible if r.normalized_gain == best)
                        if len(tied) > self.limits.max_rivals:
                            status, reason = "ambiguous_candidates", "Exact normalized D gains tied beyond validation capacity"
                        else:
                            sealed, sealed_at = tied, monotonic()
                            start = evidence.start_index+len(evidence.frames)
                            count = min(sensor_limits.max_frames, sensor_limits.max_rgb_bytes//(3*w*h), self.limits.max_pairs+1)
                            if evidence.gif_sequence is not None:
                                count = min(count, evidence.gif_window_capacity or 0, evidence.gif_sequence.frame_count-start)
                            need_per_pair = 7*sum(hyp.square.cells for hyp in sealed)
                            count = min(count, 1+(self.limits.max_exact_cells-meter.n["exact_cells"])//need_per_pair)
                            already = any(r.source_sha256 == evidence.source_sha256 and r.stream_index == evidence.stream_index and
                                          r.decoder == evidence.decoder and start <= r.index < start+count
                                          for r in memory.references(scope))
                            status, reason = "no_new_origin", "No sufficient untouched continuation within shared cap"
                            if not evidence.end_reached and count >= 3 and not already:
                                meter.check()
                                request = ObservationRequest(evidence.source_sha256, start, count,
                                    "new raw adjacent-frame origins to test sealed fixed-square correspondence", monotonic())
                                status, reason = "requested", request.reason
        except _Stop:
            status, reason = "exhausted", f"shared square budget: {meter.stopped}"
        if monotonic() >= deadline:
            meter.stopped = meter.stopped or "deadline"
            status, reason, request = "exhausted", f"shared square budget: {meter.stopped}", None
        result = Study(scope, evidence.source_sha256, status, reason, refs, pairs, sides, tuple(regions),
                       tuple(proposals), tuple(records), sealed, sealed_at, request, work=meter.snap())
        while len(self._jobs) >= self.max_records:
            self._jobs.popitem(last=False)
        self._jobs[key] = _Job(result, meter, _representation(evidence))
        return result

    def finish(self, memory: SpatialObservationMemory, study: Study, evidence: VideoEvidence, *, admit):
        job = self._jobs.get((study.scope, study.source_sha256))
        if job is None or job.current is not study or study.status != "requested" or study.request is None or not study.sealed:
            raise ValueError("Only outstanding current square request can be fulfilled")
        request, meter, received = study.request, job.meter, monotonic()
        status, reason = "unknown", "No complete untouched square validation window"
        refs = pairs = survivors = ()
        records = []
        new = reused = 0
        if received >= meter.deadline:
            meter.stopped = meter.stopped or "deadline"
        if (evidence.source_sha256 != request.source_sha256 or evidence.start_index != request.start_index or
                len(evidence.frames) > request.maximum_frames):
            reason = "Sensor response did not match sealed square request"
        elif meter.stopped or not evidence.frames:
            status = "exhausted" if meter.stopped or evidence.status == "timeout" else "unknown"
            reason = "No actual continuation within shared deadline"
        elif _representation(evidence) != job.representation:
            reason = "Sensor response changed sealed raw representation"
        else:
            admission = admit(study.scope, evidence, deadline=meter.deadline)
            refs, new, reused = admission.references, admission.new_references, admission.reused_references
            prior = {r.ref_id for r in study.discovery_references}
            arrays = _arrays(memory, study.scope, refs, self.limits)
            if (len(refs) == request.maximum_frames and _matches(study.scope, evidence, admission) and
                    not prior.intersection(r.ref_id for r in refs) and arrays is not None):
                try:
                    pairs = _pairs(refs, meter)
                    for h in study.sealed:
                        records.append(_assessment(h, pairs, arrays, meter))
                    meter.check()
                    if any(not a.complete for a in records):
                        reason = "Partial correspondence prevents complete rival comparison"
                    else:
                        survivors = tuple(a.hypothesis for a in records if a.status == "gain")
                        status = "ambiguous_gain" if len(survivors) > 1 else "conditional_gain" if survivors else "residual_rejected"
                        reason = ("Sealed fixed-square hypotheses improved these actual V pairs, not a tracked object or universal law"
                                  if survivors else "No sealed fixed-square hypothesis improved both identity controls on actual V")
                except _Stop:
                    status, reason = "exhausted", f"shared square budget: {meter.stopped}"
            else:
                reason = "Window short, previously observed, inconsistent, or raw bytes unavailable"
        if monotonic() >= meter.deadline:
            meter.stopped = meter.stopped or "deadline"
            status, reason, survivors = "exhausted", f"shared square budget: {meter.stopped}", ()
        result = replace(study, status=status, reason=reason, extension_status=evidence.status,
                         extension_reason=evidence.reason, extension_received_at=received,
                         validation_references=refs, validation_pairs=pairs, validation_candidates=tuple(records),
                         survivors=survivors, extension_new_references=new, extension_reused_references=reused,
                         work=meter.snap())
        job.current = result
        return result
