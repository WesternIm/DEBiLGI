"""Open-loop moving square views on the native raw observation lattice.

The fixed-square experiment's D geometry and local anchor proposals are
reused. A candidate's square then moves with its exact signed index formula.
The D path is a retrospective fit; a prospective V path is frozen before
any new observation. No reanchoring, object tracker, identity claim or
synthetic observation is supplied. Actual pixel evidence can reject a path.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from time import monotonic

from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualAdmission, VisualFrameRef, VisualScope
from debilgi.cognition.visual_motion import Formula, _RATE, _Stop, _arrays, _representation
from debilgi.cognition.visual_research import ObservationRequest
from debilgi.cognition.visual_square import (
    Hypothesis as FixedHypothesis, Pair, PairScore,
    Proposal, Region, Square, SquareResearch, Work, _Job, _Meter, _matches,
    _offsets, _pairs, _proposals, _regions, _score,
)
from debilgi.play.media import VideoEvidence, VideoLimits
from debilgi.reckoning.grid import Cell

VERSION = "bounded-open-loop-moving-square-v1"
FORWARD_VERSION = "observation-anchored-open-loop-moving-square-v1"
FIXED_HORIZONS = (1, 2, 4)


@dataclass(frozen=True, slots=True)
class Hypothesis:
    anchor: Square
    anchor_ref: VisualFrameRef
    formula: Formula

    def __post_init__(self):
        if self.formula.clock != "index":
            raise ValueError("Moving square needs an exact signed index-step hypothesis")


@dataclass(frozen=True, slots=True)
class PathPoint:
    index: int
    origin: Cell  # signed, even when hypothesized position is outside the observed canvas
    side: int
    in_bounds: bool

    def square(self) -> Square | None:
        return Square(*self.origin, self.side) if self.in_bounds else None


@dataclass(frozen=True, slots=True)
class Path:
    hypothesis: Hypothesis
    points: tuple[PathPoint, ...]


@dataclass(frozen=True, slots=True)
class InternalSupport:
    # Validation pairs with BOTH origins newly observed; bridge excluded.
    score_count: int
    complete: bool
    total_gain: int | None
    normalized_gain: Fraction | None
    wins: int
    losses: int
    status: str


@dataclass(frozen=True, slots=True)
class DiscoverySupport:
    # This is evidence attribution for a hypothesis, not a birth/absence claim.
    first_ref: VisualFrameRef
    unassigned_prehistory: tuple[VisualFrameRef, ...]
    selected_at: float
    pair_count: int
    total_discovery_pairs: int
    prehistory_status: str = "unresolved_no_claim"


@dataclass(frozen=True, slots=True)
class Horizon:
    hypothesis: Hypothesis
    offset: int  # measured from the last D frame, after commitment
    target_index: int
    target: PathPoint | None
    status: str
    expected_pairs: int
    scored_pairs: int
    total_gain: int | None
    normalized_gain: Fraction | None


@dataclass(frozen=True, slots=True)
class Assessment:
    path: Path
    scores: tuple[PairScore, ...]
    complete: bool
    total_gain: int | None
    normalized_gain: Fraction | None
    wins: int
    losses: int
    status: str
    internal: InternalSupport | None = None  # V only, not a D score
    discovery_support: DiscoverySupport | None = None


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
    proposals: tuple[Proposal, ...]  # inherited fixed-square local anchor scores
    discovery_candidates: tuple[Assessment, ...]
    sealed: tuple[Hypothesis, ...] = ()
    sealed_at: float | None = None
    planned_paths: tuple[Path, ...] = ()  # includes D-last and full prospective horizon before any read
    planned_new_count: int = 0
    in_bounds_new_prefix: int = 0
    request: ObservationRequest | None = None
    extension_status: str | None = None
    extension_reason: str | None = None
    extension_received_at: float | None = None
    validation_references: tuple[VisualFrameRef, ...] = ()  # strictly new
    validation_pairs: tuple[Pair, ...] = ()  # D-last -> first new bridge, then internal new pairs
    validation_candidates: tuple[Assessment, ...] = ()
    survivors: tuple[Hypothesis, ...] = ()
    extension_new_references: int = 0
    extension_reused_references: int = 0
    work: Work = Work()
    vocabulary: str = VERSION
    selected_at: float | None = None
    horizons: tuple[Horizon, ...] = ()
    source_future_count: int | None = None  # known complete GIF descriptor count, not acquired pixels


def _path(hyp, indices, width, height, meter):
    points = []
    for i in indices:
        # Signed delta includes earlier D frames. This is the native exact
        # signed multiply Tree, not a best-match of a newly read frame.
        delta = Fraction(i-hyp.anchor_ref.index)
        meter.take("tree_evaluations", 2)
        dx = Fraction(_RATE({"rate": hyp.formula.rate_x, "delta": delta}))
        dy = Fraction(_RATE({"rate": hyp.formula.rate_y, "delta": delta}))
        if dx.denominator != 1 or dy.denominator != 1:
            raise ValueError("Index-step path must be exactly integral")
        x, y = hyp.anchor.x+int(dx), hyp.anchor.y+int(dy)
        s = hyp.anchor.side
        points.append(PathPoint(i, (x, y), s, 0 <= x <= width-s and 0 <= y <= height-s))
    return Path(hyp, tuple(points))


def _sides(w, h, n, limits):
    # Same catalog as fixed square; account for one extra identity evaluation
    # when the source support moves. V has at most max_pairs comparisons incl
    # bridge. Reserve all possible sealed rivals under the unchanged cell cap.
    largest = min(w, h)//2
    while largest >= 2:
        sides = tuple(dict.fromkeys((largest, max(1, largest//2))))
        cost = sum(s*s*(limits.positions_per_axis**2*n +
                   limits.regions_per_scale*(6*len(tuple(_offsets(s))) +
                   limits.candidates_per_region*7*n)) for s in sides)
        cost += largest*largest*7*limits.max_pairs*limits.max_rivals
        if cost <= limits.max_exact_cells:
            return sides
        largest //= 2
    return ()


def _assessment(path, pairs, arrays, meter, proposal=None, *, pair_offset=0):
    scores = []
    hyp = path.hypothesis
    if len(path.points) != len(pairs)+1:
        raise ValueError("Path must cover every actual comparison index")
    for i, p in enumerate(pairs):
        q, dest = path.points[i:i+2]
        if (q.index, dest.index) != (p.first.index, p.second.index):
            raise ValueError("Actual pair does not match the sealed coordinate path")
        if proposal is not None and proposal.pair_index == i + pair_offset:
            # The exact anchor pair in D is identical to the fixed-square
            # proposal. No second computation or invented support.
            s = proposal.score
            if (s.status != "scored" or s.source.square != q.square() or
                    s.target.square != dest.square() or s.first_ref != p.first.ref_id or s.second_ref != p.second.ref_id):
                raise ValueError("Anchor score does not match inferred D path")
            meter.take("reused_pair_scores")
        elif not q.in_bounds or not dest.in_bounds:
            shift, status = hyp.formula.displacement(p, meter)
            s = PairScore(p.first.ref_id, p.second.ref_id,
                          status if shift is None else "out_of_bounds",
                          shift, None, None, None, None, 0, None, None, None, None)
        else:
            # Reuse the original equal-area source/destination controls and
            # four exact crop references, now at Q_i and Q_(i+1).
            s = _score(FixedHypothesis(q.square(), hyp.formula), p, arrays[i], arrays[i+1], meter)
            if s.status != "scored" or s.source.square != q.square() or s.target.square != dest.square():
                raise ValueError("Actual crop comparison differs from the mathematical path")
        scores.append(s)
    complete = bool(scores) and all(s.status == "scored" for s in scores)
    wins = sum(s.gain is not None and s.gain > 0 for s in scores)
    losses = sum(s.gain is not None and s.gain < 0 for s in scores)
    gain = sum(s.gain for s in scores) if complete else None
    norm = Fraction(gain, hyp.anchor.cells*len(scores)) if gain is not None else None
    status = "partial" if not complete else "gain" if gain > 0 and wins >= 2 and wins > losses else "rejected"
    meter.take("evaluated_models")
    return Assessment(path, tuple(scores), complete, gain, norm, wins, losses, status)


def _internal_support(assessment):
    scores = assessment.scores[1:]  # do not let the previous known D anchor license V
    complete = bool(scores) and all(s.status == "scored" for s in scores)
    wins = sum(s.gain is not None and s.gain > 0 for s in scores)
    losses = sum(s.gain is not None and s.gain < 0 for s in scores)
    gain = sum(s.gain for s in scores) if complete else None
    norm = Fraction(gain, assessment.path.hypothesis.anchor.cells*len(scores)) if gain is not None else None
    status = "partial" if not complete else "gain" if gain > 0 and wins >= 2 and wins > losses else "rejected"
    return InternalSupport(len(scores), complete, gain, norm, wins, losses, status)


def _horizons(study: Study, records=()) -> tuple[Horizon, ...]:
    """Fixed evaluation offsets, never a license to shorten a horizon.

    Missing scores stay missing; no padded data or clipped coordinates.
    The bridge is included in each prefix, exactly as in full V.
    """
    result = []
    if not study.discovery_references:
        return ()
    last = study.discovery_references[-1].index
    for hyp in study.sealed:
        plan = next((p for p in study.planned_paths if p.hypothesis == hyp), None)
        assessment = next((a for a in records if a.path.hypothesis == hyp), None)
        for extent in FIXED_HORIZONS:
            target = plan.points[extent] if plan is not None and extent < len(plan.points) else None
            scores = () if assessment is None else assessment.scores[:extent]
            scored = sum(s.status == "scored" for s in scores)
            total = norm = None
            if study.source_future_count is not None and extent > study.source_future_count:
                status = "insufficient_future"
            elif target is None:
                status = "not_planned"
            elif not target.in_bounds:
                status = "target_out_of_bounds"
            elif not all(p.in_bounds for p in plan.points[:extent+1]):
                status = "prefix_out_of_bounds"
            elif len(scores) < extent:
                status = "not_observed"
            elif scored != extent:
                status = "partial"
            else:
                status = "scored"
                total = sum(s.gain for s in scores)
                norm = Fraction(total, hyp.anchor.cells*extent)
            result.append(Horizon(hyp, extent, last+extent, target, status,
                                  extent, scored, total, norm))
    return tuple(result)


class MovingSquareResearch(SquareResearch):
    """In-process owner of an explicitly selected offline investigation.

    Reuses the fixed-square scoped receipt ownership, raw references, exact
    comparisons, D region ranking and bounded offset proposal grammar.
    No mutable path-update or feedback policy is mixed with prospective V.
    """
    def begin(self, memory: SpatialObservationMemory, scope: VisualScope, evidence: VideoEvidence,
              admission: VisualAdmission, sensor_limits: VideoLimits, *, deadline: float, forward_only: bool = False):
        key = (scope, evidence.source_sha256)
        if key in self._jobs or not _matches(scope, evidence, admission):
            return None
        refs = admission.references
        meter = _Meter(deadline, self.limits)
        arrays = _arrays(memory, scope, refs, self.limits)
        pairs = sides = sealed = plans = ()
        regions, proposals, records = [], [], []
        request = sealed_at = selected_at = None
        planned_count = prefix = 0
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
                    for proposal in proposals:
                        if proposal.selected:
                            hyp = Hypothesis(proposal.hypothesis.square, pairs[proposal.pair_index].first,
                                             proposal.hypothesis.formula)
                            if forward_only:
                                # Anchor position comes from the native D
                                # proposal as before. No search for easier cutpoints.
                                k = proposal.pair_index
                                support = DiscoverySupport(refs[k], refs[:k], monotonic(), len(pairs)-k, len(pairs))
                                path = _path(hyp, (r.index for r in refs[k:]), w, h, meter)
                                assessment = _assessment(path, pairs[k:], arrays[k:], meter, proposal, pair_offset=k)
                                if support.pair_count < 2:
                                    assessment = replace(assessment, status="insufficient_support")
                                records.append(replace(assessment, discovery_support=support))
                            else:
                                path = _path(hyp, (r.index for r in refs), w, h, meter)
                                records.append(_assessment(path, pairs, arrays, meter, proposal))
                    eligible = [r for r in records if r.status == "gain"]
                    status, reason = "no_supported_hypothesis", "No complete moving D path with repeated strict gain against both local identities"
                    if eligible:
                        best = max(r.normalized_gain for r in eligible)
                        tied = tuple(r.path.hypothesis for r in eligible if r.normalized_gain == best)
                        if len(tied) > self.limits.max_rivals:
                            status, reason = "ambiguous_candidates", "Exact normalized D gains tied beyond validation capacity"
                        else:
                            sealed = tied
                            selected_at = monotonic()
                            start = evidence.start_index+len(evidence.frames)
                            # One retained previous actual D origin is needed
                            # for the bridge; max_pairs is unchanged.
                            count = min(sensor_limits.max_frames, sensor_limits.max_rgb_bytes//(3*w*h), self.limits.max_pairs)
                            if evidence.gif_sequence is not None:
                                count = min(count, evidence.gif_window_capacity or 0, evidence.gif_sequence.frame_count-start)
                            need_per_pair = 7*sum(hyp.anchor.cells for hyp in sealed)
                            count = min(count, (self.limits.max_exact_cells-meter.n["exact_cells"])//need_per_pair)
                            planned_count = 0 if evidence.end_reached else max(0, count)
                            prefix = planned_count
                            if planned_count:
                                # Frozen hypothetical positions for the entire
                                # offered horizon, including any unsupported
                                # suffix. Geometry is known before V; there
                                # is no pixel/target-based horizon selection.
                                plans = tuple(_path(hyp, range(start-1, start+planned_count), w, h, meter)
                                              for hyp in sealed)
                                for plan in plans:
                                    if not plan.points[0].in_bounds:
                                        raise ValueError("A complete D path must end in bounds")
                                    for j, point in enumerate(plan.points[1:]):
                                        if not point.in_bounds:
                                            prefix = min(prefix, j)
                                            break
                            sealed_at = monotonic()
                            already = any(r.source_sha256 == evidence.source_sha256 and r.stream_index == evidence.stream_index and
                                          r.decoder == evidence.decoder and start <= r.index < start+prefix
                                          for r in memory.references(scope))
                            status, reason = "no_new_origin", "No sufficient untouched continuation within shared cap"
                            if planned_count >= 3 and prefix < 3:
                                status, reason = "path_out_of_bounds", "Sealed mathematical path leaves the known canvas before enough new comparisons"
                            elif prefix >= 3 and not already:
                                meter.check()
                                request = ObservationRequest(evidence.source_sha256, start, prefix,
                                    "new raw origins for the sealed moving-square path and D-to-V bridge", monotonic())
                                status, reason = "requested", request.reason
        except _Stop:
            status, reason = "exhausted", f"shared moving square budget: {meter.stopped}"
        if monotonic() >= deadline:
            meter.stopped = meter.stopped or "deadline"
            status, reason, request = "exhausted", f"shared moving square budget: {meter.stopped}", None
        result = Study(scope, evidence.source_sha256, status, reason, refs, pairs, sides, tuple(regions),
                       tuple(proposals), tuple(records), sealed, sealed_at, plans, planned_count, prefix,
                       request, work=meter.snap(),
                       vocabulary=FORWARD_VERSION if forward_only else VERSION,
                       selected_at=selected_at if forward_only else None,
                       source_future_count=(max(0, evidence.gif_sequence.frame_count - evidence.start_index - len(evidence.frames))
                                            if forward_only and evidence.gif_sequence is not None else None))
        if forward_only:
            result = replace(result, horizons=_horizons(result))
        while len(self._jobs) >= self.max_records:
            self._jobs.popitem(last=False)
        self._jobs[key] = _Job(result, meter, _representation(evidence))
        return result

    def finish(self, memory: SpatialObservationMemory, study: Study, evidence: VideoEvidence, *, admit):
        job = self._jobs.get((study.scope, study.source_sha256))
        if (job is None or job.current is not study or study.status != "requested" or study.request is None or
                not study.sealed or len(study.planned_paths) != len(study.sealed)):
            raise ValueError("Only outstanding current moving square request can be fulfilled")
        request, meter, received = study.request, job.meter, monotonic()
        status, reason = "unknown", "No complete untouched moving square validation window"
        refs = pairs = survivors = ()
        records = []
        new = reused = 0
        if received >= meter.deadline:
            meter.stopped = meter.stopped or "deadline"
        if (evidence.source_sha256 != request.source_sha256 or evidence.start_index != request.start_index or
                len(evidence.frames) > request.maximum_frames):
            reason = "Sensor response did not match sealed moving square request"
        elif meter.stopped or not evidence.frames:
            status = "exhausted" if meter.stopped or evidence.status == "timeout" else "unknown"
            reason = "No actual continuation within shared deadline"
        elif _representation(evidence) != job.representation:
            reason = "Sensor response changed sealed raw representation"
        else:
            admission = admit(study.scope, evidence, deadline=meter.deadline)
            refs, new, reused = admission.references, admission.new_references, admission.reused_references
            prior = {r.ref_id for r in study.discovery_references}
            # The last D observation is a disclosed, reused bridge origin,
            # not an additional new V raw receipt. If eviction removed it,
            # refuse the comparison rather than reconstruct old pixels.
            combined = (study.discovery_references[-1],) + refs
            arrays = _arrays(memory, study.scope, combined, self.limits)
            if (len(refs) == request.maximum_frames and _matches(study.scope, evidence, admission) and
                    not prior.intersection(r.ref_id for r in refs) and arrays is not None):
                try:
                    pairs = _pairs(combined, meter)
                    for hyp, plan in zip(study.sealed, study.planned_paths, strict=True):
                        # Exact sealed path, only the predetermined inbounds
                        # prefix requested. No post-observation path fitting.
                        if plan.hypothesis != hyp or len(plan.points) < len(combined):
                            raise ValueError("Invalid sealed path")
                        fixed = Path(hyp, plan.points[:len(combined)])
                        assessment = _assessment(fixed, pairs, arrays, meter)
                        records.append(replace(assessment, internal=_internal_support(assessment)))
                    meter.check()
                    if any(not a.complete or a.internal is None or not a.internal.complete for a in records):
                        reason = "Partial path prevents complete rival comparison"
                    else:
                        # A strong D-last bridge alone cannot stand in for
                        # independent-from-D repeated new-new pixel evidence.
                        survivors = tuple(a.path.hypothesis for a in records if a.status == "gain" and a.internal.status == "gain")
                        status = "ambiguous_gain" if len(survivors) > 1 else "conditional_gain" if survivors else "residual_rejected"
                        reason = ("Sealed moving-square path improved full V and repeated wholly-new V pairs; not object identity or physical motion"
                                  if survivors else "No sealed moving-square path met both full V and wholly-new V repeated-gain criteria")
                except _Stop:
                    status, reason = "exhausted", f"shared moving square budget: {meter.stopped}"
            else:
                reason = "Window short, previously observed, inconsistent, or bridge/raw bytes unavailable"
        if monotonic() >= meter.deadline:
            meter.stopped = meter.stopped or "deadline"
            status, reason, survivors = "exhausted", f"shared moving square budget: {meter.stopped}", ()
        result = replace(study, status=status, reason=reason, extension_status=evidence.status,
                         extension_reason=evidence.reason, extension_received_at=received,
                         validation_references=refs, validation_pairs=pairs, validation_candidates=tuple(records),
                         survivors=survivors, extension_new_references=new, extension_reused_references=reused,
                         work=meter.snap())
        if study.vocabulary == FORWARD_VERSION:
            result = replace(result, horizons=_horizons(result, records))
        job.current = result
        return result
