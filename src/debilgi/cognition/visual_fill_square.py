"""Seed-connected masks inside explicitly selected native square views.

This bounded tool explores observed color/neighbor relations. It supplies
a mathematical search family, not a learned foreground or semantic mask.
No generated image, clipping, recoloring or fictitious raw observation.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from heapq import heappop, heappush
from time import monotonic

import numpy as np

from debilgi.cognition.spatial_memory import SpatialObservationMemory, VisualAdmission, VisualScope, VisualFrameRef
from debilgi.cognition.structural_vision import Region as MaskRegion, _hash, _source, _local_mask
from debilgi.cognition.visual_motion import _Stop, _arrays, _representation
from debilgi.cognition.visual_moving_square import _sides
from debilgi.cognition.visual_square import (
    Pair, Region, Proposal, Square, SquareResearch, Work, _Job, _Meter,
    _matches, _pairs, _proposals, _regions,
)
from debilgi.play.media import VideoEvidence, VideoLimits
from debilgi.reckoning.grid import Cell, COUNTS

VERSION = "seed-connected-square-observed-levels-v1"


@dataclass(frozen=True, slots=True)
class FillLimits:
    max_rivals_per_view: int = 3
    max_graph_steps: int = 2_000_000
    max_runs: int = 24_000
    max_figure_cells: int = 400_000


@dataclass(frozen=True, slots=True)
class FillWork:
    temporal_cells: int = 0
    seed_distance_cells: int = 0
    edge_distances: int = 0
    graph_steps: int = 0
    heap_pops: int = 0
    heap_pushes: int = 0
    neighbor_visits: int = 0
    finalized_cells: int = 0
    map_hash_cells: int = 0
    crop_hash_cells: int = 0
    selected_hash_cells: int = 0
    histogram_cells: int = 0
    mask_scan_cells: int = 0
    masks: int = 0
    retained_runs: int = 0
    figure_cells: int = 0
    stopped: str | None = None


class _FillMeter:
    def __init__(self, square_meter, limits):
        self.square = square_meter
        self.limits = limits
        self.n = {k: 0 for k in FillWork.__dataclass_fields__ if k != "stopped"}

    def check(self):
        self.square.check()

    def add(self, key, n=1, cap=None):
        if cap is not None and self.n[key] + n > cap:
            self.square.stopped = key
            raise _Stop
        self.n[key] += n

    def graph_step(self, key):
        self.add("graph_steps", cap=self.limits.max_graph_steps)
        self.add(key)
        # Cooperative deadline; exact cap checked for every graph operation.
        if self.n["graph_steps"] % 256 == 0:
            self.check()

    def distance(self, key, n):
        self.square.take("l1_cells", n)
        self.add(key, n)

    def digest(self, key, n, a):
        self.square.take("hash_cells", n)
        self.add(key, n)
        result = sha256(a.tobytes(order="C")).hexdigest()
        self.check()
        return result

    def snap(self):
        return FillWork(**self.n, stopped=self.square.stopped)


@dataclass(frozen=True, slots=True)
class Level:
    value: int
    count: int
    cumulative: int
    next_level: int | None
    gap: int | None
    retained: bool = False


@dataclass(frozen=True, slots=True)
class Rival:
    threshold: int
    next_level: int
    gap: int
    region: MaskRegion
    touches_square: bool


@dataclass(frozen=True, slots=True)
class Fill:
    square: Square
    pair_index: int
    frame: VisualFrameRef
    counterpart_ref: VisualFrameRef
    seed_local: Cell
    seed_global: Cell
    seed_rgb: tuple[int, int, int]
    temporal_max: int
    temporal_ties: int
    crop_rgb_sha256: str
    cost_sha256: str  # little-endian uint16 row-major minimax cost chart
    levels: tuple[Level, ...]
    rivals: tuple[Rival, ...]
    omitted_levels: int  # proper (non-full) levels, not omitted measured pixels
    common_core_region_id: str | None
    outer_region_id: str | None
    common_core_cells: int
    disagreement_cells: int  # nested retained alternatives' union minus intersection
    outside_outer_cells: int  # not established background
    outside_square_cells: int  # unexplored by this fill, not established absence
    status: str
    epistemic: str = "conditional_grouping_not_foreground_or_identity"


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
    fills: tuple[Fill, ...]
    work: Work = Work()
    fill_work: FillWork = FillWork()
    vocabulary: str = VERSION


def _cost_chart(rgb, seed, meter):
    """Exact minimax reachability from a real seed on a bounded 4-neighbor grid."""
    n = rgb.shape[0]
    size = n*n
    values = rgb.astype(np.int16)
    x, y = seed
    meter.distance("seed_distance_cells", size)
    seed_distance = np.abs(values-values[y, x]).sum(axis=2, dtype=np.int16)
    meter.distance("edge_distances", 2*n*(n-1))
    # Both endpoint distances prevent a locally smooth chain reaching a
    # color arbitrarily distant from the seed. This is a supplied hypothesis
    # family; alternative metrics are not tested here.
    horizontal = np.maximum(np.abs(values[:, 1:]-values[:, :-1]).sum(axis=2, dtype=np.int16),
                            np.maximum(seed_distance[:, 1:], seed_distance[:, :-1]))
    vertical = np.maximum(np.abs(values[1:]-values[:-1]).sum(axis=2, dtype=np.int16),
                          np.maximum(seed_distance[1:], seed_distance[:-1]))
    meter.check()
    source = y*n+x
    # 766 is the mathematical maximum RGB L1+1, an unreachable sentinel.
    # It is never used as an acceptance threshold.
    labels = [766]*size
    labels[source] = 0
    queue = [(0, source)]
    meter.add("heap_pushes")
    while queue:
        meter.graph_step("heap_pops")
        value, at = heappop(queue)
        if value != labels[at]:
            continue
        meter.add("finalized_cells")
        yy, xx = divmod(at, n)
        neighbors = []
        if xx:
            neighbors.append((at-1, horizontal[yy, xx-1]))
        if xx+1 < n:
            neighbors.append((at+1, horizontal[yy, xx]))
        if yy:
            neighbors.append((at-n, vertical[yy-1, xx]))
        if yy+1 < n:
            neighbors.append((at+n, vertical[yy, xx]))
        for target, weight in neighbors:
            meter.graph_step("neighbor_visits")
            candidate = max(value, int(weight))
            if candidate < labels[target]:
                labels[target] = candidate
                heappush(queue, (candidate, target))
                meter.add("heap_pushes")
    if any(v == 766 for v in labels):
        raise ValueError("Complete square lattice must be connected")
    meter.check()
    return np.asarray(labels, dtype="<u2")


def _levels(cost, meter):
    meter.add("histogram_cells", len(cost))
    histogram = np.bincount(cost, minlength=766)
    attained = np.flatnonzero(histogram)
    cumulative = 0
    out = []
    for i, value in enumerate(attained):
        value = int(value)
        count = int(histogram[value])
        cumulative += count
        next_value = int(attained[i+1]) if i+1 < len(attained) else None
        gap = None if next_value is None else next_value-value
        out.append(Level(value, count, cumulative, next_value, gap))
    # Final level fills the square and provides no discrimination. Include
    # exact seed-level membership if proper, and prefer largest observed
    # gaps, not a fixed RGB distance. Lower threshold is only a stable tie
    # breaker for finite investigation; neither tie is established truth.
    proper = out[:-1]
    cap = meter.limits.max_rivals_per_view
    tested = [proper[0]] if proper else []
    tested += sorted(proper[1:], key=lambda r: (-r.gap, r.value))[:cap-len(tested)]
    wanted = {r.value for r in tested}
    return tuple(replace(r, retained=r.value in wanted) for r in out)


def _fill(q, pair_index, frame, counterpart, rgb, seed, change, ties, meter, capture=None):
    n = q.side
    crop_hash = meter.digest("crop_hash_cells", q.cells, rgb)
    cost = _cost_chart(rgb, seed, meter)
    cost_hash = meter.digest("map_hash_cells", q.cells, cost)
    levels = _levels(cost, meter)
    rivals = []
    raw = rgb.reshape(-1, 3)
    x, y = seed
    for level in levels:
        if not level.retained:
            continue
        meter.check()
        meter.add("mask_scan_cells", q.cells)
        flat = np.flatnonzero(cost <= level.value)
        if len(flat) != level.cumulative:
            raise ValueError("Measured level membership changed")
        local_origin, mask = _local_mask(flat, n)
        meter.add("retained_runs", len(mask.runs), meter.limits.max_runs)
        origin = (q.x+local_origin[0], q.y+local_origin[1])
        counts = ()
        # Same native exact grid Figure/count machinery, with explicit
        # materialization cap rather than interpreting a compressed mask.
        if meter.n["figure_cells"]+mask.area <= meter.limits.max_figure_cells:
            meter.add("figure_cells", mask.area)
            figure = mask.figure()
            counts = tuple((name, fn(figure)) for name, fn in COUNTS.items())
            if dict(counts)["cells"] != mask.area:
                raise ValueError("Native Figure/mask counts disagree")
        ident = _hash((frame.ref_id, origin, mask.shape_sha256))
        selected_hash = meter.digest("selected_hash_cells", mask.area, raw[flat])
        ox, oy = origin
        touches_frame = ox == 0 or oy == 0 or ox+mask.width == frame.width or oy+mask.height == frame.height
        lx, ly = local_origin
        touches_square = lx == 0 or ly == 0 or lx+mask.width == n or ly+mask.height == n
        # The native Region's threshold/outgoing_min refer to the composite
        # edge metric explicitly given by this fill, not a physical contour.
        region = MaskRegion(ident, _source(frame), origin, mask, level.value,
                            level.next_level, level.gap, selected_hash, touches_frame,
                            epistemic="observed_seed_connected_hypothesis", native_counts=counts)
        rivals.append(Rival(level.value, level.next_level, level.gap, region, touches_square))
        meter.add("masks")
    meter.check()
    inner = rivals[0].region if rivals else None
    outer = rivals[-1].region if rivals else None
    inner_area = inner.mask.area if inner else 0
    outer_area = outer.mask.area if outer else 0
    result = Fill(q, pair_index, frame, counterpart, seed, (q.x+x, q.y+y),
                tuple(int(c) for c in rgb[y, x]), change, ties, crop_hash, cost_hash, levels,
                tuple(rivals), len(levels)-1-len(rivals),
                inner.region_id if inner else None, outer.region_id if outer else None,
                inner_area, outer_area-inner_area, q.cells-outer_area,
                frame.width*frame.height-q.cells,
                "conditional_masks" if rivals else "no_discriminating_level")
    if capture is not None:
        capture(result,rgb,cost)
    return result


class FillResearch(SquareResearch):
    """Scoped native receipt owner; only original raw roots are admitted."""
    def __init__(self):
        super().__init__()
        self.fill_limits = FillLimits()

    def begin(self, memory: SpatialObservationMemory, scope: VisualScope, evidence: VideoEvidence,
              admission: VisualAdmission, sensor_limits: VideoLimits, *, deadline: float, capture=None):
        key = (scope, evidence.source_sha256)
        if key in self._jobs or not _matches(scope, evidence, admission):
            return None
        refs = admission.references
        square_meter = _Meter(deadline, self.limits)
        meter = _FillMeter(square_meter, self.fill_limits)
        arrays = _arrays(memory, scope, refs, self.limits)
        pairs = sides = ()
        regions, proposals, fills = [], [], []
        status, reason = "insufficient_observations", "Need at least three resident adjacent raw frames"
        try:
            meter.check()
            if arrays is not None:
                pairs = _pairs(refs, square_meter)
                sides = _sides(evidence.width, evidence.height, len(pairs), self.limits)
                status, reason = "budget_geometry", "No feasible inherited square catalogue"
                if sides:
                    _regions(evidence.width, evidence.height, sides, pairs, arrays, square_meter, regions)
                    selected = [r for r in regions if r.selected]
                    # Inherited native anchor proposal catalogue; no moving
                    # model scoring or V request is performed in this mode.
                    for region in selected:
                        _proposals(region, pairs, arrays, square_meter, proposals)
                    for region in selected:
                        q = region.square
                        k = max(range(len(pairs)), key=lambda j: (region.identity_l1[j], -j))
                        a, b = q.view(arrays[k]), q.view(arrays[k+1])
                        meter.distance("temporal_cells", q.cells)
                        changes = np.abs(a.astype(np.int16)-b.astype(np.int16)).sum(axis=2, dtype=np.int16)
                        change = int(changes.max())
                        # Actual maximal temporal difference supplies an
                        # inquiry seed. It can be background, noise, glare,
                        # motion boundary or anything else. Ties explicit.
                        j = int(np.argmax(changes))
                        ties = int(np.count_nonzero(changes == change))
                        y, x = divmod(j, q.side)
                        if change <= 0:
                            raise ValueError("Selected variation region lacks a changing seed")
                        for frame, counterpart, rgb in ((refs[k], refs[k+1], a), (refs[k+1], refs[k], b)):
                            if capture is None:
                                fills.append(_fill(q, k, frame, counterpart, rgb, (x, y), change, ties, meter))
                            else:
                                fills.append(_fill(q, k, frame, counterpart, rgb, (x, y), change, ties, meter,
                                                   capture=lambda f,v,cost: capture(f,v,cost,changes)))
                    status, reason = "conditional_masks", "Observed conditional seed-connected masks, not object identity"
                    if not any(f.rivals for f in fills):
                        status, reason = "no_discriminating_level", "No proper retained seed-connected level"
        except _Stop:
            status, reason = "exhausted", f"Shared fill budget: {square_meter.stopped}"
        if monotonic() >= deadline:
            square_meter.stopped = square_meter.stopped or "deadline"
            status, reason = "exhausted", f"Shared fill budget: {square_meter.stopped}"
        result = Study(scope, evidence.source_sha256, status, reason, refs, pairs, sides,
                       tuple(regions), tuple(proposals), tuple(fills), square_meter.snap(), meter.snap())
        while len(self._jobs) >= self.max_records:
            self._jobs.popitem(last=False)
        self._jobs[key] = _Job(result, square_meter, _representation(evidence))
        return result
