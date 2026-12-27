"""Bounded investigation of an ordered exact numeric observation domain.

The lattice, read capability, and native Tree/Way grammar are PROVIDED
instruments, not learned semantics. The investigator chooses questions,
variables, formulas and discriminating observations without a caller's goal.
Finite agreement is never a proof of an unobserved physical law.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from fractions import Fraction
import random
from time import monotonic
from typing import TYPE_CHECKING

from debilgi.reckoning import heaps

if TYPE_CHECKING:
    from debilgi.cognition import research_residual as residual
    from debilgi.cognition import research_allocation as allocation

Coord = tuple[int, ...]
Sites = tuple[Coord, Coord, Coord]
VERSION = "ordered-numeric-agenda-v1"


@dataclass(frozen=True, slots=True)
class Axis:
    name: str
    start: int
    length: int

    def __post_init__(self):
        if not self.name or type(self.start) is not int or type(self.length) is not int or self.length < 1:
            raise ValueError("Exact nonempty ordered axis required")


@dataclass(frozen=True, slots=True)
class Sample:
    coordinate: Coord
    value: int
    source: str  # immutable raw observation reference, not a synthetic prediction


@dataclass(frozen=True, slots=True)
class Domain:
    identity: str
    axes: tuple[Axis, ...]
    roots: frozenset[str]
    read: Callable[[Coord], Sample | None] = field(repr=False, compare=False)
    maximum: int | None = None  # declared carrier bound, not semantic meaning

    def __post_init__(self):
        if (not self.identity or not self.axes or len({a.name for a in self.axes}) != len(self.axes)
                or any(type(a) is not Axis for a in self.axes)):
            raise ValueError("Distinct exact domain axes required")

    def contains(self, coord: Coord) -> bool:
        return (len(coord) == len(self.axes) and all(type(v) is int and a.start <= v < a.start + a.length
                    for a, v in zip(self.axes, coord, strict=True)))


@dataclass(frozen=True, slots=True)
class Question:
    axis: str
    step: int
    target_site: int

    @property
    def input_sites(self) -> tuple[int, int]:
        return tuple(i for i in range(3) if i != self.target_site)


@dataclass(frozen=True, slots=True)
class Limits:
    questions: int = 36
    step_levels: int = 3
    discovery_rows: int = 12
    validation_rows: int = 36
    contrast_pool: int = 6
    reads: int = 4096
    tree_evaluations: int = 8192
    generated_trees: int = 512
    placements: int = 4096
    fit_operations: int = 80_000
    allocation_rounds: int = 4
    allocation_rows: int = 16

    def __post_init__(self):
        if any(type(getattr(self, k)) is not int or getattr(self, k) < 1
               for k in self.__dataclass_fields__):
            raise ValueError("Positive exact research limits required")


@dataclass(frozen=True, slots=True)
class Work:
    reads: int
    tree_evaluations: int
    native_operations: int
    generated_trees: int
    placements: int
    stopped: str | None
    fit_operations: int = 0
    unique_observations: int = 0
    observation_roots: int = 0


class _Stopped(Exception):
    pass


class Meter:
    """One absolute deadline and one shared fuel ledger across D, request, V."""
    def __init__(self, deadline: float, limits: Limits = Limits()):
        self.deadline, self.limits = deadline, limits
        self.reads = self.tree_evaluations = self.native_operations = self.generated_trees = self.placements = self.fit_operations = 0
        self.stopped: str | None = None
        self._observed: set[tuple[str,Coord,str]]=set()

    def observed_coordinates(self,identity:str)->frozenset[Coord]:
        return frozenset(c for key,c,_ in self._observed if key==identity)

    def check(self):
        if self.stopped or monotonic() >= self.deadline:
            self.stopped = self.stopped or "deadline"
            raise _Stopped

    def charge(self, key: str, n: int = 1):
        self.check()
        if getattr(self, key) + n > getattr(self.limits, key):
            self.stopped = key
            raise _Stopped
        setattr(self, key, getattr(self, key) + n)

    def snapshot(self) -> Work:
        return Work(self.reads, self.tree_evaluations, self.native_operations,
                    self.generated_trees, self.placements, self.stopped, self.fit_operations,
                    len(self._observed),len({source for _,_,source in self._observed}))

    def read(self, domain: Domain, coord: Coord) -> Sample | None:
        self.charge("reads")
        if not domain.contains(coord):
            return None
        sample = domain.read(coord)
        self.check()
        if sample is None:
            return None
        if (type(sample) is not Sample or sample.coordinate != coord or sample.source not in domain.roots
                or type(sample.value) is not int or sample.value < 0
                or domain.maximum is not None and sample.value > domain.maximum):
            raise ValueError("Observation contradicts declared raw domain")
        self._observed.add((domain.identity,coord,sample.source))
        return sample

    def evaluate(self, tree: heaps.Tree, given: tuple[int, int]) -> int | None:
        self.charge("tree_evaluations")
        self.native_operations += len(tree) - 1
        out = tree({"a": given[0], "b": given[1]})
        self.check()
        return out


def _code(tree: heaps.Tree):
    if tree.way is None:
        return ("leaf", tree.name)
    # Identity of the actual native registered operator, never .made alone.
    return ("way", next(i for i, w in enumerate(heaps.WAYS) if w is tree.way),
            _code(tree.left), _code(tree.right))


@dataclass(frozen=True, slots=True)
class Formula:
    kind: str  # native, copy, constant (controls are not acquired instruments)
    code: tuple
    tree: heaps.Tree = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class Row:
    sites: Sites
    samples: tuple[Sample, Sample, Sample]

    def input(self, q: Question) -> tuple[int, int]:
        return tuple(self.samples[i].value for i in q.input_sites)

    def output(self, q: Question) -> int:
        return self.samples[q.target_site].value


@dataclass(frozen=True, slots=True)
class Score:
    formula: Formula
    predictions: tuple[int | None, ...]
    exact: int
    wrong: int
    undefined: int
    distinct_correct_inputs: int
    distinct_correct_outputs: int
    distinct_predictions: int


@dataclass(frozen=True, slots=True)
class Trial:
    question: Question
    rows: tuple[Row, ...]
    scores: tuple[Score, ...]
    candidate: int | None
    best_control: int
    disagreement_rows: int

    @property
    def gain(self) -> int:
        return (self.scores[self.candidate].exact - self.scores[self.best_control].exact
                if self.candidate is not None else -len(self.rows))


@dataclass(frozen=True, slots=True)
class Discovery:
    domain_identity: str
    axes: tuple[Axis, ...]
    roots: frozenset[str]
    trials: tuple[Trial, ...]
    selected: int | None
    complete_catalogue: bool
    work: Work
    sealed_at: float
    version: str = VERSION
    exact_selected: int | None = None
    residual_triggered: bool = False
    residual_complete: bool = False
    residual_calibrations: tuple[residual.Calibration,...] = ()
    residual_selected: residual.Calibration | None = None
    allocation: allocation.Allocation | None = None

    @property
    def trial(self) -> Trial | None:
        return None if self.selected is None else self.trials[self.selected]


@dataclass(frozen=True, slots=True)
class Plan:
    domain_identity: str
    axes: tuple[Axis, ...]
    question: Question
    validation: tuple[Sites, ...]
    contrast_pool: tuple[Sites, ...]
    sealed_at: float


@dataclass(frozen=True, slots=True)
class Prediction:
    sites: Sites
    inputs: tuple[Sample, Sample]
    predicted: tuple[int | None, ...]  # same order as selected Trial.scores
    novel_input: bool
    sealed_at: float
    reads_before_target: int
    residual_forecasts: tuple[residual.Forecast,...] = ()


@dataclass(frozen=True, slots=True)
class Checked:
    prediction: Prediction
    observed: Sample | None
    read_at: float
    reads_after_target: int


@dataclass(frozen=True, slots=True)
class Validation:
    status: str
    rows: tuple[Checked, ...]
    scores: tuple[Score, ...]
    contrast_proposals: tuple[Prediction, ...]
    chosen_contrast: Checked | None
    unavailable: tuple[Sites, ...]
    alternatives: tuple[int, ...]
    work: Work
    why: str
    residual: residual.Result | None = None


def _rng(identity: str, purpose: str, q: Question):
    # Identity only seeds repeatable allocation of sampling effort, never an input to a model.
    seed = sha256(repr((VERSION, identity, purpose, q)).encode()).digest()
    return random.Random(int.from_bytes(seed, "big"))


def _placements(axes: tuple[Axis, ...], q: Question, count: int, *, identity: str,
                stage: str, used: set[Coord], meter: Meter) -> tuple[Sites, ...]:
    at = next(i for i, a in enumerate(axes) if a.name == q.axis)
    sizes = tuple(a.length - (2*q.step if i == at else 0) for i, a in enumerate(axes))
    if min(sizes) < 1:
        return ()
    seen = []
    rng = _rng(identity, stage, q)
    for _ in range(count * 8):
        if len(seen) >= count:
            break
        meter.charge("placements")
        origin = tuple(a.start + rng.randrange(n) for a,n in zip(axes,sizes,strict=True))
        sites = tuple(tuple(v + (j*q.step if i == at else 0) for i,v in enumerate(origin)) for j in range(3))
        if any(c in used for c in sites):
            continue
        used.update(sites)
        seen.append(sites)
    return tuple(seen)


def _questions(axes: tuple[Axis, ...], limits: Limits):
    # Fair generic geometric scales, every eligible axis and every target role.
    # This is a supplied bounded grammar, not a learned semantic decomposition.
    for level in range(limits.step_levels):
        step = 1 << level
        for axis in axes:
            if 2*step < axis.length:
                for target in range(3):
                    yield Question(axis.name, step, target)


def _programs(meter: Meter) -> tuple[Formula, ...]:
    made = []
    for size in (1, 2):
        for tree in heaps.trees(("a", "b"), size):
            meter.charge("generated_trees")
            if any(heaps._alike(tree, prev.tree) for prev in made):
                continue
            made.append(Formula("copy" if size == 1 else "native", _code(tree), tree))
    return tuple(made)


def _score(formula: Formula, values: tuple[tuple[int, int], ...], outs: tuple[int, ...],
           predictions: tuple[int | None, ...]) -> Score:
    actual = tuple(i for i,(y,p) in enumerate(zip(outs,predictions,strict=True)) if y == p)
    return Score(formula,predictions,len(actual),
                 sum(p is not None and p!=y for y,p in zip(outs,predictions,strict=True)),
                 sum(p is None for p in predictions),len({values[i] for i in actual}),
                 len({outs[i] for i in actual}),len({p for p in predictions if p is not None}))


def _trial(domain: Domain, q: Question, programs: tuple[Formula, ...], meter: Meter) -> Trial | None:
    places = _placements(domain.axes,q,meter.limits.discovery_rows,identity=domain.identity,
                         stage="discovery",used=set(),meter=meter)
    rows = []
    for sites in places:
        samples = tuple(meter.read(domain,c) for c in sites)
        if all(s is not None for s in samples):
            rows.append(Row(sites,samples))
    if len(rows) < 4:
        return None
    vals = tuple(r.input(q) for r in rows); outs = tuple(r.output(q) for r in rows)
    # A fitted constant is only a comparator, not a candidate acquired formula.
    constant = min(Counter(outs).items(),key=lambda v:(-v[1],v[0]))[0]
    leaf = heaps.Tree(str(constant))
    formulas = (*programs, Formula("constant",_code(leaf),leaf))
    scores = tuple(_score(f,vals,outs,tuple(meter.evaluate(f.tree,v) for v in vals)) for f in formulas)
    control = max((i for i,s in enumerate(scores) if s.formula.kind!="native"),
                  key=lambda i:scores[i].exact)
    eligible = tuple(i for i,s in enumerate(scores) if s.formula.kind=="native"
                     and s.distinct_correct_inputs>=2 and s.distinct_correct_outputs>=2
                     and all(any(p!=c.predictions[j] for j,p in enumerate(s.predictions))
                             for c in scores if c.formula.kind=="copy"))
    candidate = max(eligible,key=lambda i:(scores[i].exact,scores[i].distinct_correct_inputs,
                                          -scores[i].undefined,-len(scores[i].formula.tree),-i),default=None)
    best_native=max((s.exact for s in scores if s.formula.kind=="native"),default=-1)
    frontier=tuple(s for s in scores if s.formula.kind!="native" or
                   s.exact==(scores[candidate].exact if candidate is not None else best_native))
    disagreements = sum(len({s.predictions[j] for s in frontier
                            if s.predictions[j] is not None and
                            (domain.maximum is None or s.predictions[j]<=domain.maximum)})>1
                        for j in range(len(rows)))
    return Trial(q,tuple(rows),scores,candidate,control,disagreements)


def discover(domain: Domain, meter: Meter, *,use_residual:bool=True,
             allocation_policy:str="adaptive") -> Discovery:
    """Choose an investigation from observations alone; never read validation."""
    trials = []
    complete = True
    try:
        formulas = _programs(meter)
        for n,q in enumerate(_questions(domain.axes,meter.limits)):
            meter.check()
            if n>=meter.limits.questions:
                complete = False
                break
            trial = _trial(domain,q,formulas,meter)
            if trial is not None:
                trials.append(trial)
    except _Stopped:
        complete = False
    # A question must exhibit variation and mathematically distinguishable
    # rival forecasts; neither constancy nor a one-case success alone qualifies.
    eligible = tuple(i for i,t in enumerate(trials) if t.disagreement_rows>=2
                     and len({r.output(t.question) for r in t.rows})>=2)
    selected = max(eligible,key=lambda i:(trials[i].candidate is not None,
                        Fraction(trials[i].gain,len(trials[i].rows)),
                        Fraction(trials[i].scores[trials[i].candidate].exact,len(trials[i].rows))
                        if trials[i].candidate is not None else 0,
                        Fraction(trials[i].disagreement_rows,len(trials[i].rows)),-i),default=None)
    exact_selected=selected
    residual_calibrations=[];residual_selected=None;triggered=False;residual_complete=False;allocated=None
    # Emergency representation change is caused by failure of the primary
    # provided exact family on D, not by a previously seen V or a video label.
    exact_supported=any(t.candidate is not None and
                        t.scores[t.candidate].exact==len(t.rows) and
                        t.scores[t.candidate].distinct_correct_inputs>=min(8,meter.limits.discovery_rows) and
                        t.gain>0 for t in trials)
    if use_residual and complete and not exact_supported and trials and meter.stopped is None:
        from debilgi.cognition import research_residual
        triggered=True
        try:
            for i,t in enumerate(trials):
                meter.check()
                cal=research_residual.calibrate(t,i,domain.maximum,meter)
                if cal is not None:
                    residual_calibrations.append(cal)
            residual_complete=True
            from debilgi.cognition import research_allocation
            allocated=research_allocation.allocate(domain,tuple(trials),tuple(residual_calibrations),meter,
                                                   policy=allocation_policy)
            residual_selected=allocated.final
            # The final emergency candidate must come from expanded evidence,
            # not a winning but tiny preliminary four-row calibration.
            if residual_selected is not None:
                selected=residual_selected.trial_index
            else:
                selected=None
        except _Stopped:
            residual_complete=False
    if monotonic()>=meter.deadline:
        meter.stopped=meter.stopped or "deadline"
        if triggered:residual_complete=False
        else:complete=False
    return Discovery(domain.identity,domain.axes,domain.roots,tuple(trials),selected,complete,
                     meter.snapshot(),monotonic(),exact_selected=exact_selected,
                     residual_triggered=triggered,residual_complete=residual_complete,
                     residual_calibrations=tuple(residual_calibrations),
                     residual_selected=residual_selected,allocation=allocated)


def plan(discovery: Discovery, axes: tuple[Axis, ...], meter: Meter) -> Plan | None:
    """Commit coordinates and question before requesting new observed origins."""
    t=discovery.trial
    if t is None or tuple(a.name for a in axes)!=tuple(a.name for a in discovery.axes):
        return None
    used:set[Coord]=set()
    try:
        validation = _placements(axes,t.question,meter.limits.validation_rows,
                         identity=discovery.domain_identity,stage="validation",used=used,meter=meter)
        pool = _placements(axes,t.question,meter.limits.contrast_pool,
                         identity=discovery.domain_identity,stage="contrast",used=used,meter=meter)
    except _Stopped:
        return None
    if not validation and not pool:
        return None
    try:
        meter.check()
    except _Stopped:
        return None
    return Plan(discovery.domain_identity,axes,t.question,validation,pool,monotonic())


def validate(discovery: Discovery, planned: Plan, domain: Domain, meter: Meter) -> Validation:
    """Re-use the sealed models on genuinely new observation references.
    Target reads happen only after formula predictions are sealed. A fixed
    validation set and an actively chosen rival-separating query are distinct.
    """
    trial=discovery.trial
    rows=[];pool=[];unavailable=[];chosen=None;alternatives=()
    if (trial is None or planned.question != trial.question or planned.domain_identity != domain.identity
            or discovery.domain_identity != domain.identity or discovery.roots & domain.roots
            or tuple(a.name for a in planned.axes)!=tuple(a.name for a in domain.axes)
            or any(a.start!=b.start or b.length>a.length for a,b in zip(planned.axes,domain.axes,strict=True))):
        return Validation("unknown",(),(),(),None,(),(),meter.snapshot(),"new raw block/provenance mismatch")
    q=trial.question; before={r.input(q) for r in trial.rows}
    formulas=tuple(s.formula for s in trial.scores)
    approximate=discovery.residual_selected
    if approximate is not None:
        from debilgi.cognition import research_residual
        # Include every prior D binding used for this same question, not just
        # initial rows or the final fit. Expanded calibration is not V.
        before.update(r.input(q) for r in (*approximate.fit_rows,*approximate.holdback_rows))
        if discovery.allocation is not None:
            for decision in discovery.allocation.decisions:
                if decision.trial_index==discovery.selected:
                    before.update(r.input(q) for r in decision.observed)
    def predict(sites: Sites) -> Prediction | None:
        if not all(domain.contains(c) for c in sites):
            return None
        given=tuple(meter.read(domain,sites[i]) for i in q.input_sites)
        if any(x is None for x in given):
            return None
        inp=tuple(x.value for x in given)
        forecast=tuple(meter.evaluate(f.tree,inp) for f in formulas)
        residual_forecasts=tuple(research_residual.predict(s.model,inp,domain.maximum,meter)
                                 for s in approximate.scores) if approximate is not None else ()
        return Prediction(sites,given,forecast,inp not in before,monotonic(),meter.reads,residual_forecasts)
    def observe(p: Prediction) -> Checked:
        actual=meter.read(domain,p.sites[q.target_site])
        return Checked(p,actual,monotonic(),meter.reads)
    try:
        for s in planned.validation:
            p=predict(s)
            if p is None:
                unavailable.append(s)
            else:
                rows.append(observe(p))
        # Separate information-seeking test: all candidate inputs read without
        # the target; rank distinct defined predictions of viable rivals and
        # controls. No candidate multiplicity or undefined-only differences.
        best=trial.candidate
        best_native=(trial.scores[best].exact if best is not None else
                     max((s.exact for s in trial.scores if s.formula.kind=="native"),default=-1))
        frontier=tuple(i for i,s in enumerate(trial.scores) if
                       s.formula.kind!="native" or s.exact==best_native)
        for s in planned.contrast_pool:
            p=predict(s)
            if p is not None:
                pool.append(p)
        def separation(p):
            if approximate is not None:
                return len({v.rounded for v in p.residual_forecasts if v.valid})
            return len({p.predicted[i] for i in frontier if p.predicted[i] is not None and
                        (domain.maximum is None or p.predicted[i]<=domain.maximum)})
        active=max(pool,key=lambda p:(separation(p),p.novel_input),default=None)
        if active is not None and separation(active)>1:
            chosen=observe(active)
    except _Stopped:
        return Validation("exhausted",tuple(rows),(),tuple(pool),chosen,tuple(unavailable),(),meter.snapshot(),
                          "shared search/deadline stopped before completing the prospective plan")
    actual=tuple(r for r in rows if r.observed is not None)
    vals=tuple(tuple(s.value for s in r.prediction.inputs) for r in actual)
    outs=tuple(r.observed.value for r in actual)
    scores=tuple(_score(f,vals,outs,tuple(r.prediction.predicted[i] for r in actual))
                 for i,f in enumerate(formulas))
    unknown=(len(actual)!=len(planned.validation))
    c=trial.candidate
    if unknown or c is None:
        status="unknown" if unknown else "no_nontrivial_candidate"
        why="prospective rows absent" if unknown else "discovery did not support a nontrivial formula"
    else:
        d=trial.scores[c];v=scores[c]
        novel=tuple(r for r in actual if r.prediction.novel_input)
        novel_inputs={tuple(s.value for s in r.prediction.inputs) for r in novel}
        alternatives=tuple(i for i,s in enumerate(trial.scores)
                           if s.exact==len(trial.rows) and scores[i].exact==len(actual))
        # Finite, same-source, novel-input support only. Active check is not
        # part of the fixed validation metric, but may refute an otherwise fit
        # model. A single observed mismatch never becomes confirmed support.
        contrast_ok=(chosen is None or chosen.observed is not None and
                     chosen.prediction.predicted[c]==chosen.observed.value)
        support=(d.exact==len(trial.rows) and v.exact==len(actual)
                 and d.exact>trial.scores[trial.best_control].exact
                 and v.exact>max((s.exact for s in scores if s.formula.kind!="native"),default=0)
                 and len(novel_inputs)>=min(8,meter.limits.validation_rows)
                 and d.distinct_correct_inputs>=min(8,meter.limits.discovery_rows)
                 and d.distinct_correct_outputs>=2 and v.distinct_correct_outputs>=2 and contrast_ok)
        if support and len(alternatives)==1:
            status="bounded_observed_support";why="exact fit on disjoint raw origins and novel input values; not a physical law"
        elif support:
            status="ambiguous";why="multiple native formulas survived fixed observations"
        else:
            status="rejected";why="nontrivial exact discovery/novel prospective validation or comparator gate failed"
    residual_result=None
    # Same fixed prospective targets, same raw origins, all emergency models
    # sealed on D. Exact primary score above remains distinct from approximate.
    if approximate is not None:
        residual_result=research_residual.validate(approximate,tuple(rows),len(planned.validation),domain.maximum)
    # Certifying the completed comparison also belongs to the shared budget.
    try:
        meter.check()
    except _Stopped:
        status="exhausted";why="shared deadline ended before the validation summary was sealed"
        residual_result=None
    return Validation(status,tuple(rows),scores,tuple(pool),chosen,tuple(unavailable),
                      alternatives,meter.snapshot(),why,residual_result)
