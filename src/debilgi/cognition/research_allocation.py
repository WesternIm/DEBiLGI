"""Matched fixed/adaptive allocation of *raw observation effort*.

No new hypothesis family, feature, carrier-specific axis preference, or
knowledge target. Both policies have the same provided cap and common first
exploration round. Adaptive priorities are empirical paired-loss heuristics,
not statistical confidence intervals for correlated samples.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
import random
from time import monotonic

from debilgi.cognition import research, research_residual as residual


@dataclass(frozen=True, slots=True)
class Priority:
    trial_index:int
    gain:Fraction
    observed_span:int
    calibration_count:int
    novel_calibration_inputs:int
    target_origin_count:int
    estimated_next_train:int
    value_per_cost:Fraction


@dataclass(frozen=True, slots=True)
class Decision:
    ordinal:int
    trial_index:int
    reason:str
    priorities:tuple[Priority,...]
    sites:tuple[research.Sites,...]
    observed:tuple[research.Row,...]
    new_fit_rows:tuple[research.Row,...]
    new_calibration_rows:tuple[research.Row,...]
    calibration:residual.Calibration|None
    work_before:research.Work
    work_after:research.Work
    elapsed:float
    complete:bool


@dataclass(frozen=True, slots=True)
class Allocation:
    policy:str
    fixed_order:tuple[int,...]
    initial_selected:int|None
    decisions:tuple[Decision,...]
    final:residual.Calibration|None
    stopped:str
    complete:bool


def _priority(c:residual.Calibration, training_growth:int) -> Priority|None:
    if (c.mae_gain is None or not c.paired or c.candidate is None
            or c.distinct_novel_calibration_inputs<2):
        return None
    # Optimism from actually observed paired differences: empirical span
    # divided by number of heldback rows. Conservative tie against strongest
    # MAE comparators. This is an allocation heuristic, never probability or
    # proof that further samples improve the model. More accumulated fit rows
    # cost more to refit and score nearest controls, hence size denominator.
    span=min(p.span for p in c.paired)
    next_train=c.training_count+training_growth
    roots=min(len(p.origin_gains) for p in c.paired)
    novelty=Fraction(c.distinct_novel_calibration_inputs,c.calibration_count)
    return Priority(c.trial_index,c.mae_gain,span,c.calibration_count,
                    c.distinct_novel_calibration_inputs,roots,next_train,
                    (c.mae_gain+Fraction(span,c.calibration_count))*novelty/next_train)


def allocate(domain:research.Domain, trials:tuple[research.Trial,...],
             initial:tuple[residual.Calibration,...],meter:research.Meter,
             *,policy:str) -> Allocation:
    if policy not in {"fixed","adaptive"}:
        raise ValueError("Explicit allocation policy required")
    order=list(range(len(trials)))
    # Index identity only seeds uniform exploration; no label or content cues.
    seed=sha256(repr((research.VERSION,domain.identity,"matched-allocation-v1")).encode()).digest()
    random.Random(int.from_bytes(seed,"big")).shuffle(order)
    initial_choice=residual.choose(initial)
    latest={c.trial_index:c for c in initial}
    expanded={}
    attempts={}
    # Exclude every successful raw coordinate previously read by any D question,
    # including partial trials. Planned-but-unread sites in this round also
    # stay reserved. Same source's later V uses wholly new raw origins.
    used=set(meter.observed_coordinates(domain.identity))
    decisions=[];stopped="allocation_round_cap";complete=True
    growth=meter.limits.allocation_rows//2
    if not order:
        return Allocation(policy,(),None,(),None,"no_questions",True)
    for ordinal in range(meter.limits.allocation_rounds):
        t0=monotonic()
        try:
            meter.check()
        except research._Stopped:
            stopped=meter.stopped or "budget";complete=False;break
        # Same budget reservation in both arms. A bounded final V/contrast
        # comparison needs up to the existing exact + residual controls.
        v= meter.limits.validation_rows+meter.limits.contrast_pool
        max_models= max((len(t.scores) for t in trials),default=0)+16
        max_train=meter.limits.discovery_rows*2//3+growth*meter.limits.allocation_rounds
        # Full nearest baseline can inspect every fit row for every V input;
        # reserve its bounded arithmetic too, not just the candidate Tree.
        nearest_cost=4*max_train+1
        fit_round_bound=48*max_train+800+growth*nearest_cost
        if (meter.reads+3*meter.limits.allocation_rows+3*v>meter.limits.reads
                or meter.tree_evaluations+16*growth+max_models*v>meter.limits.tree_evaluations
                or meter.placements+8*(meter.limits.allocation_rows+v)>meter.limits.placements
                or meter.fit_operations+fit_round_bound+v*nearest_cost>meter.limits.fit_operations):
            stopped="reserve_prospective_comparison";break
        priorities=tuple(p for c in latest.values() if (p:=_priority(c,growth)) is not None)
        if ordinal==0:
            # Common preseeded exploration floor. Initial data for ALL other
            # questions have already been observed with the same small budget.
            index=order[0];reason="common_uniform_exploration"
        elif policy=="fixed":
            if ordinal>=len(order):
                stopped="fixed_questions_exhausted";break
            index=order[ordinal];reason="preseeded_uniform_fixed_allocation"
        else:
            plausible=tuple(p for p in priorities if p.value_per_cost>0)
            if not plausible:
                stopped="no_positive_empirical_allocation_priority";break
            choice=max(plausible,key=lambda p:(p.value_per_cost,p.gain,-p.trial_index))
            index=choice.trial_index;reason="observed_paired_gain_and_span_per_refit_cost"
        trial=trials[index]
        prev=latest.get(index)
        previous_rounds=attempts.get(index,0)
        attempts[index]=previous_rounds+1
        before=meter.snapshot();sites=();rows=[];newfit=();newcal=();cal=None
        try:
            sites=research._placements(domain.axes,trial.question,meter.limits.allocation_rows,
                                        identity=domain.identity,stage=f"expanded-D-{previous_rounds}",
                                        used=used,meter=meter)
            for loc in sites:
                observed=tuple(meter.read(domain,c) for c in loc)
                if all(x is not None for x in observed):
                    rows.append(research.Row(loc,observed))
            # A partial allocation never enters fitting. Partition by planned
            # order, not values. Old calibration rows NEVER move into fit.
            if len(rows)!=meter.limits.allocation_rows:
                stopped="incomplete_untouched_allocation";complete=False
            else:
                newfit=tuple(rows[:growth]);newcal=tuple(rows[growth:])
                training=(prev.fit_rows if prev is not None else
                          trial.rows[:meter.limits.discovery_rows*2//3])+newfit
                cal=residual.calibrate_split(trial,index,domain.maximum,meter,training,newcal)
                if cal is not None:
                    # Novel confirmation input bindings are relative to every
                    # earlier raw D row of this question, including previous
                    # heldback tranches that informed allocation but not fit.
                    previous_inputs={r.input(trial.question) for r in (*trial.rows,*newfit)}
                    for earlier in decisions:
                        if earlier.trial_index==index:
                            previous_inputs.update(r.input(trial.question) for r in earlier.observed)
                    novel=len({r.input(trial.question) for r in newcal}-previous_inputs)
                    cal=replace(cal,distinct_novel_calibration_inputs=novel)
                    latest[index]=cal
                    expanded[index]=cal
                else:
                    stopped="insufficient_expanded_fit_or_calibration";complete=False
        except research._Stopped:
            stopped=meter.stopped or "budget";complete=False
        decisions.append(Decision(ordinal,index,reason,priorities,sites,tuple(rows),
                                  newfit,newcal,cal,before,meter.snapshot(),monotonic()-t0,
                                  cal is not None and complete))
        if not complete:
            break
    # Both policies use the same final ranking and only expanded fresh
    # confirmation tranches. The original four-row calibration remains
    # observable selection evidence, not reused as validation or refit input.
    eligible=tuple(c for c in expanded.values() if c.training_count>=16 and c.calibration_count>=8
                   and c.distinct_novel_calibration_inputs>=4)
    final=residual.choose(eligible)
    return Allocation(policy,tuple(order),initial_choice.trial_index if initial_choice is not None else None,
                      tuple(decisions),final,stopped,complete)
