"""Emergency generic numeric residual family, not a visual feature model.

Same observation questions/sites as the primary agenda. Fit exact rational
affine parameters on D only and compare on a separate D calibration suffix.
Native signed Ways execute every candidate Tree. Approximation does not turn
an estimated value into a true observation or an exact discovered relation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import Counter
from fractions import Fraction
from operator import add, mul, sub
from typing import TYPE_CHECKING

from debilgi.reckoning import heaps, shares

if TYPE_CHECKING:
    from debilgi.cognition.research import Meter, Trial, Checked, Row

VERSION="exact-affine-emergency-v1"
_BITS=256

# Actual registered signed exact operation identities, not finite-probe labels.
_ADD=next(w for w in shares.SIGN_WAYS if w.quick is add)
_SUB=next(w for w in shares.SIGN_WAYS if w.quick is sub)
_MUL=next(w for w in shares.SIGN_WAYS if w.quick is mul)
_DIV=next(w for w in shares.SIGN_WAYS if w.quick is shares._READY[3])


class _Refused(Exception):
    pass


def _bounded(v):
    if v is None or type(v) not in (int,Fraction):
        raise _Refused("undefined or nonexact fit arithmetic")
    v=Fraction(v)
    if max(v.numerator.bit_length(),v.denominator.bit_length())>_BITS:
        raise _Refused("exact rational bit cap")
    return v


def _op(meter: Meter,way: heaps.Way,a,b):
    meter.charge("fit_operations")
    meter.native_operations+=1
    return _bounded(way(_bounded(a),_bounded(b)))


def _sum(values,meter):
    value=Fraction(0)
    for x in values:
        value=_op(meter,_ADD,value,x)
    return value


def _fit(inputs, outcomes, variables: tuple[int,...], meter: Meter) -> tuple[Fraction,...]:
    """Tiny full-rank exact least-squares fit via normal equations and pivoted
    elimination. The generic elimination pattern is already used in
    play.reflex._solved; here the signed numeric domain, singularity and work/
    bit bounds are explicit. Verify every original normal equation exactly.
    """
    matrix=tuple((Fraction(1),*(Fraction(x[i]) for i in variables)) for x in inputs)
    n=len(variables)+1
    cols=tuple(tuple(row[i] for row in matrix) for i in range(n))
    a=[[_sum((_op(meter,_MUL,x,y) for x,y in zip(c,d,strict=True)),meter)
         for d in (*cols,tuple(Fraction(y) for y in outcomes))] for c in cols]
    original=tuple(tuple(row) for row in a)
    for i in range(n):
        meter.check()
        pivot=max(range(i,n),key=lambda j:abs(a[j][i]))
        a[i],a[pivot]=a[pivot],a[i]
        if a[i][i]==0:
            raise _Refused("rank deficient design (no unique parameters)")
        for j in range(n):
            if j==i:
                continue
            ratio=_op(meter,_DIV,a[j][i],a[i][i])
            a[j]=[_op(meter,_SUB,x,_op(meter,_MUL,ratio,y)) for x,y in zip(a[j],a[i],strict=True)]
    coefficients=tuple(_op(meter,_DIV,a[i][n],a[i][i]) for i in range(n))
    if any(_sum((_op(meter,_MUL,x,y) for x,y in zip(row[:-1],coefficients,strict=True)),meter)!=row[-1]
           for row in original):
        raise _Refused("exact normal-equation verification failed")
    return coefficients


def _registry(name):
    return heaps.WAYS if name=="heap" else shares.SIGN_WAYS


def _ast(tree: heaps.Tree,registry):
    if tree.way is None:
        return ("leaf",tree.name)
    return (registry+"-way",next(i for i,w in enumerate(_registry(registry)) if w is tree.way),
            _ast(tree.left,registry),_ast(tree.right,registry))


def _u_bits(v: int) -> int:
    """Elias gamma length for unsigned v via v+1."""
    return 2*(v+1).bit_length()-1


def _s_bits(v: int)->int:
    return _u_bits(2*v if v>=0 else -2*v-1)


def _ast_bits(tree:heaps.Tree,registry):
    if tree.way is None:
        return 1+_u_bits(("a","b","c0","c1","c2").index(tree.name))
    return (1+_u_bits(next(i for i,w in enumerate(_registry(registry)) if w is tree.way))
            +_ast_bits(tree.left,registry)+_ast_bits(tree.right,registry))


@dataclass(frozen=True, slots=True)
class Model:
    label: str
    kind: str  # candidate vs control
    code: tuple
    parameters: tuple[tuple[str,Fraction], ...]
    tree: heaps.Tree | None = field(repr=False,compare=False)
    nearest_rows: tuple[tuple[tuple[int,int],int], ...]=()  # comparator only
    model_bits: int=0
    version: str=VERSION
    registry: str="signed"


def _model(label,kind,tree,params=(),rows=(),registry="signed"):
    # Same explicit small prefix-code convention for every formula/control:
    # model tag, tree prefix incl variable/parameter/operator indices, and
    # signed numerator/positive denominator for each named Fraction binding.
    # The table comparator pays its actual D records; not a learner answer cache.
    params=tuple((k,Fraction(v)) for k,v in params)
    bits=5+_u_bits(len(params))  # model tag and operation registry bit
    bits+=sum(_u_bits(("c0","c1","c2").index(k))+_s_bits(v.numerator)+_u_bits(v.denominator-1) for k,v in params)
    if tree is not None:
        bits+=_ast_bits(tree,registry)
        code=_ast(tree,registry)
    else:
        bits+=_u_bits(len(rows))+sum(_u_bits(a)+_u_bits(b)+_u_bits(y) for (a,b),y in rows)
        code=("nearest-D-control",)
    return Model(label,kind,code,params,tree,tuple(rows),bits,registry=registry)


def _affine(label,kind,variables,coefs):
    tree=heaps.Tree("c0")
    params=[("c0",coefs[0])]
    for i,(var,coefficient) in enumerate(zip(variables,coefs[1:],strict=True),start=1):
        name=f"c{i}"
        product=heaps.Tree(way=_MUL,left=heaps.Tree(name),right=heaps.Tree(("a","b")[var]))
        tree=heaps.Tree(way=_ADD,left=tree,right=product)
        params.append((name,coefficient))
    return _model(label,kind,tree,params)


@dataclass(frozen=True, slots=True)
class Forecast:
    rational: Fraction | None
    rounded: int | None
    valid: bool


def predict(model:Model, values:tuple[int,int], maximum:int|None, meter:Meter) -> Forecast:
    meter.charge("tree_evaluations")
    try:
        if model.tree is None:
            # Nearest original D training rows is only a baseline. No V in table.
            meter.charge("fit_operations",3*len(model.nearest_rows))
            distances=tuple(abs(a-values[0])+abs(b-values[1]) for (a,b),_ in model.nearest_rows)
            smallest=min(distances)
            neighbours=tuple(y for d,(_,y) in zip(distances,model.nearest_rows,strict=True) if d==smallest)
            out=_op(meter,_DIV,_sum(neighbours,meter),len(neighbours))
        else:
            meter.native_operations+=len(model.tree)-1
            if model.registry=="heap":
                out=_bounded(model.tree({"a":values[0],"b":values[1]}))
            else:
                given={"a":_bounded(values[0]),"b":_bounded(values[1]),**dict(model.parameters)}
                out=_bounded(shares._worked(model.tree,given))
    except _Refused:
        return Forecast(None,None,False)
    meter.check()
    # Explicit nearest integer (ties to even). Never silently clip to carrier.
    rounded=round(out)
    return Forecast(out,rounded,rounded>=0 and (maximum is None or rounded<=maximum))


@dataclass(frozen=True, slots=True)
class Score:
    model: Model
    forecasts: tuple[Forecast,...]
    exact_rational: int
    exact_rounded: int
    valid: int
    wrong_rounded: int
    undefined: int
    outside_carrier: int
    rational_mae: Fraction | None
    rounded_mae: Fraction | None
    residuals: tuple[tuple[str,int],...]  # explicit signed residual or literal escape
    residual_bits: int
    total_code_bits: int
    raw_code_bits: int
    reconstruction_exact: bool


def score(model, forecasts, outcomes, maximum):
    forecasts=tuple(forecasts);outcomes=tuple(outcomes)
    valid=sum(p.valid for p in forecasts)
    n=len(outcomes)
    rational_mae=(sum(abs(p.rational-y) for p,y in zip(forecasts,outcomes,strict=True))/n
                  if n and valid==n else None)
    rounded_mae=(Fraction(sum(abs(p.rounded-y) for p,y in zip(forecasts,outcomes,strict=True)),n)
                 if n and valid==n else None)
    residuals=tuple(("residual",y-p.rounded) if p.valid else ("literal",y)
                    for p,y in zip(forecasts,outcomes,strict=True))
    # One escape flag per outcome; encode the integer via explicit gamma coding.
    # Model description counted once; this is code length, not measured disk
    # compression. Check exact reconstruction including all residuals.
    bits=_u_bits(n)+sum(1+(_s_bits(x) if tag=="residual" else _u_bits(x)) for tag,x in residuals)
    reconstruction=tuple(p.rounded+x if tag=="residual" else x
                         for p,(tag,x) in zip(forecasts,residuals,strict=True))
    raw=_u_bits(n)+(n*max(1,maximum.bit_length()) if maximum is not None
                    else sum(_u_bits(y) for y in outcomes))
    exact=sum(p.valid and p.rounded==y for p,y in zip(forecasts,outcomes,strict=True))
    return Score(model,forecasts,sum(p.valid and p.rational==y for p,y in zip(forecasts,outcomes,strict=True)),
                 exact,valid,valid-exact,sum(p.rational is None for p in forecasts),
                 sum(p.rational is not None and not p.valid for p in forecasts),
                 rational_mae,rounded_mae,residuals,bits,model.model_bits+bits,raw,reconstruction==outcomes)


@dataclass(frozen=True, slots=True)
class Paired:
    control: str
    differences: tuple[int,...]  # control loss minus candidate loss, same targets
    wins: int
    losses: int
    ties: int
    span: int
    origin_gains: tuple[tuple[str,int,int],...]  # raw ref, observations, sum paired gain
    origin_wins: int
    origin_losses: int
    origin_ties: int


def paired(scores, candidate, outputs, origins) -> tuple[Paired,...]:
    if candidate is None or not outputs or scores[candidate].rounded_mae is None:
        return ()
    a=scores[candidate]
    controls=tuple(s for s in scores if s.model.kind=="control" and s.rounded_mae is not None)
    if not controls:
        return ()
    best=min(s.rounded_mae for s in controls)
    result=[]
    # Preserve every tie for strongest MAE control. Never select a weaker
    # comparator to manufacture stability on observed rows.
    for c in controls:
        if c.rounded_mae!=best:
            continue
        delta=tuple(abs(cv.rounded-y)-abs(av.rounded-y)
                    for cv,av,y in zip(c.forecasts,a.forecasts,outputs,strict=True))
        groups={}
        for origin,x in zip(origins,delta,strict=True):
            count,total=groups.get(origin,(0,0));groups[origin]=(count+1,total+x)
        g=tuple((k,n,x) for k,(n,x) in sorted(groups.items()))
        result.append(Paired(c.model.label,delta,sum(x>0 for x in delta),sum(x<0 for x in delta),
                             sum(x==0 for x in delta),max(delta)-min(delta),g,
                             sum(x>0 for _,_,x in g),sum(x<0 for _,_,x in g),sum(x==0 for _,_,x in g)))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Calibration:
    trial_index:int
    training_count:int
    calibration_count:int
    distinct_novel_calibration_inputs:int
    scores:tuple[Score,...]
    candidate:int|None
    mae_gain:Fraction|None
    rational_gain:Fraction|None
    code_gain:int|None
    refusals:tuple[str,...]
    fit_rows:tuple[Row,...]=()
    holdback_rows:tuple[Row,...]=()
    paired:tuple[Paired,...]=()


def calibrate(trial:Trial,index:int,maximum:int|None,meter:Meter) -> Calibration|None:
    # Predeclared split of the already allocated D rows, not chosen by values.
    # No fit or choice of a model sees the prospective V block.
    cut=meter.limits.discovery_rows*2//3
    if len(trial.rows)<cut+4:
        return None
    return calibrate_split(trial,index,maximum,meter,trial.rows[:cut],trial.rows[cut:])


def calibrate_split(trial:Trial,index:int,maximum:int|None,meter:Meter,
                    training:tuple[Row,...],calibration:tuple[Row,...]) -> Calibration|None:
    """Same native fit/controls, explicit prospectively allocated fit/holdback.
    The caller is the raw-domain agenda, never an external lesson/evaluator.
    """
    cut=len(training)
    if cut<8 or len(calibration)<4:
        return None
    if {s.coordinate for r in training for s in r.samples}&{s.coordinate for r in calibration for s in r.samples}:
        raise ValueError("Calibration addresses must not appear in fitting")
    q=trial.question
    inputs=tuple(r.input(q) for r in training);outputs=tuple(r.output(q) for r in training)
    xcal=tuple(r.input(q) for r in calibration);ycal=tuple(r.output(q) for r in calibration)
    meter.check()
    try:
        for row in (*inputs,*xcal):
            for x in row:_bounded(x)
        for x in (*outputs,*ycal):_bounded(x)
        mean=_op(meter,_DIV,_sum(outputs,meter),len(outputs))
        ordered=sorted(outputs);m=len(ordered)//2
        median=Fraction(ordered[m]) if len(ordered)%2 else _op(meter,_DIV,_op(meter,_ADD,ordered[m-1],ordered[m]),2)
    except _Refused as exc:
        return Calibration(index,cut,len(calibration),len(set(xcal)-set(inputs)),(),None,None,None,None,(str(exc),),training,calibration)
    mode=min(Counter(outputs).items(),key=lambda p:(-p[1],p[0]))[0]
    mean_pair=heaps.Tree(way=_MUL,left=heaps.Tree("c0"),
                         right=heaps.Tree(way=_ADD,left=heaps.Tree("a"),right=heaps.Tree("b")))
    models=[_model("copy-a","control",heaps.Tree("a")),
            _model("copy-b","control",heaps.Tree("b")),
            _model("D-mean","control",heaps.Tree("c0"),(("c0",mean),)),
            _model("D-median","control",heaps.Tree("c0"),(("c0",median),)),
            _model("D-mode","control",heaps.Tree("c0"),(("c0",mode),)),
            _model("pair-average","control",mean_pair,(("c0",Fraction(1,2)),)),
            _model("D-nearest","control",None,rows=tuple(zip(inputs,outputs,strict=True)))]
    # The primary exact native grammar may fail perfect fit while still being
    # a strong approximate comparator. Test each already generated binary
    # operator on the same D calibration and V, never fit a full-D constant.
    models.extend(_model(f"heap-{i}","control",s.formula.tree,registry="heap")
                  for i,s in enumerate(trial.scores) if s.formula.kind=="native")
    refusals=[];candidate=None
    for label,variables in (("affine-a",(0,)),("affine-b",(1,)),("affine-ab",(0,1))):
        try:
            coef=_fit(inputs,outputs,variables,meter)
        except _Refused as exc:
            refusals.append(f"{label}: {exc}")
            continue
        if label=="affine-ab":
            if (len(set(inputs))<min(cut,16) or len(set(outputs))<2 or not all(coef[1:])):
                refusals.append("affine-ab: repeated inputs, constant target or algebraically simpler model")
                continue
            candidate=len(models)
        models.append(_affine(label,"candidate" if label=="affine-ab" else "control",variables,coef))
    scores=tuple(score(m,tuple(predict(m,x,maximum,meter) for x in xcal),ycal,maximum) for m in models)
    novel=len(set(xcal)-set(inputs))
    controls=tuple(s for s in scores if s.model.kind=="control" and s.rounded_mae is not None)
    a=scores[candidate] if candidate is not None else None
    if a is None or a.rounded_mae is None or not controls:
        gains=(None,None,None)
    else:
        gains=(min(s.rounded_mae for s in controls)-a.rounded_mae,
               min(s.rational_mae for s in controls)-a.rational_mae,
               min(s.total_code_bits for s in scores if s.model.kind=="control")-a.total_code_bits)
    comparison=paired(scores,candidate,ycal,tuple(r.samples[q.target_site].source for r in calibration))
    return Calibration(index,cut,len(calibration),novel,scores,candidate,*gains,tuple(refusals),training,calibration,comparison)


def choose(calibrations:tuple[Calibration,...])->Calibration|None:
    eligible=tuple(c for c in calibrations if c.candidate is not None and c.mae_gain is not None
                   and c.distinct_novel_calibration_inputs>=2)
    # The data-derived benefit versus the best matched simpler control is
    # primary; code cost/complexity and rational residual break ties.
    return max(eligible,key=lambda c:(c.mae_gain,c.code_gain,c.rational_gain,
                    -c.scores[c.candidate].model.model_bits,-c.trial_index),default=None)


@dataclass(frozen=True, slots=True)
class Result:
    status:str
    reason:str
    scores:tuple[Score,...]
    candidate:int
    novel_inputs:int
    mae_gain:Fraction|None
    rational_gain:Fraction|None
    code_gain:int|None
    raw_code_gain:int|None
    paired:tuple[Paired,...]=()
    stable_observed_gain:bool=False
    stability_reason:str=""


def validate(cal:Calibration,checked:tuple[Checked,...],expected:int,maximum:int|None)->Result:
    actual=tuple(r for r in checked if r.observed is not None)
    y=tuple(r.observed.value for r in actual)
    models=tuple(s.model for s in cal.scores)
    scores=tuple(score(m,tuple(r.prediction.residual_forecasts[i] for r in actual),y,maximum)
                 for i,m in enumerate(models))
    c=cal.candidate
    novel=len({tuple(s.value for s in r.prediction.inputs) for r in actual if r.prediction.novel_input})
    a=scores[c]; controls=tuple(s for s in scores if s.model.kind=="control" and s.rounded_mae is not None)
    if a.rounded_mae is None or not controls:
        gains=(None,None,None,None)
    else:
        gains=(min(s.rounded_mae for s in controls)-a.rounded_mae,
               min(s.rational_mae for s in controls)-a.rational_mae,
               min(s.total_code_bits for s in scores if s.model.kind=="control")-a.total_code_bits,
               a.raw_code_bits-a.total_code_bits)
    # A finite observational gain on this same-source V, with no claiming a
    # durable tool or universal law. All controls use the identical target set;
    # no abstaining on hard rows to manufacture accuracy. No post-V refit.
    if len(actual)!=expected or a.valid!=len(actual) or novel<8 or len(set(y))<2 or not a.reconstruction_exact:
        status="residual_unknown";reason="incomplete, invalid or insufficient novel prospective rows"
    elif cal.mae_gain is None or cal.mae_gain<=0 or cal.rational_gain<=0 or gains[0] is None or gains[0]<=0 or gains[1]<=0:
        status="residual_rejected";reason="candidate did not beat strongest matched simpler controls on D calibration and V"
    elif gains[2]>0 and gains[3]>0:
        status="residual_predictive_and_code_gain";reason="finite predictive gain and explicit exact residual code length gain"
    else:
        status="residual_predictive_gain";reason="finite predictive gain, but model+residual code did not beat simpler/raw coding"
    comparison=paired(scores,c,y,tuple(r.observed.source for r in actual))
    positive=status in {"residual_predictive_gain","residual_predictive_and_code_gain"}
    # This is a separate observed stability gate, not a confidence interval
    # for correlated frames, or a redefinition of the finite mean-gain result.
    stable=bool(positive and cal.training_count>=16 and cal.distinct_novel_calibration_inputs>=8
                and len(actual)>=36 and novel>=24 and cal.paired and comparison
                and all(p.wins>p.losses for p in cal.paired)
                and all(p.wins>p.losses and p.origin_wins>p.origin_losses and p.origin_wins>=3 for p in comparison))
    stability_reason=("finite paired improvement across observed targets and distinct raw target origins"
                      if stable else "insufficient or non-dominant fresh paired/origin evidence; not a stable relation")
    return Result(status,reason,scores,c,novel,*gains,comparison,stable,stability_reason)
