"""Provided local relative-boundary partition hypotheses on actual raw lattices.

Not Felzenszwalb-Huttenlocher's sorted MST criterion, GrabCut, a global min
cut, learned objectness, or a detector. All original adjacency edges are
accounted once as either internal or shared contacts. Disjoint reciprocal
merges form a nested hierarchy under an explicit resource schedule. No
foreground/background, object class, or outside seed.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from time import monotonic

import numpy as np

from debilgi.cognition.structural_vision import (
    RelativeBoundary, RelativeLevel, Region, _Stop, _connected, _edges,
    _hash, _local_mask, _source,
)
from debilgi.reckoning.grid import COUNTS


@dataclass
class _Contacts:
    a:np.ndarray
    b:np.ndarray
    sums:np.ndarray
    counts:np.ndarray
    mins:np.ndarray


def _contract(a,b,sums,counts,mins,n,meter,*,partial=False):
    """Exact undirected pair aggregation; no edge loss or double counting."""
    meter.add("relative_touch_aggregations" if partial else "relative_full_contracts")
    meter.add("relative_pair_visits",len(a))
    meter.add("relative_sort_items",len(a))
    meter.add("edge_work",len(a))
    if not len(a):
        return _Contacts(a,b,sums,counts,mins)
    if np.any(a==b):
        raise ValueError("Contracted boundary may not be internal")
    lo=np.minimum(a,b);hi=np.maximum(a,b)
    keys=lo.astype(np.int64)*n+hi
    order=np.argsort(keys,kind="stable")
    ordered=keys[order]
    start=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
    at=order[start]
    g=_Contacts(lo[at],hi[at],np.add.reduceat(sums[order],start),
                np.add.reduceat(counts[order],start),np.minimum.reduceat(mins[order],start))
    meter.check()
    return g


def _timed(meter,field,fn,*args,**kwargs):
    start=monotonic()
    try:
        return fn(*args,**kwargs)
    finally:
        meter.n[field]+=monotonic()-start


def _local_contract(g,selected,parent,n,meter):
    """The identical sorted quotient, sorting only changed endpoint pairs.

    Existing untouched unique canonical pairs stay ordered. Aggregate changed
    pairs, fold exact collisions into the original ordered subset, then insert
    its remaining new keys by their sorted positions. If more pairs changed
    than remained, the old full aggregation is the simpler equivalent path.
    """
    keep=~selected
    a,b=g.a[keep],g.b[keep]
    sums,counts,mins=g.sums[keep],g.counts[keep],g.mins[keep]
    meter.add("relative_pair_visits",len(a))
    meter.add("edge_work",len(a))
    meter.add("relative_pointer_cells",2*len(a))
    na,nb=parent[a],parent[b]  # a,b were roots; disjoint merges use one hop
    if np.any(na==nb):raise ValueError("Unselected pair became internal")
    changed=(na!=a)|(nb!=b);nc=int(changed.sum());nu=len(a)-nc
    meter.add("relative_changed_pairs",nc)
    meter.add("relative_untouched_pairs",nu)
    if nc>nu:
        return _contract(na,nb,sums,counts,mins,n,meter)
    meter.add("relative_incremental_contracts")
    if not nc:
        meter.check()
        return _Contacts(a,b,sums,counts,mins)
    untouched=~changed
    old=_Contacts(a[untouched],b[untouched],sums[untouched],counts[untouched],mins[untouched])
    touch=_contract(na[changed],nb[changed],sums[changed],counts[changed],mins[changed],n,meter,partial=True)
    ok=old.a.astype(np.int64)*n+old.b
    tk=touch.a.astype(np.int64)*n+touch.b
    meter.add("relative_pair_visits",len(ok)+len(tk))
    meter.add("edge_work",len(ok)+len(tk))
    pos=np.searchsorted(ok,tk)
    present=pos<len(ok);hits=np.zeros(len(tk),dtype=bool)
    hits[present]=ok[pos[present]]==tk[present]
    at=pos[hits]  # distinct touched keys, hence distinct matched positions
    old.sums[at]+=touch.sums[hits];old.counts[at]+=touch.counts[hits]
    old.mins[at]=np.minimum(old.mins[at],touch.mins[hits])
    fresh=~hits
    if not np.any(fresh):
        meter.check()
        return old
    insert=pos[fresh]+np.arange(int(fresh.sum()))
    size=len(ok)+len(insert);older=np.ones(size,dtype=bool);older[insert]=False
    def combine(x,y):
        result=np.empty(size,dtype=x.dtype)
        result[older]=x;result[insert]=y[fresh]
        return result
    out=_Contacts(combine(old.a,touch.a),combine(old.b,touch.b),combine(old.sums,touch.sums),
                  combine(old.counts,touch.counts),combine(old.mins,touch.mins))
    key=out.a.astype(np.int64)*n+out.b
    meter.add("relative_pair_visits",len(key))
    if np.any(key[1:]<=key[:-1]):raise ValueError("Quotient contact order/uniqueness violated")
    meter.check()
    return out


def _costs_active(g,areas,interior_sum,interior_count,meter):
    meter.add("relative_pair_visits",len(g.a))
    meter.add("edge_work",len(g.a))
    mean=(g.sums+g.counts-1)//g.counts
    ia=interior_sum[g.a]//np.maximum(1,interior_count[g.a])
    ib=interior_sum[g.b]//np.maximum(1,interior_count[g.b])
    need=np.maximum(0,np.maximum((mean-ia)*areas[g.a],(mean-ib)*areas[g.b]))
    return mean,None,need


def _reciprocal_min(g,mean,need,n,meter,best_p,best_q):
    """Exact reduction of the previous total order (need, mean, a, b).

    need >= 0 and 0 <= mean <= 765; p packs just those two fields.
    Canonical pair key q is separate (packing both could overflow int64).
    Only touched active endpoints of the reusable arrays are reset.
    """
    meter.add("relative_pair_visits",2*len(g.a))
    meter.add("edge_work",2*len(g.a))
    p=need*766+mean
    q=g.a.astype(np.int64)*n+g.b
    sentinel=np.iinfo(np.int64).max
    for endpoint in (g.a,g.b):
        best_p[endpoint]=sentinel;best_q[endpoint]=sentinel
    for endpoint in (g.a,g.b):np.minimum.at(best_p,endpoint,p)
    for endpoint in (g.a,g.b):
        eligible=p==best_p[endpoint]
        np.minimum.at(best_q,endpoint[eligible],q[eligible])
    selected=(best_q[g.a]==q)&(best_q[g.b]==q)
    if len(g.a) and not np.any(selected):raise ValueError("Nonempty graph lacks reciprocal minimum")
    meter.check()
    return selected


def _resolve(parent,meter):
    """Canonical root raster only when an actual completed sample is needed."""
    meter.add("relative_parent_materializations")
    while True:
        meter.add("relative_pointer_cells",len(parent))
        p=parent[parent]
        if np.array_equal(p,parent):
            meter.check()
            return parent
        parent=p


def _fingerprint(parent,areas,interior_sum,interior_count,g,meter):
    """Both implementations' same deterministic sampled partition ledger.

    Digests of canonical little-endian arrays (explicit lengths) permit
    independent parity checking, not an assertion of semantic identity.
    """
    meter.add("relative_fingerprint_cells",len(parent))
    membership=sha256(parent.astype("<i4",copy=False).tobytes()).hexdigest()
    h=sha256(b"relative-contacts-v1")
    for x,kind in ((areas,"<i8"),(interior_sum,"<i8"),(interior_count,"<i8"),
                   (g.a,"<i4"),(g.b,"<i4"),(g.sums,"<i8"),(g.counts,"<i8"),(g.mins,"<i2")):
        meter.check()
        h.update(len(x).to_bytes(8,"little"))
        h.update(x.astype(kind,copy=False).tobytes())
    meter.check()
    return membership,h.hexdigest()


def _group_candidates(parent,ranked_bands,areas,margin,bands,meter):
    # Use one raster scan plus a stable sort of only potentially materialized
    # cells. Within each root the original ascending flat order is identical.
    potential=[]
    for band,members in ranked_bands:
        old=bands.get(band,[])
        weakest=min(((r.relative.margin,r.mask.area) for r in old),default=None)
        for root in members:
            if len(old)<meter.limits.per_band or (int(margin[root]),int(areas[root]))>weakest:
                potential.append(root)
    if not potential:return {}
    meter.add("relative_pointer_cells",len(parent))
    lookup=np.zeros(len(parent),dtype=bool);lookup[potential]=True
    flat=np.flatnonzero(lookup[parent]);labels=parent[flat]
    meter.add("relative_group_cells",len(flat))
    meter.add("relative_group_sort_items",len(flat))
    order=np.argsort(labels,kind="stable")
    labels=labels[order];flat=flat[order]
    starts=np.r_[0,np.flatnonzero(labels[1:]!=labels[:-1])+1]
    ends=np.r_[starts[1:],len(labels)]
    meter.check()
    return {int(labels[i]):flat[i:j] for i,j in zip(starts,ends,strict=True)}


def _costs(g,areas,interior_sum,interior_count,meter):
    """Provided conservative integer relative scale, no fitted numeric k.

    ceil(mean of ALL shared contacts) - floor(mean of ALL internal edges),
    times area, on both sides; take the worse positive excess.
    """
    meter.add("relative_pair_visits",len(g.a))
    meter.add("edge_work",len(g.a))
    mean=(g.sums+g.counts-1)//g.counts
    interior=interior_sum//np.maximum(1,interior_count)
    need=np.maximum(0,np.maximum((mean-interior[g.a])*areas[g.a],
                                (mean-interior[g.b])*areas[g.b]))
    return mean,interior,need


def _reciprocal(g,mean,need,n,meter):
    # Each region chooses one actual adjacent pair, in a shared total order.
    # Reciprocal pairs are disjoint. A nonempty graph always offers its
    # globally cheapest pair; coordinate-order ties are not semantic evidence.
    meter.add("relative_pair_visits",len(g.a))
    meter.add("relative_sort_items",len(g.a))
    meter.add("edge_work",len(g.a))
    order=np.lexsort((g.b,g.a,mean,need))
    ranks=np.empty(len(order),np.int64);ranks[order]=np.arange(len(order))
    best=np.full(n,len(order),np.int64)
    np.minimum.at(best,g.a,ranks);np.minimum.at(best,g.b,ranks)
    selected=(best[g.a]==ranks)&(best[g.b]==ranks)
    if len(g.a) and not np.any(selected):raise ValueError("Nonempty graph lacks reciprocal minimum")
    meter.check()
    return selected


def _conservation(areas,interior_sum,interior_count,g,n,total_edges,total_weight,meter,active=None):
    meter.add("relative_pointer_cells",n if active is None else len(active))
    meter.add("relative_pair_visits",len(g.a))
    if active is not None:
        areas=areas[active];interior_count=interior_count[active];interior_sum=interior_sum[active]
    if (int(areas.sum())!=n or int(interior_count.sum())+int(g.counts.sum())!=total_edges
            or int(interior_sum.sum())+int(g.sums.sum())!=total_weight):
        raise ValueError("Original lattice edge custody violated")


def _checkpoints(components,limit):
    """Fixed generic multiresolution exploration of component-count progress.

    Counts themselves come from actual equality partition. Substantially
    finer and coarser alternatives, same at most six snapshots as global.
    Intermediate partitions omitted by this budget remain unexamined.
    """
    targets=[]
    for i in range(max(0,limit-1)):
        count=max(2,components>>(1<<i))
        if count<components and (not targets or count<targets[-1]):targets.append(count)
        if count<=2:break
    return tuple(targets)


def _save(frame,ref,parent,areas,interior_sum,interior_count,g,round_index,initial_count,
          last_need,bands,pool,materialized,levels,meter,*,incremental=False):
    n=len(parent);mean,inside,need=_costs(g,areas,interior_sum,interior_count,meter)
    roots=np.flatnonzero((areas>=2)&(areas<n))
    components=int(np.count_nonzero(areas))
    ph,ch=_fingerprint(parent,areas,interior_sum,interior_count,g,meter)
    level=RelativeLevel(round_index,components,len(roots),int(interior_count.sum()),
              int(g.counts.sum()),len(g.a),initial_count-components,int(need.min()) if len(need) else None,
              last_need,int(interior_sum.sum()),int(g.sums.sum()),partition_sha256=ph,contact_sha256=ch)
    meter.add("levels",1,meter.limits.levels)
    levels.append(level)
    # Level and pool describe the same complete sampled partition; even when
    # subsequent ranking is interrupted, its eligible occurrence count holds.
    meter.n["eligible_components"]+=len(roots)
    pool|=(areas[parent]>=2)&(areas[parent]<n)
    meter.n["pool_covered_cells"]=int(pool.sum())
    if not len(roots):return
    # Ranking after the partition is complete, never part of physical truth.
    # Preserve the previous size-diversity/candidate/run budget. The relative
    # weakest whole-contact mean, not one anomalously low edge, supplies margin.
    meter.add("relative_pair_visits",len(g.a))
    meter.add("edge_work",len(g.a))
    weakest=np.full(n,766,np.int64);outside=np.full(n,766,np.int16)
    total=np.zeros(n,np.int64);required=np.full(n,np.iinfo(np.int64).max,np.int64)
    for endpoint in (g.a,g.b):
        np.minimum.at(weakest,endpoint,mean);np.minimum.at(outside,endpoint,g.mins)
        np.add.at(total,endpoint,g.counts);np.minimum.at(required,endpoint,need)
    chosen=np.full(n,len(g.a),np.int64);indices=np.arange(len(g.a),dtype=np.int64)
    for endpoint in (g.a,g.b):
        same=mean==weakest[endpoint]
        np.minimum.at(chosen,endpoint[same],indices[same])
    margin=weakest-inside
    raw=np.frombuffer(frame.rgb,dtype=np.uint8).reshape(n,3)
    def ranked_candidates():
        for band in range(1,n.bit_length()):
            meter.check()
            members=roots[(areas[roots]>=(1<<band))&(areas[roots]<(2<<band))]
            if not len(members):continue
            ranked=np.lexsort((members,-areas[members],-margin[members]))[:meter.limits.per_band]
            yield band,members[ranked]
    if incremental:
        ranked_bands=tuple(ranked_candidates())
        grouped=_group_candidates(parent,ranked_bands,areas,margin,bands,meter)
    else:
        ranked_bands=ranked_candidates();grouped=None
    for band,members in ranked_bands:
        for root in members:
            rank=(int(margin[root]),int(areas[root]))
            old=bands.get(band,[])
            if len(old)>=meter.limits.per_band and rank<=min((r.relative.margin,r.mask.area) for r in old):
                continue
            meter.add("candidate_masks")
            if grouped is None:
                meter.add("relative_pointer_cells",n)
                flat=np.flatnonzero(parent==root)
            else:
                flat=grouped[int(root)]
            origin,mask=_local_mask(flat,frame.width)
            ident=_hash((ref.ref_id,origin,mask.shape_sha256))
            meter.n["materialized_repeat" if ident in materialized else "materialized_unique"]+=1
            materialized.add(ident)
            if len(mask.runs)>meter.limits.runs:
                meter.n["materialized_over_runs"]+=1;continue
            i=int(chosen[root])
            if i>=len(g.a):raise ValueError("Nonwhole connected component has no boundary")
            neighbor=int(g.b[i] if g.a[i]==root else g.a[i])
            evidence=RelativeBoundary(round_index,int(interior_sum[root]),int(interior_count[root]),
                  int(total[root]),int(g.sums[i]),int(g.counts[i]),neighbor,int(outside[root]),
                  int(margin[root]),int(required[root]))
            x,y=origin;native=()
            if mask.area<=2048:
                meter.add("native_count_cells",mask.area)
                figure=mask.figure()
                native=tuple((name,fn(figure)) for name,fn in COUNTS.items())
                if dict(native)["cells"]!=mask.area:raise ValueError("Native Figure count mismatch")
            r=Region(ident,_source(ref),origin,mask,None,int(outside[root]),None,
                     sha256(raw[flat].tobytes()).hexdigest(),
                     x==0 or y==0 or x+mask.width==frame.width or y+mask.height==frame.height,
                     native_counts=native,relative=evidence)
            combined={p.region_id:p for p in old}
            if ident not in combined or rank>(combined[ident].relative.margin,combined[ident].mask.area):
                combined[ident]=r
            bands[band]=sorted(combined.values(),
                key=lambda z:(-z.relative.margin,-z.mask.area,z.region_id))[:meter.limits.per_band]


def relative_regions(frame,ref,meter,*,engine="original"):
    if engine not in {"original","incremental"}:raise ValueError("Unknown relative implementation")
    incremental=engine=="incremental"
    u,v,weights=_edges(frame.rgb,frame.width,frame.height,meter)
    n=frame.width*frame.height;raw_edges=len(weights);weight_sum=int(weights.sum(dtype=np.int64))
    levels=[];bands={};pool=np.zeros(n,dtype=bool);materialized=set()
    try:
        exact=weights==0
        parent=_connected(np.arange(n,dtype=np.int32),u[exact],v[exact],meter)
        meter.add("relative_pointer_cells",n)
        meter.add("edge_work",raw_edges)
        a=parent[u];b=parent[v];internal=a==b
        areas=np.bincount(parent,minlength=n).astype(np.int64)
        interior_sum=np.zeros(n,np.int64);interior_count=np.zeros(n,np.int64)
        np.add.at(interior_sum,a[internal],weights[internal]);np.add.at(interior_count,a[internal],1)
        g=_timed(meter,"relative_contract_seconds",_contract,a[~internal],b[~internal],
                 weights[~internal].astype(np.int64),np.ones(int((~internal).sum()),np.int64),weights[~internal],n,meter)
        active=np.flatnonzero(areas) if incremental else None
        initial_count=len(active) if incremental else int(np.count_nonzero(areas))
        if incremental:
            best_p=np.empty(n,np.int64);best_q=np.empty(n,np.int64)
        targets=list(_checkpoints(initial_count,meter.limits.levels))
        round_index=0;last_need=None
        _timed(meter,"relative_conservation_seconds",_conservation,
               areas,interior_sum,interior_count,g,n,raw_edges,weight_sum,meter)
        _timed(meter,"relative_sample_seconds",_save,frame,ref,parent,areas,interior_sum,interior_count,g,
              round_index,initial_count,last_need,bands,pool,materialized,levels,meter,incremental=incremental)
        while targets and len(g.a) and len(levels)<meter.limits.levels:
            meter.add("union_passes",1,meter.limits.union_passes)
            mean,inside,need=_timed(meter,"relative_cost_seconds",_costs_active if incremental else _costs,
                                    g,areas,interior_sum,interior_count,meter)
            if incremental:
                selected=_timed(meter,"relative_reciprocal_seconds",_reciprocal_min,
                                g,mean,need,n,meter,best_p,best_q)
            else:
                selected=_timed(meter,"relative_reciprocal_seconds",_reciprocal,g,mean,need,n,meter)
            left,right=g.a[selected],g.b[selected]
            merged=len(left);last_need=int(need[selected].max())
            # Disjoint reciprocal pairs: each entire shared contact group
            # becomes internal once. Other contacts map to the quotient graph.
            meter.add("relative_merges",merged)
            started=monotonic()
            try:
                if incremental:
                    meter.add("relative_pointer_cells",len(right)+len(active))
                    parent[right]=left
                    active=active[parent[active]==active]
                else:
                    meter.add("relative_pointer_cells",n)
                    remap=np.arange(n,dtype=np.int32);remap[right]=left
                    parent=remap[parent]
                areas[left]+=areas[right];areas[right]=0
                interior_sum[left]+=interior_sum[right]+g.sums[selected];interior_sum[right]=0
                interior_count[left]+=interior_count[right]+g.counts[selected];interior_count[right]=0
            finally:
                meter.n["relative_parent_seconds"]+=monotonic()-started
            if incremental:
                g=_timed(meter,"relative_contract_seconds",_local_contract,g,selected,parent,n,meter)
            else:
                keep=~selected
                g=_timed(meter,"relative_contract_seconds",_contract,remap[g.a[keep]],remap[g.b[keep]],
                         g.sums[keep],g.counts[keep],g.mins[keep],n,meter)
            round_index+=1
            _timed(meter,"relative_conservation_seconds",_conservation,areas,interior_sum,interior_count,
                   g,n,raw_edges,weight_sum,meter,active=active)
            meter.n["relative_committed_merges"]+=merged
            remaining=initial_count-meter.n["relative_committed_merges"]
            if remaining<=targets[0]:
                while targets and remaining<=targets[0]:targets.pop(0)
                if incremental:
                    parent=_timed(meter,"relative_parent_seconds",_resolve,parent,meter)
                    meter.add("relative_pointer_cells",n)
                    if not np.array_equal(np.bincount(parent,minlength=n),areas):
                        raise ValueError("Lazy representative membership/area mismatch")
                    _timed(meter,"relative_conservation_seconds",_conservation,areas,interior_sum,interior_count,
                           g,n,raw_edges,weight_sum,meter)
                _timed(meter,"relative_sample_seconds",_save,frame,ref,parent,areas,interior_sum,interior_count,g,
                       round_index,initial_count,last_need,bands,pool,materialized,levels,meter,incremental=incremental)
    except _Stop:
        # Only complete already-sampled partitions can contribute regions.
        # A half-completed contraction never enters the study or memory.
        pass
    retained=[];run_count=0
    for band in sorted(bands):
        for r in bands[band]:
            if len(retained)>=meter.limits.candidates or run_count+len(r.mask.runs)>meter.limits.runs:continue
            retained.append(r);run_count+=len(r.mask.runs)
    meter.n["retained_runs"]=run_count
    covered=np.zeros(n,dtype=np.uint8);total=0
    for r in retained:
        x,y=r.origin;total+=r.mask.area
        for dy,a,b in r.mask.runs:
            covered[(y+dy)*frame.width+x+a:(y+dy)*frame.width+x+b]=1
    coverage=int(covered.sum())
    return tuple(levels),tuple(retained),coverage,total-coverage
