#!/usr/bin/env python3
"""Compact global Easy GPU nominations by pair; verify frontier witnesses in ESA.
Normal candidate screening uses the GPU nomination guard; no claim of continuous
optimality or a formal bound on untested GPU errors. Never overwrite a bank.
"""
import argparse
import math
from pathlib import Path
from time import monotonic
import numpy as np


def verified_frontier(rows, evaluate, guard=.02, caps=(100.,600.)):
    # Descending departure, ascending arrival. All bank epochs are dyadic ticks.
    order = np.lexsort((rows[:,2]+rows[:,3], -rows[:,2]))
    rows = rows[order]
    ends = rows[:,2]+rows[:,3]
    measured = {}
    kept = set()
    calls = rejected = 0
    for cap in caps:
        eligible = np.flatnonzero(rows[:,4] <= cap+guard)
        # If an apparent frontier witness fails exact replay, remove it and
        # recompute the frontier: formerly dominated nominations may reappear.
        while len(eligible):
            arrivals = ends[eligible]
            prior = np.r_[np.inf, np.minimum.accumulate(arrivals[:-1])]
            ids = eligible[arrivals < prior]
            bad = []
            for j in ids:
                j = int(j)
                if j not in measured:
                    try:
                        v = float(evaluate(*rows[j,:4]))
                    except (ValueError, RuntimeError, FloatingPointError, OverflowError):
                        v = math.nan
                    measured[j] = v
                    calls += 1
                v = measured[j]
                if not math.isfinite(v) or not 0 <= v <= cap:
                    bad.append(j)
            if not bad:
                kept.update(map(int,ids))
                break
            rejected += len(bad)
            eligible = eligible[~np.isin(eligible,bad)]
    ids = sorted(kept)
    out = rows[ids].copy()
    if ids:
        out[:,4] = [measured[j] for j in ids]
    return out,calls,rejected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--target',type=float,default=111.75)
    p.add_argument('--guard',type=float,default=.02)
    a=p.parse_args()
    if a.out.exists(): raise FileExistsError(f'Output already exists: {a.out}')
    if not (0<a.target<=200 and math.isfinite(a.guard) and a.guard>=0): raise ValueError('Invalid target/guard')
    from main_submission import load_evaluator
    udp=load_evaluator('easy')
    n=udp.n_tomatoes
    with np.load(a.bank,allow_pickle=False) as f:
        meta={k:f[k] for k in ('schema','instance','seed_sha256','verification')}
        if str(meta['schema'].item())!='kttsp-lambert-1' or str(meta['instance'].item())!='easy' or str(meta['verification'].item())!='passed':
            raise ValueError('Wrong bank schema, instance or verification')
        data=f['events']
    if data.ndim!=2 or data.shape[1]!=5 or len(data)==0: raise ValueError('Expected nonempty Nx5 bank')
    print('INPUT',len(data),'rows',round(data.nbytes/1024**2,1),'MiB',flush=True)
    # GPU writer sorts lexicographically by (from,to,departure,tof).
    # Avoid a global np.unique or millions of Python tuples.
    pair=(data[:,0].astype(np.int32)*n+data[:,1].astype(np.int32))
    if np.any(pair[1:]<pair[:-1]):
        print('Bank not grouped: sorting by pair',flush=True)
        ix=np.argsort(pair,kind='stable'); data=data[ix]; pair=pair[ix]; del ix
    bounds=np.r_[0,np.flatnonzero(pair[1:]!=pair[:-1])+1,len(pair)]
    del pair
    out=[]; calls=bad=valid=0; start=monotonic()
    def evaluate(x,y,d,t): return udp.compute_transfer(int(x),int(y),float(d),float(t))
    for i,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:]),1):
        rows=data[lo:hi]
        # GPU-generated time grid is exact binary fractions of a day. Reject
        # off-grid input rather than incorrectly applying a single-clock filter.
        if not np.all(np.isfinite(rows)) or np.any(rows[:,:2]!=np.floor(rows[:,:2])) or np.any(rows[:,:2]<0) or np.any(rows[:,:2]>=n) or np.any(rows[:,0]==rows[:,1]):
            raise ValueError(f'Invalid bank rows in pair {i}')
        if not np.all(rows[:,2:4]*64==np.rint(rows[:,2:4]*64)):
            raise ValueError('Expected 1/64-day grid; do not use this compactor on off-grid seed events')
        rows=rows[(rows[:,2]>=0)&(rows[:,3]>=udp.min_tof)&(rows[:,2]+rows[:,3]<=a.target)]
        if len(rows):
            valid+=len(rows)
            part,c,r=verified_frontier(rows,evaluate,a.guard,(udp.dv_threshold,udp.dv_threshold_exception))
            calls+=c; bad+=r
            if len(part): out.append(part)
        if i%50==0 or i==len(bounds)-1:
            print('COMPACT',i,'/',len(bounds)-1,'exact_replays',calls,'kept',sum(map(len,out)),'failed_cap_witnesses',bad,'seconds',round(monotonic()-start,1),flush=True)
    if not out: raise RuntimeError('No exact feasible candidates')
    compact=np.concatenate(out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**meta,events=compact)
    tmp.rename(a.out)
    print('DONE', 'input_under_target',valid,'exact_replays',calls,'frontier',len(compact),'failed_cap_witnesses',bad,'output',a.out,flush=True)

if __name__=='__main__': main()
