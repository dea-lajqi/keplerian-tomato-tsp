#!/usr/bin/env python3
"""Subset DP around a late bottleneck; reuse GPU masks outside the rebuilt block."""
import argparse, json, math, time
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
import numpy as np
from gpu_event_dp import solve_leg
from main_submission import load_evaluator, read_record, audit


def merge(dst, src):
    for q, item in src.items():
        r = item[0]
        if any(k <= q and v[0] <= r for k,v in dst.items()):
            continue
        dst[q] = item
        for k in list(dst):
            if k > q and dst[k][0] >= r:
                del dst[k]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--instance', choices=['easy','medium'], required=True)
    ap.add_argument('--bank', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=300)
    ap.add_argument('--step', type=float, default=.03125)
    ap.add_argument('--first', type=int, help='First movable node position, zero based')
    ap.add_argument('--last', type=int, help='Last movable node position, inclusive')
    ap.add_argument('--positions', nargs='+', type=int, help='2–8 distinct movable zero-based positions; intervening nodes remain fixed')
    args=ap.parse_args()
    if not (math.isfinite(args.seconds) and args.seconds>0 and math.isfinite(args.step) and .005<=args.step<=.125):
        ap.error('Invalid search budget or step')
    udp=load_evaluator(args.instance)
    _,seed,_=read_record(args.instance)
    check,dvs=audit(udp,seed)
    if not check['strict_valid']: raise ValueError('Seed is not strict-valid')
    p,d,t=seed['path'],seed['dep'],seed['tof']; n=len(p)
    best=check['fitness'][0]; budget=udp.n_dv_exception
    defaults=(43,48) if args.instance=='easy' else (157,162)
    lo=args.first if args.first is not None else defaults[0]
    hi=args.last if args.last is not None else defaults[1]
    if args.positions is not None:
        if args.first is not None or args.last is not None: ap.error('Use either --positions or --first/--last')
        selected=sorted(set(args.positions))
        if len(selected)!=len(args.positions) or not (2<=len(selected)<=8 and 1<=selected[0] and selected[-1]<n): ap.error('Choose 2–8 distinct movable positions, excluding first node')
        lo,hi=selected[0],selected[-1]
    else:
        if not (1<=lo<=hi<n and 2<=hi-lo+1<=8): ap.error('Choose 2–8 movable positions, excluding first node')
        selected=list(range(lo,hi+1))
    seed_best=best
    start=time.monotonic(); deadline=start+args.seconds
    calls=0; changed=0; transitions=0
    seed_edges={(a,b):(d[k],t[k],dvs[k]) for k,(a,b) in enumerate(zip(p,p[1:]))}
    def check_time():
        if time.monotonic()>deadline: raise TimeoutError('Time budget reached')
    @lru_cache(maxsize=250000)
    def evaluate(a,b,dep,tof):
        return float(udp.compute_transfer(a,b,dep,tof))
    def run_edge(labels,a,b,arrays):
        nonlocal calls, transitions
        if not labels: return {}
        ds,ars,normal,special=arrays
        edge=seed_edges.get((a,b),(-1.,udp.min_tof,float('inf')))
        out,nc=solve_leg(labels,ds,ars,normal,special,edge,
            lambda x,y:evaluate(a,b,x,y),udp.dv_threshold_exception,
            udp.dv_threshold,udp.min_tof,budget,deadline)
        calls+=nc; transitions+=1
        return {q:(r,sch[:-1]+((a,b,*sch[-1]),)) for q,(r,sch) in out.items()}
    def fixed(k):
        ds=bank[f'dep_{k}']; ars=bank[f'arr_{k}']
        normal=np.unpackbits(bank[f'normal_{k}'],axis=1,count=len(ars)).astype(bool)
        special=np.unpackbits(bank[f'special_{k}'],axis=1,count=len(ars)).astype(bool)
        return ds,ars,normal,special
    def publish(labels):
        nonlocal best,changed
        for _,sch in sorted(labels.values(),key=lambda x:sum(x[1][-1][2:])):
            if len(sch)!=n-1: continue
            route=[sch[0][0]]+[x[1] for x in sch]
            different=route!=p
            if different: changed+=1
            sol={'path':route,'dep':[x[2] for x in sch],'tof':[x[3] for x in sch]}
            score=sol['dep'][-1]+sol['tof'][-1]
            if score>=best-1e-9 and not (different and score<=seed_best+1e-8): continue
            result,measured=audit(load_evaluator(args.instance),sol)
            print('FINAL REPLAY',json.dumps(result),flush=True)
            if not result['strict_valid']: continue
            score=result['fitness'][0]
            record=score<best-1e-9
            if not record and not (different and score<=seed_best+1e-8): continue
            if record: best=score
            args.out.mkdir(parents=True,exist_ok=True)
            kind='gateway' if record else 'alternate'
            target=args.out/f'{args.instance}_{kind}_{score:.12f}_{uuid4().hex[:10]}.json'
            tmp=target.with_suffix('.tmp')
            tmp.write_text(json.dumps({'solution':sol,'path':route,'transfers':[[*x,v] for x,v in zip(sch,measured)],'arrival_day':score,'validation':result,'provenance':{'method':'gateway_subset_dp','positions':selected,'step':args.step}},indent=2,allow_nan=False)+'\n')
            tmp.replace(target)
            print('NEW STRICT RECORD' if record else 'STRICT ALTERNATIVE',score,target,flush=True)

    def sparse_search(labels):
        # Reassign one shared set of tomatoes across separated positions. Fixed
        # nodes in the gap must still be visited, with full time propagation.
        nodes=[p[i] for i in selected]
        slots=set(selected)
        full=(1<<len(nodes))-1
        layer={(0,p[lo-1]):labels}
        for pos in range(lo,hi+1):
            check_time()
            k=pos-1
            fixed_arrays=fixed(k)
            def coarse(values):
                low,high=float(values[0]),float(values[-1])
                g=np.arange(math.ceil(low/args.step),math.floor(high/args.step)+1,dtype=np.int64)*args.step
                return np.unique(np.r_[g,low,high])
            ds=np.unique(np.r_[coarse(fixed_arrays[0]),d[k]])
            ars=np.unique(np.r_[coarse(fixed_arrays[1]),d[k]+t[k]])
            chron=ars[None,:]-ds[:,None]>=udp.min_tof-1e-12
            @lru_cache(maxsize=None)
            def states(a,departure):
                grid=ds if departure else ars
                rv=[udp.tomatoes[a].eph(float(x)) for x in grid]
                r=np.array([x[0] for x in rv]); v=np.array([x[1] for x in rv])
                return r/np.linalg.norm(r,axis=1)[:,None],v
            @lru_cache(maxsize=24)
            def pair(a,b):
                check_time()
                if (a,b)==(p[k],p[k+1]): return fixed_arrays
                u,v=states(a,True); w,z=states(b,False)
                cross=np.cross(u[:,None,:],w[None,:,:]); norm=np.linalg.norm(cross,axis=2)
                bound=(np.abs(np.einsum('ijk,ik->ij',cross,v))+np.abs(np.einsum('ijk,jk->ij',cross,z)))/np.maximum(norm,1e-30)
                bound[norm<1e-8]=0.
                return ds,ars,chron&(bound<=udp.dv_threshold+1e-5),chron&(bound<=udp.dv_threshold_exception+1e-5)
            nxt={}
            for (mask,a),lab in sorted(layer.items(),key=lambda x:min(y[0] for y in x[1].values())):
                check_time()
                choices=[(mask|(1<<j),b) for j,b in enumerate(nodes) if not mask&(1<<j)] if pos in slots else [(mask,p[pos])]
                for nm,b in choices:
                    out=run_edge(lab,a,b,pair(a,b))
                    if out: merge(nxt.setdefault((nm,b),{}),out)
            pair.cache_clear(); states.cache_clear()
            layer=nxt
            print('SPARSE POSITION',pos,'/',hi,'states',len(layer),'requests',calls,'exact_evals',evaluate.cache_info().misses,'seconds',round(time.monotonic()-start,1),flush=True)
            if not layer: return
        # Join the final movable node to the unchanged suffix. For the first
        # join, evaluate the altered pair on the same per-leg lattice as above.
        for (mask,a),lab in layer.items():
            if mask!=full: continue
            if hi+1<n:
                k=hi; b=p[hi+1]
                if (a,b)==(p[k],p[k+1]): arrays=fixed(k)
                else:
                    # Use the complete existing per-leg grid at the exit.
                    ds=bank[f'dep_{k}']; ars=bank[f'arr_{k}']
                    rv1=[udp.tomatoes[a].eph(float(x)) for x in ds]; rv2=[udp.tomatoes[b].eph(float(x)) for x in ars]
                    r1=np.array([x[0] for x in rv1]); v1=np.array([x[1] for x in rv1]); r2=np.array([x[0] for x in rv2]); v2=np.array([x[1] for x in rv2])
                    u=r1/np.linalg.norm(r1,axis=1)[:,None]; w=r2/np.linalg.norm(r2,axis=1)[:,None]
                    cross=np.cross(u[:,None,:],w[None,:,:]); norm=np.linalg.norm(cross,axis=2)
                    bound=(np.abs(np.einsum('ijk,ik->ij',cross,v1))+np.abs(np.einsum('ijk,jk->ij',cross,v2)))/np.maximum(norm,1e-30)
                    bound[norm<1e-8]=0.
                    chron=ars[None,:]-ds[:,None]>=udp.min_tof-1e-12
                    arrays=ds,ars,chron&(bound<=udp.dv_threshold+1e-5),chron&(bound<=udp.dv_threshold_exception+1e-5)
                lab=run_edge(lab,a,b,arrays)
                for k in range(hi+1,n-1):
                    if not lab: break
                    lab=run_edge(lab,p[k],p[k+1],fixed(k))
            print('SPARSE FINISH via',a,'labels',{q:round(r,6) for q,(r,_) in lab.items()},flush=True)
            publish(lab)
    try:
        with np.load(args.bank,allow_pickle=False) as bank:
            if not (np.array_equal(bank['path'],p) and np.array_equal(bank['seed_dep'],d) and np.array_equal(bank['seed_tof'],t) and float(bank['min_tof'])==udp.min_tof): raise ValueError('Bank/seed mismatch')
            labels={0:(0.,())}
            print('SEED',args.instance,best,'movable positions',lo,hi,'nodes',[p[i] for i in selected],flush=True)
            for k in range(lo-1):
                labels=run_edge(labels,p[k],p[k+1],fixed(k))
                if not labels: raise ValueError('Prefix unreachable')
            print('PREFIX', {q:round(r,6) for q,(r,_) in labels.items()},flush=True)
            if args.positions is not None:
                sparse_search(labels)
            else:
                nodes=p[lo:hi+1]; entry=p[lo-1]; exit_node=p[hi+1] if hi+1<n else None
                # Shared lattice over the block; include exact original epochs. Exact seed edges are also handled separately.
                low=min(x[0] for x in labels.values()); high=min(best,d[hi if exit_node is not None else hi-1]+t[hi if exit_node is not None else hi-1]+2.)
                if high<low: raise ValueError('Invalid block time window')
                grid=np.arange(math.ceil(low/args.step),math.floor(high/args.step)+1,dtype=np.int64)*args.step
                idx=range(lo-1,min(hi+1,n-1))
                grid=np.unique(np.r_[grid,low,high,[d[k] for k in idx],[d[k]+t[k] for k in idx]])
                grid=grid[(grid>=low)&(grid<=high)]
                if len(grid)>3000: raise ValueError('Block grid too large: increase step')
                states={}
                for a in [entry]+nodes+([] if exit_node is None else [exit_node]):
                    check_time()
                    rv=[udp.tomatoes[a].eph(float(x)) for x in grid]
                    r=np.array([x[0] for x in rv]); v=np.array([x[1] for x in rv]); states[a]=(r/np.linalg.norm(r,axis=1)[:,None],v)
                chron=grid[None,:]-grid[:,None]>=udp.min_tof-1e-12
                @lru_cache(maxsize=64)
                def pair(a,b):
                    check_time()
                    u,v=states[a]; w,z=states[b]
                    cross=np.cross(u[:,None,:],w[None,:,:]); norm=np.linalg.norm(cross,axis=2)
                    bound=(np.abs(np.einsum('ijk,ik->ij',cross,v))+np.abs(np.einsum('ijk,jk->ij',cross,z)))/np.maximum(norm,1e-30)
                    bound[norm<1e-8]=0.
                    return grid,grid,chron&(bound<=udp.dv_threshold+1e-5),chron&(bound<=udp.dv_threshold_exception+1e-5)
                layer={(0,entry):labels}; full=(1<<len(nodes))-1
                for depth in range(len(nodes)):
                    nxt={}
                    # No beam pruning: keep nondominated time/exception labels per visited subset and last node.
                    for (mask,a),lab in sorted(layer.items(),key=lambda x:min(y[0] for y in x[1].values())):
                        check_time()
                        for j,b in enumerate(nodes):
                            if mask&(1<<j): continue
                            out=run_edge(lab,a,b,pair(a,b))
                            if out: merge(nxt.setdefault((mask|(1<<j),b),{}),out)
                    layer=nxt
                    print('SUBSET',depth+1,'/',len(nodes),'states',len(layer),'requests',calls,'exact_evals',evaluate.cache_info().misses,'seconds',round(time.monotonic()-start,1),flush=True)
                    if not layer: break
                # Evaluate each completed gateway endpoint through the full suffix independently.
                for (mask,a),lab in sorted(layer.items(),key=lambda x:min(y[0] for y in x[1].values())):
                    if mask!=full: continue
                    if exit_node is not None:
                        lab=run_edge(lab,a,exit_node,pair(a,exit_node))
                        for k in range(hi+1,n-1):
                            if not lab: break
                            lab=run_edge(lab,p[k],p[k+1],fixed(k))
                    print('FINISH via',a,'labels',{q:round(r,6) for q,(r,_) in lab.items()},flush=True)
                    publish(lab)
    except TimeoutError as e:
        print('STOP',e,flush=True)
    print('DONE',args.instance,'best',best,'changed_complete_labels',changed,'requests',calls,'exact_evals',evaluate.cache_info().misses,'transitions',transitions,'seconds',round(time.monotonic()-start,1),flush=True)

if __name__=='__main__': main()
