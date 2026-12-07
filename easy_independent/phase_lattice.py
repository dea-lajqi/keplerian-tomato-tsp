"""Lift Lambert witnesses along integer revolutions of both target orbits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import dist, pi, sqrt
from pathlib import Path
import sys
import time

import numpy as np
import pykep

from clock_search import bank_groups
from geometry import geometry
from lift_windows import directional_frontier, fast_cost
from main import load_evaluator


def initialize():
    global UDP, DV, PERIOD, MU
    UDP = load_evaluator('easy')
    DV = fast_cost(UDP)
    _,PERIOD = geometry(UDP)
    MU = UDP.tomatoes[0].mu_central_body


def arc_parameters(a,b,d,t,cap):
    r1,v1 = UDP.tomatoes[a].eph(d)
    r2,v2 = UDP.tomatoes[b].eph(d+t)
    for cw in (False,True):
        try:
            arc = pykep.lambert_problem(r1,r2,t*pykep.DAY2SEC,MU,cw,UDP.max_revs)
        except (RuntimeError,ValueError):
            continue
        for i,(u,v) in enumerate(zip(arc.get_v1(),arc.get_v2())):
            dv = dist(u,v1)+dist(v,v2)
            if dv>cap:
                continue
            energy = sum(x*x for x in u)/2-MU/dist(r1,(0,0,0))
            period = 2*pi*MU/((-2*energy)*sqrt(-2*energy))/pykep.DAY2SEC if energy<0 else 0
            yield (i+1)//2,period,dv


def clocks(rows):
    d,t = rows[:,:2].T
    a = d+t
    f = directional_frontier(d,a)
    r = directional_frontier(-a,-d)
    return d[f],np.r_[a[f],np.inf],-a[r],np.r_[-d[r],np.inf]


def pick_phases(rows,pa,pb,bins):
    d,t,v = rows.T
    p = np.floor(np.mod(d,pa)/pa*bins).astype(np.int32)
    q = np.floor(np.mod(d+t,pb)/pb*bins).astype(np.int32)
    codes = bins*p+q
    chosen = set()
    for criterion in (v,t):
        order = np.lexsort((criterion,codes))
        _,where = np.unique(codes[order],return_index=True)
        chosen.update(order[where])
    return rows[sorted(chosen)]


def search(job):
    a,b,rows,cap,horizon,bins,tolerance,gap = job
    pa,pb = PERIOD[a],PERIOD[b]
    dep,arr,before,latest = clocks(rows)
    phases = pick_phases(rows,pa,pb,bins)
    candidates = {}
    for d,t,_ in phases:
        source = d+pa*np.arange(int(np.ceil(-d/pa)),1+int(np.floor((horizon-d)/pa)))
        for turns,arc_period,dv in arc_parameters(a,b,d,t,cap):
            ideal = t + arc_period*np.arange(-turns,2 if arc_period else 1)
            arrival0 = (source[:,None]+ideal[None,:]).ravel()
            departure = np.repeat(source,len(ideal))
            destination = d+t+pb*np.rint((arrival0-d-t)/pb)
            error = np.abs(destination-arrival0)
            short = destination-departure
            good = (error<=tolerance)&(departure>=0)&(short>=.001)&(destination<=horizon)
            i = np.flatnonzero(good)
            if not i.size:
                continue
            x,y = departure[i],destination[i]
            f = arr[np.searchsorted(dep,x)]-y
            r = latest[np.searchsorted(before,-y)]+x
            interesting = i[np.maximum(f,r)>=gap]
            for j in interesting:
                x,z = float(departure[j]),float(short[j])
                key = (int(x*1024),int((x+z)*1024))
                candidate = (float(error[j])+dv*.0001,x,z)
                previous = candidates.get(key)
                if previous is None or candidate<previous:
                    candidates[key] = candidate
    events = []
    for _,d,t in candidates.values():
        v = DV(a,b,d,t)
        if v<=cap:
            # The official evaluator remains the authority at the threshold.
            exact = float(UDP.compute_transfer(a,b,d,t))
            if exact<=cap:
                events.append((a,b,d,t,exact))
    return a,b,cap,len(phases),len(candidates),events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,action='append',required=True)
    parser.add_argument('--bank-dir',type=Path,action='append',default=[])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--horizon',type=float,default=109)
    parser.add_argument('--cap',type=float,choices=(100,600),default=100)
    parser.add_argument('--bins',type=int,default=32)
    parser.add_argument('--tolerance',type=float,default=.075)
    parser.add_argument('--gap',type=float,default=.04)
    parser.add_argument('--workers',type=int,default=9)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.txt').write_text('\n'.join(sys.argv)+'\n')
    udp = load_evaluator('easy')
    _,period = geometry(udp)
    shards = [file for directory in args.bank_dir for file in sorted(directory.glob('events-*.npz'))]
    all_groups = bank_groups(args.bank+shards,args.horizon,udp.n_tomatoes)
    jobs = []
    for (a,b),rows in all_groups.items():
        if args.cap==600 and (period[a]<1)==(period[b]<1):
            continue
        rows = rows[(rows[:,2]<=args.cap)&(rows[:,0]+rows[:,1]<=args.horizon)]
        if len(rows):
            jobs.append((a,b,rows,args.cap,args.horizon,args.bins,args.tolerance,args.gap))
    del all_groups
    checked = found = 0
    since = time.monotonic()
    pending = []
    print('PHASE JOBS',len(jobs),'seeds',sum(len(job[2]) for job in jobs),flush=True)
    with ProcessPoolExecutor(args.workers,initializer=initialize) as pool:
        for i,(_,_,_,phases,attempts,rows) in enumerate(pool.map(search,jobs),1):
            checked += attempts
            found += len(rows)
            pending.extend(rows)
            if i%16 == 0 or i == len(jobs):
                np.savez_compressed(args.out/f'events-{i:04d}.npz',events=np.asarray(pending).reshape(-1,5))
                pending.clear()
                print('PHASE',i,'/',len(jobs),'checked',checked,'strict_events',found,'seconds',round(time.monotonic()-since,1),flush=True)


if __name__=='__main__':
    main()
