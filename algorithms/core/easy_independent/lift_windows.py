"""Recover continuous clock events from two-sided nominal frontier gaps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import dist, inf
from pathlib import Path
import sys
import time

import numpy as np
import pykep
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import load_evaluator
from geometry import geometry


def fast_cost(udp):
    planets = udp.tomatoes
    mu = planets[0].mu_central_body
    lambert = pykep.lambert_problem

    def evaluate(a,b,d,t):
        if d < 0 or t < .001:
            return inf
        r1,v1 = planets[a].eph(d)
        r2,v2 = planets[b].eph(d+t)
        best = inf
        for cw in (False,True):
            try:
                fit = lambert(r1,r2,t*pykep.DAY2SEC,mu,cw,udp.max_revs)
            except (RuntimeError,ValueError):
                continue
            for x,y in zip(fit.get_v1(),fit.get_v2()):
                best = min(best,dist(x,v1)+dist(y,v2))
        return best

    return evaluate


def directional_frontier(d, a):
    order = np.lexsort((a, -d))
    best = a[order]
    keep = np.r_[True, best[1:] < np.minimum.accumulate(best[:-1])]
    return order[keep][::-1]


def nominations(rows, cap, gap, bucket, shell, stride):
    # Lift initially infeasible cells whose clocks could beat the strict
    # profile in either direction. Also refine the clock on each side of
    # the jumps already visible in the nominal staircase.
    d,t,v = rows.T
    a = d+t
    indices = np.flatnonzero(v<=cap)
    result = []
    for reverse in (False,True):
        x,y = (-a,-d) if reverse else (d,a)
        if len(indices):
            base = indices[directional_frontier(x[indices],y[indices])]
            lookup = np.searchsorted(x[base],x)
            arrival = np.r_[y[base], np.inf][lookup]
            jump = np.flatnonzero(np.diff(np.r_[-np.inf,y[base],np.inf]) >= gap*.5)
            extreme = np.unique(np.clip(np.r_[jump-1,jump,jump+1],0,len(base)-1))
            result.extend(base[extreme])
            if stride:
                result.extend(base[::stride])
        else:
            arrival = np.full(len(rows),np.inf)
        choices = np.flatnonzero((v>cap)&(v<=cap+shell)&(y+gap<arrival))
        if choices.size:
            # A 2-D bin limits duplicate calls while leaving separate flight
            # modes intact. Round to the cheaper grid measurement per bin.
            cell = np.floor(d[choices]/bucket).astype(np.int64)*100000 + np.floor(t[choices]/bucket).astype(np.int64)
            order = np.lexsort((v[choices], cell))
            _, first = np.unique(cell[order], return_index=True)
            result.extend(choices[order[first]])
    return rows[np.unique(result).astype(int)]


def setup(horizon, radius):
    global DV, HORIZON, RADIUS
    DV = fast_cost(load_evaluator('easy'))
    HORIZON = horizon
    RADIUS = radius


def work(job):
    a,b,cap,points = job
    guard = cap-0.00015
    result = set()
    rescued = corners = 0
    for d,t,v in points:
        def cost(x):
            return DV(a,b,float(x[0]),float(x[1]))

        def constraint(x):
            return (guard-cost(x))/100

        def horizon(x):
            return HORIZON-x[0]-x[1]

        def offer(x):
            if x[0]>=0 and x[1]>=.001 and horizon(x)>=0:
                dv = cost(x)
                if dv <= cap:
                    result.add((a,b,float(x[0]),float(x[1]),dv))
                    return True
            return False

        bounds = ((max(0,d-RADIUS),d+RADIUS),(max(.001,t-RADIUS),t+RADIUS))
        x = np.array([d,t])
        if cost(x) > guard:
            fit = minimize(cost,x,bounds=bounds,method='Nelder-Mead',
                           options={'initial_simplex':[x, [d+.006,t], [d,t+.006]],
                                    'maxiter':50,'xatol':1e-6,'fatol':.0002})
            if not offer(fit.x):
                continue
            x = fit.x
            rescued += int(v>cap)
        cons = [{'type':'ineq','fun':constraint},{'type':'ineq','fun':horizon,'jac':lambda x: np.array([-1.,-1.])}]
        for vector in (np.ones(2), np.array([-1.,0.])):
            fit = minimize(lambda x: vector @ x,x,jac=lambda x:vector,bounds=bounds,
                           constraints=cons,method='SLSQP',options={'maxiter':32,'ftol':1e-9})
            corners += int(offer(fit.x))
    return a,b,cap,len(points),rescued,corners,sorted(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--horizon', type=float, default=109)
    parser.add_argument('--shell', type=float, default=13)
    parser.add_argument('--cap', type=float, choices=(100,600), default=100)
    parser.add_argument('--pair', action='append', default=[], metavar='FROM,TO')
    parser.add_argument('--radius', type=float, default=.050)
    parser.add_argument('--bucket', type=float, default=.16)
    parser.add_argument('--gap', type=float, default=.18)
    parser.add_argument('--stride', type=int, default=0)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'command.txt').write_text('\n'.join(sys.argv)+'\n')
    udp = load_evaluator('easy')
    evaluate = fast_cost(udp)
    for a,b,d,t in [(24,6,83.3125,6.45),(19,4,66.,.5),(34,23,0.,.034),(31,37,46.3,4.7)]:
        expected = udp.compute_transfer(a,b,d,t)
        actual = evaluate(a,b,d,t)
        if abs(expected-actual)>1e-8:
            raise RuntimeError(f'Native Lambert mismatch: {(a,b,d,t)} {actual} != {expected}')
    floor,period = geometry(udp)
    selected = {tuple(map(int,pair.split(','))) for pair in args.pair}
    with np.load(args.bank,allow_pickle=False) as raw:
        data = raw['events']
    data = data[(data[:,4]<=args.cap+args.shell)&(data[:,2]+data[:,3]<=args.horizon)]
    codes = data[:,0].astype(np.int32)*udp.n_tomatoes + data[:,1].astype(np.int32)
    order = np.argsort(codes,kind='stable')
    keys,cuts = np.unique(codes[order],return_index=True)
    jobs = []
    for key, group in zip(keys, np.split(order,cuts[1:])):
        a,b = divmod(int(key),udp.n_tomatoes)
        if selected and (a,b) not in selected:
            continue
        if not selected and args.cap == 600 and (period[a]<1) == (period[b]<1):
            continue
        if floor[a,b] <= args.cap:
            points = nominations(data[group,2:5],args.cap,args.gap,args.bucket,args.shell,args.stride)
            jobs.extend((a,b,args.cap,points[i:i+96]) for i in range(0,len(points),96))
    print('LIFT JOBS',len(jobs),'points',sum(len(job[3]) for job in jobs),flush=True)
    start = time.monotonic()
    pending = []
    measured = rescued = corners = 0
    with ProcessPoolExecutor(args.workers,initializer=setup,initargs=(args.horizon,args.radius)) as pool:
        for index,(a,b,cap,count,found,edges,rows) in enumerate(pool.map(work,jobs),1):
            measured += count
            rescued += found
            corners += edges
            pending.extend(rows)
            if index%48 == 0 or index == len(jobs):
                verified = []
                for a,b,d,t,_ in pending:
                    dv = udp.compute_transfer(a,b,d,t)
                    if dv<=args.cap:
                        verified.append((a,b,d,t,dv))
                np.savez_compressed(args.out/f'events-{index:04d}.npz',events=np.asarray(verified).reshape(-1,5))
                pending.clear()
                print('LIFT',index,'/',len(jobs),'points',measured,'rescues',rescued,'corners',corners,
                      'new_replayed',len(verified),'seconds',round(time.monotonic()-start,2),flush=True)


if __name__ == '__main__':
    main()
