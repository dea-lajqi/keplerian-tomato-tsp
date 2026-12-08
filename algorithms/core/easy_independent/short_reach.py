"""Search sub-grid transfers using a reachable tube around the departure orbit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from lift_windows import fast_cost
from kttsp_lambert_easy_global import _orbital_states
from main import load_evaluator
from plane_shoot import lower_bounds


DAY = 86400.


def reachable(mu,peri,cap,tof):
    """Return the narrowest certified displacement tube among tested radii."""
    best = (math.inf,math.nan)
    for fraction in np.linspace(.06,.70,33):
        tube = peri*fraction
        derivative = math.sqrt(2*mu/(peri-tube)**3)
        radius = cap*math.sinh(derivative*tof*DAY)/derivative
        if radius<tube:
            best = min(best,(radius,derivative))
    return best


def init():
    global UDP,DV
    UDP=load_evaluator('easy')
    DV=fast_cost(UDP)


def inspect(job):
    src,dst,cap,derivative,arrivals,offsets,maximum = job
    best_departure = -1.
    actual = []
    calls = 0
    for a,distance in zip(arrivals,offsets):
        lo = max(.001,math.asinh(distance*derivative/cap)/(derivative*DAY)-1e-10)
        hi = min(maximum,a,a-best_departure)
        if hi<lo:
            continue

        def delta(t):
            nonlocal calls
            calls+=1
            return DV(src,dst,max(0,float(a-t)),float(t))-cap

        samples = np.linspace(lo,hi,9)
        costs = np.array([delta(t) for t in samples])
        valid = np.flatnonzero(costs<=0)
        if len(valid):
            i = int(valid[0])
            t = float(samples[i])
            if i and costs[i-1]>0:
                t = brentq(delta,float(samples[i-1]),t,xtol=5e-13)+1e-11
        else:
            i = int(np.argmin(costs))
            if costs[i]>45 or hi-lo<1e-11:
                continue
            left,right = samples[max(0,i-1)],samples[min(8,i+1)]
            fit = minimize_scalar(delta,bounds=(left,right),method='bounded',options={'xatol':1e-12})
            if fit.fun>0:
                continue
            t = float(fit.x)
            if left<t and delta(left)>0:
                t = brentq(delta,left,t,xtol=5e-13)+1e-11
        d = float(a-t)
        dv = float(UDP.compute_transfer(src,dst,d,t))
        if d>=0 and t>=.001 and dv<=cap:
            best_departure = d
            actual.append((src,dst,d,t,dv))
    return src,dst,len(arrivals),calls,actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--deadline',type=float,default=108.84770089476409)
    parser.add_argument('--cap',type=int,choices=(100,600),default=100)
    parser.add_argument('--to',type=float,default=.0156249)
    parser.add_argument('--ticks',type=int,default=1024)
    parser.add_argument('--workers',type=int,default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    udp = load_evaluator('easy')
    floor,_ = lower_bounds(udp)
    elements = udp.tomato_orbital_parameters
    peri=elements[:,0]*(1-elements[:,1])
    apo=elements[:,0]*(1+elements[:,1])
    mu = udp.tomatoes[0].mu_central_body
    times = np.arange(math.ceil(args.deadline*args.ticks)+1,dtype=np.float64)/args.ticks
    state = _orbital_states(np,elements[:,None,:],times)
    positions = np.ascontiguousarray(state[:,:,:3])
    del state
    for a,i in [(0,11),(24,len(times)//2),(32,len(times)-1)]:
        if np.linalg.norm(positions[a,i]-udp.tomatoes[a].eph(float(times[i]))[0])>1e-4:
            raise RuntimeError('Independent ephemeris check failed')
    bands = [reachable(mu,r,args.cap,args.to) for r in peri]
    jobs = []
    excluded_pairs=0
    for a,b in np.argwhere(floor<=args.cap):
        radius,derivative=bands[a]
        if not math.isfinite(radius):
            raise ValueError('Flight limit needs a larger certified tube')
        if max(peri[b]-apo[a],peri[a]-apo[b])>radius+1e-4:
            excluded_pairs+=1
            continue
        distance=np.linalg.norm(positions[b]-positions[a],axis=1)
        possible=(distance<=radius+1e-4)&(times>=.001)&(times<=args.deadline)
        if possible.any():
            jobs.append((int(a),int(b),args.cap,derivative,times[possible],distance[possible],args.to))
        else:
            excluded_pairs+=1
    del positions
    print('TUBE','cap',args.cap,'arrivals',len(times),'pairs entering cap tube',len(jobs),
          'pairs outside at sampled arrivals',excluded_pairs,flush=True)
    output = []
    sampled=calls=0
    with ProcessPoolExecutor(args.workers,initializer=init) as pool:
        for index,(_,_,count,work,records) in enumerate(pool.map(inspect,jobs),1):
            sampled+=count
            calls+=work
            output.extend(records)
            if index%12==0 or index==len(jobs):
                print('SHORT',index,'/',len(jobs),'arrivals',sampled,'Lambert calls',calls,'replayed rows',len(output),flush=True)
    np.savez_compressed(args.out/'events-short.npz',events=np.asarray(output).reshape(-1,5))


if __name__=='__main__':
    main()
