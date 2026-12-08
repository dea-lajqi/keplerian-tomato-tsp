"""Nominate absent transfer columns from the exact finite-bank deadline gap."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
from scipy.optimize import minimize

from campaign import ARC_DTYPE, N, load_evaluator, read_record
from native_calendar import orbital_groups

SHIFT=1e-9
MINIMUM=.0100000001
BUDGET=5


def load_profiles(filename,edges):
    data=np.memmap(filename,mode='r',dtype=np.uint8)
    profiles={}
    pos=0
    for special in range(2):
        for a in range(N):
            for b in range(N):
                length=struct.unpack_from('<I',data,pos)[0]
                pos+=4
                if (a,b) in edges:
                    profiles[a,b,special]=np.ndarray(length,dtype=ARC_DTYPE,buffer=data,offset=pos)
                pos+=length*ARC_DTYPE.itemsize
    if pos!=len(data):
        raise ValueError('Profile index does not match the file length')
    return profiles


def arrive(profile,ready):
    i=np.searchsorted(profile['departure'],ready)
    return profile['release'][i] if i<len(profile) else math.inf


def leave(profile,deadline):
    i=np.searchsorted(profile['release'],deadline,side='right')
    return profile['departure'][i-1] if i else -math.inf


def envelopes(path,profiles,lower,deadline,bridges):
    forward=np.full((N,bridges+1,BUDGET+1),np.inf)
    reverse=np.full_like(forward,-np.inf)
    forward[0]=0.
    reverse[-1]=deadline
    for i in range(N-1):
        p,q=path[i:i+2]
        u,v=path[N-i-2:N-i]
        for h in range(bridges+1):
            for e in range(BUDGET+1):
                for c in range(min(1,e)+1):
                    if lower[p,q]<=(600 if c else 100):
                        old=forward[i,h,e-c]
                        next_time=arrive(profiles[p,q,c],old)
                        if h:
                            next_time=min(next_time,forward[i,h-1,e-c]+MINIMUM)
                        forward[i+1,h,e]=min(forward[i+1,h,e],next_time)
                    if lower[u,v]<=(600 if c else 100):
                        old=reverse[N-i-1,h,e-c]
                        latest=leave(profiles[u,v,c],old)
                        if h:
                            latest=max(latest,reverse[N-i-1,h-1,e-c]-MINIMUM)
                        reverse[N-i-2,h,e]=max(reverse[N-i-2,h,e],latest)
    return forward,reverse


def nominations(paths,profiles,lower,deadlines,bridges):
    options={}
    evidence=[]
    for name,path in paths:
        for deadline in deadlines:
            forward,reverse=envelopes(path,profiles,lower,deadline,bridges)
            finishes=[float(x) if np.isfinite(x) else None for x in forward[-1,:,BUDGET]]
            evidence.append({'record':name,'deadline':deadline,'actual_bank_finish':finishes[0],
                             'optimistic_finishes':finishes})
            if forward[-1,0,BUDGET]<=deadline:
                continue
            for i,(a,b) in enumerate(zip(path,path[1:])):
                for c,cap in enumerate((100,600)):
                    if lower[a,b]>cap:
                        continue
                    for h in range(bridges+1):
                        for k in range(h+1):
                            for e in range(BUDGET-c+1):
                                lo=forward[i,k,e]
                                hi=reverse[i+1,h-k,BUDGET-c-e]
                                if not np.isfinite(lo) or not np.isfinite(hi) or hi-lo<=MINIMUM:
                                    continue
                                arrival=arrive(profiles[a,b,c],lo)
                                if arrival<=hi:
                                    continue
                                key=(a,b,cap,math.floor(lo*32),math.ceil(hi*32))
                                candidate={'pair':[a,b],'cap':cap,'begin':float(lo),'end':float(hi),
                                           'other_assumed_transfers':h,'record':name,'leg':i,
                                           'deadline':deadline,'next_bank_arrival':float(arrival) if np.isfinite(arrival) else None,
                                           'geometric_floor':float(lower[a,b])}
                                priority=(h,float(min(arrival-hi,30)),float(hi-lo),-deadline)
                                if key not in options or priority<options[key][0]:
                                    options[key]=(priority,candidate)
    # Give different directed pairs a first chance ahead of repeat intervals.
    ordered=[]
    by_pair={}
    for priority,job in sorted(options.values(),key=lambda row:row[0]):
        key=(*job['pair'],job['cap'],job['other_assumed_transfers'])
        count=by_pair.get(key,0)
        by_pair[key]=count+1
        ordered.append((priority[0],count,priority[1:],job))
    ordered.sort(key=lambda row:row[:3])
    return evidence,[row[-1] for row in ordered]


def start_worker():
    global evaluator
    evaluator=load_evaluator('medium')


def evaluate(job):
    a,b=job['pair']
    lo=job['begin']+SHIFT
    hi=job['end']-SHIFT
    cap=job['cap']-.004
    points=[]
    measured=math.inf
    calls=0

    def measure(d,arr):
        nonlocal measured,calls
        if arr-d<MINIMUM-1e-12:
            return 1e6
        calls+=1
        dv=evaluator.compute_transfer(a,b,float(d),float(arr-d))
        if not np.isfinite(dv):
            return 1e6
        measured=min(measured,dv)
        return float(dv)

    step=max(.010, (hi-lo)/175)
    for i,arrival in enumerate(np.linspace(lo+MINIMUM,hi,math.ceil((hi-lo)/step)+1)):
        scale=arrival-lo-MINIMUM
        departures=lo+np.linspace(0.,scale,max(2,math.ceil(scale/step)+1))
        row=sorted((measure(d,arrival),float(d),float(arrival)) for d in departures)
        points.extend(row[:2])
    good=[]
    seeds=sorted(points)[:20]+sorted(points,key=lambda row:row[2]+max(0.,row[0]-cap)*.035)[:15]
    for value,d,arrival in dict.fromkeys(seeds):
        if value>cap+70:
            continue
        if value<=cap:
            good.append((d,arrival,value))
        box=[(max(lo,d-.12),min(hi-MINIMUM,d+.12)),(max(lo+MINIMUM,arrival-.12),min(hi,arrival+.12))]
        relations=({'type':'ineq','fun':lambda z:z[1]-z[0]-MINIMUM},
                   {'type':'ineq','fun':lambda z:(cap-measure(z[0],z[1]))/100.})
        solution=minimize(lambda z:z[1],(d,arrival),method='SLSQP',bounds=box,constraints=relations,
                          options={'maxiter':30,'ftol':1e-9,'eps':5e-7})
        d,arrival=map(float,solution.x)
        if lo<=d<=arrival-MINIMUM and arrival<=hi:
            dv=measure(d,arrival)
            if dv<=cap:
                good.append((d,arrival,dv))
    events=[[a,b,d,arr-d,dv] for d,arr,dv in sorted(set(good))]
    return {**job,'lowest_delta_v':measured if np.isfinite(measured) else None,'official_lambert_calls':calls,'events':events}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atlas',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--record',type=Path,action='append',required=True)
    parser.add_argument('--deadline',type=float,action='append',required=True)
    parser.add_argument('--bridges',type=int,choices=(0,1),default=0)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    udp=load_evaluator('medium')
    _,_,_,lower=orbital_groups(udp)
    paths=[(str(filename),read_record('medium',filename)[1]['path']) for filename in args.record]
    edges={(a,b) for _,path in paths for a,b in zip(path,path[1:])}
    profiles=load_profiles(args.atlas/'profiles.bin',edges)
    constraints,jobs=nominations(paths,profiles,lower,args.deadline,args.bridges)
    (args.out/'nominations.json').write_text(json.dumps({'envelopes':constraints,'jobs':jobs},indent=2)+'\n')
    print('NOMINATIONS',len(jobs),'deadline cases',len(constraints),'physical evaluations',min(args.limit,len(jobs)),flush=True)
    if not args.limit:
        return
    found=[]
    calls=0
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=start_worker) as pool, \
         (args.out/'checks.jsonl').open('x') as log:
        for i,result in enumerate(pool.map(evaluate,jobs[:args.limit]),1):
            log.write(json.dumps(result)+'\n')
            log.flush()
            found.extend(result['events'])
            calls+=result['official_lambert_calls']
            if i%10==0 or result['events']:
                print('WINDOW',i,result['pair'],result['cap'],result['lowest_delta_v'],len(result['events']),flush=True)
    np.savez_compressed(args.out/'events.npz',events=np.asarray(found,dtype=float).reshape(-1,5))
    print('RESULT',{'evaluations':calls,'events':len(found),'seconds':time.monotonic()-start},flush=True)


if __name__=='__main__':
    main()
