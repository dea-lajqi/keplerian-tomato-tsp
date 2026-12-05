#!/usr/bin/env python3
"""Repair small numerical deviations without changing the Easy visit order."""
import argparse
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize
from main import ROOT, audit, load_evaluator, read_record


def repair(udp, sol, limit_seconds, dv_margin):
    p=sol['path']; n=len(p)-1
    base=np.column_stack([sol['dep'],sol['tof']]).ravel()
    old, dvs=audit(udp,sol)
    caps=np.where(np.array(dvs)>udp.dv_threshold,udp.dv_threshold_exception,udp.dv_threshold)-dv_margin
    # Optimize small offsets in seconds, not absolute mission epochs in days.
    def decode(x):
        v=base+x/86400.
        return {'path':list(p),'dep':v[::2].tolist(),'tof':v[1::2].tolist()}
    def measure(x):
        v=base+x/86400.
        return np.array([udp.compute_transfer(a,b,float(d),float(t)) for a,b,d,t in zip(p,p[1:],v[::2],v[1::2])])
    def dv_constraint(x):
        return caps-measure(x)
    def jac(x):
        v=base+x/86400.; J=np.zeros((n,2*n)); h=.05/86400.
        for i,(a,b) in enumerate(zip(p,p[1:])):
            d,t=map(float,v[2*i:2*i+2])
            J[i,2*i]=-(udp.compute_transfer(a,b,d+h,t)-udp.compute_transfer(a,b,d-h,t))/.1
            J[i,2*i+1]=-(udp.compute_transfer(a,b,d,t+h)-udp.compute_transfer(a,b,d,t-h))/.1
        return J
    A=np.zeros((n-1,2*n))
    for i in range(n-1): A[i,2*i:2*i+3]=[-1,-1,1]
    lower=np.maximum(-limit_seconds,(np.tile([0.,udp.min_tof],n)-base)*86400.)
    upper=np.minimum(limit_seconds,(udp.max_time-base)*86400.)
    # Positive wait margin absorbs floating-point and decimal serialization errors.
    r=minimize(lambda x: .5*float(x@x),np.zeros(2*n),jac=lambda x:x,
               method='SLSQP',bounds=Bounds(lower,upper),
               constraints=[LinearConstraint(A,1e-4-(A@base)*86400.,np.inf),
                            {'type':'ineq','fun':dv_constraint,'jac':jac}],
               options={'maxiter':120,'ftol':1e-11})
    candidate=decode(r.x)
    result,measured=audit(load_evaluator('easy'),candidate)
    print('ATTEMPT',limit_seconds,dv_margin,r.message,'strict',result['strict_valid'], 'score',result['fitness'][0],flush=True)
    return candidate,result,measured


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solution',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'results/esa/easy')
    args=parser.parse_args()
    file,sol,digest=read_record('easy',args.solution)
    udp=load_evaluator('easy')
    old,_=audit(udp,sol)
    if not old['esa_valid']: raise SystemExit('Original seed fails ESA evaluation')
    if old['strict_valid']: print('Seed already strict-valid');return 0
    for limit,margin in [(2.,1e-4),(10.,1e-4),(60.,1e-5)]:
        try: candidate,result,dvs=repair(udp,sol,limit,margin)
        except (ValueError,RuntimeError) as e:
            print('ATTEMPT FAILED',str(e));continue
        if not result['strict_valid']: continue
        p=candidate['path']; score=result['fitness'][0]
        payload={'solution':candidate,'path':p,'transfers':[[a,b,d,t,dv] for a,b,d,t,dv in zip(p,p[1:],candidate['dep'],candidate['tof'],dvs)],'arrival_day':score,'exceptions':result['exceptions'],'validation':result,'provenance':{'method':'strict_numerical_repair','source_sha256':digest,'source':str(file)}}
        args.out.mkdir(parents=True,exist_ok=True)
        target=args.out/f'easy_strict_{score:.12f}_{uuid4().hex[:12]}.json'
        tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');tmp.replace(target)
        print('REPAIRED',target,flush=True);print(json.dumps(result,indent=2));return 0
    print('NO STRICT REPAIR FOUND; original untouched');return 1

if __name__=='__main__': raise SystemExit(main())
