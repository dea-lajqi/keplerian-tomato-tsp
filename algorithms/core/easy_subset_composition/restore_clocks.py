"""Restore complete measured drafts with a simultaneous minimax clock solve."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

from window_calendar import ROOT, N, DIAGNOSTIC,load_evaluator,read_record
from lift_windows import fast_cost
from main import audit,candidate_schedule

REFERENCE=108.84770089476409


def init_worker():
    global UDP,DV
    UDP=load_evaluator('easy')
    DV=fast_cost(UDP)


def read_drafts(paths,include_diagnostic):
    udp=load_evaluator('easy')
    area=udp.tomato_orbital_parameters[:,0]<8e6
    results=[]
    if include_diagnostic:
        _,old,_=read_record('easy',DIAGNOSTIC)
        v=[udp.compute_transfer(a,b,d,t) for a,b,d,t in zip(old['path'],old['path'][1:],old['dep'],old['tof'])]
        rows=list(zip(old['path'],old['path'][1:],old['dep'],old['tof'],v))
        for index,(a,b,_,_,cost) in enumerate(rows):
            if cost>100 and area[a]==area[b]:
                results.append(('six-exception witness',old['path'],rows,index))
    seen=set()
    for filename in paths:
        drafts=json.loads(filename.read_text())
        queued={}
        for d in sorted(drafts,key=lambda row:row['clock_deficit_days']):
            legs=np.asarray(d['legs'])
            key=(tuple(d['path']),tuple(np.flatnonzero(legs[:,4]>100)))
            if queued.get(key,0)>=3:
                continue
            pattern=(key,tuple(np.rint(legs[:,2]*32).astype(int)))
            if pattern not in seen:
                seen.add(pattern)
                queued[key]=queued.get(key,0)+1
                results.append((filename.parent.name,d['path'],d['legs'],None))
    return results


def feasible_continuation(x,lo,hi,cap,chrono,earliest,target,evaluate,slope,consider,iterations):
    """Keep accepted transfer iterates on their physical cap sublevels."""
    n=len(cap)
    dimensions=2*n
    # Time feasibility uses chronology and the requested finish. Flight times
    # stay admissible at every trial, including while chronology is restored.
    bounds_hi=hi.copy()
    bounds_hi[-2]=max(hi[-2],x[-2])
    deadline=np.zeros(dimensions+1)
    deadline[-2]=-1.
    soft=np.vstack((chrono[n:],deadline))
    rhs=np.r_[earliest[n:],-target]
    other=np.zeros((n,n))
    trust=.045
    used=0

    def project(value,gradient):
        z=value.copy()
        for _ in range(5):
            dv=evaluate(z)
            excess=dv-cap
            if max(excess)<=2e-7:
                return z,dv
            for i in np.flatnonzero(excess>2e-7):
                g=gradient[i,2*i:2*i+2]
                sz=float(g@g)
                if sz<1e-6:
                    return None,None
                z[2*i:2*i+2]-=g*(excess[i]+1e-6)*1.1/sz
            if np.any(z<lo) or np.any(z>bounds_hi) or min(chrono[:n]@z-earliest[:n])<-1e-11:
                return None,None
        return None,None

    v=evaluate(x)
    if max(v-cap)>2e-7:
        restored,vr=project(x,slope(x))
        if restored is None:
            return x,used,'Initial point outside reachable physical sublevels'
        x,v=restored,vr
    for step in range(iterations):
        used=step+1
        gap=np.maximum(0.,rhs-soft@x)
        score=float(gap.sum())
        consider(x)
        if score<5e-10:
            return x,used,'Chronology restored inside measured cap sublevels'
        g=slope(x)
        scale=np.clip(abs(g).sum(axis=1),80,20000.)
        matrix=np.vstack((np.hstack((g[:,:dimensions]/scale[:,None],other)),
                          np.hstack((-chrono[:n,:dimensions],other)),
                          np.hstack((-soft[:,:dimensions],-np.eye(n)))))
        right=np.r_[(cap-v)/scale,chrono[:n]@x-earliest[:n],soft@x-rhs]
        movement=np.r_[np.zeros(dimensions),np.ones(n)]
        limits=list(zip(np.maximum(lo[:-1]-x[:-1],-trust),np.minimum(bounds_hi[:-1]-x[:-1],trust)))
        solved=linprog(movement,A_ub=matrix,b_ub=right,bounds=limits+[(0,None)]*n,method='highs')
        if not solved.success or solved.fun>=score-1e-10:
            break
        accepted=False
        for shrinking in (1.,.5,.25,.125,.0625,.03125):
            test=x+shrinking*np.r_[solved.x[:dimensions],0.]
            test,dv=project(test,g)
            if test is None:
                continue
            proposal=float(np.maximum(0.,rhs-soft@test).sum())
            if proposal<score-1e-10:
                x,v=test,dv
                accepted=True
                break
        if accepted:
            trust=min(.10,trust*1.2)
        else:
            trust*=.4
            if trust<2e-7:
                break
    return x,used,'No improving feasible direction in sampled branch basin'


def solve(job):
    tag,route,rows,relabel,target,radius,iterations,method=job
    launch=time.monotonic()
    cells=np.asarray(rows)
    n=len(cells)
    vertices=list(zip(route,route[1:]))
    xy=np.column_stack((cells[:,2],cells[:,2]+cells[:,3])).ravel()
    cap=np.where(cells[:,4]>100,600.,100.)
    if relabel is not None:
        cap[relabel]=100.
    if (cap>100).sum()>5:
        raise ValueError('Draft exceeds the legal resource budget')
    cap-=.00008
    min_flight=.001000001
    wait=1e-9
    k=2*n+1
    az=np.eye(k)
    chrono=np.vstack((az[1:2*n:2]-az[:2*n:2],az[2:2*n:2]-az[1:2*n-1:2]))
    earliest=np.r_[np.full(n,min_flight),np.full(n-1,wait)]
    lo=np.r_[np.maximum(0.,xy-radius),0.]
    hi=np.r_[xy+radius,50.]
    hi[-2]=min(hi[-2],target)
    if hi[-2]<lo[-2]:
        return {'tag':tag,'target':target,'skipped':'deadline outside trust domain','calls':0,'events':[]}

    calls=0
    saved={}
    def evaluate(x,record=False):
        nonlocal calls
        t=x[:2*n].reshape(n,2)
        v=[]
        for i,((a,b),(departure,arrival)) in enumerate(zip(vertices,t)):
            flight=arrival-departure
            calls+=1
            impulse=DV(a,b,max(float(departure),0.),max(float(flight),.001))
            v.append(min(impulse,1e6))
            if record and departure>=0 and flight>=.001 and 0<=impulse<=599.99997:
                # Preserve the best actually measured time within one 128th-day
                # release bin, separately by physical cost class.
                key=(i,round(float(departure)*128),int(impulse>100))
                row=[a,b,float(departure),float(flight),float(impulse)]
                if key not in saved or sum(row[2:4])<sum(saved[key][2:4]):
                    saved[key]=row
        return np.asarray(v)

    def slope(x):
        nonlocal calls
        grad=np.zeros((n,k))
        for i,(a,b) in enumerate(vertices):
            d,arr=x[2*i:2*i+2]
            eps=max(1e-8,min(8e-6,(arr-d-.001)/4))
            lo_d=max(0.,d-eps)
            first=(DV(a,b,d+eps,max(.001,arr-d-eps)),DV(a,b,lo_d,max(.001,arr-lo_d)))
            second=(DV(a,b,d,arr-d+eps),DV(a,b,d,max(.001,arr-d-eps)))
            calls+=4
            if np.isfinite(first).all():
                grad[i,2*i]=(first[0]-first[1])/(d+eps-lo_d)
            if np.isfinite(second).all():
                grad[i,2*i+1]=(second[0]-second[1])/(2*eps)
        return grad

    x0=np.clip(np.r_[xy,0.],lo,hi)
    scales=np.clip(np.abs(slope(x0)).sum(axis=1),80,18000)
    initial=evaluate(x0,True)
    x0[-1]=min(50.,max(0.,max((initial-cap)/scales)))
    last=[None,None]

    def residual(x):
        if last[0] is None or not np.array_equal(last[0],x):
            last[:]=[x.copy(),evaluate(x)]
        return x[-1]-(last[1]-cap)/scales

    def jacobian(x):
        jac=-slope(x)/scales[:,None]
        jac[:,-1]=1.
        return jac

    objective=np.zeros(k)
    objective[-2:]=[.0075,1.]
    score=None
    solution=None
    official=None
    def consider(x):
        nonlocal score,solution,official
        y=x[:2*n].reshape(n,2)
        value=evaluate(x,True)
        if min(chrono@x-earliest)<-1e-10 or max(value-cap)>4e-6:
            return
        candidate=candidate_schedule({'path':route,'dep':y[:,0].tolist(),'tof':np.diff(y,axis=1).ravel().tolist()})
        if candidate is None:
            return
        proof,_=audit(UDP,candidate)
        if proof['strict_valid'] and (score is None or proof['fitness'][0]<score):
            score,solution,official=proof['fitness'][0],candidate,proof

    if method=='feasible':
        state=np.r_[xy,0.]
        x,steps,message=feasible_continuation(state,lo,hi,cap,chrono,earliest,target,evaluate,slope,consider,iterations)
    else:
        result=minimize(lambda x:float(objective@x),x0,jac=lambda _:objective,method='SLSQP',bounds=Bounds(lo,hi),
                        constraints=[LinearConstraint(chrono,earliest,np.inf),{'type':'ineq','fun':residual,'jac':jacobian}],
                        options={'maxiter':iterations,'ftol':1e-10},callback=consider)
        x,steps,message=result.x,int(result.nit),str(result.message)
    consider(x)
    endpoint=evaluate(x)
    return {'tag':tag,'target':target,'radius':radius,'relabel':relabel,'iterations':steps,
            'message':message,'calls':calls,'seconds':time.monotonic()-launch,'strict_score':score,
            'max_cap_excess':float(max(endpoint-cap)),'worst_clock_deficit':float(max(earliest-chrono@x)) if method!='feasible'
            else float(max(max(earliest-chrono@x),x[-2]-target)),
            'solution':solution,'strict':official,'events':list(saved.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--drafts',type=Path,action='append',default=[])
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--radius',type=float,action='append',default=[])
    p.add_argument('--iterations',type=int,default=110)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--limit',type=int,default=30)
    p.add_argument('--method',choices=('minimax','feasible'),default='minimax')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    drafts=read_drafts(args.drafts,args.diagnostic)
    jobs=[(*draft,args.deadline,r,args.iterations,args.method) for draft in drafts[:args.limit] for r in args.radius or [.35,.95]]
    best=REFERENCE
    columns=[]
    print('RESTORATION JOBS',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as pool,(args.out/'runs.jsonl').open('x') as log:
        for i,result in enumerate(pool.map(solve,jobs)):
            columns.extend(result.pop('events'))
            log.write(json.dumps(result)+'\n')
            log.flush()
            score=result.get('strict_score')
            print('RESTORE',i,'score',score,'cap excess',result.get('max_cap_excess'),'clock gap',result.get('worst_clock_deficit'),flush=True)
            if score is not None and score<REFERENCE:
                data=(json.dumps(result['solution'],indent=2)+'\n').encode()
                name=args.out/f'{score:.13f}-{hashlib.sha256(data).hexdigest()[:10]}.json'
                if not name.exists():
                    name.write_bytes(data)
                    proof=subprocess.run([sys.executable,'-B',ROOT/'main.py','--instance','easy','--mode','validate',
                                          '--require-strict','--solution',name],capture_output=True,text=True,check=True)
                    name.with_suffix('.validation.json').write_text(proof.stdout)
                best=min(score,best)
                if best<101.653:
                    pool.shutdown(wait=False,cancel_futures=True)
                    break
    np.savez_compressed(args.out/'events-restored.npz',events=np.asarray(columns,dtype=float).reshape(-1,5))
    print('BEST',best,'columns',len(columns),flush=True)


if __name__=='__main__':
    main()
