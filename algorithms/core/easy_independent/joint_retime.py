"""Joint continuous reconstruction for complete routes from separated corrections."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, identity, vstack

from lift_windows import fast_cost
from main import ROOT, audit, candidate_schedule, load_evaluator


def init():
    global UDP, DV
    UDP = load_evaluator('easy')
    DV = fast_cost(UDP)


def schedule(route, x):
    d,a = x.reshape(-1,2).T
    return candidate_schedule({'path':route,'dep':d.tolist(),'tof':(a-d).tolist()})


def solve(job):
    tag, route, legs, extras, radius, iterations, proximal = job
    n = len(legs)
    u = np.array(legs)
    x0 = np.column_stack((u[:,2],u[:,2]+u[:,3])).ravel()
    count = 2*n
    legs = list(zip(route,route[1:]))
    cap = np.full(n,100.)
    cap[list(extras)] = 600
    cap -= .00003
    low = np.maximum(0,x0-radius)
    high = np.minimum(200,x0+radius)
    order = np.eye(count)[1:-1:2]-np.eye(count)[2::2]
    flight = np.eye(count)[::2]-np.eye(count)[1::2]
    start = 1e-9
    min_tof = UDP.min_tof+1e-10
    elasticity = n+n-1
    absolute = vstack((identity(count),-identity(count)),format='csr')

    def costs(x):
        return np.array([DV(i,j,float(d),max(.001,float(a-d))) for (i,j),(d,a) in zip(legs,x.reshape(-1,2))])

    def jacobian(x):
        output = np.empty((n,2))
        for k,((i,j),(d,a)) in enumerate(zip(legs,x.reshape(-1,2))):
            step = min(1e-5,max(2e-8,(a-d-.001)/3))
            dm,dp = max(0,d-step),d+step
            output[k,0] = (DV(i,j,dp,max(.001,a-dp))-DV(i,j,dm,max(.001,a-dm)))/(dp-dm)
            output[k,1] = (DV(i,j,d,a+step-d)-DV(i,j,d,max(.001,a-step-d)))/(2*step)
        return output

    def residual(x,v):
        return np.r_[(v-cap)/scales,order@x+start]

    def merit(x,v):
        return x[-1]+weight*np.maximum(0,residual(x,v)).sum()

    def consider(x,v):
        if np.any(v>cap+.00002) or max(order@x)>0 or max(flight@x)>-UDP.min_tof:
            return None,None
        candidate = schedule(route,x)
        if candidate is None:
            return None,None
        result,_ = audit(UDP,candidate)
        return candidate,result if result['strict_valid'] else None

    x = x0.copy()
    v = costs(x)
    slopes = jacobian(x)
    if not np.isfinite(v).all() or not np.isfinite(slopes).all():
        return {'tag':tag,'radius':radius,'invalid_start':True,'finish':None}
    scales = np.clip(np.abs(slopes).sum(axis=1),100,6000)
    weight = 120.
    trust = min(.055,radius)
    best=None
    best_result=None
    path = []
    transfers = set()

    def remember(x,v):
        for (a,b),(d,r),dv in zip(legs,x.reshape(-1,2),v):
            if d>=0 and r-d>=UDP.min_tof and dv<=600:
                transfers.add((a,b,float(d),float(r-d)))

    remember(x,v)
    for iteration in range(iterations):
        candidate,result = consider(x,v)
        if result and (best_result is None or result['fitness'][0]<best_result['fitness'][0]):
            best,best_result = candidate,result
        difference = csr_matrix((slopes.ravel()/np.repeat(scales,2),
                                (np.repeat(np.arange(n),2),np.arange(count))),shape=(n,count))
        soft = hstack((vstack((difference,csr_matrix(order))),-identity(elasticity)))
        hard = hstack((csr_matrix(flight),csr_matrix((n,elasticity))))
        matrix = vstack((soft,hard),format='csr')
        objective = np.r_[np.zeros(count-1),1.,np.full(elasticity,weight)]
        lower = np.maximum(-trust,low-x)
        upper = np.minimum(trust,high-x)
        gaps = residual(x,v)
        limits = list(zip(lower,upper))+[(0,None)]*elasticity
        rhs = np.r_[-gaps,-min_tof-flight@x]
        if proximal:
            movement = hstack((absolute,csr_matrix((2*count,elasticity)),vstack((-identity(count),-identity(count)))))
            matrix = vstack((hstack((matrix,csr_matrix((matrix.shape[0],count)))),movement),format='csr')
            objective = np.r_[objective,np.full(count,proximal)]
            rhs = np.r_[rhs,np.zeros(2*count)]
            limits += [(0,None)]*count
        linear = linprog(objective,A_ub=matrix,b_ub=rhs,bounds=limits,method='highs')
        if not linear.success:
            break
        dx = linear.x[:count]
        before = merit(x,v)
        step = 0.
        for fraction in (1.,.5,.25,.125,.0625):
            trial = np.clip(x+fraction*dx,low,high)
            values = costs(trial)
            if merit(trial,values)<before-1e-10:
                step = fraction
                x,v = trial,values
                break
        if step:
            slopes = jacobian(x)
            if not np.isfinite(slopes).all():
                break
            if iteration%4==0:
                remember(x,v)
            trust = min(.12,trust*(1.25 if step==1. else .75))
        else:
            trust *= .28
        if iteration%10==0:
            path.append([iteration,float(x[-1]),float(np.maximum(0,v-cap).max()),float(np.maximum(0,order@x).max()),trust])
        if trust<2e-9:
            break
    candidate,result = consider(x,v)
    if result and (best_result is None or result['fitness'][0]<best_result['fitness'][0]):
        best,best_result=candidate,result
    residuals = [[int(a),int(b),float(np.round(vj-lim,6))] for (a,b),vj,lim in zip(legs,v,cap) if vj>lim+.00002]
    overlaps = [[i,float(g)] for i,g in enumerate(order@x) if g>0]
    remember(x,v)
    return {'tag':tag,'radius':radius,'extras':extras,'finish':float(x[-1]),'violations':residuals,
            'overlaps':overlaps,'history':path,'replay':best_result,'solution':best,
            'final_centers':x.reshape(-1,2).tolist(),'event_proposals': sorted(transfers)}


def strict_write(out, score, sol):
    result = out/f'{score:.14f}.json'
    with result.open('x') as record:
        json.dump(sol,record,indent=2)
        record.write('\n')
    check = subprocess.run([sys.executable,'-B',str(ROOT/'main.py'),'--instance','easy','--mode','validate',
                           '--require-strict','--solution',str(result)],capture_output=True,text=True,check=True)
    result.with_suffix('.validation.json').write_text(check.stdout)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates',type=Path,action='append',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=7)
    parser.add_argument('--limit',type=int,default=12)
    parser.add_argument('--iterations',type=int,default=150)
    parser.add_argument('--radius',type=float,action='append',default=[])
    parser.add_argument('--proximal',type=float,default=.08)
    parser.add_argument('--export-events',action='store_true')
    parser.add_argument('--incumbent',type=float,default=108.84770103148668)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    init()
    jobs = []
    signatures = set()
    for file in args.candidates:
        kept = 0
        for index,item in enumerate(json.loads(file.read_text())):
            route = item['solution']['path']
            legs = item['legs']
            modes = item.get('modes')
            extras = tuple(i for i,row in enumerate(legs) if (modes[i]&1 if modes else row[4]>100))
            signature = (tuple(route),extras,tuple(round(row[2],1) for row in legs),tuple(round(row[3],1) for row in legs))
            if signature in signatures or len(extras)>5:
                continue
            signatures.add(signature)
            for radius in args.radius or [.18,.38]:
                jobs.append((f'{file.parent.parent.name}/{file.parent.name}:{index}',route,legs,extras,radius,args.iterations,args.proximal))
            kept += 1
            if kept == args.limit:
                break
    print('RETIME JOBS',len(jobs),flush=True)
    best = args.incumbent
    known = set()
    measured = []
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init) as pool, (args.out/'retiming.jsonl').open('x') as stream:
        for result in pool.map(solve,jobs):
            proposals = result.pop('event_proposals',[])
            if args.export_events:
                for a,b,d,t in proposals:
                    identity = (a,b,d,t)
                    if identity in known:
                        continue
                    known.add(identity)
                    dv = float(UDP.compute_transfer(a,b,d,t))
                    if dv<=600:
                        measured.append((a,b,d,t,dv))
            print(json.dumps(result),file=stream,flush=True)
            replay = result.get('replay')
            print('RETIME',result['tag'],result['radius'],result['finish'],
                  'violations',len(result.get('violations',[])),'waits',len(result.get('overlaps',[])),
                  'strict',replay['fitness'][0] if replay else None,flush=True)
            if replay and replay['fitness'][0]<best:
                best = replay['fitness'][0]
                file = strict_write(args.out,best,result['solution'])
                print('IMPROVEMENT',best,file,flush=True)
    if args.export_events:
        np.savez_compressed(args.out/'events-joint.npz',events=np.asarray(measured).reshape(-1,5))
        print('REPLAYED EVENT ROWS',len(measured),flush=True)
    print('BEST',best,flush=True)


if __name__ == '__main__':
    main()
