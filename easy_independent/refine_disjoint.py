"""Refine transfer cells in several regions nominated by a whole-route search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

from clock_search import bank_groups
from geometry import geometry
from lift_windows import fast_cost
from main import load_evaluator


def regions(candidate, limit):
    rows = np.asarray(candidate['legs'])
    d,t,v = rows[:,2:].T
    gap = d[1:]-d[:-1]-t[:-1]
    modes = candidate.get('modes')
    if modes:
        mandatory = {i for i,mode in enumerate(modes) if mode>=2}
    else:
        mandatory = set()
    for i in np.argsort(gap):
        if len(mandatory)>=limit:
            break
        if gap[i]<0 and all(abs(i-j)>2 for j in mandatory):
            mandatory.add(int(i))
    return sorted(mandatory)


def collect(data, input_files, floor, radius, width, count, margin):
    jobs = {}
    layouts = set()

    def add(a,b,cap,d,arrival,priority):
        key = (a,b,cap,round(d/.12),round(arrival/.12))
        old = jobs.get(key)
        if old is None or old[0]<priority:
            jobs[key] = (priority,a,b,cap,d,arrival,radius)

    for file in input_files:
        accepted = 0
        for candidate in json.loads(file.read_text()):
            rows = candidate['legs']
            route = candidate['solution']['path']
            chosen = regions(candidate,6)
            identifier = (tuple(route),tuple((i,round(rows[i][2],1),round(rows[i][3],1)) for i in chosen))
            if not chosen or identifier in layouts:
                continue
            layouts.add(identifier)
            accepted += 1
            print('LAYOUT',file,'positions',chosen,'clock',candidate.get('relaxed_clock',candidate.get('clock')),flush=True)
            for pivot in chosen:
                begin,end = max(0,pivot-width),min(len(rows),pivot+width+1)
                nodes = route[begin:end+1]
                for i in range(begin,end):
                    a,b,d,t,v = rows[i]
                    a,b = int(a),int(b)
                    cap = 100 if floor[a,b]<=100 else 600
                    if floor[a,b]<=100 and v>180:
                        cap = 600
                    add(a,b,cap,d,d+t,3 if i==pivot else 2)
                    if cap==100 and margin:
                        add(a,b,100+margin,d,d+t,3 if i==pivot else 2)
                    if cap==100 and v>100:
                        add(a,b,600,d,d+t,1)
                lo = rows[begin][2]-radius-.2
                hi = rows[end-1][2]+rows[end-1][3]+radius+.2
                for a in nodes:
                    for b in nodes:
                        if a==b or floor[a,b]>600:
                            continue
                        candidates = data.get((a,b))
                        if candidates is None:
                            continue
                        d,t,v = candidates.T
                        inside = (d>=lo)&(d+t<=hi)
                        for cap in (100,600):
                            if floor[a,b]>cap:
                                continue
                            keep = np.flatnonzero(inside&(v<=cap)&((v>100) if cap==600 else True))
                            if not len(keep):
                                continue
                            # Transition columns for other visitation orders within the same time region.
                            score = d[keep]+t[keep]-.55*d[keep]
                            early = keep[np.argmin(score)]
                            late = keep[np.argmax(d[keep])]
                            for k in {early,late}:
                                add(a,b,cap,float(d[k]),float(d[k]+t[k]),0)
            if accepted>=count:
                break
    return sorted(jobs.values(),key=lambda row:(-row[0],row[1],row[2],row[4],row[5]))


def initialize():
    global UDP,DV
    UDP = load_evaluator('easy')
    DV = fast_cost(UDP)


def refine(job):
    priority,a,b,cap,d0,a0,radius = job
    bound = ((max(0,d0-radius),d0+radius),(max(.001,a0-radius),min(200,a0+radius)))

    def speed(x):
        return DV(a,b,float(x[0]),max(.001,float(x[1]-x[0])))

    def length(x):
        return x[1]-x[0]-.001

    def constraint(x):
        return (cap-0.00005-speed(x))/100

    count = 13 if priority else 9
    points = [(speed((d,r)),d,r) for d in np.linspace(*bound[0],count)
              for r in np.linspace(*bound[1],count) if r-d>=.001]
    if not points:
        return []
    selected = []
    for _,d,r in sorted(points):
        if all(abs(d-x)+abs(r-y)>radius*.37 for x,y in selected):
            selected.append((d,r))
        if len(selected)>=5:
            break
    result = set()

    def insert(point):
        d,arrival = map(float,point)
        t = arrival-d
        if d<0 or t<.001 or arrival>200 or speed(point)>cap:
            return
        dv = float(UDP.compute_transfer(a,b,d,t))
        if dv<=cap:
            result.add((a,b,d,t,dv))

    feasible = False
    for d,arrival in selected:
        start = np.array([d,arrival])
        if speed(start)>cap:
            minimized = minimize(speed,start,method='SLSQP',bounds=bound,
                                 constraints=[{'type':'ineq','fun':length}],options={'maxiter':32,'ftol':1e-6})
            start = minimized.x
        if length(start)<0 or speed(start)>cap:
            continue
        feasible = True
        insert(start)
        for weights in ([0.,1.],[-1.,0.],[-.35,1.],[-1.,.35]):
            w = np.asarray(weights)
            fitted = minimize(lambda x:w@x,start,jac=lambda _:w,method='SLSQP',bounds=bound,
                             constraints=[{'type':'ineq','fun':constraint},{'type':'ineq','fun':length}],
                             options={'maxiter':35,'ftol':1e-9})
            insert(fitted.x)
    if feasible:
        for value,d,r in sorted(points,key=lambda row: row[2]-row[1])[:count*2]:
            if value<=cap:
                insert((d,r))
    return sorted(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates',type=Path,action='append',required=True)
    parser.add_argument('--bank',type=Path,action='append',required=True)
    parser.add_argument('--bank-dir',type=Path,action='append',default=[])
    parser.add_argument('--out',type=Path, required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--radius',type=float,default=.23)
    parser.add_argument('--width',type=int,default=2)
    parser.add_argument('--limit',type=int,default=1800)
    parser.add_argument('--per-input',type=int,default=4)
    parser.add_argument('--nominal-margin',type=float,default=0.)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    udp = load_evaluator('easy')
    floor,_ = geometry(udp)
    shards = [path for folder in args.bank_dir for path in sorted(folder.glob('events-*.npz'))]
    data = bank_groups(args.bank+shards,110.,udp.n_tomatoes)
    if not 0<=args.nominal_margin<500:
        parser.error('Nominal margin must be between 0 and 500 m/s')
    jobs = collect(data,args.candidates,floor,args.radius,args.width,args.per_input,args.nominal_margin)
    del data
    print('REFINE JOBS',len(jobs),'selected',min(args.limit,len(jobs)),'pairs',len({(row[1],row[2]) for row in jobs[:args.limit]}),flush=True)
    total = 0
    chunk = []
    jobs = jobs[:args.limit]
    with ProcessPoolExecutor(args.workers,initializer=initialize) as pool:
        for index,rows in enumerate(pool.map(refine,jobs),1):
            total += len(rows)
            chunk.extend(rows)
            if index%64==0 or index==len(jobs):
                np.savez_compressed(args.out/f'events-{index:04d}.npz',events=np.asarray(chunk).reshape(-1,5))
                chunk.clear()
                print('REFINE',index,'/',len(jobs),'replayed rows',total,flush=True)


if __name__=='__main__':
    main()
