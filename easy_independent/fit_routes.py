"""Retiming and strict replay for complete itineraries nominated by clock search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lift_windows import fast_cost
from main import audit, candidate_schedule, load_evaluator
from geometry import geometry


def fit(job):
    tag, path, rows, exceptional, radius = job
    udp = load_evaluator('easy')
    cost = fast_cost(udp)
    edges = list(zip(path,path[1:]))
    m = len(edges)
    cap = np.full(m,100.)
    cap[list(exceptional)] = 600.
    guard = cap-.00015
    dep,tof = rows[:,2:4].T
    centers = np.column_stack((dep,dep+tof)).flatten()
    bounds = Bounds(np.maximum(0,centers-radius),np.minimum(200,centers+radius))
    difference = np.diff(np.eye(2*m),axis=0)
    spacing = np.tile([udp.min_tof,2e-9],m)[:-1]
    clock = LinearConstraint(difference,spacing,np.inf)

    def delta(x):
        return np.array([cost(a,b,max(0,d),max(.001,r-d)) for (a,b),(d,r) in zip(edges,x.reshape(-1,2))])

    def margin(x):
        return (guard-delta(x))/100

    def slope(x):
        result = np.zeros((m,2*m))
        for i,((a,b),(d,r)) in enumerate(zip(edges,x.reshape(-1,2))):
            h = 3e-6
            x1,x2 = max(0,d-h),d+h
            lo = cost(a,b,x1,max(.001,r-x1))
            hi = cost(a,b,x2,max(.001,r-x2))
            result[i,2*i] = -(hi-lo)/(100*(x2-x1))
            lo = cost(a,b,max(0,d),max(.001,r-h-d))
            hi = cost(a,b,max(0,d),max(.001,r+h-d))
            result[i,2*i+1] = -(hi-lo)/(200*h)
        return result

    end = np.zeros(2*m)
    end[-1] = 1.
    # Elastic feasibility first, with a common mismatch for the weakest leg.
    # This can move a whole chain into a nearby timing basin before minimizing finish.
    extended = np.column_stack((difference,np.zeros(2*m-1)))
    elastic_clock = LinearConstraint(extended,spacing,np.inf)
    elastic_bounds = Bounds(np.r_[bounds.lb,-5.],np.r_[bounds.ub,40.])
    initial = np.r_[centers,max(0.,-min(margin(centers)))+.001]
    elastic = minimize(lambda x: x[-1]+.0001*x[-2],initial,
                       jac=lambda x:np.r_[.0001*end,1.],
                       constraints=[elastic_clock,{'type':'ineq','fun':lambda x:margin(x[:-1])+x[-1],
                               'jac':lambda x:np.column_stack((slope(x[:-1]),np.ones(m)))}],
                       bounds=elastic_bounds,method='SLSQP',options={'maxiter':155,'ftol':1e-9})
    start = elastic.x[:-1]
    result = minimize(lambda x: x[-1],start,jac=lambda x:end,
                      bounds=bounds,constraints=[clock,{'type':'ineq','fun':margin,'jac':slope}],
                      method='SLSQP',options={'maxiter':175,'ftol':2e-10})
    values = result.x.reshape(-1,2)
    candidate = candidate_schedule({'path':path,'dep':values[:,0].tolist(),
                                    'tof':(values[:,1]-values[:,0]).tolist()})
    replay = None
    if candidate:
        try:
            replay,_ = audit(udp,candidate)
        except ValueError:
            pass
    dv = delta(result.x)
    tight = [(a,b,round(float(v-limit),4)) for (a,b),v,limit in zip(edges,dv,cap) if v>limit+.001]
    return {'label':tag,'radius':radius,'finish':float(result.x[-1]),'elastic_deficit_m_s':float(elastic.x[-1]*100),
            'exception_indices':list(exceptional),'violations':tight,'strict_replay':replay,'solution':candidate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', type=Path, action='append', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--radius', type=float, action='append', default=[])
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--incumbent', type=float, default=108.84770103148668)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    floor,_ = geometry(load_evaluator('easy'))
    jobs = []
    for path in args.candidates:
        for number,candidate in enumerate(json.loads(path.read_text())):
            rows = np.array(candidate['legs'])
            route = candidate['solution']['path']
            eligible = [i for i,row in enumerate(rows) if row[-1]>100]
            forced = {i for i,(a,b) in enumerate(zip(route,route[1:])) if floor[a,b]>100}
            if len(forced)>5:
                print('GEOMETRY EXCLUSIONS',str(path),number,sorted(forced),flush=True)
                continue
            for extras in combinations(eligible,min(5,len(eligible))):
                if forced.issubset(extras):
                    for radius in args.radius or [.07,.18,.38]:
                        jobs.append((f'{path.parent.name}:{number}',route,rows,extras,radius))
    best = args.incumbent
    print('FIT JOBS',len(jobs),flush=True)
    with ProcessPoolExecutor(args.workers) as pool, (args.out/'fits.jsonl').open('x') as stream:
        for item in pool.map(fit,jobs):
            print(json.dumps(item),file=stream,flush=True)
            result = item['strict_replay']
            print('FIT',item['label'],item['radius'],item['finish'],item['elastic_deficit_m_s'],
                  item['violations'],'strict',bool(result and result['strict_valid']),flush=True)
            if result and result['strict_valid'] and result['fitness'][0]<best:
                best = result['fitness'][0]
                record = args.out/f'{best:.14f}.json'
                with record.open('x') as candidate:
                    json.dump(item['solution'],candidate,indent=2)
                print('IMPROVED',best,record,flush=True)
    print('BEST',best,flush=True)


if __name__ == '__main__':
    main()
