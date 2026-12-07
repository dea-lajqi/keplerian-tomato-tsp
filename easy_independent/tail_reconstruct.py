"""Direct continuous reconstruction of the last Easy targets from a timed prefix."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from clock_search import release
from geometry import geometry
from join_cut import best_clock, start_worker
from main import audit, candidate_schedule, load_evaluator, read_record


def search(job):
    record, count, deadline = job
    start_worker()
    udp = load_evaluator('easy')
    floor,_ = geometry(udp)
    _,sol,_ = read_record('easy',record)
    checks,dvs = audit(udp,sol)
    if not checks['strict_valid']:
        raise ValueError(f'Invalid prefix source {record}')
    used = sum(v>100 for v in dvs[:count-1])
    prefix = sol['path'][:count]
    remaining = sol['path'][count:]
    departure = sol['dep'][:count-1]
    flight = sol['tof'][:count-1]
    initial = release(departure[-1],flight[-1])+1e-9
    full = (1<<len(remaining))-1
    states = {(0,prefix[-1],used):(initial,[])}
    visited = []
    for _ in remaining:
        next_layer = {}
        for (mask,a,e),(ready,legs) in states.items():
            for i,b in enumerate(remaining):
                if mask&(1<<i):
                    continue
                next_mask = mask|(1<<i)
                latest = deadline-udp.min_tof*(full^next_mask).bit_count()
                for extra in range(min(1,5-e)+1):
                    cap = (100,600)[extra]
                    if floor[a,b]>cap:
                        continue
                    key = (next_mask,b,e+extra)
                    previous = next_layer.get(key)
                    limit = min(latest,previous[0]) if previous else latest
                    fitted = best_clock(a,b,cap,ready,limit,False)
                    if fitted:
                        d,t = fitted
                        eta = release(d,t)+1e-9
                        if eta<limit:
                            next_layer[key] = (eta,legs+[(a,b,d,t)])
        states = next_layer
        visited.append(len(states))
        if not states:
            return str(record),count,visited,None,None
    eta,legs = min(states.values())
    result = candidate_schedule({'path':prefix+[r[1] for r in legs],
                                 'dep':departure+[r[2] for r in legs],
                                 'tof':flight+[r[3] for r in legs]})
    if result:
        verified,_ = audit(udp,result)
        return str(record),count,visited,verified,result
    return str(record),count,visited,None,None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',type=Path,action='append',required=True)
    parser.add_argument('--prefix',type=int,action='append',default=[])
    parser.add_argument('--deadline',type=float,default=108.84770103148668)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    jobs = [(record,count,args.deadline) for record in args.record for count in args.prefix or [41,43,45,46]]
    best = args.deadline
    with ProcessPoolExecutor(args.workers) as pool:
        for record,prefix,visited,validation,result in pool.map(search,jobs):
            print('TAIL',record,'prefix',prefix,'states',visited,validation,flush=True)
            if validation and validation['strict_valid'] and validation['fitness'][0]<best:
                best = validation['fitness'][0]
                path = args.out/f'{best:.14f}.json'
                with path.open('x') as stream:
                    json.dump(result,stream,indent=2)
                print('IMPROVED',best,path,flush=True)
    print('BEST',best,flush=True)


if __name__ == '__main__':
    main()
