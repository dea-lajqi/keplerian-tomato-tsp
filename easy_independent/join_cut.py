"""Join disjoint timed Hamiltonian labels through one or two continuous transfers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import minimize

from clock_search import CPP, bank_groups, frontiers, write_sparse
from geometry import geometry
from lift_windows import fast_cost
from main import audit, candidate_schedule, load_evaluator


LABEL = np.dtype({'names':['mask','parent','epoch','node','extra'],
                  'formats':['<u8','<u4','<u4','u1','u1'], 'offsets':[0,8,12,16,17], 'itemsize':24})


def run_side(exe, directory, groups, floor, deadline, reverse, max_states, seconds):
    n = len(floor)
    clock, sparse, profiles = frontiers(groups,100,0,deadline,set(),reverse)
    directory.mkdir()
    slots, epochs, graph, labels = (directory/name for name in ('slots.bin','epochs.bin','geometry.bin','labels.bin'))
    write_sparse(sparse,slots,n)
    clock.astype('<f8').tofile(epochs)
    masks = [sum(1<<int(b) for b in np.flatnonzero(row<=cap)) for cap in (100,600) for row in floor]
    np.asarray(masks,dtype='<u8').tofile(graph)
    with (directory/'layers.log').open('w') as log:
        subprocess.run([exe,slots,epochs,str(n),str(len(clock)),'5',str(seconds),str(max_states),
                               labels,str(n-1),'0',graph,'sparse'],stdout=log,stderr=log,text=True,check=True)
    slots.unlink()
    raw = np.memmap(labels,dtype=LABEL,mode='r')
    depths = np.bitwise_count(raw['mask'])
    starts = np.searchsorted(depths, np.arange(n+1), side='left')
    print('SIDE',directory.name,'labels',len(raw),(directory/'layers.log').read_text().splitlines()[-1],flush=True)
    return raw, starts, clock, profiles


def rectangles(forward, reverse, floor, deadline, min_tof, bridges):
    f,_,fc,_ = forward
    r,_,rc,_ = reverse
    n = len(floor)
    all_nodes = np.uint64((1<<n)-1)
    left = np.argsort(f['mask'],kind='stable')
    right = np.argsort(r['mask'],kind='stable')
    fk,fs = np.unique(f['mask'][left],return_index=True)
    rk,rs = np.unique(r['mask'][right],return_index=True)
    fs,rs = np.r_[fs,len(left)],np.r_[rs,len(right)]
    possible = {}
    count = mask_matches = 0
    for middle in ([None] if bridges == 1 else range(n)):
        bit = np.uint64(0 if middle is None else 1<<middle)
        left_ids = np.flatnonzero((fk&bit)==0)
        _,lids,rids = np.intersect1d(all_nodes^bit^fk[left_ids],rk,assume_unique=True,return_indices=True)
        mask_matches += len(lids)
        for i,j in zip(left_ids[lids],rids):
            for fid in left[fs[i]:fs[i+1]]:
                p = f[fid]
                a, ready = int(p['node']), fc[p['epoch']]
                for rid in right[rs[j]:rs[j+1]]:
                    q = r[rid]
                    b, latest = int(q['node']), deadline-rc[q['epoch']]
                    budget = 5-int(p['extra'])-int(q['extra'])
                    if ready+bridges*min_tof > latest or budget<0:
                        continue
                    if middle is None:
                        cap = 600 if budget else 100
                        keys = [(a,b,cap)] if floor[a,b] <= cap else []
                    else:
                        allocations = [[(100,100)],[(100,600),(600,100)],[(600,600)]][min(budget,2)]
                        keys = [(a,middle,b,c1,c2) for c1,c2 in allocations if floor[a,middle]<=c1 and floor[middle,b]<=c2]
                    for key in keys:
                        possible.setdefault(key,[]).append((float(ready),float(latest),int(fid),int(rid)))
                        count += 1
    kept = []
    for key, choices in possible.items():
        latest_seen = -1.
        for ready,latest,fid,rid in sorted(choices,key=lambda row:(row[0],-row[1])):
            if latest>latest_seen:
                kept.append((*key,ready,latest,fid,rid))
                latest_seen = latest
    print('JOIN',mask_matches,'mask_matches',count,'eligible_windows',len(kept),'noncontained_windows',flush=True)
    return kept


def start_worker():
    global DV
    DV = fast_cost(load_evaluator('easy'))


def try_rectangle(job):
    a,b,cap,lo,hi,fid,rid = job
    lo += 1e-9
    hi -= 1e-9
    width = hi-lo
    if width <= .001:
        return job,None,None

    def transfer(x):
        d = lo+x[0]*(width-.001)
        t = .001+x[1]*(hi-d-.001)
        return d,t

    def dv(x):
        return DV(a,b,*transfer(x))

    # Deterministic cover in absolute clocks. Keep multiple minima so the
    # search can cross between disconnected Lambert branches inside the box.
    size = max(8,min(128,int(np.ceil(width*64))))
    phases = np.linspace(0,1,size)
    points = [(dv((x,y)),x,y) for x in phases for y in phases]
    best = min(points)
    starts = []
    for value,x,y in sorted(points):
        if all(abs(x-u)+abs(y-v)>.08 for u,v in starts):
            starts.append((x,y))
        if len(starts) >= 12:
            break
    for x,y in starts:
        opt = minimize(dv,[x,y],bounds=((0.,1.),(0.,1.)),method='Nelder-Mead',
                       options={'maxiter':100,'xatol':1e-9,'fatol':1e-6})
        best = min(best,(float(opt.fun),*opt.x.tolist()))
    found = None if best[0]>cap else [(a,b,*transfer(best[1:]))]
    return job,found,{'best_dv':best[0],'closest_event':transfer(best[1:])}


def best_clock(a,b,cap,lo,hi,reverse):
    """Continuous earliest arrival or latest departure within a triangle."""
    width = hi-lo
    if width<=.001:
        return None

    def transfer(x):
        d = lo+x[0]*(width-.001)
        t = .001+x[1]*(hi-d-.001)
        return d,t

    def dv(x):
        return DV(a,b,*transfer(x))

    def clock(x):
        d,t = transfer(x)
        return -d if reverse else d+t

    size = max(10,min(120,int(np.ceil(width*52))))
    phases = np.linspace(0,1,size)
    grid = [(dv((x,y)),clock((x,y)),x,y) for x in phases for y in phases]
    valid = sorted((c,v,x,y) for v,c,x,y in grid if v<=cap)
    near = sorted((v,c,x,y) for v,c,x,y in grid if v>cap)
    starts = []
    best = valid[0] if valid else (np.inf,np.inf,0.,0.)
    for _,v,x,y in valid[:48]+[(c,v,x,y) for v,c,x,y in near[:96]]:
        if any(abs(x-u)+abs(y-w)<.06 for u,w in starts):
            continue
        starts.append((x,y))
        point = np.array([x,y])
        if v>cap-.0001:
            opt = minimize(dv,point,bounds=((0.,1.),(0.,1.)),method='Nelder-Mead',
                           options={'maxiter':65,'xatol':1e-7,'fatol':.0002})
            point = opt.x
        if dv(point)<=cap:
            fit = minimize(clock,point,bounds=((0.,1.),(0.,1.)),method='SLSQP',
                           constraints=[{'type':'ineq','fun':lambda x:(cap-.0001-dv(x))/100}],
                           options={'ftol':1e-9,'maxiter':45})
            for candidate in (point,fit.x):
                value = dv(candidate)
                if value<=cap:
                    best = min(best,(clock(candidate),value,*candidate))
        if len(starts)>=12:
            break
    return None if not np.isfinite(best[0]) else transfer(best[2:])


def try_pair(job):
    a,m,b,c1,c2,lo,hi,_,_ = job
    left = best_clock(a,m,c1,lo+1e-9,hi-.001,False)
    if left is None:
        return job,None,{'earliest_middle':None}
    right = best_clock(m,b,c2,lo+.001,hi-1e-9,True)
    details = {'earliest_middle':sum(left),'latest_middle':right[0] if right else None}
    if right is None or sum(left)+1e-9>right[0]:
        return job,None,details
    return job,[(a,m,*left),(m,b,*right)],details


def recover(side, label_id, reverse):
    raw,starts,epochs,profiles = side
    child = raw[label_id]
    depth = int(child['mask']).bit_count()
    edges = []
    while depth>1:
        p = raw[starts[depth-1]+child['parent']]
        a,b = int(p['node']),int(child['node'])
        k = int(child['extra'])-int(p['extra'])
        starts_at,ends,rows = profiles[k,a,b]
        index = np.searchsorted(starts_at,epochs[p['epoch']])
        if ends[index] != epochs[child['epoch']]:
            raise RuntimeError('Label reconstruction failed')
        d,t,_ = rows[index]
        edges.append((b,a,float(d),float(t)) if reverse else (a,b,float(d),float(t)))
        child = p
        depth -= 1
    if not reverse:
        edges.reverse()
    return edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank',type=Path,action='append',required=True)
    parser.add_argument('--bank-dir',type=Path,action='append',default=[])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--deadline',type=float,required=True)
    parser.add_argument('--bridge-legs',type=int,choices=(1,2),default=1)
    parser.add_argument('--states',type=int,default=5000000)
    parser.add_argument('--seconds',type=float,default=85)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--window-limit',type=int,default=850)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    udp = load_evaluator('easy')
    floor,_ = geometry(udp)
    shards = [file for directory in args.bank_dir for file in sorted(directory.glob('events-*.npz'))]
    groups = bank_groups(args.bank+shards,args.deadline,udp.n_tomatoes)
    # Missing bridge duration is not bounded by the sampled input bank.
    source = CPP.replace('if(rm&&ep[t]+lb(','if(!profile&&rm&&ep[t]+lb(')
    if source == CPP:
        raise RuntimeError('Unexpected clock engine version')
    exe = args.out/'join-engine'
    subprocess.run(['g++','-O3','-std=c++17','-x','c++','-','-o',exe],input=source,text=True,check=True)
    forward = run_side(exe,args.out/'forward',groups,floor,args.deadline,False,args.states,args.seconds)
    reverse = run_side(exe,args.out/'reverse',groups,floor,args.deadline,True,args.states,args.seconds)
    windows = rectangles(forward,reverse,floor,args.deadline,udp.min_tof,args.bridge_legs)
    windows.sort(key=lambda row:row[-3]-row[-4],reverse=True)
    (args.out/'rectangles.json').write_text(json.dumps(windows,indent=2)+'\n')
    best = np.inf
    if len(windows)>args.window_limit:
        print('WINDOW LIMIT',len(windows),'sampled',args.window_limit,flush=True)
    with ProcessPoolExecutor(args.workers,initializer=start_worker) as pool, (args.out/'rectangle-replay.jsonl').open('x') as log:
        method = try_rectangle if args.bridge_legs == 1 else try_pair
        for count,(job,event,details) in enumerate(pool.map(method,windows[:args.window_limit]),1):
            fid,rid = job[-2:]
            print(json.dumps({'window':job,'event':event,**(details or {})}),file=log,flush=True)
            if count%24 == 0:
                print('PROGRESS',count,'/',min(len(windows),args.window_limit),'records best',best,flush=True)
            if event is None:
                continue
            legs = recover(forward,fid,False)+event+recover(reverse,rid,True)
            solution = candidate_schedule({'path':[legs[0][0]]+[row[1] for row in legs],
                                      'dep':[row[2] for row in legs],'tof':[row[3] for row in legs]})
            if solution is None:
                continue
            result,_ = audit(udp,solution)
            if result['strict_valid'] and result['fitness'][0]<best:
                best = result['fitness'][0]
                record = args.out/f'{best:.14f}.json'
                with record.open('x') as stream:
                    json.dump(solution,stream,indent=2)
                print('IMPROVED',best,record,'bridge',[(row[0],row[1]) for row in event],flush=True)
    print('BEST',None if np.isinf(best) else best,flush=True)


if __name__ == '__main__':
    main()
