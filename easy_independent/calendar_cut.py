"""Solve sampled Easy path feasibility by a circuit and dynamically added clock cuts."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from ortools.sat.python import cp_model

from clock_search import bank_groups, release
from main import ROOT, audit, candidate_schedule, load_evaluator, read_record


def atlas(groups, deadline):
    profiles = {}
    for (a,b),data in groups.items():
        data = data[data[:,0]+data[:,1]<=deadline+1e-12]
        for mode in (0,1):
            rows = data[(data[:,2]>100)==mode]
            if not len(rows):
                continue
            dep,flight,_ = rows.T
            end = dep+flight
            off_grid = (dep*65536!=np.rint(dep*65536)) | (flight*65536!=np.rint(flight*65536))
            for i in np.flatnonzero(off_grid):
                end[i] = release(float(dep[i]),float(flight[i]))
            keep = end<=deadline+1e-12
            rows,dep,end = rows[keep],dep[keep],end[keep]
            if not len(rows):
                continue
            order = np.lexsort((end,-dep))
            end_in_order = end[order]
            ids = order[np.r_[True,end_in_order[1:]<np.minimum.accumulate(end_in_order[:-1])]][::-1]
            profiles[a,b,mode] = rows[ids],end[ids]
    return profiles


def next_row(profile, ready):
    rows,end = profile
    i = np.searchsorted(rows[:,0],ready)
    if i>=len(rows):
        return math.inf,None
    return float(end[i]),rows[i]


class Calendar:
    def __init__(self, profiles, n, deadline, scale, knots, nominal_knots):
        self.model = model = cp_model.CpModel()
        self.profiles = profiles
        self.n = n
        self.deadline = deadline
        self.scale = scale
        self.horizon = self.floor(deadline)
        self.clocks = [model.NewIntVar(0,self.horizon,f'clock_{i}') for i in range(n)]
        self.edges = {arc:model.NewBoolVar(f'edge_{arc[0]}_{arc[1]}_{arc[2]}') for arc in sorted(profiles)}
        self.thresholds = {}
        self.cuts = set()
        self.starts = [model.NewBoolVar(f'start_{i}') for i in range(n)]
        self.ends = [model.NewBoolVar(f'end_{i}') for i in range(n)]
        arcs = [(a,b,lit) for (a,b,_),lit in self.edges.items()]
        arcs += [(n,i,self.starts[i]) for i in range(n)] + [(i,n,self.ends[i]) for i in range(n)]
        model.AddCircuit(arcs)
        model.Add(sum(lit for key,lit in self.edges.items() if key[2])<=5)
        for node,lit in enumerate(self.starts):
            model.Add(self.clocks[node]==0).OnlyEnforceIf(lit)
        for key,lit in self.edges.items():
            a,b,_ = key
            rows,arrivals = profiles[key]
            model.Add(self.clocks[a]<=self.floor(rows[-1,0])).OnlyEnforceIf(lit)
            model.Add(self.clocks[b]-self.clocks[a]>=max(0,self.floor(np.min(rows[:,1]))-1)).OnlyEnforceIf(lit)
            self.cut(key,0)
            count = nominal_knots if key[2]==0 else knots
            if len(rows)>1 and count:
                drops = np.diff(arrivals)
                critical = np.argsort(-drops,kind='stable')[:count//2]
                broad = np.linspace(0,len(rows)-2,count-count//2,dtype=int)
                for i in set(np.r_[critical,broad].tolist()):
                    self.cut(key,self.floor(rows[i,0])+1)

    def floor(self,x):
        # Favor the relaxation at roundoff-scale integer boundaries.
        return int(math.floor(float(x)*self.scale+1e-10))

    def threshold(self,a,minimum):
        key = a,minimum
        if key not in self.thresholds:
            lit = self.model.NewBoolVar(f'ready_{a}_{minimum}')
            self.model.Add(self.clocks[a]>=minimum).OnlyEnforceIf(lit)
            self.model.Add(self.clocks[a]<minimum).OnlyEnforceIf(lit.Not())
            self.thresholds[key] = lit
        return self.thresholds[key]

    def cut(self,key,minimum):
        identity = key,minimum
        if identity in self.cuts:
            return 0
        self.cuts.add(identity)
        a,b,_ = key
        active = [self.edges[key]]
        if minimum:
            active.append(self.threshold(a,minimum))
        arrival,_ = next_row(self.profiles[key],minimum/self.scale-1e-13)
        if math.isinf(arrival):
            self.model.AddBoolOr([lit.Not() for lit in active])
        else:
            self.model.Add(self.clocks[b]>=self.floor(arrival)).OnlyEnforceIf(active)
        return 1

    def witness(self, solver):
        arcs = {key[0]:key for key,lit in self.edges.items() if solver.Value(lit)}
        start = next(i for i,lit in enumerate(self.starts) if solver.Value(lit))
        chain = []
        while start in arcs:
            key = arcs[start]
            chain.append(key)
            start = key[1]
        if len(chain)!=self.n-1:
            raise RuntimeError('Circuit decomposition failed')
        return chain

    def simulate(self, chain, clock=0.):
        rows = []
        for key in chain:
            clock,row = next_row(self.profiles[key],clock)
            if not np.isfinite(clock):
                return None,len(rows)
            rows.append(row)
        return rows,clock

    def refine(self, solver, chain, failure):
        added = 0
        for key in chain:
            a,b,_ = key
            ready = solver.Value(self.clocks[a])
            finish,_ = next_row(self.profiles[key],ready/self.scale-1e-13)
            if not np.isfinite(finish) or self.floor(finish)>solver.Value(self.clocks[b]):
                added += self.cut(key,ready)

        # A failed fragment from time zero remains impossible with every later
        # exterior clock. This cut uses no forced chains or geometric partition.
        return added,self.fragment_cut(chain,failure)

    def fragment_cut(self,chain,failure):
        end = failure+1
        lo,hi = 0,end
        while lo+1<hi:
            mid=(lo+hi)//2
            rows,_ = self.simulate(chain[mid:end])
            if rows is None:
                lo=mid
            else:
                hi=mid
        self.model.AddBoolOr([self.edges[key].Not() for key in chain[lo:end]])
        return end-lo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--bank',type=Path,action='append',required=True)
    parser.add_argument('--bank-dir',type=Path,action='append',default=[])
    parser.add_argument('--hint',type=Path)
    parser.add_argument('--deadline',type=float,default=108.772)
    parser.add_argument('--seconds',type=float,default=95)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--knots',type=int,default=8)
    parser.add_argument('--nominal-knots',type=int)
    parser.add_argument('--warm-conflicts',type=Path,action='append',default=[])
    parser.add_argument('--scale',type=int,default=1024)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv,indent=2)+'\n')
    udp = load_evaluator('easy')
    shards = [path for folder in args.bank_dir for path in sorted(folder.glob('events-*.npz'))]
    groups = bank_groups(args.bank+shards,args.deadline,udp.n_tomatoes)
    cal = Calendar(atlas(groups,args.deadline),udp.n_tomatoes,args.deadline,args.scale,args.knots,
                   args.knots if args.nominal_knots is None else args.nominal_knots)
    for file in args.warm_conflicts:
        for entry in map(json.loads,file.read_text().splitlines()):
            chain = [tuple(key) for key in entry['route']]
            if all(key in cal.profiles for key in chain):
                rows,finish = cal.simulate(chain)
                if rows is None:
                    cal.fragment_cut(chain,finish)
    if args.hint:
        _,sol,_ = read_record('easy',args.hint)
        _,dvs = audit(udp,sol)
        cal.model.AddHint(cal.starts[sol['path'][0]],1)
        cal.model.AddHint(cal.ends[sol['path'][-1]],1)
        for a,b,dv in zip(sol['path'],sol['path'][1:],dvs):
            if (a,b,int(dv>100)) in cal.edges:
                cal.model.AddHint(cal.edges[a,b,int(dv>100)],1)
    print('MODEL','arcs',len(cal.edges),'clock cuts',len(cal.cuts),'thresholds',len(cal.thresholds),flush=True)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = args.workers
    solver.parameters.random_seed = 8221
    solver.parameters.max_memory_in_mb = 2100
    begin = time.monotonic()
    attempts = 0
    with (args.out/'iterations.jsonl').open('x') as stream:
        while (remaining:=args.seconds-(time.monotonic()-begin))>0:
            solver.parameters.max_time_in_seconds=remaining
            status = solver.Solve(cal.model)
            print('CIRCUIT',attempts,solver.StatusName(status),'branches',solver.NumBranches(),flush=True)
            if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
                break
            chain = cal.witness(solver)
            rows,finish = cal.simulate(chain)
            if rows is not None:
                sol = candidate_schedule({'path':[chain[0][0]]+[key[1] for key in chain],
                                          'dep':[float(row[0]) for row in rows],'tof':[float(row[1]) for row in rows]})
                report = audit(udp,sol)[0] if sol is not None else None
                if report and report['strict_valid'] and report['fitness'][0]<=args.deadline:
                    file = args.out/f"{report['fitness'][0]:.14f}.json"
                    with file.open('x') as record:
                        json.dump(sol,record,indent=2)
                    proof = subprocess.run([sys.executable,'-B',str(ROOT/'main.py'),'--instance','easy','--mode','validate',
                                            '--require-strict','--solution',str(file)],capture_output=True,text=True,check=True)
                    file.with_suffix('.validation.json').write_text(proof.stdout)
                    print('STRICT',report['fitness'][0],file,flush=True)
                    break
                # The route was present in the finite relaxation. The exact
                # replay rejected it. Preserve this fact separately from cuts.
                cal.model.AddBoolOr([cal.edges[key].Not() for key in chain])
                entry = {'route':chain,'invalid_replay':report}
            else:
                cuts,fragment = cal.refine(solver,chain,finish)
                entry = {'route':chain,'clock_cuts':cuts,'fragment_length':fragment,'failure':finish}
                print('CONFLICT','failed index',finish,'fragment legs',fragment,'clock cuts',cuts,flush=True)
            print(json.dumps(entry),file=stream,flush=True)
            attempts += 1
    print('DONE',attempts,'attempts','seconds',round(time.monotonic()-begin,2),flush=True)


if __name__=='__main__':
    main()
