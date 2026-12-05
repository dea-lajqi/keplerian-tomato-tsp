#!/usr/bin/env python3
"""Easy-only experiment: replay the whole GPU bank and solve its Pareto frontier.
Run from the KTTSP repository. Never changes packaged solutions or evaluator.
"""
import argparse
import json
import math
import time
from pathlib import Path
from uuid import uuid4
from collections import defaultdict

import numpy as np


def frontier(events, normal_cap):
    """Conservative Pareto filter on float and decimal clocks and exceptions."""
    from decimal import Decimal
    groups = defaultdict(set)
    for row in events:
        groups[row[:2]].add(row)
    kept = []
    for group in groups.values():
        # Keep an event unless an actual earlier row dominates it on both clocks.
        # Most arrivals are on the same dyadic time grid; seed epochs can differ.
        best = [None, None]
        for row in sorted(group, key=lambda r: (-r[2], r[2]+r[3], r[4]>normal_cap)):
            cost = int(row[4] > normal_cap)
            end = row[2]+row[3]
            dend = Decimal(str(row[2]))+Decimal(str(row[3]))
            if any(v is not None and v[0] <= end and v[1] <= dend for v in best[:cost+1]):
                continue
            kept.append(row)
            # Keep just one witness per cost. Missing a possible dominance is
            # harmless: it adds a row, never removes a nondominated event.
            if best[cost] is None or (end,dend) < best[cost]:
                best[cost] = (end,dend)
    return kept


def circuit_mip(udp, events, cap, seconds, seed, workers=8):
    """CP-SAT circuit + per-node event tables, with exact ordinal clocks.

    Each event carries two ranks: float chronology and decimal chronology.
    No rounding to integer seconds or arbitrary grid is needed.
    """
    from decimal import Decimal
    from ortools.sat.python import cp_model
    n = udp.n_tomatoes
    dec = lambda x: Decimal(str(x))
    data = [tuple(r) for r in events if r[2]+r[3] <= cap and dec(r[2])+dec(r[3]) <= dec(cap)]
    float_times = sorted({0.0, float(cap)} | {t for r in data for t in (r[2], r[2]+r[3])})
    decimal_times = sorted({Decimal(0), dec(cap)} | {t for r in data for t in (dec(r[2]), dec(r[2])+dec(r[3]))})
    fr = {t:i for i,t in enumerate(float_times)}
    dr = {t:i for i,t in enumerate(decimal_times)}
    fmax, dmax = len(fr)-1, len(dr)-1
    model = cp_model.CpModel()
    ready_f = [model.NewIntVar(0, fmax, f'RF{i}') for i in range(n)]
    ready_d = [model.NewIntVar(0, dmax, f'RD{i}') for i in range(n)]
    grouped = [[] for _ in range(n)]
    for row in data:
        grouped[row[0]].append(row)
    arcs, edge_vars, node_choices, special = [], {}, [], []
    for a in range(n):
        # Dummy successor marks the end. The dummy is linked back to the start.
        rows = grouped[a]
        nexts = sorted({r[1] for r in rows} | {n})
        succ = model.NewIntVarFromDomain(cp_model.Domain.FromValues(nexts), f'next{a}')
        dep_f = model.NewIntVar(0, fmax, f'DF{a}')
        dep_d = model.NewIntVar(0, dmax, f'DD{a}')
        end_f = model.NewIntVar(0, fmax, f'AF{a}')
        end_d = model.NewIntVar(0, dmax, f'AD{a}')
        exc = model.NewBoolVar(f'exception{a}')
        choice = model.NewIntVar(0, len(rows), f'choice{a}')
        tuples = [(r[1],fr[r[2]],dr[dec(r[2])],fr[r[2]+r[3]],dr[dec(r[2])+dec(r[3])],int(r[4]>udp.dv_threshold),j)
                  for j,r in enumerate(rows)]
        tuples.append((n,fmax,dmax,0,0,0,len(rows)))
        model.AddAllowedAssignments([succ,dep_f,dep_d,end_f,end_d,exc,choice],tuples)
        model.Add(ready_f[a] <= dep_f)
        model.Add(ready_d[a] <= dep_d)
        for b in nexts:
            arc = model.NewBoolVar(f'arc{a}_{b}')
            edge_vars[a,b] = arc
            arcs.append((a,b,arc))
            model.Add(succ == b).OnlyEnforceIf(arc)
            model.Add(succ != b).OnlyEnforceIf(arc.Not())
            if b != n:
                model.Add(ready_f[b] == end_f).OnlyEnforceIf(arc)
                model.Add(ready_d[b] == end_d).OnlyEnforceIf(arc)
        special.append(exc)
        node_choices.append(choice)
    for b in range(n):
        arc = model.NewBoolVar(f'start{b}')
        arcs.append((n,b,arc))
        edge_vars[n,b] = arc
        model.Add(ready_f[b] == 0).OnlyEnforceIf(arc)
        model.Add(ready_d[b] == 0).OnlyEnforceIf(arc)
    model.AddCircuit(arcs)
    model.Add(sum(special) <= udp.n_dv_exception)
    # Partial hint only: the incumbent may exceed the requested deadline.
    path = list(seed['path'])
    for a,b in zip([n]+path,path+[n]):
        if (a,b) in edge_vars:
            model.AddHint(edge_vars[a,b],1)
    error = model.Validate()
    if error:
        raise RuntimeError(error)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = workers
    solver.parameters.log_search_progress = True
    # Feasibility below the target, not optimization at the incumbent.
    print('CP-SAT MODEL',json.dumps({'real_events':len(data),'directed_arcs':len(arcs),'float_epochs':len(fr),'decimal_epochs':len(dr),'workers':workers}),flush=True)
    status = solver.Solve(model)
    report = {'status':solver.StatusName(status),'wall_seconds':solver.WallTime(),'events':len(data),'target':cap,'branches':solver.NumBranches(),'conflicts':solver.NumConflicts()}
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        return None,report
    a = next(b for b in range(n) if solver.BooleanValue(edge_vars[n,b]))
    path, legs = [a], []
    while True:
        j = solver.Value(node_choices[a])
        if j == len(grouped[a]):
            break
        row = grouped[a][j]
        legs.append(row)
        a = row[1]
        path.append(a)
        if len(path) > n:
            raise RuntimeError('Unexpected cycle')
    if len(path) != n or len(set(path)) != n:
        raise RuntimeError('Incomplete route')
    return (path,legs),report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=180)
    p.add_argument('--target', type=float, default=None)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--solver', choices=('milp','cpsat'), default='cpsat')
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    from main_submission import load_evaluator, read_record, audit, candidate_schedule
    if args.solver == 'milp':
        from global_event_easy import event_mip
    udp = load_evaluator('easy')
    _, seed, digest = read_record('easy')
    seed_report, seed_dv = audit(udp, seed)
    if not seed_report['strict_valid']:
        raise RuntimeError('Packaged Easy seed is not strict-valid')
    baseline = seed_report['fitness'][0]
    cap = args.target if args.target is not None else baseline - .0001
    if not (0 < cap < baseline and math.isfinite(args.seconds) and args.seconds > 0):
        raise ValueError('Need a positive deadline below the incumbent and positive solve budget')
    print('TARGET', cap, 'INCUMBENT', baseline, flush=True)
    with np.load(args.bank, allow_pickle=False) as f:
        if str(f['schema'].item()) != 'kttsp-lambert-1' or str(f['instance'].item()) != 'easy':
            raise ValueError('Wrong bank schema or instance')
        if str(f['verification'].item()) != 'passed':
            raise ValueError('GPU verification not passed')
        if str(f['seed_sha256'].item()) != digest:
            print('NOTICE: bank uses a different seed; all events still replayed independently', flush=True)
        data = np.array(f['events'], dtype=float)
    if data.ndim != 2 or data.shape[1] != 5:
        raise ValueError('Expected [from,to,departure,tof,dv] rows')
    total = len(data)
    mask = np.isfinite(data[:, :4]).all(axis=1)
    mask &= (data[:,0]>=0)&(data[:,0]<49)&(data[:,1]>=0)&(data[:,1]<49)&(data[:,0]!=data[:,1])
    mask &= (data[:,0]==np.floor(data[:,0]))&(data[:,1]==np.floor(data[:,1]))
    mask &= (data[:,2]>=0)&(data[:,3]>=udp.min_tof)&(data[:,2]+data[:,3]<=cap)
    data = np.unique(data[mask,:4], axis=0)
    print('BANK', total, 'unique candidates before target', len(data), flush=True)
    start = time.monotonic(); accepted = []; errors = 0
    for i,(a,b,d,t) in enumerate(data,1):
        a,b,d,t = int(a),int(b),float(d),float(t)
        try:
            dv = float(udp.compute_transfer(a,b,d,t))
        except (ValueError, RuntimeError, FloatingPointError, OverflowError):
            errors += 1
            continue
        if math.isfinite(dv) and 0 <= dv <= udp.dv_threshold_exception:
            accepted.append((a,b,d,t,dv))
        if i % 25000 == 0:
            print('REPLAY',i,'/',len(data),'accepted',len(accepted),'seconds',round(time.monotonic()-start,1),flush=True)
    # Include real seed edges only when they fit the new deadline; never invent edges.
    for a,b,d,t,dv in zip(seed['path'],seed['path'][1:],seed['dep'],seed['tof'],seed_dv):
        if d+t <= cap:
            accepted.append((a,b,d,t,dv))
    kept = frontier(accepted, udp.dv_threshold)
    normal = {(r[0],r[1]) for r in kept if r[4]<=udp.dv_threshold}
    special = {(r[0],r[1]) for r in kept if r[4]>udp.dv_threshold}
    print('FULL FRONTIER',json.dumps({'bank_rows':total,'replayed':len(data),'accepted_with_seed':len(accepted),'frontier':len(kept),'normal_directed_pairs':len(normal),'exception_directed_pairs':len(special),'replay_errors':errors,'replay_seconds':time.monotonic()-start}),flush=True)
    if not kept:
        print('NO EVENTS'); return
    # Reuse the existing chronology-aware global model; its own dominance filter
    # is idempotent for this frontier. No heuristic per-pair quota is imposed here.
    if args.solver == 'cpsat':
        result, report = circuit_mip(udp, kept, cap, args.seconds, seed, args.workers)
    else:
        result, report = event_mip(udp, kept, cap, args.seconds)
    print('GLOBAL EVENT',args.solver,json.dumps(report, default=str),flush=True)
    if result is None:
        print('NO COMPLETE CANDIDATE. Status applies only to sampled events.',flush=True)
        return
    path, legs = result
    path = list(map(int,path))
    sol = {'path':path,'dep':[float(r[2]) for r in legs],'tof':[float(r[3]) for r in legs]}
    sol = candidate_schedule(sol)
    if sol is None:
        print('REJECT: chronology overlap exceeds repair tolerance',flush=True); return
    validation, dvs = audit(load_evaluator('easy'),sol)
    print('FINAL ESA REPLAY',json.dumps(validation),flush=True)
    if not validation['strict_valid'] or validation['fitness'][0] >= baseline-1e-9:
        print('NO STRICT IMPROVEMENT',flush=True); return
    args.out.mkdir(parents=True,exist_ok=True)
    target = args.out / f"easy_full_bank_{validation['fitness'][0]:.12f}_{uuid4().hex[:8]}.json"
    tmp = target.with_suffix('.tmp')
    rows = [[a,b,d,t,dv] for a,b,d,t,dv in zip(path,path[1:],sol['dep'],sol['tof'],dvs)]
    tmp.write_text(json.dumps({'solution':sol,'path':path,'transfers':rows,'arrival_day':validation['fitness'][0],'validation':validation,'provenance':{'method':'full_gpu_bank_exact_replay_'+args.solver,'bank':str(args.bank),'target':cap}},indent=2,allow_nan=False)+'\n')
    tmp.replace(target)
    print('NEW STRICT RECORD',validation['fitness'][0],target,flush=True)

if __name__ == '__main__':
    main()
