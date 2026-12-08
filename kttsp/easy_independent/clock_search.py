"""Reconstruct Easy itineraries over measured and expanded clock profiles.

Positive slack and raised normal caps nominate routes. Only strict replay can
publish a solution. Work products go in an explicitly selected new directory.
"""
import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from easy_exact_global import CPP, write_sparse
from main import audit, candidate_schedule, load_evaluator


def bank_groups(paths, horizon, n):
    groups = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as bank:
            rows = bank['events']
        if rows.ndim != 2 or rows.shape[1] != 5 or not np.isfinite(rows).all():
            raise ValueError(f'Bad transfer bank {path}')
        rows = rows[(rows[:,2]>=0)&(rows[:,3]>=.001)&(rows[:,2]+rows[:,3]<=horizon+.3)&(rows[:,4]<=600)]
        codes = rows[:,0].astype(np.int32)*n+rows[:,1].astype(np.int32)
        order = np.argsort(codes, kind='stable')
        keys, cuts = np.unique(codes[order], return_index=True)
        for key, idx in zip(keys, np.split(order, cuts[1:])):
            groups.setdefault(divmod(int(key), n), []).append(rows[idx, 2:5])
        print('BANK', str(path), len(rows), 'events', len(keys), 'pairs', flush=True)
    return {key: np.concatenate(parts) for key, parts in groups.items()}


def release(d, t):
    finish = d+t
    exact = Decimal(str(d))+Decimal(str(t))
    while Decimal(str(finish)) < exact:
        finish = math.nextafter(finish, math.inf)
    return finish


def frontiers(groups, cap, slack, horizon, banned, reverse=False):
    profiles = {}
    clock = [np.array([0, horizon])]
    for (a,b), rows in groups.items():
        d,t,dv = rows.T
        for exception in (0,1):
            if (a,b,exception) in banned:
                continue
            ids = np.flatnonzero((dv > cap) == exception)
            if not len(ids):
                continue
            starts, ends = d[ids].copy(), (d+t)[ids]
            if slack:
                # Preserve at least a milliday flight, even in expanded cells.
                ends = np.maximum(ends-slack, .001)
                starts = np.minimum(starts+slack, ends-.001)
                if reverse:
                    starts, ends = horizon-ends, horizon-starts
            else:
                for i in np.flatnonzero((starts*65536!=np.rint(starts*65536)) | (t[ids]*65536!=np.rint(t[ids]*65536))):
                    ends[i] = release(starts[i], t[ids[i]])
                if reverse:
                    starts, ends = horizon-ends, horizon-starts
            selected = (starts>=0)&(ends<=horizon)
            starts, ends, ids = starts[selected], ends[selected], ids[selected]
            order = np.lexsort((ends, -starts))
            starts, ends, ids = starts[order], ends[order], ids[order]
            if len(ends):
                keep = np.r_[True, ends[1:] < np.minimum.accumulate(ends[:-1])]
                key = (exception,b,a) if reverse else (exception,a,b)
                profiles[key] = (starts[keep][::-1], ends[keep][::-1], rows[ids[keep][::-1]])
                clock.extend(profiles[key][:2])
    epochs = np.unique(np.concatenate(clock))
    sparse = {key: np.column_stack((np.searchsorted(epochs,d), np.searchsorted(epochs,a))).astype('<u4')
              for key,(d,a,_) in profiles.items()}
    return epochs, sparse, profiles


def run_engine(engine, out, epochs, sparse, n, budget, states, seconds):
    tab, ep = out/'clock.tables', out/'clock.epochs'
    write_sparse(sparse, tab, n)
    epochs.astype('<f8', copy=False).tofile(ep)
    with (out/'layers.log').open('w') as layers:
        run = subprocess.run([engine, tab, ep, str(n), str(len(epochs)), str(budget), str(seconds), str(states), 'sparse'],
                             stdout=subprocess.PIPE, stderr=layers, text=True, check=True)
    tab.unlink()
    ep.unlink()
    (out/'candidates.log').write_text(run.stdout)
    for line in run.stdout.splitlines():
        words = line.split()
        if words[0] == 'CANDIDATE':
            yield [tuple(map(int, item.split(','))) for item in words[2:]]


def schedule(states, profiles, epochs, reverse):
    rows = []
    for (a,ready,e0),(b,arrived,e1) in zip(states, states[1:]):
        starts, ends, measurements = profiles[e1-e0,a,b]
        index = np.searchsorted(starts, epochs[ready])
        if ends[index] != epochs[arrived]:
            raise RuntimeError('Candidate trace does not match the recorded arrival')
        values = measurements[index].tolist()
        rows.append([a,b,*values] if not reverse else [b,a,*values])
    path = [state[0] for state in states]
    if reverse:
        rows.reverse()
        path.reverse()
    sol = {'path':path,'dep':[r[2] for r in rows],'tof':[r[3] for r in rows]}
    return sol, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, action='append', required=True)
    parser.add_argument('--bank-dir', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--horizon', type=float, default=109)
    parser.add_argument('--incumbent', type=float, default=108.84770103148668)
    parser.add_argument('--scenario', action='append', default=[], metavar='CAP,SLACK,BUDGET')
    parser.add_argument('--ban', action='append', default=[], metavar='FROM,TO,EXCEPTION')
    parser.add_argument('--cross-shell-exceptions-only', action='store_true')
    parser.add_argument('--states', type=int, default=6000000)
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--reverse', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'command.json').write_text(json.dumps(sys.argv, indent=2)+'\n')
    engine = args.out/'clock-engine'
    subprocess.run(['g++','-O3','-std=c++17','-x','c++','-','-o',engine], input=CPP, text=True, check=True)
    udp = load_evaluator('easy')
    shards = [file for directory in args.bank_dir for file in sorted(directory.glob('events-*.npz'))]
    groups = bank_groups(args.bank+shards, args.horizon, udp.n_tomatoes)
    banned = {tuple(map(int, item.split(','))) for item in args.ban}
    if args.cross_shell_exceptions_only:
        axis = udp.tomato_orbital_parameters[:,0]
        inner = axis < (min(axis)+max(axis))/2
        banned.update((a,b,1) for a,b in groups if inner[a] == inner[b])
    best = args.incumbent
    for i, scenario in enumerate(args.scenario or ['100,0,5']):
        cap, slack, budget = map(float, scenario.split(','))
        out = args.out/str(i)
        out.mkdir()
        epochs, sparse, profiles = frontiers(groups, cap, slack, args.horizon, banned, args.reverse)
        print('SCENARIO', scenario, 'profiles', len(sparse), 'clock_epochs', len(epochs), flush=True)
        candidates = []
        for states in run_engine(engine,out,epochs,sparse,udp.n_tomatoes,int(budget),args.states,args.seconds):
            sol, rows = schedule(states,profiles,epochs,args.reverse)
            clock = epochs[states[-1][1]] if not args.reverse else args.horizon-epochs[states[-1][1]]
            actual = candidate_schedule(sol)
            result = None
            if actual is not None:
                result, _ = audit(udp,actual)
                if result['strict_valid'] and result['fitness'][0] < best:
                    best = result['fitness'][0]
                    record = out/f'{best:.14f}.json'
                    with record.open('x') as stream:
                        json.dump(actual, stream, indent=2)
                    print('IMPROVED', best, record, flush=True)
            candidates.append({'clock':clock, 'solution':sol, 'legs':rows, 'strict_replay':result})
        (out/'candidates.json').write_text(json.dumps(candidates, indent=2)+'\n')
        if candidates:
            candidate = candidates[-1]
            rows = np.asarray(candidate['legs'])
            x = [(int(a),int(b),round(float(dv),4)) for a,b,_,_,dv in rows if dv > 100]
            print('RESULT', scenario, candidate['clock'], 'over_cap', x, 'route', candidate['solution']['path'], flush=True)
        else:
            print('EMPTY', scenario, flush=True)
        print((out/'layers.log').read_text().splitlines()[-1], flush=True)
    print('BEST', best, flush=True)


if __name__ == '__main__':
    main()
