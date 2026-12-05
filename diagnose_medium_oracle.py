#!/usr/bin/env python3
"""Read-only test of V2 transfer discovery against known valid Medium legs."""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path


def emit(tag, data):
    print(tag, json.dumps(data, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds', type=float, default=180)
    p.add_argument('--per-query', type=float, default=8)
    p.add_argument('--seed', type=Path, default=Path('results/esa/medium/medium_172.824590446255_d69877b69bc8.json'))
    args = p.parse_args()
    if args.seconds <= 0 or args.per_query <= 0:
        p.error('positive time budgets required')
    from main import load_evaluator, read_record, audit
    from medium_hierarchical_v2 import Events, Expired
    from medium_coupled.meet import SideGrid
    from pareto_easy import BudgetExpired
    udp = load_evaluator('medium')
    _, sol, _ = read_record('medium', args.seed)
    check, dv = audit(udp, sol)
    if not check['strict_valid']:
        raise ValueError('Use a strict-valid Medium seed')
    path, dep, tof = (sol[k] for k in ('path', 'dep', 'tof'))
    due = check['fitness'][0] + .001
    high = udp.tomato_orbital_parameters[:, 0] >= 8e6
    # A deterministic mix of long, near-cap and short high-shell normal arcs.
    ids = [i for i, (a,b) in enumerate(zip(path,path[1:])) if high[a] and high[b] and dv[i] <= udp.dv_threshold]
    selected = list(dict.fromkeys(sorted(ids, key=lambda i: -tof[i])[:4] + sorted(ids, key=lambda i: -dv[i])[:3] + sorted(ids, key=lambda i: tof[i])[:3]))
    stop = time.monotonic() + args.seconds
    stats = Counter()
    emit('START', {'seed_score': check['fitness'][0], 'legs': [i+1 for i in selected], 'anchors': False})
    for i in selected:
        for reverse in (False, True):
            if time.monotonic() >= stop:
                emit('DONE', dict(stats)); return
            a,b = path[i:i+2]
            ready = due-(dep[i+1] if i+1 < len(dep) else due) if reverse else (dep[i-1]+tof[i-1] if i else 0.)
            ref = due-dep[i] if reverse else dep[i]+tof[i]
            # Keep V2's ordinary grid and wide fallback separate; do not use incumbent anchors.
            for wide in (False, True):
                if time.monotonic() >= stop:
                    emit('DONE', dict(stats)); return
                ev = Events(udp, SideGrid, {}, due, min(stop,time.monotonic()+args.per_query), .019, .3, BudgetExpired)
                base = {'leg':i+1, 'edge':[a,b], 'side':'back' if reverse else 'forward', 'wide':wide, 'known_flight_days':tof[i], 'known_dv':dv[i], 'reference_elapsed':ref}
                try:
                    rows = ev.rows(b if reverse else a, a if reverse else b, ready, reverse, False, False, wide)
                    if rows:
                        end,row = min(rows, key=lambda r:r[0])
                        delay = end-ref
                        status = 'no_worse' if delay <= 1e-8 else 'slower'
                        base.update(delay_days=delay, found_dv=row[4], found_flight_days=row[3])
                    else:
                        status = 'miss'
                except (Expired, BudgetExpired):
                    status = 'timeout'
                finally:
                    for g in ev.grids.values():
                        g.options.cache_clear(); g.ephemeris.cache_clear(); g.positions.clear()
                    ev.grids.clear()
                stats[('wide_' if wide else 'base_')+status] += 1
                emit('PROBE', {**base, 'status':status})
                if status == 'no_worse':
                    break
    emit('DONE', dict(stats))

if __name__ == '__main__':
    main()
