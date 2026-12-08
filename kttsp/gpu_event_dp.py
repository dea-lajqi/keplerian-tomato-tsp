#!/usr/bin/env python3
"""Retiming on the GPU-screened finite lattice; original ESA transfer evaluation."""
import argparse
from collections import defaultdict
import json
import math
import sys
import time
from decimal import Decimal
from itertools import pairwise, zip_longest
from pathlib import Path
from uuid import uuid4
import numpy as np


def reference_bundle(args):
    import pykep as pk
    from main_submission import audit, load_evaluator, read_record

    mu = 4.9048695e12
    output = {}
    for name in ('easy', 'medium'):
        udp = load_evaluator(name)
        _, seed, digest = read_record(name)
        baseline, _ = audit(udp, seed)
        if not baseline['strict_valid'] or baseline['fitness'][1:] != [0.] * 4:
            raise ValueError(f'{name} packaged seed failed strict revalidation')
        seeds = [seed]
        if name == 'medium' and args.medium_alternate:
            _, alternate, _ = read_record(name, args.medium_alternate)
            replay, _ = audit(udp, alternate)
            if not replay['strict_valid'] or replay['fitness'][1:] != [0.] * 4:
                raise ValueError('Medium alternate failed strict revalidation')
            seeds.append(alternate)

        elements = udp.tomato_orbital_parameters
        axis, ecc, inc, node = elements[:, :4].T
        normal = np.column_stack((np.sin(inc)*np.sin(node), -np.sin(inc)*np.cos(node), np.cos(inc)))
        h = np.sqrt(mu * axis * (1-ecc*ecc))[:, None] * normal
        h_gap = np.linalg.norm(h[:, None] - h[None, :], axis=2)
        max_radius = np.maximum.outer(axis*(1+ecc), axis*(1+ecc))
        speeds = np.sqrt(mu*(1+ecc)/(axis*(1-ecc)))
        energy_gap = abs(np.subtract.outer(-mu/(2*axis), -mu/(2*axis)))
        cap = float(udp.dv_threshold_exception)
        # |Delta h| <= r_max * total_dv and |Delta E| <= v_max * total_dv + total_dv^2/2.
        allowed = (h_gap <= max_radius*(cap+1.e-5)) & (
            energy_gap <= np.maximum.outer(speeds, speeds)*cap + cap*cap/2 + 1.e-4)
        np.fill_diagonal(allowed, False)
        n = udp.n_tomatoes
        windows = np.column_stack((np.full(n, np.inf), np.full(n, -np.inf)))
        samples = set()
        for sol in seeds:
            arrivals = [0., *(d+f for d, f in zip(sol['dep'], sol['tof']))]
            releases = [*sol['dep'], arrivals[-1]]
            for node, lo, hi in zip(sol['path'], arrivals, releases):
                windows[node, 0] = min(windows[node, 0], lo)
                windows[node, 1] = max(windows[node, 1], hi)
            samples.update((a, b, d, f) for (a, b), d, f in zip(pairwise(sol['path']), sol['dep'], sol['tof']))

        rng = np.random.default_rng(42076 + n)
        for k in range(args.random):
            a, b = rng.choice(n, size=2, replace=False)
            short = float(udp.min_tof)
            lo, hi = ((short, .5), (.5, 3.), (3., 8.), (8., 22.))[k % 4]
            f = float(rng.uniform(lo, hi))
            d = float(rng.uniform(0., baseline['fitness'][0]-f))
            samples.add((int(a), int(b), d, f))

        # Bracket both sides of the strict thresholds on actual near-cap legs.
        for (a, b), d, f in zip(pairwise(seed['path']), seed['dep'], seed['tof']):
            value = udp.compute_transfer(a, b, d, f)
            cap = 100. if value <= 100. else 600.
            if cap - value > (1.5 if cap == 100. else 12.):
                continue
            for direction in (-1., 1.):
                for radius in (.001, .01, .08, .25):
                    end = d + direction*radius
                    if end < 0. or udp.compute_transfer(a, b, end, f) <= cap+.005:
                        continue
                    for goal in (cap-.005, cap+.005):
                        if value >= goal:
                            continue
                        lo, hi = 0., radius
                        for _ in range(24):
                            mid = (lo+hi)*.5
                            if udp.compute_transfer(a, b, d + direction*mid, f) <= goal:
                                lo = mid
                            else:
                                hi = mid
                        samples.add((a, b, d + direction*(lo+hi)*.5, f))
                    break
                else:
                    continue
                break

        rows = sorted(samples)
        states, dvs, counts = [], [], []
        started = time.monotonic()
        for a, b, d, f in rows:
            orig = udp.tomatoes[a].eph(d)
            dest = udp.tomatoes[b].eph(d+f)
            states.append([(*orig[0], *orig[1]), (*dest[0], *dest[1])])
            dvs.append(udp.compute_transfer(a, b, d, f))
            branches = [len(pk.lambert_problem(orig[0], dest[0], f*pk.DAY2SEC, mu, cw, udp.max_revs).get_v1())
                        for cw in (False, True)]
            counts.append(branches)
        print(f'{name}: {len(rows)} ESA references in {time.monotonic()-started:.3f}s, '
              f'{np.count_nonzero(allowed)} directed pairs after necessary physical bounds', flush=True)
        fields = dict(elements=elements, windows=windows, allowed=np.argwhere(allowed),
                      ref_states=states, ref_events=rows, ref_dv=dvs, ref_branches=counts,
                      seed_edges=list(pairwise(seed['path'])), score=baseline['fitness'][0],
                      seed_sha256=digest, min_tof=udp.min_tof, max_revs=udp.max_revs)
        output.update({f'{name}_{key}': np.asarray(value) for key, value in fields.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **output)
    print(args.out, flush=True)


def rank_nominations(rows, count):
    """Retain alternatives across departure epochs and both nominal cap classes."""
    groups = defaultdict(list)
    for row in rows:
        groups[(math.floor(row[2]), row[4] > 100.02)].append(row)
    ranked = []
    for group in groups.values():
        ranked.append(sorted(group, key=lambda r: (r[2]+r[3], r[3], r[4])))
    picked = []
    for choices in zip_longest(*ranked):
        for row in choices:
            if row is not None:
                picked.append(row)
                if len(picked) == count:
                    return picked
    return picked


def publish_lambert(instance, udp, sol, baseline, out, method):
    from main_submission import audit
    from medium_autonomous.storage import atomic_json

    result, measured = audit(udp, sol)
    score = result['fitness'][0]
    print('FINAL ESA REPLAY', json.dumps(result), flush=True)
    if not result['strict_valid'] or result['fitness'][1:] != [0.] * 4 or score >= baseline - 1.e-8:
        return False
    target = out / f'{instance}_{method}_{score:.12f}_{uuid4().hex[:10]}.json'
    rows = [[a,b,d,f,v] for (a,b),d,f,v in zip(pairwise(sol['path']),sol['dep'],sol['tof'],measured)]
    atomic_json(target, {'solution': sol, 'path': sol['path'], 'transfers': rows,
                         'arrival_day': score, 'validation': result, 'provenance': {'method': method}})
    print('NEW STRICT RECORD', score, 'GAIN', baseline-score, target, flush=True)
    return True


def reconstruct_lambert(args):
    from global_event_easy import event_mip
    from main_submission import audit, candidate_schedule, load_evaluator, read_record

    udp = load_evaluator(args.instance)
    _, seed, digest = read_record(args.instance)
    baseline, dvs = audit(udp, seed)
    if not baseline['strict_valid'] or baseline['fitness'][1:] != [0.] * 4:
        raise ValueError('Packaged seed failed strict replay')
    best = baseline['fitness'][0]
    events = {(*edge,d,f,dv) for edge,d,f,dv in zip(pairwise(seed['path']),seed['dep'],seed['tof'],dvs)}
    incumbent = set(pairwise(seed['path']))
    for seed_file in args.anchor:
        _, alternate, _ = read_record(args.instance, seed_file)
        report, dvs = audit(udp, alternate)
        if not report['strict_valid'] or report['fitness'][1:] != [0.] * 4:
            raise ValueError(f'Anchor failed strict replay: {seed_file}')
        events.update((*edge,d,f,dv) for edge,d,f,dv in zip(pairwise(alternate['path']),alternate['dep'],alternate['tof'],dvs))

    candidates = defaultdict(set)
    for bank_file in args.bank:
        with np.load(bank_file, allow_pickle=False) as bank:
            if (bank['schema'].item(), bank['instance'].item(), bank['seed_sha256'].item(), bank['verification'].item()) != (
                    'kttsp-lambert-1', args.instance, digest, 'passed'):
                raise ValueError(f'Bank metadata does not match the verified instance and seed: {bank_file}')
            rows = np.asarray(bank['events'], dtype=float)
            if rows.ndim != 2 or rows.shape[1] != 5 or not np.isfinite(rows).all():
                raise ValueError(f'Invalid event rows in {bank_file}')
            for a,b,d,f,hint in rows.tolist():
                if not (a.is_integer() and b.is_integer() and 0 <= a < udp.n_tomatoes and 0 <= b < udp.n_tomatoes
                        and a != b and d >= 0. and f >= udp.min_tof and d+f <= best and hint >= 0.):
                    raise ValueError(f'Invalid event in {bank_file}: {(a,b,d,f,hint)}')
                candidates[int(a), int(b)].add((int(a), int(b), d, f, hint))
    started = time.monotonic()
    checked = accepted = classification_changes = 0
    for edge, rows in sorted(candidates.items()):
        for a,b,d,f,hint in rank_nominations(sorted(rows), args.rows_per_pair):
            dv = float(udp.compute_transfer(a,b,d,f))
            checked += 1
            lim = udp.dv_threshold_exception
            normal = udp.dv_threshold
            classification_changes += (0 if dv <= normal else 1 if dv <= lim else 2) != (
                0 if hint <= normal else 1 if hint <= lim else 2)
            if math.isfinite(dv) and 0. <= dv <= lim:
                events.add((a,b,d,f,dv))
                accepted += 1
    print(json.dumps(dict(exact_replays=checked, accepted=accepted, classification_changes=classification_changes,
                          all_events=len(events), off_seed_edges=len({r[:2] for r in events}-incumbent),
                          replay_seconds=time.monotonic()-started)), flush=True)
    answer, report = event_mip(udp, events, best, args.seconds, forbid=incumbent,
                               diversity=int(args.changed_order), release=lambda row: ready(row[2], row[3]))
    print('GLOBAL EVENT MILP', json.dumps(report), flush=True)
    if answer:
        path, legs = answer
        solution = candidate_schedule({'path': list(path), 'dep': [r[2] for r in legs], 'tof': [r[3] for r in legs]})
        if solution is None:
            print('MILP result has a chronology overlap outside strict rounding tolerance', flush=True)
        else:
            print('CHANGED ORDER', list(path) != seed['path'], flush=True)
            publish_lambert(args.instance, load_evaluator(args.instance), solution, best, args.out, 'global_lambert')


def diagnose_raw(args):
    from main_submission import candidate_schedule, load_evaluator, read_record

    udp = load_evaluator(args.instance)
    _, raw, _ = read_record(args.instance, args.solution)
    _, seed, _ = read_record(args.instance, args.seed_file)
    edges = list(pairwise(raw['path']))
    dep, tof = raw['dep'], raw['tof']
    flags = {edge for edge,d,f in zip(pairwise(seed['path']), seed['dep'], seed['tof'])
             if udp.compute_transfer(*edge,d,f) > udp.dv_threshold}
    print('RAW SCORE', dep[-1]+tof[-1], 'EXPECTED', args.expected, flush=True)
    if args.expected is not None and abs(dep[-1]+tof[-1]-args.expected) > 1.e-8:
        raise ValueError('Saved timing vector does not match the requested raw score')
    violations, exceptions = [], []
    for i, (edge, d, f) in enumerate(zip(edges, dep, tof)):
        dv = float(udp.compute_transfer(*edge,d,f))
        cap = udp.dv_threshold_exception if edge in flags else udp.dv_threshold
        if dv > udp.dv_threshold:
            exceptions.append(i+1)
        wait = (min(d-(dep[i-1]+tof[i-1]), float(Decimal(str(d))-Decimal(str(dep[i-1]))-
                    Decimal(str(tof[i-1])))) if i else d)
        if not math.isfinite(dv) or dv > cap or wait < 0. or f < udp.min_tof or d+f > udp.max_time:
            violations.append(dict(leg=i+1, edge=edge, shortage_s=max(0., -wait*86400.),
                                   dv_m_s=dv, selected_cap_m_s=cap, selected_excess_m_s=max(0., dv-cap),
                                   over_600_m_s=max(0., dv-udp.dv_threshold_exception),
                                   tof_shortage_s=max(0., udp.min_tof-f)*86400.,
                                   arrival_over_horizon_s=max(0., d+f-udp.max_time)*86400.))
    fit = [float(x) for x in udp.fitness(dep+tof+raw['path'])]
    print(json.dumps(dict(fitness=fit, exceptions=exceptions, exception_budget=udp.n_dv_exception,
                          matching_order=raw['path']==seed['path'], violations=violations), indent=2), flush=True)
    physical = dep[0] < 0. or any(v['over_600_m_s'] or v['tof_shortage_s'] or v['arrival_over_horizon_s'] or
                                 not math.isfinite(v['dv_m_s']) for v in violations)
    if args.out and not physical and len(exceptions) <= udp.n_dv_exception:
        repaired = candidate_schedule(raw)
        if repaired is not None:
            _, packaged, _ = read_record(args.instance)
            baseline = packaged['dep'][-1] + packaged['tof'][-1]
            publish_lambert(args.instance, load_evaluator(args.instance), repaired, baseline, args.out, 'roundoff_repair')


def lambert_cli():
    ap = argparse.ArgumentParser(description='Prepare, verify and reconstruct GPU Lambert event banks')
    sub = ap.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare-lambert')
    prep.add_argument('--out', required=True, type=Path)
    prep.add_argument('--medium-alternate', type=Path)
    prep.add_argument('--random', type=int, default=600)
    search = sub.add_parser('reconstruct-lambert')
    search.add_argument('--instance', choices=['easy','medium'], required=True)
    search.add_argument('--bank', type=Path, action='append', required=True)
    search.add_argument('--anchor', type=Path, action='append', default=[])
    search.add_argument('--out', type=Path, required=True)
    search.add_argument('--seconds', type=float, default=60.)
    search.add_argument('--rows-per-pair', type=int, default=40)
    search.add_argument('--changed-order', action='store_true', help='Require at least one edge absent from the seed')
    diag = sub.add_parser('diagnose-lambert')
    diag.add_argument('--instance', choices=['easy','medium'], required=True)
    diag.add_argument('--solution', type=Path, required=True, help='Raw SLSQP timing vector with full order')
    diag.add_argument('--seed-file', type=Path, help='Feasible input to SLSQP, for the selected exception caps')
    diag.add_argument('--expected', type=float)
    diag.add_argument('--out', type=Path, help='Publish a strict improvement if only tiny rounding repair is needed')
    args = ap.parse_args()
    if args.command == 'prepare-lambert':
        if args.random < 4 or args.out.suffix != '.npz':
            prep.error('Use at least four random references and an .npz output path')
        reference_bundle(args)
    elif args.command == 'reconstruct-lambert':
        if args.rows_per_pair < 2 or not math.isfinite(args.seconds) or args.seconds <= 0:
            search.error('Use at least two rows per pair and a positive solver budget')
        reconstruct_lambert(args)
    else:
        diagnose_raw(args)


def ready(d, t):
    """Earliest binary float departure satisfying both chronology checks."""
    end = d + t
    exact = Decimal(str(d)) + Decimal(str(t))
    while Decimal(str(end)) < exact:
        end = math.nextafter(end, math.inf)
    return end


def solve_leg(labels, ds, arrs, normal, special, seed_edge, evaluate, cap, normal_cap, min_tof, budget, deadline):
    # labels map exact exception count to (earliest safe release, schedule tuple).
    out = {}
    ds, arrs = np.asarray(ds), np.asarray(arrs)
    eligible = np.full(len(ds), budget + 1, dtype=int)
    for q in sorted(labels, reverse=True):
        eligible[ds >= labels[q][0]] = q
    calls = 0

    def dominated(q, r):
        return any(k <= q and value[0] <= r for k, value in out.items())

    def accept(q, d, t, dv):
        if not math.isfinite(dv) or dv < 0 or dv > cap:
            return
        e = q + int(dv > normal_cap)
        if e > budget:
            return
        r = ready(d, t)
        if dominated(e, r):
            return
        out[e] = (r, labels[q][1] + ((d, t),))
        for k in list(out):
            if k > e and out[k][0] >= r:
                del out[k]

    # Preserve the exact incumbent edge, not a float reconstruction of its TOF.
    d, t, dv = seed_edge
    qs = [q for q, (r, _) in labels.items() if r <= d]
    if qs:
        accept(min(qs), d, t, dv)

    for j, ar in enumerate(arrs):
        if time.monotonic() > deadline:
            raise TimeoutError('Search budget reached')
        ar = float(ar)
        # Any later sampled arrival cannot beat an existing earlier label of
        # the minimum reachable exception count (allow a tiny roundoff margin).
        if any(k <= min(labels) and x[0] < ar - 1e-10 for k, x in out.items()):
            break
        ids = np.flatnonzero((eligible <= budget) & special[:, j])
        # Normal-lower-bound candidates first for equal arrival; favor fewer exceptions.
        ids = sorted(ids, key=lambda i: (eligible[i] + int(not normal[i, j]), -i))
        for i in ids:
            if calls % 256 == 0 and time.monotonic() > deadline:
                raise TimeoutError('Search budget reached')
            q = int(eligible[i])
            lower = q + int(not normal[i, j])
            if lower > budget:
                continue
            d = float(ds[i]); t = ar - d
            if t < min_tof or d < 0:
                continue
            r = ready(d, t)
            if dominated(lower, r):
                continue
            if d == seed_edge[0] and t == seed_edge[1]:
                dv = seed_edge[2]
            else:
                dv = float(evaluate(d, t)); calls += 1
            accept(q, d, t, dv)
    return out, calls


def main():
    from main_submission import load_evaluator, read_record, audit
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--instance', choices=['easy','medium'], required=True)
    ap.add_argument('--bank', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seconds', type=float, default=1200)
    args = ap.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        ap.error('--seconds must be positive')
    udp = load_evaluator(args.instance)
    _, seed, _ = read_record(args.instance)
    result, dvs = audit(udp, seed)
    if not result['strict_valid']:
        raise ValueError('Packaged seed failed strict replay')
    path = seed['path']; dep = seed['dep']; tof = seed['tof']
    best = result['fitness'][0]
    budget = udp.n_dv_exception
    start = time.monotonic(); deadline = start + args.seconds
    labels = {0:(0.0, ())}; calls = 0
    print('SEED', args.instance, best, 'strict_valid=True', flush=True)
    with np.load(args.bank, allow_pickle=False) as bank:
        if (not np.array_equal(bank['path'], path) or not np.array_equal(bank['seed_dep'], dep)
                or not np.array_equal(bank['seed_tof'], tof) or float(bank['min_tof']) != udp.min_tof):
            raise ValueError('GPU bank does not match packaged seed/instance')
        for k, (a, b) in enumerate(zip(path, path[1:])):
            ds = bank[f'dep_{k}']; arrs = bank[f'arr_{k}']
            normal = np.unpackbits(bank[f'normal_{k}'], axis=1, count=len(arrs)).astype(bool)
            special = np.unpackbits(bank[f'special_{k}'], axis=1, count=len(arrs)).astype(bool)
            if normal.shape != (len(ds), len(arrs)) or special.shape != normal.shape or np.any(normal & ~special):
                raise ValueError('Unexpected mask shape or inconsistent masks')
            if not (np.all(np.isfinite(ds)) and np.all(np.isfinite(arrs)) and np.all(np.diff(ds)>0) and np.all(np.diff(arrs)>0)):
                raise ValueError('Invalid epochs in GPU bank')
            try:
                labels, n = solve_leg(labels, ds, arrs, normal, special,
                    (dep[k], tof[k], dvs[k]), lambda d,t: udp.compute_transfer(a,b,d,t),
                    udp.dv_threshold_exception, udp.dv_threshold, udp.min_tof, budget, deadline)
            except TimeoutError:
                print('STOP time budget at leg', k+1, 'no new complete record published', flush=True)
                return 0
            calls += n
            if not labels:
                print('STOP no reachable labels at leg', k+1, flush=True)
                return 1
            print(f'LEG {k+1}/{len(path)-1} calls={calls:,} elapsed={time.monotonic()-start:.1f}s '
                  f'arrivals={ {q:round(r,6) for q,(r,_) in sorted(labels.items())} } '
                  f'seed_arrival={dep[k]+tof[k]:.6f}', flush=True)
    candidates = sorted(labels.values(), key=lambda x: sum(x[1][-1]))
    for _, schedule in candidates:
        candidate = {'path': path, 'dep': [x[0] for x in schedule], 'tof': [x[1] for x in schedule]}
        score = sum(schedule[-1])
        if score >= best - 1e-9:
            continue
        check, measured = audit(load_evaluator(args.instance), candidate)
        print('FINAL REPLAY', json.dumps(check), flush=True)
        if not check['strict_valid'] or check['fitness'][0] >= best - 1e-9:
            continue
        args.out.mkdir(parents=True, exist_ok=True)
        target = args.out / f'{args.instance}_gpu_dp_{check["fitness"][0]:.12f}_{uuid4().hex[:10]}.json'
        rows = [[a,b,d,t,v] for a,b,d,t,v in zip(path,path[1:],candidate['dep'],candidate['tof'],measured)]
        record = {'solution':candidate,'path':path,'transfers':rows,'arrival_day':check['fitness'][0],
                  'validation':check,'provenance':{'method':'gpu_screened_fixed_order_dp','bank':str(args.bank)}}
        tmp = target.with_suffix('.tmp'); tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n'); tmp.replace(target)
        print('NEW STRICT RECORD',check['fitness'][0], 'GAIN',best-check['fitness'][0],target,flush=True)
        return 0
    print('DONE no strict improvement; packaged seed unchanged', best, 'calls', calls, flush=True)
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in ('prepare-lambert', 'reconstruct-lambert', 'diagnose-lambert'):
        lambert_cli()
    else:
        raise SystemExit(main())
