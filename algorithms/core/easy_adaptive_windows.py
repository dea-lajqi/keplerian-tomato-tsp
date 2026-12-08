#!/usr/bin/env python3
"""Measure Easy transfer bottlenecks and discover missing continuous events."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, permutations, product
from pathlib import Path
import json
import math
import subprocess
import tempfile
import time

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.stats import qmc

from easy_block_dp import release
from easy_continuous_dp import group_bank
from global_event_easy import geometry
from kttsp_lambert_easy_global import MU, _transfer
from main_submission import audit, load_evaluator, read_record
from pareto_easy import write_json


def emit(*values):
    print(*values, flush=True)


def partitions(matrix):
    _, labels = connected_components(matrix, directed=False)
    return [np.flatnonzero(labels == i).tolist() for i in sorted(set(labels))]


class Profiles:
    """Forward release and backward deadline profiles with exact exception counts."""

    def __init__(self, groups, special, normal):
        self.tables = {}
        for pair, rows in groups.items():
            self.add(pair, rows, special, normal)

    def add(self, pair, rows, special, normal):
        rows = rows[(rows[:, 2] >= 0) & (rows[:, 2] <= special)]
        for extra in (0, 1):
            legs = rows[(rows[:, 2] > normal) == extra]
            if len(legs) == 0:
                continue
            dep, tof, _ = legs.T
            arr = dep + tof
            off_grid = np.flatnonzero((dep * 64 != np.rint(dep * 64)) |
                                      (tof * 64 != np.rint(tof * 64)))
            for i in off_grid:
                arr[i] = release(float(dep[i]), float(tof[i]))
            by_dep = np.argsort(dep, kind="stable")
            by_arr = np.argsort(arr, kind="stable")
            suffix = np.minimum.accumulate(arr[by_dep][::-1])[::-1]
            prefix = np.maximum.accumulate(dep[by_arr])
            self.tables[pair, extra] = dep[by_dep], suffix, arr[by_arr], prefix

    def earliest(self, pair, extra, clock):
        data = self.tables.get((pair, extra))
        if data is None:
            return math.inf
        dep, suffix, _, _ = data
        i = np.searchsorted(dep, clock)
        return float(suffix[i]) if i < len(suffix) else math.inf

    def latest(self, pair, extra, clock):
        data = self.tables.get((pair, extra))
        if data is None:
            return -math.inf
        _, _, arr, prefix = data
        i = np.searchsorted(arr, clock, side="right")
        return float(prefix[i - 1]) if i else -math.inf

    def clocks(self, path, budget, horizon):
        forward = np.full((len(path), budget + 1), np.inf)
        backward = np.full_like(forward, -np.inf)
        forward[0, 0] = 0
        backward[-1, 0] = horizon
        pairs = list(zip(path, path[1:]))
        for i, pair in enumerate(pairs):
            for used in range(budget + 1):
                for extra in range(min(1, budget - used) + 1):
                    if math.isfinite(forward[i, used]):
                        arrival = self.earliest(pair, extra, forward[i, used])
                        forward[i + 1, used + extra] = min(
                            forward[i + 1, used + extra], arrival)
        for i in range(len(pairs) - 1, -1, -1):
            for used in range(budget + 1):
                for extra in range(min(1, budget - used) + 1):
                    if math.isfinite(backward[i + 1, used]):
                        depart = self.latest(pairs[i], extra, backward[i + 1, used])
                        backward[i, used + extra] = max(backward[i, used + extra], depart)
        return forward, backward


def bridge_jobs(path, profiles, budget, target, allowed, min_tof):
    forward, backward = profiles.clocks(path, budget, target)
    for i, (a, b) in enumerate(zip(path, path[1:])):
        for extra in (0, 1):
            if not allowed[extra][a, b]:
                continue
            for used in range(budget - extra + 1):
                lo = forward[i, used]
                hi = max(backward[i + 1, :budget - used - extra + 1])
                if hi - lo < min_tof:
                    continue
                if min(profiles.earliest((a, b), k, lo) for k in range(extra + 1)) > hi:
                    yield a, b, extra, float(lo), float(hi)


@dataclass(frozen=True)
class Window:
    a: int
    b: int
    extra: int
    lo: float
    hi: float
    flight: float
    mode: str
    dep_end: float | None = None


def select_windows(routes, profiles, allowed, budget, horizon, min_tof, mode):
    windows = {}

    def add(a, b, extra, lo, hi, flight):
        lo, hi = max(0., float(lo)), min(horizon, float(hi))
        if hi - lo < min_tof:
            return
        key = (a, b, extra, round(lo, 4), round(hi, 4), round(flight, 4))
        windows.setdefault(key, Window(a, b, extra, lo, hi, min(flight, hi - lo), mode))

    for path in routes:
        if mode == "bridge":
            for target in (110., 105., horizon):
                if target <= horizon:
                    for a, b, extra, lo, hi in bridge_jobs(path, profiles, budget, target,
                                                           allowed, min_tof):
                        add(a, b, extra, lo, hi, hi - lo)
            continue
        forward, backward = profiles.clocks(path, budget, horizon)
        # Probe both allocation sides. Allow a short deficit so successive
        # passes can repair adjacent or separated windows together.
        for i, (a, b) in enumerate(zip(path, path[1:])):
            for extra in (0, 1):
                if not allowed[extra][a, b]:
                    continue
                for used, lo in enumerate(forward[i, :budget - extra + 1]):
                    hi = max(backward[i + 1, :budget - used - extra + 1])
                    if not math.isfinite(lo) or not math.isfinite(hi) or hi < lo - 1.5:
                        continue
                    arrival = min(profiles.earliest((a, b), k, lo) for k in range(extra + 1))
                    latest = max(profiles.latest((a, b), k, hi) for k in range(extra + 1))
                    if math.isfinite(arrival):
                        add(a, b, extra, lo - .35, arrival + .15, arrival - lo + .5)
                    if math.isfinite(latest):
                        add(a, b, extra, latest - .15, hi + .35, hi - latest + .5)
                    if not math.isfinite(arrival) or arrival > hi + .2:
                        add(a, b, extra, lo - .2, hi + .7, hi - lo + .9)
    return list(windows.values())


def phase_anchors(bank, job, cap, min_tof):
    rows = bank.get((job.a, job.b), np.empty((0, 3)))
    dep, tof, dv = rows.T
    latest = job.hi if job.dep_end is None else job.dep_end
    nearby = ((dep >= job.lo - .18) & (dep <= latest + .18) & (dep + tof <= job.hi + .18) &
              (tof <= job.flight + .15) & (dv <= cap))
    candidates = rows[nearby]
    if len(candidates) == 0:
        return []
    arrival = candidates[:, 0] + candidates[:, 1]
    choices = np.r_[np.argsort(arrival)[:32], np.argsort(-candidates[:, 0])[:32],
                    np.argsort(candidates[:, 2])[:24]]
    return [(min(latest, max(job.lo, float(d))), max(min_tof, float(t)))
            for d, t, _ in candidates[choices]]


def init_worker():
    global WORKER_UDP
    WORKER_UDP = load_evaluator("easy")


def branch_cost(udp, a, b, d, tof):
    """Independent scalar impulse calculation over both PyKEP branch lists."""
    import pykep

    r1, v1 = udp.tomatoes[a].eph(d)
    r2, v2 = udp.tomatoes[b].eph(d + tof)
    result = math.inf
    for cw in (False, True):
        try:
            arc = pykep.lambert_problem(r1, r2, tof * pykep.DAY2SEC, MU, cw, udp.max_revs)
        except (ValueError, RuntimeError, OverflowError):
            continue
        result = min(result, min(math.dist(x, v1) + math.dist(y, v2)
                                 for x, y in zip(arc.get_v1(), arc.get_v2())))
    return result


def discover_window(job, anchors, samples, starts, rng_seed):
    udp = WORKER_UDP
    cap = (udp.dv_threshold_exception if job.extra else udp.dv_threshold) - .0002
    min_tof = udp.min_tof
    cache = {}
    accepted = {}
    latest = job.hi - min_tof if job.dep_end is None else min(job.dep_end, job.hi - min_tof)

    def cost(point):
        d, tof = map(float, point)
        key = (d, tof)
        if key not in cache:
            cache[key] = branch_cost(udp, job.a, job.b, d, tof)
        return min(cache[key], 1e6)

    def offer(point):
        d, tof = map(float, point)
        if job.lo <= d <= latest and min_tof <= tof <= job.flight and release(d, tof) <= job.hi:
            dv = cost((d, tof))
            if dv <= cap:
                accepted[d, tof] = dv

    def from_square(x):
        d = job.lo + float(x[0]) * (latest - job.lo)
        return d, min_tof + float(x[1]) * (min(job.flight, job.hi - d) - min_tof)

    # These starts do not depend on a nominated grid event. Stretch short
    # flights explicitly, since uniform flight samples undersample that band.
    net = qmc.Sobol(d=2, scramble=True, seed=rng_seed)
    square = net.random_base2(samples)
    points = [from_square(x) for x in square]
    points.extend(from_square((x, y * y * y)) for x, y in square[:len(square) // 4])
    points.extend((job.lo, from_square((0., x))[1]) for x in np.linspace(0., 1., 17))
    points.extend(anchors)
    ranked = sorted((cost((d, tof)), d, tof) for d, tof in set(points)
                    if job.lo <= d <= latest and d + tof <= job.hi and min_tof <= tof <= job.flight)
    chosen = []
    for dv, d, tof in ranked:
        if dv <= cap:
            offer((d, tof))
        if len(chosen) < starts and all(abs(d - x) > .075 or abs(tof - y) > .09
                                       for x, y in chosen):
            chosen.append((d, tof))
    # Optimize minimum delta-V first. Feasible basins then get extrema in
    # both clock directions, under the strict transfer and timing caps.
    for d, tof in chosen:
        dlo, dhi = max(job.lo, d - .16), min(latest, d + .16)
        tlo, thi = max(min_tof, tof - .25), min(job.flight, tof + .25)
        bounds = ((dlo, dhi), (tlo, thi))

        def score(x):
            return cost(x) + 1e5 * max(0., float(x.sum()) - job.hi)

        fit = minimize(score, (d, tof), bounds=bounds, method="Powell",
                       options={"maxfev": 150, "xtol": 2e-6, "ftol": 1e-9})
        offer(fit.x)
    earliest = sorted(accepted, key=lambda q: (sum(q), -q[0]))
    latest_points = sorted(accepted, key=lambda q: (-q[0], sum(q)))
    for direction, seeds in (("early", earliest), ("late", latest_points)):
        if not seeds:
            continue
        d, tof = seeds[0]
        bounds = ((max(job.lo, d - .2), min(latest, d + .2)),
                  (max(min_tof, tof - .25), min(job.flight, tof + .25)))
        constraints = ({"type": "ineq", "fun": lambda x: (cap - cost(x)) / 100.},
                       {"type": "ineq", "fun": lambda x: job.hi - 1e-10 - x.sum()})
        objective = np.ones(2) if direction == "early" else np.array([-1., 0.])
        fit = minimize(lambda x: float(objective @ x), (d, tof), jac=lambda x: objective,
                       bounds=bounds, constraints=constraints, method="SLSQP",
                       options={"maxiter": 35, "ftol": 1e-10})
        offer(fit.x)
    rows = [(job.a, job.b, d, tof, dv) for (d, tof), dv in accepted.items()]
    best = min(((v, d, t) for (d, t), v in cache.items()
                if job.lo <= d <= latest and t >= min_tof and d + t <= job.hi), default=None)
    return rows, best, len(cache)


def run_discovery(args, udp, groups, seed, profiles, allowed, routes, horizon, windows=None):
    from uuid import uuid4

    if windows is None:
        windows = select_windows(routes, profiles, allowed, udp.n_dv_exception,
                                 horizon, udp.min_tof, args.mode)
    rng = np.random.default_rng(args.rng_seed)
    if len(windows) > args.jobs:
        indices = np.sort(rng.choice(len(windows), args.jobs, replace=False))
        windows = [windows[i] for i in indices]
    args.out.mkdir(parents=True, exist_ok=True)
    run = args.out / f"adaptive-{args.mode}-{uuid4().hex[:8]}"
    run.mkdir()
    emit("WINDOW RUN", run, "jobs", len(windows), "workers", args.workers,
         "incumbent", horizon, "seed_order", seed["path"])
    start = time.monotonic()
    known = profiles
    deadline = start + args.seconds
    with (run / "windows.jsonl").open("x") as log, ProcessPoolExecutor(
            max_workers=args.workers, initializer=init_worker) as pool:
        batch_size = max(48, args.workers * (24 if args.mode == "atlas" else 4))
        for offset in range(args.start_job, len(windows), batch_size):
            if time.monotonic() >= deadline:
                break
            jobs = windows[offset:offset + batch_size]
            futures = []
            for index, job in enumerate(jobs, offset):
                cap = udp.dv_threshold_exception if job.extra else udp.dv_threshold
                anchors = phase_anchors(groups, job, cap, udp.min_tof)
                futures.append(pool.submit(discover_window, job, anchors, args.samples,
                                           args.starts, args.rng_seed + index))
            accepted, improvements = set(), set()
            useful = subgrid = calls = 0
            for job, future in zip(jobs, futures):
                rows, minimum, evaluations = future.result()
                calls += evaluations
                added = 0
                for a, b, d, tof, _ in rows:
                    dv = float(udp.compute_transfer(a, b, d, tof))
                    cap = udp.dv_threshold_exception if job.extra else udp.dv_threshold
                    if not 0 <= dv <= cap:
                        continue
                    row = (a, b, d, tof, dv)
                    accepted.add(row)
                    k = int(dv > udp.dv_threshold)
                    z = min(known.earliest((a, b), kk, d) for kk in range(k + 1))
                    if release(d, tof) < z:
                        improvements.add(row)
                        added += 1
                        subgrid += tof < 1 / 64
                useful += added
                if minimum is not None and not math.isfinite(minimum[0]):
                    minimum = None
                log.write(json.dumps({"window": vars(job), "minimum_dv_point": minimum,
                                      "candidates": len(rows), "improves_grid": added,
                                      "evaluations": evaluations}, allow_nan=False) + "\n")
            log.flush()
            if accepted:
                np.savez_compressed(run / f"verified-{offset:05d}.npz",
                                    events=np.array(sorted(accepted)), instance="easy")
            if improvements:
                frontier = []
                first = {}
                for row in sorted(improvements, key=lambda q: (q[0], q[1], -q[2], q[2]+q[3])):
                    a, b, d, t, dv = row
                    key = (a, b, dv > udp.dv_threshold)
                    arrival = release(d, t)
                    if arrival < first.get(key, math.inf):
                        first[key] = arrival
                        frontier.append(row)
                destination = run / f"events-{offset:05d}.npz"
                temporary = run / f"events-{offset:05d}.tmp.npz"
                np.savez_compressed(temporary, events=np.array(frontier), instance="easy")
                temporary.rename(destination)
            emit("WINDOW BATCH", offset + len(jobs), "/", len(windows), "calls", calls,
                 "valid", len(accepted), "improves_grid", useful, "subgrid_flight", subgrid,
                 "seconds", round(time.monotonic() - start, 2))
    emit("WINDOW COMPLETE", run)


def atlas_windows(udp, allowed, profiles, horizon, step, mode, max_flight):
    windows = []
    extra = int(mode != "normal")
    axis = udp.tomato_orbital_parameters[:, 0]
    for i, j in np.argwhere(allowed[extra]):
        pair = (int(i), int(j))
        if mode == "missing" and any((pair, k) in profiles.tables for k in (0, 1)):
            continue
        if mode == "crossings" and max(axis[i], axis[j]) < 2 * min(axis[i], axis[j]):
            continue
        if mode == "core" and min(axis[i], axis[j]) < 2 * axis.min():
            continue
        for lo in np.arange(0., horizon - udp.min_tof, step):
            last = min(lo + step, horizon - udp.min_tof)
            hi = min(horizon, min(profiles.earliest(pair, k, last) for k in range(extra + 1)))
            if hi - lo >= udp.min_tof:
                windows.append(Window(*pair, extra, float(lo), float(hi),
                                      min(hi - lo, max_flight), "atlas", float(last)))
    return windows


def global_windows(args, udp, data, extras, allowed, profiles, target):
    from easy_exact_global import CPP, make_tables, write_sparse

    n = udp.n_tomatoes
    all_mask = (1 << n) - 1
    budget = udp.n_dv_exception
    min_tof = udp.min_tof
    dtype = np.dtype([("mask", "<u8"), ("parent", "<u4"), ("time", "<u4"),
                      ("node", "u1"), ("count", "u1")], align=True)
    with tempfile.TemporaryDirectory(prefix="easy-global-profiles-") as temp:
        work = Path(temp)
        source, binary = work / "search.cpp", work / "search"
        source.write_text(CPP)
        subprocess.run(["g++", "-O3", "-std=c++17", str(source), "-o", str(binary)], check=True)
        permissions = work / "geometry"
        np.array([[sum(1 << int(b) for b in np.flatnonzero(row)) for row in matrix]
                  for matrix in allowed], dtype="<u8").tofile(permissions)
        counts = []
        profiles_data = []
        for reverse in (False, True):
            ep, table, _ = make_tables(data, extras, n, udp.dv_threshold,
                                       udp.dv_threshold_exception, min_tof, target,
                                       reverse=reverse, sparse=True)
            file, epochs = work / "lookup", work / "epochs"
            write_sparse(table, file, n)
            del table
            (target - ep[::-1] if reverse else ep).tofile(epochs)
            output = work / ("backward" if reverse else "forward")
            call = subprocess.run(
                [str(binary), str(file), str(epochs), str(n), str(len(ep)), str(budget),
                 str(min(90, args.seconds)), str(args.profile_states), str(output),
                 str(n - args.min_fragment), str(args.profile_margin), str(permissions), "sparse"],
                capture_output=True, text=True, check=True)
            layers = [n]
            for line in call.stderr.splitlines():
                fields = line.split()
                if fields[0] == "LAYER":
                    layers.append(int(fields[3]))
                elif fields[0] == "GLOBAL":
                    emit("GLOBAL PROFILES", "backward" if reverse else "forward", target,
                         fields[1], "states", sum(layers), "deepest", len(layers),
                         "engine_seconds", fields[-1])
            # The first layer can omit a start on a disconnected projected
            # graph. Infer its actual size from the binary headerless dump.
            rows = np.memmap(output, dtype=dtype, mode="r")
            layers[0] = len(rows) - sum(layers[1:])
            cuts = np.r_[0, np.cumsum(layers)]
            profiles_data.append(rows)
            counts.append(cuts)
        forward, backward = profiles_data
        left_cuts, right_cuts = counts
        windows = {}
        total = 0
        for depth in range(args.min_fragment, len(left_cuts)):
            other = n - depth
            if other < args.min_fragment or other >= len(right_cuts):
                continue
            left = forward[left_cuts[depth - 1]:left_cuts[depth]]
            right = backward[right_cuts[other - 1]:right_cuts[other]]
            right = np.sort(right, order="mask")
            complement = np.uint64(all_mask) ^ left["mask"]
            starts = np.searchsorted(right["mask"], complement)
            ends = np.searchsorted(right["mask"], complement, side="right")
            layer_windows = 0
            for i in np.flatnonzero(ends > starts):
                a, e = int(left[i]["node"]), int(left[i]["count"])
                lo = float(ep[left[i]["time"]])
                for row in right[starts[i]:ends[i]]:
                    spare = budget - e - int(row["count"])
                    if spare < 0:
                        continue
                    b, extra = int(row["node"]), min(1, spare)
                    hi = float(ep[len(ep) - 1 - row["time"]])
                    if hi - lo < min_tof or not allowed[extra][a, b]:
                        continue
                    if min(profiles.earliest((a, b), k, lo) for k in range(extra + 1)) <= hi:
                        continue
                    key = (a, b, extra, int(lo * 8), int(hi * 8))
                    job = Window(a, b, extra, lo, hi, hi - lo, "global")
                    old = windows.get(key)
                    if old is None or job.flight > old.flight:
                        windows[key] = job
                    layer_windows += 1
            total += layer_windows
            if layer_windows:
                emit("GLOBAL SEAMS", depth, other, layer_windows)
        emit("GLOBAL SEAM TOTAL", total, "distinct_windows", len(windows),
             "pairs", len({(job.a, job.b) for job in windows.values()}))
    return list(windows.values())


def march_order(path, groups, profiles, allowed, horizon, samples, starts, rng_seed, backwards):
    udp = WORKER_UDP
    budget = udp.n_dv_exception
    pairs = list(zip(path, path[1:]))
    states = {0: (horizon if backwards else 0., [])}
    archive = set()
    calls = 0
    diagnostics = []
    for i, (a, b) in enumerate(reversed(pairs) if backwards else pairs):
        next_states = {}
        for used, (clock, history) in sorted(states.items()):
            for extra in range(min(1, budget - used) + 1):
                if not allowed[extra][a, b]:
                    continue
                cap = udp.dv_threshold_exception if extra else udp.dv_threshold
                edge = (a, b)
                if backwards:
                    bound = max(profiles.latest(edge, k, clock) for k in range(extra + 1))
                    lo, hi = max(0., clock - 12.1, bound), clock
                else:
                    bound = min(profiles.earliest(edge, k, clock) for k in range(extra + 1))
                    lo, hi = clock, min(horizon, clock + 12.1, bound)
                if hi - lo < udp.min_tof:
                    continue
                job = Window(a, b, extra, lo, hi, hi - lo, "march")
                anchors = phase_anchors(groups, job, cap, udp.min_tof)
                new, minimum, count = discover_window(job, anchors, samples, starts,
                                                      rng_seed + 16 * i + 2 * used + extra)
                calls += count
                archive.update(new)
                if minimum is not None and math.isfinite(minimum[0]):
                    diagnostics.append((i, used, vars(job), minimum))
                # Grid witnesses preserve exact fallback if the new local
                # searches fail, including witnesses against the exact cap.
                rows = groups.get(edge, np.empty((0, 3)))
                clock_filter = rows[:, 0] + rows[:, 1] <= clock if backwards else rows[:, 0] >= clock
                ends = rows[:, 0] + rows[:, 1]
                for k in range(extra + 1):
                    indices = np.flatnonzero(clock_filter & ((rows[:, 2] > udp.dv_threshold) == k))
                    if len(indices):
                        j = indices[np.argmax(rows[indices, 0]) if backwards else np.argmin(ends[indices])]
                        d, t, dv = map(float, rows[j])
                        if not backwards or release(d, t) <= clock:
                            new.append((a, b, d, t, dv))
                for row in new:
                    _, _, d, t, dv = row
                    key = used + int(dv > udp.dv_threshold)
                    nxt = d if backwards else release(d, t)
                    rank = -nxt if backwards else nxt
                    old = next_states.get(key)
                    if old is None or rank < old[0]:
                        next_states[key] = (rank, nxt, row, history)
        states = {}
        best_rank = math.inf
        for key, (rank, nxt, row, history) in sorted(next_states.items()):
            if rank < best_rank:
                best_rank = rank
                states[key] = nxt, history + [row]
        if not states:
            return i, calls, [], archive, diagnostics
    schedules = [list(reversed(rows)) if backwards else rows for _, rows in states.values()]
    return len(pairs), calls, schedules, archive, diagnostics


def run_marches(args, udp, groups, profiles, allowed, routes, horizon):
    from uuid import uuid4

    # Processes inherit the read-only bank and lookup arrays on Linux. Only
    # route orders cross the process boundary.
    global MARCH_GROUPS, MARCH_PROFILES, MARCH_ALLOWED
    MARCH_GROUPS, MARCH_PROFILES, MARCH_ALLOWED = groups, profiles, allowed
    args.out.mkdir(parents=True, exist_ok=True)
    run = args.out / f"adaptive-march-{uuid4().hex[:8]}"
    run.mkdir()
    emit("MARCH RUN", run, "routes", len(routes), "workers", args.workers)
    best = horizon
    start = time.monotonic()
    tasks = [(i, path, backwards) for backwards in (False, True) for i, path in enumerate(routes)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for offset in range(0, len(tasks), args.workers):
            if time.monotonic() - start >= args.seconds:
                break
            batch = tasks[offset:offset + args.workers]
            pending = [pool.submit(march_worker, path, horizon, args.samples,
                                   args.starts, args.rng_seed + i * 10000, back)
                       for i, path, back in batch]
            for (i, path, back), future in zip(batch, pending):
                depth, calls, schedules, archive, diagnostics = future.result()
                stem = f"{i:03d}-{'by-deadline' if back else 'by-release'}"
                emit("MARCH", stem, "depth", depth, "calls", calls, "points", len(archive),
                     "finishes", [rows[-1][2] + rows[-1][3] for rows in schedules],
                     "seconds", round(time.monotonic() - start, 2))
                (run / f"diagnostic-{stem}.json").write_text(json.dumps(diagnostics, allow_nan=False))
                verified = []
                for a, b, d, t, _ in sorted(archive):
                    dv = float(udp.compute_transfer(a, b, d, t))
                    if 0 <= dv <= udp.dv_threshold_exception:
                        verified.append((a, b, d, t, dv))
                if verified:
                    np.savez_compressed(run / f"verified-{stem}.npz", events=np.array(verified))
                for rows in schedules:
                    sol = {"path": list(path), "dep": [row[2] for row in rows],
                           "tof": [row[3] for row in rows]}
                    report, dvs = audit(udp, sol)
                    score = report["fitness"][0]
                    if report["strict_valid"] and independent_schedule(udp, sol) and score < best:
                        best = score
                        name = f"easy_adaptive_{score:.12f}_{uuid4().hex[:8]}.json"
                        write_json(args.out / name,
                                   {"solution": sol, "arrival_day": score, "validation": report,
                                    "transfers": [list(row[:4]) + [dv] for row, dv in zip(rows, dvs)]})
                        emit("NEW STRICT RECORD", best, args.out / name)
                    elif not report["strict_valid"]:
                        write_json(run / f"invalid-{stem}-{uuid4().hex[:8]}.json",
                                   {"solution": sol, "validation": report})
    emit("MARCH COMPLETE", run, "best", best)


def march_worker(path, horizon, samples, starts, rng_seed, backwards):
    return march_order(path, MARCH_GROUPS, MARCH_PROFILES, MARCH_ALLOWED,
                       horizon, samples, starts, rng_seed, backwards)


def relocation_orders(routes, allowed, profiles, target, fast):
    """Move the interior triplet and reconnect up to three outer fragments."""
    normal, special = allowed
    components = sorted(partitions(normal), key=len)
    if [len(group) for group in components] != [3, 3, 3, 40]:
        raise ValueError("This relocation experiment requires Easy's observed components")
    triplets, core = components[:3], set(components[3])
    a, b, d, t, _ = fast
    gate = (int(a), int(b))
    departure, due = float(d), release(float(d), float(t))
    spines = set()
    for path in routes:
        spine = tuple(node for node in path if node in core)
        spines.update((spine, spine[::-1]))
    reconnected = set(spines)
    for spine in spines:
        for i, j in combinations(range(1, len(spine)), 2):
            pieces = (spine[:i], spine[i:j], spine[j:])
            for order in permutations(pieces):
                for senses in product((False, True), repeat=3):
                    left, middle, right = tuple(part[::-1] if flip else part
                                                for part, flip in zip(order, senses))
                    bad = sum(not normal[x, y] and (x, y) != gate
                              for x, y in ((left[-1], middle[0]), (middle[-1], right[0])))
                    if bad <= 1:
                        reconnected.add(left + middle + right)
    @lru_cache(maxsize=70000)
    def forward(path):
        if len(path) == 1:
            return 0.
        edge = path[-2:]
        k = int(not normal[edge])
        clock = forward(path[:-1])
        return min(profiles.earliest(edge, q, clock) for q in range(k + 1))

    @lru_cache(maxsize=70000)
    def backward(path):
        if len(path) == 1:
            return target
        edge = path[:2]
        k = int(not normal[edge])
        clock = backward(path[1:])
        return max(profiles.latest(edge, q, clock) for q in range(k + 1))

    choices = [tuple(order for order in permutations(group)
                     if all(normal[a,b] for a,b in zip(order,order[1:]))) for group in triplets]
    ranked = []
    useful_spines = total = 0
    for spine in sorted(reconnected):
        pairs = list(zip(spine, spine[1:]))
        if gate not in pairs:
            continue
        gaps = [i for i, edge in enumerate(pairs) if edge != gate and not normal[edge]]
        if len(gaps) > 1:
            continue
        useful_spines += 1
        cuts = gaps or [i for i, edge in enumerate(pairs) if edge != gate]
        for i in cuts:
            for head, middle, tail in permutations(choices):
                for x, y, z in product(head, middle, tail):
                    if not (special[x[-1], spine[0]] and special[spine[i], y[0]]
                            and special[y[-1], spine[i + 1]] and special[spine[-1], z[0]]):
                        continue
                    path = x + spine[:i + 1] + y + spine[i + 1:] + z
                    join = path.index(gate[0])
                    lo, hi = forward(path[:join + 1]), backward(path[join + 1:])
                    early, late = max(0., lo - departure), max(0., due - hi)
                    ranked.append((early + late, early, late, path))
                    total += 1
    emit("RELOCATION", "reconnections", len(reconnected), "spines_with_fast_edge", useful_spines,
         "allowed_layouts", total)
    ranked.sort()
    families = {}
    for score, early, late, path in ranked:
        layout = tuple(node if node in core else next(i - 3 for i, group in enumerate(triplets)
                                                      if node in group) for node in path)
        if path not in routes:
            families.setdefault(layout, (score, early, late, path))
    for total, early, late, path in list(families.values())[:12]:
        emit("RELOCATION CLOCK", total, "prefix_delay", early, "suffix_deficit", late, "path", path)
    emit("RELOCATION FAMILIES", len(families))
    return [path for _, _, _, path in families.values()]


def independent_schedule(udp, sol):
    path, dep, tof = (sol[key] for key in ("path", "dep", "tof"))
    if sorted(path) != list(range(udp.n_tomatoes)):
        return False
    if any(d < 0 or f < udp.min_tof or d + f > udp.max_time for d, f in zip(dep, tof)):
        return False
    if any(release(d, f) > nxt for d, f, nxt in zip(dep, tof, dep[1:])):
        return False
    costs = [branch_cost(udp, a, b, d, t) for a, b, d, t in zip(path, path[1:], dep, tof)]
    return (all(0 <= dv <= udp.dv_threshold_exception for dv in costs) and
            sum(dv > udp.dv_threshold for dv in costs) <= udp.n_dv_exception)


def audit_nominations(udp, raw, compact, args):
    import pykep
    from easy_compact_global_bank import verified_frontier

    rng = np.random.default_rng(args.rng_seed)
    caps = (udp.dv_threshold, udp.dv_threshold_exception)
    picks = rng.integers(len(raw), size=args.audit_samples)
    worst = 0.
    unresolved = changed = disagreements = 0
    for a, b, d, t, _ in raw[picks]:
        a, b = int(a), int(b)
        r1, v1 = udp.tomatoes[a].eph(float(d))
        r2, v2 = udp.tomatoes[b].eph(float(d + t))
        branches = []
        for cw in (False, True):
            try:
                arc = pykep.lambert_problem(r1, r2, float(t) * pykep.DAY2SEC, MU, cw, udp.max_revs)
                branches.append(len(arc.get_v1()))
            except (ValueError, RuntimeError):
                branches.append(0)
        true = float(udp.compute_transfer(a, b, float(d), float(t)))
        approx, pro, retro, _ = _transfer((*r1, *v1), (*r2, *v2), float(t)*pykep.DAY2SEC,
                                          udp.max_revs, math.inf)
        if not math.isfinite(approx):
            unresolved += 1
            continue
        worst = max(worst, abs(true - approx))
        changed += [pro, retro] != branches
        disagreements += any(bool(true <= cap) != bool(approx <= cap) for cap in caps)
    emit("LAMBERT CPU CONTROL", len(picks), "max_error_m_s", worst, "unresolved", unresolved,
         "branch_count_differences", changed, "cap_differences", disagreements)
    for a, b in ((24, 6), (3, 33), (37, 30), (14, 32), (34, 23)):
        selected = raw[(raw[:, 0] == a) & (raw[:, 1] == b)].copy()
        if not len(selected):
            continue
        rows = selected[selected[:, 2] + selected[:, 3] <= 111.75]
        evaluator = lambda _, __, d, t: udp.compute_transfer(a, b, float(d), float(t))
        frontier, calls, rejected = verified_frontier(rows, evaluator)
        replay = rows.copy()
        replay[:, 4] = [evaluator(*row[:4]) for row in replay]
        changes = []
        for cap in caps:
            clocks = np.arange(7153) / 64
            tables = []
            for source in (replay[:, 2:5], frontier[:, 2:5], compact[a, b]):
                dep, tof, dv = source.T
                valid = (0 <= dv) & (dv <= cap)
                table = np.full(len(clocks), np.inf)
                np.minimum.at(table, (dep[valid] * 64).astype(int), (dep + tof)[valid])
                tables.append(np.minimum.accumulate(table[::-1])[::-1])
            changes.append((int(np.count_nonzero(tables[0] != tables[1])),
                            int(np.count_nonzero(tables[0] != tables[2]))))
        emit("COMPACTION CPU CONTROL", a, b, len(rows), "frontier_calls", calls,
             "rejected_witnesses", rejected, "clock_differences_by_cap", changes)


def controls(udp, seed, dvs, groups, allowed, proposals, targets):
    n = udp.n_tomatoes
    matrices = [np.zeros((n, n), dtype=bool) for _ in range(2)]
    for pair, rows in groups.items():
        for matrix, cap in zip(matrices, (udp.dv_threshold, udp.dv_threshold_exception)):
            matrix[pair] = np.any(rows[:, 2] <= cap)
    for name, matrix in zip(("normal", "any"), matrices):
        emit("BANK GRAPH", name, "arcs", int(matrix.sum()), "components", partitions(matrix))
    emit("RELAXED GEOMETRY", [int(matrix.sum()) for matrix in allowed],
         "normal_components", partitions(allowed[0]),
         "missing_normal_arcs", np.argwhere(allowed[0] & ~matrices[0]).tolist())
    p, d, t = (seed[x] for x in ("path", "dep", "tof"))
    gaps = [(0 if i == 0 else d[i - 1] + t[i - 1], d[i]) for i in range(len(d))]
    emit("SEED DAYS", "flight", sum(t), "wait", sum(y - x for x, y in gaps))
    for i, (a, b, w, tof, dv) in enumerate(zip(p, p[1:], gaps, t, dvs)):
        emit("SEED LEG", i, a, b, "dep", round(d[i], 6), "wait", round(w[1] - w[0], 6),
             "tof", round(tof, 6), "dv", round(dv, 6))
    profiles = Profiles(groups, udp.dv_threshold_exception, udp.dv_threshold)
    routes = list(dict.fromkeys(tuple(s["path"]) for s in (seed, *proposals)))
    for ri, path in enumerate(routes):
        for target in targets:
            forward, backward = profiles.clocks(path, udp.n_dv_exception, target)
            best = [(e, round(t, 6)) for e, t in enumerate(forward[-1]) if np.isfinite(t)]
            allocated = np.add.outer(np.arange(udp.n_dv_exception + 1),
                                     np.arange(udp.n_dv_exception + 1)) <= udp.n_dv_exception
            known_joins = np.any((forward[:, :, None] <= backward[:, None, :]) & allocated,
                                 axis=(1, 2))
            holes = Counter()
            for i, pair in enumerate(zip(path, path[1:])):
                for e in range(udp.n_dv_exception + 1):
                    lo = forward[i, e]
                    for f in range(udp.n_dv_exception - e + 1):
                        hi = backward[i + 1, f]
                        if hi - lo >= udp.min_tof and allowed[min(1, udp.n_dv_exception - e - f)][pair]:
                            holes[i, *pair, min(1, udp.n_dv_exception - e - f)] += 1
            emit("PROFILE", ri, target, "known_finish_by_exceptions", best,
                 "budget_compatible_clocks", int(known_joins.sum()),
                 "one_leg_time_windows_by_position_and_cap", list(holes))
            if ri == 0:
                emit("SEED CLOCKS", target, [
                    (i, int(node), [(e, round(float(v), 5)) for e, v in enumerate(left) if np.isfinite(v)],
                     [(e, round(float(v), 5)) for e, v in enumerate(right) if np.isfinite(v)])
                    for i, (node, left, right) in enumerate(zip(path, forward, backward))
                ])
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--raw-bank", type=Path)
    parser.add_argument("--audit-samples", type=int, default=0)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--mode", choices=("diagnose", "bridge", "phase", "march", "global", "atlas",
                                          "relocate"),
                        default="diagnose")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    parser.add_argument("--jobs", type=int, default=600)
    parser.add_argument("--start-job", type=int, default=0,
                        help="Resume discovery after a completed job count shown in its log.")
    parser.add_argument("--samples", type=int, choices=range(4, 13), default=8,
                        help="Use 2**samples independent Sobol starts before local refinement")
    parser.add_argument("--starts", type=int, default=10)
    parser.add_argument("--rng-seed", type=int, default=42)
    parser.add_argument("--augmentation", action="append", type=Path, default=[])
    parser.add_argument("--augmentation-dir", action="append", type=Path, default=[])
    parser.add_argument("--target", type=float, default=110.)
    parser.add_argument("--profile-margin", type=float, default=8.)
    parser.add_argument("--profile-states", type=int, default=3500000)
    parser.add_argument("--min-fragment", type=int, default=5)
    parser.add_argument("--atlas-step", type=float, default=.875)
    parser.add_argument("--atlas-class", choices=("normal", "exception", "missing", "crossings", "core"),
                        default="normal")
    parser.add_argument("--atlas-max-flight", type=float, default=14.)
    parser.add_argument("--relocate-seam", type=Path)
    parser.add_argument("--relocate-routes", type=int, default=8)
    args = parser.parse_args()
    if args.mode != "diagnose" and (args.out is None or min(args.jobs, args.starts, args.seconds) <= 0
                                    or args.start_job < 0):
        parser.error("Discovery requires --out and positive --jobs, --starts and --seconds")
    start = time.monotonic()
    udp = load_evaluator("easy")
    _, seed, _ = read_record("easy", args.seed)
    report, dvs = audit(udp, seed)
    if not report["strict_valid"]:
        raise ValueError("Expected a strict Easy seed")
    proposals = [row["proposal"] for row in json.loads(args.proposals.read_text())]
    with np.load(args.bank, allow_pickle=False) as bank:
        data = bank["events"]
        emit("COMPACT FORMAT", bank.files, data.shape, str(data.dtype),
             {k: bank[k].item() for k in ("instance", "schema", "seed_sha256", "verification")})
    groups = group_bank(data, udp.n_tomatoes)
    if args.raw_bank:
        with np.load(args.raw_bank, allow_pickle=False) as bank:
            raw = bank["events"]
            emit("RAW FORMAT", bank.files, raw.shape, str(raw.dtype),
                 {k: bank[k].item() for k in ("instance", "schema", "seed_sha256", "verification")})
            if "reports" in bank.files:
                emit("GPU REPORTS", str(bank["reports"]))
            emit("RAW TOF", float(raw[:, 3].min()), float(raw[:, 3].max()),
                 "off_coarse_departure", int(np.count_nonzero((raw[:, 2] * 64) % 2)))
            if args.audit_samples > 0:
                audit_nominations(udp, raw, groups, args)
            del raw
    allowed, _ = geometry(udp, MU)
    if args.mode == "diagnose":
        controls(udp, seed, dvs, groups, allowed, proposals, (110., 105., report["fitness"][0]))
    else:
        extras = [[a, b, d, t, v] for a, b, d, t, v in
                  zip(seed["path"], seed["path"][1:], seed["dep"], seed["tof"], dvs)]
        added = [np.array(extras)]
        files = args.augmentation + [path for directory in args.augmentation_dir
                                     for path in sorted(directory.glob("events-*.npz"))]
        for path in files:
            with np.load(path, allow_pickle=False) as bank:
                added.append(bank["events"])
        added_groups = group_bank(np.concatenate(added), udp.n_tomatoes)
        for pair, rows in added_groups.items():
            groups[pair] = np.concatenate((groups.get(pair, np.empty((0, 3))), rows))
        bank_profiles = Profiles(groups, udp.dv_threshold_exception, udp.dv_threshold)
        orders = list(dict.fromkeys(tuple(record["path"]) for record in (seed, *proposals)))
        if args.mode == "atlas":
            if (not math.isfinite(args.atlas_step) or args.atlas_step <= 0 or
                not math.isfinite(args.atlas_max_flight) or args.atlas_max_flight < udp.min_tof):
                parser.error("Atlas step and maximum flight must be finite and in range")
            horizon = report["fitness"][0]
            windows = atlas_windows(udp, allowed, bank_profiles, horizon, args.atlas_step,
                                    args.atlas_class, args.atlas_max_flight)
            run_discovery(args, udp, groups, seed, bank_profiles, allowed, orders, horizon, windows)
        elif args.mode == "global":
            if not (0 < args.target <= report["fitness"][0] and 1 <= args.min_fragment < 25
                    and args.profile_margin >= 0 and args.profile_states > 49):
                parser.error("Invalid global profile target, fragment size, margin or state budget")
            windows = global_windows(args, udp, data, added_groups, allowed, bank_profiles, args.target)
            run_discovery(args, udp, groups, seed, bank_profiles, allowed, orders,
                          args.target, windows)
        elif args.mode == "relocate":
            if args.relocate_seam is None or args.relocate_routes <= 0:
                parser.error("Relocation requires --relocate-seam and a positive route count")
            with np.load(args.relocate_seam, allow_pickle=False) as bank:
                fast = bank["events"][0]
            new_orders = relocation_orders(orders, allowed, bank_profiles, args.target, fast)
            if new_orders:
                run_marches(args, udp, groups, bank_profiles, allowed,
                            new_orders[:args.relocate_routes], report["fitness"][0])
        elif args.mode == "march":
            run_marches(args, udp, groups, bank_profiles, allowed, orders, report["fitness"][0])
        else:
            run_discovery(args, udp, groups, seed, bank_profiles, allowed, orders, report["fitness"][0])
    emit("DONE", round(time.monotonic() - start, 3))


if __name__ == "__main__":
    main()
