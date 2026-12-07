#!/usr/bin/env python3
"""Join exact Easy clock profiles through two jointly repaired transfers."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import combinations, permutations
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
from uuid import uuid4

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, differential_evolution, minimize
from scipy.stats import qmc

from easy_adaptive_windows import group_bank, independent_schedule, partitions
from easy_block_dp import release
from easy_exact_global import CPP, make_tables, write_sparse
from global_event_easy import geometry
from kttsp_lambert_easy_global import MU
from main_submission import audit, load_evaluator, read_record
from pareto_easy import write_json


BUDGET = 5
FAST_GATE = (24, 6)
CORE_JUMP = (37, 30)
STATE_DTYPE = np.dtype([("mask", "<u8"), ("parent", "<u4"), ("time", "<u4"),
                        ("node", "u1"), ("count", "u1")], align=True)


def emit(*args):
    print(*args, flush=True)


def archive_events(path, rows):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, instance="easy", events=np.array(rows).reshape(-1, 5))
    temporary.rename(path)


def branch_values(udp, a, b, dep, tof):
    """Evaluate each official orientation and root separately."""
    import pykep

    r1, v1 = udp.tomatoes[a].eph(dep)
    r2, v2 = udp.tomatoes[b].eph(dep + tof)
    values = {}
    for clockwise in (False, True):
        try:
            arc = pykep.lambert_problem(r1, r2, tof * pykep.DAY2SEC, MU, clockwise, udp.max_revs)
        except (ValueError, RuntimeError, OverflowError):
            continue
        for root, (v, w) in enumerate(zip(arc.get_v1(), arc.get_v2())):
            value = math.dist(v, v1) + math.dist(w, v2)
            if math.isfinite(value):
                values[clockwise, root] = value
    return values


def read_inputs(args, udp):
    _, diagnostic, sha = read_record("easy", args.diagnostic)
    summary, dv = audit(udp, diagnostic)
    _, seed, _ = read_record("easy", args.seed)
    strict, seed_dv = audit(udp, seed)
    if not strict["strict_valid"] or not independent_schedule(udp, seed):
        raise ValueError("Expected an independently validated strict seed")
    if summary["exceptions"] != 6 or summary["fitness"][1:] != [0., 0., 0., 1.]:
        raise ValueError("Expected the six-exception Easy diagnostic")

    def legs(sol, values):
        path = sol["path"]
        return [(a, b, d, t, v) for a, b, d, t, v in
                zip(path, path[1:], sol["dep"], sol["tof"], values)]

    diagnostic_legs = legs(diagnostic, dv)
    exceptional = []
    for i, (a, b, d, t, v) in enumerate(diagnostic_legs):
        if v <= udp.dv_threshold:
            continue
        branches = branch_values(udp, a, b, d, t)
        ranked = sorted((v, w, j) for (w, j), v in branches.items())
        exceptional.append({"index": i, "from": a, "to": b, "departure": d,
                            "arrival": d + t, "tof": t, "dv": v,
                            "fragment": diagnostic["path"][max(0, i - 2):i + 4],
                            "branch_costs": ranked})
        emit("EXCEPTION", json.dumps(exceptional[-1]))
    emit("DIAGNOSTIC", sha, summary, "flight_days", sum(diagnostic["tof"]))
    with np.load(args.bank, allow_pickle=False) as bank:
        if bank["instance"].item() != "easy" or bank["verification"].item() != "passed":
            raise ValueError("Expected the verified Easy compact bank")
        grid = bank["events"]
    extras = []
    for folder in args.augmentation_dir:
        files = sorted(folder.glob("events-*.npz"))
        if not files:
            files = sorted(folder.glob("verified-*.npz"))
        if not files and folder == args.resume:
            continue
        if not files:
            raise ValueError(f"No events in {folder}")
        for file in files:
            with np.load(file, allow_pickle=False) as archive:
                extras.append(archive["events"])
    extras.extend((np.array(diagnostic_legs), np.array(legs(seed, seed_dv))))
    data = np.unique(np.concatenate(extras, axis=0)[:, :5], axis=0)
    extras = group_bank(data, udp.n_tomatoes)
    proposals = [entry["proposal"]["path"] for entry in json.loads(args.proposals.read_text())]
    paths = list(dict.fromkeys(tuple(path) for path in (diagnostic["path"], seed["path"], *proposals)))
    return diagnostic, summary, exceptional, grid, extras, paths


class ClockSides:
    """Exact sampled prefix/suffix labels and their witness transfers."""

    def __init__(self, args, work, udp, grid, extras, allowed, gate=None):
        self.horizon = args.target
        self.n = udp.n_tomatoes
        self.normal = udp.dv_threshold
        self.gate = gate
        source, exe = work / "profiles.cpp", work / "profiles"
        if not exe.exists():
            source.write_text(CPP)
            subprocess.run(["g++", "-O3", "-std=c++17", str(source), "-o", str(exe)], check=True)
        permissions = work / "geometry"
        np.array([[sum(1 << int(b) for b in np.flatnonzero(row | matrix[:, a]))
                   for a, row in enumerate(matrix)] for matrix in allowed], dtype="<u8").tofile(permissions)
        layer_sets = []
        for reverse in (False, True):
            ep, table, groups = make_tables(grid, extras, self.n, udp.dv_threshold,
                                           udp.dv_threshold_exception, udp.min_tof, args.target,
                                           reverse=reverse, sparse=True)
            if not reverse:
                self.groups = groups
            self.ep = ep
            file, epochs, output = work / "lookup", work / "epochs", work / f"states-{reverse}"
            if gate is not None:
                ga, gb = gate[::-1] if reverse else gate
                table = {(k, a, b): row for (k, a, b), row in table.items()
                         if not ((a == ga and b != gb) or (b == gb and a != ga)
                                 or ((a, b) == (ga, gb) and k == 0)
                                 or (a, b) == (CORE_JUMP[::-1] if reverse else CORE_JUMP))}
            write_sparse(table, file, self.n)
            del table, groups
            (args.target - ep[::-1] if reverse else ep).tofile(epochs)
            call = subprocess.run([str(exe), str(file), str(epochs), str(self.n), str(len(ep)),
                                   str(udp.n_dv_exception), str(min(90, args.seconds)),
                                   str(args.states), str(output), str(self.n - 1),
                                   str(args.profile_margin), str(permissions), "sparse"],
                                  capture_output=True, text=True, check=True)
            sizes = [int(line.split()[3]) for line in call.stderr.splitlines() if line.startswith("LAYER ")]
            last = call.stderr.splitlines()[-1]
            states = np.memmap(output, dtype=STATE_DTYPE, mode="r")
            cuts = np.cumsum([0, len(states) - sum(sizes), *sizes])
            layer_sets.append([states[l:r] for l, r in zip(cuts[:-1], cuts[1:])])
            emit("PROFILE", "reverse" if reverse else "forward", "gate", gate,
                 "states", len(states), last)
        self.left, self.right = layer_sets
        self.epoch_count = len(self.ep)

    def trace(self, depth, index, reverse=False):
        layers = self.right if reverse else self.left
        states = []
        for level in range(depth - 1, -1, -1):
            state = layers[level][index]
            states.append(state)
            index = int(state["parent"])
        if not reverse:
            states.reverse()
        nodes = tuple(int(state["node"]) for state in states)
        rows = []
        for a, b, s, t in zip(nodes, nodes[1:], states, states[1:]):
            values, dep, arr = self.groups[a, b]
            if reverse:
                choice = ((dep == self.epoch_count - 1 - int(s["time"])) &
                          (arr <= self.epoch_count - 1 - int(t["time"])) &
                          ((values[:, 2] > self.normal) == (s["count"] > t["count"])))
            else:
                choice = ((dep >= s["time"]) & (arr == t["time"]) &
                          ((values[:, 2] > self.normal) == (t["count"] > s["count"])))
            row = values[np.flatnonzero(choice)[0]]
            rows.append((a, b, *map(float, row)))
        return nodes, tuple(rows)


@dataclass(frozen=True)
class Join:
    left: int
    li: int
    right: int
    ri: int
    nodes: tuple
    classes: tuple
    lo: float
    hi: float
    rank: float
    kind: str
    family: str = "general"


def fragment_templates(paths, allowed, gate, focus):
    normal, special = allowed
    seen = {tuple([i]) for i in range(len(normal))}
    for group in partitions(normal):
        if len(group) == 3:
            seen.update(permutations(group))
    for path in paths:
        for i in range(1, len(path) - 1):
            sizes = range(2, 23) if focus != "all" else (2, 3, 4, 5, 7, 10, 14, 18)
            for size in sizes:
                block = path[i:i + size]
                if len(block) == size:
                    seen.update((block, block[::-1]))
    out = defaultdict(list)
    for block in sorted(seen):
        middle = tuple(zip(block, block[1:]))
        if not all(special[edge] for edge in middle):
            continue
        if gate is not None and any(edge == CORE_JUMP or (edge[0] == gate[0] and edge != gate)
                                    or (edge[1] == gate[1] and edge != gate) for edge in middle):
            continue
        mask = sum(1 << node for node in block)
        cost = sum(not normal[edge] or edge == gate for edge in middle)
        starts = sum(1 << int(a) for a in np.flatnonzero(special[:, block[0]]))
        out[len(block)].append((block, np.uint64(mask), cost, starts))
    return out


def allocations(edges, allowed, spare, gate):
    normal, special = allowed
    if not all(special[edge] for edge in edges):
        return
    forced = tuple(int(not normal[edge] or edge == gate) for edge in edges)
    room = spare - sum(forced)
    if room < 0:
        return
    yield forced
    usable = [i for i in (range(len(edges)) if len(edges) <= 5 else (0, len(edges) - 1))
              if not forced[i]]
    for count in range(1, min(room, len(usable)) + 1):
        for indices in combinations(usable, count):
            yield tuple(1 if i in indices else k for i, k in enumerate(forced))


def collect_joins(sides, paths, allowed, args, udp, check=lambda: None):
    """Join against complement masks. The centre contains two unobserved seams."""
    templates = fragment_templates(paths, allowed, sides.gate, args.focus)
    emit("TEMPLATES", {k: len(v) for k, v in templates.items()})
    all_mask = np.uint64((1 << sides.n) - 1)
    estimates = {}
    for pair, (rows, _, _) in sides.groups.items():
        for k in (0, 1):
            choices = rows[(rows[:, 2] <= udp.dv_threshold if k == 0 else
                            rows[:, 2] <= udp.dv_threshold_exception), 1]
            if len(choices):
                estimates[pair, k] = float(np.min(choices))
    joins = {}
    count = Counter()
    gate_mask = np.uint64((1 << FAST_GATE[0]) | (1 << FAST_GATE[1]))
    upstream_nodes = {19, 43, 0, 39, 8, 38, 24}
    right_masks = []
    for layer in sides.right:
        indices = np.argsort(layer["mask"], kind="stable")
        right_masks.append((layer["mask"][indices], indices))
    for depth, left in enumerate(sides.left, 1):
        check()
        if not len(left):
            continue
        flags = np.uint64(1) << left["node"].astype(np.uint64)
        complement = all_mask ^ left["mask"]
        eligible_left = np.ones(len(left), dtype=bool)
        before_gate = (complement & gate_mask) == gate_mask
        after_gate = ((left["mask"] & gate_mask) == gate_mask) & (sides.ep[left["time"]] >= 90.)
        if args.focus == "prefix":
            eligible_left &= before_gate
        elif args.focus == "suffix":
            eligible_left &= after_gate
        elif args.focus == "clocks":
            eligible_left &= before_gate | after_gate
        for size, blocks in templates.items():
            other = sides.n - depth - size
            if not 0 < other <= len(sides.right) or not len(sides.right[other - 1]):
                continue
            masks, order = right_masks[other - 1]
            right = sides.right[other - 1]
            for block, mask, mandatory, starts_mask in blocks:
                check()
                if args.focus == "prefix" and mask & gate_mask:
                    continue
                viable = np.flatnonzero(eligible_left & ((complement & mask) == mask) &
                                        ((flags & np.uint64(starts_mask)) != 0) &
                                        (left["count"] + mandatory <= BUDGET))
                keys = complement[viable] ^ mask
                low = np.searchsorted(masks, keys)
                high = np.searchsorted(masks, keys, side="right")
                for j in np.flatnonzero(high > low):
                    li = int(viable[j])
                    a, le = int(left[li]["node"]), int(left[li]["count"])
                    lo = float(sides.ep[left[li]["time"]])
                    for r in order[low[j]:high[j]]:
                        ri = int(r)
                        b, re = int(right[ri]["node"]), int(right[ri]["count"])
                        family = "general"
                        if args.focus != "all":
                            if after_gate[li]:
                                family = "suffix"
                            elif before_gate[li] and b in upstream_nodes and not (mask & gate_mask):
                                family = "prefix"
                            else:
                                continue
                        hi = float(sides.ep[sides.epoch_count - 1 - right[ri]["time"]])
                        if hi - lo < (size + 1) * udp.min_tof:
                            continue
                        nodes = (a, *block, b)
                        path = tuple(zip(nodes, nodes[1:]))
                        if sides.gate is not None and any(
                                edge == CORE_JUMP or (edge[0] == sides.gate[0] and edge != sides.gate)
                                or (edge[1] == sides.gate[1] and edge != sides.gate) for edge in path):
                            continue
                        for classes in allocations(path, allowed, BUDGET - le - re, sides.gate):
                            duration = sum(estimates.get((edge, k), .8) for edge, k in zip(path, classes))
                            key = (nodes, classes, int(lo * 8), int(hi * 8))
                            score = hi - lo - duration
                            job = Join(depth, li, other, ri, nodes, classes, lo, hi, score,
                                       "connected" if size <= 4 else "separated", family)
                            old = joins.get(key)
                            if old is None or score > old.rank:
                                joins[key] = job
                            count[size] += 1
    emit("JOIN COUNTS", dict(sorted(count.items())), "distinct", len(joins))
    # Keep both gate strategies and give each flight pair a chance before
    # spending repeated restarts on nearby clock windows.
    sorted_jobs = sorted(joins.values(), key=lambda x: (-x.rank, x.nodes, x.lo, x.hi))
    family_counts = Counter()
    ranked = []
    for job in sorted_jobs:
        if sides.gate:
            a, b = sides.gate
            gate_mask = (1 << a) | (1 << b)
            left = int(sides.left[job.left - 1][job.li]["mask"])
            right = int(sides.right[job.right - 1][job.ri]["mask"])
            known = ((left & gate_mask == gate_mask and job.nodes[0] != a) or
                     (right & gate_mask == gate_mask and job.nodes[-1] != b))
            if not known and sides.gate not in zip(job.nodes, job.nodes[1:]):
                continue
        key = (job.nodes[:2], job.nodes[-2:], job.classes[0], job.classes[-1])
        diversity = .18 * family_counts[key]
        family_counts[key] += 1
        ranked.append((job.rank - diversity, job))
    ranked.sort(key=lambda row: -row[0])
    return [job for _, job in ranked]


class WitnessIndex:
    """Use the same Pareto frontier for earliest arrival and latest departure."""

    def __init__(self, groups, caps):
        self.lookup = {}
        for pair, raw in groups.items():
            arr = raw[:, 0] + raw[:, 1]
            off = np.flatnonzero(np.any(raw[:, :2]*64 != np.rint(raw[:, :2]*64), axis=1))
            for j in off:
                arr[j] = release(float(raw[j, 0]), float(raw[j, 1]))
            order = np.lexsort((arr, -raw[:, 0]))
            for cap in caps:
                eligible = order[raw[order, 2] <= cap]
                if not len(eligible):
                    continue
                ends = arr[eligible]
                keep = ends < np.r_[np.inf, np.minimum.accumulate(ends[:-1])]
                candidates = eligible[keep][::-1]
                self.lookup[pair, cap] = raw[candidates], arr[candidates]

    def witness(self, pair, cap, clock, reverse=False):
        entry = self.lookup.get((pair, cap))
        if entry is None:
            return None
        rows, arr = entry
        if reverse:
            i = int(np.searchsorted(arr, clock, side="right")) - 1
        else:
            i = int(np.searchsorted(rows[:, 0], clock))
        return (*pair, *map(float, rows[i])) if 0 <= i < len(rows) else None


def bridge_options(index, edges, limits, lo, hi, min_tof, max_contacts, limit):
    """Walk the sampled bridge's clock Pareto frontier from left to right."""
    earliest = lo + min_tof
    latest = hi - min_tof
    bridges = []
    clipped = False
    for _ in range(max_contacts + 1):
        arrival = earliest
        for edge, cap in zip(edges, limits):
            row = index.witness(edge, cap, arrival)
            if row is None:
                arrival = math.inf
                break
            arrival = release(row[2], row[3])
        if arrival > latest:
            break
        if len(bridges) == max_contacts:
            clipped = True
            break
        route = []
        latest_start = arrival
        for edge, cap in zip(reversed(edges), reversed(limits)):
            row = index.witness(edge, cap, latest_start, True)
            if row is None:
                raise RuntimeError("Exact bridge forward and backward labels disagree")
            latest_start = row[2]
            route.append(row)
        bridges.append(tuple(reversed(route)))
        # Any earlier query can use this witness. The next strict float
        # epoch is the next staircase step that can change the bridge.
        earliest = math.nextafter(latest_start, math.inf)
    if len(bridges) <= limit:
        return bridges, len(bridges), clipped
    choose = np.linspace(0, len(bridges) - 1, limit).round().astype(int)
    return [bridges[i] for i in choose], len(bridges), clipped


def feasible_starts(edges, limits, lo, hi, bridge, samples, rng, anchor=()):
    n = len(edges)
    minimum = WORKER_UDP.min_tof
    sobol = qmc.Sobol(2 * n, scramble=True, seed=rng)
    points = sobol.random_base2(samples)
    if bridge:
        fixed_out = bridge[0][2]
        fixed_in = release(bridge[-1][2], bridge[-1][3])
        values = np.column_stack((
            lo + np.sort(points[:, :2], axis=1) * max(0., fixed_out - lo - minimum),
            fixed_in + np.sort(points[:, 2:], axis=1) * max(0., hi - fixed_in - minimum),
        ))
        values[:, [1, 3]] += minimum
        boundaries = [(lo, fixed_out), (fixed_in, hi)]
    else:
        values = lo + np.sort(points, axis=1) * max(0., hi - lo - n * minimum)
        values += np.repeat(np.arange(n) * minimum, 2)
        values[:, 1::2] += minimum
        boundaries = [(lo, hi)] * n
    d0 = lo
    forward = []
    for i, (edge, cap) in enumerate(zip(edges, limits)):
        lo_i, hi_i = boundaries[i]
        row = WORKER_INDEX.witness(edge, cap, max(d0, lo_i))
        if row:
            d0 = release(row[2], row[3])
            forward.extend((row[2], d0))
        else:
            forward.extend((lo_i, min(hi_i, lo_i + max(.02, (hi_i - lo_i) / n))))
    backward = []
    a0 = hi
    for i in reversed(range(n)):
        lo_i, hi_i = boundaries[i]
        row = WORKER_INDEX.witness(edges[i], limits[i], min(a0, hi_i), True)
        if row:
            a0 = row[2]
            backward[0:0] = [a0, release(row[2], row[3])]
        else:
            backward[0:0] = [max(lo_i, hi_i - max(.02, (hi_i - lo_i) / n)), hi_i]
    warm = [forward, backward]
    if anchor:
        actions = {(a,b): (d,d + t) for a,b,d,t,_ in anchor}
        if all(edge in actions for edge in edges):
            warm.append([value for edge in edges for value in actions[edge]])
    if all(edge in WORKER_ANCHORS for edge in edges):
        warm.append([value for a, b in edges for value in WORKER_ANCHORS[a, b]])
    split = np.array(warm)
    # Two seeds share centre epochs while keeping distinct Lambert flight times.
    if len(split):
        jitter = np.random.default_rng(rng).normal(0., .04, (len(split) * 4, 2 * n))
        warm = np.r_[split, np.repeat(split, 4, axis=0) + jitter]
        values = np.r_[values, warm]
    return values


def flexible_schedule(weights, lo, hi, min_tof):
    """Map unconstrained phase fractions to ordered waits and flight times."""
    n = (len(weights) - 1) // 2
    margin = 5e-10
    spare = hi - lo - n * min_tof - (n - 1) * margin
    if spare < 0.:
        return None
    mass = np.exp(12. * (np.asarray(weights) - .5))
    gaps = mass[:-1] * spare / mass.sum()
    gaps[1::2] += min_tof
    gaps[2::2] += margin
    return lo + np.cumsum(gaps)


def optimize_pair(edges, classes, lo, hi, bridge, args, rng, deadline, anchor=(), prefer_latest=False):
    """Minimize a common impulse slack under hard chronological inequalities."""
    udp = WORKER_UDP
    n = len(edges)
    cap = np.array([udp.dv_threshold_exception if k else udp.dv_threshold for k in classes])
    safe_cap = cap - args.guard
    min_tof = udp.min_tof
    lower, upper = np.full(2 * n, lo), np.full(2 * n, hi)
    if bridge:
        upper[1] = bridge[0][2] - 4e-10
        lower[2] = release(bridge[-1][2], bridge[-1][3]) + 4e-10
    mat = []
    rhs = []
    for j in range(2 * n - 1):
        if bridge and j == 1:
            continue
        line = np.zeros(2 * n)
        line[j], line[j + 1] = -1., 1.
        mat.append(line)
        rhs.append(min_tof if j % 2 == 0 else 4e-10)
    mat, rhs = np.asarray(mat), np.array(rhs)
    cache = {}
    branch_histogram = Counter()

    def calculate(i, d, a):
        tof = max(min_tof * .999, float(a - d))
        key = (i, float(d), tof)
        if key not in cache:
            cache[key] = branch_values(udp, *edges[i], float(d), tof)
        return cache[key]

    def costs(x, roots=None):
        zs = [calculate(i, d, a) for i, (d, a) in enumerate(x.reshape(n, 2))]
        if roots is None:
            return np.array([min(z.values(), default=1e5) for z in zs])
        return np.array([z.get(r, 1e4) if r is not None else min(z.values(), default=1e5)
                         for r, z in zip(roots, zs)])

    def chron(x):
        return bool(np.all(x >= lower - 1e-9) and np.all(x <= upper + 1e-9)
                    and np.all(mat @ x >= rhs - 1e-9))

    def normalize(x):
        if not chron(x):
            return None
        row_list = []
        prev = lo
        for i, (d, a) in enumerate(x.reshape(n, 2)):
            if bridge and i == 1:
                prev = release(bridge[-1][2], bridge[-1][3])
            d = max(prev, float(d))
            tof = max(min_tof, float(a) - d)
            end = release(d, tof)
            if (bridge and i == 0 and end > bridge[0][2]) or end > hi:
                return None
            v = min(branch_values(udp, *edges[i], d, tof).values(), default=1e5)
            row_list.append((*edges[i], d, tof, v))
            prev = end
        return tuple(row_list)

    def rank(rows):
        exceed = np.maximum(0., np.array([r[4] for r in rows]) - cap)
        return float(max(exceed)), float(sum(exceed)), rows[-1][2] + rows[-1][3]

    checked = []
    feasible = []

    def observe(x):
        rows = normalize(x)
        if rows is not None:
            key = rank(rows)
            checked.append((key, rows))
            if key[0] == 0.:
                feasible.append(rows)

    starts = feasible_starts(edges, cap, lo, hi, bridge, args.samples, rng, anchor)
    scored = []
    for point in starts:
        if not chron(point):
            continue
        values = costs(point)
        scored.append((max(values - safe_cap), float(np.maximum(0., values - safe_cap).sum()), point))
    if not scored:
        return None, [], branch_histogram, len(cache)
    scored.sort(key=lambda q: (q[0], q[1]))
    if args.evolve and time.monotonic() < deadline:
        # Come at the paired phase search from a different parametrization.
        # Sight a good clock and flight jointly with no penalty for chronology.
        def decode(weights):
            if bridge:
                first = flexible_schedule(weights[:3], lo, upper[1], min_tof)
                last = flexible_schedule(weights[3:], lower[2], hi, min_tof)
                return np.r_[first, last] if first is not None and last is not None else None
            return flexible_schedule(weights, lo, hi, min_tof)

        def violation(weights):
            x = decode(weights)
            if x is None:
                return 1e5
            excess = costs(x) - safe_cap
            return float(max(excess) + .02 * np.maximum(excess, 0.).sum())

        search = differential_evolution(violation, [(0., 1.)] * (6 if bridge else 2*n + 1),
                                        seed=int(rng) % (1 << 32), popsize=7, maxiter=args.evolve, polish=False,
                                        callback=lambda x, convergence: time.monotonic() >= deadline)
        shifted = decode(search.x)
        if shifted is not None:
            vals = costs(shifted)
            scored.insert(0, (max(vals - safe_cap), float(np.maximum(0., vals - safe_cap).sum()), shifted))
    chosen = []
    for _, _, point in scored:
        if not all(np.max(np.abs(point - old)) > .055 for old in chosen):
            continue
        chosen.append(point)
        if len(chosen) == args.starts:
            break
    linear = LinearConstraint(mat, rhs, np.inf)
    with_slack = LinearConstraint(np.column_stack((mat, np.zeros(len(mat)))), rhs, np.inf)
    duration_grad = np.zeros(2 * n)
    duration_grad[-1] = 1.
    slack_grad = np.r_[np.zeros(2 * n), 1.]
    for i, point in enumerate(chosen):
        if time.monotonic() >= deadline:
            break
        observe(point)
        roots = []
        alt = []
        for j, (d, a) in enumerate(point.reshape(n, 2)):
            options = sorted(calculate(j, d, a).items(), key=lambda q: q[1])
            roots.append(options[0][0] if options else None)
            alt.append(options[1][0] if len(options) > 1 else None)
        for trial in range(1 + int(i < args.branch_starts)):
            fixed = None
            if trial:
                fixed = tuple(alt[j] if ((i % 3 == 2 and j == n - 1) or (i % 3 == 1 and j == 0))
                              and alt[j] is not None
                              else roots[j] for j in range(n))
                branch_histogram[str(tuple(fixed))] += 1
            if time.monotonic() >= deadline:
                break
            v = costs(point, fixed)
            initial_slack = max(0., float(max(v - safe_cap)) / 100.) + 1e-7
            try:
                candidate = minimize(lambda z: z[-1], np.r_[point, initial_slack],
                                     jac=lambda _: slack_grad, method="SLSQP",
                                     bounds=Bounds(np.r_[lower, 0.], np.r_[upper, np.inf]),
                                     constraints=(with_slack, {"type": "ineq", "fun":
                                                  lambda z: (safe_cap - costs(z[:-1], fixed)) / 100. + z[-1]}),
                                     options={"maxiter": args.maxiter, "ftol": 2e-10})
                observe(candidate.x[:-1])
            except (ValueError, FloatingPointError, RuntimeError, OverflowError):
                continue
    # Once feasible, improve both release compatibility and arrival separately.
    if feasible and time.monotonic() < deadline:
        warm = [min(feasible, key=lambda rows: rows[-1][2] + rows[-1][3]),
                max(feasible, key=lambda rows: rows[0][2])]
        depart_grad = np.zeros(2 * n)
        depart_grad[0] = -1.
        for start, grad in zip(warm, (duration_grad, depart_grad)):
            x0 = [value for a,b,d,t,v in start for value in (d, d + t)]
            try:
                fit = minimize(lambda x: float(grad @ x), x0, jac=lambda x: grad, method="SLSQP",
                               bounds=Bounds(lower, upper),
                               constraints=(linear, {"type": "ineq", "fun":
                                            lambda x: (safe_cap - costs(x)) / 100.}),
                               options={"maxiter": args.maxiter, "ftol": 2e-10})
                observe(fit.x)
            except (ValueError, FloatingPointError, RuntimeError, OverflowError):
                pass
    if not checked:
        return None, [], branch_histogram, len(cache)
    best = min(checked, key=lambda z: (*z[0][:2], -z[1][0][2]) if prefer_latest else z[0])
    kept = {rows for _, rows in sorted(checked, key=lambda z: z[0])[:5]}
    kept.update(feasible)
    return best, sorted(kept), branch_histogram, len(cache)


def setup_worker():
    global WORKER_UDP
    WORKER_UDP = load_evaluator("easy")


def run_job(job, args, index, deadline, anchor=(), prefer_latest=False):
    udp = WORKER_UDP
    pairs = tuple(zip(job.nodes, job.nodes[1:]))
    limits = tuple(udp.dv_threshold_exception if k else udp.dv_threshold for k in job.classes)
    route_variants = [()]
    contacts = 0
    clipped = False
    if job.kind == "separated":
        route_variants, contacts, clipped = bridge_options(
            WORKER_INDEX, pairs[1:-1], limits[1:-1], job.lo, job.hi, udp.min_tof,
            args.bridge_scan_limit, args.bridges)
    best, saved, branches, calls = None, set(), Counter(), 0
    for j, bridge in enumerate(route_variants):
        if time.monotonic() >= deadline:
            break
        pairs_to_fit = (pairs[0], pairs[-1]) if bridge else pairs
        used = (job.classes[0], job.classes[-1]) if bridge else job.classes
        rank, rows, by_branch, count = optimize_pair(pairs_to_fit, used, job.lo, job.hi, bridge,
                                                     args, args.rng + index * 107 + j, deadline,
                                                     anchor, prefer_latest)
        calls += count
        branches.update(by_branch)
        if rank is not None:
            key, seq = rank
            block = (seq[0], *bridge, seq[-1]) if bridge else seq
            order = (*key[:2], -block[0][2]) if prefer_latest else key
            old = None if best is None else ((*best[0][:2], -best[1][0][2])
                                             if prefer_latest else best[0])
            if old is None or order < old:
                best = key, block
        for seq in rows:
            saved.add((seq[0], *bridge, seq[-1]) if bridge else seq)
    return best, saved, branches, calls, len(route_variants), contacts, clipped


def prepare_jobs(args, udp, grid, extras, paths, allowed, run):
    scopes = ("relocate", "free") if args.scope == "both" else (args.scope,)
    top = []
    for scope in scopes:
        gate = FAST_GATE if scope == "relocate" else None
        with tempfile.TemporaryDirectory(prefix="easy-joint-profile-") as temp:
            sides = ClockSides(args, Path(temp), udp, grid, extras, allowed, gate)
            jobs = collect_joins(sides, paths, allowed, args, udp)
            jobs_by_kind = defaultdict(list)
            for job in jobs:
                jobs_by_kind[job.kind, job.family].append(job)
            emit("JOIN POOL", scope, {"/".join(k): len(v) for k, v in jobs_by_kind.items()})
            # Keep a dedicated share for disjoint seams even if connected
            # blocks have more optimistic sampled durations.
            for (kind, family), pool in jobs_by_kind.items():
                for j, job in enumerate(pool[:args.jobs]):
                    prefix_path, prefix = sides.trace(job.left, job.li)
                    suffix_path, suffix = sides.trace(job.right, job.ri, True)
                    path = prefix_path + job.nodes[1:-1] + suffix_path
                    if sorted(path) != list(range(sides.n)):
                        raise RuntimeError("Profile join does not cover Easy exactly once")
                    top.append({"scope": scope, "kind": kind, "family": family, "order": j, "join": vars(job),
                                "path": path, "prefix": prefix, "suffix": suffix})
    write_json(run / "jobs.json", top)
    return top


def refine_queue(args):
    previous = json.loads((args.refine / "jobs.json").read_text())
    trials = [json.loads(path.read_text()) for path in args.refine.glob("trial-*.json")]
    available = [trial for trial in trials if "best" in trial]
    if args.scope != "both":
        available = [trial for trial in available if trial["scope"] == args.scope]
    available.sort(key=lambda trial: (trial["best"][0], trial["best"][1]))
    seen = set()
    options = []
    for trial in available:
        key = (trial["scope"], trial["kind"], tuple(trial["pairs"]), tuple(trial["classes"]))
        if key in seen or trial["best"][0] > args.near_limit:
            continue
        seen.add(key)
        item = previous[trial["index"]]
        original = item["join"]
        item["anchor"] = trial["local_block"]
        if args.clock_probe:
            for offset in args.clock_offset or (.015625, .125, .375, .9, 1.6, 1.9):
                for side in ("prefix", "suffix"):
                    join = dict(original)
                    if side == "prefix":
                        join["lo"] = max(0., join["lo"] - offset)
                    else:
                        join["hi"] += offset
                    options.append(dict(item, join=join, probe={"side": side, "days": offset}))
        else:
            options.append(item)
    # Interleave diagnostic clock offsets rather than exhausting all
    # boundary relaxations for the first orbit pair.
    if args.clock_probe:
        options.sort(key=lambda item: (item["probe"]["days"], item["order"]))
    emit("REFINEMENT QUEUE", len(options), "distinct trial families", len(seen))
    return options


def normalize_candidate(path, rows):
    return {"path": list(path), "dep": [row[2] for row in rows], "tof": [row[3] for row in rows]}


def search_jobs(args, prepared, run, grid_groups, extras, diagnostic, incumbent, deadline, skip):
    global WORKER_INDEX, WORKER_ANCHORS
    groups = dict(grid_groups)
    for pair, rows in extras.items():
        groups[pair] = np.concatenate((groups.get(pair, np.empty((0, 3))), rows))
    nodes = diagnostic["path"]
    WORKER_ANCHORS = {(a, b): (d, d + t)
                      for a, b, d, t in zip(nodes, nodes[1:], diagnostic["dep"], diagnostic["tof"])}
    udp = load_evaluator("easy")
    WORKER_INDEX = WitnessIndex(groups, (udp.dv_threshold, udp.dv_threshold_exception))
    del groups
    pool = defaultdict(list)
    for i, data in enumerate(prepared):
        if i not in skip:
            pool[data["scope"], data["kind"], data.get("family", "general")].append(i)
    done = Counter()
    signals = Counter()
    best_near = {}
    total = 0
    stalled = 0
    observed = set()
    start = time.monotonic()
    event_count = 0
    replayed_events = 0
    batches = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker) as workers:
        while total < args.jobs and pool and time.monotonic() < deadline:
            batch_size = min(args.jobs - total, args.workers * 2)
            pending = {}
            while pool and len(pending) < batch_size:
                key = max(pool, key=lambda k: (1 + signals[k]) / (1 + done[k]) ** .7)
                index = pool[key].pop(0)
                if not pool[key]:
                    del pool[key]
                done[key] += 1
                job = Join(**prepared[index]["join"])
                anchor = prepared[index].get("anchor", ())
                prefer_latest = prepared[index].get("probe", {}).get("side") == "prefix"
                pending[workers.submit(run_job, job, args, index, deadline,
                                       anchor, prefer_latest)] = (key, index, job)
            events = set()
            completed_batch = []
            advanced = False
            for future in as_completed(pending):
                key, index, job = pending[future]
                candidate, repairs, branches, calls, variants, contacts, clipped = future.result()
                info = {"index": index, "scope": key[0], "kind": key[1], "pairs": job.nodes,
                        "classes": job.classes, "lo": job.lo, "hi": job.hi,
                        "calls": calls, "variants": variants, "branches": dict(branches),
                        "bridge_contacts": contacts, "bridge_scan_clipped": clipped,
                        "family": key[2]}
                if "probe" in prepared[index]:
                    info["probe"] = prepared[index]["probe"]
                if candidate is not None:
                    rank, block = candidate
                    route = prepared[index]
                    full = (*route["prefix"], *block, *route["suffix"])
                    sol = normalize_candidate(route["path"], full)
                    validation, exact = audit(udp, sol)
                    score = validation["fitness"][0]
                    info.update({"best": rank, "local_block": block, "validation": validation})
                    branch_details = []
                    for a, b, d, t, dv in block:
                        if (a, b) in (FAST_GATE, CORE_JUMP) or (a, b) in (
                                tuple(job.nodes[:2]), tuple(job.nodes[-2:])):
                            matches = branch_values(udp, a, b, d, t)
                            branch_details.append([a, b, sorted((v, cw, j) for (cw, j), v in matches.items())[:3]])
                    info["witness_branches"] = branch_details
                    family_best = best_near.get(key, math.inf)
                    if rank[0] + .01 < family_best:
                        best_near[key] = rank[0]
                        signals[key] += 1
                        advanced = True
                    if validation["strict_valid"] and independent_schedule(udp, sol):
                        if score < incumbent:
                            incumbent = score
                            out = run.parent / f"easy_joint_{score:.12f}_{uuid4().hex[:8]}.json"
                            write_json(out, {"solution": sol, "arrival_day": score,
                                             "validation": validation,
                                             "transfers": [(*row[:4], v) for row, v in zip(full, exact)],
                                             "method": "paired_clock_join"})
                            emit("NEW STRICT RECORD", score, out)
                            signals[key] += 3
                            advanced = True
                    else:
                        # Every attempted local solution is in its trial
                        # checkpoint. Save the full mission for near misses.
                        if rank[0] <= 25. or rank[0] <= best_near.get(key, math.inf):
                            name = run / f"infeasible-{index:05d}.json"
                            write_json(name, {"solution": sol, "validation": validation,
                                              "local_rank": rank, "join": vars(job),
                                              "transfers": [(*row[:4], v) for row, v in zip(full, exact)]})
                    for block in repairs:
                        focused = (block[0], block[-1]) if job.kind == "separated" else block
                        for a, b, d, t, dv in focused:
                            if 0 <= dv <= udp.dv_threshold_exception:
                                exact_v = float(udp.compute_transfer(a, b, d, t))
                                if 0 <= exact_v <= udp.dv_threshold_exception:
                                    event = (a, b, d, t, exact_v)
                                    if event not in observed:
                                        events.add(event)
                completed_batch.append((index, info))
                total += 1
                emit("JOINT", index, *key, job.nodes, "window", job.lo, job.hi, "calls", calls,
                     "best", None if candidate is None else candidate[0])
            if events:
                observed.update(events)
                archive_events(run / f"events-{total:05d}.npz", sorted(events))
                event_count += len(events)
            for index, info in completed_batch:
                write_json(run / f"trial-{index:05d}.json", info)
                skip.add(index)
            write_json(run / "completed.json", sorted(skip))
            batches += 1
            if (args.feedback_batches and event_count and batches % args.feedback_batches == 0
                    and deadline - time.monotonic() > 120.):
                score = feedback(args, run, f"feedback-{total:05d}.log")
                replayed_events = event_count
                if score is not None and score < incumbent:
                    incumbent = score
                    advanced = True
            stalled = 0 if advanced else stalled + 1
            emit("CHECKPOINT", total, "events", event_count, "best", incumbent, "near",
                 {"/".join(k): v for k, v in best_near.items()}, "stall", stalled,
                 "seconds", round(time.monotonic() - start, 2))
            if args.stall and stalled >= args.stall:
                emit("STAGNATION", "batches", stalled)
                break
    return event_count > replayed_events


def feedback(args, run, name="feedback.log"):
    import sys

    command = [sys.executable, "-Bu", "easy_exact_global.py", "--bank", str(args.bank),
               "--seed", str(args.seed), "--out", str(run.parent), "--seconds", "90", "--sparse",
               "--augmentation-dir", str(run)]
    folders = list(dict.fromkeys([*args.augmentation_dir,
                                  *([args.resume] if args.resume else []),
                                  *([args.refine] if args.refine else [])]))
    for folder in folders:
        option = "--augmentation-dir" if next(folder.glob("events-*.npz"), None) else "--verified-dir"
        command.extend((option, str(folder)))
    emit("FEEDBACK COMMAND", command)
    logfile = run / name
    with logfile.open("x") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Exact feedback failed; see {logfile}")
    score = None
    for line in logfile.read_text().splitlines():
        if line.startswith("STRICT BEST"):
            score = float(line.split()[-1])
        if line.startswith(("STRICT BEST", "GLOBAL ", "NEW STRICT RECORD", "CONTROL")):
            emit(line)
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--seed", type=Path, required=True)
    p.add_argument("--diagnostic", type=Path, required=True)
    p.add_argument("--proposals", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--augmentation-dir", type=Path, action="append", default=[])
    p.add_argument("--target", type=float, default=110.)
    p.add_argument("--scope", choices=("relocate", "free", "both"), default="both")
    p.add_argument("--focus", choices=("all", "prefix", "suffix", "clocks"), default="all",
                   help="Concentrate on repairs before or after the measured 24-to-6 window")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--jobs", type=int, default=360)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--starts", type=int, default=7)
    p.add_argument("--branch-starts", type=int, default=3)
    p.add_argument("--maxiter", type=int, default=56)
    p.add_argument("--evolve", type=int, default=0, help="Joint phase evolution generations per bridge")
    p.add_argument("--bridges", type=int, default=14)
    p.add_argument("--bridge-scan-limit", type=int, default=1024)
    p.add_argument("--rng", type=int, default=7429)
    p.add_argument("--guard", type=float, default=.00015)
    p.add_argument("--states", type=int, default=3500000)
    p.add_argument("--profile-margin", type=float, default=24.)
    p.add_argument("--stall", type=int, default=0, help="Stop after this many batches without new slack minima")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--feedback-batches", type=int, default=0, help="Run exact feedback every N batches")
    p.add_argument("--resume", type=Path, help="Reuse a prepared queue and skip completed jobs")
    p.add_argument("--refine", type=Path, help="Reoptimize near misses from this joint checkpoint")
    p.add_argument("--near-limit", type=float, default=25.)
    p.add_argument("--clock-probe", action="store_true",
                   help="Measure local feasibility after earlier releases or later deadlines")
    p.add_argument("--clock-offset", type=float, action="append", default=[])
    args = p.parse_args()
    if (not 0 < args.target <= 111.75601515994265 or min(args.seconds, args.jobs, args.starts) <= 0
            or not 4 <= args.samples <= 13 or not 0 < args.guard < 1.
            or args.evolve < 0 or not 1 <= args.bridges <= args.bridge_scan_limit
            or (args.clock_probe and not args.refine)
            or any(not 0 < offset <= 3. for offset in args.clock_offset)
            or args.feedback_batches < 0
            or (args.resume and args.refine)):
        p.error("Invalid clock, campaign budget, samples, or guard")
    start = time.monotonic()
    out = args.out / f"joint-seams-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    udp = load_evaluator("easy")
    if udp.n_dv_exception != BUDGET:
        raise RuntimeError("Unexpected Easy exception budget")
    diagnostic, report, exception_rows, grid, extras, paths = read_inputs(args, udp)
    write_json(out / "diagnostic-audit.json", {"validation": report, "exceptions": exception_rows})
    write_json(out / "settings.json", {k: str(v) if isinstance(v, Path) else v
                                      for k, v in vars(args).items() if k != "augmentation_dir"} |
               {"augmentation_dir": list(map(str, args.augmentation_dir))})
    allowed, floor = geometry(udp, MU)
    emit("RUN", out, "target", args.target, "geometry 37->30", floor[CORE_JUMP])
    if args.audit_only:
        return
    _, s, _ = read_record("easy", args.seed)
    incumbent, _ = audit(udp, s)
    if args.resume:
        previous = json.loads((args.resume / "settings.json").read_text())
        if previous["target"] != args.target:
            p.error("A resumed queue retains its original target day")
        raw = json.loads((args.resume / "jobs.json").read_text())
        skip = {int(path.stem.split("-")[-1]) for path in args.resume.glob("trial-*.json")}
        completed = args.resume / "completed.json"
        if completed.exists():
            skip.update(json.loads(completed.read_text()))
        write_json(out / "jobs.json", raw)
        emit("RESUME QUEUE", len(raw), "skip", len(skip))
    elif args.refine:
        raw = refine_queue(args)
        write_json(out / "jobs.json", raw)
        skip = set()
    else:
        raw = prepare_jobs(args, udp, grid, extras, paths, allowed, out)
        skip = set()
    if not args.prepare_only:
        pending_feedback = search_jobs(args, raw, out, group_bank(grid, udp.n_tomatoes), extras,
                                       diagnostic, incumbent["fitness"][0], start + args.seconds, skip)
        if args.feedback and pending_feedback:
            feedback(args, out)
    emit("JOINT COMPLETE", out, "elapsed", round(time.monotonic() - start, 2))


if __name__ == "__main__":
    main()
