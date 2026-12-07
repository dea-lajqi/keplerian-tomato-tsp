"""Phase-aware recombination at exact visited sets and measured clocks."""

import argparse
from collections import Counter, defaultdict
from heapq import nsmallest
from itertools import combinations, pairwise, permutations
from pathlib import Path
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

import easy_joint_seams as joint
from easy_exact_global import make_tables
from main_submission import audit, load_evaluator, read_record
from medium_autonomous.storage import atomic_json
from medium_frontier.sampled_corridor import Contacts, data_inputs, publish
from medium_global_beam import Geometry


class TourGraph:
    """Each cut keeps the exact visit set, last target, and paid exceptions."""

    def __init__(self, routes, floor):
        self.floor = floor
        self.layers = [defaultdict(list) for _ in range(181)]
        self.nodes = {}
        for route in dict.fromkeys(routes):
            mask = 0
            for i, node in enumerate(route):
                mask |= 1 << node
                key = mask, node
                if key not in self.nodes:
                    self.nodes[key] = i
                    self.layers[i][mask].append(key)
        self.links = defaultdict(list)
        for previous, following in pairwise(self.layers):
            for group in following.values():
                for dest in group:
                    mask, b = dest
                    for src in previous.get(mask ^ (1 << b), ()):
                        if floor[src[1], b] <= 600.:
                            self.links[src].append(dest)

    def propagate(self, contacts, deadline, reverse=False):
        upper = np.searchsorted(contacts.epochs, deadline, side="right") - 1
        source = self.layers[-1 if reverse else 0]
        labels = {key: {0: (upper if reverse else 0, ())} for group in source.values() for key in group}
        for layer in reversed(self.layers[:-1]) if reverse else self.layers[:-1]:
            for group in layer.values():
                for a in group:
                    for b in self.links[a]:
                        src, dst = (b, a) if reverse else (a, b)
                        current = labels.get(src, {})
                        if not current:
                            continue
                        other = labels.setdefault(dst, {})
                        for used, (clock, chain) in current.items():
                            for k in range(1 + int(used < 5)):
                                q = contacts.step((a[1], b[1]), k, clock, reverse)
                                if q is None:
                                    continue
                                stamp, row = q
                                spend = used + k
                                old = other.get(spend)
                                if old is None or (stamp > old[0] if reverse else stamp < old[0]):
                                    other[spend] = stamp, (row, *chain) if reverse else (*chain, row)
        return labels

    def complete(self, labels):
        return [chain for group in self.layers[-1].values() for key in group
                for _, chain in labels.get(key, {}).values()]

    def flight_front(self, contacts, deadline, width=5):
        """Retain attainable arrival/flight tradeoffs for the same cut."""
        latest = np.searchsorted(contacts.epochs, deadline, side="right") - 1
        labels = {key: {0: [(0, 0., ())]} for group in self.layers[0].values() for key in group}

        def limit(rows):
            nondominated = []
            best_flight = float("inf")
            for row in sorted(rows, key=lambda z: (z[0], z[1])):
                if row[1] < best_flight - 1e-9:
                    best_flight = row[1]
                    nondominated.append(row)
            if len(nondominated) > width:
                indices = np.linspace(0, len(nondominated)-1, width).round().astype(int)
                return [nondominated[i] for i in indices]
            return nondominated

        for layer in self.layers[:-1]:
            for group in layer.values():
                for a in group:
                    scores = {k: limit(v) for k, v in labels.pop(a, {}).items()}
                    for b in self.links[a]:
                        edge = a[1], b[1]
                        entry = contacts.groups.get(edge)
                        if entry is None:
                            continue
                        legs, dep, arr = entry
                        within = arr <= latest
                        groups = [within & (legs[:, 2] <= contacts.udp.dv_threshold),
                                  within & (legs[:, 2] > contacts.udp.dv_threshold)]
                        for spent, source in scores.items():
                            for ready, flight, chain in source:
                                for k in range(1 + int(spent < contacts.udp.n_dv_exception)):
                                    ix = np.flatnonzero(groups[k] & (dep >= ready))
                                    if not len(ix):
                                        continue
                                    ends = contacts.epochs[arr[ix]]
                                    duration = legs[ix, 1]
                                    dest = labels.setdefault(b, {}).setdefault(spent+k, [])
                                    for weight in (0., .8, 3., 12., 90.):
                                        j = ix[np.argmin(ends + weight * duration)]
                                        d, tof, dv = map(float, legs[j])
                                        dest.append((int(arr[j]), flight+tof, (*chain, (*edge, d, tof, dv))))
        return [q for values in labels.values() for group in values.values() for q in limit(group)]

    def windows(self, contacts, forward, backward, depth_max, stop):
        """Find timed complementary cuts even when an interior event is missing."""
        edges = tuple(self.links)
        seen = {}
        for left in edges:
            if time.monotonic() >= stop:
                break
            lf = forward.get(left, {})
            if not lf:
                continue
            stack = [(left, (left[1],))]
            while stack:
                src, path = stack.pop()
                for dst in self.links[src]:
                    order = (*path, dst[1])
                    width = len(path)
                    if width < depth_max:
                        stack.append((dst, order))
                    rb = backward.get(dst, {})
                    if not rb:
                        continue
                    route = tuple(pairwise(order))
                    must = tuple(int(contacts.udp.dv_threshold < self.floor[e]) for e in route)
                    allocations = [must]
                    for j in range(width):
                        if not must[j]:
                            allocations.append(tuple(int(x or i == j) for i, x in enumerate(must)))
                    for p, (lo_i, pre) in lf.items():
                        for s, (hi_i, post) in rb.items():
                            lo, hi = map(float, contacts.epochs[[lo_i, hi_i]])
                            if hi - lo <= width * contacts.udp.min_tof:
                                continue
                            for flags in allocations:
                                if p + s + sum(flags) > 5:
                                    continue
                                missing, travel = 0, 0.
                                for edge, k in zip(route, flags):
                                    table = contacts.tables.get((k, *edge))
                                    if table is None:
                                        missing += 1
                                        travel += .2 + self.floor[edge] / 100.
                                    else:
                                        q = table[np.searchsorted(table[:, 0], lo_i):]
                                        q = q[q[:, 1] <= hi_i]
                                        if len(q):
                                            travel += float(np.min(contacts.epochs[q[:, 1]] - contacts.epochs[q[:, 0]]))
                                        else:
                                            missing += 1
                                            travel += float(np.min(contacts.epochs[table[:, 1]] - contacts.epochs[table[:, 0]]))
                                score = max(0., travel - (hi - lo)) + .12 * width + .35 * missing
                                key = route, flags, round(lo, 4), round(hi, 4)
                                if key not in seen or score < seen[key][0]:
                                    seen[key] = score, lo, hi, pre, post, self.nodes[left]
        return seen


def raw_step(contacts, edge, k, clock, reverse):
    table = contacts.tables.get((k, *edge))
    if table is None:
        return None
    if reverse:
        i = np.searchsorted(table[:, 1], clock, side="right") - 1
        return int(table[i][0]) if i >= 0 else None
    i = np.searchsorted(table[:, 0], clock)
    return int(table[i][1]) if i < len(table) else None


def subset_layers(contacts, members, start, clock, budget, count, reverse, limit):
    masks = {node: 1 << i for i, node in enumerate(members)}
    layers = [{(0, start, 0): (clock, None, 0)}]
    for level in range(count):
        if time.monotonic() >= limit:
            return None
        changed = {}
        for key, (ready, _, _) in layers[-1].items():
            mask, a, used = key
            for b, bit in masks.items():
                if mask & bit:
                    continue
                edge = (b, a) if reverse else (a, b)
                for k in range(1 + int(used < budget)):
                    t = raw_step(contacts, edge, k, ready, reverse)
                    if t is None:
                        continue
                    dest = mask | bit, b, used + k
                    old = changed.get(dest)
                    if old is None or (t > old[0] if reverse else t < old[0]):
                        changed[dest] = t, key, k
        if len(changed) > 16000:
            keep = nsmallest(16000, changed, key=lambda k: -changed[k][0] if reverse else changed[k][0])
            changed = {k: changed[k] for k in keep}
        layers.append(changed)
        if not changed:
            return None
    return layers


def subset_trace(contacts, layers, key, reverse):
    rows = []
    for i in range(len(layers) - 1, 0, -1):
        _, old, k = layers[i][key]
        edge = (key[1], old[1]) if reverse else (old[1], key[1])
        q = contacts.step(edge, k, layers[i-1][old][0], reverse)
        rows.append(q[1])
        key = old
    return tuple(rows if reverse else rows[::-1])


def subset_windows(dag, contacts, forward, backward, focus, stop, receiver=None):
    cuts = []
    u = contacts.udp
    if receiver:
        a, b = receiver
        anchored = {}
        for src, links in dag.links.items():
            if src[1] != a:
                continue
            for dst in links:
                if dst[1] != b:
                    continue
                for spent, (due, post) in backward.get(dst, {}).items():
                    if spent >= u.n_dv_exception:
                        continue
                    choice = contacts.step(receiver, 1, due, True)
                    if choice is not None:
                        d, row = choice
                        old = anchored.setdefault(src, {}).get(spent + 1)
                        if old is None or old[0] < d:
                            anchored[src][spent + 1] = (d, (row, *post))
        backward = anchored
        print("EXCEPTION RECEIVER", receiver, "anchored cuts", len(anchored),
              "latest departures", sorted({float(contacts.epochs[k]) for q in anchored.values() for k, _ in q.values()})[-5:],
              flush=True)
        sections = [(dag.nodes[end], dag.nodes[end] - width, dag.nodes[end])
                    for end in anchored for width in (9, 12, 15, 18, 21)]
    else:
        sections = [(pivot, pivot - width // 2, pivot + (width + 1) // 2)
                    for pivot in focus for width in (12, 15, 18)]
    for pivot, i, j in dict.fromkeys(sections):
        if i < 0 or j >= 181:
            continue
        choices = []
        for left in (k for g in dag.layers[i].values() for k in g if k in forward):
            for right in (k for g in dag.layers[j].values() for k in g if k in backward):
                if left[0] & right[0] != left[0] or left[0] & (1 << right[1]):
                    continue
                bitset = (right[0] ^ left[0]) ^ (1 << right[1])
                members = tuple(k for k in range(181) if (bitset >> k) & 1)
                for p, (ready, pre) in forward[left].items():
                    for s, (due, post) in backward[right].items():
                        span = float(contacts.epochs[due] - contacts.epochs[ready])
                        remaining = u.n_dv_exception - p - s
                        if remaining >= 0 and span > (j - i) * u.min_tof:
                            choices.append((span, ready, due, remaining, left[1], right[1], members, pre, post))
        by_end = set()
        for q in sorted(choices, key=lambda q: (-q[0], -q[3], q[4], q[5])):
            ends = q[4:6]
            if ends not in by_end:
                cuts.append((pivot, i, q))
                by_end.add(ends)
            if len(by_end) >= (2 if receiver else 1):
                break
    for pivot, origin, (_, ready, due, limit, a, b, members, pre, post) in cuts:
        if time.monotonic() >= stop:
            break
        all_bits = (1 << len(members)) - 1
        family = []
        for holes in ((2, 1, 0) if receiver else (1, 0)):
            d = (len(members) - holes) // 2
            f = subset_layers(contacts, members, a, ready, limit, d, False, stop)
            r = subset_layers(contacts, members, b, due, limit, len(members) - holes - d, True, stop)
            if f is None or r is None:
                continue
            reverse_by_mask = defaultdict(list)
            for yr in r[-1]:
                reverse_by_mask[yr[0]].append(yr)
            candidates = []
            for idx, (yf, (lo_idx, _, _)) in enumerate(f[-1].items()):
                if idx % 80 == 0 and time.monotonic() >= stop:
                    break
                left = all_bits ^ yf[0]
                missing = [(1 << i, node) for i, node in enumerate(members) if left & (1 << i)]
                for center_set in combinations(missing, holes):
                    bit = sum(q[0] for q in center_set)
                    for yr in reverse_by_mask.get(left ^ bit, ()):
                        hi_idx = r[-1][yr][0]
                        budget = limit - yf[2] - yr[2]
                        if budget < 0 or hi_idx <= lo_idx:
                            continue
                        lo, hi = map(float, contacts.epochs[[lo_idx, hi_idx]])
                        if hi - lo <= (holes + 1) * u.min_tof:
                            continue
                        for middle in permutations(q[1] for q in center_set):
                            edges = tuple(pairwise((yf[1], *middle, yr[1])))
                            geom = [dag.floor[e] for e in edges]
                            if max(geom) > 600.:
                                continue
                            mandatory = tuple(int(q > 100.) for q in geom)
                            policies = {mandatory}
                            for h in range(len(edges)):
                                policies.add(tuple(int(q or k == h) for k, q in enumerate(mandatory)))
                            for flags in policies:
                                if sum(flags) > budget:
                                    continue
                                rank = sum(x / (600. if k else 100.) for x, k in zip(geom, flags)) - .4 * (hi-lo)
                                candidates.append((rank, edges, flags, lo, hi, yf, yr))
                if len(candidates) > 4000:
                    candidates = nsmallest(250, candidates)
            seen = set()
            for score, edges, flags, lo, hi, yf, yr in sorted(candidates):
                if (edges, flags) in seen:
                    continue
                seen.add((edges, flags))
                lchain = subset_trace(contacts, f, yf, False)
                rchain = subset_trace(contacts, r, yr, True)
                key = edges, flags, round(lo, 4), round(hi, 4)
                family.append((key, (score, lo, hi, (*pre, *lchain), (*rchain, *post), origin + len(lchain))))
                if len(seen) >= 8:
                    break
        print("SUBSET CUT", pivot, a, b, "movable", len(members), "budget", limit, "windows", len(family), flush=True)
        yield from family


def signature(rows):
    return tuple((q[0], q[1]) for q in rows)


def preserve(args, udp, rows, saved, finish_limit):
    if not rows:
        return
    finish = rows[-1][2] + rows[-1][3]
    flight = sum(q[3] for q in rows)
    key = signature(rows)
    others = saved.get(key, ())
    if finish > finish_limit or any(day <= finish + 1e-10 and air <= flight + 1e-9 for day, air in others):
        return
    sol = {"path": [rows[0][0], *(r[1] for r in rows)], "dep": [r[2] for r in rows], "tof": [r[3] for r in rows]}
    measured, dv = audit(udp, sol)
    if measured["strict_valid"] and measured["fitness"][1:] == [0.] * 4:
        path = args.out / "alternatives" / f"{measured['fitness'][0]:.12f}_{uuid4().hex[:10]}.json"
        atomic_json(path, {"solution": sol, "transfers": [(*q[:4], v) for q, v in zip(rows, dv)],
                           "validation": measured, "flight": flight})
        saved[key] = [(day, air) for day, air in others if day < finish or air < flight] + [(finish, flight)]


def variants(routes, geo, points, count):
    allowed, normal = geo.floor <= 600., geo.floor <= 100.
    proposals = {}
    for route in routes[:6]:
        original = set(pairwise(route))
        for p in points:
            for i in range(max(1, p - 4), min(180, p + 3)):
                for j in range(i + 1, min(i + 9, 180)):
                    if geo.group.get(route[i], -1) != geo.group.get(route[j], -1):
                        continue
                    # Include a two-target exchange here and a contiguous
                    # reversal with the same exterior visit sets.
                    for middle in ((route[j], *route[i + 1:j], route[i]), route[i:j + 1][::-1]):
                        q = (*route[:i], *middle, *route[j + 1:])
                        edges = tuple(pairwise(q))
                        changes = [e for e in edges if e not in original]
                        if not changes or any(not allowed[e] for e in changes) or sum(not normal[e] for e in edges) > 5:
                            continue
                        cost = sum(geo.floor[e] / 100. for e in changes) + .05 * abs(i - p)
                        proposals[q] = (p, cost)
    by_point = Counter()
    out = []
    for q, (point, _) in sorted(proposals.items(), key=lambda x: (x[1][1], x[0])):
        if by_point[point] >= max(1, count // len(points)):
            continue
        by_point[point] += 1
        out.append(q)
    return out


def price(udp, key, item, sequence, stop):
    edges, classes, _, _ = key
    _, lo, hi, _, _, _ = item
    cfg = SimpleNamespace(guard=.000025, samples=8, starts=7, branch_starts=5, maxiter=60, evolve=10)
    fit, choices, branches, count = joint.optimize_pair(edges, classes, lo, hi, (), cfg,
                                                        11681 + 113 * sequence, stop)
    events = set()
    for rows in choices:
        for k, (a, b, d, t, dv) in enumerate(rows):
            cap = udp.dv_threshold_exception if classes[k] else udp.dv_threshold
            if dv <= cap:
                dv = float(udp.compute_transfer(a, b, d, t))
                if 0 <= dv <= cap and d >= 0 and t >= udp.min_tof:
                    events.add((a, b, d, t, dv))
    return fit, events, sum(branches.values()), count


def run(args):
    start = time.monotonic()
    stop = start + args.seconds
    u = load_evaluator("medium")
    _, seed, _ = read_record("medium", args.seed)
    report, _ = audit(u, seed)
    if not report["strict_valid"]:
        raise ValueError("Seed failed strict replay")
    best = report["fitness"][0]
    grid, extra, routes, _, _ = data_inputs(args, u, seed)
    for f in args.parent:
        _, sol, _ = read_record("medium", f)
        report, dv = audit(u, sol)
        if not report["strict_valid"]:
            raise ValueError(f"Parent failed strict replay: {f}")
        route = tuple(sol["path"])
        rows = [(*edge, d, t, v) for edge, d, t, v in zip(pairwise(route), sol["dep"], sol["tof"], dv)]
        routes.insert(1, route)
        for a, b, d, t, v in rows:
            extra[a, b].add((d, t, v))
    g = Geometry(u.tomato_orbital_parameters)
    routes = list(dict.fromkeys(routes))
    additions = variants(routes, g, args.focus, args.variants) if args.variants else []
    dag = TourGraph([*routes, *additions], g.floor)
    print("GRAPH", len(routes), len(additions), len(dag.nodes), sum(map(len, dag.links.values())), flush=True)

    def bank():
        return Contacts(u, *make_tables(grid, {e: sorted(rows) for e, rows in extra.items()}, 181,
                                         u.dv_threshold, u.dv_threshold_exception, u.min_tof, args.deadline, sparse=True))

    contacts = bank()
    seen, archive = set(), {}
    previous = set()
    all_results, all_events = [], set()
    args.out.mkdir(parents=True, exist_ok=False)
    joint.WORKER_UDP = u
    joint.WORKER_ANCHORS = {}
    for generation in range(args.rounds + 1):
        joint.WORKER_INDEX = contacts
        forward = dag.propagate(contacts, args.deadline)
        full = sorted(dag.complete(forward), key=lambda z: (z[-1][2] + z[-1][3], sum(q[3] for q in z)))
        earlier = set()
        for rows in full:
            before = best
            best = publish(args, rows, best, {"strategy": "visited-set recombination", "round": generation})
            if best < before:
                earlier.add(signature(rows))
        for rows in sorted(full, key=lambda z: sum(q[3] for q in z))[:5]:
            if signature(rows) not in earlier:
                preserve(args, u, rows, archive, best + args.archive_slack)
        print("PASS", generation, "complete", len(full), "best", best, "reachable", len(forward),
              "flight", min((sum(q[3] for q in z) for z in full), default=None), flush=True)
        if generation == args.rounds or time.monotonic() >= stop - 6.:
            break
        deadline = args.target if generation == 0 else min(args.target, best - .01)
        backward = dag.propagate(contacts, deadline, True)
        if not backward:
            break
        if args.subsets or args.move_exception:
            width_time = 45. if args.move_exception else 25.
            pool = dict(subset_windows(dag, contacts, forward, backward, args.focus,
                                       min(stop - 25., time.monotonic() + width_time), args.move_exception))
        else:
            pool = dag.windows(contacts, forward, backward, args.seam_width, stop - 7.)
        choices = [(k, v) for k, v in sorted(pool.items(), key=lambda p: (p[1][0], p[0])) if k not in seen]
        print("DEADLINE", deadline, "backward", len(backward), "novel windows", len(choices),
              "first", [(r[0], round(v[1], 5), round(v[2], 5), round(v[0], 4)) for r, v in choices[:5]], flush=True)
        cap = min(stop - 5., time.monotonic() + args.seconds / (args.rounds + 1))
        families, regions = Counter(), Counter()
        done = 0
        for key, item in choices:
            if time.monotonic() >= cap or done >= args.fits:
                break
            edges = key[0]
            region = item[-1] // 20
            if families[edges] >= 2 or regions[region] >= 8:
                continue
            families[edges] += 1
            regions[region] += 1
            seen.add(key)
            done += 1
            fit, rows, branch_count, calls = price(u, key, item, len(all_results),
                                                  min(cap, time.monotonic() + 4.))
            residual = fit[0][0] if fit else None
            all_results.append({"edges": edges, "flags": key[1], "lo": item[1], "hi": item[2], "depth": item[-1],
                                "target": deadline, "max_excess": residual, "calls": calls,
                                "branches": branch_count, "best": fit[1] if fit else None})
            if residual == 0.:
                best = publish(args, (*item[3], *fit[1], *item[4]), best,
                               {"strategy": "joint phase contact on the tour graph", "round": generation})
            for a, b, d, t, v in rows:
                if d + t <= args.deadline and (d, t, v) not in extra[a, b]:
                    extra[a, b].add((d, t, v))
                    all_events.add((a, b, d, t, v))
        print("PRICED", done, "events", len(all_events), "best", best, flush=True)
        if previous == all_events:
            break
        previous = all_events.copy()
        contacts = bank()
    if args.pareto:
        last_labels = dag.flight_front(contacts, min(args.deadline, best + args.archive_slack))
        for _, flight, rows in sorted(last_labels, key=lambda q: q[1]):
            best = publish(args, rows, best, {"strategy": "Pareto flight/clock recombination"})
            preserve(args, u, rows, archive, best + args.archive_slack)
        print("PARETO", len(last_labels), "minimum flight", min((q[1] for q in last_labels), default=None),
              "retained orders", len(archive), flush=True)
    rows = defaultdict(list)
    for row in sorted(all_events):
        rows[f"{row[0]},{row[1]}"].append(row)
    atomic_json(args.out / "events.json", {"rows": rows})
    atomic_json(args.out / "summary.json", {"best": best, "elapsed": time.monotonic() - start,
                                           "nodes": len(dag.nodes), "trials": all_results, "retained": len(archive)})
    print("DONE", best, "retained", len(archive), "seconds", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("seed", "bank", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("parent", "events", "witnesses"):
        p.add_argument(f"--{name}", type=Path, action="append", default=[])
    p.add_argument("--archive", type=Path)
    p.add_argument("--archive-count", type=int, default=0)
    p.add_argument("--witness-count", type=int, default=4)
    p.add_argument("--archive-slack", type=float, default=1.)
    p.add_argument("--deadline", type=float, default=173.)
    p.add_argument("--target", type=float, default=171.99)
    p.add_argument("--focus", type=int, nargs="+", default=[87, 113, 121, 129, 134, 137])
    p.add_argument("--variants", type=int, default=48)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--subsets", action="store_true")
    p.add_argument("--pareto", action="store_true")
    p.add_argument("--move-exception", type=int, nargs=2, metavar=("FROM", "TO"))
    p.add_argument("--fits", type=int, default=30)
    p.add_argument("--seam-width", type=int, choices=range(2, 6), default=4)
    p.add_argument("--seconds", type=float, default=130.)
    args = p.parse_args()
    args.move_exception = tuple(args.move_exception) if args.move_exception else None
    run(args)
