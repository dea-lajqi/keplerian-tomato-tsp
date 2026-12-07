"""Bounded Easy search over degree-propagated high-shell path covers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import fcntl
from functools import lru_cache
from hashlib import sha256
import heapq
from itertools import combinations, pairwise, permutations, product
import json
import math
import os
from pathlib import Path
import random
import resource
import signal
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import minimize

from easy_block_dp import Lookup, release
from easy_continuous_dp import Oracle, schedule as continuous_schedule
from easy_exact_global import make_tables
from easy_joint_seams import branch_values
from easy_relaxed_routes import polish
from global_event_easy import fit_transfer_window, geometry
from main_submission import ROOT, audit, candidate_schedule, load_evaluator, read_record
from medium_autonomous.storage import atomic_json, read_json
from pareto_easy import BudgetExpired


MU = 4.9048695e12
PRIORITY_EDGES = ((24, 6), (40, 44), (13, 20), (22, 13), (37, 30))


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def mask_of(nodes):
    return sum(1 << node for node in set(nodes))


def undirected(a, b):
    return (a, b) if a < b else (b, a)


def reach(start, adjacency):
    visited = pending = 1 << start
    while pending:
        bit = pending & -pending
        pending ^= bit
        unseen = adjacency[bit.bit_length() - 1] & ~visited
        pending |= unseen
        visited |= unseen
    return visited


def paths_from_edges(chosen, nodes):
    unseen = set(nodes)
    paths = []
    for start in nodes:
        if start not in unseen or chosen[start].bit_count() > 1:
            continue
        path = [start]
        unseen.remove(start)
        current = start
        while True:
            next_node = next((b for b in bits(chosen[current]) if b in unseen), None)
            if next_node is None:
                break
            path.append(next_node)
            unseen.remove(next_node)
            current = next_node
        paths.append(tuple(path))
    return paths if not unseen else None


def select(a, b, available, chosen, need):
    if need[a] <= 0 or need[b] <= 0 or reach(a, chosen) & (1 << b):
        return False
    available[a] &= ~(1 << b)
    available[b] &= ~(1 << a)
    chosen[a] |= 1 << b
    chosen[b] |= 1 << a
    need[a] -= 1
    need[b] -= 1
    return True


def propagate(nodes, available, chosen, need, desired, components):
    """Enforce required final degree before branching on any residual port."""
    changed = True
    while changed:
        changed = False
        for a in nodes:
            count = available[a].bit_count()
            if not 0 <= need[a] <= count:
                return False
            if count and need[a] == 0:
                for b in bits(available[a]):
                    available[b] &= ~(1 << a)
                available[a] = 0
                changed = True
            elif count and count == need[a]:
                for b in bits(available[a]):
                    if not select(a, b, available, chosen, need):
                        return False
                changed = True
    union = [a | b for a, b in zip(available, chosen)]
    unseen = mask_of(nodes)
    found = 0
    while unseen:
        group = reach((unseen & -unseen).bit_length() - 1, union)
        if not any(desired[a] < 2 for a in bits(group)):
            return False
        unseen &= ~group
        found += 1
    return found <= components


def cover_root(nodes, graph, ports, bridge, components):
    """Ports count externally occupied incidences, including the high endpoint."""
    wanted = [2 - ports.get(a, 0) for a in range(len(graph))]
    available = list(graph)
    chosen = [0] * len(graph)
    need = wanted.copy()
    if any(wanted[a] < 0 for a in nodes):
        return None
    if bridge and not select(*bridge, available, chosen, need):
        return None
    if not propagate(nodes, available, chosen, need, wanted, components):
        return None
    return available, chosen, need, wanted


def forced_runs(nodes, chosen, bridge):
    internal = chosen.copy()
    if bridge:
        a, b = bridge
        internal[a] &= ~(1 << b)
        internal[b] &= ~(1 << a)
    return tuple(path for path in paths_from_edges(internal, nodes) if len(path) > 1)


def covers(nodes, root, components, limit, stats, check, preferred=frozenset()):
    stack = [root[:3]]
    desired = root[3]
    while stack and stats["nodes"] < limit:
        check()
        available, chosen, need = stack.pop()
        stats["nodes"] += 1
        if not propagate(nodes, available, chosen, need, desired, components):
            stats["rejected"] += 1
            continue
        undecided = [u for u in nodes if need[u]]
        if not undecided:
            paths = paths_from_edges(chosen, nodes)
            if paths is not None and len(paths) == components:
                yield paths
            continue
        a = min(undecided, key=lambda u: (math.comb(available[u].bit_count(), need[u]), u))
        neighbors = tuple(bits(available[a]))
        choices = sorted(combinations(neighbors, need[a]), key=lambda group:
                         (-sum(undirected(a, b) in preferred for b in group), group))
        for chosen_neighbors in reversed(choices):
            av, used, left = available.copy(), chosen.copy(), need.copy()
            require = set(chosen_neighbors)
            if not all(select(a, b, av, used, left) for b in chosen_neighbors):
                stats["rejected"] += 1
                continue
            for b in neighbors:
                if b not in require:
                    av[a] &= ~(1 << b)
                    av[b] &= ~(1 << a)
            stack.append((av, used, left))
    stats["unresolved_nodes"] = len(stack)


def test_propagation():
    rng = random.Random(8651)
    tested = 0
    for n in range(3, 7):
        nodes = tuple(range(n))
        for _ in range(10):
            edges = {e for e in combinations(nodes, 2) if rng.random() < .58}
            fixed = rng.choice(sorted(edges)) if edges and tested % 3 == 0 else None
            ports = Counter(rng.sample(nodes, 4 if tested % 2 and n >= 4 else 2))
            components = sum(ports.values()) // 2
            graph = [mask_of(b if a == v else a for a, b in edges if v in (a, b)) for v in nodes]
            expected = set()
            for selection in combinations(sorted(edges), n - components):
                degrees = Counter(v for edge in selection for v in edge)
                if (fixed and fixed not in selection) or any(degrees[v] != 2 - ports[v] for v in nodes):
                    continue
                adj = [mask_of(b if a == v else a for a, b in selection if v in (a, b)) for v in nodes]
                if paths_from_edges(adj, nodes) is not None:
                    expected.add(frozenset(selection))
            root = cover_root(nodes, graph, ports, fixed, components)
            observed = set()
            if root:
                observed = {frozenset(undirected(*edge) for path in paths for edge in pairwise(path))
                            for paths in covers(nodes, root, components, 20000, Counter(), lambda: None)}
            if observed != expected:
                raise AssertionError((edges, fixed, ports, expected, observed))
            tested += 1
    return tested


def graph_inputs(udp):
    (normal, allowed), combined = geometry(udp, MU)
    axis, ecc, inc, raan = udp.tomato_orbital_parameters[:, :4].T
    radius = axis * (1 + ecc)
    pole = np.column_stack([np.sin(inc) * np.sin(raan), -np.sin(inc) * np.cos(raan), np.cos(inc)])
    momentum = np.sqrt(MU * axis * (1 - ecc * ecc))[:, None] * pole
    floor = np.linalg.norm(momentum[:, None] - momentum[None, :], axis=2) / np.maximum.outer(radius, radius)
    angular_graph = floor <= udp.dv_threshold + 1e-5
    np.fill_diagonal(angular_graph, False)
    if np.any(normal & ~angular_graph) or np.any(combined + 1e-5 < floor):
        raise ValueError("Angular-momentum cross-check disagrees with geometry")
    high = tuple(np.flatnonzero(axis > 2 * min(axis)).tolist())
    low = set(range(len(axis))) - set(high)
    groups = []
    while low:
        node = min(low)
        group = tuple(sorted({node, *np.flatnonzero(normal[node]).tolist()}))
        if len(group) != 3 or not set(group) <= low:
            raise ValueError("Expected disjoint low triples")
        groups.append(group)
        low.difference_update(group)
    high_mask = mask_of(high)
    graph = [mask_of(np.flatnonzero(row).tolist()) & high_mask for row in normal]
    lower_degrees = [int(angular_graph[node, high].sum()) for node in high]
    if len(high) != 40 or len(groups) != 3 or lower_degrees.count(2) != 24 or sum(graph[a].bit_count() == 2 for a in high) != 24:
        raise ValueError("Unexpected Easy normal graph")
    return high, tuple(groups), normal, allowed, graph, floor, combined


def shape(route, high_set, group_index):
    low_order, ports, crossings, high_blocks = [], [], [], []
    run = []
    is_high = route[0] in high_set
    for i, node in enumerate(route):
        if (node in high_set) != is_high:
            (high_blocks if is_high else low_order).append(tuple(run))
            a, b = route[i - 1:i + 1]
            crossings.append((a, b))
            ports.append(a if is_high else b)
            is_high = not is_high
            run = []
        run.append(node)
    (high_blocks if is_high else low_order).append(tuple(run))
    families = tuple(group_index[low[0]] for low in low_order)
    end = route[0] if route[0] in high_set else route[-1] if route[-1] in high_set else None
    return families, tuple(low_order), tuple(ports), tuple(crossings), end, tuple(high_blocks)


def directed_chunks(route, forced):
    """Partition route edges while sharing boundary nodes between chunks."""
    stream = []
    start = 0
    for i, edge in enumerate(pairwise(route)):
        if undirected(*edge) not in forced:
            if i > start:
                stream.append(route[start:i + 1])
            stream.append(route[i:i + 2])
            start = i + 1
    if start < len(route) - 1:
        stream.append(route[start:])
    return tuple(stream)


def oriented(paths, pairs):
    chosen = []
    for start, end in pairs:
        for path in paths:
            if (path[0], path[-1]) == (start, end):
                chosen.append(path)
                break
            if (path[-1], path[0]) == (start, end):
                chosen.append(path[::-1])
                break
        else:
            return None
    return chosen if len({min(p, p[::-1]) for p in chosen}) == len(paths) else None


def assemble(groups, ports, paths, allowed):
    options = []
    for i, group in enumerate(groups):
        incoming = ports[2 * i - 1] if i else None
        outgoing = ports[2 * i] if 2 * i < len(ports) else None
        options.append([p for p in permutations(group) if
                        (incoming is None or allowed[incoming, p[0]]) and
                        (outgoing is None or allowed[p[-1], outgoing])])
    for low in product(*options):
        yield sum(((*group, *(paths[i] if i < len(paths) else ()))
                   for i, group in enumerate(low)), ())


def cartesian_priority(choices, limit):
    """Enumerate low additive ranks without materializing the product."""
    start = (0,) * len(choices)
    heap = [(0, start)]
    seen = {start}
    for _ in range(limit):
        if not heap:
            break
        _, indices = heapq.heappop(heap)
        yield tuple(pool[i] for pool, i in zip(choices, indices))
        for j, i in enumerate(indices):
            if i + 1 >= len(choices[j]):
                continue
            following = (*indices[:j], i + 1, *indices[j + 1:])
            if following not in seen:
                seen.add(following)
                heapq.heappush(heap, (sum(following), following))


def as_solution(legs):
    return {"path": [legs[0][0], *(leg[1] for leg in legs)],
            "dep": [leg[2] for leg in legs], "tof": [leg[3] for leg in legs]}


def witness_rows(solution, costs):
    return tuple((*edge, d, f, v) for edge, d, f, v in
                 zip(pairwise(solution["path"]), solution["dep"], solution["tof"], costs))


def finish(legs):
    return legs[-1][2] + legs[-1][3]


def token(value):
    return sha256(repr(value).encode()).hexdigest()[:20]


class EndPhase(Exception):
    pass


class EventBank:
    def __init__(self, udp, verified, anchors, horizon):
        self.udp = udp
        self.horizon = horizon
        self.normal = udp.dv_threshold
        self.cap = udp.dv_threshold_exception
        self.minimum = udp.min_tof
        self.n = udp.n_tomatoes
        self.base = Lookup(verified, anchors, self.n, self.normal, self.cap, self.minimum, horizon)
        self.local = defaultdict(set)
        self.local_lookup = {}
        self.empty = np.empty((0, 5))

    def add(self, leg):
        a, b, d, f, v = leg
        if (d < 0 or f < self.minimum or d + f > self.horizon or not 0 <= v <= self.cap or
                (d, f, v) in self.local[a, b]):
            return False
        self.local[a, b].add((d, f, v))
        self.local_lookup.pop((a, b), None)
        return True

    def get(self, a, b, spent, ready):
        options = [self.base.get(a, b, spent, ready)]
        if self.local.get((a, b)):
            if (a, b) not in self.local_lookup:
                self.local_lookup[a, b] = Lookup(self.empty, {(a, b): list(self.local[a, b])}, self.n,
                                                  self.normal, self.cap, self.minimum, self.horizon)
            options.append(self.local_lookup[a, b].get(a, b, spent, ready))
        return min((item for item in options if item is not None), default=None)

    def latest(self, a, b, spent, due):
        options = []
        for lookup in (self.base, self.local_lookup.get((a, b))):
            table = lookup.tables.get((a, b, spent)) if lookup is not None else None
            if table is not None:
                rows, ends, _ = table
                hits = np.flatnonzero(ends <= due)
                if len(hits):
                    d, tof, dv = map(float, rows[hits[-1]])
                    options.append((d, tof, dv))
        for d, tof, dv in self.local.get((a, b), ()):
            if int(dv > self.normal) == spent and release(d, tof) <= due:
                options.append((d, tof, dv))
        return max(options, default=None)

    def ranked_rows(self, a, b, ready, cap, lookback):
        pieces = []
        for spent in range(1 + int(cap > self.normal)):
            table = self.base.tables.get((a, b, spent))
            if table is not None:
                z = table[0]
                lo, hi = np.searchsorted(z[:, 0], (max(0., ready - lookback), ready + 2.4))
                pieces.append(z[lo:hi])
        if self.local.get((a, b)):
            pieces.append(np.asarray(list(self.local[a, b]), dtype=float))
        return np.concatenate(pieces) if pieces else np.empty((0, 3))


class Timing:
    def __init__(self, bank, normal):
        self.bank = bank
        self.normal = normal

    @lru_cache(maxsize=22000)
    def chain(self, nodes, ready, spare, only_optional):
        """One exact earliest sampled label per optional-exception count."""
        states = {0: (ready, ())}
        for a, b in pairwise(nodes):
            mandatory = not self.normal[a, b]
            nxt = {}
            for used, (clock, pre) in states.items():
                kinds = (1,) if mandatory else (0, 1) if (
                    used < spare and (not only_optional or (a, b) == only_optional)) else (0,)
                for kind in kinds:
                    extra = used + int(kind and not mandatory)
                    found = self.bank.get(a, b, kind, clock)
                    if found is not None and (extra not in nxt or found[0] < nxt[extra][0]):
                        nxt[extra] = found[0], (*pre, found[1])
            states = nxt
            if not states:
                break
        return tuple(states.items())

    def route(self, chunks, spare, only_optional=(), initial=(0, 0., ())):
        used, clock, chain = initial
        states = {used: (clock, chain)}
        depth = len(chain)
        for nodes in chunks:
            nxt = {}
            # Fewer used exceptions may preserve a new subsequent branch.
            for used, (clock, prefix) in states.items():
                for extra, (next_clock, suffix) in self.chain(nodes, clock, spare - used, only_optional):
                    total = used + extra
                    if total not in nxt or next_clock < nxt[total][0]:
                        nxt[total] = next_clock, (*prefix, *suffix)
            if not nxt:
                return None, depth
            states = nxt
            depth += len(nodes) - 1
        return min((row[1] for row in states.values()), key=finish), depth

    def one_hole(self, route, deadline):
        edges = list(pairwise(route))
        spare = 5 - sum(not self.normal[edge] for edge in edges)
        if spare < 0:
            return []
        forward = {0: (0., ())}
        for i, (a, b) in enumerate(edges):
            nxt = {}
            for used, (clock, legs) in forward.items():
                for extra, (reached, suffix) in self.chain((a, b), clock, spare - used, ()):
                    total = used + extra
                    if total not in nxt or reached < nxt[total][0]:
                        nxt[total] = reached, (*legs, *suffix)
            if not nxt:
                break
            forward = nxt
        else:
            return []
        reverse = {0: (deadline, ())}
        for x, y in reversed(edges[i + 1:]):
            updated = {}
            mandatory = not self.normal[x, y]
            for used, (clock, legs) in reverse.items():
                kinds = (1,) if mandatory else (0, 1) if used < spare else (0,)
                for kind in kinds:
                    t = self.bank.latest(x, y, kind, clock)
                    spend = used + int(kind and not mandatory)
                    if t is not None and (spend not in updated or t[0] > updated[spend][0]):
                        updated[spend] = t[0], ((x, y, *t), *legs)
            reverse = updated
            if not reverse:
                return []
        return sorted(((due - ready, i, ready, due, a, b, not self.normal[a, b] or ef + eb < spare,
                        prefix, suffix) for ef, (ready, prefix) in forward.items()
                       for eb, (due, suffix) in reverse.items() if ef + eb <= spare),
                      key=lambda row: -row[0])


class Pilot:
    def __init__(self, args):
        self.args = args
        self.root = args.out
        self.file = self.root / "state.json"
        self.udp = load_evaluator("easy")
        _, self.seed, self.seed_hash = read_record("easy", args.seed)
        report, costs = audit(self.udp, self.seed)
        if not report["strict_valid"] or report["fitness"][1:] != [0.] * 4:
            raise ValueError("The Easy pilot requires a strict incumbent")
        self.seed_legs = witness_rows(self.seed, costs)
        self.control_finish = report["fitness"][0]
        self.direction_counts = Counter()
        self.hist = set()
        self.hist_orders = set()
        self.hist_seeds = []
        self.branches = set()
        self.seen = set()
        self.pool = {}
        self.overlay = []
        self.stopping = False
        self.last_progress = time.monotonic()
        self.stats = Counter()
        (self.high, self.groups, self.normal, self.allowed, self.graph,
         self.floor, self.combined) = graph_inputs(self.udp)
        self.high_set = set(self.high)
        self.group_index = {a: i for i, group in enumerate(self.groups) for a in group}
        self.priorities = tuple(dict.fromkeys((*PRIORITY_EDGES,
            *self.allocation(tuple(self.seed["path"]), self.seed_legs))))
        self.eligible_ports = {i: tuple(a for a in self.high if any(self.allowed[a, b] for b in low))
                               for i, low in enumerate(self.groups)}
        self.config = {"seed": str(args.seed), "seed_sha256": self.seed_hash,
                       "history": str(args.history), "bank": str(args.bank),
                       "structure_seconds": args.structure_seconds,
                       "refine_seconds": args.refine_seconds, "extension_seconds": args.extension_seconds}
        if args.resume:
            self.state = read_json(self.file)
            if self.state["config"] != self.config:
                raise ValueError("Resume with the original pilot inputs")
            self.branches.update(self.state["branches"])
            self.stats.update(self.state["counts"])
            self.direction_counts.update(self.state["directions"])
            self.pool.update(self.state["pool"])
            old_overlay = self.root / "overlay.json"
            if old_overlay.is_file():
                self.overlay.extend(tuple(row) for row in read_json(old_overlay))
            _, saved, _ = read_record("easy", self.state["record"])
            verify, _ = audit(self.udp, saved)
            if not verify["strict_valid"] or verify["fitness"][0] != self.state["best"]:
                raise ValueError("Checkpoint record failed strict replay")
        else:
            now = time.time()
            self.state = {"config": self.config, "phase": "structure", "best": self.control_finish,
                          "record": str(args.seed), "records": [], "refinements": {}, "created": now,
                          "ends": now + args.structure_seconds, "strongest_signal": None,
                          "coverage": {}, "finished_reason": None}

    def log(self, message):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
        with (self.root / "progress.log").open("a", encoding="utf-8") as handle:
            print(line, file=handle)
        print(line, flush=True)

    def save(self, status="running"):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        self.state.update(status=status, counts=dict(self.stats), directions=dict(self.direction_counts),
                          branches=sorted(self.branches), pool=self.pool, pid=os.getpid(),
                          elapsed=round(time.time() - self.state["created"], 3), peak_rss_upper_mib=round(peak / 1024, 3))
        atomic_json(self.file, self.state)

    def stop(self, *_):
        self.stopping = True

    def check(self):
        if self.stopping or time.time() >= self.state["ends"]:
            raise EndPhase
        if time.monotonic() - self.last_progress >= 60.:
            self.save()
            self.log(f"PROGRESS {self.state['phase']} branches={len(self.branches)} "
                     f"signatures={self.stats['tested_signatures']} best={self.state['best']:.12f} "
                     f"events={len(self.overlay)} rss_upper_mib={self.state['peak_rss_upper_mib']}")
            self.last_progress = time.monotonic()

    def allocation(self, route, legs):
        cross = {edge for edge in pairwise(route) if (edge[0] in self.high_set) != (edge[1] in self.high_set)}
        return tuple(tuple(leg[:2]) for leg in legs if isinstance(leg[-1], (float, int)) and
                     leg[-1] > self.udp.dv_threshold and tuple(leg[:2]) not in cross)

    def shape(self, route):
        return shape(route, self.high_set, self.group_index)

    @lru_cache(maxsize=18000)
    def layout(self, route, optional):
        family, low, ports, crossings, end, _ = self.shape(route)
        if len(ports) not in (4, 5) or len(set(family)) != 3:
            return None
        if any(tuple(sorted(p)) not in self.groups for p in low):
            return None
        if (len(ports) == 5) != (end is not None) or len(optional) > 5 - len(ports):
            return None
        if any(not self.allowed[a, b] for a, b in pairwise(route)):
            return None
        external = Counter(ports)
        if end is not None:
            external[end] += 1
        bridge = next((undirected(*edge) for edge in optional if set(edge) <= self.high_set), None)
        forced_root = cover_root(self.high, self.graph, external, bridge, len(ports) // 2 + int(end is not None))
        if forced_root is None:
            return None
        forced = forced_runs(self.high, forced_root[1], bridge)
        force_edges = {undirected(*edge) for p in forced for edge in pairwise(p)}
        if not force_edges <= {undirected(*edge) for edge in pairwise(route)}:
            return None
        chunks = directed_chunks(route, force_edges)
        if sum(len(p) - 1 for p in chunks) != len(route) - 1:
            raise ValueError("Forced-chain expansion did not recover route length")
        signature = low, end, crossings, optional, tuple(p for p in chunks if len(p) > 2 or
                     undirected(*p[:2]) in force_edges)
        return signature, chunks, len(force_edges)

    def historical(self):
        summary = self.root / "history.json"
        if summary.is_file():
            stored = read_json(summary)
            self.hist.update(stored["signature_ids"])
            self.hist_orders.update(tuple(order) for order in stored["orders"])
            self.hist_seeds = [tuple(route) for route in stored["seed_orders"]]
            return
        rows = []
        for file in sorted(self.args.history.glob("easy_*.json")):
            try:
                _, solution, _ = read_record("easy", file)
                data = read_json(file)
            except (ValueError, KeyError, OSError, TypeError):
                continue
            rows.append((solution["path"], data.get("transfers"), data.get("validation", {}).get("strict_valid")))
        for file in sorted(self.args.history.glob("*/easy_exact_global_invalid_*.json")):
            data = read_json(file)
            if "solution" in data:
                rows.append((data["solution"]["path"], data.get("transfers"), False))
        for file in sorted(self.args.history.glob("relaxed_proposals_*.json")):
            for row in read_json(file):
                rows.append((row["proposal"]["path"], None, False))
        # A complete reconstructed infeasible route is still evidence that an
        # order was previously tried. Raw local trials do not define a full order.
        for file in sorted(self.args.history.glob("joint-seams-*/infeasible-*.json")):
            self.check()
            data = read_json(file)
            rows.append((data["solution"]["path"], data.get("transfers"), False))
        distinct = set()
        patterns, families, breaks, orientation = Counter(), Counter(), Counter(), Counter()
        legal_families = Counter()
        measured_breaks = set()
        measured_chains = set()
        strict_orders = []
        for path, legs, strict in rows:
            route = tuple(path)
            if sorted(route) != list(range(self.udp.n_tomatoes)):
                continue
            self.hist_orders.add(route)
            optional = self.allocation(route, legs) if legs else tuple(
                edge for edge in pairwise(route) if not self.normal[edge] and set(edge) <= self.high_set)
            identity = (route, optional)
            if identity in distinct:
                continue
            distinct.add(identity)
            layout = self.layout(route, optional)
            family = len(self.shape(route)[2])
            families[str(family)] += 1
            patterns[str(self.shape(route)[0])] += 1
            breaks[str(optional)] += 1
            if layout is not None:
                sig = layout[0]
                self.hist.add(token(sig))
                legal_families[str(family)] += 1
                measured_breaks.update(optional)
                for chain in sig[-1]:
                    orientation[str(chain)] += 1
                    measured_chains.add(chain)
            if strict is True or family in (4, 5) and legs and all(isinstance(row[-1], (float, int)) and
                    0 <= row[-1] <= self.udp.dv_threshold_exception for row in legs):
                strict_orders.append(route)
        self.hist_seeds = list(dict.fromkeys(strict_orders))[:45]
        all_group_orders = set(permutations(range(3)))
        counted = {self.shape(route)[0] for route in self.hist_orders}
        optional_pairs = {(a, b) for a, b in permutations(range(self.udp.n_tomatoes), 2) if
                          self.allowed[a, b] and ((a in self.high_set and b in self.high_set) or
                          (a in self.group_index and self.group_index.get(b) == self.group_index[a]))}
        atomic_json(summary, {"orders": sorted(self.hist_orders), "seed_orders": self.hist_seeds,
                    "signature_ids": sorted(self.hist), "family_counts": dict(families), "breaks": dict(breaks),
                    "low_orders": dict(patterns), "absent_low_orders": sorted(all_group_orders - counted),
                    "eligible_signature_family_counts": dict(legal_families),
                    "unseen_optional_pairs": sorted(optional_pairs - measured_breaks),
                    "unseen_reverse_chains": sorted(p[::-1] for p in measured_chains if p[::-1] not in measured_chains),
                    "directed_chains": dict(orientation), "route_variants": len(distinct)})
        self.log(f"HISTORY distinct_orders={len(self.hist_orders)} signatures={len(self.hist)} families={dict(families)}")

    def initialize_bank(self):
        horizon = max(112., self.control_finish + 2.0)
        anchors = defaultdict(set)
        for leg in self.seed_legs:
            anchors[leg[:2]].add(leg[2:])
        source = self.args.history
        for file in sorted(source.glob("easy_*.json")):
            if "invalid" in file.name:
                continue
            try:
                data = read_json(file)
                for a, b, d, f, v in data.get("transfers", ()):
                    if d + f <= horizon and 0. <= v <= self.udp.dv_threshold_exception:
                        anchors[int(a), int(b)].add((d, f, v))
            except (ValueError, KeyError, TypeError, OSError):
                continue
        # Reuse prior verified event overlays. Only the latest two joint
        # rounds and the phase atlas are needed for the initial search.
        latest = sorted(source.glob("joint-seams-*"), key=lambda p: p.stat().st_mtime_ns)[-2:]
        atlases = sorted(source.glob("adaptive-phase-*"))[-1:]
        for directory in (*latest, *atlases):
            for file in sorted(directory.glob("events-*.npz")):
                self.check()
                with np.load(file, allow_pickle=False) as f:
                    rows = f["events"]
                for a, b, d, tof, dv in rows:
                    if d + tof <= horizon and 0. <= dv <= self.udp.dv_threshold_exception:
                        anchors[int(a), int(b)].add((float(d), float(tof), float(dv)))
        self.stats["archived_anchor_events"] = sum(map(len, anchors.values()))
        extras = {edge: sorted(rows) for edge, rows in anchors.items()}
        with np.load(self.args.bank, allow_pickle=False) as f:
            if f["instance"].item() != "easy" or f["verification"].item() != "passed":
                raise ValueError("Expected the verified Easy compact event bank")
            verified = f["events"]
        self.bank = EventBank(self.udp, verified, extras, horizon)
        for leg in self.overlay:
            self.bank.add(leg)
        self.timing = Timing(self.bank, self.normal)
        route = tuple(self.seed["path"])
        optional = self.allocation(route, self.seed_legs)
        sig, chunks, count = self.layout(route, optional)
        expanded = (chunks[0][0], *(node for chunk in chunks for node in chunk[1:]))
        if expanded != route:
            raise ValueError("The incumbent does not expand from its forced runs")
        replay, depth = self.timing.route(chunks, 5 - sum(not self.normal[e] for e in pairwise(route)))
        if replay is None or finish(replay) > self.control_finish + 1e-10:
            raise ValueError("Seed positive control failed in the chain scheduler")
        # Cross-check the same witness with the existing sparse epoch tables.
        epochs, indexed, _ = make_tables(verified, extras, self.udp.n_tomatoes, self.udp.dv_threshold,
                                        self.udp.dv_threshold_exception, self.udp.min_tof, horizon, sparse=True)
        labels = {0: int(np.searchsorted(epochs, 0.))}
        for a, b in pairwise(route):
            updated = {}
            for used, clock in labels.items():
                for kind in range(1 + int(used < 5)):
                    rows = indexed.get((kind, a, b))
                    if rows is None:
                        continue
                    idx = int(np.searchsorted(rows[:, 0], clock))
                    if idx < len(rows):
                        target = int(rows[idx, 1])
                        updated[used + kind] = min(target, updated.get(used + kind, len(epochs)))
            labels = updated
        epoch_finish = float(epochs[min(labels.values())]) if labels else math.inf
        if epoch_finish > self.control_finish + 1e-10:
            raise ValueError("Sparse epoch tables lost the incumbent control")
        if not (self.root / "control.json").exists():
            atomic_json(self.root / "control.json", {"seed": str(self.args.seed), "seed_sha256": self.seed_hash,
                        "finish": self.control_finish, "sampled_finish": finish(replay),
                        "sparse_table_finish": epoch_finish, "signature": sig, "forced_edges": count,
                        "compressed_high_units": len(self.high) - count, "forced_chains": sig[-1],
                        "expanded_order": expanded,
                        "exact_seed_exceptions": [leg for leg in self.seed_legs if leg[-1] > self.udp.dv_threshold],
                        "angular_graph_high_degrees": dict(Counter(int((self.floor[a, self.high] <= 100.00001).sum()) - 1 for a in self.high)),
                        "low_triples": self.groups, "brute_force_checks": test_propagation()})
        self.control_chunks = chunks
        self.log(f"CONTROL {depth} transfers {self.control_finish:.12f} sampled={finish(replay):.12f} "
                 f"forced_edges={count} high_units={len(self.high) - count}")
        self.consider(route, chunks, count, True)

    def entries(self):
        counts = Counter()
        known = []
        original = tuple(self.seed["path"])
        for route in (original, *self.hist_seeds):
            if route[0] in self.high_set:
                route = route[::-1]
            order, _, crossings, _, end, _ = self.shape(route)
            if len(order) != 3 or len(set(order)) != 3 or len(crossings) not in (4, 5):
                continue
            g = (*crossings, end) if end is not None else crossings
            counts.update(g)
            item = order, g
            if item not in known:
                known.append(item)

        def ranked(nodes):
            return tuple(sorted(nodes, key=lambda a: (-counts[a], self.graph[a].bit_count(), a)))

        high_breaks = [edge for edge in combinations(self.high, 2) if self.allowed[edge] and not self.normal[edge]]
        old_break = self.allocation(original, self.seed_legs)
        priority = list(dict.fromkeys([*(undirected(*e) for e in old_break), (30, 37), (30, 31)]))
        priority = [e for e in priority if e in high_breaks]
        affinity = {x for edge in self.priorities for x in edge}
        high_breaks.sort(key=lambda edge: (edge not in priority,
                         -sum(x in affinity for x in edge), self.combined[edge], edge))
        for family, ports in known:
            yield family, ports, None
            if len(ports) == 4:
                for bridge in priority:
                    yield family, ports, bridge

        streams = []
        for order in permutations(range(3)):
            if order[0] < order[-1]:
                groups = (order[0], order[1], order[1], order[2])
                streams.append((order, cartesian_priority(tuple(ranked(self.eligible_ports[i]) for i in groups), 10000), 4))
            groups = (order[0], order[1], order[1], order[2], order[2])
            pools = (*tuple(ranked(self.eligible_ports[i]) for i in groups), ranked(self.high))
            streams.append((order, cartesian_priority(pools, 10000), 5))
        # Alternate families and reserve work for additional breaks at the
        # known gateways. The product generator exposes unresolved branches.
        for index in range(10000):
            if index < len(high_breaks) and known and len(known[0][1]) == 4:
                yield (*known[0], high_breaks[index])
            for order, iterator, family in streams:
                ports = next(iterator, None)
                if not ports or len(set(ports[:family])) != family:
                    continue
                yield order, ports, None
                if family == 4 and high_breaks:
                    # Balanced coverage of non-normal optional connections.
                    yield order, ports, high_breaks[(index * 31 + sum(ports)) % len(high_breaks)]

    def consider(self, route, chunks, forced_count, control=False):
        mandatory = sum(not self.normal[edge] for edge in pairwise(route))
        if mandatory > 5:
            return
        route_id = token(route)
        if route_id in self.seen and not control:
            return
        self.seen.add(route_id)
        self.stats["scheduled_orders"] += 1
        # This accounts for the individual optional allocations tested by
        # the shared resource label when a normal edge can also spend it.
        self.stats["scheduled_optional_slots"] += len(route) - 1 - mandatory if mandatory < 5 else 0
        legs, depth = self.timing.route(chunks, 5 - mandatory)
        if legs is None:
            self.stats["sampled_bank_misses"] += 1
            return
        self.stats["complete_sampled_routes"] += 1
        family, _, crossings, gate_pairs, end, _ = self.shape(route)
        optional = self.allocation(route, legs)
        layout = self.layout(route, optional)
        if layout is None:
            raise ValueError("Scheduled route violates its structural signature")
        novel = token(layout[0]) not in self.hist
        self.stats["tested_signatures"] += 1
        self.stats["complete_novel_signatures"] += int(novel)
        score = finish(legs)
        key = f"{'control' if control else 'route'}:{route_id}"
        same = sorted(((item["finish"], i) for i, item in self.pool.items() if not item["control"]
                       and item["family"] == len(crossings) and item["novel"] == novel), reverse=True)
        if control or len(same) < 18 or score < same[0][0]:
            if not control and len(same) >= 18:
                self.pool.pop(same[0][1])
            self.pool[key] = {"id": key, "route": route, "chunks": layout[1], "finish": score, "legs": legs,
                              "forced_edges": forced_count, "family": len(crossings), "low_order": family,
                              "gateway_edges": gate_pairs, "endpoint": end, "optional": optional,
                              "novel": novel, "control": control}
        if score < self.state["best"]:
            self.publish(as_solution(legs), {"mode": "contracted_sampled", "signature": layout[0]})

    def structure(self, slice_end=math.inf):
        for group_order, ports, bridge in self.entries():
            self.check()
            if time.monotonic() >= slice_end:
                return
            branch = token((group_order, ports, bridge))
            if branch in self.branches:
                continue
            components = len(ports) // 2
            family = 4 if components == 2 else 5
            root = cover_root(self.high, self.graph, Counter(ports), bridge, components)
            if root is None:
                self.branches.add(branch)
                self.stats[f"rejected_family_{family}_roots"] += 1
                continue
            forced = forced_runs(self.high, root[1], bridge)
            force_edges = {undirected(*edge) for path in forced for edge in pairwise(path)}
            self.stats["max_forced_edges"] = max(self.stats["max_forced_edges"], len(force_edges))
            info = Counter()
            low_groups = tuple(self.groups[i] for i in group_order)
            pairs = tuple(zip(ports[::2], ports[1::2]))
            scored = 0
            for paths in covers(self.high, root, components, 320, info, self.check):
                routes = oriented(paths, pairs)
                if routes is None:
                    continue
                variants = list(assemble(low_groups, ports, routes, self.allowed))
                self.stats[f"family_{family}_low_permutations"] += 2 * len(variants)
                for p in forced:
                    self.direction_counts[str(p)] += 1
                    self.direction_counts[str(p[::-1])] += 1
                if not variants or scored >= 180:
                    continue
                # Distribute the sample across core covers and the entire
                # product of low permutations, including both directions.
                span = min(len(variants), 6)
                shift = info["nodes"] % max(1, len(variants) // span)
                for offset in range(span):
                    route = variants[min(len(variants) - 1, offset * len(variants) // span + shift)]
                    for candidate in (route, route[::-1]):
                        self.consider(candidate, directed_chunks(candidate, force_edges), len(force_edges))
                        scored += 1
            self.branches.add(branch)
            self.stats[f"family_{family}_roots"] += 1
            self.stats["unresolved_branch_nodes"] += info["unresolved_nodes"]
            self.stats["truncated_roots"] += bool(info["unresolved_nodes"])
            self.stats["propagation_nodes"] += info["nodes"]

    def guided_roots(self, route, legs):
        if route[0] in self.high_set:
            route = route[::-1]
        order, _, ports, _, end, _ = self.shape(route)
        old = self.allocation(route, legs)
        bridge = next((undirected(*edge) for edge in old if set(edge) <= self.high_set), None)
        parameters = (*ports, end) if end is not None else ports
        options = [(order, parameters, bridge), (order, parameters, None)]
        groups = (order[0], order[1], order[1], order[2], order[2])
        for i in range(len(ports)):
            for port in self.eligible_ports[groups[i]]:
                if port == ports[i] or port in ports:
                    continue
                value = (*parameters[:i], port, *parameters[i + 1:])
                options.extend(((order, value, bridge), (order, value, None)))
        if len(ports) == 4:
            nearby = sorted((edge for edge in combinations(self.high, 2) if
                             not self.normal[edge] and self.allowed[edge]), key=lambda edge: (
                              -sum(v in (bridge or ()) for v in edge), self.combined[edge], edge))
            for alternative in nearby[:28]:
                options.append((order, ports, alternative))
            for out in self.eligible_ports[order[-1]]:
                if out == ports[-1]:
                    continue
                for last in (out, *tuple(a for a in self.high if self.normal[out, a])[:3]):
                    options.append((order, (*ports, out, last), None))
        return list(dict.fromkeys(spec for spec in options if len(spec[1]) == 4 or spec[2] is None))

    def guided(self, visit_seconds):
        phase = self.state["phase"]
        done_key = f"guided_{phase}"
        if self.state.get(done_key):
            return
        local_stop = time.monotonic() + visit_seconds
        _, seed, _ = read_record("easy", self.state["record"])
        report, dv = audit(self.udp, seed)
        if not report["strict_valid"]:
            raise ValueError("Guided enumeration requires a verified seed")
        legs = witness_rows(seed, dv)
        current = tuple(seed["path"])
        self.add_events(legs)
        preferred = frozenset(undirected(*edge) for edge in pairwise(current))
        possible = []
        examined = set()
        for historical in self.hist_seeds:
            sig = self.layout(historical, tuple(e for e in pairwise(historical)
                                          if not self.normal[e] and set(e) <= self.high_set))
            if sig:
                self.consider(historical, sig[1], sig[2])
        branches = self.guided_roots(current, legs)
        self.log(f"GUIDED {phase} candidate_roots={len(branches)} historical_complete_pool={len(self.pool)}")
        for position, (order, ports, bridge) in enumerate(branches):
            if time.monotonic() >= local_stop:
                break
            self.check()
            parts = len(ports) // 2
            branch = f"guided-{phase}-{token((order, ports, bridge, current))}"
            if branch in self.branches:
                continue
            root = cover_root(self.high, self.graph, Counter(ports), bridge, parts)
            if root is None:
                self.branches.add(branch)
                continue
            constraints = tuple(zip(ports[::2], ports[1::2]))
            forced = {undirected(*e) for path in forced_runs(self.high, root[1], bridge) for e in pairwise(path)}
            visits = Counter()
            how_many = 0
            for paths in covers(self.high, root, parts, 195, visits, self.check, preferred):
                oriented_paths = oriented(paths, constraints)
                if oriented_paths is None:
                    continue
                variants = list(assemble(tuple(self.groups[i] for i in order), ports, oriented_paths, self.allowed))
                if position >= 2 and len(variants) > 30:
                    variants = variants[::max(1, len(variants) // 30)]
                for variant in variants:
                    for candidate in (variant, variant[::-1]):
                        if candidate in examined:
                            continue
                        examined.add(candidate)
                        self.stats["guided_orders"] += 1
                        chunks = directed_chunks(candidate, forced)
                        self.consider(candidate, chunks, len(forced))
                        if candidate in self.hist_orders:
                            continue
                        close = len(preferred.intersection(undirected(*edge) for edge in pairwise(candidate)))
                        if close < 40:
                            continue
                        holes = self.timing.one_hole(candidate, self.control_finish + .85)
                        if holes:
                            gap, i, ready, due, a, b, cap, pre, post = holes[0]
                            self.stats["guided_witnessed_holes"] += 1
                            key = (-gap, -close, candidate)
                            if len(possible) < 100 or key < possible[-1][0]:
                                possible.append((key, candidate, chunks, len(forced), holes[0]))
                                possible.sort(key=lambda row: row[0])
                                del possible[100:]
                how_many += 1
                if how_many >= (7 if position < 2 else 4):
                    self.stats["guided_capped_roots"] += 1
                    break
            self.branches.add(branch)
        measured = []
        dedup = set()
        for _, candidate, chunks, force_count, hole in possible:
            self.check()
            gap, i, ready, due, a, b, cap, pre, post = hole
            key = (a, b, round(ready, 2), round(due, 2), cap)
            if key in dedup or gap < self.udp.min_tof:
                continue
            dedup.add(key)
            if len(dedup) > 32:
                break
            threshold = self.udp.dv_threshold_exception if cap else self.udp.dv_threshold
            limit = time.monotonic() + min(1.25, max(.05, self.state["ends"] - time.time() - .4))
            try:
                rows, cost = fit_transfer_window(self.udp, a, b, ready, due,
                                threshold - .00012, limit, random.Random(83271 + 311 * a + b))
            except BudgetExpired:
                rows, cost = (), None
            self.stats["guided_bridge_probes"] += 1
            new = self.add_events(rows)
            result = {"route": candidate, "edge": [a, b], "position": i, "ready": ready, "due": due,
                      "cap": threshold, "prefix": pre, "reverse_suffix": post,
                      "best_transfer_dv": cost if cost is not None and math.isfinite(cost) else None,
                      "verified_events": new}
            measured.append(result)
            if rows:
                self.seen.discard(token(candidate))
                self.consider(candidate, chunks, force_count)
        self.state[done_key] = True
        atomic_json(self.root / f"guided-{phase}.json", {"probes": measured, "near_kept": len(possible),
                    "best_sampled_hole": list(possible[0][-1][:7]) if possible else None})
        atomic_json(self.root / "overlay.json", self.overlay)
        self.save()

    def publish(self, solution, context):
        if solution["dep"][-1] + solution["tof"][-1] >= self.state["best"]:
            return False
        solution = candidate_schedule(solution)
        if solution is None:
            self.stats["chronology_rejections"] += 1
            return False
        try:
            report, costs = audit(self.udp, solution)
        except (ValueError, RuntimeError):
            self.stats["audit_rejections"] += 1
            return False
        if not report["strict_valid"] or report["fitness"][1:] != [0.] * 4:
            self.stats["audit_rejections"] += 1
            return False
        value = report["fitness"][0]
        if value >= self.state["best"]:
            return False
        name = f"easy_structural_{value:.14f}_{token(solution)}.json"
        file = self.root / "candidates" / name
        payload = {"solution": solution, "path": solution["path"], "transfers": witness_rows(solution, costs),
                   "arrival_day": value, "validation": report, "provenance": context}
        if not file.exists():
            atomic_json(file, payload)
        check = subprocess.run([sys.executable, "-B", "main.py", "--instance", "easy", "--mode", "validate",
                                "--require-strict", "--solution", str(file)], cwd=ROOT,
                               capture_output=True, text=True, timeout=20.)
        verified = json.loads(check.stdout) if check.stdout.lstrip().startswith("{") else {}
        atomic_json(self.root / "replays" / name, {"report": verified, "stderr": check.stderr,
                                                   "returncode": check.returncode})
        if check.returncode or not verified.get("strict_valid") or verified["fitness"] != report["fitness"]:
            self.stats["fresh_replay_rejections"] += 1
            return False
        saved = self.root / "records" / name
        if not saved.exists():
            atomic_json(saved, payload)
        self.state.update(best=value, record=str(saved))
        self.state["records"].append({"file": str(saved), "fitness": value, "sha256": verified["sha256"]})
        self.save()
        self.log(f"STRICT RECORD {value:.14f} {saved}")
        return True

    def optional_policy(self, route, sweep):
        spare = 5 - sum(not self.normal[e] for e in pairwise(route))
        if not spare or sweep % 3 == 0:
            return spare, ()
        edges = list(pairwise(route))
        ranking = {undirected(*edge): i for i, edge in enumerate(self.priorities)}
        available = sorted((edge for edge in edges if self.normal[edge]), key=lambda e:
                           (ranking.get(undirected(*e), len(ranking)), -self.combined[e], e))
        return spare, available[(sweep - 1) % len(available)]

    def opportunities(self, legs, chunks, optional, spare):
        ranked = []
        end_index = {}
        clock_index = 0
        for chunk in chunks:
            for i in range(clock_index, clock_index + len(chunk) - 1):
                end_index[i] = clock_index + len(chunk) - 2
            clock_index += len(chunk) - 1
        for i, (a, b, d, t, dv) in enumerate(legs):
            ready = release(*legs[i - 1][2:4]) if i else 0.
            cap = self.udp.dv_threshold_exception if (not self.normal[a, b] or
                  spare and (not optional or optional == (a, b))) else self.udp.dv_threshold
            witnesses = self.bank.ranked_rows(a, b, ready, cap, 2.25)
            if len(witnesses):
                choices = witnesses[(witnesses[:, 0] < ready) & (witnesses[:, 2] <= cap)]
            else:
                choices = np.empty((0, 3))
            faster = None
            if len(choices):
                projected = choices[:, 0] + choices[:, 1]
                idx = int(projected.argmin())
                if projected[idx] + .015 < d + t:
                    faster = tuple(map(float, choices[idx]))
            local = max(0., d - ready) + (max(0., d + t - faster[0] - faster[1]) if faster else 0.)
            end = end_index[i]
            suffix = legs[end + 1:]
            next_gate = next((j for j in range(end + 1, len(legs)) if
                              (legs[j][0] in self.high_set) != (legs[j][1] in self.high_set)), len(legs) - 1)
            downstream = 0.
            if faster and suffix:
                local_trailer = legs[i + 1:next_gate + 1]
                clock = release(*faster[:2])
                for x, y, _, _, v in local_trailer:
                    sample = self.bank.get(x, y, int(v > self.udp.dv_threshold), clock)
                    if sample is None:
                        break
                    clock = sample[0]
                else:
                    downstream = max(0., release(*legs[next_gate][2:4]) - clock)
            key = (a, b)
            focus = undirected(*key) in {undirected(*edge) for edge in self.priorities} or optional == key
            ranked.append((i, downstream, local, focus, ready, faster, next_gate, end, cap))
        return sorted(ranked, key=lambda row: (-row[1], not row[3], -row[2], row[0]))

    def chain_break(self, legs, chunks, optional, spare):
        """Find the latest sampled entry that preserves a faster chain exit."""
        slot = 0
        ranked = []
        for nodes in chunks:
            width = len(nodes) - 1
            start, end = slot, slot + width - 1
            slot += width
            if start < 2 or width < 3:
                continue
            ready = release(*legs[start - 1][2:4])
            live_exit = release(*legs[end][2:4])
            used = sum(self.normal[leg[:2]] and leg[-1] > self.udp.dv_threshold
                       for leg in legs[start:end + 1])

            def at(clock):
                result = dict(self.timing.chain(nodes, clock, min(spare, used), optional))
                return result.get(used)

            for offset in (.06, .17, .36, .68, 1.08, 1.60, 2.20):
                earlier = max(0., ready - offset)
                contact = at(earlier)
                if contact is None or live_exit - contact[0] < .18:
                    continue
                lo, hi = earlier, ready
                tolerance = contact[0] + .002
                for _ in range(12):
                    mid = (lo + hi) / 2
                    sample = at(mid)
                    if sample is not None and sample[0] <= tolerance:
                        lo = mid
                    else:
                        hi = mid
                clock = contact[0]
                gate = next((j for j in range(end + 1, len(legs)) if
                             (legs[j][0] in self.high_set) != (legs[j][1] in self.high_set)), len(legs) - 1)
                known = True
                for a, b, _, _, dv in legs[end + 1:gate + 1]:
                    sample = self.bank.get(a, b, int(dv > self.udp.dv_threshold), clock)
                    if sample is None:
                        known = False
                        break
                    clock = sample[0]
                surviving = max(0., release(*legs[gate][2:4]) - clock) if known else 0.
                ranked.append((surviving, live_exit - contact[0], start, end, lo, ready, gate))
                break
        return max(ranked, default=None)

    def refine_event(self, edge, anchor, ready, cap, earlier, stop):
        a, b = edge
        lookup = self.bank.ranked_rows(a, b, ready, cap, 2.25 if earlier else .6)
        result = []
        oracle = Oracle(self.udp, {edge: lookup}, min(stop, time.monotonic() + .35),
                        self.bank.horizon, 3)
        known = oracle.earliest(a, b, ready, cap, anchor)
        self.stats["oracle_calls"] += oracle.calls
        if known is not None:
            _, d, f, v = known
            if (d, f) != anchor:
                result.append((a, b, d, f, v))
        # The old witness is valuable precisely when the current release has
        # crossed it. Start at the new release while keeping its Lambert root.
        starts = [(max(ready, anchor[0]), anchor[1])]
        if earlier and earlier[0] < ready:
            starts.append((ready, earlier[1]))
        if len(lookup):
            rank = sorted((max(ready, d) + f, float(d), float(f)) for d, f, v in lookup
                          if v <= cap and abs(d - ready) < 2.25)
            for _, d, f in rank[:50]:
                if all(abs(d - x) + abs(f - y) > .06 for x, y in starts):
                    starts.append((max(ready, d), f))
                if len(starts) >= 5:
                    break
        labels = set()
        for d0, t0 in starts:
            if time.monotonic() >= stop or self.stopping:
                break
            self.stats["branch_probes"] += 1
            scores = branch_values(self.udp, a, b, d0, t0)
            anchor_scores = branch_values(self.udp, a, b, *earlier[:2]) if earlier else {}
            branches = sorted(set(scores) | set(anchor_scores), key=lambda key:
                              min(scores.get(key, math.inf), anchor_scores.get(key, math.inf)))[:3]
            for root in branches:
                if time.monotonic() >= stop:
                    break
                labels.add(root)
                cache = {}

                def cost(z):
                    if time.monotonic() >= stop or self.stopping:
                        raise EndPhase
                    key = tuple(z)
                    if key not in cache:
                        self.stats["branch_calls"] += 1
                        val = branch_values(self.udp, a, b, *z).get(root, 1e5)
                        cache[key] = float(val)
                    return (cap - .00012 - cache[key]) / 100.

                dlo, dhi = max(ready, d0 - .55), min(self.bank.horizon - self.udp.min_tof, d0 + .55)
                tlo, thi = max(self.udp.min_tof, t0 - .62), min(t0 + .62, self.bank.horizon - dlo)
                if dlo >= dhi or tlo >= thi:
                    continue
                try:
                    opt = minimize(lambda z: float(sum(z)), [float(np.clip(d0, dlo, dhi)), float(np.clip(t0, tlo, thi))],
                                   jac=lambda z: np.ones(2), method="SLSQP", bounds=((dlo, dhi), (tlo, thi)),
                                   constraints=({"type": "ineq", "fun": cost},
                                                {"type": "ineq", "fun": lambda z: self.bank.horizon - sum(z)}),
                                   options={"maxiter": 36, "ftol": 1e-10, "eps": 2e-7})
                    d, f = map(float, opt.x)
                    dv = float(self.udp.compute_transfer(a, b, d, f))
                    if d >= ready and f >= self.udp.min_tof and d + f <= self.bank.horizon and 0. <= dv <= cap:
                        result.append((a, b, d, f, dv))
                except EndPhase:
                    break
        self.stats["lambert_branch_witnesses"] += len(labels)
        return result, sorted(labels)

    def add_events(self, rows):
        count = 0
        for leg in rows:
            if self.bank.add(leg):
                self.overlay.append(leg)
                count += 1
        if count:
            self.timing.chain.cache_clear()
            self.stats["new_verified_events"] += count
        return count

    def exit_gain(self, before, after, chunks, trial):
        if any(x[:2] != y[:2] for x, y in zip(before, after)):
            return
        ends = np.cumsum([len(p) - 1 for p in chunks]) - 1
        cuts = [i for i, (a, b, *_rest) in enumerate(before) if
                (a in self.high_set) != (b in self.high_set)]
        best = None
        for index in ends:
            index = int(index)
            later = next((i for i in cuts if i > index), len(before) - 1)
            if later == index:
                continue
            a = finish(before[:index + 1]) - finish(after[:index + 1])
            b = finish(before[:later + 1]) - finish(after[:later + 1])
            if a <= 0. or b <= 0.:
                continue
            spent = [tuple(sum(l[-1] > self.udp.dv_threshold for l in seq[:i + 1])
                           for i in (index, later)) for seq in (before, after)]
            if spent[0] != spent[1]:
                continue
            value = {"exit_gain": a, "downstream_gain": b, "exit": before[index][1],
                     "boundary": before[later][1], "exceptions_at_witnesses": spent[0],
                     "exit_leg": index, "boundary_leg": later, "trial": trial,
                     "qualifies": a >= .25 and b >= .10}
            if best is None or (value["qualifies"], b, a) > (best["qualifies"], best["downstream_gain"], best["exit_gain"]):
                best = value
        current = self.state["strongest_signal"]
        if best and (current is None or (best["qualifies"], best["downstream_gain"], best["exit_gain"]) >
                     (current["qualifies"], current["downstream_gain"], current["exit_gain"])):
            for legs in (before, after):
                q = as_solution(legs)
                report, _ = audit(self.udp, q)
                if not report["strict_valid"] or report["fitness"][1:] != [0.] * 4:
                    return
            self.state["strongest_signal"] = best
            atomic_json(self.root / "signals" / f"{token(best)}.json", {**best, "before": before, "after": after})

    def refinement(self, item, sweep, run_id):
        route = tuple(item["route"])
        chunks = tuple(tuple(p) for p in item["chunks"])
        spare, optional = self.optional_policy(route, sweep)
        time_cap = time.monotonic() + min(9., max(.1, self.state["ends"] - time.time() - .3))
        before, _ = self.timing.route(chunks, spare, optional)
        if before is None:
            return {"status": "unknown_clock", "optional_policy": optional}
        opportunities = self.opportunities(before, chunks, optional, spare)
        info = []
        jump = self.chain_break(before, chunks, optional, spare)
        if jump is not None:
            remaining, exit_advance, i, end, last_entry, live_entry, gate = jump
            if time.monotonic() < time_cap - 4.:
                a, b, d, f, dv = before[i - 1]
                cap = self.udp.dv_threshold_exception if dv > self.udp.dv_threshold else self.udp.dv_threshold
                clock = release(*before[i - 2][2:4])
                new, labels = self.refine_event((a, b), (d, f), clock, cap, None,
                                                min(time_cap - 3., time.monotonic() + .8))
                info.append({"edge": [a, b], "entry_control": True, "latest_fast_entry": last_entry,
                             "actual_entry": live_entry, "predicted_chain_exit_gain": exit_advance,
                             "predicted_boundary_gain": remaining, "chain_exit": before[end][1],
                             "boundary": before[gate][1], "lambert_branches": labels,
                             "new_events": self.add_events(new)})
        focus = opportunities[(sweep // 3) % min(5, len(opportunities))]
        for i, down, local, _, clock, earlier, gate, end, cap in (focus, *[x for x in opportunities[:3] if x != focus]):
            self.check()
            if time.monotonic() >= time_cap - 2.7:
                break
            a, b, d, f, _ = before[i]
            new, labels = self.refine_event((a, b), (d, f), clock, cap, earlier,
                                            min(time_cap - 2.5, time.monotonic() + 1.05))
            info.append({"edge": [a, b], "ready": clock, "prior_contact": earlier, "sampled_jump": local,
                         "predicted_boundary_gain": down, "boundary": before[gate][1],
                         "chain_exit": before[end][1], "lambert_branches": labels,
                         "new_events": self.add_events(new)})
        after, _ = self.timing.route(chunks, spare, optional)
        context = {"mode": "chain_refinement", "id": run_id, "route_id": item["id"], "optional_cap": optional}
        if after:
            self.exit_gain(before, after, chunks, run_id)
            self.publish(as_solution(after), context)
            left = time_cap - time.monotonic()
            if sweep == 0 and left > 1.2:
                groups = {leg[:2]: self.bank.ranked_rows(*leg[:2], leg[2], self.udp.dv_threshold_exception, 1.25)
                          for leg in after}
                oracle = Oracle(self.udp, groups, min(time_cap - .6, time.monotonic() + 1.5),
                                self.bank.horizon, 2)
                q, depth = continuous_schedule(self.udp, oracle, as_solution(after))
                self.stats["oracle_calls"] += oracle.calls
                if q:
                    self.publish(q, {**context, "mode": "continuous_chain_schedule"})
            left = time_cap - time.monotonic()
            if left > .2:
                best_timing = [float(self.udp.dv_threshold_exception if l[-1] > self.udp.dv_threshold else
                                     self.udp.dv_threshold) - 1.5e-4 for l in after]
                polish(self.udp, as_solution(after), np.array(best_timing), min(3.5, left),
                       lambda q: self.publish(q, {**context, "mode": "coupled_chain_polish"}),
                       (.55, 1.2, 2.4)[sweep % 3])
        return {"status": "complete", "finish_before": finish(before),
                "finish_after": finish(after) if after else None, "optional_policy": optional,
                "edges": info, "family": item["family"], "control": item["control"]}

    def refine(self):
        unchanged = 0
        for sweep in range(100):
            initial = (self.state["best"], len(self.overlay))
            ran = False
            chosen = sorted(self.pool.values(), key=lambda row: (not row["control"], row["finish"], not row["novel"]))
            base = next(row for row in chosen if row["control"])
            candidates = [row for row in chosen if not row["control"]]
            selected = [base]
            for key in ("novel", "other", "five"):
                arm = [p for p in candidates if key == "novel" and p["novel"] or key == "other" and p["family"] == 4
                       or key == "five" and p["family"] == 5]
                if arm:
                    item = arm[sweep % len(arm)]
                    if item not in selected:
                        selected.append(item)
            if self.state["best"] < self.control_finish:
                _, q, _ = read_record("easy", self.state["record"])
                report, costs = audit(self.udp, q)
                path = tuple(q["path"])
                found = witness_rows(q, costs)
                self.add_events(found)
                _, chunks, _ = self.layout(path, self.allocation(path, found))
                selected.append({"id": token(path), "route": path, "chunks": chunks,
                                 "family": len(self.shape(path)[2]), "control": False})
            for item in selected:
                self.check()
                identifier = f"{self.state['phase']}-{sweep:03d}-{item['id']}"
                if identifier in self.state["refinements"]:
                    continue
                ran = True
                state = self.refinement(item, sweep, identifier)
                self.state["refinements"][identifier] = state
                atomic_json(self.root / "overlay.json", self.overlay)
                self.save()
            if ran:
                unchanged = unchanged + 1 if (self.state["best"], len(self.overlay)) == initial else 0
                if unchanged >= 12:
                    self.log(f"REFINEMENT STAGNATION {self.state['phase']} 12 sweeps without new events or a record")
                    break

    def run(self):
        signal.signal(signal.SIGINT, self.stop)
        signal.signal(signal.SIGTERM, self.stop)
        self.save()
        self.log(f"START pid={os.getpid()} phase={self.state['phase']} incumbent={self.control_finish:.12f} sha256={self.seed_hash}")
        try:
            self.historical()
            self.initialize_bank()
            while not self.stopping:
                phase = self.state["phase"]
                try:
                    if phase == "structure":
                        self.structure()
                    else:
                        self.guided(105. if phase == "extension" else 45.)
                        self.refine()
                except EndPhase:
                    pass
                if self.stopping:
                    break
                if phase == "structure":
                    self.state.update(phase="refinement", ends=time.time() + self.args.refine_seconds)
                    self.log(f"STRUCTURE COMPLETE roots={len(self.branches)} tested_signatures={self.stats['tested_signatures']} "
                             f"complete_sampled_routes={self.stats['complete_sampled_routes']} pool={len(self.pool)}")
                    self.save()
                    continue
                gain = self.control_finish - self.state["best"]
                chain_signal = self.state["strongest_signal"]
                if (phase == "refinement" and self.args.extension_seconds > 0 and
                        (gain >= .01 or chain_signal and chain_signal["qualifies"])):
                    self.state.update(phase="extension", ends=time.time() + self.args.extension_seconds)
                    self.log(f"EXTENSION strict_gain={gain:.10f} chain_signal={chain_signal}")
                    self.save()
                    continue
                self.state["finished_reason"] = "completed continuation" if phase == "extension" else "extension criterion unmet"
                break
        except EndPhase:
            if not self.stopping:
                self.state["finished_reason"] = "positive controls did not complete within phase budget"
                self.save("failed")
                return
        except BaseException:
            self.save("failed")
            raise
        if self.overlay:
            atomic_json(self.root / "overlay.json", self.overlay)
        self.save("stopped" if self.stopping else "finished")
        self.log(f"FINAL {self.state['status']} best={self.state['best']:.14f} elapsed={self.state['elapsed']} "
                 f"peak_rss_upper_mib={self.state['peak_rss_upper_mib']}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=Path)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--structure-seconds", type=float, default=300.)
    parser.add_argument("--refine-seconds", type=float, default=600.)
    parser.add_argument("--extension-seconds", type=float, default=1500.)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for key in ("seed", "history", "bank", "out"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if (args.out.is_relative_to(ROOT) or args.out.is_relative_to(args.history) or
            not 0 < args.structure_seconds <= 300 or not 0 < args.refine_seconds <= 600 or
            not 0 <= args.extension_seconds <= 1500):
        parser.error("Use a new native WSL run outside the archive and the bounded 5+10+25 minute limits")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This pilot already holds the output lock")
        checkpoint = args.out / "state.json"
        if checkpoint.exists() != args.resume:
            parser.error("Use --resume for an existing checkpoint or choose a fresh run")
        if args.resume and read_json(checkpoint)["status"] == "finished":
            print(f"Pilot already finished at {checkpoint}")
            return
        Pilot(args).run()


if __name__ == "__main__":
    main()
