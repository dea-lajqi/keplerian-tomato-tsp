"""Trace sampled deadline profiles through Medium and repair a local upstream join."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import fcntl
from hashlib import sha256
from itertools import pairwise, permutations
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from global_event_easy import geometry
from main_submission import audit, candidate_schedule, load_evaluator
from medium_autonomous.inputs import BANKS, MU, ROOT
from medium_autonomous.storage import atomic_json, read_json
from medium_autonomous.terminal_campaign import strict_replay
from medium_coupled.exact_terminal import ExactTerminal
from medium_coupled.meet import SideGrid
from medium_coupled.run import Paused
from medium_frontier.repair import Repair
from medium_repartition.caps import strict_schedule
from pareto_easy import BudgetExpired, arrival


class PilotStop(Exception):
    pass


def digest(order):
    return sha256(bytes(order)).hexdigest()


@dataclass(slots=True)
class Label:
    clock: float
    parent: object = None
    event: tuple | None = None


def chain(label, reverse=False):
    legs = []
    while label.event is not None:
        legs.append(label.event)
        label = label.parent
    return tuple(legs if reverse else reversed(legs))


class Events:
    def __init__(self, normal):
        self.normal = normal
        self.rows = {}

    def add(self, edge, legs):
        groups = [[], []]
        for leg in legs:
            groups[int(leg[-1] > self.normal)].append(leg)
        if not any(groups):
            return
        classes = self.rows.setdefault(edge, {})
        for spent, new in enumerate(groups):
            if not new:
                continue
            previous = classes.get(spent, ((), (), ()))[2]
            # Any positive arrival difference matters at a zero-wait join.
            # terminal_atlas.pareto intentionally uses a tolerance and can
            # remove an incumbent event that a later arrival cannot replace.
            kept = []
            earliest = math.inf
            for leg in sorted(set(previous).union(new), key=lambda leg: (-leg[2], arrival(leg))):
                finish = arrival(leg)
                if finish < earliest:
                    kept.append(leg)
                    earliest = finish
            kept.reverse()
            classes[spent] = tuple(leg[2] for leg in kept), tuple(map(arrival, kept)), kept

    def choose(self, a, b, clock, reverse, room):
        for spent, (departures, arrivals, legs) in self.rows.get((a, b), {}).items():
            if spent > room:
                continue
            index = (bisect_right(arrivals, clock) - 1 if reverse else
                     bisect_left(departures, clock))
            if 0 <= index < len(legs):
                yield spent, legs[index]


def extend(events, old, a, b, budget, reverse, rule):
    result = {}
    for used, label in old.items():
        for spend, leg in events.choose(a, b, label.clock, reverse, budget - used):
            if rule is not None and spend != rule:
                continue
            total = used + spend
            clock = leg[2] if reverse else arrival(leg)
            previous = result.get(total)
            if previous is None or (clock > previous.clock if reverse else clock < previous.clock):
                result[total] = Label(clock, label, leg)
    return result


def fixed_profiles(events, order, day, budget, own_edges=None):
    def rule(a, b):
        return None if own_edges is None else own_edges.get((a, b), 0)

    forward = [{0: Label(0.)}]
    backward = [{0: Label(day)}]
    for a, b in pairwise(order):
        forward.append(extend(events, forward[-1], a, b, budget, False, rule(a, b)))
    for b, a in pairwise(order[::-1]):
        backward.append(extend(events, backward[-1], a, b, budget, True, rule(a, b)))
    return forward, backward[::-1]


def compatible(forward, backward, budget):
    return sorted(((f.clock - b.clock, ef, eb, f, b) for ef, f in forward.items()
                   for eb, b in backward.items() if ef + eb <= budget), key=lambda row: row[:3])


class Pilot:
    def __init__(self, args):
        self.args = args
        self.root = args.run_dir
        self.file = self.root / "state.json"
        self.udp = load_evaluator("medium")
        seed, token, report, costs = strict_replay(self.udp, args.seed_record)
        self.original_finish = report["fitness"][0]
        self.count = Counter()
        self.normal = self.udp.dv_threshold
        self.cap = self.udp.dv_threshold_exception
        self.budget = self.udp.n_dv_exception
        (self.normal_edges, self.allowed), _ = geometry(self.udp, MU)
        self.events = Events(self.normal)
        self.set_seed(seed, report, costs)
        self.stop_requested = False
        self.last_check = self.last_progress = 0.
        self.last_swap = None
        self.completed = set()
        self.config = {"seed": str(args.seed_record), "seed_sha256": token,
                       "prior": str(args.prior), "terminals": str(args.terminals),
                       "seconds": args.seconds, "extension": args.extension, "max_labels": args.max_labels}
        if args.resume:
            self.state = read_json(self.file)
            if self.state["config"] != self.config:
                raise ValueError("Resume with the original arguments and unchanged seed")
            if self.state.get("graph_revision") != "exact-clock":
                names = ("jobs", "comparisons", "orders", "counts")
                self.state["superseded_tolerant_graph"] = {name: self.state[name] for name in names}
                self.state.update(jobs=[], comparisons=[], orders=[], counts={})
            self.count.update(self.state["counts"])
            self.completed.update(j["id"] for j in self.state["jobs"])
            if self.state.get("best_record"):
                better, _, verified, impulses = strict_replay(self.udp, self.state["best_record"])
                if verified["fitness"][0] != self.state["best"]:
                    raise ValueError("Checkpoint record disagrees with strict replay")
                if self.state["phase"] == "extension":
                    self.set_seed(better, verified, impulses)
        else:
            now = time.time()
            self.state = {"config": self.config, "started_at": now, "stop_at": now + args.seconds,
                          "phase": "pilot", "jobs": [], "records": [], "comparisons": [],
                          "orders": [], "best": self.baseline, "best_record": str(args.seed_record)}
        self.state["graph_revision"] = "exact-clock"
        self.orders = set(self.state["orders"])
        for candidate in sorted((self.root / "candidates").glob("*.json"), reverse=True):
            if not (self.root / "replays" / candidate.name).is_file():
                self.replay(candidate)

    def set_seed(self, seed, report, costs):
        self.baseline = report["fitness"][0]
        self.order = tuple(seed["path"])
        self.legs = tuple((*e, d, f, v) for e, d, f, v in
                          zip(pairwise(self.order), seed["dep"], seed["tof"], costs))
        self.extra = {leg[:2] for leg in self.legs if leg[-1] > self.normal}
        axes = self.udp.tomato_orbital_parameters[:, 0]
        self.gates = {leg[:2] for leg in self.legs if
                      max(axes[list(leg[:2])]) > 2 * min(axes[list(leg[:2])])}
        self.gate = max(i for i, leg in enumerate(self.legs) if leg[:2] in self.gates)
        for leg in self.legs:
            self.events.add(leg[:2], (leg,))

    def stop(self, *_):
        self.stop_requested = True

    def log(self, message):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
        with (self.root / "progress.log").open("a", encoding="utf-8") as f:
            print(line, file=f)
        print(line, flush=True)

    def save(self, status="running"):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        self.state.update(status=status, pid=os.getpid(), orders=sorted(self.orders),
                          counts=dict(self.count), peak_rss_upper_mib=round(peak / 1024, 2),
                          elapsed_seconds=round(time.time() - self.state["started_at"], 2))
        atomic_json(self.file, self.state)

    def check(self):
        if self.stop_requested or time.time() >= self.state["stop_at"]:
            raise PilotStop
        now = time.monotonic()
        if now - self.last_check < .4:
            return
        self.last_check = now
        while True:
            info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
            memory = int(info["MemAvailable"].split()[0])
            swap = int(info["SwapFree"].split()[0])
            growing = self.last_swap is not None and self.last_swap > swap
            self.last_swap = swap
            if memory >= 1572864 and not growing:
                break
            self.count["memory_pauses"] += 1
            self.log(f"PAUSE memory_kib={memory} swap_free_kib={swap}")
            if self.stop_requested or time.time() >= self.state["stop_at"]:
                raise PilotStop
            time.sleep(2.)
        if now - self.last_progress >= 60.:
            self.save()
            self.log(f"PROGRESS {self.state['phase']} jobs={len(self.state['jobs'])} "
                     f"best={self.state['best']:.14f} memory_mib={memory // 1024}")
            self.last_progress = now

    def replay(self, file):
        result = subprocess.run([sys.executable, "-B", "main.py", "--instance", "medium", "--mode",
                                 "validate", "--require-strict", "--solution", str(file)], cwd=ROOT,
                                capture_output=True, text=True, timeout=20.)
        report = json.loads(result.stdout) if result.stdout.lstrip().startswith("{") else {}
        valid = (result.returncode == 0 and report.get("strict_valid") and
                 report.get("fitness", [])[1:] == [0.] * 4)
        if valid and report["fitness"][0] < self.state["best"]:
            dst = self.root / "records" / file.name
            if not dst.exists():
                atomic_json(dst, read_json(file))
            self.state["best"], self.state["best_record"] = report["fitness"][0], str(dst)
            self.state["records"].append({"path": str(dst), "validation": report})
            self.save()
            self.log(f"STRICT RECORD {self.state['best']:.14f} {dst}")
        if not valid:
            self.count["replay_rejected"] += 1
        atomic_json(self.root / "replays" / file.name, {"returncode": result.returncode,
                    "report": report, "stderr": result.stderr})
        return valid

    def publish(self, solution, context):
        solution = candidate_schedule(solution)
        if solution is None:
            self.count["chronology_rejected"] += 1
            return False
        try:
            report, _ = audit(self.udp, solution)
        except ValueError:
            report = {"strict_valid": False}
        if not report["strict_valid"] or report["fitness"][1:] != [0.] * 4:
            self.count["local_audit_rejected"] += 1
            return False
        self.count["complete_sampled_valid"] += 1
        if report["fitness"][0] >= self.state["best"]:
            return True
        key = sha256(repr(solution).encode()).hexdigest()[:15]
        path = self.root / "candidates" / f"{report['fitness'][0]:.14f}_{key}.json"
        if not path.exists():
            atomic_json(path, {"solution": solution, "provenance": context, "worker_validation": report})
        return self.replay(path)

    def solution(self, legs):
        return {"path": [legs[0][0], *(leg[1] for leg in legs)],
                "dep": [leg[2] for leg in legs], "tof": [leg[3] for leg in legs]}

    def control(self, enriched=False):
        events = self.events if enriched else Events(self.normal)
        if not enriched:
            for leg in self.legs:
                events.add(leg[:2], (leg,))
        forward, backward = fixed_profiles(events, self.order, self.baseline, self.budget)
        gaps = [compatible(f, b, self.budget) for f, b in zip(forward, backward)]
        if any(not row or row[0][0] > 0 for row in gaps):
            raise RuntimeError("Incumbent positive control failed on the injected transfer graph")
        name = f"control-{self.state['phase']}-{'enriched' if enriched else 'seed'}-exact.json"
        atomic_json(self.root / name, {"finish": self.baseline, "targets": len(gaps),
                    "seed_events": len(self.legs), "max_gap": max(row[0][0] for row in gaps),
                    "exceptions": [(i, leg) for i, leg in enumerate(self.legs) if leg[:2] in self.extra],
                    "shell_boundaries": [(i, leg[:2]) for i, leg in enumerate(self.legs) if leg[:2] in self.gates],
                    "witnesses": self.legs})
        self.log(f"CONTROL {len(self.legs)} injected events, {len(gaps)} feasible joins at {self.baseline:.14f}")

    def local_mesh(self, index, step, span):
        a, b, dep, tof, _ = self.legs[index]
        N = max(1, int(span / step))
        new = []
        for i in range(-N, N + 1):
            self.check()
            d = dep + i * step
            if d < 0:
                continue
            # For a fixed departure only the earliest arrival in each resource
            # class survives Pareto elimination.
            hit = set()
            for j in range(-N, N + 1):
                f = tof + j * step
                if f < self.udp.min_tof:
                    continue
                dv = float(self.udp.compute_transfer(a, b, d, f))
                self.count["lambert"] += 1
                spend = int(dv > self.normal)
                if dv <= self.cap and spend not in hit:
                    new.append((a, b, d, f, dv))
                    hit.add(spend)
                    if not spend:
                        break
        self.events.add((a, b), new)

    def imports(self):
        # Read only clocks relevant to the control route and its last shell.
        routes = {(a, b): dep for a, b, dep, _, _ in self.legs}
        low = set(self.order[self.gate + 1:])
        former = self.args.prior.parent / "medium-12h/jobs/00132-join/events.json"
        recent = sorted(self.args.prior.glob("jobs/*/events.json"))[-6:]
        for file in (*BANKS, former, *recent):
            self.check()
            if not file.is_file():
                continue
            for key, rows in read_json(file)["rows"].items():
                a, b = map(int, key.split(","))
                release = routes.get((a, b))
                if release is None and not (a in low and b in low):
                    continue
                measured = []
                for _, _, d, f, v in rows:
                    if v > self.cap or (release is not None and abs(release - d) > 2.25):
                        continue
                    if release is None and not self.baseline - 6. <= d <= self.baseline:
                        continue
                    dv = float(self.udp.compute_transfer(a, b, d, f))
                    if self.udp.min_tof <= f and dv <= self.cap:
                        measured.append((a, b, d, f, dv))
                self.events.add((a, b), measured)

    def profiles(self, day):
        seed_tail = self.order[self.gate + 1:]
        coverage = set(seed_tail)
        tails = defaultdict(dict)
        for file in sorted(self.args.terminals.glob("terminal_*.json")):
            if not day - 1. <= float(file.stem.split("_")[1]) <= self.baseline + .1:
                continue
            data = read_json(file)
            for row in (*data["windows"].values(), *data["endpoint_alternatives"].values()):
                route = tuple(map(tuple, row["tail"]))
                order = (route[0][0], *(leg[1] for leg in route))
                if set(order) != coverage:
                    continue
                spent = sum(leg[-1] > self.normal for leg in route)
                witness = tuple(round(route[k][2] / .025) for k in (0, len(route) // 2, -1))
                key = (order[0], order[-1], tuple(sorted(coverage)), spent, order)
                if witness not in tails[key] or route[0][2] > tails[key][witness][0][2]:
                    tails[key][witness] = route
                for leg in route:
                    if (leg[-1] <= self.normal and leg[2] >= self.baseline - 6. and
                            self.udp.compute_transfer(*leg[:4]) <= self.normal):
                        self.events.add(leg[:2], (leg,))
        profiles = [{"order": seed_tail, "witness": None}]
        ranked = sorted(((max(rows.values(), key=lambda legs: legs[0][2]), key, rows)
                         for key, rows in tails.items()),
                         key=lambda item: (max(0., arrival(item[0][-1]) - day), -item[0][0][2]))
        for route, key, witnesses in ranked[:18]:
            order = key[-1]
            profiles.append({"order": order, "witness": route,
                             "timing_witnesses": list(witnesses.values())})
        return profiles

    def trace(self, order, day):
        profiles = fixed_profiles(self.events, order, day, self.budget)
        traced = []
        for i, (forward, backward) in enumerate(zip(*profiles)):
            pairs = compatible(forward, backward, self.budget)
            row = {"index": i, "target": order[i], "edge": list(order[i:i + 2]),
                   "forward_coverage": i + 1, "backward_coverage": len(order) - i,
                   "incumbent_F": arrival(self.legs[i - 1]) if i else 0.,
                   "incumbent_B": self.legs[i][2] if i < len(self.legs) else self.baseline,
                   "forward_labels": {e: label.clock for e, label in forward.items()},
                   "backward_labels": {e: label.clock for e, label in backward.items()}}
            if pairs:
                gap, ef, eb, f, b = pairs[0]
                row.update(gap=gap, F=f.clock, B=b.clock, forward_spent=ef, backward_spent=eb,
                           forward_witness=f.event, backward_witness=b.event)
            else:
                row.update(gap=None, F=None, B=None)
            traced.append(row)
        return profiles, traced

    def crossings(self, profiles, day, phase):
        high = self.order[self.gate]
        stop = time.monotonic() + 7.
        for profile in profiles:
            order = profile["order"]
            low = order[0]
            if not self.allowed[high, low]:
                continue
            _, tail = fixed_profiles(self.events, order, day, self.budget)
            for label in tail[0].values():
                self.check()
                due = label.clock
                grid = SideGrid(self.udp, due - 1.18, due, .0126953125, phase, stop, True)
                rows = []
                try:
                    for leg in grid.edges(low, high, 0., 1., 1.1, True):
                        if leg is None:
                            continue
                        d, tof = due - leg[2] - leg[3], leg[3]
                        v = float(self.udp.compute_transfer(high, low, d, tof))
                        if v <= self.cap and d + tof <= due:
                            rows.append((high, low, d, tof, v))
                except BudgetExpired:
                    return
                self.events.add((high, low), rows)

    def jumps(self, order, trace):
        by_edge = {leg[:2]: leg for leg in self.legs}
        jumps = []
        for i, row in enumerate(trace[:-1]):
            if i < 90 or tuple(row["edge"]) not in by_edge:
                continue
            old = by_edge[tuple(row["edge"])][2]
            b = row["B"] if row["B"] is not None else max(row["backward_labels"].values(), default=None)
            if b is None:
                if trace[i + 1]["backward_labels"]:
                    jumps.append((i, None, row["gap"]))
                continue
            nxt = trace[i + 1]
            old_next = by_edge.get(tuple(nxt["edge"]))
            next_b = nxt["B"] if nxt["B"] is not None else max(nxt["backward_labels"].values(), default=None)
            downstream = max(0., old_next[2] - next_b) if old_next and next_b is not None else 0.
            jumps.append((i, max(0., old - b) - downstream, row["gap"]))
        return sorted(jumps, key=lambda row: (row[1] is None, -max(0., row[1] or 0.),
                                              -max(0., row[2] or 0.), -row[0]))

    def window_mesh(self, route, lo, hi, sweep, optional):
        floor = max(0., self.legs[lo - 1][2] - 1.65)
        end = min(self.baseline, self.legs[min(hi, len(self.legs) - 1)][2] + .75)
        step, phase = ((.05078125, .017), (.0390625, .007), (.061, .027),
                       (.048828125, .004), (.043, .018), (.033, .008))[sweep % 6]
        stop = time.monotonic() + 13.
        grid = SideGrid(self.udp, floor, end, step, phase, stop, False)
        atlas = ExactTerminal.__new__(ExactTerminal)
        atlas.udp, atlas.normal_edges, atlas.normal, atlas.count = self.udp, self.normal_edges, self.normal, self.count
        atlas.args = SimpleNamespace(max_flight=8.)
        old_route = set(pairwise(route[lo:hi + 1]))
        edges = [(a, b) for a, b in permutations(route[lo:hi + 1], 2) if a != route[hi] and b != route[lo]]
        for edge in sorted(edges, key=lambda edge: (edge not in old_route, not self.normal_edges[edge], edge)):
            self.check()
            try:
                found = atlas.cells(grid, *edge)
            except BudgetExpired:
                self.count["window_mesh_time_cap"] += 1
                break
            self.events.add(edge, found)
        if not optional:
            return
        stop = time.monotonic() + 6.
        grid = SideGrid(self.udp, floor, end, step, phase, stop, False)
        for a, b in sorted(edges, key=lambda edge: (edge not in self.extra, self.normal_edges[edge], edge)):
            if not self.allowed[a, b]:
                continue
            rows = []
            self.check()
            try:
                # Sliding windows retain different timing opportunities, including
                # normal-eligible arcs which might use the discretionary impulse.
                for clock in range(0, math.ceil(end - floor)):
                    for leg in grid.edges(a, b, float(clock), 1.05, 5., True):
                        if leg is not None and leg[-1] > self.normal:
                            d, tof = floor + leg[2], leg[3]
                            dv = float(self.udp.compute_transfer(a, b, d, tof))
                            if self.normal < dv <= self.cap:
                                rows.append((a, b, d, tof, dv))
            except BudgetExpired:
                self.events.add((a, b), rows)
                self.count["exception_mesh_time_cap"] += 1
                break
            self.events.add((a, b), rows)

    def layers(self, nodes, anchor, endpoints, depth, reverse, rule):
        current = {(0, anchor, e): label for e, label in endpoints.items()}
        cap = self.args.max_labels
        for level in range(depth):
            updated = {}
            for (mask, node, spent), label in current.items():
                self.check()
                for i, nxt in enumerate(nodes):
                    bit = 1 << i
                    if mask & bit:
                        continue
                    a, b = (nxt, node) if reverse else (node, nxt)
                    for use, leg in self.events.choose(a, b, label.clock, reverse, self.budget - spent):
                        if rule is not None and use != rule.get((a, b), 0):
                            continue
                        key = mask | bit, nxt, spent + use
                        clock = leg[2] if reverse else arrival(leg)
                        old = updated.get(key)
                        if old is not None and (clock <= old.clock if reverse else clock >= old.clock):
                            continue
                        if old is None and len(updated) >= cap:
                            self.count["truncated_labels"] += 1
                        else:
                            updated[key] = Label(clock, label, leg)
            self.count["subset_labels"] += len(updated)
            self.count["peak_layer_labels"] = max(self.count["peak_layer_labels"], len(updated))
            current = updated
            if not current:
                break
        return current

    def partial(self, layers, prefix, hi, route, rule):
        # A positive gap is reportable only when the entire reordered prefix
        # has a physical witness at the same fixed suffix boundary.
        out = []
        for order in layers:
            current = prefix
            for a, b in pairwise(order):
                current = extend(self.events, current, a, b, self.budget, False,
                                 None if rule is None else rule.get((a, b), 0))
                if not current:
                    break
            if current and order[-1] == route[hi]:
                out.append((current, order))
        return out

    def reorder(self, route, lo, hi, forward, backward, rule):
        nodes = route[lo + 1:hi]
        middle = (len(nodes) + 1) // 2
        bits = {node: 1 << i for i, node in enumerate(nodes)}
        full = (1 << len(nodes)) - 1
        ahead = self.layers(nodes, route[lo], forward, middle, False, rule)
        behind = self.layers(nodes, route[hi], backward, len(nodes) - middle + 1, True, rule)
        pairs = []
        for (mask, node, used), f in ahead.items():
            self.check()
            dual = (full ^ mask) | bits[node]
            for spend in range(self.budget + 1):
                b = behind.get((dual, node, spend))
                if b is not None:
                    if used + spend <= self.budget:
                        pairs.append((f.clock - b.clock, f, b, used, spend, mask, dual, node))
                    else:
                        self.count["over_budget_joins"] += 1
        pairs.sort(key=lambda row: row[0])
        self.count["complementary_joins"] += len(pairs)
        self.count["positive_gap_joins"] += sum(row[0] > 0. for row in pairs)
        distinct = {}
        witness = None
        for gap, f, b, ef, eb, mask, dual, node in pairs[:110]:
            pre, tail = chain(f), chain(b, True)
            order = (route[lo], *(leg[1] for leg in pre[lo:]),
                     *(leg[1] for leg in tail[:len(nodes) - middle + 1]))
            if len(order) != hi - lo + 1 or order[-1] != route[hi] or set(order) != set(route[lo:hi + 1]):
                raise RuntimeError("Complementary subset labels have invalid coverage")
            if witness is None:
                witness = {"shared_target": node, "F": f.clock, "B": b.clock, "gap": gap,
                           "forward_mask": mask, "backward_mask": dual, "nodes": nodes,
                           "forward_spent": ef, "backward_spent": eb, "prefix": pre, "suffix": tail}
            if order != route[lo:hi + 1]:
                distinct.setdefault(order, (gap, pre, tail))
            if len(distinct) >= 12:
                break
        self.count["sampled_window_orders"] += len(distinct)
        return self.partial(distinct, forward, hi, route, rule), witness

    def fit(self, legs, seam, day, context):
        # Only fit complete physical joins, with the same order and exception
        # allocation as the witnessed route used to initialize the optimizer.
        q = candidate_schedule(self.solution(legs))
        if q is None:
            self.count["unfit_chronology"] += 1
            return None
        report, _ = audit(self.udp, q)
        if not report["strict_valid"]:
            self.count["unfit_invalid"] += 1
            return None
        self.check()
        time_budget = time.monotonic() + min(8., max(.1, self.state["stop_at"] - time.time() - .5))
        try:
            fit, info = Repair.fit(self, q, max(0, seam - 12), len(legs), 2.8,
                                   time_budget, seam=seam, deadline=day,
                                   hard_flags=[leg[-1] > self.normal for leg in legs], iterations=150)
            tightened = strict_schedule(self.udp, fit)
            info["strict"] = tightened is not None and self.publish(tightened, context)
            return info
        except Paused:
            return {"time_cap": True}

    def compare(self, job, route, trace, width, center, sweep):
        day = job["day"]
        lo = max(1, min(len(route) - width - 2, center - width // 2))
        hi = lo + width + 1
        optional = any(edge in set(pairwise(route[lo:hi + 1])) for edge in self.extra - self.gates)
        self.window_mesh(route, lo, hi, sweep, optional)
        forward, backward = fixed_profiles(self.events, route, day, self.budget)
        checks = []
        for mode in (("keep", "redistribute") if optional else ("shared",)):
            relaxed_back = None
            rule = {edge: 1 for edge in self.extra} if mode == "keep" else None
            f_control, b_control = (fixed_profiles(self.events, route, day, self.budget, rule)
                                    if rule is not None else (forward, backward))
            if not f_control[lo] or not b_control[hi]:
                self.count["missing_boundary"] += 1
                checks.append({"mode": mode, "lo": lo, "hi": hi, "status": "unknown_boundary",
                               "forward": len(f_control[lo]), "backward": len(b_control[hi])})
                continue
            alternatives, meet = self.reorder(route, lo, hi, f_control[lo], b_control[hi], rule)
            row = {"mode": mode, "lo": lo, "hi": hi, "entry": route[lo], "exit": route[hi],
                   "comparison": [], "midpoint": meet}
            for suffix_spent, b in sorted(b_control[hi].items()):
                choices = {suffix_spent: b}
                fixed = compatible(f_control[hi], choices, self.budget)
                reordered = [(p, order) for f, order in alternatives
                             for p in compatible(f, choices, self.budget)[:1]]
                ranked = sorted(reordered, key=lambda item: item[0][:3])
                control_gap = fixed[0][0] if fixed else None
                if fixed and fixed[0][0] <= 0.:
                    q = (*chain(fixed[0][3]), *chain(b, True))
                    self.orders.add(digest(self.solution(q)["path"]))
                    self.publish(self.solution(q), {**job, "method": "fixed", "window": [lo, hi]})
                data = {"fixed_gap": control_gap, "reordered_gap": None, "B": b.clock,
                        "suffix_spent": suffix_spent, "suffix_witness": chain(b, True)}
                if ranked:
                    pair, ordering = ranked[0]
                    gap, e, _, f, _ = pair
                    prefix = chain(f)
                    new_order = (*route[:lo], *ordering, *route[hi + 1:])
                    self.orders.add(digest(new_order))
                    data.update(reordered_gap=gap, F=f.clock, prefix_spent=e, ordering=ordering,
                                prefix_witness=prefix, new_order_hash=digest(new_order),
                                meets_extension=(control_gap is not None and control_gap > 0. and
                                                 gap <= min(.1, control_gap * .5)))
                    if gap <= 0.:
                        q = (*prefix, *chain(b, True))
                        self.publish(self.solution(q), {**job, "method": "reordered", "window": [lo, hi]})
                    elif gap < .21:
                        # Recompute the same suffix from the exit, under the
                        # incumbent deadline, before asking continuous repair.
                        if relaxed_back is None:
                            _, relaxed_back = fixed_profiles(self.events, route, self.baseline, self.budget, rule)
                        matches = compatible({e: f}, relaxed_back[hi], self.budget)
                        if matches and matches[0][0] <= 0.:
                            legs = (*prefix, *chain(matches[0][4], True))
                            data["reordered_fit"] = self.fit(legs, center, day, {**job, "method": "reordered_fit"})
                row["comparison"].append(data)
            checks.append(row)
        return checks

    def fixed_fit(self, route, day, center, job):
        if route == self.order:
            return self.fit(self.legs, center, day, {**job, "method": "fixed_fit"})
        forward, backward = fixed_profiles(self.events, route, self.baseline, self.budget)
        pairs = compatible(forward[center], backward[center], self.budget)
        if pairs and pairs[0][0] <= 0.:
            f, b = pairs[0][-2:]
            return self.fit((*chain(f), *chain(b, True)), center, day, {**job, "method": "fixed_fit"})
        return None

    def trials(self, phase):
        self.imports()
        for index in range(114, len(self.legs)):
            self.local_mesh(index, .004, .14 if index < self.gate + 1 else .075)
        for sweep in range(12 if phase == "pilot" else 24):
            for offset in (.01, .05) if phase == "pilot" else (.01, .025, .05):
                self.check()
                day = self.baseline - offset if phase == "pilot" else self.state["best"] - offset
                profiles = self.profiles(day)
                self.crossings(profiles, day, (.002, .007, .011, .004)[sweep % 4])
                if sweep == 0:
                    self.control(enriched=True)
                fronts = []
                for suffix in profiles:
                    route = self.order[:self.gate + 1] + suffix["order"]
                    _, trace = self.trace(route, day)
                    points = self.jumps(route, trace)
                    if points:
                        gaps = [r["gap"] for r in trace if r["index"] >= 115 and r["gap"] is not None]
                        fronts.append((route, trace, points, min(gaps, default=math.inf), suffix))
                if not fronts:
                    continue
                # Always trace the current order. Select an independent alternate
                # by its observed upstream clocks and vary it on later sweeps.
                maiden = fronts[0]
                other = sorted(fronts[1:], key=lambda row: (row[3], row[0][-1], row[0][self.gate + 1]))
                shortlist = [maiden]
                if other and (sweep % 3 == 0 or phase != "pilot"):
                    shortlist.append(other[sweep % min(7, len(other))])
                for rank, (route, trace, points, _, suffix) in enumerate(shortlist):
                    identifier = f"{phase}-exact-{sweep:02d}-{offset:.3f}-{rank}"
                    if identifier in self.completed:
                        continue
                    self.check()
                    width = (8, 10, 12, 9, 11)[sweep % 5]
                    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 1050 * 1024:
                        width = 8
                    centers = [row[0] for row in points if row[1] is not None and row[1] > .002]
                    if not centers:
                        centers = [row[0] for row in points]
                    spread = []
                    for index in centers:
                        if all(abs(index - near) >= 4 for near in spread):
                            spread.append(index)
                    center = spread[sweep % min(4, len(spread))]
                    if sweep % 6 == 5 and self.extra - self.gates:
                        center = next(i for i, leg in enumerate(self.legs) if leg[:2] in self.extra - self.gates)
                    job = {"id": identifier, "day": day, "width": width, "center": center,
                           "edge": list(route[center:center + 2]), "seed_order_hash": digest(self.order),
                           "suffix_hash": digest(route[self.gate + 1:]), "crossing": route[self.gate:self.gate + 2]}
                    self.log(f"JOB {identifier} day={day:.8f} edge={job['edge']} width={width}")
                    atomic_json(self.root / "traces" / f"{identifier}.json", {**job, "points": points,
                                "trace": trace, "terminal_witness": suffix})
                    if sweep < 2 or phase != "pilot":
                        job["fixed_fit"] = self.fixed_fit(route, day, center, job)
                    before = self.state["best"]
                    results = self.compare(job, route, trace, width, center, sweep)
                    atomic_json(self.root / "jobs" / f"{identifier}.json", {**job, "windows": results})
                    for window in results:
                        for row in window.get("comparison", []):
                            self.state["comparisons"].append({"job": identifier,
                                "day": day, "mode": window["mode"], "edge": job["edge"],
                                "fixed_gap": row["fixed_gap"], "reordered_gap": row["reordered_gap"],
                                "meets_extension": row.get("meets_extension", False),
                                "reordered_fit": row.get("reordered_fit"),
                                "suffix_hash": job["suffix_hash"], "boundary": window["exit"]})
                    self.state["jobs"].append(job)
                    self.completed.add(identifier)
                    self.save()
                    self.log(f"DONE {identifier} paired={sum(len(window.get('comparison', ())) for window in results)} "
                             f"gain={before - self.state['best']:.9f}")

    def run(self):
        signal.signal(signal.SIGINT, self.stop)
        signal.signal(signal.SIGTERM, self.stop)
        self.save()
        self.control()
        status = "finished"
        while True:
            try:
                self.trials(self.state["phase"])
            except PilotStop:
                if self.stop_requested:
                    status = "stopped"
                    break
            if (self.state["phase"] == "pilot" and self.args.extension > 0. and
                    (self.state["best"] < self.original_finish or
                     any(row["meets_extension"] for row in self.state["comparisons"]))):
                self.state.update(phase="extension", stop_at=time.time() + self.args.extension)
                seed, _, report, costs = strict_replay(self.udp, self.state["best_record"])
                self.set_seed(seed, report, costs)
                self.save()
                self.log("EXTENSION paired exit-clock criterion or strict improvement met")
                self.control()
                continue
            break
        self.save(status)
        self.log(f"{status.upper()} best={self.state['best']:.14f} orders={len(self.orders)} "
                 f"rss_upper_mib={self.state['peak_rss_upper_mib']}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed-record", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--terminals", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=720.)
    parser.add_argument("--extension", type=float, default=1500.)
    parser.add_argument("--max-labels", type=int, default=60000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for attr in ("run_dir", "seed_record", "prior", "terminals"):
        setattr(args, attr, getattr(args, attr).expanduser().resolve())
    if (args.run_dir.is_relative_to(ROOT) or not 0 < args.seconds <= 720 or
            not 0 <= args.extension <= 1500 or not 0 < args.max_labels <= 60000):
        parser.error("Use native research storage, at most 12 + 25 minutes and at most 60,000 labels per layer")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This pilot is already running")
        if (args.run_dir / "state.json").is_file() != args.resume:
            parser.error("Use --resume for an existing checkpoint")
        Pilot(args).run()


if __name__ == "__main__":
    main()
