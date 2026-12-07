"""Resume Easy structural frontiers and feed new physical events to sparse DP."""
from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
import ctypes
import fcntl
from itertools import combinations, pairwise, permutations
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize

import easy_joint_seams as joint
from easy_conditioned import GATE, build_engine, match_gate, profiles
from easy_block_dp import release
from easy_relaxed_routes import polish
from easy_structural_pilot import (EventBank, Pilot, Timing, as_solution, assemble, bits, cover_root,
                                  directed_chunks, finish, forced_runs, graph_inputs, oriented,
                                  paths_from_edges, propagate, select, shape, token, undirected, witness_rows)
from global_event_easy import fit_transfer_window
from main_submission import ROOT, audit, candidate_schedule, load_evaluator, read_record
from medium_autonomous.storage import atomic_json, read_json
from pareto_easy import BudgetExpired


PHASE_OFFSETS = (0., -.125, .125, -.25, .25, -.375, .375, -.5, .5,
                 -.75, .75, -1., 1., -1.5, 1.5, -2., 2.)


def reconnections(route, move):
    """Reverse blocks or transplant them while keeping exact coverage."""
    n = len(route)
    if move == "reverse":
        for a in range(n - 1):
            for b in range(a + 2, n + 1):
                yield (*route[:a], *route[a:b][::-1], *route[b:]), (a - 1, b - 1)
        return
    for width in (1, 3, 5, 8, 13):
        for a in range(n - width + 1):
            b = a + width
            remaining = route[:a] + route[b:]
            for dest in range(len(remaining) + 1):
                if a != dest:
                    candidate = (*remaining[:dest], *route[a:b], *remaining[dest:])
                    cut = a - 1 if dest > a else b - 1
                    yield candidate, (cut, dest - 1, dest + width - 1)


class Interrupt(Exception):
    pass


def compressed_events(path, events):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, events=np.asarray(events, dtype=float).reshape(-1, 5), instance="easy")
    os.replace(tmp, path)


def strict(udp, path):
    _, solution, digest = read_record("easy", path)
    report, dvs = audit(udp, solution)
    if not report["strict_valid"] or report["fitness"][1:] != [0.] * 4:
        raise ValueError(f"Strict replay failed for {path}")
    return solution, report, dvs, digest


def frontier_slice(nodes, root, stack, limit, preferred=(), check=lambda: None):
    """Continue the same DFS used by the pilot and retain pending child states."""
    desired = root[3]
    components = sum(2 - desired[a] for a in nodes) // 2
    covers = []
    count = rejected = 0
    while stack and count < limit:
        if count % 16 == 0:
            check()
        available, chosen, need = map(list, stack.pop())
        count += 1
        if not propagate(nodes, available, chosen, need, desired, components):
            rejected += 1
            continue
        unset = [a for a in nodes if need[a]]
        if not unset:
            paths = paths_from_edges(chosen, nodes)
            if paths is not None and len(paths) == components:
                covers.append(paths)
            continue
        a = min(unset, key=lambda u: (math.comb(available[u].bit_count(), need[u]), u))
        choices = tuple(bits(available[a]))
        order = sorted(combinations(choices, need[a]), key=lambda group:
                       (-sum(undirected(a, b) in preferred for b in group), group))
        for selected in reversed(order):
            av, used, left = available.copy(), chosen.copy(), need.copy()
            if not all(select(a, b, av, used, left) for b in selected):
                rejected += 1
                continue
            for b in choices:
                if b not in selected:
                    av[a] &= ~(1 << b)
                    av[b] &= ~(1 << a)
            stack.append((av, used, left))
    return covers, count, rejected


class Data:
    def __init__(self, args):
        self.args = args
        self.udp = load_evaluator("easy")
        self.seed, self.report, self.dv, self.digest = strict(self.udp, args.seed)
        self.legs = witness_rows(self.seed, self.dv)
        self.route = tuple(self.seed["path"])
        self.day = self.report["fitness"][0]
        (self.high, self.groups, self.normal, self.allowed, self.graph, self.floor, self.combined) = graph_inputs(self.udp)
        self.high_set = set(self.high)
        axes = self.udp.tomato_orbital_parameters[:, 0]
        self.periods = 2 * np.pi * np.sqrt(axes ** 3 / joint.MU) / 86400.
        self.group_index = {a: i for i, group in enumerate(self.groups) for a in group}
        self.old_state = read_json(args.prior / "state.json")
        self.old_history = read_json(args.prior / "history.json")
        self.diagnosis = read_json(args.diagnostic)
        self.adaptive = args.adaptive_from is not None
        inputs = args.run_dir / "archived-events.npz"
        if not inputs.exists():
            paths = []
            command = self.diagnosis["command"]
            for i, arg in enumerate(command):
                if arg in ("--augmentation-dir", "--verified-dir"):
                    paths.extend(sorted(Path(command[i + 1]).glob("events-*.npz" if arg == "--augmentation-dir" else "verified-*.npz")))
            batches = [np.asarray(read_json(args.prior / "overlay.json"), dtype=float), np.asarray(self.legs)]
            for path in dict.fromkeys(paths):
                with np.load(path, allow_pickle=False) as f:
                    x = f["events"]
                batches.append(x[(x[:, 2] + x[:, 3] <= 112.) & (x[:, 4] <= 600.)])
            for item in self.old_state["pool"].values():
                batches.append(np.asarray(item["legs"], dtype=float))
            if self.adaptive:
                batches.append(np.asarray(read_json(args.adaptive_from / "overlay.json"), dtype=float).reshape(-1, 5))
            x = np.unique(np.concatenate(batches, axis=0), axis=0)
            compressed_events(inputs, x)
        with np.load(inputs, allow_pickle=False) as f:
            self.archive_events = f["events"]
        anchors = defaultdict(list)
        self.archive_coordinates = set()
        for a, b, d, f, v in self.archive_events:
            anchors[int(a), int(b)].append((float(d), float(f), float(v)))
            self.archive_coordinates.add((int(a), int(b), float(d), float(f)))
        with np.load(args.bank, allow_pickle=False) as f:
            if f["verification"].item() != "passed" or f["instance"].item() != "easy":
                raise ValueError("Expected the official verified compact Easy bank")
            self.grid = f["events"]
            self.bank = EventBank(self.udp, self.grid, anchors, 112.)
        self.profile_engine = build_engine(args.run_dir) if self.adaptive else None
        self.timing = Timing(self.bank, self.normal)
        control, depth = self.timing.route(tuple((a, b) for a, b in pairwise(self.route)),
                                          5 - self.mandatory(self.route))
        if depth != 48 or control is None or finish(control) > self.day + 1e-10:
            raise ValueError("Archived bank failed the strict seed clock control")

    def mandatory(self, route):
        return sum(not self.normal[e] for e in pairwise(route))

    def contains_archived_clock(self, leg):
        a, b, d, f, dv = leg
        if (a, b, d, f) in self.archive_coordinates:
            return True
        if d * 64 != round(d * 64) or f * 64 != round(f * 64):
            return False
        table = self.bank.base.tables.get((a, b, int(dv > 100.)))
        if table is None:
            return False
        rows = table[0]
        lo, hi = np.searchsorted(rows[:, 0], (d, math.nextafter(d, math.inf)))
        return bool(np.any(rows[lo:hi, 1] == f))

    def layout_seed(self, old):
        source = Pilot.__new__(Pilot)
        source.high, source.high_set, source.groups = self.high, self.high_set, self.groups
        source.normal, source.allowed, source.graph, source.combined = self.normal, self.allowed, self.graph, self.combined
        source.udp, source.group_index = self.udp, self.group_index
        source.eligible_ports = {i: tuple(a for a in self.high if any(self.allowed[a, b] for b in g))
                                 for i, g in enumerate(self.groups)}
        if old:
            q, _, dv, _ = strict(self.udp, self.old_state["config"]["seed"])
            source.seed, source.seed_legs = q, witness_rows(q, dv)
        else:
            source.seed, source.seed_legs = self.seed, self.legs
        source.hist_seeds = [tuple(x) for x in self.old_history["seed_orders"]]
        source.priorities = ((24, 6), (40, 44), (13, 20), (22, 13), (37, 30), (31, 30))
        if not old:
            source.priorities += ((8, 38),)
        return source

    def sample(self, route, chunks, forced=None):
        spare = 5 - self.mandatory(route)
        if spare < 0 or forced and not spare:
            return None, 0
        if not forced:
            return self.timing.route(chunks, spare)
        clock, legs = 0., []
        for i, (a, b) in enumerate(pairwise(route)):
            spend = int(not self.normal[a, b] or (a, b) == forced)
            option = self.bank.get(a, b, spend, clock)
            if option is None:
                return None, i
            clock, leg = option
            legs.append(leg)
        return tuple(legs), len(legs)


class Work:
    def __init__(self, data, task, directory):
        self.data, self.task, self.directory = data, task, directory
        self.stop = time.monotonic() + task["seconds"]
        self.best = task["best"]
        self.metrics = Counter()
        self.events = set()
        self.archive = {}
        self.near = []
        self.pending = []
        self.plans = []
        for a, b, d, f, v in task.get("overlay", ()):
            self.data.bank.add((a, b, d, f, v))
        self.data.timing.chain.cache_clear()

    def check(self):
        if time.monotonic() >= self.stop:
            raise Interrupt

    def publish(self, solution, method):
        if solution["dep"][-1] + solution["tof"][-1] >= self.best:
            return False
        sol = candidate_schedule(solution)
        if sol is None:
            return False
        try:
            report, values = audit(self.data.udp, sol)
        except (ValueError, RuntimeError):
            return False
        if not report["strict_valid"] or report["fitness"][1:] != [0.] * 4:
            return False
        day = report["fitness"][0]
        if day >= self.best:
            return False
        path = self.directory / "candidates" / f"{day:.14f}_{token(sol)}.json"
        atomic_json(path, {"solution": sol, "transfers": witness_rows(sol, values), "validation": report,
                           "provenance": {"task": self.task["key"], "method": method}})
        self.best = day
        return True

    def add(self, rows):
        u = self.data.udp
        for a, b, d, f, _ in rows:
            dv = float(u.compute_transfer(a, b, d, f))
            leg = (a, b, d, f, dv)
            if self.data.bank.add(leg):
                self.events.add(leg)
        self.data.timing.chain.cache_clear()

    def retain(self, route, legs, item):
        shape_data = shape(route, self.data.high_set, self.data.group_index)
        optional = [leg[:2] for leg in legs if leg[-1] > 100 and
                    (leg[0] in self.data.high_set) == (leg[1] in self.data.high_set)]
        signature = token((route, optional))
        clock = tuple(round(leg[2] / .10) for leg in legs if leg[:2] in shape_data[3])
        key = token((signature, clock))
        value = {"key": key, "signature": signature, "route": route, "legs": legs,
                 "finish": finish(legs), "crossings": len(shape_data[3]), "gateways": shape_data[3],
                 "groups": shape_data[0], "optional": optional, "clock": clock, "source": item}
        self.metrics["complete"] += 1
        if key not in self.archive or self.archive[key]["finish"] > value["finish"]:
            self.archive[key] = value
        self.publish(as_solution(legs), "sampled events")

    def inventory(self):
        old = self.data.layout_seed(True)
        previous = set(self.data.old_state["branches"])
        inspected = set()
        roots = []
        for order, ports, bridge in old.entries():
            if len(inspected) % 64 == 0:
                self.check()
            key = token((order, ports, bridge))
            if key not in previous or key in inspected:
                continue
            inspected.add(key)
            components = len(ports) // 2
            root = cover_root(self.data.high, self.data.graph, Counter(ports), bridge, components)
            if not root:
                continue
            stack = [root[:3]]
            frontier_slice(self.data.high, root, stack, 320, check=self.check)
            if stack:
                roots.append({"root_key": key, "order": order, "ports": ports, "bridge": bridge,
                              "stack": stack, "slice": 1, "recovered": True})
        self.metrics["old_candidates_checked"] = len(inspected)
        atomic_json(self.directory / "frontiers.json", roots)
        self.metrics["recovered_frontiers"] = len(roots)

    def frontier(self):
        d = self.data
        item = self.task["spec"]
        order, ports = tuple(item["order"]), tuple(item["ports"])
        bridge = tuple(item["bridge"]) if item["bridge"] else None
        pair_ports = tuple(zip(ports[::2], ports[1::2]))
        parts = len(pair_ports)
        root = cover_root(d.high, d.graph, Counter(ports), bridge, parts)
        if root is None:
            self.metrics["geometry_rejected"] += 1
            return
        stack = item.get("stack", [root[:3]])
        preferred = {undirected(*edge) for edge in pairwise(self.task["route"])}
        try:
            covers, visited, rejected = frontier_slice(d.high, root, stack, 150, preferred, self.check)
        except Interrupt:
            if stack:
                self.pending.append({**item, "stack": stack, "slice": item["slice"] + 1})
            raise
        self.metrics.update(nodes=visited, geometry_rejected=rejected, pending_nodes=len(stack))
        if stack:
            self.pending.append({**item, "stack": stack, "slice": item["slice"] + 1})
        forced = {undirected(*edge) for path in forced_runs(d.high, root[1], bridge) for edge in pairwise(path)}
        low_groups = tuple(d.groups[i] for i in order)
        count = 0
        phase = item["slice"]
        control = tuple(self.task["route"])
        for cover in covers:
            choices = oriented(cover, pair_ports)
            if choices is None:
                continue
            variants = list(assemble(low_groups, ports, choices, d.allowed))
            self.metrics["legal_low_permutations"] += 2 * len(variants)
            if not variants:
                continue
            # The route family remains complete geometrically. This is a
            # bounded sample of clock evaluations inside each cover.
            span = min(len(variants), 12)
            indices = {(k * len(variants) // span + phase) % len(variants) for k in range(span)}
            for pos in sorted(indices):
                route = variants[pos]
                for q in (route, route[::-1]):
                    self.check()
                    chunks = directed_chunks(q, forced)
                    policies = [None]
                    target = (24, 6) if (24, 6) in tuple(pairwise(q)) else (6, 24)
                    if d.mandatory(q) == 4 and target in tuple(pairwise(q)):
                        policies.append(target)
                    for policy in policies:
                        legs, depth = d.sample(q, chunks, policy)
                        self.metrics["scheduled"] += 1
                        self.metrics["allocation_24_to_6"] += bool(policy)
                        if legs:
                            self.retain(q, legs, item["root_key"])
                            continue
                        self.metrics["unknown_sampled"] += 1
                        if policy is not None or depth >= 34 and count < 230:
                            holes = d.timing.one_hole(q, self.best + .9)
                            if holes:
                                gap, loc, ready, due, a, b, cap, pre, post = holes[0]
                                if gap > -.6:
                                    self.near.append({"route": q, "edge": (a, b), "gap": gap, "ready": ready,
                                                      "due": due, "spare": cap, "policy": policy})
                    count += 1
            if count >= 300:
                self.metrics["cover_timing_truncated"] += 1
                break
        self.metrics["exact_seed_order_considered"] += int(control in [tuple(q["route"]) for q in self.archive.values()])

    def configure_joint(self, legs):
        d = self.data
        joint.WORKER_UDP = d.udp
        class Contacts:
            def witness(self, edge, cap, clock, reverse=False):
                a, b = edge
                kinds = (0, 1) if cap > 100. else (0,)
                if reverse:
                    values = [d.bank.latest(a, b, k, clock) for k in kinds]
                    row = max((q for q in values if q is not None), default=None)
                    return (*edge, *row) if row is not None else None
                values = [d.bank.get(a, b, k, clock) for k in kinds]
                row = min((q for q in values if q is not None), default=None)
                return row[1] if row is not None else None

        joint.WORKER_INDEX = Contacts()
        joint.WORKER_ANCHORS = {tuple(leg[:2]): (leg[2], leg[2] + leg[3]) for leg in legs}

    def joint_clock(self):
        d = self.data
        item = self.task["witness"]
        route = tuple(item["route"])
        legs = tuple(map(tuple, item["legs"]))
        center = self.task["center"]
        variant = self.task["variant"]
        self.configure_joint(legs)
        args = SimpleNamespace(guard=.00013, samples=8, starts=7, branch_starts=4,
                               maxiter=75, evolve=12 if variant % 2 else 0)
        for width, slide in ((5, 0), (7, -1), (6, 1)):
            self.check()
            left = max(0, min(48 - width, center - width // 2 + slide))
            right = left + width
            low = release(*legs[left - 1][2:4]) if left else 0.
            high = legs[right][2] if right < 48 else finish(legs)
            if high - low <= width * d.udp.min_tof:
                continue
            block = legs[left:right]
            classes = tuple(int(z[-1] > 100) for z in block)
            found, rows, branches, calls = joint.optimize_pair(tuple(z[:2] for z in block), classes, low,
                high, (), args, 37913 + variant * 273 + center, min(self.stop, time.monotonic() + 7.), block)
            self.metrics["lambert"] += calls
            self.metrics["branch_trials"] += sum(branches.values())
            if rows:
                self.add({z for seq in rows for z in seq if z[-1] <= 600. and math.isfinite(z[-1])})
            if found is not None and found[0][0] <= 0.:
                result = (*legs[:left], *found[1], *legs[right:])
                self.publish(as_solution(result), "joint multi-chain clocks")
        q, _ = d.sample(route, tuple((a, b) for a, b in pairwise(route)))
        if q is not None:
            self.retain(route, q, "joint timing")
            self.metrics["matched_order_finish_ms"] = round((finish(legs) - finish(q)) * 86400000)
            left = min(4.5, self.stop - time.monotonic())
            if left >= .3:
                masks = np.array([599.99988 if l[-1] > 100. else 99.99988 for l in q])
                polish(d.udp, as_solution(q), masks, left, lambda z: self.publish(z, "continuous multi-chain polish"),
                      (.5, 1.1, 1.8)[variant % 3])

    def bridge(self):
        d = self.data
        hint = self.task["hint"]
        a, b = tuple(hint["edge"])
        optional = tuple(hint["policy"]) if hint.get("policy") else None
        route = tuple(hint["route"])
        cap = 600. if hint["spare"] and (optional is None or optional == (a, b) or not d.normal[a, b]) else 100.
        # Start with the witnessed join triangle, then map neighboring phase
        # intervals into events. Widening is exploratory and does not change
        # the strict duration, chronology or resource acceptance conditions.
        for phase, (early, late) in enumerate(((0., 0.), (0., .42), (.17, .7), (.50, 1.2))):
            self.check()
            low, high = max(0., hint["ready"] - early), min(112., hint["due"] + late)
            if high <= low + d.udp.min_tof:
                continue
            try:
                rows, cost = fit_transfer_window(d.udp, a, b, low, high, cap - .00013,
                              min(self.stop, time.monotonic() + 2.5), random.Random(11813 + phase * 71 + a * 3 + b))
            except BudgetExpired:
                rows, cost = (), math.inf
            self.metrics["targeted_windows"] += 1
            if math.isfinite(cost):
                self.metrics["minimum_impulse_milli"] = round(min(cost * 1000,
                    self.metrics.get("minimum_impulse_milli", math.inf)))
            self.add(rows)
        legs, _ = d.sample(route, tuple((a, b) for a, b in pairwise(route)), optional)
        if legs:
            self.retain(route, legs, "targeted missing event")

    def feedback(self):
        current = self.directory / "feedback-events.npz"
        compressed_events(current, self.task.get("overlay", ()))
        command = [sys.executable, "-Bu", "easy_exact_global.py", "--sparse", "--bank", str(self.data.args.bank),
                   "--seed", self.task["record"], "--out", str(self.directory / "feedback"),
                   "--augmentation", str(self.data.args.run_dir / "archived-events.npz"),
                   "--augmentation", str(current), "--seconds", "36", "--max-states", "1250000"]
        if "day" in self.task:
            command.extend(("--diagnostic-target", str(min(self.task["day"], self.best))))
        with (self.directory / "feedback.log").open("wb") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    self.check()
                    time.sleep(.25)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=2.)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        self.metrics["feedback_exit"] = process.returncode
        log = (self.directory / "feedback.log").read_text().splitlines()
        self.metrics["sampled_deadline_status"] = next((z for z in reversed(log) if z.startswith("GLOBAL ")), "unknown")
        for path in sorted((self.directory / "feedback").glob("easy_exact_global_*.json")):
            if "invalid" not in path.name:
                _, q, _ = read_record("easy", path)
                self.publish(q, "sparse global feedback")

    def archive_extras(self):
        extras = defaultdict(set)
        for a, b, d, f, v in self.data.archive_events:
            extras[int(a), int(b)].add((float(d), float(f), float(v)))
        for edge, rows in self.data.bank.local.items():
            extras[edge].update(rows)
        return {k: sorted(v) for k, v in extras.items()}

    def gate_profile(self):
        day = self.task["day"]
        profiles_obj, metrics = profiles(self.data, self.data.grid, self.archive_extras(), self.directory,
             self.data.profile_engine, day, self.task.get("states", 1800000), 24.)
        matched = match_gate(profiles_obj)
        atomic_json(self.directory / "gate-profile.json", {"deadline": day, **metrics, **matched})
        if matched["witnesses"]:
            q = matched["witnesses"][0]
            self.metrics["gate_deficit_days"] = q["prefix_gap"] + q["suffix_gap"]
        self.metrics["complementary_coverages"] = matched["complementary_coverages"]
        self.metrics["sampled_joins"] = matched["sampled_joins"]
        self.metrics["label_status"] = [metrics[s]["status"] for s in ("forward", "backward")]
        for q in matched["witnesses"]:
            if q["prefix_gap"] == q["suffix_gap"] == 0.:
                legs = (*q["prefix"], q["gate"], *q["suffix"])
                self.retain(tuple(q["route"]), legs, "conditioned gate join")
            self.plan_gate(q, day)

    def sides(self, edges, classes, start, end):
        bank = self.data.bank
        first, last = [start], [end]
        for (a, b), kind in zip(edges, classes):
            row = bank.get(a, b, kind, first[-1]) if first[-1] is not None else None
            first.append(row[0] if row is not None else None)
        for (a, b), kind in zip(reversed(edges), reversed(classes)):
            row = bank.latest(a, b, kind, last[-1]) if last[-1] is not None else None
            last.append(row[0] if row is not None else None)
        return first, last[::-1]

    def plans_from_sides(self, route, classes, anchor, left, right, start, end, deadline, mode, gate=None):
        ordered = list(pairwise(route))[left:right]
        F, B = self.sides(ordered, classes[left:right], start, end)
        if F[-1] is not None and F[-1] <= end:
            return
        options = []
        widths = (1, 2, 3, 5, 8)
        for i, clock in enumerate(F):
            if clock is None:
                continue
            for width in widths:
                j = i + width
                if j >= len(B) or B[j] is None or B[j] - clock <= width * self.data.udp.min_tof:
                    continue
                a, b = left + i, left + j
                segment = anchor[a:b]
                if not segment:
                    continue
                extent = segment[-1][2] + segment[-1][3] - segment[0][2]
                if extent <= 0:
                    continue
                # Compare the same window's recorded time to the time
                # available between the independently witnessed clocks.
                miss = max(0., extent - (B[j] - clock))
                score = miss + .078 * width + .09 * abs(clock - segment[0][2])
                options.append((score, {"mode": mode, "day": deadline, "route": route, "classes": classes,
                     "a": a, "b": b, "ready": clock, "due": B[j], "anchor": anchor,
                     "edges": ordered[i:j], "gate": gate, "left_profile": F, "right_profile": B,
                     "window_shortfall": miss}))
        ordered_options = sorted(options, key=lambda q: (q[0], q[1]["a"], q[1]["b"]))
        representatives = {}
        for score, plan in ordered_options:
            representatives.setdefault(plan["b"] - plan["a"], (score, plan))
        chosen = list(representatives.values())
        chosen.extend((score, plan) for score, plan in ordered_options if (score, plan) not in chosen[:len(representatives)])
        for score, plan in chosen[:8]:
            start, end = plan["a"], plan["b"]
            plan["score"] = score
            plan["key"] = token((mode, route, classes, start, end, round(plan["ready"], 2),
                                 round(plan["due"], 2), gate and round(gate[2], 2)))
            self.plans.append(plan)

    def plan_gate(self, q, day):
        route = tuple(q["route"])
        gate = tuple(q["gate"])
        left, right = tuple(map(tuple, q["prefix"])), tuple(map(tuple, q["suffix"]))
        legs = (*left, gate, *right)
        classes = tuple(int(leg[-1] > 100.) for leg in legs)
        cut = len(left)
        if q["prefix_gap"] > 1e-8:
            self.plans_from_sides(route, classes, legs, 0, cut, 0., gate[2], day, "gate_upstream", gate)
        if q["suffix_gap"] > 1e-8:
            self.plans_from_sides(route, classes, legs, cut + 1, 48, release(*gate[2:4]), day, day, "gate_downstream", gate)
        if q["F"] + self.data.udp.min_tof < q["B"]:
            extra = {"mode": "gate_event", "route": route, "classes": classes, "a": cut, "b": cut + 1, "gate": gate,
                     "edges": [GATE], "ready": q["F"], "due": q["B"], "anchor": legs, "day": day, "score": .01}
            extra["key"] = token(("gate_event", route, round(q["F"], 2), round(q["B"], 2)))
            self.plans.append(extra)

    def plan_deadline(self):
        day = self.task["day"]
        for item in self.task["witnesses"]:
            route = tuple(item["route"])
            legs = tuple(map(tuple, item["legs"]))
            classes = tuple(int(leg[-1] > 100.) for leg in legs)
            self.plans_from_sides(route, classes, legs, 0, 48, 0., day, day, "deadline", None)
        self.metrics["deadline_windows"] = len(self.plans)

    def plan_gate_evidence(self):
        report = read_json(self.data.args.run_dir / "initial-gate-profile.json")
        for item in report["witnesses"]:
            self.plan_gate(item, self.task["day"])
        self.metrics["gate_deficit_days"] = min((w["prefix_gap"] + w["suffix_gap"] for w in report["witnesses"]),
                                                default=None)

    def plan_geometry(self):
        """Find the first unsampled transfer on newly certified gateway patterns."""
        data = self.data
        proof = read_json(data.args.run_dir / "geometry-proof.json")
        deadline = self.task["day"]
        deepest = 0
        for item in proof["witnesses"]:
            self.check()
            route = tuple(item["route"])
            edges = tuple(pairwise(route))
            classes = tuple(int(e == GATE or (e[0] in data.high_set) != (e[1] in data.high_set)) for e in edges)
            if sum(classes) != 5:
                raise RuntimeError("Geometry witness did not reserve exactly five exceptions")
            F, B = self.sides(edges, classes, 0., deadline)
            fi = max(i for i, t in enumerate(F) if t is not None)
            bi = min(i for i, t in enumerate(B) if t is not None)
            deepest = max(deepest, fi + 48 - bi)
            if fi == 48:
                legs, _ = data.sample(route, tuple((a, b) for a, b in edges), GATE)
                if legs:
                    self.retain(route, legs, "timed geometry witness")
                    self.metrics["timed_geometry_witnesses"] += 1
                    gate_pos = edges.index(GATE)
                    gate = legs[gate_pos]
                    self.plans_from_sides(route, classes, legs, 0, 48, 0., deadline, deadline,
                                          "geometry_forward", gate)
                    if B[gate_pos + 1] is not None:
                        self.plans_from_sides(route, classes, legs, 0, gate_pos, 0.,
                            B[gate_pos + 1] - gate[3], deadline, "geometry_reverse", gate)
                continue
            points = []
            if fi < 48:
                ready = F[fi]
                # Use an actual suffix clock if it reaches this edge. With
                # two disjoint profiles, probe only the next time window.
                due = B[fi + 1] if B[fi + 1] is not None else min(deadline, ready + (2.8 if classes[fi] else 5.0))
                points.append((fi, ready, due, "geometry_forward"))
            if bi > 0:
                due = B[bi]
                ready = F[bi - 1] if F[bi - 1] is not None else max(0., due - (2.8 if classes[bi - 1] else 5.0))
                points.append((bi - 1, ready, due, "geometry_reverse"))
            for i, ready, due, mode in points:
                if due <= ready + data.udp.min_tof:
                    continue
                gate = next((x for x in (data.bank.get(*GATE, 1, 83.12), data.bank.get(*GATE, 1, 89.9)) if x), None)
                if gate is None:
                    continue
                self.plans.append({"mode": mode, "day": deadline, "route": route, "classes": classes,
                   "a": i, "b": i + 1, "ready": ready, "due": due, "anchor": (), "edges": [edges[i]],
                   "gate": gate[1], "left_profile": F, "right_profile": B,
                   "score": 1.5 + .04 * max(0, bi-fi),
                   "key": token((mode, route, i, round(ready, 2), round(due, 2)))})
        self.metrics["geometry_windows"] = len(self.plans)
        self.metrics["geometry_deepest_covered_boundaries"] = deepest

    def targeted(self):
        d, plan = self.data, self.task["plan"]
        route, anchor = tuple(plan["route"]), tuple(map(tuple, plan["anchor"]))
        lo, hi = plan["ready"], plan["due"]
        a, b = plan["a"], plan["b"]
        edges = tuple(map(tuple, plan["edges"]))
        flags = tuple(plan["classes"])
        self.configure_joint(anchor)
        args = SimpleNamespace(guard=.00012, samples=7, starts=7, branch_starts=4, maxiter=72,
                               evolve=20 if b - a < 5 else 0)
        guard = (.0, .07, .19) if b - a <= 4 else (.0, .08)
        for margin in guard:
            self.check()
            latest = min(112., hi + margin)
            if len(edges) == 1:
                limit = 600. if flags[a] else 100.
                try:
                    rows, v = fit_transfer_window(d.udp, *edges[0], lo, latest, limit - .00012,
                             min(self.stop, time.monotonic() + 3.), random.Random(182933 + a))
                except BudgetExpired:
                    rows, v = (), math.inf
                if math.isfinite(v):
                    self.metrics["min_window_excess"] = min(self.metrics.get("min_window_excess", math.inf), max(0., v - limit))
                self.add(rows)
            else:
                best, options, branches, calls = joint.optimize_pair(edges, flags[a:b], lo, latest,
                    (), args, 53891 + a * 23 + b, min(self.stop, time.monotonic() + 8.), anchor)
                self.metrics["lambert"] += calls
                self.metrics["branch_trials"] += sum(branches.values())
                if best is not None:
                    self.metrics["min_window_excess"] = min(self.metrics.get("min_window_excess", math.inf), best[0][0])
                self.add({leg for seq in options for leg in seq if math.isfinite(leg[-1]) and leg[-1] <= 600.})
        target = tuple(plan["gate"])[:2] if plan.get("gate") else None
        q, depth = d.sample(route, tuple((x, y) for x, y in pairwise(route)), target)
        self.metrics["reached_transfers"] = depth
        if q:
            self.retain(route, q, plan["mode"])
            self.metrics["target_gap_days"] = finish(q) - plan["day"]

    def phase_event(self, edge, spent, ready, due, phase, reverse):
        """Find separate feasible contacts by optimizing individual Lambert roots."""
        u = self.data.udp
        minimum = u.min_tof + 2e-9
        cap = u.dv_threshold_exception if spent else u.dv_threshold
        if due - ready <= minimum:
            return
        cache = {}
        starts = defaultdict(list)

        def branches(point):
            dep, flight = map(float, point)
            key = (dep, flight)
            if key not in cache:
                self.check()
                self.metrics["phase_lambert"] += 1
                cache[key] = joint.branch_values(u, *edge, dep, max(minimum, flight))
            return cache[key]

        for departure in np.linspace(.02, .92, 8):
            dep = ready + departure * (due - ready - minimum)
            for ratio in (.02, .14, .35, .66, .96):
                point = (dep, minimum + ratio * (due - dep - minimum))
                for root, dv in branches(point).items():
                    starts[root].append((dv, point))
        # Always try both orientations, including the best available
        # multi-revolution roots. Rotate which of the remaining roots start first.
        families = defaultdict(list)
        for root, samples in starts.items():
            samples.sort()
            families[root[0], root[1] > 0].append((samples[0][0], root))
        for family in sorted(families):
            ordered = sorted(families[family])
            chosen = [ordered[0]]
            if len(ordered) > 1:
                chosen.append(ordered[1 + phase % (len(ordered) - 1)])
            for _, root in chosen:
                self.metrics["phase_branch_trials"] += 1
                samples = starts[root]
                initial = [samples[0][1]]
                distant = next((p for _, p in samples[1:] if
                                math.dist(initial[0], p) >= (due - ready) / 4), None)
                if distant is not None:
                    initial.append(distant)
                for start in initial:
                    if time.monotonic() + .15 >= self.stop:
                        return

                    def dv(point):
                        return branches(point).get(root, 1e5)

                    bounds = ((ready, due - minimum), (minimum, due - ready))
                    clock = {"type": "ineq", "fun": lambda z: due - z[0] - z[1]}
                    fit = minimize(dv, start, method="SLSQP", bounds=bounds,
                                   constraints=clock, options={"maxiter": 28, "ftol": 1e-7})
                    dep, flight = map(float, fit.x)
                    value = dv(fit.x)
                    excess = max(0., value - cap)
                    if excess < self.metrics.get("phase_min_excess", math.inf):
                        self.metrics["phase_min_excess"] = excess
                        self.metrics["phase_best_point"] = [dep, flight, value]
                    if value <= cap - .00012:
                        goal = (lambda z: -z[0]) if reverse else (lambda z: z[0] + z[1])
                        bound = {"type": "ineq", "fun": lambda z: (cap - .00012 - dv(z)) / 100.}
                        fast = minimize(goal, fit.x, method="SLSQP", bounds=bounds, constraints=(clock, bound),
                                        options={"maxiter": 28, "ftol": 1e-9})
                        rows = []
                        for point in (fit.x, fast.x):
                            dep, flight = map(float, point)
                            if ready <= dep and minimum <= flight and release(dep, flight) <= due and dv(point) <= cap:
                                rows.append((*edge, dep, flight, dv(point)))
                        self.add(rows)

    def research_window(self, edges, classes, first, last, reverse, phase):
        """Find a repair window bounded by the measured clocks where possible."""
        n = len(edges)
        head = max(i for i, clock in enumerate(first) if clock is not None)
        tail = min(i for i, clock in enumerate(last) if clock is not None)
        pivot = max(0, tail - 1) if reverse else min(n - 1, head)
        if head == n and tail == 0:
            # Both paths exist. Find the boundary with the least temporal slack.
            pivot = min(range(n), key=lambda i: last[i] - first[i])
        minimum = self.data.udp.min_tof
        sizes = (3, 5, 2, 7, 4, 6, 8)
        for width in sizes[phase % len(sizes):] + sizes[:phase % len(sizes)]:
            choices = []
            for i in range(max(0, pivot - width + 1), min(pivot + 1, n - width + 1)):
                j = i + width
                lo, hi = first[i], last[j]
                if lo is not None and hi is not None and hi - lo > width * minimum:
                    miss = max(0., first[j] - hi) if first[j] is not None else 0.
                    choices.append((miss, hi - lo, i, j))
            if choices:
                _, _, i, j = min(choices)
                return i, j, first[i], last[j], pivot
        # Disjoint labels. Learn whether the failed edge can advance one of
        # the profiles without borrowing an exception from the opposite side.
        i = pivot
        period = max(self.data.periods[list(edges[i])])
        span = min(5., max(4 * minimum, 1.4 * period))
        if reverse:
            due = last[i + 1] if last[i + 1] is not None else last[tail]
            return i, i + 1, max(0., due - span), due, i
        ready = first[i] if first[i] is not None else first[head]
        return i, i + 1, ready, min(112., ready + span), i

    def phase_search(self):
        task, data = self.task, self.data
        route, classes = tuple(task["route"]), tuple(task["classes"])
        edges = tuple(pairwise(route))
        cut = edges.index(GATE)
        side, phase, day = task["side"], task["phase"], task["day"]
        reverse = side == "downstream"
        self.metrics["tested_pattern"] = task["pattern"]
        self.metrics["phase_index"] = phase
        front, back = self.sides(edges, classes, 0., day)
        gates = data.bank.ranked_rows(*GATE, 87.5, data.bank.cap, 87.5)
        raw = data.bank.base.tables.get((*GATE, 1))
        if raw is not None:
            gates = np.concatenate((gates, raw[0]))
        gates = [tuple(map(float, row)) for row in gates if row[2] > data.bank.normal]
        F, B = front[cut], back[cut + 1]
        if not gates:
            return
        def gap(row, incoming, outgoing):
            return (max(0., incoming - row[0]) if incoming is not None else 0.) + (
                    max(0., release(*row[:2]) - outgoing) if outgoing is not None else 0.)

        clock = min(gates, key=lambda row: (gap(row, F, B), abs(row[0] - task["reference_gate"]), row[1]))
        offset = PHASE_OFFSETS[phase % len(PHASE_OFFSETS)]
        period = max(data.periods[list(GATE)])
        target = clock[0] + offset * period
        gate = min(gates, key=lambda row: gap(row, F, B) + 1.5 * abs(row[0] - target))
        self.metrics["prefix_clock"] = F
        self.metrics["suffix_clock"] = B
        self.metrics["gate_departure"] = gate[0]
        self.metrics["prefix_depth_before"] = max(i for i, x in enumerate(front) if x is not None)
        self.metrics["suffix_depth_before"] = len(edges) - min(i for i, x in enumerate(back) if x is not None)
        if F is not None and B is not None:
            self.metrics["gate_deficit_before"] = gap(clock, F, B)
        if side == "gate":
            k = cut
            # Repair both sides and the gate together whenever the clock
            # profiles can anchor a block spanning the gate.
            widths = (1, 2, 3, 4)
            options = [(i, j) for width in widths for i in (max(0, cut - width),)
                       for j in (min(len(edges), cut + width + 1),)
                       if front[i] is not None and back[j] is not None
                       and back[j] - front[i] > (j - i) * data.udp.min_tof]
            if options:
                i, j = options[phase % len(options)]
                lo, hi = front[i], back[j]
            else:
                i, j = cut, cut + 1
                lo = max(0., min(F if F is not None else target, target) - .18 * period)
                hi = min(112., max(B if B is not None else target, target) + .55 * period)
        else:
            left, right = (cut + 1, len(edges)) if reverse else (0, cut)
            start, end = (release(*gate[:2]), day) if reverse else (0., gate[0])
            first, last = self.sides(edges[left:right], classes[left:right], start, end)
            i, j, lo, hi, pivot = self.research_window(edges[left:right], classes[left:right], first, last, reverse, phase)
            i, j, k = i + left, j + left, pivot + left
            pivot_clock = last[pivot + 1] if reverse else first[pivot]
        self.metrics["repair_edges"] = [list(e) for e in edges[i:j]]
        signatures = set(task["seen"])
        if j > i + 1:
            signature = token((edges[i:j], classes[i:j], round(lo, 3), round(hi, 3), "joint"))
            if signature not in signatures:
                self.metrics["joint_signature"] = signature
                self.configure_joint(task.get("anchors", ()))
                settings = SimpleNamespace(guard=.00012, samples=8, starts=6, branch_starts=5,
                                           maxiter=65, evolve=14)
                best, options, trials, calls = joint.optimize_pair(edges[i:j], classes[i:j], lo, hi, (),
                     settings, int(task["key"][-8:], 16), min(self.stop - .9, time.monotonic() + 5.), prefer_latest=reverse)
                self.metrics.update(joint_lambert=calls, joint_branch_trials=sum(trials.values()))
                if best is not None:
                    self.metrics["joint_min_excess"] = best[0][0]
                    atomic_json(self.directory / "joint-witness.json", {"max_excess": best[0][0], "legs": best[1]})
                self.add({leg for rows in options for k, leg in enumerate(rows)
                          if leg[-1] <= (data.bank.cap if classes[i + k] else data.bank.normal)})
        # Probe the adjacent failed interface in a phase interval, including
        # windows outside the previously sampled join triangle. Only events
        # with strict individual caps enter the bank.
        local_period = max(data.periods[list(edges[k])])
        base = hi if reverse else lo
        if side != "gate" and pivot_clock is not None:
            base = pivot_clock
        previous = task.get("prior_contact")
        if previous and tuple(previous["edge"]) == edges[k]:
            dep, flight, _ = previous["point"]
            best_clock = dep + flight if reverse else dep
            base = .55 * base + .45 * best_clock
        center = base + offset * local_period
        span = max(4 * data.udp.min_tof, min(4., 1.4 * local_period))
        left = max(0., center - (.88 if reverse else .12) * span)
        right = min(112., center + (.12 if reverse else .88) * span)
        signature = token((edges[k], classes[k], round(left, 3), round(right, 3), side))
        if signature not in signatures:
            self.metrics["phase_signature"] = signature
            self.metrics["phase_edge"] = list(edges[k])
            self.metrics["phase_window"] = [left, right]
            self.phase_event(edges[k], classes[k], left, right, phase, reverse)
        f, b = self.sides(edges, classes, 0., day)
        self.metrics["prefix_depth_after"] = max(i for i, x in enumerate(f) if x is not None)
        self.metrics["suffix_depth_after"] = len(edges) - min(i for i, x in enumerate(b) if x is not None)
        if F is not None and f[cut] is not None:
            self.metrics["prefix_advance"] = F - f[cut]
        if B is not None and b[cut + 1] is not None:
            self.metrics["suffix_advance"] = b[cut + 1] - B
        if f[cut] is not None and b[cut + 1] is not None:
            contacts = gates + [row[2:] for row in self.events if row[:2] == GATE and row[4] > data.bank.normal]
            self.metrics["gate_deficit_after"] = min(gap(row, f[cut], b[cut + 1]) for row in contacts)
        q, depth = data.sample(route, edges, GATE)
        self.metrics["reached_transfers"] = depth
        if q:
            self.metrics["research_finish"] = finish(q)
            self.retain(route, q, "phase-aware gateway reconstruction")

    def seam_plan(self, route, classes, a, b, lo, hi, prefix, suffix, score, source):
        edges = tuple(pairwise(route))
        scope = edges[a:b]
        key = token((scope, tuple(classes[a:b]), round(float(lo), 3), round(float(hi), 3)))
        return {"key": key, "route": route, "classes": classes, "a": a, "b": b,
                "lo": lo, "hi": hi, "prefix": prefix, "suffix": suffix, "day": self.task["day"],
                "edges": scope, "score": score, "source": source}

    def free_mine(self):
        """Join unrestricted complementary labels and keep diverse reconnections."""
        data, task = self.data, self.task
        allowed = (data.normal, data.allowed)
        args = SimpleNamespace(target=task["day"], profile_margin=task["margin"], seconds=15.,
                               states=task["states"], focus="all")
        paths = [tuple(path) for path in task["paths"]]
        with tempfile.TemporaryDirectory(prefix="profiles-", dir=self.directory) as directory:
            sides = joint.ClockSides(args, Path(directory), data.udp, data.grid, self.archive_extras(), allowed)
            jobs = joint.collect_joins(sides, paths, allowed, args, data.udp, self.check)
            self.metrics["complementary_jobs"] = len(jobs)
            routes, families = set(), Counter()
            seen = set(task.get("seen", ()))
            for job in jobs:
                self.check()
                p, pre = sides.trace(job.left, job.li)
                s, post = sides.trace(job.right, job.ri, True)
                route = (*p, *job.nodes[1:-1], *s)
                if GATE in pairwise(route):
                    continue
                routes.add(route)
                flags = (*[int(row[4] > data.bank.normal) for row in pre], *job.classes,
                         *[int(row[4] > data.bank.normal) for row in post])
                seams = (job.nodes[:2], job.nodes[-2:], sum(job.classes), job.kind)
                if families[seams] >= 2:
                    continue
                joints = self.seam_plan(route, flags, len(pre), len(flags) - len(post), job.lo, job.hi,
                                        pre, post, -job.rank, "sparse complementary labels")
                if joints["key"] not in seen:
                    seen.add(joints["key"])
                    families[seams] += 1
                    self.plans.append(joints)
            self.metrics["free_orders"] = len(routes)
            self.metrics["reconnection_families"] = len(families)
            # A quota guarantees the optimizer sees small connected repairs
            # as well as the optimistically ranked long, separated joins.
            self.plans.sort(key=lambda p: (p["score"], p["key"]))
            small = [p for p in self.plans if len(p["edges"]) <= 5][:16]
            large = [p for p in self.plans if len(p["edges"]) > 5][:24]
            self.plans[:] = small + large

    def clock_witness(self, edges, flags, start, end):
        bank = self.data.bank
        prefix, suffix = [], []
        ready, due = start, end
        for (a, b), extra in zip(edges, flags):
            row = bank.get(a, b, extra, ready)
            if row is None:
                break
            ready, leg = row
            prefix.append(leg)
        for (a, b), extra in zip(reversed(edges), reversed(flags)):
            row = bank.latest(a, b, extra, due)
            if row is None:
                break
            due, flight, dv = row
            suffix.append((a, b, due, flight, dv))
        return prefix, suffix[::-1]

    def clock_mine(self):
        """Compress a measured wait under exact exterior clocks and classes."""
        task = self.task
        legs = tuple(map(tuple, task["legs"]))
        route = (legs[0][0], *(z[1] for z in legs))
        edges = tuple(pairwise(route))
        classes = tuple(int(z[4] > self.data.bank.normal) for z in legs)
        pre, post = self.clock_witness(edges, classes, 0., task["day"])
        minimum = self.data.udp.min_tof
        known = set(task["seen"])
        for width in (3, 4, 6, 8):
            for i in range(min(len(pre), len(edges) - width) + 1):
                j = i + width
                if j < len(edges) - len(post) or GATE in edges[i:j]:
                    continue
                before, after = pre[:i], post[j - (len(edges) - len(post)):]
                lo = release(*before[-1][2:4]) if before else 0.
                hi = after[0][2] if after else task["day"]
                span = hi - lo - width * minimum
                if span <= 1e-6 or j <= len(pre) and release(*pre[j - 1][2:4]) <= hi:
                    continue
                prev = max(lo, release(*legs[i - 1][2:4]) if i else 0.)
                amounts = []
                for a, b, dep, flight, _ in legs[i:j]:
                    amounts.append((max(0., dep - prev), flight - minimum))
                    prev = release(dep, flight)
                scale = min(1., (span - 1e-7 * width) / sum(sum(q) for q in amounts)) if any(map(sum, amounts)) else 1.
                anchors = []
                ready = lo
                for (a, b, _, _, dv), (wait, flight) in zip(legs[i:j], amounts):
                    dep = ready + max(0., scale) * wait + 1e-8
                    tof = minimum + max(0., scale) * flight
                    anchors.append((a, b, dep, tof, dv))
                    ready = release(dep, tof)
                pressure = max(0., prev - hi)
                score = .08 * width + pressure - sum(z[0] for z in amounts)
                plan = self.seam_plan(route, classes, i, j, lo, hi, before, after, score,
                                      "compressed measured waits")
                if plan["key"] not in known:
                    self.plans.append(dict(plan, anchor=anchors))
        self.plans.sort(key=lambda p: (p["score"], p["key"]))
        self.plans[:] = self.plans[:18]
        self.metrics["clock_repairs"] = len(self.plans)

    def split_missing_interior(self, plan):
        """Replace an unusable long bridge by repairs pinned to real events."""
        i, j, lo, hi = (plan[key] for key in ("a", "b", "lo", "hi"))
        block = tuple(map(tuple, plan["edges"]))
        classes = tuple(plan["classes"])
        pre, post = self.clock_witness(block, classes[i:j], lo, hi)
        n = len(block)
        options = []
        for a in range(len(pre) + 1):
            for b in range(max(n - len(post), a + 2), min(n, a + 6) + 1):
                left = release(*pre[a - 1][2:4]) if a else lo
                tail = post[b - (n - len(post)):]
                right = tail[0][2] if tail else hi
                if right - left <= (b - a) * self.data.udp.min_tof:
                    continue
                if b <= len(pre) and release(*pre[b - 1][2:4]) <= right:
                    continue
                before = (*plan["prefix"], *pre[:a])
                after = (*tail, *plan["suffix"])
                shortfall = max(0., release(*pre[b - 1][2:4]) - right) if b <= len(pre) else 0.
                score = shortfall + .18 * (b - a) - min(right - left, 2.)
                options.append(self.seam_plan(plan["route"], classes, i + a, i + b, left, right,
                                              before, after, score, "measured interior bottleneck"))
        options.sort(key=lambda p: (p["score"], p["key"]))
        if not options:
            return 0
        self.plans.extend(options[:3])
        return min(3, len(options))

    def rewire_mine(self):
        """Price changed core connections and a movable fifth exception."""
        task, data = self.task, self.data
        seed = tuple(task["route"])
        reference = set(pairwise(seed))
        u = data.udp
        candidates = []
        seen = {seed}
        for route, cuts in reconnections(seed, task["move"]):
            if not self.metrics["rewire_examined"] % 128:
                self.check()
            self.metrics["rewire_examined"] += 1
            if route in seen:
                continue
            changed = [(i, (route[i], route[i + 1])) for i in cuts if 0 <= i < len(route) - 1]
            if any(not data.allowed[e] for _, e in changed):
                continue
            edges = tuple(pairwise(route))
            if any(not data.allowed[edge] for edge in edges):
                continue
            forced = tuple(int(not data.normal[e]) for e in edges)
            if sum(forced) > u.n_dv_exception:
                continue
            seen.add(route)
            self.metrics["geometric_orders"] += 1
            # Preserve the new junctions even when a reversed interior has
            # many additional changes. Estimate feasibility at real clocks.
            indices = tuple(sorted({i for i, e in changed if e not in reference}))
            if not indices:
                continue
            rank = 1.4 * (GATE in edges) + .025 * sum(e not in reference for e in edges)
            candidates.append((rank, route, indices, forced))
        candidates.sort()
        old = set(task["seen"])
        old_exceptions = set(map(tuple, task["exceptions"]))
        family = Counter()
        for _, route, indices, forced in candidates[:180]:
            self.check()
            edges = tuple(pairwise(route))
            allocations = [forced]
            if sum(forced) < u.n_dv_exception:
                # Moving the exception to a normal-cap junction is useful
                # only if the rest of the route can live within the budget.
                optional = [i for i in indices if not forced[i] and edges[i] != GATE]
                allocations.extend(tuple(int(k or j == i) for j, k in enumerate(forced)) for i in optional)
                previous = [i for i, edge in enumerate(edges) if edge in old_exceptions and not forced[i] and edge != GATE]
                allocations.extend(tuple(int(k or j == i) for j, k in enumerate(forced)) for i in previous[:1])
            for classes in dict.fromkeys(allocations):
                pre, post = self.clock_witness(edges, classes, 0., task["day"])
                self.metrics["rewire_profiles"] += 1
                if len(pre) == len(edges) and finish(pre) < self.best:
                    self.retain(route, pre, "rewired route clock labels")
                if len(pre) + len(post) < len(edges) - 21:
                    continue
                for i in range(max(0, min(indices) - 5), min(len(pre), max(indices) + 1) + 1):
                    for width in (2, 3, 4, 6, 9, 13, 19):
                        j = i + width
                        if not len(edges) - len(post) <= j <= len(edges) or not any(i <= k < j for k in indices):
                            continue
                        lo = release(*pre[i - 1][2:4]) if i else 0.
                        tail = post[j - (len(edges) - len(post)):]
                        hi = tail[0][2] if tail else task["day"]
                        if hi - lo <= width * u.min_tof:
                            continue
                        if j <= len(pre) and release(*pre[j - 1][2:4]) <= hi:
                            continue
                        gaps = (edges[i], edges[j - 1], sum(classes[i:j]))
                        if family[gaps] >= 2:
                            continue
                        score = .13 * width - min(hi - lo, 2.) + .75 * (GATE in edges)
                        plan = self.seam_plan(route, classes, i, j, lo, hi, pre[:i], tail,
                                              score, "directed core reconnection")
                        if plan["key"] in old:
                            continue
                        old.add(plan["key"])
                        family[gaps] += 1
                        self.plans.append(plan)
        self.plans.sort(key=lambda p: (p["score"], p["key"]))
        self.plans[:] = self.plans[:28]

    def seam_repair(self):
        plan, data = self.task["seam"], self.data
        route, flags = tuple(plan["route"]), tuple(plan["classes"])
        edges = tuple(pairwise(route))
        i, j, lo, hi = (plan[key] for key in ("a", "b", "lo", "hi"))
        pre, post = (tuple(map(tuple, plan[key])) for key in ("prefix", "suffix"))
        if len(pre) != i or len(post) != len(edges) - j or sum(flags) > data.udp.n_dv_exception:
            raise ValueError("Joint seam profile has inconsistent coverage or exception allocation")
        classes, block = flags[i:j], edges[i:j]
        self.configure_joint((*pre, *post, *plan.get("anchor", ())))
        opts = SimpleNamespace(samples=8, starts=7, branch_starts=5, evolve=13, guard=.00012,
                               maxiter=64, bridge_scan_limit=160, bridges=8, rng=193921)
        connected = len(block) <= 6 or plan["source"] in ("expanded measured near seam", "compressed measured waits")
        kind = "connected" if connected else "separated"
        job = joint.Join(0, 0, 0, 0, route[i:j + 1], classes, lo, hi, 0., kind)
        result, options, branches, calls, variants, contacts, _ = joint.run_job(
            job, opts, int(plan["key"][-8:], 16), min(self.stop - 1., time.monotonic() + 13.),
            anchor=plan.get("anchor", ()))
        self.metrics.update(seam_lambert=calls, seam_branches=sum(branches.values()), seam_contacts=contacts)
        self.add({r for rows in options for k, r in enumerate(rows)
                  if r[4] <= (data.bank.cap if classes[k] else data.bank.normal)})
        if result is not None:
            rank, rows = result
            self.metrics["seam_excess"] = rank[0]
            atomic_json(self.directory / "seam-witness.json", {"max_excess": rank[0], "legs": rows})
            if rank[0] <= 0.:
                low, high = plan.get("nominal_clocks", (lo, hi))
                debt = max(0., low - rows[0][2]) + max(0., release(*rows[-1][2:4]) - high)
                if plan.get("nominal_clocks"):
                    self.metrics["clock_debt_days"] = debt
                if debt == 0.:
                    self.metrics["physical_seam"] = 1
                    self.retain(route, (*pre, *rows, *post), plan["source"])
            elif (rank[0] <= 45. and len(block) <= 9 and (pre or post) and not plan.get("nominal_clocks")
                  and (plan["source"] != "expanded measured near seam" or
                       rank[0] + .5 < plan.get("parent_excess", rank[0]))):
                # Free neighboring transfers to redistribute clock slack,
                # keeping the original outer chronological proof and budget.
                a, b = i - bool(pre), j + bool(post)
                before, after = pre[:a], post[b - j:]
                low = release(*before[-1][2:4]) if before else 0.
                high = after[0][2] if after else plan["day"]
                child = self.seam_plan(route, flags, a, b, low, high, before, after,
                                       rank[0] / 50. - 2., "expanded measured near seam")
                child["anchor"] = (*pre[a:], *rows, *post[:b - j])
                child["parent_excess"] = rank[0]
                self.plans.append(child)
            if 0. < rank[0] <= 65. and not plan.get("nominal_clocks"):
                self.reallocate_seam(plan, rows)
                self.measure_seam_clocks(plan, rows, rank[0])
        elif not variants and len(block) > 6:
            # The optimistic length estimate hid an impossible sampled
            # interior. Reconnect near the first/last witnessed break.
            self.metrics["interior_replans"] = self.split_missing_interior(plan)
            front, back = self.sides(block, classes, lo, hi)
            for phase in (0, 1, 2):
                a, b, low, high, _ = self.research_window(block, classes, front, back, bool(phase % 2), phase)
                if b - a > 6 or high - low <= data.udp.min_tof:
                    continue
                k = a if phase % 2 == 0 else b - 1
                if high - low > 4.:
                    if phase % 2:
                        low = high - 4.
                    else:
                        high = low + 4.
                self.phase_event(block[k], classes[k], low, high, phase, bool(phase % 2))
                break
            if self.events:
                caps = [data.bank.cap if k else data.bank.normal for k in classes[1:-1]]
                bridges, _, _ = joint.bridge_options(joint.WORKER_INDEX, block[1:-1], caps,
                                                     lo, hi, data.udp.min_tof, 1, 1)
                if bridges:
                    follow = dict(plan, key=token((plan["key"], "opened bridge")), score=-1.6,
                                  source="new sampled interior bridge")
                    self.plans.append(follow)
        bound = min(111.95, max(plan["day"], self.best + .5))
        sampled, _ = data.sample(route, edges)
        if sampled and finish(sampled) <= bound:
            self.metrics["seam_sampled_finish"] = finish(sampled)
            self.retain(route, sampled, "seam event feedback")

    def reallocate_seam(self, plan, rows):
        """Recompute both exact profiles after moving an optional exception."""
        data = self.data
        route, classes = tuple(plan["route"]), tuple(plan["classes"])
        edges = tuple(pairwise(route))
        a, b = plan["a"], plan["b"]
        needy = sorted(((-(row[4] - data.bank.normal), i) for i, row in enumerate(rows, a)
                        if not classes[i] and edges[i] != GATE and row[4] > data.bank.normal))
        donors = [i for i, k in enumerate(classes) if k and data.normal[edges[i]]]
        if sum(classes) < data.udp.n_dv_exception:
            donors.insert(0, None)
        if not needy or not donors:
            return
        for _, use in needy[:2]:
            for drop in sorted(donors, key=lambda i: -1 if i is None else abs(i - use))[:2]:
                allocation = list(classes)
                if drop is not None:
                    allocation[drop] = 0
                allocation[use] = 1
                prefix, suffix = self.clock_witness(edges, allocation, 0., plan["day"])
                first = min(a, len(prefix))
                last = max(b, len(edges) - len(suffix))
                if last - first > 9:
                    continue
                before, after = prefix[:first], suffix[last - (len(edges) - len(suffix)):]
                lo = release(*before[-1][2:4]) if before else 0.
                hi = after[0][2] if after else plan["day"]
                if hi - lo <= (last - first) * data.udp.min_tof:
                    continue
                change = self.seam_plan(route, tuple(allocation), first, last, lo, hi, before, after,
                                        -.9 + .06 * (last - first), "measured exception redistribution")
                self.plans.append(change)
                self.metrics["exception_followups"] += 1

    def measure_seam_clocks(self, plan, rows, excess):
        i, j = plan["a"], plan["b"]
        if j - i > 6 or plan["source"] == "expanded measured near seam":
            return
        lo, hi = plan["lo"], plan["hi"]
        edges = tuple(map(tuple, plan["edges"]))
        pressure = max(range(len(rows)), key=lambda k: rows[k][4] - (
            self.data.bank.cap if plan["classes"][i + k] else self.data.bank.normal))
        if edges[pressure] == GATE:
            return
        period = max(self.data.periods[list(edges[pressure])])
        span = min(2.2, max(.3, .7 * period))
        for low, high in ((max(0., lo - span), hi), (lo, min(112., hi + span))):
            if high - low <= hi - lo + .02:
                continue
            probe = self.seam_plan(plan["route"], plan["classes"], i, j, low, high,
                                   plan["prefix"], plan["suffix"], excess / 85. - 1.2,
                                   "measured boundary clock probe")
            probe.update(nominal_clocks=(lo, hi), anchor=rows)
            self.plans.append(probe)

    def run(self):
        status = "done"
        try:
            getattr(self, self.task["kind"])()
        except Interrupt:
            status = "interrupted" if CHILD_STOP else "time_cap"
        except BaseException:
            status = "failed"
            raise
        finally:
            best = sorted(self.archive.values(), key=lambda item: item["finish"])[:55]
            near = sorted(self.near, key=lambda item: -item["gap"])[:26]
            if self.task["kind"] in ("free_mine", "rewire_mine", "clock_mine"):
                self.plans = sorted(self.plans, key=lambda p: (p["score"] + .38 * max(0, len(p["edges"]) - 5),
                                                               p["key"]))[:48]
            atomic_json(self.directory / "result.json", {"status": status, "events": sorted(self.events),
                "archive": best, "near": near, "pending": self.pending, "metrics": dict(self.metrics),
                "plans": self.plans})


CHILD_STOP = False


def child(data, task, directory, parent):
    def stop(*_):
        global CHILD_STOP
        CHILD_STOP = True
        raise Interrupt

    os.setsid()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != parent:
        return
    with (directory / "worker.log").open("a", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        print(task["kind"], task["key"], flush=True)
        Work(data, task, directory).run()


def memory():
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    free = int(info["MemAvailable"].split()[0]) // 1024
    swap = int(info["SwapFree"].split()[0]) // 1024
    group = Path("/proc/self/cgroup").read_text().split("::", 1)[-1].strip().lstrip("/")
    file = Path("/sys/fs/cgroup") / group / "memory.current"
    current = int(file.read_text()) // (1024 ** 2) if file.is_file() else 0
    return free, swap, current


class Campaign:
    def __init__(self, args):
        self.args, self.root = args, args.run_dir
        self.file = self.root / "state.json"
        self.data = Data(args)
        self.config = {k: str(getattr(args, k)) for k in ("seed", "prior", "diagnostic", "bank")}
        self.config.update(seconds=args.seconds, workers=args.workers, checksum=self.data.digest)
        if args.adaptive_from:
            self.config["adaptive_from"] = str(args.adaptive_from)
        self.overlay = set()
        file = self.root / "overlay.json"
        if file.is_file():
            self.overlay.update(tuple(x) for x in read_json(file))
        for leg in self.overlay:
            self.data.bank.add(leg)
        self.archive = {}
        file = self.root / "archive.json"
        if file.is_file():
            self.archive.update(read_json(file))
        else:
            inherited = (list(read_json(args.adaptive_from / "archive.json").values()) if args.adaptive_from else [])
            for q in [*self.data.old_state["pool"].values(), *inherited, {"route": self.data.route, "legs": self.data.legs}]:
                legs = tuple(map(tuple, q["legs"]))
                route = tuple(q["route"])
                _, _, _, gateways, _, _ = shape(route, self.data.high_set, self.data.group_index)
                optional = [l[:2] for l in legs if l[-1] > 100 and l[:2] not in gateways]
                signature = token((route, optional))
                clock = tuple(round(l[2] / .1) for l in legs if l[:2] in gateways)
                key = token((signature, clock))
                self.archive[key] = {"key": key, "signature": signature, "route": route, "legs": legs,
                    "finish": finish(legs), "crossings": len(gateways), "gateways": gateways,
                    "optional": optional, "clock": clock, "source": "pilot archive"}
        self.stopping = False
        self.live = {}
        self.checked = set()
        self.last_save = self.last_log = time.monotonic()
        self.old_branches = set(self.data.old_state["branches"])
        self.ctx = mp.get_context("fork")
        if args.resume:
            self.state = read_json(self.file)
            if self.state["config"] != self.config:
                raise ValueError("Resume requires the same configuration")
            _, recheck, _, _ = strict(self.data.udp, self.state["best_record"])
            if recheck["fitness"][0] != self.state["best"]:
                raise ValueError("Checkpoint best differs from strict replay")
        else:
            now = time.time()
            self.state = {"config": self.config, "created": now, "expires": now + args.seconds,
                          "best": self.data.day, "best_record": str(args.seed), "records": [],
                          "jobs": [], "totals": {}, "near": {}, "feedback_overlay": -1,
                          "peak_service_mib": 0, "round": 0, "peak_workers": 0}
        self.done = set()
        self.reconnect = getattr(args, "reconnect", False)
        if self.reconnect:
            self.state.setdefault("reconnection", {"batches": [], "plans": {}, "feedback_revision": 0,
                                                   "evidence_before": self.state["evidence"]["material_events"]})
        past_seams = self.root / "historical-connected-seams.json"
        self.historical_seams = set(read_json(past_seams)) if self.reconnect and past_seams.is_file() else set()
        self.pending = {}
        self.retries = {}
        self.recovered = {}
        saved_frontiers = self.root / "recovered-frontiers.json"
        if saved_frontiers.is_file():
            self.recovered.update((item["root_key"], item) for item in read_json(saved_frontiers))
        for q in self.state["jobs"]:
            sub = self.directory(q["id"])
            if q["status"] == "running":
                q["status"] = "interrupted"
                if (sub / "result.json").is_file():
                    self.consume(q, read_json(sub / "result.json"), recovered=True)
            retryable = (q["kind"] == "phase_search" or self.reconnect and q["kind"] == "seam_repair")
            retry_worker = q["status"] == "failed" and retryable and not q.get("revision")
            if retry_worker and (sub / "task.json").is_file():
                task = read_json(sub / "task.json")
                if not q.get("recovered"):
                    self.retries[task["key"]] = task
            elif q["status"] != "interrupted":
                self.done.add(q["key"])
            self.load_outputs(q)
        self.roots = self.fresh_roots()
        if self.data.adaptive:
            self.state.setdefault("window_plans", {})
            self.state.setdefault("evidence", {"material_events": 0, "gate_deficits": {}, "deadline_status": {},
                                                "meaningful_records": 0, "numerical_records": 0})
            self.state["evidence"].setdefault("incremental_records", 0)
            self.state.setdefault("profile_started", 0.)
            self.state.setdefault("generation_snapshots", {})
            self.state.setdefault("research_waves", [])
            self.state.setdefault("research_witnesses", {})
            proof = read_json(self.root / "geometry-proof.json")
            contact = read_json(self.root / "initial-gate-profile.json")
            self.research_routes = {}
            for item in (*proof["witnesses"], *contact["witnesses"]):
                self.add_research_route(item)
            self.proof_routes = list(dict.fromkeys(token(tuple(q["route"])) for q in proof["witnesses"]
                                                   if token(tuple(q["route"])) in self.research_routes))
            for item in self.state["research_witnesses"].values():
                self.add_research_route(item)
        if self.reconnect:
            self.reuse_seam_witnesses()

    def reuse_seam_witnesses(self):
        research = self.state["reconnection"]
        redistribution = not research.get("redistribution_bootstrapped")
        if research.get("clock_probes_bootstrapped") and not redistribution:
            return
        jobs = sorted((j for j in self.state["jobs"] if j["kind"] == "seam_repair" and
                       0. < j.get("metrics", {}).get("seam_excess", math.inf) <= 65.),
                      key=lambda j: j["metrics"]["seam_excess"])
        for j in jobs[:20]:
            sub = self.directory(j["id"])
            task, witness = read_json(sub / "task.json"), read_json(sub / "seam-witness.json")
            work = Work(self.data, task, sub)
            if redistribution:
                work.reallocate_seam(task["seam"], witness["legs"])
            if not task["seam"].get("nominal_clocks"):
                work.measure_seam_clocks(task["seam"], witness["legs"], witness["max_excess"])
            for plan in work.plans:
                if plan["key"] not in self.historical_seams and self.available(f"seam-{plan['key']}"):
                    research["plans"].setdefault(plan["key"], plan)
        research["redistribution_bootstrapped"] = True
        research["clock_probes_bootstrapped"] = True

    def add_research_route(self, item):
        route = tuple(item["route"])
        edges = tuple(pairwise(route))
        classes = tuple(int(e == GATE or not self.data.normal[e]) for e in edges)
        if set(route) != set(range(self.data.udp.n_tomatoes)) or len(route) != self.data.udp.n_tomatoes or GATE not in edges:
            raise ValueError("Invalid gateway witness route")
        if sum(classes) > self.data.udp.n_dv_exception:
            return
        self.research_routes[token(route)] = {
            "route": route, "classes": classes, "reference_gate": item["gate"][2] if "gate" in item else 90.125,
            "anchors": [*item.get("prefix", ()), *([item["gate"]] if "gate" in item else []), *item.get("suffix", ())]}

    def directory(self, number):
        return self.root / "jobs" / f"{number:05d}"

    def stop(self, *_):
        self.stopping = True

    def log(self, text):
        msg = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {text}"
        with (self.root / "progress.log").open("a", encoding="utf-8") as f:
            print(msg, file=f)
        print(msg, flush=True)

    def save(self, status="running"):
        _, _, current = memory()
        self.state.update(status=status, pid=os.getpid(), overlay_events=len(self.overlay), archive_witnesses=len(self.archive),
                          elapsed=round(time.time() - self.state["created"], 2),
                          peak_service_mib=max(self.state["peak_service_mib"], current),
                          peak_workers=max(self.state["peak_workers"], len(self.live)))
        atomic_json(self.root / "overlay.json", sorted(self.overlay))
        atomic_json(self.root / "archive.json", self.archive)
        atomic_json(self.file, self.state)
        self.last_save = time.monotonic()

    def fresh_roots(self):
        source = self.data.layout_seed(False)
        roots = {}
        for route, legs in [(self.data.route, self.data.legs), *[(tuple(item["route"]), tuple(map(tuple, item["legs"])))
                            for item in list(self.data.old_state["pool"].values())[:12]]]:
            for order, ports, bridge in source.guided_roots(route, legs):
                key = token((order, ports, bridge))
                if key not in self.old_branches:
                    roots.setdefault(key, dict(root_key=key, order=order, ports=ports, bridge=bridge, slice=0, recovered=False))
        # Diversify the gateway families before the recovered frontier is ready.
        for index, (order, ports, bridge) in enumerate(source.entries()):
            if index >= 1800:
                break
            key = token((order, ports, bridge))
            if key not in self.old_branches:
                roots.setdefault(key, dict(root_key=key, order=order, ports=ports, bridge=bridge, slice=0, recovered=False))
        viable = {}
        for key, spec in roots.items():
            if cover_root(self.data.high, self.data.graph, Counter(spec["ports"]), spec["bridge"], len(spec["ports"]) // 2):
                viable[key] = spec
        self.state["new_roots_geometry_screened"] = len(roots) - len(viable)
        return viable

    def load_outputs(self, job):
        sub = self.directory(job["id"])
        if (sub / "frontiers.json").is_file():
            for spec in read_json(sub / "frontiers.json"):
                self.recovered[spec["root_key"]] = spec
        res = sub / "result.json"
        if res.is_file() and job.get("status") in ("done", "time_cap"):
            for spec in read_json(res)["pending"]:
                key = f"frontier-{spec['root_key']}-{spec['slice']}"
                self.pending[key] = spec
        if job["status"] == "interrupted" and (sub / "task.json").is_file():
            task = read_json(sub / "task.json")
            self.retries[task["key"]] = {k: v for k, v in task.items() if k not in ("overlay", "best", "record")}
        self.scan(sub)

    def scan(self, sub):
        for path in (*sorted((sub / "candidates").glob("*.json"), reverse=True),
                     *sorted((sub / "feedback").glob("easy_exact_global_[0-9]*.json"), reverse=True)):
            if path in self.checked:
                continue
            self.checked.add(path)
            try:
                _, q, _ = read_record("easy", path)
            except (ValueError, KeyError, TypeError):
                continue
            if q["dep"][-1] + q["tof"][-1] >= self.state["best"]:
                continue
            replay = subprocess.run([sys.executable, "-B", "main.py", "--instance", "easy", "--mode", "validate",
                                     "--require-strict", "--solution", str(path)], cwd=ROOT,
                                    capture_output=True, text=True, timeout=25.)
            report = json.loads(replay.stdout) if replay.stdout.lstrip().startswith("{") else {}
            if replay.returncode or not report.get("strict_valid") or report.get("fitness", [])[1:] != [0.] * 4:
                atomic_json(self.root / "rejected" / f"{token(str(path))}.json", {"path": str(path),
                            "report": report, "stderr": replay.stderr})
                continue
            value = report["fitness"][0]
            improvement = self.state["best"] - value
            # Preserve the exactly replayed bytes in the canonical record.
            output = self.root / "records" / f"{value:.14f}_{report['sha256'][:16]}.json"
            output.parent.mkdir(exist_ok=True)
            if not output.exists():
                temp = output.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    stream.write(path.read_bytes())
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, output)
            self.state.update(best=value, best_record=str(output))
            self.state["records"].append({"path": str(output), "report": report, "worker": str(path)})
            if self.data.adaptive:
                field = ("meaningful_records" if improvement >= .01 else
                         "numerical_records" if improvement <= 1e-7 else "incremental_records")
                self.state["evidence"][field] += 1
            self.save()
            self.log(f"STRICT RECORD {value:.14f} {output}")

    def trim_archive(self):
        ordered = sorted(self.archive.values(), key=lambda x: (x["finish"], x["key"]))
        clocks, classes = Counter(), Counter()
        keep = {}
        for x in ordered:
            family = (x["crossings"], tuple(map(tuple, x["gateways"])), tuple(map(tuple, x["optional"])))
            if clocks[x["signature"]] >= 3 or classes[family] >= 16:
                continue
            clocks[x["signature"]] += 1
            classes[family] += 1
            keep[x["key"]] = x
            if len(keep) >= 100:
                break
        self.archive = keep

    def consume(self, job, result, recovered=False):
        totals = Counter(self.state["totals"])
        if not job.get("collected"):
            totals.update({k: v for k, v in result["metrics"].items() if isinstance(v, int)})
        self.state["totals"] = dict(totals)
        material = 0
        for row in result["events"]:
            leg = tuple(row)
            if leg not in self.overlay and not self.data.contains_archived_clock(leg):
                if self.data.adaptive:
                    a, b, d, f, dv = leg
                    kind = int(dv > 100.)
                    end = release(d, f)
                    old = self.data.bank.get(a, b, kind, d)
                    reverse = self.data.bank.latest(a, b, kind, end)
                    if old is None or old[0] - end >= .005 or reverse is None or d - reverse[0] >= .005:
                        material += 1
                self.overlay.add(leg)
                self.data.bank.add(leg)
        self.data.timing.chain.cache_clear()
        for q in result["archive"]:
            if q["key"] not in self.archive or self.archive[q["key"]]["finish"] > q["finish"]:
                self.archive[q["key"]] = q
        self.trim_archive()
        for q in result["near"]:
            near_key = token((q["route"], q["edge"], q["policy"], round(q["ready"], 2), round(q["due"], 2)))
            self.state["near"][near_key] = q
        if len(self.state["near"]) > 220:
            self.state["near"] = dict(sorted(self.state["near"].items(), key=lambda p: -p[1]["gap"])[:220])
        job["collected"] = True
        if not recovered or result["status"] in ("done", "time_cap"):
            job["status"] = result["status"]
        job["metrics"] = result["metrics"]
        job["events"] = len(result["events"])
        job["completed_at"] = time.time()
        if self.data.adaptive:
            self.record_evidence(job, result, material)

    def record_evidence(self, job, result, material):
        evidence = self.state["evidence"]
        evidence["material_events"] += material
        job["material_events"] = material
        metrics = result["metrics"]
        if job["kind"] == "gate_profile" and metrics.get("gate_deficit_days") is not None:
            day = str(job["day"])
            value = metrics["gate_deficit_days"]
            previous = evidence["gate_deficits"].get(day)
            if previous is None or value < previous:
                evidence["gate_deficits"][day] = value
            profile = self.directory(job["id"]) / "gate-profile.json"
            if self.state.get("research_waves") and profile.is_file():
                pool = self.state.setdefault("research_witnesses", {})
                for item in read_json(profile)["witnesses"][:4]:
                    key = token(tuple(item["route"]))
                    gap = item["prefix_gap"] + item["suffix_gap"]
                    if key not in pool and len(pool) < 16 or key in pool and gap < pool[key]["deficit"]:
                        pool[key] = dict(item, deficit=gap)
                        if hasattr(self, "research_routes"):
                            self.add_research_route(item)
        if job["kind"] == "feedback" and "sampled_deadline_status" in metrics:
            evidence["deadline_status"][str(job["day"])] = metrics["sampled_deadline_status"]
        if job["kind"] in ("free_mine", "rewire_mine", "clock_mine", "seam_repair"):
            pool = self.state["reconnection"]["plans"]
            for plan in result.get("plans", ()):
                key = plan["key"]
                if key not in self.historical_seams and self.available(f"seam-{key}") and (
                        key not in pool or plan["score"] < pool[key]["score"]):
                    pool[key] = plan
            return
        plans = self.state["window_plans"]
        for plan in result.get("plans", ()):
            plans[plan["key"]] = plan
        # Failed windows are not recreated at the same clocks. Keep a diverse
        # bounded queue of distinct forward/backward interfaces.
        if len(plans) > 260:
            classes = Counter()
            viable = {}
            for key, plan in sorted(plans.items(), key=lambda p: (p[1]["score"], p[0])):
                if f"window-{key}" in self.done:
                    continue
                family = (plan["mode"], tuple(map(tuple, plan["edges"])))
                if classes[family] >= 6:
                    continue
                classes[family] += 1
                viable[key] = plan
                if len(viable) >= 200:
                    break
            self.state["window_plans"] = viable

    def active_key(self, key):
        return any(row["key"] == key for _, row in self.live.values())

    def available(self, key):
        return key not in self.done and not self.active_key(key)

    def next_task(self):
        for key, task in list(self.retries.items()):
            self.retries.pop(key)
            if self.available(key) and (not self.reconnect or task["kind"] in ("free_mine", "rewire_mine", "clock_mine", "seam_repair") or
                                        task["kind"] == "feedback" and task["key"].startswith("reconnect-")):
                return task
        if self.reconnect:
            return self.reconnect_task()
        if self.data.adaptive:
            return self.adaptive_task()
        if self.available("inventory") and not self.recovered:
            return {"kind": "inventory", "key": "inventory", "seconds": 100.}
        round = self.state["round"]
        self.state["round"] += 1
        last_feedback = self.state.get("feedback_started", 0.)
        if (len(self.overlay) - self.state["feedback_overlay"] >= 24 or self.state["feedback_overlay"] < 0) and time.time() - last_feedback > 45. and not any(
                row["kind"] == "feedback" for _, row in self.live.values()):
            key = f"feedback-{len(self.overlay)}"
            if self.available(key):
                return {"kind": "feedback", "key": key, "seconds": 105.}
        arm = ("frontier", "joint_clock", "frontier", "bridge", "joint_clock", "frontier")[round % 6]
        if round % 6 == 5:
            recent = [j for j in self.state["jobs"][-28:] if j.get("collected")]
            if any(j.get("metrics", {}).get("matched_order_finish_ms", 0) >= 30_000_000 for j in recent):
                arm = "joint_clock"
            elif any(j["kind"] == "bridge" and j.get("metrics", {}).get("complete", 0) for j in recent):
                arm = "bridge"
        best_route = tuple(sorted(self.archive.values(), key=lambda x: x["finish"])[0]["route"])
        for kind in dict.fromkeys((arm, "frontier", "joint_clock", "bridge")):
            if kind == "frontier":
                recovered = list(self.recovered.values())
                started = list(self.pending.values())
                fresh = list(self.roots.values())
                priority = (recovered, fresh, started) if round % 4 < 2 else (started, recovered, fresh)
                for group in priority:
                    if not group:
                        continue
                    # Cycle shell family, permutation and root rank without
                    # starving exact continuations by repeated new roots.
                    target = 6 if round % 4 == 0 else 4
                    prioritize_gate = round % 6 == 0
                    ranks = sorted(group, key=lambda s: (len(s["ports"]) != target,
                        prioritize_gate and (s["bridge"] is not None or 24 in s["ports"] or 6 in s["ports"]),
                        s["slice"], s["order"], s["root_key"]))
                    for spec in ranks:
                        key = f"frontier-{spec['root_key']}-{spec['slice']}"
                        if self.available(key):
                            return {"kind": kind, "key": key, "spec": spec, "route": best_route, "seconds": 24.}
            if kind == "bridge":
                for suffix, q in sorted(self.state["near"].items(), key=lambda a: (
                        not bool(a[1]["policy"]), -a[1]["gap"], a[0])):
                    key = f"bridge-{suffix}"
                    if self.available(key):
                        return {"kind": kind, "key": key, "hint": q, "seconds": 14.}
            if kind == "joint_clock":
                archive = sorted(self.archive.values(), key=lambda x: (x["finish"], x["key"]))
                if not archive:
                    continue
                offset = round % min(18, len(archive))
                rotated = (*archive[offset:], *archive[:offset])
                fixed = (9, 10, 12, 15, 24, 34, 36, 40, 46)
                for variant in range(7):
                    for q in rotated:
                        for center in (*fixed[variant % len(fixed):], *fixed[:variant % len(fixed)]):
                            key = f"joint-{q['key']}-{center}-{variant}"
                            if self.available(key):
                                return {"kind": kind, "key": key, "witness": q, "center": center,
                                        "variant": variant, "seconds": 33.}
        return None

    def reconnection_deadline(self, number, results):
        best = self.state["best"]
        # Search close to the incumbent until repairs can actually connect
        # the two exact labels. Reserve periodic probes for tighter clocks.
        if number % 5 == 0:
            advances = [j["metrics"].get("seam_sampled_finish", math.inf) for j in results]
            if min(advances, default=math.inf) < best + .08:
                return round(best - .4, 5)
            return round(best - .12, 5)
        ladder = (108., 107., 105., 103., 101.)
        return max(best - .008, next((x for x in ladder if x < best - .001), best - .08))

    def reconnection_discovery(self, number, day, results, pool):
        archive = sorted(self.archive.values(), key=lambda x: (x["finish"], x["key"]))
        latest, _, impulses, _ = strict(self.data.udp, self.state["best_record"])
        incumbent = tuple(latest["path"])
        fastest = {"route": incumbent, "optional": [leg[:2] for leg in witness_rows(latest, impulses)
                                                    if leg[-1] > self.data.bank.normal]}
        sources = [fastest]
        used = {incumbent}
        for plan in sorted(pool.values(), key=lambda p: (p["score"], p["key"])):
            route = tuple(plan["route"])
            if plan["source"] == "expanded measured near seam" and route not in used:
                sources.append({"route": route, "optional": [e for e, k in zip(pairwise(route), plan["classes"]) if k]})
                used.add(route)
                if len(sources) >= 5:
                    break
        for item in archive:
            route = tuple(item["route"])
            if route not in used:
                sources.append(item)
                used.add(route)
        de = self.state["evidence"]["material_events"] - self.state["reconnection"]["evidence_before"]
        free = [j for j in results if j["kind"] == "seam_repair" and
                j["metrics"].get("seam_excess", 1e5) <= 45.]
        pending = []
        moves = ("reverse", "insert") if number % 2 else ("insert", "reverse")
        for index, item in enumerate(sources):
            route = tuple(item["route"])
            for move in moves:
                key = f"rewire-{token((route,move,round(day,4)))}"
                if self.available(key):
                    pending.append(dict(kind="rewire_mine", key=key, day=day, route=route,
                                        move=move, exceptions=item["optional"], seconds=28., generation=number))
            if len(pending) >= 4:
                break
        paths = [tuple(q["route"]) for q in sources]
        profile = []
        for offset in range(0, len(paths), 12):
            subset = paths[:5] + paths[offset:offset + 12]
            subset = list(dict.fromkeys(subset))
            for margin, states in ((12., 500000), (6., 850000), (18., 1150000), (9., 1400000)):
                key = f"free-{token((subset,round(day,5),margin,states,de // 24 if free else 0))}"
                if self.available(key):
                    profile.append(dict(kind="free_mine", key=key, day=day, paths=subset, margin=margin,
                                        states=states, seconds=95., generation=number))
            if profile:
                break
        if number == 1:
            return profile[:1] + pending[:2]
        if number % 4 == 0:
            controls = [witness_rows(latest, impulses)] + [q["legs"] for q in archive[:9]]
            for legs in controls:
                key = f"clock-mine-{token((legs, round(day, 5)))}"
                if self.available(key):
                    return [dict(kind="clock_mine", key=key, day=day, legs=legs, seconds=12., generation=number)] + pending[:1]
        return profile[:1] + pending[:1] if number % 3 == 0 or not pending else pending[:1]

    def reconnect_task(self):
        research = self.state["reconnection"]
        batches = research["batches"]
        active = batches[-1] if batches else None
        self.cooling_until = None
        if active:
            for task in active["tasks"]:
                if self.available(task["key"]):
                    return task
            if any(task["key"] not in self.done for task in active["tasks"]):
                return None
        known = {j["key"]: j for j in self.state["jobs"] if j["status"] in ("done", "time_cap")}
        for batch in batches:
            rows = [known[t["key"]] for t in batch["tasks"] if t["key"] in known]
            if batch.get("outcome", {}).get("completed") == len(rows):
                continue
            fit = [j for j in rows if j["kind"] == "seam_repair"]
            batch["outcome"] = {
                "completed": len(rows), "seams_tested": len(fit),
                "lambert": sum(j["metrics"].get("seam_lambert", 0) + j["metrics"].get("phase_lambert", 0) for j in fit),
                "material_events": sum(j.get("material_events", 0) for j in rows),
                "near_excess": min((j["metrics"]["seam_excess"] for j in fit if "seam_excess" in j["metrics"]), default=None),
                "physical_seams": sum(j["metrics"].get("physical_seam", 0) for j in fit),
                "sampled_finish": min((j["metrics"]["seam_sampled_finish"] for j in fit
                                       if "seam_sampled_finish" in j["metrics"]), default=None)}
            self.log(f"RECONNECTION GENERATION {batch['number']} COMPLETE {batch['outcome']}")
        number = len(batches) + 1
        results = [j for j in known.values() if j["kind"] in ("free_mine", "rewire_mine", "clock_mine", "seam_repair")]
        day = self.reconnection_deadline(number, results)
        pool = research["plans"]
        for key in list(pool):
            if f"seam-{key}" in self.done or key in self.historical_seams:
                pool.pop(key)
        family_counts = Counter(tuple(map(tuple, j.get("edges", ()))) for j in results if j["kind"] == "seam_repair")
        candidates = sorted(pool.values(), key=lambda p: (
            p["score"] + .38 * max(0, len(p["edges"]) - 5) +
            .12 * family_counts[tuple(map(tuple, p["edges"]))], p["key"]))
        if len(candidates) > 240:
            kept = []
            classes = Counter()
            for p in candidates:
                source = p["source"]
                if classes[source] < 45:
                    kept.append(p)
                    classes[source] += 1
            pool.clear()
            pool.update((p["key"], p) for p in kept)
            candidates = kept
        # Reserve distinct physical interfaces and reject stale deadlines
        # after a substantial validated advance.
        choices, used = [], set()
        credible = Counter(j.get("source") for j in results[-50:] if j["kind"] == "seam_repair" and
                           j["metrics"].get("seam_excess", math.inf) <= 45.)
        arms = [
            (2, [p for p in candidates if p["source"] == "measured boundary clock probe"]),
            (2, [p for p in candidates if p["source"] == "compressed measured waits"]),
            (1 + min(2, credible["measured exception redistribution"]),
             [p for p in candidates if p["source"] in ("expanded measured near seam", "compressed measured waits",
                                                       "measured interior bottleneck", "measured exception redistribution")]),
            (3 + min(2, credible["directed core reconnection"]),
             [p for p in candidates if p["source"] == "directed core reconnection"]),
            (3, [p for p in candidates if len(p["edges"]) <= 6]),
            (2, [p for p in candidates if len(p["edges"]) > 6]),
            (10, candidates),
        ]
        for slots, selected in arms:
            for p in selected:
                if not slots or len(choices) >= 10:
                    break
                edge_family = tuple(p["edges"][0]), tuple(p["edges"][-1])
                if edge_family in used or p["day"] > self.state["best"]:
                    continue
                choices.append(dict(kind="seam_repair", key=f"seam-{p['key']}", seam=p, seconds=19.,
                                    day=p["day"], generation=number))
                used.add(edge_family)
                slots -= 1
        tasks = choices
        if len(choices) < 5 or number % 3 == 0 or number % 4 == 0 or (active and active["outcome"]["near_excess"] is None):
            tasks += self.reconnection_discovery(number, day, results, pool)
        revision = self.state["evidence"]["material_events"] - research["evidence_before"]
        if revision - research["feedback_revision"] >= 6:
            key = f"reconnect-feedback-{revision}"
            tasks.append(dict(kind="feedback", key=key, day=self.state["best"] - .000001, generation=number, seconds=85.))
            research["feedback_revision"] = revision
        if not tasks:
            return None
        batches.append({"number": number, "tasks": tasks})
        self.save()
        self.log(f"RECONNECTION GENERATION {number} PLANNED {dict(Counter(t['kind'] for t in tasks))} "
                 f"deadline={day:.6f} phase_arm_retired=True")
        return tasks[0]

    def research_deadline(self):
        best = self.state["best"]
        evidence = self.state["evidence"]
        deficits = [(float(day), gap) for day, gap in evidence["gate_deficits"].items() if float(day) < best]
        meaningful = [gap for day, gap in deficits if best - day <= 1.2]
        recent = next((w["outcome"] for w in reversed(self.state["research_waves"]) if "outcome" in w), {})
        advance = recent.get("best_gate_advance", 0.)
        # A large measured shortfall warrants an intermediate, still
        # sub-incumbent deadline. Tighten as clocks close or records improve.
        if meaningful and min(meaningful) > 1. and advance < .25:
            return round(best - .20, 3)
        remaining = [d for d in (108., 107., 105., 103., 101.) if d < best - .015]
        return max(best - 1.0, remaining[0]) if remaining else round(best - .15, 3)

    def plan_research(self):
        waves = self.state["research_waves"]
        if any(task["key"] not in self.done for wave in waves for task in wave["tasks"]):
            return None
        jobs = [j for j in self.state["jobs"] if j["kind"] == "phase_search" and j.get("collected")
                and j["status"] in ("done", "time_cap")]
        by_key = {job["key"]: job for job in jobs}
        for previous in waves:
            completed = [by_key[t["key"]] for t in previous["tasks"] if t["key"] in by_key]
            if previous.get("outcome", {}).get("verified_revision") == 1 and previous["outcome"]["completed"] == len(completed):
                continue
            stats = [job["metrics"] for job in completed]
            previous["outcome"] = {
                "verified_revision": 1,
                "completed": len(completed),
                "lambert": sum(q.get("phase_lambert", 0) + q.get("joint_lambert", 0) for q in stats),
                "branches": sum(q.get("phase_branch_trials", 0) + q.get("joint_branch_trials", 0) for q in stats),
                "material_events": sum(job.get("material_events", 0) for job in completed),
                "best_gate_advance": max((q["gate_deficit_before"] - q["gate_deficit_after"] for q in stats
                                          if "gate_deficit_before" in q and "gate_deficit_after" in q), default=0.),
                "best_finish": min((q["research_finish"] for q in stats if "research_finish" in q), default=None)}
            self.log(f"RESEARCH GENERATION {previous['number']} COMPLETE {previous['outcome']}")
        day = self.research_deadline()
        counts, gains, contacts_by_family = Counter(), defaultdict(float), {}
        seen = set()
        for wave in waves:
            for task in wave["tasks"]:
                family = task["pattern"], task["side"]
                counts[family] += 1
                job = by_key.get(task["key"], {})
                q = job.get("metrics", {})
                seen.update(q[key] for key in ("joint_signature", "phase_signature") if key in q)
                clock_gain = max(0., q.get("prefix_advance", 0.), q.get("suffix_advance", 0.),
                                 q.get("gate_deficit_before", 0.) - q.get("gate_deficit_after", 0.))
                gains[family] = .6 * gains[family] + clock_gain + .04 * job.get("material_events", 0)
                if "phase_best_point" in q and q.get("phase_min_excess", math.inf) <= 35.:
                    contacts_by_family[family] = {"edge": q["phase_edge"], "point": q["phase_best_point"]}
        number = len(waves) + 1
        proven = [(key, side) for key in self.proof_routes for side in ("upstream", "downstream")]
        initial = [family for family in proven if not counts[family]][:16]
        contacts = [key for key in self.research_routes if key not in self.proof_routes]
        families = [(key, side) for key in self.research_routes for side in ("upstream", "downstream", "gate")]
        # Cover both sides of every certified pattern before concentrating on
        # routes and clocks that actually advanced a frontier. Keep a quota
        # for untried options so failed strategies do not block other searches.
        if initial:
            chosen = initial + [(key, ("gate", "upstream", "downstream")[(number - 1) % 3]) for key in contacts]
        else:
            available = [f for f in families if counts[f] < len(PHASE_OFFSETS)]
            explore = sorted(available, key=lambda f: (counts[f], f))[:8]
            exploit = sorted((f for f in available if f not in explore),
                             key=lambda f: (-gains[f] / (1. + .15 * counts[f]), counts[f], f))[:8]
            chosen = explore + exploit
        if not chosen:
            return None
        tasks = []
        for key, side in chosen:
            phase = counts[key, side]
            tasks.append(dict(kind="phase_search", key=f"research-{token((key, side, phase, day))}",
                              day=day, pattern=key, side=side, phase=phase, generation=number,
                              prior_contact=contacts_by_family.get((key, side)),
                              seconds=12. if phase == 0 else 17.))
        wave = {"number": number, "day": day, "tasks": tasks, "material_at_start": self.state["evidence"]["material_events"]}
        waves.append(wave)
        self.save()
        self.log(f"RESEARCH GENERATION {number} PLANNED tasks={len(tasks)} deadline={day} "
                 f"profiles={len({t['pattern'] for t in tasks})} from_previous={number - 1} "
                 f"previous_windows={len(seen)}")
        return wave

    def adaptive_task(self):
        waves = self.state["research_waves"]
        if not waves:
            task = self.sampled_task()
            if task is not None:
                return task
        else:
            self.cooling_until = None
        for wave in waves:
            for task in wave["tasks"]:
                if self.available(task["key"]):
                    return task
        next_wave = self.plan_research()
        if next_wave:
            return next_wave["tasks"][0]
        # Refresh measured gate labels and exact DP after new, non-dominated
        # transfer events. Launch at most one maintenance worker at a time.
        if not any(j["kind"] != "phase_search" for _, j in self.live.values()):
            return self.sampled_task()
        return None

    def sampled_task(self):
        self.state["round"] += 1
        turn = self.state["round"]
        evidence = self.state["evidence"]
        generation = evidence["material_events"]
        starts = self.state["generation_snapshots"]
        self.cooling_until = None
        profile_live = any(j["kind"] == "gate_profile" for _, j in self.live.values())
        feedback_live = any(j["kind"] == "feedback" for _, j in self.live.values())
        now = time.time()
        if self.available("gate-proof-windows-108"):
            return dict(kind="plan_gate_evidence", key="gate-proof-windows-108", day=108., seconds=16.)
        tested_days = (108., 107., 105., 103., 101.)
        if not feedback_live:
            for day in tested_days:
                key = f"deadline-control-{day:g}"
                if self.available(key):
                    return dict(kind="feedback", key=key, day=day, seconds=82.)
            # More events alone are insufficient. A materially changed
            # frontier and work on this deadline warrant a repeat.
            active_day = (self.research_deadline() if self.state["research_waves"] else
                          next((day for day in tested_days if day < self.state["best"] - 1e-8), 101.))
            previous = starts.get("feedback_revision", 0)
            if generation - previous >= 18:
                due = self.state.get("feedback_started", 0.) + 130.
                if now >= due:
                    starts["feedback_revision"] = generation
                    return dict(kind="feedback", key=f"deadline-feedback-{active_day:g}-{generation}", day=active_day, seconds=85.)
                self.cooling_until = min(self.cooling_until or due, due)
        if not profile_live:
            day = self.research_deadline() if self.state["research_waves"] else (108. if self.state["best"] > 108. else 107.)
            if self.available("gate-incumbent-control"):
                return dict(kind="gate_profile", key="gate-incumbent-control", day=self.state["best"], seconds=88.)
            previous = starts.get("gate_revision", 0)
            if generation - previous >= 12:
                if min(evidence["gate_deficits"].values(), default=0.) < 4.:
                    due = self.state["profile_started"] + 80.
                    if now >= due:
                        starts["gate_revision"] = generation
                        return dict(kind="gate_profile", key=f"gate-{day:g}-{generation}", day=day, seconds=86.)
                    self.cooling_until = min(self.cooling_until or due, due)
        best_next = next((day for day in tested_days if day < self.state["best"] - 1e-8), 101.)
        archive = sorted(self.archive.values(), key=lambda q: (q["finish"], q["key"]))
        families = Counter()
        shortlist = []
        for q in archive:
            group = (tuple(map(tuple, q["gateways"])), tuple(map(tuple, q["optional"])))
            if families[group] >= 2:
                continue
            families[group] += 1
            shortlist.append(q)
            if len(shortlist) >= 14:
                break
        following = tested_days[min(tested_days.index(best_next) + 1, len(tested_days) - 1)]
        for day in dict.fromkeys((best_next, following)):
            gen = generation // 18
            key = f"trace-{day:g}-r{evidence['meaningful_records']}-{gen}"
            if self.available(key):
                due = starts.get(f"trace-{day:g}", 0.) + 80.
                if now >= due:
                    starts[f"trace-{day:g}"] = now
                    return dict(kind="plan_deadline", key=key, day=day, witnesses=shortlist, seconds=20.)
                self.cooling_until = min(self.cooling_until or due, due)
        geometry_key = f"geometry-witness-{best_next:g}-{generation // 30}"
        if self.available(geometry_key):
            due = starts.get("geometry_contact", 0.) + 95.
            if now >= due:
                starts["geometry_contact"] = now
                return dict(kind="plan_geometry", key=geometry_key, day=best_next, seconds=15.)
            self.cooling_until = min(self.cooling_until or due, due)
        plans = self.state["window_plans"]
        mode_first = ("gate_upstream", "deadline", "gate_downstream", "deadline", "geometry_forward", "geometry_reverse")[turn % 6]
        for key, plan in sorted(plans.items(), key=lambda p: (
                p[1]["mode"] != mode_first, abs(p[1]["day"] - best_next), p[1]["score"], p[0])):
            taskkey = f"window-{key}"
            if self.available(taskkey):
                return dict(kind="targeted", key=taskkey, plan=plan, day=plan["day"], seconds=32.)
        # Try naturally distinct residual topology states only after the
        # measured gate and deadline windows have a chance to close.
        attempted = sum(j["kind"] == "frontier" for j in self.state["jobs"])
        if attempted < 90 + 4 * len(self.state["research_waves"]):
            roots = sorted({**self.roots, **self.recovered, **self.pending}.values(), key=lambda q: (q["bridge"] is not None,
                                            len(q["ports"]) != (4 if turn % 3 else 6), q["root_key"]))
            for spec in roots:
                key = f"frontier-{spec['root_key']}-{spec['slice']}"
                initial_key = f"adaptive-topology-{spec['root_key']}"
                if self.available(key) and (spec["slice"] or self.available(initial_key)):
                    return dict(kind="frontier", key=key, spec=spec, route=shortlist[0]["route"], seconds=17.)
        return None

    def launch(self, task, budget):
        index = len(self.state["jobs"])
        sub = self.directory(index)
        task = {**task, "seconds": min(task["seconds"], budget), "best": self.state["best"],
                "record": self.state["best_record"]}
        if task["kind"] == "phase_search":
            seen = {q[f"{kind}_signature"] for j in self.state["jobs"] if j["kind"] == "phase_search"
                    for q in (j.get("metrics", {}),) for kind in ("joint", "phase")
                    if q.get(f"{kind}_lambert", 0) and f"{kind}_signature" in q}
            task.update(self.research_routes[task["pattern"]], seen=sorted(seen))
        job = {"id": index, "kind": task["kind"], "key": task["key"], "status": "running",
               "started": time.time()}
        if "day" in task:
            job["day"] = task["day"]
        for field in ("generation", "pattern", "side", "phase"):
            if field in task:
                job[field] = task[field]
        if task["kind"] in ("free_mine", "rewire_mine", "clock_mine"):
            task["seen"] = sorted(key[5:] for key in self.done if key.startswith("seam-"))
        if task["kind"] == "seam_repair":
            job["edges"] = task["seam"]["edges"]
            job["source"] = task["seam"]["source"]
        if task["kind"] == "phase_search":
            job["revision"] = 1
        if task["kind"] == "seam_repair":
            job["revision"] = 1
        self.state["jobs"].append(job)
        self.save()
        sub.mkdir(parents=True, exist_ok=False)
        atomic_json(sub / "task.json", task)
        if task["kind"] == "feedback":
            task["overlay"] = sorted(self.overlay)
            self.state["feedback_overlay"] = len(self.overlay)
            self.state["feedback_started"] = time.time()
        if task["kind"] == "gate_profile":
            self.state["profile_started"] = time.time()
        process = self.ctx.Process(target=child, args=(self.data, task, sub, os.getpid()), name=task["kind"])
        process.start()
        job["pid"] = process.pid
        self.live[index] = process, job
        self.state["peak_workers"] = max(self.state["peak_workers"], len(self.live))
        if index < 8 or task["kind"] == "feedback":
            self.log(f"JOB {index:05d} {task['kind']} pid={process.pid} {task['key']}")

    def harvest(self, stopping=False):
        for index, (process, job) in list(self.live.items()):
            sub = self.directory(index)
            self.scan(sub)
            if process.is_alive():
                continue
            process.join()
            self.live.pop(index)
            job.update(exit=process.exitcode, status="interrupted" if stopping else "failed")
            result = sub / "result.json"
            if result.is_file():
                self.consume(job, read_json(result))
            if stopping and job["status"] not in ("done", "time_cap"):
                job["status"] = "interrupted"
            if job["status"] != "interrupted":
                self.done.add(job["key"])
            self.load_outputs(job)
            if index < 8 or job["status"] == "failed" or job["kind"] in ("feedback", "inventory", "gate_profile"):
                self.log(f"DONE {index:05d} {job['kind']} {job['status']} exit={job['exit']} {job.get('metrics', {})}")

    def shutdown(self):
        for process, _ in self.live.values():
            if process.is_alive():
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    process.terminate()
        until = time.monotonic() + 5.
        for process, _ in self.live.values():
            process.join(max(0., until - time.monotonic()))
            if process.is_alive():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    process.kill()
                process.join()
        self.harvest(stopping=True)

    def run(self):
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.save()
        available, swap, current = memory()
        self.log(f"{'RESUME' if self.args.resume else 'START'} pid={os.getpid()} workers={self.args.workers} "
                 f"bank_anchor_rows={len(self.data.archive_events)} best={self.state['best']:.14f} ram_available_mib={available}")
        status = "finished"
        duration = getattr(self.args, "probe_seconds", None)
        probe_end = time.monotonic() + duration if duration else math.inf
        try:
            while not self.stopping and time.time() < self.state["expires"] and time.monotonic() < probe_end:
                self.harvest()
                remaining = self.state["expires"] - time.time()
                free, now_swap, current = memory()
                self.state["peak_service_mib"] = max(self.state["peak_service_mib"], current)
                pause = free < 2300 or current > 3900 or now_swap < swap - 16
                swap = now_swap
                no_task = False
                for _ in range(self.args.workers - len(self.live)):
                    if pause or remaining < 5. or self.stopping:
                        break
                    task = self.next_task()
                    if task is None:
                        no_task = True
                        break
                    self.launch(task, max(1., remaining - 1.))
                if no_task and not self.live and not getattr(self, "cooling_until", None):
                    self.state["finish_reason"] = ("no untried reconnection or measured follow-up"
                                                   if self.reconnect else "adaptive phase-window portfolio exhausted"
                                                   if self.data.adaptive else "work queues exhausted")
                    break
                if time.monotonic() - self.last_save > 10.:
                    self.save()
                if time.monotonic() - self.last_log >= 60.:
                    self.log(f"PROGRESS active={len(self.live)} jobs={len(self.state['jobs'])} events={len(self.overlay)} "
                             f"archive={len(self.archive)} free_mib={free} service_mib={current} paused={pause} "
                             f"remaining={int(remaining)} best={self.state['best']:.14f}")
                    if self.data.adaptive:
                        self.log(f"EVIDENCE {self.state['evidence']}")
                    self.last_log = time.monotonic()
                time.sleep(.65)
            if self.stopping:
                status = "stopped"
            elif time.time() >= self.state["expires"]:
                self.state["finish_reason"] = "original wall deadline reached"
            elif time.monotonic() >= probe_end:
                status = "stopped"
                self.log("RECONNECTION PILOT checkpointing at the diagnostic time limit")
        except BaseException:
            status = "failed"
            raise
        finally:
            self.shutdown()
            self.save(status)
            if self.data.adaptive and status == "finished":
                atomic_json(self.root / "completion.json", {"status": status, "best": self.state["best"],
                    "record": self.state["best_record"], "reason": self.state.get("finish_reason", "wall deadline"),
                    "evidence": self.state["evidence"], "totals": self.state["totals"],
                    "arms": dict(Counter(q["kind"] for q in self.state["jobs"]))})
            self.log(f"{status.upper()} best={self.state['best']:.14f} record={self.state['best_record']}")


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("seed", "prior", "diagnostic", "bank", "run-dir"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=5400.)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--adaptive-from", type=Path)
    parser.add_argument("--reconnect", action="store_true")
    parser.add_argument("--probe-seconds", type=float)
    args = parser.parse_args()
    for attr in ("seed", "prior", "diagnostic", "bank", "run_dir"):
        setattr(args, attr, getattr(args, attr).expanduser().resolve())
    if args.adaptive_from:
        args.adaptive_from = args.adaptive_from.expanduser().resolve()
    ceiling = 14400. if args.adaptive_from else 5400.
    if args.run_dir.is_relative_to(ROOT) or not 18. <= args.seconds <= ceiling:
        parser.error("Use native Linux research storage and the bounded time budget for this mode")
    if (args.reconnect and not (args.adaptive_from and args.resume) or
            args.probe_seconds is not None and (not args.reconnect or args.probe_seconds < 20.)):
        parser.error("Reconnection and its diagnostic probe require an existing adaptive campaign")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This campaign already has an active supervisor")
        checkpoint = args.run_dir / "state.json"
        if checkpoint.exists() != args.resume:
            parser.error("Use --resume for an existing checkpoint")
        saved = read_json(checkpoint) if args.resume else None
        reason = saved.get("finish_reason") if saved else None
        reopen = saved and saved["status"] == "finished" and args.adaptive_from and (
            reason == "work queues exhausted" or
            args.reconnect and reason == "adaptive phase-window portfolio exhausted")
        if saved and (time.time() >= saved["expires"] or (saved["status"] == "finished" and not reopen)):
            parser.error("The campaign already finished")
        campaign = Campaign(args)
        if reopen:
            suffix = "before-reconnection" if args.reconnect else "before-adaptation"
            for name in ("state", "completion"):
                original = args.run_dir / f"{name}.json"
                snapshot = args.run_dir / f"{name}-{suffix}.json"
                if original.is_file() and not snapshot.exists():
                    atomic_json(snapshot, read_json(original))
            campaign.state.pop("finish_reason", None)
            campaign.log(f"REOPEN original_deadline={saved['expires']:.6f} previous_exit={saved['finish_reason']}")
        campaign.run()


if __name__ == "__main__":
    main()
