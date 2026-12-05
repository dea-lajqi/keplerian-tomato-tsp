"""Reconstruct two separated regions with a shared subset and exception budget."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import fcntl
from hashlib import sha256
from itertools import pairwise
import json
import math
from pathlib import Path
import signal
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import pykep as pk

from global_dp_easy import Grid
from global_event_easy import geometry
from main_submission import SPECS, audit, candidate_schedule, decode, load_evaluator, read_record
from medium_autonomous.storage import atomic_json, read_json
from medium_coupled.run import Paused, solve
from medium_frontier.timed_corridor import MU, phase_rank
from pareto_easy import BudgetExpired, arrival


def ready_at(row):
    clock = arrival(row)
    if Decimal(str(clock)) < Decimal(str(row[2])) + Decimal(str(row[3])):
        clock = math.nextafter(clock, math.inf)
    return clock


def latest_suffix(order, bank, cap, deadline):
    """Latest feasible release for each remaining exception allowance."""
    latest = [deadline] * (cap + 1)
    for edge in reversed(list(pairwise(order))):
        previous = [-math.inf] * (cap + 1)
        for row, clock, extra in bank.get(edge, ()):
            for allowance in range(extra, cap + 1):
                if clock <= latest[allowance - extra]:
                    previous[allowance] = max(previous[allowance], row[2])
        latest = previous
    return latest


def reconstruct(order, release, positions, anchors, bank, nominal, cap, deadline, donor, stop):
    """Subset DP over pooled positions, carrying labels across every fixed leg."""
    members = {order[i]: 1 << k for k, i in enumerate(sorted(positions))}
    last_anchor = max(anchors)
    latest = latest_suffix(order[last_anchor:], bank, cap, deadline)
    labels = {(0, order[0], 0, False): (release, ())}
    exits, requests = {}, {}
    exhausted = None
    for i, expected in enumerate(order[1:], 1):
        updated = {}
        for (mask, source, spent, changed), (ready, chain) in labels.items():
            if monotonic() >= stop:
                return [], exits, requests, "DP time limit"
            choices = members if i in positions else (expected,)
            for dest in choices:
                bit = members.get(dest, 0)
                if mask & bit:
                    continue
                edge = source, dest
                next_changed = changed or dest != expected
                if (next_changed or source != order[i-1]) and i <= last_anchor:
                    key = (*edge, i // 4)
                    requests[key] = min(requests.get(key, (math.inf, 0)), (ready, -i))
                elif dest == expected and ready < nominal.get(edge, -math.inf) - .2:
                    key = (*edge, -1)
                    requests[key] = min(requests.get(key, (math.inf, 0)), (ready, -i))
                for row, clock, extra in bank.get(edge, ()):
                    used = spent + extra
                    if row[2] < ready or used > cap or (extra and edge == donor):
                        continue
                    if i in anchors and (next_changed or donor or not members):
                        exits[i] = min(exits.get(i, math.inf), arrival(row))
                    if i == last_anchor and clock > latest[cap - used]:
                        continue
                    key = mask | bit, dest, used, next_changed
                    if key not in updated or clock < updated[key][0]:
                        updated[key] = (clock, (*chain, row))
        labels = updated
        if not labels:
            exhausted = f"no event label at relative leg {i}"
            break
    completed = sorted((chain for (_, _, _, changed), (_, chain) in labels.items()
                        if (changed or donor or not members) and arrival(chain[-1]) <= deadline),
                       key=lambda chain: arrival(chain[-1]))
    return completed, exits, requests, exhausted or (None if completed else "no changed order reached the finish")


class Campaign:
    def __init__(self, args, stop):
        self.args, self.stop = args, stop
        self.udp = load_evaluator(args.instance)
        self.normal, self.cap = self.udp.dv_threshold, self.udp.dv_threshold_exception
        self.allowed = geometry(self.udp, MU)[0]
        self.file = args.directory / "checkpoint.json"
        _, self.seed, digest = read_record(args.instance, args.seed_record)
        report, _ = audit(self.udp, self.seed)
        if not report["strict_valid"] or report["fitness"][1:] != [0.] * 4:
            raise ValueError("Seed failed strict ESA validation")
        self.baseline = report["fitness"][0]
        _, packaged, _ = read_record(args.instance)
        self.incumbent = packaged["dep"][-1] + packaged["tof"][-1]
        self.best, self.base = self.baseline, self.seed
        identity = [2, digest, args.instance, args.strategy, str(args.archive or "")]
        self.state = (read_json(self.file) if self.file.exists() else
                      {"identity": identity, "round": 0, "idle": 0, "banks": {}, "requests": {},
                       "schedules": [], "orders": [], "trials": [], "lambert_calls": 0})
        if self.state["identity"] != identity:
            raise ValueError("Checkpoint belongs to a different campaign")
        self.schedules, self.orders = map(set, (self.state["schedules"], self.state["orders"]))
        self.seed_order = self.order_key(self.seed["path"])
        self.archive = defaultdict(set)
        self.archive_sources = self.load_archive() if args.archive else 0
        self.refresh()

    @staticmethod
    def order_key(path):
        return sha256(bytes(path)).hexdigest()

    def load_archive(self):
        count = 0
        for item in read_json(self.args.archive).values():
            if monotonic() >= self.stop - 2:
                break
            try:
                raw = read_json(Path(item["path"]))
                decode(raw, SPECS[self.args.instance][0])
                rows = raw.get("transfers", raw.get("solution", {}).get("transfers", ()))
                for row in rows:
                    if len(row) >= 5 and math.isfinite(row[4]) and 0 <= row[4] <= self.cap:
                        self.archive[tuple(row[:2])].add(tuple(row[:5]))
                count += bool(rows)
            except (OSError, ValueError, KeyError):
                continue
        return count

    def refresh(self):
        for file in (self.args.directory / "records").glob("*.json"):
            raw = read_json(file)
            if raw["arrival_day"] < self.best:
                sol = decode(raw, SPECS[self.args.instance][0])
                report, _ = audit(self.udp, sol)
                if report["strict_valid"] and report["fitness"][1:] == [0.] * 4:
                    self.best, self.base = report["fitness"][0], sol
                    self.schedules.add(self.schedule_key(sol))
                    if self.order_key(sol["path"]) != self.seed_order:
                        self.orders.add(self.order_key(sol["path"]))
        self.rows = [(*edge, d, f, float(self.udp.compute_transfer(*edge, d, f)))
                     for edge, d, f in zip(pairwise(self.base["path"]), self.base["dep"], self.base["tof"])]

    def neighborhoods(self):
        # From the strict seed audit. Interleave the worst flights with the donor seam.
        if self.args.instance == "easy":
            return ((12, 36, 5), (17, 36, 5), (9, 34, 6), (14, 36, 6))
        return ((59, 117, 5), (56, 126, 5), (62, 113, 6), (55, 116, 6))

    def sample(self, key, left, places, paired, donor, run, deadline, stop):
        order = self.base["path"]
        known = dict(zip(pairwise(order), self.rows))
        window = set(range(left, max(places) + 1))
        moving = {order[i] for i in places}
        variable = {order[i] for i in places | {j - 1 for j in places}}
        exits = {order[i + 1] for i in places if i + 1 not in places}
        nominal = dict(zip(order, self.base["dep"]))
        edges = set(known)
        if paired:
            edges.update((a, b) for a in variable for b in moving | exits
                         if a != b and self.allowed[1][a, b])

        saved = {tuple(row) for rows in self.state["banks"].values()
                 for row in rows if tuple(row[:2]) in edges}
        bank = defaultdict(set)
        for edge in edges:
            # Recheck selected archive events before they can enter the measured bank.
            candidates = sorted(self.archive.get(edge, ()), key=lambda r: (abs(r[2] - nominal[edge[0]]), r))
            for row in candidates[:3]:
                if abs(row[2] - nominal[edge[0]]) < 5. and monotonic() < stop:
                    dv = self.udp.compute_transfer(*row[:4])
                    if math.isfinite(dv) and dv <= self.cap:
                        bank[edge].add((*row[:4], float(dv)))
        archive_events = sum(map(len, bank.values()))
        for row in saved:
            bank[row[:2]].add(row)

        step = (.053, .036, .075, .045)[run % 4]
        grid = Grid(SimpleNamespace(udp=self.udp, pk=pk, MU_MOON=MU), step,
                    step * ((.19 + run * .381966) % 1), stop, directional=True)
        grid.horizon = min(self.udp.max_time, deadline)
        first, second = sorted(places)[0], sorted(places)[len(places) // 2]
        near = [i for i in window if min(abs(i-first), abs(i-second)) <= 6 or self.rows[i][:2] == donor]
        suffix = sorted(range(max(places) + 1, len(self.rows)),
                        key=lambda i: (-self.rows[i][3], -i))
        shift = (.8, 1.7, .25, 3.)[run % 4]
        main = [(*self.rows[i][:2], self.rows[i][2] - shift) for i in [*near, *suffix[:14]]]
        alternate = []
        if paired:
            cohorts = (first, second)
            probes = []
            indices = {node: i for i, node in enumerate(order)}
            for a in sorted(variable):
                targets = [b for b in moving | exits if (a, b) in edges]
                origin = min(cohorts, key=lambda i: abs(i - indices[a]))
                offset = nominal[a] - self.rows[origin - 1][2]
                for start in cohorts:
                    # A target can fly in either region. Use its own local offset
                    # within each region to give both placements absolute-time events.
                    epoch = self.rows[start-1][2] + offset
                    ranked = phase_rank(self.udp, a, targets, epoch, .45)
                    probes.append((a, epoch, ranked))
            for rank in range(len(moving) + len(exits)):
                for a, epoch, targets in probes:
                    if rank < len(targets):
                        alternate.append((a, targets[(rank + run) % len(targets)], epoch - shift))
        feedback = self.state["requests"].get(key, ())
        tasks = [tuple(request) for request in feedback[:24]]
        for i in range(max(len(main), len(alternate))):
            tasks.extend(seq[i] for seq in (main, alternate) if i < len(seq))
        queries = 0
        try:
            for a, b, start in dict.fromkeys(tasks):
                start = max(0., start)
                for row in grid.edges(a, b, start, .75 if run % 2 == 0 else 1.25, 7., (a, b) != donor):
                    if row and row[3] >= self.udp.min_tof:
                        dv = self.udp.compute_transfer(*row[:4])
                        if math.isfinite(dv) and dv <= self.cap:
                            bank[a, b].add((*row[:4], float(dv)))
                queries += 1
        except BudgetExpired:
            pass
        retained = []
        for group in bank.values():
            for extra in (False, True):
                rows = sorted(r for r in group if (r[4] > self.normal) == extra)
                retained.extend(rows if len(rows) <= 24 else
                                [rows[round(i * (len(rows)-1) / 23)] for i in range(24)])
        self.state["banks"][key] = retained
        for edge, row in known.items():
            bank[edge].add(row)
        return {edge: [(r, ready_at(r), int(r[4] > self.normal)) for r in sorted(group)]
                for edge, group in bank.items()}, queries, archive_events

    @staticmethod
    def schedule_key(solution):
        return sha256(json.dumps(solution, sort_keys=True).encode()).hexdigest()

    def accept(self, solution):
        solution = candidate_schedule(solution)
        if solution is None:
            return False
        digest = self.schedule_key(solution)
        if solution == self.seed or digest in self.schedules:
            return False
        report, _ = audit(self.udp, solution)
        score = report["fitness"][0]
        if not report["strict_valid"] or report["fitness"][1:] != [0.] * 4:
            return False
        self.schedules.add(digest)
        order = self.order_key(solution["path"])
        if order != self.seed_order:
            self.orders.add(order)
        if score < min(self.best, self.incumbent) - .0001:
            checked = decode(solution, SPECS[self.args.instance][0])
            report, _ = audit(load_evaluator(self.args.instance), checked)
            if not report["strict_valid"] or report["fitness"] != [score, 0., 0., 0., 0.]:
                return False
            file = self.args.directory / "records" / f"{score:.12f}_{uuid4().hex}.json"
            atomic_json(file, {"solution": solution, "arrival_day": score, "validation": report})
            self.best = score
            print(f"RECORD {score:.12f} {file}", flush=True)
        return True

    def iteration(self):
        step = self.state["round"]
        index, cycle = step % len(self.neighborhoods()), step // len(self.neighborhoods())
        first, second, width = self.neighborhoods()[index]
        places = set(range(first - width//2, first - width//2 + width))
        places.update(range(second - width//2, second - width//2 + width))
        left = min(places) - 1
        paired = self.args.strategy == "paired"
        donor = self.rows[18 if self.args.instance == "easy" else 127][:2]
        if not paired or (index, cycle % 2) not in ((1, 0), (3, 1)):
            donor = None
        key = f"{index}:{bool(donor)}"
        round_stop = min(self.stop - .2, monotonic() + 11.)
        before = self.best
        slack = (.15, .45, 1.25, .15)[cycle % 4] if paired else .15
        bank, queries, archive_events = self.sample(key, left, places, paired, donor, cycle,
                                                   before + slack, min(round_stop - 1.2, monotonic() + 7.))
        prefix = self.rows[:left]
        order = self.base["path"][left:]
        release = ready_at(prefix[-1]) if prefix else 0.
        budget = self.udp.n_dv_exception - sum(r[4] > self.normal for r in prefix)
        relative = {i - left for i in places}
        # Timing-only control follows the same route and uses the same absolute constraints.
        positions = relative if paired else set()
        anchors = {i + 1 for i in relative if i + 1 not in relative}
        nominal = {row[:2]: row[2] for row in self.rows[left:]}
        completed, exits, requests, reason = reconstruct(order, release, positions, anchors,
                                                        bank, nominal, budget, before + slack, donor, round_stop)
        gains = {str(left+i): arrival(self.rows[left+i-1]) - clock for i, clock in exits.items()}
        propagated = None
        polished = False
        for chain in completed:
            rows = [*prefix, *chain]
            sol = {"path": [rows[0][0], *(r[1] for r in rows)],
                   "dep": [r[2] for r in rows], "tof": [r[3] for r in rows]}
            if self.accept(sol):
                gain = before - arrival(rows[-1])
                propagated = gain if propagated is None else max(propagated, gain)
            if not polished and max(gains.values(), default=0.) > .4 and monotonic() < round_stop - .6:
                # Start at the actual suffix with a strict sampled schedule and only
                # spend a small continuous budget when a measured boundary advanced.
                if sol == self.seed or self.schedule_key(sol) in self.schedules:
                    polished = True
                    try:
                        solve(self.udp, sol, min(max(places), len(rows)-1), 1., 0.,
                              min(round_stop, monotonic()+1.5),
                              lambda s: (s['dep'][-1] + s['tof'][-1] < self.best - .0001
                                         and self.accept(s)),
                              Counter(), cap_flags=[r[4] > self.normal for r in rows])
                    except Paused:
                        pass
        self.state["requests"][key] = [(*key[:2], ready) for key, (ready, _) in sorted(
            requests.items(), key=lambda item: (item[0][2] != -1, item[1][1], item[1][0]))[:24]]
        if self.best < before:
            propagated = max(propagated or 0., before - self.best)
        self.state["round"] += 1
        useful = self.best < before or (propagated is not None and propagated > .01)
        self.state["idle"] = 0 if useful else self.state["idle"] + 1
        trial = {"round": step + 1, "positions": sorted(i + 1 for i in places), "donor": donor,
                 "queries": queries, "archive_events": archive_events, "boundary_gain_days": gains,
                 "finish_gain_days": propagated, "reason": reason, "best": self.best}
        self.state["trials"].append(trial)
        print(json.dumps(trial), flush=True)
        if self.best < before:
            self.refresh()
            self.state.update(banks={}, requests={})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", choices=("easy", "medium"), required=True)
    parser.add_argument("--strategy", choices=("paired", "control"), default="paired")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--seed-record", type=Path)
    parser.add_argument("--archive", type=Path, help="Medium autonomous archive.json")
    parser.add_argument("--seconds", type=float, default=60.)
    parser.add_argument("--stall-rounds", type=int, default=12)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 5 or args.stall_rounds < 4:
        parser.error("Use at least five seconds and four stagnation rounds")
    args.directory.mkdir(parents=True, exist_ok=True)
    origin = monotonic()
    real_lambert = pk.lambert_problem
    calls = 0

    def count_lambert(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_lambert(*args, **kwargs)

    def interrupt(*_):
        raise KeyboardInterrupt

    with (args.directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old_handler = signal.signal(signal.SIGTERM, interrupt)
        pk.lambert_problem = count_lambert
        campaign = None
        try:
            campaign = Campaign(args, origin + args.seconds)
            previous_calls = campaign.state["lambert_calls"]
            while monotonic() + 2 < campaign.stop and campaign.state["idle"] < args.stall_rounds:
                campaign.iteration()
                campaign.state.update(schedules=sorted(campaign.schedules), orders=sorted(campaign.orders),
                                      lambert_calls=previous_calls + calls)
                atomic_json(campaign.file, campaign.state)
        except KeyboardInterrupt:
            print("Interrupted. Resume from the last complete round in this directory.", flush=True)
        finally:
            pk.lambert_problem = real_lambert
            signal.signal(signal.SIGTERM, old_handler)
        if campaign is None:
            return
        print(json.dumps({"instance": args.instance, "strategy": args.strategy,
                          "wall_seconds": monotonic() - origin, "lambert_calls": calls,
                          "archive_orders_read": campaign.archive_sources, "rounds": campaign.state["round"],
                          "complete_feasible_candidates": len(campaign.schedules),
                          "distinct_new_routes": len(campaign.orders), "best": campaign.best,
                          "improvement_days": campaign.baseline - campaign.best,
                          "stop": "stagnation" if campaign.state["idle"] >= args.stall_rounds else "time or interruption"}), flush=True)


if __name__ == "__main__":
    main()
