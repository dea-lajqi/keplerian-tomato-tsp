"""Reconstruct Medium corridors from measured, absolute-time Lambert events."""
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
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pykep as pk

from global_dp_easy import Grid
from global_event_easy import geometry, nondominated_events
from medium_autonomous.storage import atomic_json, read_json
from medium_coupled.run import Paused, solve
from medium_overnight.validation import official_udp, verify
from pareto_easy import BudgetExpired, arrival


ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "results/esa/medium/172.824590447472_9163a9ed32137d0d.json"
CORRIDORS = ((40, 66), (112, 127))  # Half-open zero-based leg intervals.
MU = 4.9048695e12
RESERVE = 0.3  # Leave time for serialization at the end of an iteration.
ARMS = ("control", "wide", "boundary", "relocate")
COOLDOWN = 5


def decode(order, release, bank, normal, budget, stop, *, reorder, fixed_tail=(),
           requests=None, fixed_head=0, forbidden_exception=None, beam=0,
           require_changed=True):
    """Earliest event labels by visited set, last node, spend and order change."""
    inner = order[1:-1]
    all_nodes = (1 << len(inner)) - 1
    labels = {(0, order[0], 0, False): (release, ())}
    for depth, expected in enumerate((*inner, order[-1], *fixed_tail)):
        updated = {}
        for (mask, source, used, changed), (ready, chain) in labels.items():
            if time.monotonic() >= stop:
                raise BudgetExpired
            choices = enumerate(inner) if reorder and fixed_head <= depth < len(inner) else (
                (depth, expected),
            )
            for index, dest in choices:
                bit = 1 << index if depth < len(inner) else 0
                if mask & bit:
                    continue
                if requests is not None and (changed or dest != expected):
                    key = source, dest
                    request = (-depth, ready)
                    if request < requests.get(key, (0, math.inf)):
                        requests[key] = request
                for event in bank.get((source, dest), ()):
                    if event[4] > normal and (source, dest) == forbidden_exception:
                        continue
                    spend = used + int(event[4] > normal)
                    if event[2] < ready or spend > budget:
                        continue
                    clock = arrival(event)
                    key = (mask | bit, dest, spend, changed or dest != expected)
                    if key not in updated or clock < updated[key][0]:
                        updated[key] = (clock, (*chain, event))
        labels = updated
        if not labels:
            return None
        if beam and len(labels) > beam:
            # Reserve beam capacity for changed orders, grouped by exit and spend.
            groups = defaultdict(list)
            for key in sorted(labels, key=lambda k: labels[k][0]):
                groups[key[1:]].append(key)
            quota = max(1, beam // len(groups))
            reserved = {key for group in groups.values() for key in group[:quota]}
            kept = sorted(labels, key=lambda k: (k not in reserved, labels[k][0]))[:beam]
            labels = {key: labels[key] for key in kept}
    return min((value for key, value in labels.items()
                if key[0] == all_nodes and (not require_changed or key[3] == reorder)),
               default=None, key=lambda value: value[0])


def measured(udp, sol):
    return [(*edge, d, f, float(udp.compute_transfer(*edge, d, f)))
            for edge, d, f in zip(pairwise(sol["path"]), sol["dep"], sol["tof"])]


def normalize(sol):
    """Remove rounding overlaps from trial schedules before strict replay."""
    dep, tof = list(sol["dep"]), list(sol["tof"])
    ready, exact_ready = 0., Decimal(0)
    for i, flight in enumerate(tof):
        d = max(dep[i], ready)
        while Decimal(str(d)) < exact_ready:
            d = math.nextafter(d, math.inf)
        dep[i] = d
        ready = d + flight
        exact_ready = Decimal(str(d)) + Decimal(str(flight))
    return {"path": list(sol["path"]), "dep": dep, "tof": tof}


def strict_replay(udp, sol):
    fit = verify(udp, sol)
    rows = measured(udp, sol)
    ready, exact_ready = 0., Decimal(0)
    for _, _, d, f, dv in rows:
        if (d < ready or Decimal(str(d)) < exact_ready or f < udp.min_tof
                or not math.isfinite(dv) or dv > udp.dv_threshold_exception):
            raise ValueError("Strict chronology, minimum flight or delta-v failed")
        ready = d + f
        exact_ready = Decimal(str(d)) + Decimal(str(f))
        if ready > udp.max_time or exact_ready > Decimal(str(udp.max_time)):
            raise ValueError("Strict arrival horizon failed")
    if fit[1:] != [0., 0., 0., 0.] or sum(r[4] > udp.dv_threshold for r in rows) > udp.n_dv_exception:
        raise ValueError("ESA fitness or strict exception count failed")
    return fit, rows


def phase_rank(udp, source, targets, clock, weight):
    # Same instantaneous unit-position separation and inclination score used by Hard.
    position = np.asarray(udp.tomatoes[source].eph(clock)[0])
    position /= np.linalg.norm(position)
    inclination = udp.tomato_orbital_parameters[:, 2]

    def score(target):
        other = np.asarray(udp.tomatoes[target].eph(clock)[0])
        plane = abs(inclination[source] - inclination[target])
        return (np.linalg.norm(position - other / np.linalg.norm(other)) + weight * plane,
                plane, target)

    return sorted(targets, key=score)


class Runner:
    def __init__(self, args, stop):
        self.args, self.stop = args, stop
        self.directory = args.directory
        self.checkpoint = self.directory / "checkpoint.json"
        self.udp = official_udp(ROOT)
        self.normal = self.udp.dv_threshold
        self.seed_hash = sha256(args.seed_record.read_bytes()).hexdigest()
        self.base = read_json(args.seed_record)["solution"]
        self.best = verify(self.udp, self.base)[0]
        self.state = {"schema": 2, "seed": self.seed_hash, "round": 0, "banks": {},
                      "windows": {}, "record": None, "idle": 0, "progress_best": self.best}
        if self.checkpoint.exists():
            self.state = read_json(self.checkpoint)
            if self.state.get("schema") != 2:
                raise ValueError("Use a fresh directory for the revised strategy portfolio")
            if self.state["seed"] != self.seed_hash:
                raise ValueError("Checkpoint belongs to a different seed")
        # Recover a record published just before an interruption or checkpoint failure.
        for file in sorted((self.directory / "records").glob("*.json")):
            record = read_json(file)
            if record["provenance"]["seed_sha256"] != self.seed_hash:
                raise ValueError(f"Record belongs to a different seed: {file}")
            if record["arrival_day"] < self.best:
                fit, _ = strict_replay(self.udp, record["solution"])
                self.best, self.base = fit[0], record["solution"]
                self.state["record"] = file.name
        self.allowed = geometry(self.udp, MU)[0]
        self.last_log = 0.
        self.load_base()

    def load_base(self):
        self.working = normalize(self.base)
        self.rows = measured(self.udp, self.working)
        self.version = sha256(json.dumps(self.base, sort_keys=True).encode()).hexdigest()
        if self.state.get("version") != self.version:
            self.state.update(version=self.version, banks={}, windows={})

    def windows(self, arm):
        if arm == "relocate":
            # Include the discretionary high/high edge and several normal alternatives.
            for i, (a, b, _, _, dv) in enumerate(self.rows):
                axes = self.udp.tomato_orbital_parameters[:, 0]
                if dv > self.normal and min(axes[a], axes[b]) >= 8e6:
                    for offset in (15, 11, 8):
                        left = max(1, min(i - offset, len(self.rows) - 19))
                        yield left, left + 19, (a, b)
            return
        widths = {"control": (9,), "wide": (11, 15, 19), "boundary": (11, 16)}[arm]
        for lower, upper in CORRIDORS:
            for width in widths:
                width = min(width, upper - lower)
                starts = {*range(lower, upper - width + 1, 5), upper - width}
                for start in sorted(starts):
                    yield start, start + width, None

    def select(self):
        round_index = self.state["round"]
        history = self.state["windows"]
        for offset in range(len(ARMS)):
            arm = ARMS[(round_index + offset) % len(ARMS)]
            eligible = []
            for left, right, donor in self.windows(arm):
                key = f"{arm}:{left}:{right}"
                data = history.get(key, {})
                if data.get("cool_until", 0) <= round_index:
                    # Prefer untried windows, then long average flights.
                    flight = sum(r[3] for r in self.rows[left:right]) / (right-left)
                    eligible.append((data.get("runs", 0) - int(data.get("advanced", False)),
                                     -flight, left, right, donor, key))
            if eligible:
                _, _, left, right, donor, key = min(eligible)
                return arm, left, right, donor, key
        return None

    def sample(self, arm, key, left, right, downstream, budget, due, stop, stats):
        order = self.working["path"]
        release = arrival(self.rows[left - 1])
        bank = defaultdict(set)
        for row in (*self.state["banks"].get(key, ()), *self.rows[left:downstream]):
            bank[tuple(row[:2])].add(tuple(row))
        runs, misses = stats["runs"], stats["misses"]
        step, wait, span, weight, shortlist = {
            "control": (.057, 1.4, 7., .9, 0),
            "wide": (.085, 1.3, 7., .55, 7),
            "boundary": (.065, 2.4, 8., .35, 6),
            "relocate": (.09, 2., 8., .2, 10),
        }[arm]
        grid = Grid(SimpleNamespace(udp=self.udp, pk=pk, MU_MOON=MU),
                    step, (runs * .381966 + .17) % 1 * step, stop)
        grid.horizon = due
        sources = order[left:right]
        targets = order[left + 1:right + 1]
        nominal = {row[0]: row[2] for row in self.rows[left:downstream]}
        queries = []
        for rank in range(shortlist):
            for source in sources:
                clock = nominal[source]
                offsets = (-3., -1.4, 0., 1.3) if arm == "boundary" else (0., -.65, -1.4, .45)
                offset = offsets[(runs + rank) % 4]
                ranked = phase_rank(self.udp, source,
                                    [b for b in targets if self.allowed[int(budget > 0)][source, b]],
                                    max(release, clock + offset), weight)
                if rank < len(ranked):
                    queries.append((source, ranked[rank], clock + offset))
        anchors = [(a, b, nominal[a] - offset)
                   for offset in (.8, 1.8, 0., 3.0) for a, b in pairwise(order[left:downstream+1])]
        # Interleave incumbent probes with reordered arcs on the very same bank.
        tasks = []
        if misses:
            # Probe from reached clocks when nominal-phase sampling stalls.
            tasks.extend((a, b, ready) for a, b, ready in stats.get("requests", [])
                         if self.allowed[int(budget > 0)][a, b])
        for i in range(max(len(queries), len(anchors))):
            tasks.extend(items[i] for items in (anchors, queries) if i < len(items))
        done = 0
        try:
            for a, b, clock in tasks:
                for row in grid.edges(a, b, max(release, clock), wait, span, budget > 0):
                    if row and arrival(row) <= due and row[3] >= self.udp.min_tof:
                        dv = float(self.udp.compute_transfer(*row[:4]))
                        cap = self.udp.dv_threshold_exception if budget > 0 else self.normal
                        if math.isfinite(dv) and dv <= cap:
                            bank[a, b].add((*row[:4], dv))
                done += 1
        except BudgetExpired:
            pass
        kept = sorted(nondominated_events(
            (row for values in bank.values() for row in values), self.normal, due))
        # Keep a small persistent bank spread over the departure range of each arc/class.
        by_class = defaultdict(list)
        for row in kept:
            by_class[(*row[:2], row[4] > self.normal)].append(row)
        retained = []
        for rows in by_class.values():
            retained.extend(rows if len(rows) <= 16 else
                            [rows[round(i * (len(rows)-1) / 15)] for i in range(16)])
        self.state["banks"][key] = retained
        indexed = defaultdict(list)
        for row in kept:
            indexed[row[:2]].append(row)
        return indexed, done, step

    def publish(self, solution, trial):
        if not all(math.isfinite(v) for name in ("dep", "tof") for v in solution[name]):
            return False
        solution = normalize(solution)
        if solution["dep"][-1] + solution["tof"][-1] >= self.best - 1e-8:
            return False
        try:
            fit, rows = strict_replay(official_udp(ROOT), solution)
        except ValueError:
            return False
        score = fit[0]
        file = self.directory / "records" / f"{score:.12f}_{uuid4().hex}.json"
        atomic_json(file, {"solution": solution, "path": solution["path"], "transfers": rows,
                           "arrival_day": score, "exceptions": sum(r[4] > self.normal for r in rows),
                           "validation": {"fitness": fit, "valid": True},
                           "provenance": {**trial, "seed_sha256": self.seed_hash}})
        self.best, self.base = score, solution
        self.state["record"] = file.name
        print(f"RECORD {score:.12f} {file}", flush=True)
        return True

    def extend(self, left, downstream, chain, trial, stop):
        rows = [*self.rows[:left], *chain, *self.rows[downstream:]]
        solution = {"path": [rows[0][0], *(r[1] for r in rows)],
                    "dep": [r[2] for r in rows], "tof": [r[3] for r in rows]}
        self.publish(solution, trial)
        if time.monotonic() >= stop:
            return
        # Roll the earlier downstream clock forward on the fixed remainder.
        # The incumbent suffix supplies a feasible starting schedule.
        gain = arrival(self.rows[downstream - 1]) - arrival(chain[-1])
        start = list(zip(solution["dep"], solution["tof"]))
        for i in range(downstream, len(rows)):
            d, f = start[i]
            start[i] = (d - max(-1.5, min(gain, 1.5)), f)
        try:
            solve(self.udp, solution, downstream, 2.0, 0., stop,
                  lambda sol: self.publish(sol, trial), Counter(),
                  cap_flags=[r[4] > self.normal for r in rows], start_times=start)
        except Paused:
            pass

    def iteration(self):
        selected = self.select()
        if selected is None:
            return False
        arm, left, right, donor, key = selected
        fixed_head = 2 if arm == "boundary" else 0
        left -= fixed_head
        downstream = min(right + 2, len(self.rows) - 1)
        stats = self.state["windows"].setdefault(key, {"runs": 0, "misses": 0, "advanced": False})
        order = self.working["path"]
        before = self.best
        budget = self.udp.n_dv_exception - sum(
            r[4] > self.normal for r in (*self.rows[:left], *self.rows[downstream:]))
        round_stop = self.stop - RESERVE
        sample_stop = min(round_stop - .6, time.monotonic() + (5 if self.args.smoke else 19))
        raw = arrival(self.rows[downstream - 1])
        slack = (0., .4, 1.0)[stats["runs"] % 3] if arm in ("boundary", "relocate") else 0.
        bank, queries, step = self.sample(arm, key, left, right, downstream, budget,
                                          raw + slack, sample_stop, stats)
        args = (order[left:right+1], arrival(self.rows[left-1]), bank, self.normal,
                budget, min(round_stop, time.monotonic() + 3))
        tail = order[right+1:downstream+1]
        control = candidate = None
        requests = {}
        try:
            control = decode(*args, reorder=False, fixed_tail=tail)
            if arm != "control":
                candidate = decode(*args, reorder=True, fixed_tail=tail, requests=requests,
                                   fixed_head=fixed_head, forbidden_exception=donor, beam=320,
                                   require_changed=donor is None)
        except BudgetExpired:
            pass
        gain = control[0] - candidate[0] if control and candidate else None
        trial = {"round": self.state["round"] + 1, "strategy": arm, "legs": [left+1, right],
                 "downstream_leg": downstream, "step": step, "queries": queries,
                 "events": sum(map(len, bank.values())), "saved_arrival": raw,
                 "control_arrival": control[0] if control else None,
                 "alternative_arrival": candidate[0] if candidate else None,
                 "control_exit": arrival(control[1][right-left-1]) if control else None,
                 "alternative_exit": arrival(candidate[1][right-left-1]) if candidate else None,
                 "downstream_gain": gain, "deadline_slack": slack,
                 "forbidden_exception": donor, "propagated": []}
        for label, result in (("control", control), ("alternative", candidate)):
            if result is None or time.monotonic() >= round_stop:
                continue
            local_gain = raw - result[0]
            if label == "control":
                if local_gain < stats.get("control_gain", 0.) + .005:
                    continue
                stats["control_gain"] = local_gain
            elif local_gain < -slack:
                continue
            trial["propagated"].append(label)
            self.extend(left, downstream, result[1], {**trial, "propagation": label},
                        min(round_stop, time.monotonic() + (1.5 if self.args.smoke else 12)))
            if self.best < before:
                break
        advanced = (gain is not None and gain >= .5) or before - self.best >= .1
        stats.update(runs=stats["runs"] + 1, misses=0 if advanced else stats["misses"] + 1,
                     advanced=stats["advanced"] or advanced,
                     requests=[(*edge, ready) for edge, (_, ready) in
                               sorted(requests.items(), key=lambda row: row[1])[:40]])
        if stats["misses"] >= 2:
            stats.update(cool_until=self.state["round"] + COOLDOWN + 1, misses=0)
            self.state["banks"].pop(key, None)
        if (self.state["round"] < len(ARMS) or advanced or self.best < before
                or trial["propagated"]
                or time.monotonic() - self.last_log >= 15):
            print(json.dumps({**trial, "advanced": advanced, "best": self.best}), flush=True)
            self.last_log = time.monotonic()
        self.state["last_trial"] = trial
        self.state["last_trial"].update(advanced=advanced, best=self.best)
        self.state["round"] += 1
        self.state["idle"] += 1
        if self.state["progress_best"] - self.best >= .001:
            self.state.update(idle=0, progress_best=self.best)
        if self.best < before:
            self.load_base()
            if advanced:
                self.state["windows"][key] = {"runs": 1, "misses": 0, "advanced": True}
        atomic_json(self.checkpoint, self.state)
        return True

    def run(self):
        print(f"Medium corridor search | {self.best:.12f} days | "
              f"round {self.state['round']} | {self.directory}", flush=True)
        atomic_json(self.checkpoint, self.state)
        while time.monotonic() + 1 < self.stop:
            if self.state["idle"] >= self.args.stall_rounds or not self.iteration():
                print(f"Stopped early after {self.state['idle']} stagnant rounds.", flush=True)
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-record", type=Path, default=SEED)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--stall-rounds", type=int, default=96,
                        help="Stop after this many rounds without a 0.001-day ESA gain")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Run for 25 minutes (default)")
    mode.add_argument("--hours", type=float, help="Wall-clock hours for this invocation")
    mode.add_argument("--smoke", action="store_true", help="Run for roughly 12 seconds")
    args = parser.parse_args()
    seconds = 12 if args.smoke else 1500 if args.hours is None else args.hours * 3600
    if not math.isfinite(seconds) or seconds < 5:
        parser.error("Budget must be finite and at least five seconds")
    if args.stall_rounds < len(ARMS):
        parser.error("Stagnation budget must allow every strategy to run")
    stop = time.monotonic() + seconds
    args.directory = args.directory.resolve()
    args.directory.mkdir(parents=True, exist_ok=True)
    with (args.directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process is using this output directory")

        def interrupt(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            runner = Runner(args, stop)
            runner.run()
        except KeyboardInterrupt:
            print("Interrupted. Resume with the same directory and seed.", flush=True)
        else:
            print(f"Best {runner.best:.12f} days | {runner.state['round']} rounds", flush=True)


if __name__ == "__main__":
    main()
