"""Checkpointed Medium search through the final high-shell seam."""
import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
from itertools import pairwise, permutations
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from global_event_easy import geometry
from main_submission import audit, candidate_schedule, load_evaluator, read_record
from medium_autonomous.inputs import BANKS, MU, ROOT
from medium_autonomous.storage import atomic_json, read_json
from medium_coupled.endgame import decode as decode_window
from medium_coupled.exact_terminal import ExactTerminal
from medium_coupled.meet import SideGrid
from medium_coupled.run import Paused, solve
from medium_coupled.terminal_atlas import pareto
from medium_frontier.repair import Repair
from medium_overnight.validation import solution_payload
from medium_repartition.caps import strict_schedule
from pareto_easy import BudgetExpired, arrival


def strict_replay(udp, path):
    _, solution, digest = read_record("medium", path)
    report, costs = audit(udp, solution)
    if not report["strict_valid"] or report["fitness"][1:] != [0.] * 4:
        raise ValueError(f"Strict ESA replay rejected {path}")
    return solution, digest, report, costs


# Offset places the block upstream of the crossing, leaving a fixed-order
# segment whose actual transfer clocks are also reconstructed backward.
ROTATION = ((13, 0), (13, 0), (11, 0), (14, 0), (12, 2), (15, 0),
            (10, 3), (16, 0), (13, 1), (12, 0), (14, 2), (10, 0))
MESHES = ((.064453125, .011), (.0625, .007), (.05078125, .023),
          (.046875, .003), (.05859375, .032), (.0390625, .015))


def next_plan(index, best, jobs):
    slot = index % len(ROTATION)
    width, offset = ROTATION[slot]
    sweep = index // len(ROTATION)
    if index < 4:
        day = (172.3, 172.)[index % 2]
    else:
        nearer = min(172.3, round(best - .06, 3))
        tight = min(172., round(best - .2, 3))
        encouraging = any(j.get("best_fit_excess", math.inf) < 1.5 or
                          (j.get("best_gap") is not None and j["best_gap"] < .19)
                          for j in jobs[-10:])
        day = (round(tight - .15, 3) if encouraging and slot in (7, 11)
               else (nearer, tight)[index % 2])
    step, phase = MESHES[(slot // 2 + sweep) % len(MESHES)]
    return {"index": index, "day": min(day, round(best - .002, 6)), "width": width,
            "offset": offset, "step": step, "phase": phase,
            "early": (3., 4.5, 2.25)[sweep % 3], "branch": slot // 2 + sweep,
            "kind": "exception" if slot == 10 else "terminal"}


class TerminalSearch(ExactTerminal):
    def __init__(self, args):
        self.settings = read_json(args.task)
        self.plan = self.settings["plan"]
        self.directory = args.task.parent
        self.start = time.monotonic()
        self.stop = self.start + self.settings["seconds"]
        self.udp = load_evaluator("medium")
        self.seed, _, report, costs = strict_replay(self.udp, self.settings["seed"])
        self.best = report["fitness"][0]
        self.normal = self.udp.dv_threshold
        self.cap = self.udp.dv_threshold_exception
        (self.normal_edges, self.allowed), _ = geometry(self.udp, MU)
        self.args = SimpleNamespace(max_flight=8.)
        self.path = self.seed["path"]
        self.legs = tuple((*edge, d, f, dv) for edge, d, f, dv in
                          zip(pairwise(self.path), self.seed["dep"], self.seed["tof"], costs))
        self.gate = len(self.path) - 21
        self.count = Counter()
        self.results = {"plan": self.plan, "seed": self.settings["seed"], "status": "starting",
                        "trials": [], "best_gap": None}

    def checkpoint(self, status):
        self.results.update(status=status, seconds=round(time.monotonic() - self.start, 3),
                            counts=dict(self.count))
        atomic_json(self.directory / "checkpoint.json", self.results)
        print(status, self.plan, {k: self.results[k] for k in
                                  ("best_gap", "seconds", "counts")}, flush=True)

    def publish(self, solution, context):
        solution = candidate_schedule(solution)
        if solution is None:
            return False
        try:
            report, _ = audit(self.udp, solution)
        except ValueError:
            return False
        fitness = report["fitness"]
        if not report["strict_valid"] or fitness[1:] != [0.] * 4:
            return False
        if fitness[0] < self.best:
            payload = solution_payload(solution, fitness, udp=self.udp, provenance=context)
            key = sha256(repr(solution).encode()).hexdigest()[:12]
            atomic_json(self.directory / "candidates" / f"{fitness[0]:.12f}_{key}.json",
                        {**payload, "solution": solution, "worker_validation": report})
            self.best = fitness[0]
        return True

    def terminal_tails(self, day, stop):
        directory = Path(self.settings["terminals"])
        file = directory / f"terminal_{day:g}.json"
        profiles = [read_json(file)] if file.exists() else [read_json(p) for p in
                    sorted(directory.glob("terminal_*.json"))]
        targets = set(self.path[self.gate + 1:])
        tails = {}
        rows = defaultdict(set)
        for profile in profiles:
            for entry in (*profile["windows"].values(), *profile["endpoint_alternatives"].values()):
                chain = tuple(map(tuple, entry["tail"]))
                if {chain[0][0], *(leg[1] for leg in chain)} != targets:
                    continue
                if arrival(chain[-1]) <= day:
                    key = chain[0][0], chain[-1][1]
                    if key not in tails or chain[0][2] > tails[key][0][2]:
                        tails[key] = chain
                if not file.exists():
                    for leg in chain:
                        rows[leg[:2]].add(leg)
        if not file.exists() and rows:
            rows = {edge: pareto(legs) for edge, legs in rows.items()}
            group = tuple(sorted(targets))
            for ends in (group, group[self.plan["branch"] % 3::3]):
                if time.monotonic() >= stop:
                    break
                original_stop, self.stop = self.stop, stop
                try:
                    _, labels = self.execute(group, dict.fromkeys(ends, -day), rows, 0., True)
                    for _, order in labels:
                        tail = self.reconstruct_reverse(order, rows, day)
                        if arrival(tail[-1]) <= day:
                            key = order[-1], order[0]
                            if key not in tails or tail[0][2] > tails[key][0][2]:
                                tails[key] = tail
                except TimeoutError:
                    break
                finally:
                    self.stop = original_stop
        return sorted(tails.values(), key=lambda tail: (-tail[0][2], tail[0][0], tail[-1][1]))

    def atlas(self, group, floor, horizon, stop):
        keys = set(permutations(group, 2))
        bank = defaultdict(list)
        for path in self.settings["banks"]:
            if time.monotonic() >= stop:
                break
            for key, rows in read_json(path)["rows"].items():
                edge = tuple(map(int, key.split(",")))
                if edge in keys:
                    bank[edge].extend(leg for leg in rows if leg[-1] <= self.normal
                                      and floor <= leg[2] and arrival(leg) <= horizon)
        for leg in self.legs:
            if leg[:2] in keys and leg[-1] <= self.normal:
                bank[leg[:2]].append(leg)
        fresh = {}
        grid = SideGrid(self.udp, floor, horizon, self.plan["step"], self.plan["phase"], stop, False)
        ranked = sorted(keys, key=lambda edge: (not self.normal_edges[edge], len(bank[edge]), edge))
        try:
            for edge in ranked:
                legs = self.cells(grid, *edge)
                if legs:
                    bank[edge].extend(legs)
                    fresh[f"{edge[0]},{edge[1]}"] = legs
        except BudgetExpired:
            self.count["atlas_time_cap"] += 1
        self.count["fresh_arcs"] = len(fresh)
        atomic_json(self.directory / "events.json", {"rows": fresh})
        return {edge: pareto(legs) for edge, legs in bank.items() if legs}

    def crossing_options(self, endpoints, tails, stop, spent):
        choices = defaultdict(list)
        current = self.legs[self.gate]
        branch = self.plan["branch"]
        seen = Counter()
        for tail in tails:
            entry, due = tail[0][0], tail[0][2]
            if seen[entry] >= 2:
                continue
            seen[entry] += 1
            phase = (.003, .0075, .0015, .011)[branch % 4]
            grid = SideGrid(self.udp, due - (1.1 + .25 * (branch % 3)), due,
                            (.01953125, .0126953125, .015625)[branch % 3], phase, stop, True)
            for node in endpoints:
                if not self.allowed[node, entry]:
                    continue
                if current[:2] == (node, entry) and arrival(current) <= due:
                    choices[node].append((current, tail))
                try:
                    grid.check()
                    for leg in grid.edges(entry, node, 0., 1., 1.1,
                                          spent < self.udp.n_dv_exception):
                        if leg is None:
                            continue
                        tof = leg[3]
                        dep = due - leg[2] - tof
                        dv = float(self.udp.compute_transfer(node, entry, dep, tof))
                        if (dep + tof <= due and dv <= self.cap and
                                spent + int(dv > self.normal) <= self.udp.n_dv_exception):
                            choices[node].append(((node, entry, dep, tof, dv), tail))
                except BudgetExpired:
                    return choices
        return choices

    def drafts(self, day):
        right = self.gate - self.plan["offset"]
        left = right + 1 - self.plan["width"]
        block = self.path[left:right + 1]
        ready = arrival(self.legs[left - 1])
        spent = sum(leg[-1] > self.normal for leg in self.legs[:left])
        tails = self.terminal_tails(day, min(self.stop - 14., self.start + 13.))
        self.count["terminal_tails"] = len(tails)
        if not tails:
            return []
        rows = self.atlas(self.path[left:self.gate + 1], max(0., ready - self.plan["early"]),
                          min(day, self.seed["dep"][self.gate] + .7),
                          min(self.stop - 14., time.monotonic() + 20.))
        self.count["atlas_arcs"] = len(rows)
        self.count["atlas_events"] = sum(map(len, rows.values()))
        self.checkpoint("atlas")
        crossing = self.crossing_options(block if right == self.gate else (self.path[self.gate],),
                                         tails, min(self.stop - 10., time.monotonic() + 9.), spent)
        options = defaultdict(list)
        for node, pairs in crossing.items():
            for leg, tail in pairs:
                fixed = ()
                if right < self.gate:
                    order = self.path[right:self.gate + 1][::-1]
                    try:
                        fixed = self.reconstruct_reverse(order, rows, leg[2])
                    except (KeyError, RuntimeError):
                        continue
                chain = (*fixed, leg, *tail)
                options[node if not fixed else fixed[0][0]].append(chain)
        self.count["crossing_options"] = sum(map(len, options.values()))
        if not options:
            return []
        for node, chains in options.items():
            unique = sorted(set(chains), key=lambda chain: (-chain[0][2], arrival(chain[-1]), chain))
            by_endpoints = {}
            for chain in unique:
                crossing_edge = chain[self.plan["offset"]]
                by_endpoints.setdefault((crossing_edge[1], chain[-1][1]), chain)
            options[node] = list(by_endpoints.values())[:6]
        drafts = []
        for variant in range(3):
            if time.monotonic() > self.stop - 7.:
                break
            rank = (variant + max(0, self.plan["branch"] - 1)) % 5 if variant else 0
            choices = {node: chain[min(rank, len(chain) - 1)] for node, chain in options.items()}
            metrics, labels = self.execute(block, {node: -chain[0][2] for node, chain in
                                                   choices.items()}, rows, 0., True)
            self.results.setdefault("dp", []).append(metrics)
            for latest, order in labels:
                if order[-1] != block[0]:
                    continue
                tail = choices[order[0]]
                middle = self.reconstruct_reverse(order, rows, tail[0][2])
                edge = tail[self.plan["offset"]]
                drafts.append((ready + latest, left, self.build((*self.legs[:left], *middle, *tail)),
                               [edge[0], edge[1], tail[-1][1]]))
        return drafts

    def exception_drafts(self):
        # Reserve the exception currently spent in this window, so the local
        # decoder has to reconnect its endpoints entirely with normal legs.
        for index, leg in enumerate(self.legs[:self.gate]):
            a, b, _, _, dv = leg
            axes = self.udp.tomato_orbital_parameters[[a, b], 0]
            if dv <= self.normal or max(axes) >= 2 * min(axes):
                continue
            left = max(1, index - 5)
            right = min(self.gate - 1, left + 10)
            if any(row[-1] > self.normal for i, row in enumerate(self.legs[left:right], left)
                   if i != index):
                continue
            drafts = []
            reserve = sum(row[-1] > self.normal for row in self.legs[right:]) + 1
            due = self.seed["dep"][right] + (.12, .28, .5)[self.plan["branch"] % 3]

            def collect(part):
                gap = part["dep"][-1] + part["tof"][-1] - self.seed["dep"][right]
                solution = {"path": part["path"] + self.path[right + 1:],
                            "dep": part["dep"] + self.seed["dep"][right:],
                            "tof": part["tof"] + self.seed["tof"][right:]}
                drafts.append((gap, index, solution, [a, b, self.path[-1]]))

            try:
                decode_window(self.udp, self.seed, left, due, self.plan["step"], self.plan["phase"],
                              min(self.stop - 9., time.monotonic() + 16.), self.count, collect,
                              reserve=reserve, endpoint=self.path[right],
                              targets_override=self.path[left + 1:right + 1])
            except BudgetExpired:
                self.count["exception_window_time_cap"] += 1
            return drafts
        return []

    def repair(self, draft, index, day):
        gap, seam, source, endpoints = draft
        context = {"plan": self.plan, "endpoints": endpoints, "gap": gap, "seam": seam}
        atomic_json(self.directory / "near" / f"{index}.json", {**context, "deadline": day,
                    "solution": source})
        self.publish(source, context)
        path, dep, tof = (source[key] for key in ("path", "dep", "tof"))
        arcs = list(pairwise(path))
        flags = [self.udp.compute_transfer(a, b, d, f) > self.normal
                 for (a, b), d, f in zip(arcs, dep, tof)]
        if sum(flags) > self.udp.n_dv_exception:
            return
        attempts = [(12, 2.8, 0., True), (24, 4.8, .15, True),
                    (38, 6.4, -.22, False), (56, 8., .31, False)]
        if self.plan["branch"] % 2:
            attempts = [attempts[1], attempts[0], attempts[3], attempts[2]]
        focus = None
        for radius, margin, kick, target in attempts:
            if time.monotonic() >= self.stop - .25:
                break
            left = max(0, seam - radius)
            caps = list(flags)
            if focus is not None and not target and focus >= left:
                spare = next((j for j in range(left, len(flags)) if caps[j] and
                              self.normal_edges[arcs[j]] and j != focus), None)
                if sum(caps) < self.udp.n_dv_exception or spare is not None:
                    if spare is not None:
                        caps[spare] = False
                    caps[focus] = True
                    self.count["exception_reallocation_trials"] += 1
            plan = {**context, "radius": radius, "margin": margin, "kick": kick,
                    "changed_exception_indices": [j for j in range(len(flags)) if caps[j] != flags[j]]}
            try:
                repaired, info = Repair.fit(self, source, left, len(dep), margin,
                    min(self.stop, time.monotonic() + 7.), seam=seam, kick=kick,
                    deadline=min(day if target else self.best - .0001, self.best - .000001),
                    hard_flags=caps, iterations=180)
                repaired = strict_schedule(self.udp, repaired)
                info["strict"] = repaired is not None and self.publish(repaired, plan)
                for a, b, excess in info["worst_edges"]:
                    j = arcs.index((a, b))
                    if excess > 0 and not flags[j] and self.allowed[a, b]:
                        focus = j
                        break
                if info["strict"]:
                    solve(self.udp, repaired, left, margin, 0., min(self.stop, time.monotonic() + 5.),
                          lambda sol: self.publish(sol, plan), self.count, cap_flags=caps)
            except Paused:
                info = {"time_cap": True}
            self.results["trials"].append({"draft": index, "gap": gap, **plan, **info})
            self.checkpoint("repair")

    def run(self):
        day = self.plan["day"]
        self.checkpoint("starting")
        try:
            drafts = (self.exception_drafts() if self.plan["kind"] == "exception" else self.drafts(day))
            drafts.sort(key=lambda draft: (draft[0], tuple(draft[3])))
            if drafts:
                self.results["best_gap"] = drafts[0][0]
            seen = set()
            for index, draft in enumerate(drafts):
                identity = tuple(draft[2]["path"]), tuple(draft[2]["dep"])
                if identity in seen or time.monotonic() >= self.stop or len(seen) >= 3:
                    continue
                seen.add(identity)
                self.repair(draft, index, day)
            self.checkpoint("finished")
        except (BudgetExpired, TimeoutError, Paused):
            self.checkpoint("time_cap")


def memory_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("Cannot read available Linux memory")


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.root = args.run_dir
        self.checkpoint = self.root / "state.json"
        self.validator = load_evaluator("medium")
        seed = args.seed_record.resolve()
        _, digest, report, _ = strict_replay(self.validator, seed)
        self.config = {"seed": str(seed), "seed_sha256": digest, "terminals": str(args.terminals.resolve()),
                       "banks": [str(path.resolve()) for path in (*BANKS, *args.bank)],
                       "seconds": args.seconds, "job_seconds": args.job_seconds,
                       "workers": args.workers}
        self.active = {}
        self.seen = set()
        self.stopping = False
        self.retry_plans = []
        if args.resume:
            self.state = read_json(self.checkpoint)
            if self.state["configuration"] != self.config:
                raise ValueError("Resume with the original campaign arguments")
            self.root_record = Path(self.state["best_record"])
            _, self.best_digest, best_report, _ = strict_replay(self.validator, self.root_record)
            self.best = best_report["fitness"][0]
        else:
            self.best, self.root_record, self.best_digest = report["fitness"][0], seed, digest
            now = time.time()
            self.state = {"configuration": self.config, "created_at": now,
                          "expires_at": now + args.seconds, "next_plan": 0,
                          "jobs": [], "records": [], "rejected": []}
        for path in (*map(Path, self.config["banks"]), args.terminals):
            if not path.exists():
                raise FileNotFoundError(path)
        for job in self.state["jobs"]:
            if job["status"] == "running":
                job["status"] = "interrupted"
            self.adopt_candidates(self.job_directory(job["id"]))
        for job in self.state["jobs"]:
            if job["status"] == "interrupted" and not any(
                later["plan"]["index"] == job["plan"]["index"] for later in self.state["jobs"][job["id"] + 1:]
            ):
                self.retry_plans.append(job["plan"])

    def job_directory(self, index):
        return self.root / "jobs" / f"{index:04d}"

    def log(self, message):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
        with (self.root / "progress.log").open("a", encoding="utf-8") as handle:
            print(line, file=handle)
        print(line, flush=True)

    def save(self, status):
        self.state.update(status=status, pid=os.getpid(), best=self.best,
                          best_record=str(self.root_record), best_sha256=self.best_digest,
                          remaining_seconds=round(max(0., self.state["expires_at"] - time.time()), 2),
                          updated_at=time.time())
        atomic_json(self.checkpoint, self.state)

    def adopt_candidates(self, directory):
        results = []
        for path in sorted((directory / "candidates").glob("*.json"), reverse=True):
            if path in self.seen:
                continue
            self.seen.add(path)
            try:
                _, digest, report, _ = strict_replay(self.validator, path)
            except (ValueError, TypeError, KeyError, OSError) as error:
                self.state["rejected"].append({"path": str(path), "reason": str(error)})
                self.log(f"REJECTED {path.name} {error}")
                continue
            results.append((report["fitness"][0], path, report, digest))
        for finish, path, report, digest in sorted(results, reverse=True):
            if finish >= self.best:
                continue
            record = self.root / "records" / f"{finish:.12f}_{digest[:12]}.json"
            if not record.exists():
                atomic_json(record, {**read_json(path), "independent_validation": report,
                                     "worker_record": str(path)})
            _, self.best_digest, _, _ = strict_replay(self.validator, record)
            self.best, self.root_record = finish, record
            self.state["records"].append({"record": str(record), "fitness": report["fitness"],
                                          "sha256": self.best_digest})
            self.save("running")
            self.log(f"STRICT RECORD {finish:.14f} {record}")

    def launch(self, budget):
        jobs = self.state["jobs"]
        if self.retry_plans:
            plan = self.retry_plans.pop(0)
            plan = {**plan, "day": min(plan["day"], round(self.best - .002, 6))}
        else:
            plan = next_plan(self.state["next_plan"], self.best, jobs)
            self.state["next_plan"] += 1
        index = len(jobs)
        directory = self.job_directory(index)
        previous = [self.job_directory(job["id"]) / "events.json" for job in reversed(jobs)]
        banks = [*self.config["banks"], *map(str, [path for path in previous if path.is_file()][:4])]
        job = {"id": index, "status": "running", "plan": plan, "seed": str(self.root_record),
               "started_at": time.time()}
        jobs.append(job)
        self.save("running")
        directory.mkdir(parents=True, exist_ok=False)
        task = directory / "task.json"
        atomic_json(task, {"plan": plan, "seed": str(self.root_record), "terminals": self.config["terminals"],
                           "banks": banks, "seconds": min(self.args.job_seconds, budget)})
        with (directory / "worker.log").open("xb") as log:
            worker = subprocess.Popen([sys.executable, "-Bu", "-m", "medium_autonomous.worker",
                str(os.getpid()), "medium_autonomous.terminal_campaign", "--task", str(task)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                     "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
        self.active[index] = worker
        job["pid"] = worker.pid
        self.save("running")
        self.log(f"JOB {index:04d} pid={worker.pid} deadline={plan['day']} "
                 f"width={plan['width']} offset={plan['offset']} kind={plan['kind']}")

    def harvest(self, index, interrupted=False):
        worker = self.active[index]
        folder = self.job_directory(index)
        self.adopt_candidates(folder)
        status = worker.poll()
        if status is None:
            return
        self.active.pop(index)
        job = self.state["jobs"][index]
        file = folder / "checkpoint.json"
        report = read_json(file) if file.exists() else {}
        job.update(status="interrupted" if interrupted else "done" if status == 0 else "failed",
                   exit_code=status, worker_status=report.get("status"),
                   best_gap=report.get("best_gap"), counts=report.get("counts", {}),
                   seconds=report.get("seconds", round(time.time() - job["started_at"], 3)))
        excess = [trial["max_dv_excess_m_s"] for trial in report.get("trials", ())
                  if math.isfinite(trial.get("max_dv_excess_m_s", math.inf))]
        if excess:
            job["best_fit_excess"] = min(excess)
        self.save("running")
        self.log(f"JOB {index:04d} {job['status']} phase={job['worker_status']} "
                 f"gap={job['best_gap']} excess={job.get('best_fit_excess')} seconds={job['seconds']}")

    def stop(self, *_):
        self.stopping = True

    def run(self):
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.save("running")
        self.log(f"{'RESUME' if self.args.resume else 'START'} pid={os.getpid()} "
                 f"best={self.best:.14f} memory_available_mib={memory_available()} "
                 f"remaining_seconds={self.state['remaining_seconds']} workers={self.args.workers}")
        last_report = time.monotonic()
        failed = False
        try:
            while not self.stopping and time.time() < self.state["expires_at"]:
                for index in tuple(self.active):
                    self.harvest(index)
                remaining = self.state["expires_at"] - time.time()
                for _ in range(self.args.workers - len(self.active)):
                    if remaining > 12. and not self.stopping and memory_available() >= 2300:
                        self.launch(remaining - 2.)
                if time.monotonic() - last_report >= 15.:
                    self.save("running")
                    self.log(f"PROGRESS best={self.best:.14f} remaining={remaining:.0f}s "
                             f"active={list(self.active)} memory_available_mib={memory_available()}")
                    last_report = time.monotonic()
                time.sleep(min(1., max(.05, remaining)))
        except BaseException:
            failed = True
            raise
        finally:
            for worker in self.active.values():
                if worker.poll() is None:
                    worker.terminate()
            for index, worker in tuple(self.active.items()):
                try:
                    worker.wait(timeout=3.)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
                self.harvest(index, interrupted=True)
            status = "failed" if failed else "stopped" if self.stopping else "finished"
            self.save(status)
            self.log(f"{status.upper()} best={self.best:.14f} record={self.root_record}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--seed-record", type=Path)
    parser.add_argument("--terminals", type=Path)
    parser.add_argument("--bank", type=Path, action="append", default=[])
    parser.add_argument("--seconds", type=float, default=3600.)
    parser.add_argument("--job-seconds", type=float, default=62.)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.task:
        TerminalSearch(args).run()
        return
    if not (args.run_dir and args.seed_record and args.terminals and
            all(math.isfinite(val) and val >= 18. for val in (args.seconds, args.job_seconds))):
        parser.error("Specify run directory, seed, terminals and finite budgets of at least 18 seconds")
    args.run_dir = args.run_dir.expanduser().resolve()
    if args.run_dir.is_relative_to(ROOT):
        parser.error("Keep campaign output outside the repository")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Campaign already active in this directory")
        if (args.run_dir / "state.json").is_file() != args.resume:
            parser.error("Use --resume for an existing campaign or provide a fresh directory")
        Supervisor(args).run()


if __name__ == "__main__":
    main()
