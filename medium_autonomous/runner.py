"""Run a resumable portfolio of ESA Medium optimizers from the local archive."""
import argparse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from medium_autonomous.inputs import (BANKS, DEFICIT, MIDDLE, ROOT, TERMINALS,
                                      TERMINAL_ATLAS, Evaluator, bootstrap, distinct_orders,
                                      diverse_parents, elite, parent_metrics, retain)
from medium_autonomous.storage import atomic_json, read_json, retry

THRESHOLD = .0001
ADOPT_EPSILON = 1e-8
METHODS = ("repartition", "mapped", "join", "jump", "budget", "middle", "crossover")
TARGETS = (174., 172., 170., 165., 160., 155., 150., 146.)


@dataclass
class Running:
    entry: dict
    process: subprocess.Popen
    log: object
    deadline: float


class Runner:
    def __init__(self, args):
        self.args = args
        self.root = args.run_dir
        self.file = self.root / "state.json"
        self.evaluator = Evaluator()
        self.best, self.archive = bootstrap(self.root, self.evaluator)
        self.state = read_json(self.file) if args.resume else {
            "elapsed": 0., "jobs": [], "methods": {}, "records": [],
            "starting_fitness": self.best.finish,
        }
        self.elapsed = self.state["elapsed"]
        self.active = {}
        self.seen = {}
        self.started = None
        self.interrupted = False
        self.best_found_at = 0.
        self.checked = Counter()
        for entry in self.state["jobs"]:
            if entry["status"] == "running":
                entry["status"] = "interrupted"
        self.scan(self.root, archives=False, canonical=True)
        for entry in self.state["jobs"]:
            self.scan(Path(entry["directory"]), archives=True)
        self.last_progress = 0.

    def log(self, message):
        stamp = datetime.now(ZoneInfo("Europe/Budapest")).isoformat(timespec="seconds")
        line = f"{stamp} {message}"
        print(line, flush=True)
        def append():
            with (self.root / "progress.log").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        retry(append)

    def save(self):
        if self.started is not None:
            self.state["elapsed"] = self.elapsed + time.monotonic() - self.started
        self.state.update(best=self.best.finish, best_path=self.best.path,
                          archive_orders=distinct_orders(self.archive), archive_timings=len(self.archive),
                          validated=dict(self.checked))
        atomic_json(self.file, self.state)
        atomic_json(self.root / "archive.json", {
            order: {"path": tour.path, "fitness": tour.finish, "flight": tour.flight,
                    "first_high_members": tour.members, "order": tour.order,
                    "boundary_clocks": tour.clocks, "boundary_phases": tour.phases,
                    "exception_edges": tour.exceptions}
            for order, tour in self.archive.items()
        })

    def scan(self, directory, *, archives, canonical=False):
        for kind in (("records", "feasible") if archives else ("records",)):
            for path in sorted(directory.glob(f"{kind}/*.json")):
                marker = retry(path.stat).st_mtime_ns
                if self.seen.get(path) == marker:
                    continue
                try:
                    tour, data, fitness, maximum = self.evaluator.evaluate(
                        path, normalized=None if canonical else self.root / "parents")
                except (ValueError, KeyError, TypeError) as error:
                    self.seen[path] = marker
                    self.checked["rejected"] += 1
                    self.log(f"Rejected {path.name}: {error}")
                    continue
                self.seen[path] = marker
                self.checked["valid"] += 1
                retain(self.archive, tour)
                gain = self.best.finish - tour.finish
                if gain <= ADOPT_EPSILON:
                    continue
                saved = path if canonical else self.root / "records" / f"{tour.finish:.12f}_{tour.order[:16]}.json"
                if not canonical and not saved.exists():
                    atomic_json(saved, {**data, "autonomous_validation": {
                        "fitness": fitness, "max_dv": maximum, "worker_record": str(path)}})
                self.best = replace(tour, path=str(saved))
                self.archive[tour.order] = self.best
                if not any(item["path"] == str(saved) for item in self.state["records"]):
                    self.state["records"].append({"fitness": fitness, "path": str(saved),
                                                  "meaningful": gain >= THRESHOLD})
                self.best_found_at = self.duration()
                self.log(f"Independent ESA record {fitness[0]:.14f} days · {saved}")

    def duration(self):
        return self.elapsed + (time.monotonic() - self.started if self.started is not None else 0.)

    def outputs(self, pattern):
        return sorted(self.root.glob(f"jobs/*/{pattern}"),
                      key=lambda path: path.parent.name, reverse=True)

    def evidence(self):
        folders = list(dict.fromkeys([*TERMINALS, *self.args.terminal_extra,
                                      *(p.parent for p in self.outputs("terminal_*.json"))]))
        days = set()
        for folder in folders:
            for path in folder.glob("terminal_*.json"):
                data = read_json(path)
                if data["windows"]:
                    days.add(data["deadline"])
        if self.args.pilot_days:
            missing = set(self.args.pilot_days) - days
            if missing:
                raise ValueError(f"No measured terminal witnesses for {sorted(missing)}")
            return folders, list(dict.fromkeys(self.args.pilot_days))
        ranked = sorted(days, key=lambda day: (day >= self.best.finish, abs(day-self.best.finish)))
        nearby = [day for day in ranked if day < self.best.finish][:4]
        controls = [day for day in sorted(days) if day >= self.best.finish][:2]
        hard = [day for day in self.args.targets if day in days and day not in nearby]
        historical = [174.82] if self.best.finish > 174.82 else []
        return folders, list(dict.fromkeys([*historical, *nearby, *hard, *controls]))

    def choose(self):
        active = {child.entry["method"] for child in self.active.values()}
        if self.args.smoke:
            queue = ("polish", "join")
            return next((name for name in queue if not any(
                j["method"] == name and j["status"] != "interrupted" for j in self.state["jobs"])), None)
        if self.args.pilot:
            return next((name for name in ("crossover", "join") if not any(
                j["method"] == name and j["status"] != "interrupted" for j in self.state["jobs"])), None)
        polished = any(j["method"] == "polish" and j["seed"] == self.best.path
                       and j["status"] in ("running", "done", "failed") for j in self.state["jobs"])
        if not polished and "polish" not in active:
            return "polish"
        near = self.outputs("near/*.json")
        tried_near = {item for j in self.state["jobs"] if j["method"] == "restore"
                      and j["status"] != "interrupted" for item in j.get("source_paths", [])}
        if "restore" not in active and any(str(p) not in tried_near for p in near):
            return "restore"
        atlas_jobs = [j for j in self.state["jobs"] if j["method"] == "atlas"]
        if "atlas" not in active and (not atlas_jobs or
                len(self.state["jobs"]) >= 4 * len(atlas_jobs)):
            return "atlas"
        choices = [name for name in METHODS if name not in active]
        if not choices:
            return None
        def priority(name):
            stats = self.state["methods"].get(name, {})
            n = stats.get("runs", 0)
            return ((4 * stats.get("gain", 0.) + .02 * math.sqrt(stats.get("orders", 0))) / max(1, n)
                    + 1.25 * math.sqrt(math.log(2+len(self.state["jobs"])) / (1+n)))
        # After a dry spell, prioritize method families whose last run is oldest.
        if self.duration() - self.best_found_at > 3 * self.args.job_seconds:
            recent = {name: max((i for i, job in enumerate(self.state["jobs"])
                                if job["method"] == name), default=-1) for name in choices}
            return min(choices, key=lambda name: (recent[name], -priority(name)))
        return max(choices, key=priority)

    def plan(self, method, directory, budget):
        job_number = len(self.state["jobs"])
        seed = self.best.path
        folders, days = self.evidence()
        # Vary the deepest non-control focus without dropping the small measured seam.
        if job_number % 3 == 2:
            days = sorted(days, key=lambda day: day >= self.best.finish)
        phase_aware = self.args.parent_strategy == "phase"
        seeds = (diverse_parents(self.archive, self.best, self.args.elites, self.args.exploration_slack)
                 if phase_aware else elite(self.archive, self.best, self.args.elites))
        self.pending_parents = parent_metrics(self.archive, seeds, self.best)
        events = [*BANKS, *self.args.event_extra, *self.outputs("events.json")[:7]]
        common = ["--events", *events, "--terminal-extra", *folders,
                  "--days", *days, "--archive-seeds", *seeds]
        retry_step = (.0325, .039, .052, .028)[job_number % 4]
        sources = []
        if method == "atlas":
            attempted = [j["target"] for j in self.state["jobs"] if j["method"] == "atlas"
                         and j["status"] != "interrupted"]
            target = next((x for x in self.args.targets if x not in attempted), None)
            if target is None:
                target = (round(self.best.finish-.075, 4), *self.args.targets)[
                    len(attempted) % (len(self.args.targets)+1)]
            self.pending_target = target
            floor = max(0., target - (4.8 if attempted.count(target) % 2 else 5.8))
            return "medium_repartition.future", [
                "--goal", target+.015, "--floor", floor,
                "--days", target, round(target-.2, 4), round(target+.65, 4),
                "--shared", TERMINAL_ATLAS, *self.outputs("events.json")[:3],
                "--atlas-seconds", max(1., budget*.64)], sources
        if method in ("repartition", "crossover"):
            module = ("medium_repartition.search" if method == "repartition" else
                      "medium_autonomous.crossover")
            explore = ["--phase-aware", "--exploration-slack", self.args.exploration_slack] if phase_aware else []
            if self.args.pilot_days:
                explore.append("--measured-only")
            horizon = max(180., self.best.finish+(self.args.exploration_slack if phase_aware else 4.))
            return module, [*common, *explore, "--strict-publication", "--exact-windows", "--operators",
                "move", "balance", "cluster", "endpoint", "seam", "--steps", retry_step, .047, .061,
                "--random-seed", self.args.seed+job_number*7919,
                "--horizon", horizon, "--trial-seconds", 14], sources
        if method == "mapped":
            return "medium_repartition.mapped", [*common, "--windows", 6, 6, "--windows", 7, 8,
                "--windows", 8, 8, "--steps", retry_step, .052, "--mesh", .077 if job_number%2 else .061,
                "--compile-seconds", budget*.40, "--trial-seconds", 44, "--middle-limit", 30], sources
        if method == "join":
            middle = [MIDDLE, *self.args.middle_extra, *self.outputs("middle_profiles.json")[:6]]
            explore = ["--phase-aware", "--exploration-slack", self.args.exploration_slack] if phase_aware else []
            return "medium_autonomous.join", [*common, *explore, "--strict-publication", "--middle-profiles", *middle,
                "--core-step", retry_step, "--width", (20, 18, 19)[job_number%3],
                "--compile-seconds", 0 if self.args.smoke or self.args.pilot or job_number<4 else budget*.45], sources
        if method == "restore":
            consumed = {item for j in self.state["jobs"] if j["method"]=="restore"
                        and j["status"]!="interrupted" for item in j.get("source_paths", [])}
            recent = [p for p in self.outputs("near/*.json") if str(p) not in consumed]
            sources = [str(p) for p in sorted(recent, key=lambda p: read_json(p).get("gap", float("inf")))[:12]]
            return "medium_autonomous.restore", ["--near", *sources], sources
        if method == "budget":
            return "medium_repartition.seam_dp", [*common, "--normalize-core", "--windows", 3, 4,
                "--windows", 4, 5, "--steps", retry_step, .057, "--trial-seconds", 35], sources
        if method == "jump":
            return "medium_repartition.jump", [*common[:common.index("--days")],
                "--archive-seeds", *seeds[:4], "--horizon", self.best.finish+.03, "--limit", 5], sources
        if method == "middle":
            data = read_json(seed)
            path = data["path"]
            cuts = [i for i,(a,b) in enumerate(zip(path,path[1:]))
                    if (a in self.evaluator.high) != (b in self.evaluator.high)]
            prefix = data["transfers"][:cuts[1]]
            end = data["transfers"][cuts[2]-1]
            inp = directory / "polar_input.json"
            atomic_json(inp, {"current": {"legs": prefix, "spend": sum(l[4]>100 for l in prefix)}})
            return "medium_repartition.polar_early", ["--profiles", inp, "--export-middle",
                "--goal", end[2]+end[3]+.12, "--atlas-seconds", budget*.56], sources
        return "medium_repartition.polish", [
            "--trial-seconds", 3 if self.args.smoke else 14, "--archive-seeds", *seeds[:2]], sources

    def launch(self, method, budget):
        num = 1 + max((job["id"] for job in self.state["jobs"]), default=-1)
        while any((self.root / "jobs").glob(f"{num:05d}-*")):
            num += 1
        directory = self.root / "jobs" / f"{num:05d}-{method}"
        retry(lambda: directory.mkdir(parents=True, exist_ok=False))
        module, options, sources = self.plan(method, directory, budget)
        cmd = [sys.executable, "-B", "-m", "medium_autonomous.worker", str(os.getpid()), module,
               "--directory", str(directory), "--seed-record", self.best.path,
               "--seconds", str(budget), *map(str, options)]
        entry = {"id": num, "method": method, "seed": self.best.path, "command": cmd,
                 "directory": str(directory), "status": "running", "source_paths": sources,
                 "parent_strategy": self.args.parent_strategy, "parents": self.pending_parents}
        if method == "atlas":
            entry["target"] = self.pending_target
        self.state["jobs"].append(entry)
        self.save()
        log = retry(lambda: (directory/"worker.log").open("a", encoding="utf-8"))
        env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "MPLCONFIGDIR": str(self.root/"mpl")}
        try:
            child = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, env=env, start_new_session=True)
        except BaseException:
            log.close()
            raise
        entry.update(pid=child.pid, start_fitness=self.best.finish, start_orders=distinct_orders(self.archive))
        self.active[num] = Running(entry, child, log, time.monotonic()+budget+14.)
        self.log(f"Started {num:05d} {method} · pid {child.pid} · seed {self.best.finish:.9f}")

    def harvest(self, key, task, *, interrupted=False):
        directory = Path(task.entry["directory"])
        before = self.best.finish
        orders = distinct_orders(self.archive)
        self.scan(directory, archives=True)
        task.log.close()
        entry = task.entry
        entry.update(status="interrupted" if interrupted else
                     ("done" if task.process.returncode == 0 else "failed"),
                     exit=task.process.returncode)
        stats = self.state["methods"].setdefault(entry["method"], {"runs": 0, "gain": 0., "orders": 0})
        stats["runs"] += 1
        stats["gain"] += entry.get("gain", 0.) + before-self.best.finish
        stats["orders"] += entry.get("orders", 0) + distinct_orders(self.archive)-orders
        # Track the measured phase gap separately from scores of complete tours.
        checkpoint = directory / "checkpoint.json"
        if checkpoint.is_file():
            deficits = self.state.setdefault("measured_join_gaps", {})
            for trial in read_json(checkpoint).get("trials", []):
                gap = trial.get("best_gap")
                if gap is None:
                    continue
                day = str(trial["key"])
                if day not in deficits or gap < deficits[day]["days"]:
                    deficits[day] = {"days": gap, "job": key}
        self.active.pop(key)
        self.log(f"Finished {key:05d} {entry['method']} · {entry['status']} · exit {entry['exit']}")
        self.save()

    @staticmethod
    def signal(task, sig):
        try:
            os.killpg(task.process.pid, sig)
        except ProcessLookupError:
            pass

    def run(self):
        self.started = time.monotonic()
        historical = read_json(DEFICIT)
        prior = next((trial.get("best_gap") for trial in historical["trials"]
                      if trial["key"] == 174.82), None)
        self.log(f"Verified {distinct_orders(self.archive)} distinct orders and {len(self.archive)} timings "
                 f"· incumbent {self.best.finish:.14f} days")
        self.log(f"Historical deadline 174.82 sampled deficit: {prior} days")
        self.save()
        failed = False
        try:
            while not self.interrupted and self.duration() < self.args.seconds:
                now = time.monotonic()
                for key, task in list(self.active.items()):
                    before = self.best.finish
                    orders = distinct_orders(self.archive)
                    self.scan(Path(task.entry["directory"]), archives=False)
                    task.entry["gain"] = task.entry.get("gain", 0.) + before-self.best.finish
                    task.entry["orders"] = task.entry.get("orders", 0) + distinct_orders(self.archive)-orders
                    if task.process.poll() is not None:
                        self.harvest(key, task)
                    elif now >= task.deadline:
                        self.signal(task, signal.SIGTERM if now < task.deadline+5 else signal.SIGKILL)
                if now-self.last_progress >= self.args.progress:
                    self.log(f"Elapsed {self.duration():.0f}s · best {self.best.finish:.11f} · "
                             f"{distinct_orders(self.archive)} valid orders · active "
                             f"{', '.join(task.entry['method'] for task in self.active.values()) or 'idle'}")
                    self.save()
                    self.last_progress = now
                while len(self.active) < self.args.workers:
                    budget = min(self.args.job_seconds, self.args.seconds-self.duration()-1)
                    if budget < 4. or not (method := self.choose()):
                        break
                    self.launch(method, budget)
                if not self.active and (self.args.smoke or self.args.pilot or self.args.seconds-self.duration()<5):
                    break
                time.sleep(.35 if self.args.smoke else 2.)
        except BaseException:
            failed = True
            raise
        finally:
            for task in self.active.values():
                self.signal(task, signal.SIGTERM)
            deadline = time.monotonic()+6
            for key, task in list(self.active.items()):
                try:
                    task.process.wait(timeout=max(.1, deadline-time.monotonic()))
                except subprocess.TimeoutExpired:
                    self.signal(task, signal.SIGKILL)
                    task.process.wait()
                self.harvest(key, task, interrupted=True)
            self.state["status"] = ("failed" if failed else
                                    "interrupted" if self.interrupted else "finished")
            self.save()
            self.log(f"Best {self.best.finish:.14f} days · {self.best.path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--hours", type=float, default=8.)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--job-seconds", type=float, default=420.)
    p.add_argument("--progress", type=float, default=25.)
    p.add_argument("--elites", type=int, default=28)
    p.add_argument("--seed", type=int, default=37173518)
    p.add_argument("--targets", type=float, nargs="+", default=TARGETS)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--pilot", action="store_true", help="Run one bounded crossover and join job")
    p.add_argument("--pilot-days", type=float, nargs="+",
                   help="Use only these measured deadlines in the bounded pilot")
    p.add_argument("--terminal-extra", type=Path, action="append", default=[])
    p.add_argument("--event-extra", type=Path, action="append", default=[])
    p.add_argument("--middle-extra", type=Path, action="append", default=[])
    p.add_argument("--parent-strategy", choices=("legacy", "phase"), default="legacy")
    p.add_argument("--exploration-slack", type=float, default=8.)
    args = p.parse_args()
    if (args.workers<1 or args.elites<1 or
            any(not math.isfinite(x) or x<=0 for x in
                (args.hours, args.progress, args.job_seconds, args.exploration_slack, *args.targets,
                 *(args.pilot_days or ())))):
        p.error("Provide finite positive durations, target days, elite and worker counts")
    if args.pilot_days and not args.pilot:
        p.error("--pilot-days requires --pilot")
    args.seconds = args.hours * 3600.
    if args.pilot:
        args.job_seconds = min(args.job_seconds, 90.)
        args.seconds = min(args.seconds, 195.)
    if args.smoke:
        args.job_seconds = min(args.job_seconds, 12.)
        args.progress = min(args.progress, 3.)
        args.seconds = min(args.seconds, 30.)
    args.run_dir = args.run_dir.expanduser().resolve()
    retry(lambda: args.run_dir.mkdir(parents=True, exist_ok=True))
    with retry(lambda: (args.run_dir/"run.lock").open("a")) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("This run directory is already active")
        if (args.run_dir/"state.json").exists() != args.resume:
            p.error("Use --resume for an existing run, or a new --run-dir for a fresh campaign")
        runner = Runner(args)
        def stop(*_):
            runner.interrupted = True
        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        runner.run()


if __name__ == "__main__":
    main()
