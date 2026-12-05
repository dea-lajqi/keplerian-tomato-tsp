"""Restore chronology and hard ΔV feasibility jointly around a measured seam."""
import argparse
from itertools import pairwise
from pathlib import Path
import time

from main_submission import audit, candidate_schedule, load_evaluator, read_record
from medium_autonomous.storage import read_json
from medium_coupled.run import Paused, solve
from medium_frontier.repair import Repair
from medium_repartition.caps import strict_schedule


class Restore(Repair):
    def run(self):
        inputs = []
        for path in self.args.near:
            data = read_json(path)
            if not {"solution", "gap", "deadline", "seam"} <= data.keys():
                print(f"Skipping diagnostic without a restorable seam: {path}", flush=True)
                continue
            inputs.append((path, data))
        inputs.sort(key=lambda row: (row[1]["gap"], row[1]["deadline"]))
        validator = load_evaluator("medium")
        _, baseline, _ = read_record("medium")
        incumbent = baseline["dep"][-1] + baseline["tof"][-1]
        for path, data in inputs[:16]:
            source = data["solution"]
            flags = [self.udp.compute_transfer(a, b, d, f) > self.normal
                     for (a, b), d, f in zip(pairwise(source["path"]), source["dep"], source["tof"])]
            if sum(flags) > self.udp.n_dv_exception:
                continue
            seam = data["seam"]
            for radius, margin, kick in ((12, 2.8, 0.), (24, 4.8, .15),
                                          (38, 6.4, -.22), (56, 8., .31)):
                if time.monotonic() >= self.stop:
                    break
                start = time.monotonic()
                key = [str(path), radius, margin, kick]
                left = max(0, seam-radius)

                def accept(sol):
                    sol = strict_schedule(self.udp, sol)
                    if sol is None:
                        return False
                    sol = candidate_schedule(sol)
                    if sol is None:
                        return False
                    report, _ = audit(validator, sol)
                    return (report["strict_valid"] and report["fitness"][1:] == [0.] * 4
                            and report["fitness"][0] < incumbent - .0001
                            and self.submit(sol, "autonomous_seam_restore", key))

                try:
                    result, report = self.fit(source, left, 180, margin,
                        min(self.stop, start + 15.), seam=seam, kick=kick,
                        deadline=self.state["best"]-.00012, hard_flags=flags, iterations=260)
                    report["valid"] = accept(result)
                    if report["valid"]:
                        solve(self.udp, result, left, margin, 0., min(self.stop, time.monotonic()+10.),
                              accept, self.count, cap_flags=flags)
                except Paused:
                    report = {"time_cap": True}
                self.state["trials"].append({"key": key, "seconds": time.monotonic()-start,
                                             "gap": data["gap"], **report})
                self.save()
                print(key, report, flush=True)
        self.state["wall_seconds"] = time.monotonic()-self.started
        self.save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--seed-record", type=Path, required=True)
    p.add_argument("--near", type=Path, nargs="+", required=True)
    p.add_argument("--seconds", type=float, required=True)
    p.set_defaults(baseline_record=None)
    Restore(p.parse_args()).run()
