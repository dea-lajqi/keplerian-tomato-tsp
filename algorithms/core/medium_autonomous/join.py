"""Save measured deadline seams for coordinated feasibility restoration."""
from hashlib import sha256
from pathlib import Path

from medium_autonomous.storage import atomic_json
from medium_autonomous.inputs import timing_distance
from medium_repartition.head import Head, parser
from medium_repartition.search import add_phase_arguments
from pareto_easy import arrival


class Join(Head):
    def __init__(self, args):
        super().__init__(args)
        self.near = {}
        self.phases = {}

    def extra_prefixes(self, left, visited):
        if not self.phase_aware:
            return ()
        candidates = []
        anchors = [tuple(self.legs[:left])]
        for _, legs in self.sources[1:]:
            prefix = legs[:left]
            if ({prefix[0][0], *(row[1] for row in prefix)} != visited
                    or sum(row[-1] > self.normal for row in prefix) != 2):
                continue
            if any(prefix[-1][1] == old[-1][1] and
                   abs(arrival(prefix[-1])-arrival(old[-1])) < .12 for old in anchors):
                continue
            anchors.append(prefix)
            candidates.append(prefix)
            if len(candidates) == 6:
                break
        self.count["archive_phase_prefixes"] += len(candidates)
        return candidates

    def report_gap(self, legs, deadline, gap, seam, latest):
        if gap > 2.:
            return
        solution = self.build(legs)
        key = sha256(bytes(solution["path"])).hexdigest()[:20]
        rank = (gap, deadline)
        phase = None
        if self.phase_aware:
            clock, angle, exceptions = self.timing(legs)
            phase = ((*clock, arrival(legs[seam]), latest), angle, exceptions)
            siblings = [k for k in self.near if k.startswith(key)]
            equivalent = next((k for k in siblings if timing_distance(self.phases[k], phase) < 1.), None)
            if equivalent is not None:
                key = equivalent
            elif len(siblings) >= 3:
                key = max(siblings, key=self.near.get)
            else:
                key += "_" + sha256(repr((seam, phase)).encode()).hexdigest()[:12]
        if key in self.near and self.near[key] <= rank:
            return
        if key not in self.near and len(self.near) >= self.args.near_count:
            worst = max(self.near, key=self.near.get)
            if self.near[worst] <= rank:
                return
            self.near.pop(worst)
            self.phases.pop(worst, None)
        self.near[key] = rank
        if phase is not None:
            self.phases[key] = phase
        atomic_json(self.args.directory / "near" / f"{key}.json", {
            "solution": solution, "gap": gap, "deadline": deadline,
            "seam": seam, "latest": latest, "edge": legs[seam][:2],
            **({"timing_features": phase} if phase is not None else {}),
        })


if __name__ == "__main__":
    p = parser()
    add_phase_arguments(p)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--middle-profiles", type=Path, nargs="*", default=())
    p.add_argument("--compile-seconds", type=float, default=225.)
    p.add_argument("--core-step", type=float, default=.0325)
    p.add_argument("--near-count", type=int, default=12)
    p.set_defaults(max_flight=8.)
    Join(p.parse_args()).run()
