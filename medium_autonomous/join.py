"""Save measured deadline seams for coordinated feasibility restoration."""
from hashlib import sha256
from pathlib import Path

from medium_autonomous.storage import atomic_json
from medium_repartition.head import Head, parser


class Join(Head):
    def __init__(self, args):
        super().__init__(args)
        self.near = {}

    def report_gap(self, legs, deadline, gap, seam, latest):
        if gap > 2.:
            return
        solution = self.build(legs)
        key = sha256(bytes(solution["path"])).hexdigest()[:20]
        rank = (gap, deadline)
        if key in self.near and self.near[key] <= rank:
            return
        if key not in self.near and len(self.near) >= self.args.near_count:
            worst = max(self.near, key=self.near.get)
            if self.near[worst] <= rank:
                return
            self.near.pop(worst)
        self.near[key] = rank
        atomic_json(self.args.directory / "near" / f"{key}.json", {
            "solution": solution, "gap": gap, "deadline": deadline,
            "seam": seam, "latest": latest, "edge": legs[seam][:2],
        })


if __name__ == "__main__":
    p = parser()
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--middle-profiles", type=Path, nargs="*", default=())
    p.add_argument("--compile-seconds", type=float, default=225.)
    p.add_argument("--core-step", type=float, default=.0325)
    p.add_argument("--near-count", type=int, default=12)
    p.set_defaults(max_flight=8.)
    Join(p.parse_args()).run()
