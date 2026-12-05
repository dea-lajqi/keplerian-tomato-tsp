"""Inspect and preserve the local Medium search inputs."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby, pairwise, zip_longest
from pathlib import Path

from medium_autonomous.storage import atomic_json, read_json, retry
from medium_overnight.validation import EVALUATOR_REL, official_udp, to_solution, verify

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / "results/esa/medium_repartition"
SMOKE = ROOT / "results/esa/medium_autonomous/smoke_validation"
EVALUATOR_HASH = "a795c00ccc3457e42c6d8157b683577b59dc053e667cbcb134c1f6adc295c1c3"
INSTANCE = "data/spoc4/kttsp/problems/medium.kttsp"
INSTANCE_HASH = "8601c11daaff300c91a1345c2aae6a9140ec034a9812439576ce17406f91ddec"
TERMINALS = [PREVIOUS / tail for tail in ("under175", "early_177", "early_179")]
BANKS = [PREVIOUS / name / "events.json" for name in
         ("early_177", "coupled_175", "high_head", "mapped_clusters",
          "mapped_early", "target_175_fine", "endpoint_181")]
TERMINAL_ATLAS = PREVIOUS / "early_177/events.json"
MIDDLE = PREVIOUS / "middle_subsets/middle_profiles.json"
DEFICIT = PREVIOUS / "target_175_fine/checkpoint.json"
SUMMARY = PREVIOUS / "results_summary.json"
CONTROL_TERMINAL = ROOT / "results/esa/medium_deadline180/bidirectional_dense/terminal_180.0.json"


def checksum(path):
    return sha256(retry(path.read_bytes)).hexdigest()


@dataclass(frozen=True)
class Tour:
    order: str
    path: str
    finish: float
    flight: float
    members: tuple[int, ...]
    edges: frozenset


class Evaluator:
    def __init__(self):
        for name, expected in ((EVALUATOR_REL, EVALUATOR_HASH), (INSTANCE, INSTANCE_HASH)):
            if checksum(ROOT / name) != expected:
                raise ValueError(f"Checksum mismatch for official Medium file {name}")
        self.udp = official_udp(ROOT)
        self.high = {i for i, row in enumerate(self.udp.tomato_orbital_parameters) if row[0] > 8e6}

    def evaluate(self, path):
        data = read_json(path)
        sol = to_solution(data)
        fitness = verify(self.udp, sol)
        impulses = [float(self.udp.compute_transfer(a, b, d, f)) for (a, b), d, f in
                    zip(pairwise(sol["path"]), sol["dep"], sol["tof"])]
        if max(impulses) > self.udp.dv_threshold_exception:
            raise ValueError("Schedule exceeds the hard 600 m/s cap")
        parts = [tuple(nodes) for _, nodes in groupby(sol["path"], self.high.__contains__)]
        members = tuple(sorted(parts[1])) if len(parts) == 5 and sol["path"][0] not in self.high else ()
        tour = Tour(sha256(bytes(sol["path"])).hexdigest(), str(path), fitness[0], sum(sol["tof"]),
                    members, frozenset(pairwise(sol["path"])))
        return tour, data, fitness, max(impulses)


def discover_inputs():
    required = [SUMMARY, MIDDLE, DEFICIT, CONTROL_TERMINAL, *BANKS,
                *(d / name for d, name in zip(TERMINALS, ("terminal_174.99.json",
                    "terminal_175.4.json", "terminal_177.5.json")))]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required local Medium input is missing: {path}")
    summary = read_json(SUMMARY)
    seed = ROOT / summary["best_path"]
    candidates = sorted({path for folder in (PREVIOUS, SMOKE)
                         for pattern in ("feasible/*.json", "records/*.json")
                         for path in folder.rglob(pattern)})
    return seed, candidates, required


def bootstrap(directory, evaluator):
    seed, paths, required = discover_inputs()
    best, _, _, _ = evaluator.evaluate(seed)
    archive = {best.order: best}
    invalid = []
    for path in paths:
        try:
            tour, _, _, _ = evaluator.evaluate(path)
        except ValueError as error:
            invalid.append([str(path), str(error)])
            continue
        old = archive.get(tour.order)
        if old is None or (tour.finish, tour.flight) < (old.finish, old.flight):
            archive[tour.order] = tour
    best = min(archive.values(), key=lambda tour: (tour.finish, tour.flight, tour.path))
    expected = read_json(SUMMARY)["unique_archived_orders"]
    if len(archive) < expected:
        raise ValueError(f"Only {len(archive)} strict distinct orders available, expected at least {expected}")
    atomic_json(directory / "inputs.json", {
        "official_sha256": {EVALUATOR_REL: EVALUATOR_HASH, INSTANCE: INSTANCE_HASH},
        "required": {str(path): checksum(path) for path in dict.fromkeys([seed, Path(best.path), *required])},
        "incumbent": {"fitness": best.finish, "path": best.path},
        "archive_inputs": [str(path) for path in paths],
        "verified_distinct_orders": len(archive), "rejected": invalid,
    })
    return best, archive


def elite(archive, reference, count):
    """Round-robin across partition representatives, fast tours and low-flight tours."""
    pool = [tour for tour in archive.values() if tour.members and tour.order != reference.order]
    fast = sorted(pool, key=lambda tour: (tour.finish, tour.flight))
    partitions = {}
    for tour in fast:
        partitions.setdefault(tour.members, tour)
    groups = [fast, list(partitions.values()),
              sorted(pool, key=lambda tour: (tour.flight, tour.finish)),
              sorted((tour for tour in pool if tour.finish <= reference.finish + 12.),
                     key=lambda tour: (-len(reference.edges - tour.edges), tour.finish))]
    selected = {}
    for batch in zip_longest(*groups):
        for tour in batch:
            if tour:
                selected[tour.order] = tour.path
            if len(selected) >= count:
                return list(selected.values())
    return list(selected.values())
