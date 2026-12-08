"""Inspect and preserve the local Medium search inputs."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby, pairwise, zip_longest
from math import pi, sqrt
from pathlib import Path

from main_submission import audit, candidate_schedule, decode
from medium_autonomous.storage import atomic_json, read_json, retry
from medium_overnight.validation import EVALUATOR_REL, official_udp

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
PACKAGED = ROOT.parent.parent / "solutions/medium.json"
MU = 4.9048695e12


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
    clocks: tuple[float, ...] = ()
    phases: tuple[float, ...] = ()
    exceptions: tuple = ()
    timing: str = ""


def periods(udp):
    return tuple(2 * pi * sqrt(float(row[0]) ** 3 / MU) / 86400
                 for row in udp.tomato_orbital_parameters)


def timing_features(legs, high, orbital_periods, normal=100.):
    clocks, phases, exceptions = [], [], []
    for a, b, departure, tof, dv in legs:
        if (a in high) != (b in high):
            arrival = departure + tof
            clocks.extend((departure, arrival))
            phases.extend(((departure / orbital_periods[a]) % 1, (arrival / orbital_periods[b]) % 1))
        if dv > normal:
            exceptions.append((a, b))
    return tuple(clocks), tuple(phases), tuple(exceptions)


def timing_distance(first, second):
    c1, p1, e1 = first
    c2, p2, e2 = second
    clock = max((abs(a-b) for a, b in zip(c1, c2)), default=0.)
    phase = max((min(abs(a-b), 1-abs(a-b)) for a, b in zip(p1, p2)), default=0.)
    return max(clock / .25, phase / .20, float(e1 != e2))


def timing_of(tour):
    return tour.clocks, tour.phases, tour.exceptions


def retain(archive, tour, limit=3):
    """Keep the fastest schedule plus separated phase representatives per order."""
    key = tour.order + ":"
    other_keys = [k for k in archive if k == tour.order or k.startswith(key)]
    other = [archive[k] for k in other_keys]
    if any(t.timing == tour.timing and t.finish <= tour.finish for t in other):
        return False
    options = sorted([*other, tour], key=lambda t: (t.finish, t.flight, t.timing))
    chosen = [options.pop(0)]
    while options and len(chosen) < limit:
        options = [t for t in options if min(timing_distance(timing_of(t), timing_of(s))
                                             for s in chosen) >= 1.]
        if not options:
            break
        candidate = max(options, key=lambda t: (min(timing_distance(timing_of(t), timing_of(s))
                                                    for s in chosen), -t.finish))
        options.remove(candidate)
        chosen.append(candidate)
    if tour not in chosen:
        return False
    for k in other_keys:
        archive.pop(k)
    archive[tour.order] = chosen[0]
    for candidate in chosen[1:]:
        archive[key+candidate.timing] = candidate
    return True


class Evaluator:
    def __init__(self):
        for name, expected in ((EVALUATOR_REL, EVALUATOR_HASH), (INSTANCE, INSTANCE_HASH)):
            if checksum(ROOT / name) != expected:
                raise ValueError(f"Checksum mismatch for official Medium file {name}")
        self.udp = official_udp(ROOT)
        self.high = {i for i, row in enumerate(self.udp.tomato_orbital_parameters) if row[0] > 8e6}
        self.periods = periods(self.udp)

    def evaluate(self, path, *, normalized=None):
        data = read_json(path)
        original = decode(data, self.udp.n_tomatoes)
        sol = candidate_schedule(original) if normalized is not None else original
        if sol is None:
            raise ValueError("Chronology exceeds the roundoff repair budget")
        report, impulses = audit(self.udp, sol)
        if not report["strict_valid"]:
            raise ValueError(f"Strict ESA replay failed: {report}")
        fitness = report["fitness"]
        legs = [(*edge, d, f, v) for edge, d, f, v in
                zip(pairwise(sol["path"]), sol["dep"], sol["tof"], impulses)]
        order = sha256(bytes(sol["path"])).hexdigest()
        timing = sha256(repr((sol["dep"], sol["tof"])).encode()).hexdigest()
        if sol != original:
            source = path
            path = normalized / f"{order[:16]}_{timing[:16]}.json"
            data = {"path": sol["path"], "solution": sol, "transfers": legs,
                    "arrival_day": fitness[0], "validation": report, "normalized_from": str(source)}
            if not path.exists():
                atomic_json(path, data)
        parts = [tuple(nodes) for _, nodes in groupby(sol["path"], self.high.__contains__)]
        members = tuple(sorted(parts[1])) if len(parts) == 5 and sol["path"][0] not in self.high else ()
        clocks, phases, exceptions = timing_features(legs, self.high, self.periods, self.udp.dv_threshold)
        tour = Tour(order, str(path), fitness[0], sum(sol["tof"]), members,
                    frozenset(pairwise(sol["path"])), clocks, phases, exceptions, timing)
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
    best, _, _, _ = evaluator.evaluate(PACKAGED)
    archive = {best.order: best}
    invalid = []
    normalized = 0
    for path in dict.fromkeys((seed, *paths)):
        try:
            tour, _, _, _ = evaluator.evaluate(path, normalized=directory / "parents")
        except ValueError as error:
            invalid.append([str(path), str(error)])
            continue
        normalized += tour.path != str(path)
        retain(archive, tour)
    best = min(archive.values(), key=lambda tour: (tour.finish, tour.flight, tour.path))
    atomic_json(directory / "inputs.json", {
        "official_sha256": {EVALUATOR_REL: EVALUATOR_HASH, INSTANCE: INSTANCE_HASH},
        "required": {str(path): checksum(path) for path in dict.fromkeys([PACKAGED, seed, *required])},
        "incumbent": {"fitness": best.finish, "path": best.path},
        "archive_inputs": [str(path) for path in paths],
        "verified_distinct_orders": distinct_orders(archive), "retained_timings": len(archive),
        "roundoff_normalized": normalized, "rejected": invalid,
    })
    return best, archive


def elite(archive, reference, count):
    """Round-robin across partition representatives, fast tours and low-flight tours."""
    pool = [tour for key, tour in archive.items()
            if key == tour.order and tour.members and tour.order != reference.order]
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


def distinct_orders(archive):
    return len({tour.order for tour in archive.values()})


def structural_distance(a, b):
    return len(a.edges.symmetric_difference(b.edges)) / 2


def diverse_parents(archive, reference, count, slack):
    """Farthest-first orders within a quality band, then separated timing witnesses."""
    pool = [t for key, t in archive.items() if key == t.order and t.members
            and t.order != reference.order and t.finish <= reference.finish + slack]
    chosen = []
    orders = {reference.order: reference}
    variant_slots = count // 4
    distance = {t.order: structural_distance(t, reference) for t in pool}
    # Include a fast non-incumbent as a quality anchor, then maximize minimum
    # directed-edge distance to the full set already selected.
    while pool and len(chosen) < count - variant_slots:
        if not chosen:
            pick = min(pool, key=lambda t: (t.finish, t.order))
        else:
            pick = max(pool, key=lambda t: (distance[t.order], -t.finish, t.order))
        chosen.append(pick)
        orders[pick.order] = pick
        pool.remove(pick)
        for candidate in pool:
            distance[candidate.order] = min(distance[candidate.order], structural_distance(candidate, pick))
    variants = [t for key, t in archive.items() if key != t.order and t.members
                and t.finish <= reference.finish + slack and t.order in archive]
    while variants and len(chosen) < count:
        def novelty(t):
            representative = orders.get(t.order, archive[t.order])
            return min(timing_distance(timing_of(t), timing_of(s))
                       for s in (representative, *[p for p in chosen if p.order == t.order]))
        eligible = [t for t in variants if t.order in orders or len(chosen)+2 <= count]
        if not eligible:
            break
        pick = max(eligible, key=lambda t: (t.order in orders, distance.get(t.order, 0.),
                                             novelty(t), -t.finish, t.timing))
        variants.remove(pick)
        if novelty(pick) < 1.:
            continue
        if pick.order not in orders:
            original = archive[pick.order]
            chosen.append(original)
            orders[pick.order] = original
            pool.remove(original)
            for candidate in pool:
                distance[candidate.order] = min(distance[candidate.order],
                                                structural_distance(candidate, original))
        chosen.append(pick)
    while pool and len(chosen) < count:
        pick = max(pool, key=lambda t: (distance[t.order], -t.finish, t.order))
        chosen.append(pick)
        pool.remove(pick)
        for candidate in pool:
            distance[candidate.order] = min(distance[candidate.order], structural_distance(candidate, pick))
    return [t.path for t in chosen]


def parent_metrics(archive, paths, reference):
    by_path = {tour.path: tour for tour in archive.values()}
    parents = [by_path[path] for path in paths]
    unique = list({t.order: t for t in (reference, *parents)}.values())
    pairs = [structural_distance(a, b) for i, a in enumerate(unique) for b in unique[i+1:]]
    nearest = [min(structural_distance(a, b) for b in unique if a.order != b.order)
               for a in unique] if len(unique) > 1 else []
    timing_pairs = [(a, b) for i, a in enumerate((reference, *parents))
                    for b in (reference, *parents)[i+1:] if a.order == b.order]
    return {"parents": len(parents), "orders": len({p.order for p in parents}),
            "mean_pairwise_edges": sum(pairs) / len(pairs) if pairs else 0.,
            "min_pairwise_edges": min(pairs, default=0.),
            "mean_nearest_edges": sum(nearest) / len(nearest) if nearest else 0.,
            "same_order_pairs": len(timing_pairs),
            "max_same_order_clock_days": max((abs(x-y) for a, b in timing_pairs
                                               for x, y in zip(a.clocks, b.clocks)), default=0.),
            "max_same_order_phase_turns": max((min(abs(x-y), 1-abs(x-y)) for a, b in timing_pairs
                                                for x, y in zip(a.phases, b.phases)), default=0.),
            "max_finish_slack": max((p.finish-reference.finish for p in parents), default=0.)}
