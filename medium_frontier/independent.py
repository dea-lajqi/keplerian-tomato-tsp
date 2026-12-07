"""Construct Medium tours from orbital phase bands without a route seed."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from uuid import uuid4

import numpy as np

from easy_exact_global import make_tables, write_sparse
from main_submission import ROOT, load_evaluator
from medium_autonomous.storage import atomic_json, read_json
from medium_frontier.sampled_corridor import CPP, stage_ids, trace_rows
from medium_global_beam import Geometry, bits


def orbital_bands(geo):
    high = sorted(bits(geo.high), key=lambda n: geo.i[n])
    splits = np.flatnonzero(np.diff(geo.i[high]) > .022) + 1
    sections = np.split(np.asarray(high), splits)
    bands = [tuple(map(int, p)) for p in sections if len(p) > 1]
    if [len(b) for b in bands] != [21, 21, 21]:
        raise ValueError("Expected three large high-shell inclination bands")
    ordered = [tuple(high[:21]), tuple(high[21:50]), tuple(high[50:71]),
               tuple(high[71:100]), tuple(high[100:])]
    lows = [tuple(bits(mask)) for mask in geo.groups]
    return ordered, lows


def phase_order(nodes, phase, reverse, rng, randomize):
    nodes = tuple(sorted(nodes, key=lambda n: phase[n], reverse=reverse))
    if len(nodes) < 2:
        return nodes
    direction = -1. if reverse else 1.
    gaps = [(float((direction * (phase[b] - phase[a])) % (2 * np.pi)), j)
            for j, (a, b) in enumerate(zip(nodes, (*nodes[1:], nodes[0])))]
    index = sorted(gaps, reverse=True)[rng.integers(0, min(4, len(gaps))) if randomize else 0][1] + 1
    return nodes[index:] + nodes[:index]


def independent_orders(udp, geo, number, rng_seed):
    blocks, lows = orbital_bands(geo)
    a, e, _, _, w, nu = udp.tomato_orbital_parameters.T
    period = 2 * np.pi * np.sqrt(a ** 3 / 4.9048695e12) / 86400.
    anomaly = np.arctan2(np.sqrt(1-e*e) * np.sin(nu), e + np.cos(nu))
    initial = w + anomaly - e * np.sin(anomaly)
    rng = np.random.default_rng(rng_seed)
    seen = set()
    for k in range(number):
        reverse = bool(k % 2)
        current = [z[::-1] for z in blocks[::-1]] if reverse else blocks
        low = lows[::-1] if reverse else lows
        phase_start = (initial + 2*np.pi*rng.uniform(0, 6)/period) % (2*np.pi)
        phase_center = (initial + 2*np.pi*rng.uniform(59, 96)/period) % (2*np.pi)
        phase_end = (initial + 2*np.pi*rng.uniform(127, 176)/period) % (2*np.pi)
        style = (k // 2) % 4
        draw = k >= 12
        low_a = phase_order(low[0], phase_start, style in (0, 1), rng, draw)
        low_b = phase_order(low[1], phase_center, style in (0, 2), rng, draw)
        low_c = phase_order(low[2], phase_end, style in (0, 3), rng, draw)
        high_a = phase_order(current[0], phase_start, style in (1, 3), rng, draw)
        high_b = phase_order(current[2], phase_center, style in (1, 2), rng, draw)
        high_c = phase_order(current[4], phase_end, style in (2, 3), rng, draw)
        cut = (0, 3, 7, 10, 14, 18, 21)[(k // 8) % 7]
        if k % 7 in (0, 3):
            split = 4 + (k // 7 % 11)
            if k % 7 == 0:
                route = (*high_a[:split], *low_a, *high_a[split:], *current[1], *high_b[:cut],
                         *low_b, *high_b[cut:], *current[3], *high_c, *low_c)
            else:
                route = (*low_a, *high_a, *current[1], *high_b[:cut], *low_b, *high_b[cut:],
                         *current[3], *high_c[:split], *low_c, *high_c[split:])
        else:
            route = (*low_a, *high_a, *current[1], *high_b[:cut], *low_b, *high_b[cut:],
                     *current[3], *high_c, *low_c)
        if route not in seen:
            seen.add(route)
            yield route


def separator_limits(route, geo, offset):
    """Preserve cut order across the narrow strip interiors."""
    blocks, _ = orbital_bands(geo)
    cuts = []
    for strip in (blocks[1], blocks[3]):
        positions = sorted(route.index(v) for v in strip)
        for k in range(5+offset, len(positions)-3, 8):
            cuts.append(positions[k])
    limits = [181]*181
    last = 0
    for stop in sorted(cuts) + [181]:
        limits[last:stop] = [stop]*(stop-last)
        last = stop
    return limits


def folded_strips(route, geo):
    blocks, _ = orbital_bands(geo)
    stages = stage_ids(route, geo)
    for strip in (blocks[1], blocks[3]):
        membership = set(strip)
        stage = max(set(stages), key=lambda k: sum(z == k and a in membership for z, a in zip(stages, route)))
        positions = [i for i, a in enumerate(route) if a in membership and stages[i] == stage]
        if len(positions) < 18:
            continue
        ascending = geo.i[route[positions[-1]]] > geo.i[route[positions[0]]]
        nodes = sorted((route[i] for i in positions), key=lambda a: geo.i[a], reverse=not ascending)
        for lo, length in ((2, 11), (5, 14), (8, 15), (10, 18)):
            hi = lo+length
            if hi >= len(nodes):
                continue
            core = nodes[lo:hi]
            for folded in ((*core[::2], *core[1::2][::-1]), (*core[1::2], *core[::2][::-1])):
                path = list(route)
                for i, node in zip(positions, [*nodes[:lo], *folded, *nodes[hi:]]):
                    path[i] = node
                yield tuple(path)


def validate(args, rows, method, best, control):
    if len(rows) != 180:
        return best, control
    score = rows[-1][2] + rows[-1][3]
    if score >= min(best, control):
        return best, control
    solution = {"path": [rows[0][0], *(q[1] for q in rows)],
                "dep": [q[2] for q in rows], "tof": [q[3] for q in rows]}
    stamp = uuid4().hex[:10]
    path = args.out / "candidate" / f"{stamp}.json"
    atomic_json(path, {"solution": solution, "search": method})
    result = subprocess.run([sys.executable, "-B", "main.py", "--instance", "medium", "--mode", "validate",
                             "--require-strict", "--solution", str(path)], cwd=ROOT, capture_output=True,
                            text=True, timeout=45)
    if result.returncode:
        print("REJECT", (result.stdout or result.stderr)[:300], flush=True)
        return best, control
    q = json.loads(result.stdout)
    if not q["strict_valid"] or q["fitness"][1:] != [0.] * 4 or q["visited"] != 181 or q["exceptions"] > 5:
        return best, control
    score = q["fitness"][0]
    folder = "records" if score < best else "independent"
    record = args.out / folder / f"{score:.14f}_{stamp}.json"
    record.parent.mkdir(exist_ok=True)
    path.rename(record)
    print("STRICT", folder, score, record, flush=True)
    return min(best, score), min(control, score)


def prepare_bank(args, udp):
    batches = []
    for p in args.bank:
        with np.load(p, allow_pickle=False) as q:
            if q["instance"].item() != "medium" or q["verification"].item() != "passed":
                raise ValueError(f"Unverified or non-Medium bank: {p}")
            batches.append(q["events"])
    data = np.concatenate(batches, axis=0) if len(batches) > 1 else batches[0]
    extras = {}
    for path in args.events:
        for k, rows in read_json(path)["rows"].items():
            key = tuple(map(int, k.split(",")))
            extras.setdefault(key, []).extend((d, f, dv) for a, b, d, f, dv in rows
                                                if (a, b) == key and 0 <= dv <= 600.)
    for path in args.route:
        sol = read_json(path)["solution"]
        for a, b, d, f in zip(sol["path"], sol["path"][1:], sol["dep"], sol["tof"]):
            if not (d >= 0. and f >= udp.min_tof and d+f <= args.deadline):
                continue
            dv = float(udp.compute_transfer(a, b, d, f))
            if 0. <= dv <= udp.dv_threshold_exception:
                extras.setdefault((a, b), []).append((d, f, dv))
    return make_tables(data, extras, 181, udp.dv_threshold, udp.dv_threshold_exception, udp.min_tof,
                       args.deadline, reverse=args.reverse, sparse=True)


def node_prices(epochs, tables, reverse):
    """Favor labels that have already served intrinsically slow vertices."""
    clocks = np.arange(0, len(epochs), 16)
    fastest = np.full((181, len(clocks)), np.inf)
    for (kind, a, _), events in tables.items():
        if kind:
            continue
        index = np.searchsorted(events[:, 0], clocks)
        valid = index < len(events)
        target = events[index[valid], 1].astype(np.intp)
        steps = (epochs[-1-clocks[valid]]-epochs[-1-target] if reverse
                 else epochs[target]-epochs[clocks[valid]])
        fastest[a, valid] = np.minimum(fastest[a, valid], steps)
    return [float(np.quantile(row[row < 5.], .42)) if (row < 5.).any() else 0.
            for row in fastest]


def atlas_jobs(geo, deadline, descending, seed, fine_strips=False, long_strips=False, clocks=None,
               exit_atlas=False, seam_nodes=()):
    blocks, lows = orbital_bands(geo)
    windows = [(0, 36), (12, 82), (43, 115), (67, 155), (104, 176),
               (0, 18), (43, 112), (112, 176)]
    if descending:
        windows = windows[:5][::-1] + windows[5:][::-1]
    tags = {n: i for i, group in enumerate((*blocks, *lows)) for n in group}
    tasks = []
    for a in range(181):
        for b in range(181):
            if a == b:
                continue
            i, j = tags[a], tags[b]
            floor = geo.floor[a, b]
            low_a, low_b = i >= 5, j >= 5
            if (fine_strips or long_strips) and (low_a or low_b or not ({i, j} & {1, 3})):
                continue
            if floor <= 100.:
                if low_a or low_b:
                    grid = (1, 47, 8, 2, 100)
                elif abs(i-j) <= 1:
                    grid = (2, 246, 12, 4, 100)
                else:
                    continue
            elif low_a != low_b and floor <= 515.:
                if abs(geo.i[a] - geo.i[b]) > .54:
                    continue
                grid = (20, 177, 8, 4, 600)
            elif not low_a and not low_b and floor <= 565. and abs(i-j) <= 1:
                grid = (2, 106, 24, 4, 600)
            elif low_a and low_b and i == j and floor <= 565.:
                grid = (1, 41, 16, 2, 600)
            else:
                continue
            if fine_strips:
                grid = (1, 238, 4, 2, 100) if grid[-1] == 100 else (1, 103, 6, 2, 600)
            if long_strips:
                if grid[-1] != 100:
                    continue
                grid = (226, 490, 6, 4, 100)
            x, y = windows[i], windows[j]
            lo, hi = max(0, max(x[0], y[0])-5), min(deadline, min(x[1], y[1])+5)
            if exit_atlas:
                if (i < 2 or j < 2 or i in (5, 6) or j in (5, 6) or
                        not ({i, j} & {3, 4, 7})):
                    continue
                if low_a and low_b:
                    lo, hi, grid = 132., min(deadline, 154.), (1, 61, 4, 1, 100)
                elif low_a or low_b:
                    lo, hi, grid = 130., min(deadline, 154.), (16, 156, 4, 2, 600)
                else:
                    anchor = min(clocks[a], clocks[b])
                    lo, hi = max(67., anchor-22.), min(deadline, anchor+3.)
                    grid = (1, 520, 4, 2, 100) if grid[-1] == 100 else (1, 119, 5, 2, 600)
                if seam_nodes:
                    if not (a in seam_nodes or b in seam_nodes) or low_a or low_b:
                        continue
                    lo, hi = max(97., lo), min(129., hi)
                    grid = (1, 487, 1, 1, 100) if grid[-1] == 100 else (1, 119, 2, 1, 600)
            elif clocks is not None:
                if grid[-1] != 100 or low_a or low_b or not ({i, j} & {1, 3}):
                    continue
                # Cover substantially earlier receiver clocks around each strip,
                # including shorter and multi-revolution transfers in one grid.
                anchor = min(clocks[a], clocks[b])
                lo, hi = max(0, anchor-20.), min(deadline, anchor+5.)
                grid = (1, 490, 4, 2, 100)
            if hi-lo < .5:
                continue
            tasks.append((a, b, int(lo*64), int(hi*64), *grid))
    rng = np.random.default_rng(seed)
    rng.shuffle(tasks)
    # Global coverage of mandatory transfers takes priority over optional exceptions.
    tasks.sort(key=lambda q: int(q[-1] == 600 and (tags[q[0]] >= 5) == (tags[q[1]] >= 5)))
    return tasks


def generate_atlas(args):
    started = time.monotonic()
    u = load_evaluator("medium")
    g = Geometry(u.tomato_orbital_parameters)
    args.out.mkdir(parents=True, exist_ok=False)
    prefix = Path(sys.prefix)
    binary = args.out / "phase-atlas"
    src = Path(__file__).with_name("phase_atlas.cpp")
    headers = prefix/"include"/"keplerian_toolbox"
    declaration = (headers/"lambert_problem.hpp").read_text()
    constants = (headers/"astro_constants.hpp").read_text()
    array_alias = re.search(r"typedef std::array<double, 3> array3D;", constants)
    if not array_alias:
        raise RuntimeError("Unexpected PyKEP Lambert array type")
    # Keep the complete installed class declaration and remove dependencies
    # needed only for default arguments and unused serialization templates.
    declaration = declaration.replace(
        "#include <keplerian_toolbox/astro_constants.hpp>",
        "#include <array>\n#include <ostream>\nnamespace kep_toolbox { "+array_alias[0]+" }")
    declaration = declaration.replace(
        "#include <keplerian_toolbox/serialization.hpp>", "namespace boost::serialization { class access; }")
    declaration = declaration.replace("boost::math::constants::pi<double>() / 2", "1.5707963267948966")
    (args.out/"lambert_interface.hpp").write_text(declaration)
    subprocess.run(["g++", "-O3", "-std=c++17", "-fopenmp", "-I"+str(prefix/"include"), "-I"+str(args.out),
                    str(src), "-L"+str(prefix/"lib"), "-Wl,-rpath,"+str(prefix/"lib"),
                    "-lkeplerian_toolbox", "-o", str(binary)], check=True, timeout=45)
    horizon = int(args.deadline*64)
    ephemerides = args.out / "states.bin"
    with ephemerides.open("xb") as f:
        times = np.arange(horizon+1)/64
        for target in u.tomatoes:
            np.asarray([target.eph(t) for t in times], dtype="<f8").tofile(f)
    clocks = None
    if args.atlas_route:
        sol = read_json(args.atlas_route)["solution"]
        clocks = dict(zip(sol["path"], [*sol["dep"], args.deadline]))
    if args.exit_atlas and clocks is None:
        raise ValueError("--exit-atlas requires --atlas-route")
    tasks = atlas_jobs(g, args.deadline, args.reverse, args.rng,
                       args.fine_strips, args.long_strips, clocks, args.exit_atlas, set(args.seam_nodes))
    if args.limit_tasks:
        tasks = tasks[:args.limit_tasks]
    job_path, event_path = args.out / "jobs.txt", args.out / "raw.bin"
    np.savetxt(job_path, tasks, fmt="%d")
    remain = max(1., args.seconds - (time.monotonic()-started))
    print("ATLAS start", len(tasks), "tasks", round(remain, 2), "seconds", args.workers, "workers", flush=True)
    subprocess.run([str(binary), str(ephemerides), str(job_path), str(event_path), str(horizon), str(remain)],
                   env={**os.environ, "OMP_NUM_THREADS": str(args.workers)}, check=True, timeout=remain+20)
    rows = np.fromfile(event_path, dtype="<f8").reshape(-1, 5)
    if not len(rows):
        raise RuntimeError("No sampled events")
    order = np.lexsort((rows[:, 4], rows[:, 3], rows[:, 2], rows[:, 1], rows[:, 0]))
    rows = rows[order]
    keep = np.r_[True, np.any(rows[1:, :4] != rows[:-1, :4], axis=1)]
    rows = rows[keep]
    rng = np.random.default_rng(args.rng)
    sample = rows[rng.choice(len(rows), min(512, len(rows)), replace=False)]
    mismatches = []
    for a,b,d,f,dv in sample:
        actual = float(u.compute_transfer(int(a), int(b), d, f))
        if abs(actual-dv) > 2e-7 or (actual>100.) != (dv>100.) or actual>600.:
            mismatches.append((int(a), int(b), d, f, dv, actual))
    if mismatches:
        raise RuntimeError(f"Native/ESA validation mismatch: {mismatches[:5]}")
    np.savez_compressed(args.out / "events.npz", schema="independent-phase-atlas",
                        instance="medium", verification="passed", events=rows)
    print("ATLAS verified", len(sample), "events; published", len(rows), "unique events",
          "seconds", time.monotonic()-started, flush=True)


def main(args):
    started = time.monotonic()
    stop = started + args.seconds
    u = load_evaluator("medium")
    g = Geometry(u.tomato_orbital_parameters)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in args.route:
        route = read_json(path)["solution"]["path"]
        if sorted(route) != list(range(181)):
            raise ValueError(f"Expected all targets in search route {path}")
        rows.append(tuple(route))
    if args.folds:
        rows = [variant for route in rows for variant in folded_strips(route, g)]
    for witness in args.witnesses:
        for entry in read_json(witness)[:args.witness_count]:
            legs = entry["legs"]
            if not legs:
                continue
            prefix = [legs[0][0], *(r[1] for r in legs)]
            if entry["trial"]["reverse"]:
                prefix.reverse()
            taken = set(prefix)
            reference = entry["reference"][::-1] if entry["trial"]["reverse"] else entry["reference"]
            route = (*prefix, *(a for a in reference if a not in taken))
            rows.append(route[::-1] if entry["trial"]["reverse"] else route)
    if not args.route_only:
        rows.extend(independent_orders(u, g, args.trials, args.rng))
    rows = list(dict.fromkeys(rows))
    # A complete reported witness must have four zero official residuals.
    ending = "if (spent + remaining_gates > B) continue;"
    code = CPP.replace(ending, ending + "\n                        if (depth == N-1 && spent != B) continue;")
    if code == CPP:
        raise RuntimeError("Unexpected corridor exception guard")
    code = code.replace("uint8_t spent;", "uint8_t spent;\n    float credit;")
    code = code.replace("for (auto& x : movable) cin >> x;",
                        "for (auto& x : movable) cin >> x;\n"
                        "        array<float, N> prices;\n        for (auto& x : prices) cin >> x;")
    code = code.replace("uint16_t(reference[k]), 0});", "uint16_t(reference[k]), 0, prices[reference[k]]});")
    code = code.replace("uint16_t(b), uint8_t(spent)});", "uint16_t(b), uint8_t(spent), s.credit+prices[b]});")
    code = code.replace("+ .12 * s.spent;", "+ .12 * s.spent - s.credit;")
    if args.leaf_bound:
        # With no in-stage exceptions left, a path from the current node
        # can have at most one other degree-one vertex.
        code = code.replace("bool stranded = false;", "bool stranded = false;\n                        int leaves = 0;")
        code = code.replace("if (!degree) {", "if (!degree || (degree == 1 && ++leaves > 1)) {")
    if args.focus_depth:
        focus = args.focus_depth
        if args.reverse:
            focus = 181-focus
        code = code.replace("if (next.size() > size_t(beam)) {",
                            f"int layer_beam = {'depth >' if not args.reverse else 'depth <'} {focus}"
                            " ? beam : max(1200, beam/4);\n"
                            "            if (next.size() > size_t(layer_beam)) {")
        code = code.replace("next.begin() + beam, next.end(), less",
                            "next.begin() + layer_beam, next.end(), less")
        code = code.replace("next.resize(beam);", "next.resize(layer_beam);")
    compile_id = hashlib.sha256(code.encode()).hexdigest()[:12]
    cpp = args.out / f"phase-{compile_id}.cpp"
    exe = args.out / f"phase-{compile_id}"
    cpp.write_text(code)
    subprocess.run(["g++", "-O3", "-std=c++17", str(cpp), "-o", str(exe)], check=True, timeout=45)
    epochs, table, groups = prepare_bank(args, u)
    prices = np.asarray(node_prices(epochs, table, args.reverse))*args.price if args.price else np.zeros(181)
    lookup, times = args.out / "lookup.bin", args.out / "epochs.bin"
    write_sparse(table, lookup, 181)
    (args.deadline-epochs[::-1] if args.reverse else epochs).astype("<f8").tofile(times)
    del table
    print("INDEPENDENT", len(rows), "candidate templates", "reverse", args.reverse, "pair tables", len(groups),
          "setup seconds", round(time.monotonic() - started, 2), flush=True)
    best, control, deepest = args.benchmark, float("inf"), 0
    trials = []
    top = []
    with subprocess.Popen([str(exe), str(lookup), str(times), str(len(epochs))],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as process:
        for i, route in enumerate(rows):
            left = stop - time.monotonic()
            if left <= 1.:
                break
            order = route[::-1] if args.reverse else route
            stages = stage_ids(order, g)
            limits = separator_limits(order, g, i%3) if args.separators else [181]*181
            first, last = args.exception_window
            source, sink = args.exception_edge
            if args.reverse:
                first, last = 179-last, 179-first
                source, sink = sink, source
            print(i, args.width, args.beam, min(left, args.trial_seconds), args.bias, first, last, source, sink,
                  *order, *stages, *limits, *prices, file=process.stdin, flush=True)
            line = process.stdout.readline().split()
            keys = process.stdout.readline().split()
            if len(line) != 8 or not keys or keys[0] != "TRACE":
                raise RuntimeError("Unexpected corridor program response")
            labels = [tuple(map(int, item.split(","))) for item in keys[2:]]
            visited, arrival, queries, generated, seconds, reason = line[2:]
            meta = {"i": i, "depth": int(visited), "clock": float(arrival), "queries": int(queries),
                    "generated": int(generated), "seconds": float(seconds), "reason": reason,
                    "reverse": args.reverse, "required_crossings": stages[-1]}
            trials.append(meta)
            if int(visited) >= deepest or i < 3:
                if int(visited) > deepest or i < 3 or i % 20 == 0:
                    print("CONSTRUCTION", json.dumps(meta), flush=True)
                deepest = max(deepest, int(visited))
            if len(top) < 20 or int(visited) >= top[-1]["trial"]["depth"]:
                legs = trace_rows(u, labels, groups, len(epochs), args.reverse)
                meta["flight"] = sum(r[3] for r in legs)
                top.append({"trial": meta, "reference": route, "legs": legs})
                top.sort(key=lambda q: (-q["trial"]["depth"], q["trial"]["clock"]))
                top = top[:20]
                if int(visited) == 181:
                    best, control = validate(args, legs, meta, best, control)
        process.stdin.close()
        process.wait(timeout=15)
    atomic_json(args.out / "summary.json", {"best": best, "best_constructed": control if control != float("inf") else None,
                                           "deepest": deepest, "trials": trials, "seconds": time.monotonic()-started})
    atomic_json(args.out / "witnesses.json", top)
    print("FINISHED", best, control, deepest, "trials", len(trials), "seconds", time.monotonic()-started, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, action="append", default=[])
    p.add_argument("--events", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=120.)
    p.add_argument("--deadline", type=float, default=175.)
    p.add_argument("--width", type=int, choices=range(3, 25), default=16)
    p.add_argument("--beam", type=int, default=2200)
    p.add_argument("--bias", type=float, default=.12)
    p.add_argument("--rng", type=int, default=72913)
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--separators", action="store_true")
    p.add_argument("--route", type=Path, action="append", default=[])
    p.add_argument("--witnesses", type=Path, action="append", default=[])
    p.add_argument("--witness-count", type=int, default=4)
    p.add_argument("--focus-depth", type=int)
    p.add_argument("--leaf-bound", action="store_true")
    p.add_argument("--trial-seconds", type=float, default=8.)
    p.add_argument("--route-only", action="store_true")
    p.add_argument("--folds", action="store_true")
    p.add_argument("--exception-window", nargs=2, type=int, default=(0, 179))
    p.add_argument("--exception-edge", nargs=2, type=int, default=(-1, -1))
    p.add_argument("--benchmark", type=float, default=171.92)
    p.add_argument("--price", type=float, default=0.)
    p.add_argument("--generate-atlas", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    p.add_argument("--limit-tasks", type=int, default=0)
    p.add_argument("--fine-strips", action="store_true")
    p.add_argument("--long-strips", action="store_true")
    p.add_argument("--atlas-route", type=Path)
    p.add_argument("--exit-atlas", action="store_true")
    p.add_argument("--seam-nodes", type=int, nargs="+", default=[])
    options = p.parse_args()
    if options.generate_atlas:
        generate_atlas(options)
    elif options.bank:
        main(options)
    else:
        p.error("construction requires --bank")
