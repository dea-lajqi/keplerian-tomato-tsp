"""Bounded global corridor search over measured Medium transfer events."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import groupby, pairwise, permutations
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

import easy_joint_seams as joint
from easy_exact_global import make_tables, write_sparse
from main_submission import ROOT, audit, decode, load_evaluator, read_record
from medium_autonomous.storage import atomic_json, read_json
from medium_global_beam import Geometry, bits


CPP = r"""
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <vector>
using namespace std;
constexpr int N = 181, B = 5;
constexpr uint32_t missing = UINT32_MAX;
struct Event { uint32_t dep, arr; };
struct Label {
    uint64_t mask;
    uint32_t clock, parent;
    uint16_t head, node;
    uint8_t spent;
};
vector<Event> bank[2][N][N];
vector<double> epochs;
uint32_t find_event(int k, int a, int b, uint32_t clock) {
    const auto& row = bank[k][a][b];
    auto it = lower_bound(row.begin(), row.end(), clock,
                         [](const Event& event, uint32_t t) { return event.dep < t; });
    return it == row.end() ? missing : it->arr;
}
uint64_t key(const Label& s) {
    return (s.mask << 20) | (uint64_t(s.head) << 12) | (uint64_t(s.node) << 4) | s.spent;
}
void add(vector<Label>& next, unordered_map<uint64_t, size_t>& index, Label label) {
    auto p = index.emplace(key(label), next.size());
    if (p.second) next.push_back(label);
    else if (label.clock < next[p.first->second].clock) next[p.first->second] = label;
}
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    ifstream f(argv[1], ios::binary), t(argv[2], ios::binary);
    epochs.resize(stoul(argv[3]));
    for (auto& group : bank) for (auto& source : group) for (auto& row : source) {
        uint32_t count = 0;
        f.read(reinterpret_cast<char*>(&count), 4);
        if (!f || count > epochs.size()) return 3;
        row.resize(count);
        if (count) f.read(reinterpret_cast<char*>(row.data()), count * sizeof(Event));
    }
    t.read(reinterpret_cast<char*>(epochs.data()), epochs.size() * sizeof(double));
    if (!f || !t) return 4;
    int id, width, beam, exception_first, exception_last, exception_source, exception_sink;
    double seconds, bias;
    while (cin >> id >> width >> beam >> seconds >> bias >> exception_first >> exception_last
               >> exception_source >> exception_sink) {
        array<int, N> reference, stage, stage_end, movable;
        for (auto& x : reference) cin >> x;
        for (auto& x : stage) cin >> x;
        for (auto& x : movable) cin >> x;
        for (int i = N - 1; i >= 0; --i)
            stage_end[i] = i + 1 == N || stage[i+1] != stage[i] ? i + 1 : stage_end[i+1];
        int crossing = stage.back();
        auto began = chrono::steady_clock::now();
        auto elapsed = [&]() { return chrono::duration<double>(chrono::steady_clock::now() - began).count(); };
        vector<vector<Label>> history(1);
        for (int k = 0; k < min({width, stage_end[0], movable[0]}); ++k)
            history.front().push_back({k ? uint64_t(1) << k : 0, 0, 0, uint16_t(k ? 0 : 1),
                                       uint16_t(reference[k]), 0});
        size_t tested = 0, generated = 0;
        int depth = 1;
        const char* reason = "BLOCKED";
        for (; depth < N; ++depth) {
            if (elapsed() > seconds) { reason = "TIME"; break; }
            unordered_map<uint64_t, size_t> index;
            vector<Label> next;
            const auto& layer = history.back();
            index.reserve(layer.size() * max(width, 1));
            for (size_t p = 0; p < layer.size(); ++p) {
                const auto& s = layer[p];
                bool leave = s.head && stage[s.head-1] < stage[s.head] && s.mask == 0;
                // A shifted head can lie at a new stage only when the stage
                // before it has been covered completely.
                int remaining_gates = crossing - stage[s.head];
                for (int pos = s.head; pos < min({s.head + width, stage_end[s.head], movable[s.head]}); ++pos) {
                    int shift = pos - s.head;
                    if (s.mask & (uint64_t(1) << shift)) continue;
                    int b = reference[pos];
                    uint64_t mask = s.mask | (uint64_t(1) << shift);
                    int head = s.head;
                    while (mask & 1) { mask >>= 1; ++head; }
                    int left = s.head + width;
                    for (int k = int(leave); k < 2; ++k) {
                        if (k && !leave && (depth-1 < exception_first || depth-1 > exception_last)) continue;
                        if (k && !leave && exception_source >= 0 &&
                            (s.node != exception_source || b != exception_sink)) continue;
                        int spent = s.spent + k;
                        if (spent + remaining_gates > B) continue;
                        ++tested;
                        auto end = find_event(k, s.node, b, s.clock);
                        if (end == missing) continue;
                        bool stranded = false;
                        if (head < stage_end[pos] && spent + remaining_gates == B) {
                            // A skipped visit needs a normal incident edge to
                            // the residual block or to the current endpoint.
                            for (int q = head; q < min(left, stage_end[pos]); ++q) {
                                if ((mask >> (q - head)) & 1) continue;
                                int v = reference[q];
                                bool adjacent = !bank[0][b][v].empty();
                                int degree = int(adjacent);
                                for (int j = head; j < stage_end[pos] && degree < 2; ++j) {
                                    if (j == q || (j < head + width && ((mask >> (j-head)) & 1))) continue;
                                    if (!bank[0][v][reference[j]].empty() || !bank[0][reference[j]][v].empty()) ++degree;
                                }
                                if (!degree) { stranded = true; break; }
                            }
                        }
                        if (stranded) continue;
                        add(next, index, {mask, end, uint32_t(p), uint16_t(head),
                                          uint16_t(b), uint8_t(spent)});
                    }
                }
            }
            generated += next.size();
            if (next.empty()) break;
            auto merit = [&](const Label& s) {
                return epochs[s.clock] + bias * (depth + 1 - s.head) + .12 * s.spent;
            };
            auto less = [&](const Label& a, const Label& b) {
                double x = merit(a), y = merit(b);
                if (x != y) return x < y;
                return key(a) < key(b);
            };
            if (next.size() > size_t(beam)) {
                vector<Label> protected_labels;
                for (auto z : next)
                    if (!z.mask && z.head == depth + 1 && z.node == reference[depth])
                        protected_labels.push_back(z);
                nth_element(next.begin(), next.begin() + beam, next.end(), less);
                next.resize(beam);
                for (auto z : protected_labels)
                    if (none_of(next.begin(), next.end(), [&](auto q) { return key(q) == key(z); }))
                        next.push_back(z);
            }
            history.push_back(move(next));
        }
        const auto& last = history.back();
        auto s = *min_element(last.begin(), last.end(),
                             [](const Label& a, const Label& b) { return a.clock < b.clock; });
        cout << setprecision(17) << "TRIAL " << id << ' ' << history.size() << ' ' << epochs[s.clock] << ' '
             << tested << ' ' << generated << ' ' << elapsed() << ' '
             << (history.size() == N ? "COMPLETE" : reason) << '\n';
        vector<Label> route{s};
        for (int j = int(history.size())-2; j >= 0; --j) {
            s = history[j][s.parent];
            route.push_back(s);
        }
        reverse(route.begin(), route.end());
        cout << "TRACE " << id;
        for (auto z : route) cout << ' ' << z.node << ',' << z.clock << ',' << int(z.spent);
        cout << endl;
    }
}
"""


def stage_ids(order, geo):
    tags = [geo.group.get(node, -1) for node in order]
    ids = [0]
    for a, b in pairwise(tags):
        ids.append(ids[-1] + int(a != b))
    return ids


def plans(routes, geo, mode):
    orders = {}
    for path in routes:
        orders.setdefault(tuple(path), "archive")
    path = next(iter(orders))
    blocks = [tuple(g) for _, g in groupby(path, key=lambda n: geo.group.get(n, -1))]
    if mode != "archive" and len(blocks) == 5:
        high = sorted(bits(geo.high), key=lambda n: geo.i[n])
        for low in (blocks[::2], blocks[::2][::-1]):
            for direction in (high, high[::-1]):
                for cut in (47, 54, 60, 66, 74):
                    left, right = direction[:cut], direction[cut:]
                    for shell in ((left, right), (left[::-1], right), (left, right[::-1])):
                        order = (*low[0], *shell[0], *low[1], *shell[1], *low[2])
                        orders.setdefault(order, f"inclination-{cut}")
        # Keep the established cores but swap the movable membership band
        # across the central low-shell visit in both directions.
        left, right = blocks[1], blocks[3]
        for delta in (-7, -4, -2, 2, 4, 7):
            if delta < 0:
                a, b = left[:delta], left[delta:] + right
            else:
                a, b = left + right[:delta], right[delta:]
            orders.setdefault((*blocks[0], *a, *blocks[2], *b, *blocks[4]), f"exchange-{delta:+}")
    return list(orders.items())


def section_plans(route, seed, reverse, centers_extra=()):
    """Try paired upstream and middle rebuilding with exact exterior propagation."""
    cost = np.asarray(seed["tof"]).copy()
    dep = np.asarray(seed["dep"])
    cost[1:] += dep[1:] - dep[:-1] - cost[:-1]
    stops = sorted(range(20, 155), key=lambda i: -cost[i])
    centers = []
    for i in stops:
        if all(abs(i - j) > 6 for j in centers):
            centers.append(i)
        if len(centers) == 15:
            break
    n = len(route)
    moves = [((i,), w) for i in centers_extra for w in (10, 16, 22)]
    moves += [((i, j), w) for i in centers_extra for j in centers[:6] if abs(i-j) >= 16 for w in (9, 15)]
    moves += [((i,), w) for i in centers for w in (6, 10, 15)]
    moves += [((i, j), w) for i in centers[:9] for j in centers if j >= i + 14 for w in (7, 11)]
    for chosen, width in moves:
        limits = list(range(1, n + 1))
        for center in chosen:
            if reverse:
                center = n - center - 2
            left, right = max(0, center - width // 2), min(n, center + (width + 3) // 2)
            limits[left:right] = [right] * (right - left)
        yield route, f"sections-{','.join(map(str, chosen))}-{width}", limits


def data_inputs(args, udp, seed):
    with np.load(args.bank, allow_pickle=False) as z:
        if z["instance"].item() != "medium" or z["verification"].item() != "passed":
            raise ValueError("Expected a verified Medium atlas")
        bank = z["events"]
    extras = defaultdict(set)
    anchors = set()
    seed_legs = []
    for a, b, d, f in zip(seed["path"], seed["path"][1:], seed["dep"], seed["tof"]):
        dv = float(udp.compute_transfer(a, b, d, f))
        extras[a, b].add((d, f, dv))
        anchors.add((a, b, d, f, dv))
        seed_legs.append((a, b, d, f, dv))
    routes = [tuple(seed["path"])]
    exact_orders = {tuple(seed["path"]): seed_legs}
    if args.archive:
        archive = sorted(read_json(args.archive).values(), key=lambda q: q["fitness"])
        for item in archive[:args.archive_count]:
            path = Path(item["path"])
            if not path.is_file():
                continue
            row = read_json(path)
            sol = decode(row, 181)
            order = tuple(sol["path"])
            if len(order) != 181 or set(order) != set(range(181)):
                continue
            routes.append(order)
            for a, b, d, f, v in row.get("transfers", ()):
                if d + f <= args.deadline and v <= 600.:
                    extras[a, b].add((d, f, v))
    for source in args.events:
        for key, rows in read_json(source)["rows"].items():
            edge = tuple(map(int, key.split(",")))
            extras[edge].update((d, f, v) for a, b, d, f, v in rows
                                if (a, b) == edge and f >= udp.min_tof and d + f <= args.deadline and v <= 600.)
    for source in args.witnesses:
        candidates = [q for q in read_json(source) if len(q["legs"]) == 180]
        for item in sorted(candidates, key=lambda q: q["trial"]["flight"])[:args.witness_count]:
            chain = [tuple(row) for row in item["legs"]]
            order = (chain[0][0], *(q[1] for q in chain))
            if len(set(order)) != 181:
                continue
            routes.append(order)
            exact_orders[order] = chain
            for a, b, d, f, v in chain:
                extras[a, b].add((d, f, v))
                anchors.add((a, b, d, f, v))
    return bank, extras, list(dict.fromkeys(routes)), anchors, exact_orders


def atlas_anchors(bank, geo, count):
    """Choose short sampled transfers from distinct physical epochs."""
    pair = bank[:, 0].astype(np.int32) * 181 + bank[:, 1].astype(np.int32)
    order = np.argsort(pair, kind="stable")
    pair = pair[order]
    cuts = np.r_[0, np.flatnonzero(pair[1:] != pair[:-1]) + 1, len(pair)]
    tabs = []
    for start, end in pairwise(cuts):
        rows = bank[order[start:end]]
        a, b = map(int, rows[0, :2])
        if geo.group.get(a, -1) == geo.group.get(b, -1):
            rows = rows[rows[:, 4] <= 100.]
        if not len(rows):
            continue
        rows = rows[np.lexsort((rows[:, 4], rows[:, 3]))]
        chosen = []
        for row in rows:
            if all(abs(old[2] - row[2]) > 1.1 for old in chosen):
                chosen.append((a, b, *map(float, row[2:])))
                if len(chosen) >= count:
                    break
        tabs.extend(chosen)
    # Round-robin across the trajectory so a short budget still prices
    # early, middle and late gateway contacts.
    return sorted(tabs, key=lambda r: (int(r[2] / 4) % 7, r[0] * 199 + r[1], r[2]))


def recurrence_events(udp, anchors, days, horizon, stop, divisions=1):
    """Price both phase returns and common rotations of near-circular orbits."""
    periods = 2 * np.pi * np.sqrt(udp.tomato_orbital_parameters[:, 0] ** 3 / 4.9048695e12) / 86400.
    seen = set()
    events = defaultdict(set)
    stats = Counter()
    for a, b, dep, flight, original_cost in anchors:
        if time.monotonic() >= stop:
            break
        high = udp.dv_threshold_exception if original_cost > udp.dv_threshold else udp.dv_threshold
        pa, pb = periods[a], periods[b]
        arr = dep + flight
        steps = math.floor(min(dep, days) * divisions / pa)
        for tick in range(steps + 1):
            source_revs = tick / divisions
            fraction = (tick % divisions) / divisions
            if (pa < .5) != (pb < .5) and fraction not in (0., .5):
                continue  # Reflection applies across planes; the other rotations generally do not.
            d = float(dep - source_revs * pa)
            closest = int(round(source_revs * pa / pb - fraction))
            lower = max(0, closest - 1)
            upper = min(math.floor((arr - d - udp.min_tof) / pb - fraction),
                        closest + max(2, int(flight / pb)))
            for whole in range(lower, upper + 1):
                target_revs = whole + fraction
                if not (source_revs or target_revs):
                    continue
                f = float(arr - target_revs * pb - d)
                if d < 0 or f < udp.min_tof or d + f > horizon:
                    continue
                key = (a, b, round(d, 8), round(f, 8))
                if key in seen:
                    continue
                seen.add(key)
                stats["evaluations"] += 1
                v = float(udp.compute_transfer(a, b, d, f))
                if not 0 <= v <= udp.dv_threshold_exception:
                    continue
                events[a, b].add((d, f, v))
                stats["strict_events"] += 1
                stats["normal_events"] += int(v <= udp.dv_threshold)
                stats["shorter_same_class"] += int(v <= high and f < flight - .1)
                stats["fractional_events"] += int(fraction != 0.)
    return events, stats


def trace_rows(udp, trace, groups, horizon, reverse):
    if reverse:
        trace = trace[::-1]
    rows = []
    for (a, first, used), (b, second, after) in pairwise(trace):
        events, dep, arr = groups[a, b]
        if reverse:
            fits = (dep == horizon - 1 - first) & (arr <= horizon - 1 - second)
            k = used - after
        else:
            fits = (dep >= first) & (arr == second)
            k = after - used
        fits &= (events[:, 2] > udp.dv_threshold) == k
        if not fits.any():
            raise RuntimeError(f"Missing witness for {a}->{b}")
        q = events[np.flatnonzero(fits)[0]]
        rows.append((a, b, *map(float, q)))
    return rows


class Contacts:
    """Forward and reverse clock labels with exact exception counts."""

    def __init__(self, udp, epochs, tables, groups):
        self.udp, self.epochs, self.tables, self.groups = udp, epochs, tables, groups

    def step(self, edge, k, clock, reverse):
        table = self.tables.get((k, *edge))
        if table is None:
            return None
        if reverse:
            i = np.searchsorted(table[:, 1], clock, side="right") - 1
        else:
            i = np.searchsorted(table[:, 0], clock)
        if not 0 <= i < len(table):
            return None
        d, end = map(int, table[i])
        rows, dep, arr = self.groups[edge]
        mask = (dep == d) & (arr == end) & ((rows[:, 2] > 100.) == k)
        return (d if reverse else end), (*edge, *map(float, rows[np.flatnonzero(mask)[0]]))

    def witness(self, edge, cap, clock, reverse=False):
        query = (np.searchsorted(self.epochs, clock, side="right") - 1 if reverse
                 else np.searchsorted(self.epochs, clock))
        options = [row for k in range(1 + int(cap > 100.)) if (row := self.step(edge, k, query, reverse))]
        if not options:
            return None
        return (max(options) if reverse else min(options))[1]

    def labels(self, edges, goal, reverse):
        clock = np.searchsorted(self.epochs, goal, side="right") - 1 if reverse else 0
        series = [{0: (clock, ())}]
        for edge in reversed(edges) if reverse else edges:
            new = {}
            for used, (ready, chain) in series[-1].items():
                for extra in range(1 + int(used < 5)):
                    found = self.step(edge, extra, ready, reverse)
                    if found is None:
                        continue
                    stop, row = found
                    key = used + extra
                    if key not in new or (stop > new[key][0] if reverse else stop < new[key][0]):
                        new[key] = (stop, (row, *chain) if reverse else (*chain, row))
            series.append(new)
        return series[::-1] if reverse else series


def seam_feedback(args, udp, geo, contacts, orders, best, limit):
    joint.WORKER_UDP = udp
    joint.WORKER_INDEX = contacts
    joint.WORKER_ANCHORS = {}
    settings = SimpleNamespace(guard=.00002, samples=7, starts=6, branch_starts=5,
                               maxiter=55, evolve=7)
    pool = {}
    results = []
    events = defaultdict(set)
    minimum_times = {}

    def time_estimate(edge):
        if edge not in minimum_times:
            entry = contacts.groups.get(edge)
            rows = entry[0] if entry is not None else np.empty((0, 3))
            cap = 100. if geo.floor[edge] <= 100. else 600.
            eligible = rows[rows[:, 2] <= cap]
            minimum_times[edge] = float(np.min(eligible[:, 1])) if len(eligible) else 2.1 + geo.floor[edge] / 90.
        return minimum_times[edge]

    for goal in args.seam_target or (best - .15, best - .7, best - 1.9):
        for order, anchor in orders.items():
            edges = tuple(pairwise(order))
            front, back = (contacts.labels(edges, goal, reverse) for reverse in (False, True))
            for i in range(len(edges)):
                for width in (2, 3, 4, 6):
                    j = i + width
                    if j > len(edges) or not front[i] or not back[j]:
                        continue
                    if args.seam_region and (i < args.seam_region[0] or j > args.seam_region[1]):
                        continue
                    if any(e1 + e2 <= 5 and t1 <= t2 for e1, (t1, _) in front[j].items()
                           for e2, (t2, _) in back[j].items()):
                        continue
                    original = anchor[i:j]
                    base = tuple(int(q[4] > 100.) for q in original)
                    variants = [edges[i:j]]
                    if args.seam_region and width > 2:
                        alternatives = []
                        for around in permutations(order[i + 1:j]):
                            pairs = tuple(pairwise((order[i], *around, order[j])))
                            if pairs == edges[i:j] or any(geo.floor[e] > 600. for e in pairs):
                                continue
                            alternatives.append((sum(time_estimate(e) for e in pairs) +
                                                 .9 * sum(geo.floor[e] > 100. for e in pairs), pairs))
                        variants.extend(e for _, e in sorted(alternatives)[:8])
                    for p, (low, pre) in front[i].items():
                        for s, (high, post) in back[j].items():
                            lo, hi = map(float, contacts.epochs[[low, high]])
                            if hi - lo <= width * udp.min_tof:
                                continue
                            for variant in variants:
                                changed = variant != edges[i:j]
                                mandatory = tuple(int(geo.floor[e] > 100.) for e in variant)
                                options = {mandatory} if changed else {base, mandatory}
                                for k in range(width):
                                    options.add(tuple(int(k == m or bit) for m, bit in enumerate(mandatory)))
                                for flags in options:
                                    if p + s + sum(flags) > 5:
                                        continue
                                    duration = sum(time_estimate(e) for e in variant) if changed else sum(q[3] for q in original)
                                    deficit = max(0., duration - (hi - lo))
                                    slippage = abs((lo + hi) / 2. - (original[0][2] + sum(original[-1][2:4])) / 2.)
                                    score = deficit + .10 * width + .18 * slippage + .10 * (best - goal)
                                    if changed:
                                        score += .02 * duration + .4 * sum((0, *e) not in contacts.tables
                                                                          for e in variant if geo.floor[e] <= 100.)
                                    key = (variant, flags, round(lo, 4), round(hi, 4))
                                    if key not in pool or score < pool[key][0]:
                                        pool[key] = (score, goal, lo, hi, pre, post, original, i, j)
    ranked = sorted(pool.items(), key=lambda x: (x[1][0], x[0]))
    print("SEAM PROPOSALS", len(ranked), "from", len(orders), "orders",
          "first", [(k[0], round(p[2], 5), round(p[3], 5), round(p[0], 5)) for k, p in ranked[:6]], flush=True)
    families = Counter()
    for (edges, flags, _, _), (score, goal, lo, hi, pre, post, original, i, j) in ranked:
        if time.monotonic() >= limit:
            break
        if families[edges] >= 3:
            continue
        families[edges] += 1
        fit, choices, branches, calls = joint.optimize_pair(edges, flags, lo, hi, (), settings,
                                                            50317 + 117 * len(results),
                                                            min(limit, time.monotonic() + 4.5), original)
        for rows in choices:
            for k, (a, b, d, f, v) in enumerate(rows):
                cap = udp.dv_threshold_exception if flags[k] else udp.dv_threshold
                if v <= cap:
                    actual = float(udp.compute_transfer(a, b, d, f))
                    if actual <= cap:
                        events[a, b].add((d, f, actual))
        residual = fit[0][0] if fit else None
        row = {"edges": edges, "flags": flags, "target": goal, "lo": lo, "hi": hi,
               "max_excess": residual, "lambert": calls, "branches": sum(branches.values()),
               "witness": fit[1] if fit else None}
        results.append(row)
        if residual == 0.:
            best = publish(args, (*pre, *fit[1], *post), best, {"method": "whole-route bidirectional seam", **row})
    atomic_json(args.out / "seams.json", results)
    print("SEAM RESULTS", len(results), sum(map(len, events.values())), "minimum",
          min((q["max_excess"] for q in results if q["max_excess"] is not None), default=None), flush=True)
    return best, events


def publish(args, rows, best, context):
    if len(rows) != 180 or rows[-1][2] + rows[-1][3] >= best:
        return best
    solution = {"path": [rows[0][0], *(r[1] for r in rows)],
                "dep": [r[2] for r in rows], "tof": [r[3] for r in rows]}
    stamp = uuid4().hex[:10]
    candidate = args.out / "candidates" / f"{stamp}.json"
    atomic_json(candidate, {"solution": solution, "method": context})
    result = subprocess.run([sys.executable, "-B", "main.py", "--instance", "medium", "--mode", "validate",
                             "--require-strict", "--solution", str(candidate)], cwd=ROOT, capture_output=True,
                            text=True, timeout=30)
    if result.returncode:
        print("REJECT", result.stdout[:600] or result.stderr[:350], flush=True)
        return best
    report = json.loads(result.stdout)
    if (not report["strict_valid"] or report["fitness"][1:] != [0.] * 4 or report["visited"] != 181
            or report["exceptions"] > 5 or report["max_dv_m_s"] > 600.):
        return best
    value = report["fitness"][0]
    record = args.out / "records" / f"{value:.14f}_{stamp}.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    candidate.rename(record)
    print("STRICT RECORD", value, record, flush=True)
    return value


def run(args):
    start = time.monotonic()
    stop = start + args.seconds
    udp = load_evaluator("medium")
    _, seed, _ = read_record("medium", args.seed)
    report, _ = audit(udp, seed)
    if not report["strict_valid"]:
        raise ValueError("Expected a strict Medium seed")
    best = report["fitness"][0]
    bank, extras, routes, anchors, exact_orders = data_inputs(args, udp, seed)
    args.out.mkdir(parents=True, exist_ok=True)
    geo = Geometry(udp.tomato_orbital_parameters)
    if args.recurrences:
        seeds = sorted(anchors, key=lambda q: (q[2], *q[:2]))
        if args.atlas_per_edge:
            seeds.extend(atlas_anchors(bank, geo, args.atlas_per_edge))
        found, stats = recurrence_events(udp, seeds, args.recurrences, args.deadline,
                                        min(stop - 8., time.monotonic() + args.seconds * .63), args.phase_divisions)
        for edge, rows in found.items():
            extras[edge].update(rows)
        atomic_json(args.out / "recurrence-events.json",
                    {"rows": {f"{a},{b}": [(a, b, *q) for q in sorted(rows)] for (a, b), rows in found.items()},
                     "measurements": dict(stats)})
        print("RECURRENCES", dict(stats), "pairs", len(found), flush=True)
    extras = {edge: sorted(rows) for edge, rows in extras.items()}
    route_plans = plans(routes, geo, args.mode)
    if args.mode == "structure":
        route_plans = [route_plans[0], *[q for q in route_plans if q[1] != "archive"]]
    print("SETUP", len(bank), sum(map(len, extras.values())), len(routes), "template_count", len(route_plans),
          "elapsed", round(time.monotonic() - start, 2), flush=True)
    jobs = [(route_plans[0], 1, 5, [181] * 181)]
    if args.mode == "sections":
        jobs.extend(((route, name), args.width, args.beam, limits)
                    for route, name, limits in section_plans(route_plans[0][0], seed, args.reverse, args.center))
    else:
        jobs.extend((q, 1, 5, [181] * 181) for q in route_plans[1:] if q[1] == "archive")
        jobs.extend((q, args.width, args.beam, [181] * 181) for q in route_plans)
    suffix = hashlib.sha256(CPP.encode()).hexdigest()[:12]
    source, exe = args.out / f"corridor-{suffix}.cpp", args.out / f"corridor-{suffix}"
    if not exe.is_file():
        source.write_text(CPP)
        subprocess.run(["g++", "-O3", "-std=c++17", str(source), "-o", str(exe)], check=True, timeout=35)
    eps, table, groups = make_tables(bank, extras, 181, udp.dv_threshold, udp.dv_threshold_exception,
                                    udp.min_tof, args.deadline, reverse=args.reverse, sparse=True)
    if args.seam_seconds:
        contacts = Contacts(udp, eps, table, groups)
        best, found = seam_feedback(args, udp, geo, contacts, exact_orders, best,
                                    min(stop - 8., time.monotonic() + args.seam_seconds))
        if found:
            for edge, rows in found.items():
                extras[edge] = sorted(set(extras.get(edge, ())) | rows)
            atomic_json(args.out / "seam-events.json", {"rows": {f"{a},{b}": [(a, b, *q) for q in sorted(rows)]
                                                               for (a, b), rows in found.items()}})
            eps, table, groups = make_tables(bank, extras, 181, udp.dv_threshold, udp.dv_threshold_exception,
                                            udp.min_tof, args.deadline, sparse=True)
    tables, epoch_file = args.out / "lookup.bin", args.out / "epochs.bin"
    write_sparse(table, tables, 181)
    (args.deadline - eps[::-1] if args.reverse else eps).astype("<f8").tofile(epoch_file)
    del table, bank, extras
    results = []
    witnesses = []
    with subprocess.Popen([str(exe), str(tables), str(epoch_file), str(len(eps))],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as process:
        for index, ((route, mode), width, beam, limits) in enumerate(jobs):
            left = stop - time.monotonic()
            if left < 1. or index >= args.trials:
                break
            walk = route[::-1] if args.reverse else route
            stages = stage_ids(walk, geo)
            window = args.exception_window if index else (0, 179)
            recipient = args.exception_edge if index else (-1, -1)
            if args.reverse:
                window = (179 - window[1], 179 - window[0])
                recipient = recipient[::-1]
            values = [index, width, beam, min(left, 10.), args.bias, *window, *recipient, *walk, *stages, *limits]
            print(*values, file=process.stdin, flush=True)
            status = process.stdout.readline().split()
            trace = process.stdout.readline().split()
            if len(status) != 8 or not trace or status[0] != "TRIAL" or trace[0] != "TRACE":
                raise RuntimeError(f"Corridor worker output {status} {trace[:5]}")
            labels = [tuple(map(int, s.split(","))) for s in trace[2:]]
            legs = trace_rows(udp, labels, groups, len(eps), args.reverse)
            depth, finish, queries, generated, seconds, reason = status[2:]
            actual = legs[-1][2] + legs[-1][3] if legs else None
            row = {"index": index, "template": mode, "width": width, "depth": int(depth),
                   "elapsed_clock": float(finish), "finish": actual, "queries": int(queries),
                   "labels": int(generated), "seconds": float(seconds), "reason": reason,
                   "flight": sum(q[3] for q in legs)}
            if int(depth) == 181:
                best = publish(args, legs, best, {"direction": args.reverse, **row})
            else:
                row["remaining_locations"] = sorted(set(range(181)) - {x[0] for x in labels})
            if index < 4 or index % 12 == 0:
                print("RESULT", json.dumps({k: v for k, v in row.items() if k != "remaining_locations"}), flush=True)
            results.append(row)
            witnesses.append({"trial": row, "reference": route, "legs": legs})
            complete = [q for q in witnesses if q["trial"]["depth"] == 181]
            incomplete = [q for q in witnesses if q["trial"]["depth"] != 181]
            complete.sort(key=lambda q: (q["trial"]["finish"], q["trial"]["flight"]))
            incomplete.sort(key=lambda q: (-q["trial"]["depth"], q["trial"]["elapsed_clock"]))
            witnesses = complete[:6] + incomplete[:6]
        process.stdin.close()
        if process.wait(timeout=15):
            raise RuntimeError("Corridor worker failed")
    atomic_json(args.out / "summary.json", {"best": best, "results": results, "seconds": time.monotonic() - start})
    atomic_json(args.out / "witnesses.json", witnesses)
    print("DONE", best, len(results), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("seed", "bank", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--events", action="append", type=Path, default=[])
    parser.add_argument("--witnesses", action="append", type=Path, default=[])
    parser.add_argument("--witness-count", type=int, default=3)
    parser.add_argument("--recurrences", type=float, default=0., metavar="DAYS")
    parser.add_argument("--phase-divisions", choices=(1, 2, 4, 8, 16, 32), type=int, default=1)
    parser.add_argument("--atlas-per-edge", type=int, default=0)
    parser.add_argument("--seam-seconds", type=float, default=0.)
    parser.add_argument("--seam-target", type=float, action="append")
    parser.add_argument("--seam-region", type=int, nargs=2, metavar=("FIRST", "LAST"))
    parser.add_argument("--exception-window", type=int, nargs=2, default=(0, 179), metavar=("FIRST", "LAST"))
    parser.add_argument("--exception-edge", type=int, nargs=2, default=(-1, -1), metavar=("FROM", "TO"))
    parser.add_argument("--center", type=int, action="append", default=[])
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--archive-count", type=int, default=48)
    parser.add_argument("--deadline", type=float, default=172.47230258974102)
    parser.add_argument("--seconds", type=float, default=90.)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--width", type=int, choices=range(2, 25), default=9)
    parser.add_argument("--beam", type=int, default=500)
    parser.add_argument("--bias", type=float, default=.11)
    parser.add_argument("--mode", choices=("archive", "mixed", "structure", "sections"), default="mixed")
    parser.add_argument("--reverse", action="store_true")
    arguments = parser.parse_args()
    if arguments.reverse and arguments.seam_seconds:
        parser.error("Seam feedback uses forward event tables and exact backward queries")
    run(arguments)
