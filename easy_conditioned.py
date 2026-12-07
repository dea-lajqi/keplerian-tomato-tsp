"""Exact sparse clock labels on either side of a reserved Easy transfer."""
from bisect import bisect_left, bisect_right
from collections import Counter
from itertools import pairwise
import math
from pathlib import Path
import subprocess
import time

import numpy as np

from easy_exact_global import make_tables, write_sparse
from easy_joint_seams import ClockSides, STATE_DTYPE


GATE = (24, 6)

CPP = r'''
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <vector>
using U = uint64_t;
using W = uint32_t;
struct State { U mask; W parent, time; uint8_t node, count; };
struct Edge { W dep, arr; };
struct Key {
    U mask; uint8_t node, count;
    bool operator==(const Key& other) const { return mask==other.mask && node==other.node && count==other.count; }
};
struct Hash {
    size_t operator()(const Key& x) const {
        U h = x.mask ^ (U(x.node + 64 * x.count) * 0x9e3779b97f4a7c15ULL);
        h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        return (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    }
};
int bit(U x) { return __builtin_ctzll(x); }
int pop(U x) { return __builtin_popcountll(x); }
int main(int argc, char** argv) {
    if (argc != 11) return 2;
    constexpr int N=49;
    const U all=(1ULL<<N)-1, starts=std::stoull(argv[5]);
    const int target=std::stoi(argv[6]), excluded=std::stoi(argv[7]);
    const W first=std::stoul(argv[8]);
    const size_t limit=std::stoull(argv[9]);
    const double seconds=std::stod(argv[10]);
    std::ifstream table(argv[1],std::ios::binary), geometry(argv[2],std::ios::binary);
    std::ofstream dump(argv[3],std::ios::binary);
    std::vector<std::vector<Edge>> events(2*N*N);
    U neighbors[N]={}, normals[N]={}, allowed[N]={};
    geometry.read((char*)normals,sizeof normals);
    geometry.read((char*)allowed,sizeof allowed);
    for (int k=0;k<2;k++) for(int a=0;a<N;a++) for(int b=0;b<N;b++) {
        W size=0; table.read((char*)&size,sizeof size);
        if(!table || size>3000000) return 3;
        auto& row=events[(k*N+a)*N+b]; row.resize(size);
        table.read((char*)row.data(),size*sizeof(Edge));
        if(size) neighbors[a]|=1ULL<<b;
    }
    if(!geometry || !dump || !table) return 4;
    auto possible=[&](U remain, int node, int spare) {
        if(!remain) return true;
        U region=remain|(1ULL<<node);
        int defect=(normals[node]&remain)?0:1;
        for(U unseen=remain;unseen;unseen&=unseen-1) {
            int a=bit(unseen);
            if(!(allowed[a]&region)) return false;
            defect+=std::max(0,2-pop(normals[a]&region));
        }
        if(defect-1>2*spare) return false;
        int pieces=0;
        while(region) {
            if(++pieces>spare+1) return false;
            U queue=region&-region; region^=queue;
            while(queue) {
                const int a=bit(queue);queue&=queue-1;
                U add=region&normals[a];queue|=add;region^=add;
            }
        }
        return true;
    };
    const auto start=std::chrono::steady_clock::now();
    auto elapsed=[&] {return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();};
    std::vector<std::vector<State>> layers(1);
    for(U p=starts;p;p&=p-1) { int a=bit(p); layers[0].push_back({1ULL<<a,0,first,(uint8_t)a,0}); }
    size_t total=layers[0].size(); const char* status="COMPLETE";
    size_t terminals=0;
    unsigned targetDepth=0;
    std::cout<<"LAYER 1 "<<total<<"\n";
    for(int depth=1;depth<N && !layers.back().empty();depth++) {
        const auto& old=layers.back();
        std::vector<State> next;
        std::unordered_map<Key,W,Hash> seen;
        seen.reserve(std::min(limit,old.size()*3+1));
        bool stop=false;
        for(W p=0;p<old.size() && !stop;p++) {
            if((p&255)==0 && elapsed()>seconds) {status="TIME_CAP";stop=true;break;}
            const State s=old[p];
            if(s.node==target) continue;
            const U remain=all^s.mask;
            for(U choices=neighbors[s.node]&remain&~(1ULL<<excluded);choices && !stop;choices&=choices-1) {
                const int b=bit(choices);
                for(int k=0;k<2;k++) {
                    const int spent=s.count+k;
                    if(spent>4) continue;
                    const auto& row=events[(k*N+s.node)*N+b];
                    auto e=std::lower_bound(row.begin(),row.end(),s.time,
                        [](const Edge& x,W ready){return x.dep<ready;});
                    if(e==row.end()) continue;
                    Key key{s.mask|(1ULL<<b),(uint8_t)b,(uint8_t)spent};
                    auto found=seen.find(key);
                    if(found!=seen.end() && next[found->second].time<=e->arr) continue;
                    if(found==seen.end() && !possible(all^key.mask,b,5-spent)) continue;
                    State nextState{key.mask,p,e->arr,key.node,key.count};
                    if(found==seen.end()) { seen.emplace(key,next.size());next.push_back(nextState); }
                    else next[found->second]=nextState;
                    if(total+next.size()>=limit) {status="STATE_CAP";stop=true;break;}
                }
            }
        }
        for(const auto& s:next) if(s.node==target) {++terminals;targetDepth=depth+1;}
        total+=next.size();
        std::cout<<"LAYER "<<depth+1<<" "<<next.size()<<"\n";
        layers.push_back(std::move(next));
        if(stop) break;
    }
    static_assert(sizeof(State)==24);
    for(const auto& level:layers) dump.write((const char*)level.data(),level.size()*sizeof(State));
    std::cout<<"STATUS "<<status<<" "<<total<<" "<<terminals<<" "<<targetDepth<<" "<<elapsed()<<"\n";
    return dump?0:5;
}
'''


def structural_gate_models(normal, allowed, high, *, seconds=3., count=12, seed=815):
    """Four crossings and one reserved directed high-shell exception, ignoring clocks."""
    from ortools.sat.python import cp_model

    normal = normal.copy()
    n = len(normal)
    high = set(high)
    cross = {(a, b) for a in range(n) for b in range(n) if ((a in high) != (b in high)) and allowed[a, b]}
    model = cp_model.CpModel()
    edges = {(a, b): model.NewBoolVar(f"x{a}_{b}") for a in range(n) for b in range(n)
             if a != b and (normal[a, b] or (a, b) in cross or (a, b) == GATE)}
    for a in set(range(n)) - high:
        edges[n, a] = model.NewBoolVar(f"start{a}")
        edges[a, n] = model.NewBoolVar(f"end{a}")
    model.AddCircuit([(a, b, v) for (a, b), v in edges.items()])
    model.Add(sum(edges[e] for e in cross) == 4)
    model.Add(edges[GATE] == 1)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    paths, statuses = [], []
    for _ in range(count):
        status = solver.Solve(model)
        statuses.append(solver.StatusName(status))
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            break
        selected = {a: b for (a, b), v in edges.items() if solver.BooleanValue(v)}
        path = []
        a = selected[n]
        while a != n:
            path.append(a)
            a = selected[a]
        if len(path) != n or len(set(path)) != n:
            raise RuntimeError("Invalid CP-SAT route")
        gateways = tuple(e for e in pairwise(path) if e in cross)
        model.Add(sum(edges[e] for e in gateways) < 4)
        paths.append({"route": path, "gateways": gateways})
    return {"structural_status": statuses[0], "enumeration_status": statuses[-1],
            "distinct_gateway_patterns": len(paths), "witnesses": paths}


def build_engine(directory):
    src, binary = directory / "clock-labels.cpp", directory / "clock-labels"
    if not binary.is_file():
        src.write_text(CPP)
        waiting = binary.with_suffix(".tmp")
        subprocess.run(["g++", "-O3", "-std=c++17", str(src), "-o", str(waiting)], check=True)
        waiting.replace(binary)
    return binary


def profiles(data, grid, extras, directory, binary, day, states, seconds):
    normal = data.normal.copy()
    normal[GATE] = normal[GATE[::-1]] = False
    cross = {(a, b) for a in range(49) for b in range(49)
             if (a in data.high_set) != (b in data.high_set) and data.allowed[a, b]}
    allowed = normal.copy()
    for edge in (*cross, GATE, GATE[::-1]):
        allowed[edge] = True
    geom = directory / "geometry.bin"
    np.asarray([[sum(1 << int(b) for b in np.flatnonzero(row | mat[:, a])) for a, row in enumerate(mat)]
                for mat in (normal, allowed)], dtype="<u8").tofile(geom)
    low = sum(1 << a for a in set(range(49)) - data.high_set)
    profile = ClockSides.__new__(ClockSides)
    metrics = {}
    for reverse in (False, True):
        ep, tables, groups = make_tables(grid, extras, 49, 100., 600., data.udp.min_tof, 112., reverse=reverse, sparse=True)
        if not reverse:
            profile.groups = groups
        profile.ep, profile.epoch_count, profile.normal = ep, len(ep), 100.
        table = {(k, a, b): events for (k, a, b), events in tables.items()
                 if ((not k and normal[a, b]) or (k and (a, b) in cross))}
        side = "backward" if reverse else "forward"
        tab, dump = directory / f"{side}.tbl", directory / f"{side}.labels"
        write_sparse(table, tab, 49)
        del tables, table, groups
        start = len(ep) - int(np.searchsorted(ep, day, side="right")) if reverse else 0
        a, b = GATE[::-1] if reverse else GATE
        cmd = [str(binary), str(tab), str(geom), str(dump), "sparse", str(low), str(a), str(b),
               str(start), str(states), str(seconds)]
        ret = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=seconds + 15.)
        line = ret.stdout.splitlines()[-1].split()
        sizes = [int(z.split()[2]) for z in ret.stdout.splitlines() if z.startswith("LAYER ")]
        labels = np.memmap(dump, dtype=STATE_DTYPE, mode="r")
        cuts = np.cumsum([0, *sizes])
        layers = [labels[a:b] for a, b in pairwise(cuts)]
        if reverse:
            profile.right = layers
        else:
            profile.left = layers
        metrics[side] = {"status": line[1], "states": int(line[2]), "gate_labels": int(line[3]),
                         "deepest_gate_layer": int(line[4]), "seconds": float(line[5])}
    return profile, metrics


def match_gate(profile, limit=32):
    """Return same-coverage gate certificates, including paired positive deficits."""
    raw, dp, arr = profile.groups[GATE]
    classes = np.flatnonzero(raw[:, 2] > 100.)
    pairs = sorted((int(dp[j]), int(arr[j]), int(j)) for j in classes)
    # Exact per-class Pareto frontier: later departure and earlier arrival.
    last = math.inf
    nondominated = []
    for d, a, j in sorted(pairs, key=lambda z: (-z[0], z[1])):
        if a < last:
            nondominated.append((d, a, j))
            last = a
    nondominated.reverse()
    departures, arrivals = [x[0] for x in nondominated], [x[1] for x in nondominated]
    right = {}
    for depth, labels in enumerate(profile.right, 1):
        for r in np.flatnonzero(labels["node"] == GATE[1]):
            state = labels[r]
            right[int(state["mask"]), int(state["count"])] = (depth, int(r), profile.epoch_count - 1 - int(state["time"]))
    complete, total, kept = 0, 0, []
    full = (1 << 49) - 1
    for depth, labels in enumerate(profile.left, 1):
        for l in np.flatnonzero(labels["node"] == GATE[0]):
            state = labels[l]
            pair = right.get((full ^ int(state["mask"]), 4 - int(state["count"])))
            if pair is None:
                continue
            total += 1
            other, ri, latest = pair
            ready = int(state["time"])
            i, j = bisect_left(departures, ready), bisect_right(arrivals, latest) - 1
            if i <= j:
                complete += 1
            # The distance objective decreases before the release and
            # increases after the suffix cutoff. Test both breakpoints and
            # all gates between them where prefix and suffix are both late.
            start, stop = max(0, min(i, j) - 1), min(len(departures), max(i, j) + 2)
            choices = []
            ep = profile.ep
            for k in range(start, stop):
                d, a, row = nondominated[k]
                first, second = max(0., ep[ready] - ep[d]), max(0., ep[a] - ep[latest])
                choices.append((max(first, second), first + second, float(raw[row, 1]), d, a, row, first, second))
            for rank in sorted(choices)[:2]:
                kept.append((rank, depth, int(l), other, ri, ready, latest))
    kept.sort()
    output, distinct = [], set()
    for rank, depth, li, other, ri, ready, latest in kept:
        _, _, _, _, _, row, first, second = rank
        left, before = profile.trace(depth, li)
        right_path, after = profile.trace(other, ri, reverse=True)
        key = (left, right_path, round(float(raw[row, 0]), 2))
        if key in distinct:
            continue
        distinct.add(key)
        gate = (*GATE, *map(float, raw[row]))
        output.append({"route": (*left, *right_path), "prefix": before, "suffix": after, "gate": gate,
                       "F": float(profile.ep[ready]), "B": float(profile.ep[latest]),
                       "prefix_gap": float(first), "suffix_gap": float(second)})
        if len(output) >= limit:
            break
    return {"complementary_coverages": total, "sampled_joins": complete,
            "gate_events_pareto": len(nondominated), "witnesses": output}
