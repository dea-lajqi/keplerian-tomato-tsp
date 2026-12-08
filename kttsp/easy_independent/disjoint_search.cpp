#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
constexpr int n = 49;
constexpr int budget = 5;
constexpr uint64_t all = (uint64_t{1} << n) - 1;
constexpr uint32_t absent = std::numeric_limits<uint32_t>::max();

struct Event {
    uint32_t departure, arrival, witness;
};

struct State {
    uint64_t mask;
    uint32_t parent, epoch, witness;
    uint8_t node, exceptions, corrections, cooldown;
};

using Tables = std::vector<Event>[4][n][n];

uint64_t bit(int node) { return uint64_t{1} << node; }
int first(uint64_t mask) { return __builtin_ctzll(mask); }
int size(uint64_t mask) { return __builtin_popcountll(mask); }

uint64_t key(const State& state) {
    const uint64_t tags = state.node + 64 * (state.exceptions + 6 * (state.corrections + 9 * state.cooldown));
    return state.mask | (tags << n);
}

const Event* after(const std::vector<Event>& row, uint32_t ready) {
    auto found = std::lower_bound(row.begin(), row.end(), ready,
        [](const Event& event, uint32_t release) { return event.departure < release; });
    return found == row.end() ? nullptr : &*found;
}

bool topology(uint64_t remaining, int node, int spare, const uint64_t* nominal, const uint64_t* any) {
    if (!remaining) return true;
    if (!(any[node] & remaining)) return false;
    uint64_t active = remaining | bit(node);
    int missing = (nominal[node] & remaining) ? 0 : 1;
    for (auto q = remaining; q; q &= q-1) {
        int a = first(q);
        if (!(any[a] & active)) return false;
        missing += std::max(0, 2-size(nominal[a] & active));
    }
    if (missing-1 > 2*spare) return false;
    int components = 0;
    while (active) {
        if (++components > spare+1) return false;
        auto frontier = bit(first(active));
        active ^= frontier;
        while (frontier) {
            int a = first(frontier);
            frontier &= frontier-1;
            auto connected = nominal[a] & active;
            frontier |= connected;
            active ^= connected;
        }
    }
    return true;
}

struct Bounds {
    static constexpr double prices[3][2] = {{0.,0.},{2.,0.},{1.,2.}};
    double minimum_in[3][n], minimum_out[3][n];

    Bounds(const Tables& edges, const std::vector<double>& epochs) {
        for (int k = 0; k < 3; ++k) {
            std::fill_n(minimum_in[k],n,1e6);
            std::fill_n(minimum_out[k],n,1e6);
        }
        for (int mode = 0; mode < 4; ++mode) for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
            if (edges[mode][a][b].empty()) continue;
            double best = 1e6;
            for (auto event : edges[mode][a][b]) {
                best = std::min(best, epochs[event.arrival] - epochs[event.departure]);
            }
            for (int k = 0; k < 3; ++k) {
                double value = best + prices[k][0]*(mode&1) + prices[k][1]*(mode>>1);
                minimum_in[k][b] = std::min(minimum_in[k][b], value);
                minimum_out[k][a] = std::min(minimum_out[k][a], value);
            }
        }
    }

    bool can_finish(uint64_t remaining, int node, int extras, int edits, double available) const {
        for (int k = 0; k < 3; ++k) {
            double in = 0., out = minimum_out[k][node], largest = 0.;
            for (auto q = remaining; q; q &= q-1) {
                int a = first(q);
                in += minimum_in[k][a];
                out += minimum_out[k][a];
                largest = std::max(largest,minimum_out[k][a]);
            }
            if (std::max(in,out-largest)-extras*prices[k][0]-edits*prices[k][1] > available+1e-9) return false;
        }
        return true;
    }
};

void print_route(State state, const std::vector<std::vector<State>>& layers) {
    std::vector<State> route{state};
    for (auto layer = layers.rbegin(); layer != layers.rend(); ++layer) {
        state = (*layer)[state.parent];
        route.push_back(state);
    }
    std::reverse(route.begin(),route.end());
    std::cout << "CANDIDATE " << route.back().epoch;
    for (auto item : route) std::cout << ' ' << int(item.node) << ',' << item.witness;
    std::cout << '\n';
}

size_t discard_dominated(std::vector<State>& layer, int corrections) {
    std::sort(layer.begin(),layer.end(),[](const State& a,const State& b) {
        if (a.mask!=b.mask) return a.mask<b.mask;
        if (a.node!=b.node) return a.node<b.node;
        if (a.epoch!=b.epoch) return a.epoch<b.epoch;
        if (a.exceptions!=b.exceptions) return a.exceptions<b.exceptions;
        if (a.corrections!=b.corrections) return a.corrections<b.corrections;
        return a.cooldown<b.cooldown;
    });
    size_t kept = 0;
    uint64_t mask = 0;
    int node = -1;
    int minimum_lock[budget+1][9];
    for (auto state : layer) {
        if (state.mask!=mask || state.node!=node) {
            mask = state.mask;
            node = state.node;
            for (auto& row : minimum_lock) std::fill_n(row,corrections+1,100);
        }
        if (minimum_lock[state.exceptions][state.corrections]<=state.cooldown) continue;
        layer[kept++] = state;
        for (int e = state.exceptions; e <= budget; ++e) {
            for (int s = state.corrections; s <= corrections; ++s) {
                minimum_lock[e][s] = std::min(minimum_lock[e][s],int(state.cooldown));
            }
        }
    }
    size_t removed = layer.size()-kept;
    layer.resize(kept);
    return removed;
}
}

int main(int argc, char** argv) {
    if (argc != 9 && argc != 10) return 2;
    const int clocks = std::stoi(argv[3]), corrections = std::stoi(argv[4]), separation = std::stoi(argv[5]);
    const auto state_limit = std::stoull(argv[6]);
    const double seconds = std::stod(argv[7]);
    const int terminal_limit = std::stoi(argv[8]);
    const int pruning = argc==10 ? std::stoi(argv[9]) : 3;
    if (clocks < 2 || corrections < 0 || corrections > 8 || separation < 0 || separation > 8) return 2;

    std::ifstream bank(argv[1],std::ios::binary), time_file(argv[2],std::ios::binary);
    std::vector<double> epochs(clocks);
    time_file.read(reinterpret_cast<char*>(epochs.data()),epochs.size()*sizeof(double));
    static Tables edges;
    uint64_t nominal[n]{}, any[n]{}, outgoing[n]{};
    for (auto& mode : edges) for (auto& row : mode) for (auto& cell : row) {
        uint32_t count = 0;
        bank.read(reinterpret_cast<char*>(&count),sizeof(count));
        cell.resize(count);
        bank.read(reinterpret_cast<char*>(cell.data()),cell.size()*sizeof(Event));
    }
    if (!bank || !time_file) return 3;
    for (int mode = 0; mode < 4; ++mode) for (int a = 0; a < n; ++a) for (int b = 0; b < n; ++b) {
        if (edges[mode][a][b].empty()) continue;
        outgoing[a] |= bit(b);
        any[a] |= bit(b);
        any[b] |= bit(a);
        if (!(mode&1)) {
            nominal[a] |= bit(b);
            nominal[b] |= bit(a);
        }
    }
    Bounds bounds(edges,epochs);
    auto begin = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count(); };
    std::vector<std::vector<State>> layers(1);
    for (int a = 0; a < n; ++a) {
        if (!(pruning&1) || topology(all ^ bit(a),a,budget,nominal,any)) {
            layers[0].push_back({bit(a),0,0,absent,uint8_t(a),0,0,0});
        }
    }
    size_t total = layers[0].size();
    bool stopped = false;
    std::string status = "COMPLETE";
    for (int depth = 1; depth < n && !layers.back().empty(); ++depth) {
        const auto& previous = layers.back();
        std::vector<State> next;
        std::unordered_map<uint64_t,uint32_t> seen;
        seen.reserve(std::min<size_t>(state_limit,2*previous.size()+1));
        for (uint32_t p = 0; p < previous.size() && !stopped; ++p) {
            if (!(p&511) && elapsed()>seconds) { status = "TIME_LIMIT"; stopped = true; break; }
            auto state = previous[p];
            auto rem = all ^ state.mask;
            for (auto q = rem & outgoing[state.node]; q && !stopped; q &= q-1) {
                int b = first(q);
                auto normal = after(edges[0][state.node][b],state.epoch);
                auto extended = after(edges[1][state.node][b],state.epoch);
                int modes = state.cooldown || state.corrections==corrections ? 2 : 4;
                for (int mode = 0; mode < modes; ++mode) {
                    int exceptions = state.exceptions + (mode&1);
                    if (exceptions>budget) continue;
                    const auto* event = mode==0 ? normal : mode==1 ? extended : after(edges[mode][state.node][b],state.epoch);
                    if (!event || (mode && normal && normal->arrival<=event->arrival) ||
                        (mode==3 && extended && extended->arrival<=event->arrival)) continue;
                    auto left = rem ^ bit(b);
                    const auto edits = state.corrections+(mode>>1);
                    const auto lock = mode>=2 ? separation : std::max(0,int(state.cooldown)-1);
                    State fresh{state.mask|bit(b),p,event->arrival,event->witness,uint8_t(b),
                                uint8_t(exceptions),uint8_t(edits),uint8_t(lock)};
                    auto known = seen.find(key(fresh));
                    if (known != seen.end() && next[known->second].epoch <= fresh.epoch) continue;
                    if ((pruning&2) && left && !bounds.can_finish(left,b,budget-exceptions,corrections-edits,epochs.back()-epochs[fresh.epoch])) continue;
                    if (known == seen.end()) {
                        if ((pruning&1) && !topology(left,b,budget-exceptions,nominal,any)) continue;
                        seen.emplace(key(fresh),next.size());
                        next.push_back(fresh);
                    } else next[known->second] = fresh;
                    if (total+next.size()>=state_limit) { status = "STATE_LIMIT"; stopped = true; break; }
                }
            }
        }
        size_t removed = discard_dominated(next,corrections);
        total += next.size();
        std::cerr << "LAYER " << depth+1 << " states " << next.size() << " dominated " << removed
                  << " cumulative " << total << " seconds " << elapsed() << '\n';
        if (depth==n-1) {
            std::sort(next.begin(),next.end(),[](const State& a,const State& b) {
                if (a.epoch!=b.epoch) return a.epoch<b.epoch;
                if (a.corrections!=b.corrections) return a.corrections<b.corrections;
                return a.exceptions<b.exceptions;
            });
            for (size_t start = 0; start < std::min(next.size(),size_t(terminal_limit)); ++start) print_route(next[start],layers);
        }
        layers.push_back(std::move(next));
        if (stopped) break;
    }
    std::cerr << "SEARCH " << status << " cumulative " << total << " seconds " << elapsed() << '\n';
}
