// Sample PyKEP transfer branches on independently selected windows.
#include "lambert_interface.hpp"
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

using kep_toolbox::array3D;
constexpr int nodes = 181, ticks = 64;
constexpr double mu = 4.9048695e12, day = 86400.;
constexpr double inf = std::numeric_limits<double>::infinity();

struct State { array3D r, v; };
struct Event { double from, to, depart, flight, dv; };
struct Job { int a, b, lo, hi, first, last, departure_step, flight_step, cap; };

double norm(const array3D& v) {
    return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
}

double dot(const array3D& a, const array3D& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

double distance(const array3D& a, const array3D& b) {
    return norm({a[0]-b[0], a[1]-b[1], a[2]-b[2]});
}

array3D cross(const array3D& x, const array3D& y) {
    return {x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0]};
}

double transfer(const State& a, const State& b, int flight, double screening_cap) {
    const auto& x = a.r;
    const auto& y = b.r;
    array3D n = cross(x,y);
    const double scale = norm(n);
    if (!scale || !n[2]) return inf;
    const double normal_a = std::abs(dot(a.v,n))/scale;
    const double normal_b = std::abs(dot(b.v,n))/scale;
    if (normal_a + normal_b > screening_cap) return inf;
    const double sense = std::copysign(1., n[2]);
    const double tangent_a = sense*dot(a.v,cross(n,x))/(scale*norm(x));
    const double tangent_b = sense*dot(b.v,cross(n,y))/(scale*norm(y));
    double best = inf;
    for (int cw = 0; cw < 2; ++cw) {
        // The orbit's transverse velocity must have the selected sign.
        const double sign = cw ? -1. : 1.;
        const double wrong_a = std::min(0., sign*tangent_a);
        const double wrong_b = std::min(0., sign*tangent_b);
        if (std::sqrt(normal_a*normal_a + wrong_a*wrong_a) +
            std::sqrt(normal_b*normal_b + wrong_b*wrong_b) > screening_cap) continue;
        try {
            const kep_toolbox::lambert_problem l(x, y, flight*day/ticks, mu, cw, 20);
            for (size_t k = 0; k < l.get_v1().size(); ++k)
                best = std::min(best, distance(a.v,l.get_v1()[k]) + distance(b.v,l.get_v2()[k]));
        } catch (const std::exception&) {
            continue;
        }
    }
    return best;
}

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    const int horizon = std::stoi(argv[4]);
    const double stop = omp_get_wtime() + std::stod(argv[5]);
    const int stride = horizon+1;
    std::vector<State> states(nodes*stride);
    std::ifstream source(argv[1], std::ios::binary);
    static_assert(sizeof(State) == 6*sizeof(double));
    source.read(reinterpret_cast<char*>(states.data()), states.size()*sizeof(State));
    if (!source) return 3;
    std::ifstream input(argv[2]);
    std::vector<Job> jobs;
    Job j;
    while (input >> j.a >> j.b >> j.lo >> j.hi >> j.first >> j.last >>
           j.departure_step >> j.flight_step >> j.cap) jobs.push_back(j);
    std::ofstream output(argv[3], std::ios::binary);
    if (!output || jobs.empty()) return 4;
    int done = 0;
    size_t accepted = 0, evaluations = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:evaluations)
    for (size_t k = 0; k < jobs.size(); ++k) {
        if (omp_get_wtime() >= stop) continue;
        const auto& q = jobs[k];
        const State* a = states.data() + q.a*stride;
        const State* b = states.data() + q.b*stride;
        const double cap = q.cap - 0.00001;
        const double relaxed = cap + (q.cap == 100 ? 32. : 66.);
        std::vector<Event> events;
        auto get = [&](int d, int f) {
            ++evaluations;
            return transfer(a[d], b[d+f], f, relaxed);
        };
        auto add = [&](int d, int f, double dv) {
            events.push_back({double(q.a), double(q.b), double(d)/ticks, double(f)/ticks, dv});
        };
        for (int d = q.lo; d <= q.hi; d += q.departure_step) {
            int best_flight = 0;
            double best_dv = inf;
            int near_flight = 0;
            double near_dv = inf;
            for (int f = q.first; f <= std::min(q.last, horizon-d); f += q.flight_step) {
                double dv = get(d, f);
                if (dv <= cap) { best_flight = f; best_dv = dv; break; }
                if (dv < near_dv) { near_flight = f; near_dv = dv; }
            }
            if (best_flight) add(d,best_flight,best_dv);
            const int anchor = best_flight ? best_flight : (near_dv < relaxed ? near_flight : 0);
            if (!anchor) continue;
            const int dstep = std::max(1, q.departure_step/4);
            const int fstep = std::max(1, q.flight_step/4);
            for (int shift = -q.departure_step/2; shift <= q.departure_step/2; shift += dstep) {
                int depart = d+shift;
                if (depart < q.lo || depart > q.hi) continue;
                for (int f = std::max(q.first, anchor-q.flight_step+fstep);
                     f <= std::min({q.last, horizon-depart, anchor+q.flight_step/2}); f += fstep) {
                    const double dv = get(depart,f);
                    if (dv <= cap) { add(depart,f,dv); break; }
                }
            }
        }
        std::sort(events.begin(), events.end(), [](const Event& x, const Event& y) {
            if (x.depart != y.depart) return x.depart > y.depart;
            if (x.flight != y.flight) return x.flight < y.flight;
            return x.dv < y.dv;
        });
        double arrival[2] = {inf, inf};
        events.erase(std::remove_if(events.begin(), events.end(), [&](const Event& x) {
            double& best = arrival[x.dv>100.];
            const double end = x.depart+x.flight;
            if (end >= best) return true;
            best = end;
            return false;
        }), events.end());
        #pragma omp critical
        {
            static_assert(sizeof(Event) == 5*sizeof(double));
            output.write(reinterpret_cast<const char*>(events.data()), events.size()*sizeof(Event));
            accepted += events.size();
            ++done;
            if (done % 1000 == 0)
                std::cerr << "ATLAS progress " << done << '/' << jobs.size() << " rows " << accepted << '\n';
        }
    }
    std::cout << "ATLAS tasks " << done << '/' << jobs.size() << " evaluations " << evaluations
              << " events " << accepted << '\n';
    return output ? 0 : 5;
}
