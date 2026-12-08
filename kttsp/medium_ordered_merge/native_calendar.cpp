#include "lambert_interface.hpp"
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using Vec=kep_toolbox::array3D;
constexpr int nodes=181;
constexpr double mu=4.9048695e12,day=86400.,minimum=.0100000001;
constexpr double infinity=std::numeric_limits<double>::infinity();

struct State { Vec position,velocity; };
static_assert(sizeof(State)==48);
struct Row { double source,dest,depart,flight,cost; };
struct Job { int a,b,d0,d1,step,lag,cap; };
struct Arc { double departure,arrival; uint32_t data,reserved; };
static_assert(sizeof(Arc)==24);
using Profiles=std::array<std::vector<Arc>,2*nodes*nodes>;

double dot(const Vec& a,const Vec& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
Vec cross(const Vec& a,const Vec& b) {
    return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
}
double norm(const Vec& a) { return std::sqrt(dot(a,a)); }
double distance(const Vec& a,const Vec& b) { return norm({a[0]-b[0],a[1]-b[1],a[2]-b[2]}); }

double transfer(const State& a,const State& b,double flight,double cap) {
    const Vec angular=cross(a.position,b.position);
    const double scale=norm(angular);
    if (!scale || !angular[2]) return infinity;
    const double da=dot(a.velocity,angular)/scale,db=dot(b.velocity,angular)/scale;
    if (std::abs(da)+std::abs(db)>cap) return infinity;
    const double sign=std::copysign(1.,angular[2]);
    const double ta=sign*dot(a.velocity,cross(angular,a.position))/(scale*norm(a.position));
    const double tb=sign*dot(b.velocity,cross(angular,b.position))/(scale*norm(b.position));
    double best=infinity;
    for (int cw=0;cw<2;++cw) {
        const double sense=cw?-1.:1.;
        if (std::hypot(da,std::min(0.,sense*ta))+std::hypot(db,std::min(0.,sense*tb))>cap) continue;
        try {
            kep_toolbox::lambert_problem orbit(a.position,b.position,flight*day,mu,cw,20);
            auto& initial=orbit.get_v1();
            auto& final=orbit.get_v2();
            for (size_t k=0;k<initial.size();++k) {
                best=std::min(best,distance(a.velocity,initial[k])+distance(b.velocity,final[k]));
            }
        } catch (const std::exception&) {
            continue;
        }
    }
    return best;
}
}

int main(int argc,char** argv) {
    if (argc!=7 && argc!=8) return 2;
    const int grid=std::stoi(argv[4]);
    const int ticks=std::stoi(argv[6]);
    omp_set_num_threads(std::stoi(argv[5]));
    std::ifstream file(argv[1],std::ios::binary),jobs_file(argv[2]);
    std::ofstream out(argv[3],std::ios::binary);
    std::vector<State> dep(size_t(grid)*nodes),arr(size_t(grid)*nodes);
    file.read(reinterpret_cast<char*>(dep.data()),dep.size()*sizeof(State));
    file.read(reinterpret_cast<char*>(arr.data()),arr.size()*sizeof(State));
    Job job;
    std::vector<Job> jobs;
    while (jobs_file>>job.a>>job.b>>job.d0>>job.d1>>job.step>>job.lag>>job.cap) jobs.push_back(job);
    if (!file || !out || jobs.empty()) return 3;
    Profiles known;
    if (argc==8) {
        std::ifstream profiles(argv[7],std::ios::binary);
        for (auto& row:known) {
            uint32_t count=0;
            profiles.read(reinterpret_cast<char*>(&count),sizeof(count));
            row.resize(count);
            profiles.read(reinterpret_cast<char*>(row.data()),row.size()*sizeof(Arc));
        }
        if (!profiles) return 5;
    }
    size_t completed=0,evaluations=0,saved=0;
    const double start=omp_get_wtime();
    #pragma omp parallel for schedule(dynamic,1)
    for (size_t k=0;k<jobs.size();++k) {
        const auto& q=jobs[k];
        std::vector<Row> rows;
        size_t samples=0;
        int latest_finish=grid;
        const double cap=q.cap-.004;
        const auto& ordinary=known[q.a*nodes+q.b];
        const auto& exceptional=known[(nodes+q.a)*nodes+q.b];
        auto ordinal=ordinary.size(),extra=exceptional.size();
        for (int d=q.d1;d>=q.d0;d-=q.step) {
            const double ready=double(d)/ticks;
            while (ordinal && ordinary[ordinal-1].departure>=ready) --ordinal;
            while (q.cap==600 && extra && exceptional[extra-1].departure>=ready) --extra;
            double measured_deadline=infinity;
            if (ordinal<ordinary.size()) measured_deadline=ordinary[ordinal].arrival;
            if (q.cap==600 && extra<exceptional.size()) measured_deadline=std::min(measured_deadline,exceptional[extra].arrival);
            int max_lag=std::min({q.lag,grid-1-d,latest_finish-d-1});
            if (std::isfinite(measured_deadline)) {
                max_lag=std::min(max_lag,int(std::floor((measured_deadline-ready-minimum+1e-10)*ticks)));
            }
            for (int lag=0;lag<=max_lag;lag+=((ticks>256 && q.step<=2) || lag<3*ticks/8?1:3)) {
                const double duration=minimum+double(lag)/ticks;
                ++samples;
                const double value=transfer(dep[size_t(q.a)*grid+d],arr[size_t(q.b)*grid+d+lag],duration,cap);
                if (value<=cap) {
                    latest_finish=d+lag;
                    rows.push_back({double(q.a),double(q.b),double(d)/ticks,duration,value});
                    break;
                }
            }
        }
        #pragma omp critical
        {
            ++completed;
            evaluations+=samples;
            saved+=rows.size();
            out.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(Row));
            if (completed%60==0 || completed==jobs.size()) {
                std::cout<<"CALENDAR "<<completed<<'/'<<jobs.size()<<" cells "<<evaluations
                         <<" rows "<<saved<<" seconds "<<omp_get_wtime()-start<<std::endl;
                out.flush();
            }
        }
    }
    return out?0:4;
}
