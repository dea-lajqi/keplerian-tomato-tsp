#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {
constexpr int N=49,B=5;
constexpr uint64_t all=(uint64_t(1)<<N)-1;
constexpr uint32_t missing=std::numeric_limits<uint32_t>::max();
using Mask=uint64_t;
Mask bit(int v) { return Mask(1)<<v; }
int first(Mask mask) { return __builtin_ctzll(mask); }
int count(Mask mask) { return __builtin_popcountll(mask); }

struct Event { uint32_t departure,arrival,id; };
using Profiles=std::array<std::vector<Event>,2*N*N>;
const auto& profile(const Profiles& p,int a,int b,int e) { return p[(e*N+a)*N+b]; }
const Event* lookup(const Profiles& p,int a,int b,int e,uint32_t ready) {
    const auto& r=profile(p,a,b,e);
    auto it=std::lower_bound(r.begin(),r.end(),ready,[](const Event& x,uint32_t t){return x.departure<t;});
    return it==r.end()?nullptr:&*it;
}

struct State {
    Mask visited;
    uint32_t epoch,parent;
    std::array<uint32_t,3> witness;
    uint8_t end,used,length;
};
uint64_t key(const State& x) { return x.visited|(uint64_t(x.end+64*x.used)<<N); }

struct Side {
    std::vector<State> trace;
    std::vector<uint32_t> cut;
    uint64_t lookups=0,pruned=0;
    bool complete=true;
};

struct Geometry {
    std::array<Mask,N> nominal,eligible;
    std::array<Mask,3> groups;
    Mask low=0;

    bool extendable(Mask missing_targets,int last,int spare) const {
        int groups_left=0;
        for (auto g:groups) groups_left+=(missing_targets&g)!=0;
        const bool inner=low&bit(last);
        const int crossings=groups_left ? 2*groups_left-int(!inner) : int(inner && missing_targets);
        if (crossings>spare) return false;
        if (!missing_targets) return true;
        if (!(eligible[last]&missing_targets)) return false;
        Mask active=missing_targets|bit(last);
        int deficits=(nominal[last]&missing_targets)?0:1;
        for (auto rest=missing_targets;rest;rest&=rest-1) {
            const auto a=first(rest);
            if (!(eligible[a]&active)) return false;
            deficits+=std::max(0,2-count(nominal[a]&active));
        }
        if (deficits>1+2*spare) return false;
        int pieces=0;
        while (active) {
            if (++pieces>spare+1) return false;
            Mask stack=bit(first(active));
            active^=stack;
            while (stack) {
                const auto a=first(stack);
                stack&=stack-1;
                const auto newly=nominal[a]&active;
                active^=newly;
                stack|=newly;
            }
        }
        return true;
    }
};

Side enumerate(const Profiles& p,const Geometry& g,int cut_lo,int cut_hi,uint32_t cap_epoch,size_t limit,double seconds) {
    using Table=std::unordered_map<uint64_t,State>;
    std::array<Table,N+1> pending;
    Side result;
    auto start=std::chrono::steady_clock::now();
    auto timed_out=[&]{return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds;};
    uint64_t updates=0;
    auto submit=[&](const State& x) {
        const int depth=count(x.visited);
        if (depth>cut_hi || x.epoch>cap_epoch) return;
        auto& layer=pending[depth];
        auto saved=layer.find(key(x));
        if (saved!=layer.end() && saved->second.epoch<=x.epoch) return;
        if (saved==layer.end() && !g.extendable(all^x.visited,x.end,B-x.used)) {++result.pruned;return;}
        if (saved==layer.end()) layer.emplace(key(x),x);
        else saved->second=x;
        ++updates;
    };
    auto singleton=[&](const State& s,int b,uint32_t parent) {
        const auto* ordinary=lookup(p,s.end,b,0,s.epoch);
        ++result.lookups;
        if (ordinary) submit({s.visited|bit(b),ordinary->arrival,parent,{ordinary->id,0,0},uint8_t(b),s.used,1});
        if (s.used==B) return;
        const auto* extra=lookup(p,s.end,b,1,s.epoch);
        ++result.lookups;
        if (extra && (!ordinary || extra->arrival<ordinary->arrival)) {
            submit({s.visited|bit(b),extra->arrival,parent,{extra->id,0,0},uint8_t(b),uint8_t(s.used+1),1});
        }
    };
    auto visit=[&](const State& s,Mask group,uint32_t parent) {
        std::array<int,3> order;
        int i=0;
        for (auto rem=group;rem;rem&=rem-1) order[i++]=first(rem);
        const bool opening=parent==missing;
        do {
            auto walk=[&](auto&& self,int j,int a,uint32_t epoch,int used,std::array<uint32_t,3> ids)->void {
                if (j==3) {
                    submit({s.visited|group,epoch,parent,ids,uint8_t(a),uint8_t(used),uint8_t(opening?2:3)});
                    return;
                }
                const int b=order[j];
                const auto* nominal=lookup(p,a,b,0,epoch);
                ++result.lookups;
                if (nominal && nominal->arrival<=cap_epoch) {
                    ids[j-int(opening)]=nominal->id;
                    self(self,j+1,b,nominal->arrival,used,ids);
                }
                if (used==B) return;
                const auto* extra=lookup(p,a,b,1,epoch);
                ++result.lookups;
                if (extra && (!nominal || extra->arrival<nominal->arrival) && extra->arrival<=cap_epoch) {
                    ids[j-int(opening)]=extra->id;
                    self(self,j+1,b,extra->arrival,used+1,ids);
                }
            };
            walk(walk,int(opening),opening?order[0]:s.end,s.epoch,s.used,{});
        } while (std::next_permutation(order.begin(),order.end()));
    };
    for (int a=0;a<N;++a) if (!(g.low&bit(a))) submit({bit(a),0,missing,{},uint8_t(a),0,0});
    for (auto group:g.groups) visit({},group,missing);
    for (int depth=1;depth<=cut_hi;++depth) {
        Table layer;
        layer.swap(pending[depth]);
        for (const auto& [sig,x]:layer) {
            if (updates>=limit || timed_out()) {result.complete=false;return result;}
            bool dominated=false;
            for (int e=1;e<=x.used;++e) {
                const auto earlier=layer.find(sig-(uint64_t(64*e)<<N));
                if (earlier!=layer.end() && earlier->second.epoch<=x.epoch) {dominated=true;break;}
            }
            if (dominated) continue;
            const auto id=uint32_t(result.trace.size());
            result.trace.push_back(x);
            if (depth>=cut_lo) result.cut.push_back(id);
            if (depth==cut_hi) continue;
            const auto remaining=all^x.visited;
            for (Mask queue=remaining&~g.low&g.eligible[x.end];queue;queue&=queue-1) singleton(x,first(queue),id);
            if (depth+3<=cut_hi) for (auto group:g.groups) {
                if ((group&remaining)==group && (group&g.eligible[x.end])) visit(x,group,id);
            }
        }
    }
    return result;
}

std::vector<uint32_t> trace(const Side& side,uint32_t id) {
    std::vector<uint32_t> events;
    while (id!=missing) {
        const auto& s=side.trace[id];
        for (int i=s.length-1;i>=0;--i) events.push_back(s.witness[i]);
        id=s.parent;
    }
    std::reverse(events.begin(),events.end());
    return events;
}
}

int main(int argc,char** argv) {
    if (argc!=9) return 2;
    std::ifstream in(argv[1],std::ios::binary),clocks(argv[2],std::ios::binary),raw_geometry(argv[3],std::ios::binary);
    const int split=std::stoi(argv[4]),width=std::stoi(argv[5]);
    const auto limit=std::stoull(argv[6]);
    const double seconds=std::stod(argv[7]);
    const double draft_gap=std::stod(argv[8]);
    Geometry g;
    raw_geometry.read(reinterpret_cast<char*>(g.nominal.data()),sizeof(g.nominal));
    raw_geometry.read(reinterpret_cast<char*>(g.eligible.data()),sizeof(g.eligible));
    raw_geometry.read(reinterpret_cast<char*>(g.groups.data()),sizeof(g.groups));
    for (auto group:g.groups) g.low|=group;
    clocks.seekg(0,std::ios::end);
    const size_t length=clocks.tellg()/sizeof(double);
    clocks.seekg(0);
    std::vector<double> times(length);
    clocks.read(reinterpret_cast<char*>(times.data()),length*sizeof(double));
    const uint32_t last=length-1;
    Profiles p,r;
    for (int e=0;e<2;++e) for (int a=0;a<N;++a) for (int b=0;b<N;++b) {
        uint32_t n=0;
        in.read(reinterpret_cast<char*>(&n),sizeof(n));
        auto& row=p[(e*N+a)*N+b];
        row.resize(n);
        in.read(reinterpret_cast<char*>(row.data()),row.size()*sizeof(Event));
        auto& back=r[(e*N+b)*N+a];
        back.reserve(row.size());
        for (auto x=row.rbegin();x!=row.rend();++x) back.push_back({last-x->arrival,last-x->departure,x->id});
    }
    if (!in || !clocks || !raw_geometry || length<2) return 3;
    const auto f=enumerate(p,g,split-width,split+width,last,limit,seconds);
    const auto b=enumerate(r,g,N-split-width,N-split+width,last,limit,seconds);
    std::unordered_multimap<Mask,uint32_t> index;
    index.reserve(b.cut.size());
    for (auto id:b.cut) index.emplace(b.trace[id].visited,id);
    uint64_t joins=0,feasible=0,boxes=0;
    struct Join { uint32_t left,right,witness; };
    std::vector<Join> matches;
    struct Draft { Join join; double gap; };
    std::unordered_map<uint64_t,Draft> drafts;
    std::unordered_map<uint64_t,std::pair<uint32_t,uint32_t>> windows;
    for (auto id:f.cut) {
        const auto& a=f.trace[id];
        const auto [lo,hi]=index.equal_range(all^a.visited);
        for (auto k=lo;k!=hi;++k) {
            const auto& q=b.trace[k->second];
            if (a.used+q.used>B) continue;
            const auto left_time=times[a.epoch],right_time=times[last-q.epoch];
            if (left_time>right_time+draft_gap) continue;
            ++joins;
            for (int e=0;e<=std::min(1,B-a.used-q.used);++e) {
                if (!((e?g.eligible[a.end]:g.nominal[a.end])&bit(q.end))) continue;
                const auto* event=lookup(p,a.end,q.end,e,a.epoch);
                if (event && event->arrival<=last-q.epoch) {
                    ++feasible;
                    if (matches.size()<120) matches.push_back({id,k->second,event->id});
                    continue;
                }
                if (draft_gap>0.) {
                    const auto& alternatives=profile(p,a.end,q.end,e);
                    auto candidate=std::lower_bound(alternatives.begin(),alternatives.end(),left_time-draft_gap,
                            [&](const Event& cell,double ready){return times[cell.departure]<ready;});
                    double least=draft_gap;
                    uint32_t witness=missing;
                    for (;candidate!=alternatives.end() && times[candidate->arrival]<=right_time+draft_gap;++candidate) {
                        const double gap=std::max(0.,left_time-times[candidate->departure])+
                                         std::max(0.,times[candidate->arrival]-right_time);
                        if (gap<least) {least=gap;witness=candidate->id;}
                    }
                    if (witness!=missing) {
                        const uint64_t bucket=uint64_t(left_time*2)*2*N*N+(e*N+a.end)*N+q.end;
                        const Draft proposed{{id,k->second,witness},least};
                        auto [it,inserted]=drafts.emplace(bucket,proposed);
                        if (!inserted && least<it->second.gap) it->second=proposed;
                    }
                }
                if (times[last-q.epoch]-times[a.epoch]<.001) continue;
                ++boxes;
                // Retain the widest binding clock rectangle in each 1/8-day ready bin.
                const uint64_t bucket=uint64_t(times[a.epoch]*8)*2*N*N+(e*N+a.end)*N+q.end;
                auto [found,inserted]=windows.emplace(bucket,std::pair{a.epoch,last-q.epoch});
                if (!inserted && times[found->second.second]-times[found->second.first]<times[last-q.epoch]-times[a.epoch]) {
                    found->second={a.epoch,last-q.epoch};
                }
            }
        }
    }
    auto print=[&](Join j) {
        const auto left=trace(f,j.left),right=trace(b,j.right);
        if (left.size()+right.size()+1!=N-1) std::abort();
        for (auto id:left) std::cout<<' '<<id;
        std::cout<<' '<<j.witness;
        for (auto it=right.rbegin();it!=right.rend();++it) std::cout<<' '<<*it;
        std::cout<<'\n';
    };
    for (auto j:matches) {std::cout<<"ROUTE";print(j);}
    std::vector<Draft> ranked;
    for (const auto& [bucket,draft]:drafts) ranked.push_back(draft);
    std::sort(ranked.begin(),ranked.end(),[](const Draft& x,const Draft& y){
        if (x.gap!=y.gap) return x.gap<y.gap;
        return x.join.witness<y.join.witness;
    });
    for (size_t i=0;i<std::min<size_t>(ranked.size(),280);++i) {
        std::cout.precision(17);
        std::cout<<"DRAFT "<<ranked[i].gap;
        print(ranked[i].join);
    }
    for (const auto& [bucket,window]:windows) {
        const int pair=bucket%(2*N*N);
        std::cout<<"WINDOW "<<(pair/N)%N<<' '<<pair%N<<' '<<pair/(N*N)<<' '<<window.first<<' '<<window.second<<'\n';
    }
    std::cerr<<"FRAGMENT COMPLETE "<<f.complete<<' '<<b.complete<<" labels "<<f.trace.size()<<' '<<b.trace.size()
             <<" lookups "<<f.lookups+b.lookups<<" pruned "<<f.pruned+b.pruned<<" intersections "<<joins
             <<" feasible "<<feasible<<" windows "<<boxes<<' '<<windows.size()<<" drafts "<<drafts.size()<<'\n';
}
