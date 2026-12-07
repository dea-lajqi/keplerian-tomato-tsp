// Exact, deadline-conditioned composition of unordered subsets. Included
// inside the engine's private namespace to reuse its transfer profiles.
struct ChainGroup {
    std::vector<uint16_t> vertices;
    bool inner;
};

constexpr int max_subset=22;

using PerVertex=std::vector<Clock>;
using GroupBounds=std::vector<PerVertex>;

Clock empty_clock(double value) {
    Clock result;
    result.fill(value);
    return result;
}

void chain_reverse(const Profiles& atlas,int a,int b,const Clock& after,Clock& before,
                   int optional,bool crossing) {
    if (!crossing) {
        propagate_back(atlas,a,b,after,before,optional);
        return;
    }
    const auto& leg=profile(atlas,a,b,1);
    if (leg.empty()) return;
    for (int e=0;e<=optional;++e) before[e]=std::max(before[e],latest_departure(leg,after[e]));
}

std::vector<GroupBounds> chain_bounds(const std::vector<ChainGroup>& groups,const Profiles& atlas,
                                      int optional,double deadline) {
    std::vector<GroupBounds> limits(groups.size());
    for (int g=int(groups.size())-1;g>=0;--g) {
        const auto& here=groups[g];
        const int n=int(here.vertices.size());
        auto& bound=limits[g];
        bound.assign(n+1,PerVertex(n,empty_clock(unreachable)));
        if (g+1==int(groups.size())) {
            for (auto& row:bound[n]) row.fill(deadline);
        } else {
            const auto& next=groups[g+1];
            for (int a=0;a<n;++a) {
                for (size_t b=0;b<next.vertices.size();++b) {
                    chain_reverse(atlas,here.vertices[a],next.vertices[b],limits[g+1][1][b],
                                  bound[n][a],optional,here.inner!=next.inner);
                }
            }
        }
        // Allow repeats to obtain admissible time bounds at each visit count.
        for (int visits=n-1;visits>=1;--visits) {
            for (int a=0;a<n;++a) for (int b=0;b<n;++b) if (a!=b) {
                chain_reverse(atlas,here.vertices[a],here.vertices[b],bound[visits+1][b],
                              bound[visits][a],optional,false);
            }
        }
    }
    return limits;
}

struct SubsetClocks {
    const int resource_count;
    const uint32_t stride;
    std::vector<double> table;

    SubsetClocks(int n,int optional)
        :resource_count(optional+1),stride(uint32_t(1)<<(n-1)),table(size_t(n)*stride*resource_count,inf) {}

    double* at(uint32_t mask,int last) {
        const uint32_t lower=(uint32_t(1)<<last)-1;
        const uint32_t compact=(mask&lower)|((mask>>1)&~lower);
        return table.data()+(size_t(last)*stride+compact)*resource_count;
    }
};

SubsetClocks chain_subset(const ChainGroup& group,const Profiles& atlas,const PerVertex& initial,
                          const GroupBounds& bound,int optional,Result& result) {
    const auto& vertices=group.vertices;
    const int n=int(vertices.size());
    const uint32_t all=(uint32_t(1)<<n)-1;
    SubsetClocks clocks(n,optional);
    std::array<std::array<const std::vector<Arc>*,max_subset>,max_subset> normal{},extra{};
    std::array<uint32_t,max_subset> outgoing{};
    for (int a=0;a<n;++a) {
        std::copy_n(initial[a].begin(),optional+1,clocks.at(uint32_t(1)<<a,a));
        for (int b=0;b<n;++b) if (a!=b) {
            normal[a][b]=&profile(atlas,vertices[a],vertices[b],0);
            extra[a][b]=&profile(atlas,vertices[a],vertices[b],1);
            if (!normal[a][b]->empty() || (optional && !extra[a][b]->empty())) outgoing[a]|=uint32_t(1)<<b;
        }
    }
    for (uint32_t mask=1;mask<all;++mask) {
        const int visits=__builtin_popcount(mask);
        const auto& deadline=bound[visits+1];
        for (uint32_t endpoints=mask;endpoints;endpoints&=endpoints-1) {
            const int a=__builtin_ctz(endpoints);
            const auto* now=clocks.at(mask,a);
            const uint32_t remaining=outgoing[a]&~mask;
            if (!remaining || (now[0]==inf && (optional==0 || (now[1]==inf && (optional==1 || now[2]==inf))))) continue;
            ++result.states;
            for (uint32_t choices=remaining;choices;choices&=choices-1) {
                const int b=__builtin_ctz(choices);
                auto* next=clocks.at(mask|(uint32_t(1)<<b),b);
                double dominates=inf;
                for (int e=0;e<=optional;++e) {
                    if (now[e]>=dominates) continue;
                    dominates=now[e];
                    if (now[e]>=deadline[b][optional-e]) continue;
                    auto apply=[&](const auto& arcs,int spent) {
                        if (arcs.empty()) return;
                        ++result.lookups;
                        const auto leg=lookup(arcs,now[e]);
                        if (leg && leg->release<=deadline[b][optional-spent]) next[spent]=std::min(next[spent],leg->release);
                    };
                    if (now[e]<next[e]) apply(*normal[a][b],e);
                    if (e<optional && now[e]<next[e+1] && now[e]<deadline[b][optional-e-1]) apply(*extra[a][b],e+1);
                }
            }
        }
    }
    return clocks;
}

struct ChainStep { int endpoint,used; uint32_t witness; };

ChainStep chain_predecessor(const Profiles& atlas,int destination,double finish,int used,
                            const std::vector<uint16_t>& last,const PerVertex& earlier,bool crossing) {
    for (size_t i=0;i<last.size();++i) {
        for (int special=int(crossing);special<=1;++special) {
            const int cost=crossing?0:special;
            if (cost>used) continue;
            const auto leg=lookup(profile(atlas,last[i],destination,special),earlier[i][used-cost]);
            if (leg && leg->release==finish) return {int(i),used-cost,leg->witness};
        }
    }
    std::abort();
}

void trace_subset(const ChainGroup& group,const Profiles& atlas,SubsetClocks& clocks,
                  int optional,int& last,int& used,Result& result) {
    const int n=int(group.vertices.size());
    uint32_t mask=(uint32_t(1)<<n)-1;
    PerVertex earlier(n);
    while (true) {
        const int b=group.vertices[last];
        const double finish=clocks.at(mask,last)[used];
        result.route.push_back(b);
        mask^=uint32_t(1)<<last;
        if (!mask) break;
        std::fill(earlier.begin(),earlier.end(),empty_clock(inf));
        for (uint32_t choices=mask;choices;choices&=choices-1) {
            const int candidate=__builtin_ctz(choices);
            std::copy_n(clocks.at(mask,candidate),optional+1,earlier[candidate].begin());
        }
        const auto step=chain_predecessor(atlas,b,finish,used,group.vertices,earlier,false);
        last=step.endpoint;
        used=step.used;
        result.witnesses.push_back(step.witness);
    }
}

Result compose_subsets(const Task& task,const Profiles& atlas,double deadline,int budget) {
    std::vector<ChainGroup> groups;
    int crossing=0;
    for (int i=0;i<task.streams;++i) {
        const auto& tokens=task.order[i];
        const bool inner=tokens.front()>=nodes;
        auto vertices=tokens;
        if (inner) {
            const auto& block=task.blocks[tokens.front()-nodes];
            vertices.assign(block.begin(),block.end());
        }
        if (vertices.size()>20 || (inner && tokens.size()!=1)) return {};
        if (i && groups.back().inner!=inner) ++crossing;
        groups.push_back({std::move(vertices),inner});
    }
    if (crossing>budget || budget-crossing>2) return {};
    const int optional=budget-crossing;
    const auto bounds=chain_bounds(groups,atlas,optional,deadline);
    std::vector<PerVertex> begins,ends;
    Result result;
    for (size_t g=0;g<groups.size();++g) {
        const auto& here=groups[g];
        const auto& bound=bounds[g];
        const int n=int(here.vertices.size());
        PerVertex begin(n,empty_clock(inf));
        for (int b=0;b<n;++b) {
            if (!g) {
                if (bound[1][b][optional]>=0.) begin[b][0]=0.;
                continue;
            }
            const auto& previous=groups[g-1];
            const bool shell_change=here.inner!=previous.inner;
            for (size_t a=0;a<previous.vertices.size();++a) for (int used=0;used<=optional;++used) {
                for (int special=int(shell_change);special<=1;++special) {
                    const int next=used+(shell_change?0:special);
                    if (next>optional || ends.back()[a][used]>=bound[1][b][optional-next]) continue;
                    ++result.lookups;
                    const auto event=lookup(profile(atlas,previous.vertices[a],here.vertices[b],special),ends.back()[a][used]);
                    if (event && event->release<=bound[1][b][optional-next]) begin[b][next]=std::min(begin[b][next],event->release);
                }
            }
        }
        if (std::none_of(begin.begin(),begin.end(),[&](const Clock& a){return std::isfinite(*std::min_element(a.begin(),a.end()));})) return result;
        auto clocks=chain_subset(here,atlas,begin,bound,optional,result);
        PerVertex end(n,empty_clock(inf));
        const uint32_t all=(uint32_t(1)<<n)-1;
        for (int a=0;a<n;++a) std::copy_n(clocks.at(all,a),optional+1,end[a].begin());
        begins.push_back(std::move(begin));
        ends.push_back(std::move(end));
        result.depth=int(g)+1;
    }
    int used=0,last=-1;
    for (size_t a=0;a<ends.back().size();++a) for (int e=0;e<=optional;++e) {
        if (ends.back()[a][e]<result.time) {
            used=e;
            last=int(a);
            result.time=ends.back()[a][e];
        }
    }
    if (last<0) return result;
    result.exceptions=used+crossing;
    for (int g=int(groups.size())-1;g>=0;--g) {
        const auto& here=groups[g];
        Result reconstruction;
        auto clocks=chain_subset(here,atlas,begins[g],bounds[g],optional,reconstruction);
        trace_subset(here,atlas,clocks,optional,last,used,result);
        if (g) {
            const auto& previous=groups[g-1];
            const auto step=chain_predecessor(atlas,here.vertices[last],begins[g][last][used],used,
                                              previous.vertices,ends[g-1],previous.inner!=here.inner);
            last=step.endpoint;
            used=step.used;
            result.witnesses.push_back(step.witness);
        }
    }
    std::reverse(result.route.begin(),result.route.end());
    std::reverse(result.witnesses.begin(),result.witnesses.end());
    return result;
}
