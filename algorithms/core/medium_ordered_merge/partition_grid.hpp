// Jointly choose the cuts of a high-shell rank ordering. All arcs visit an
// unordered block with an exact endpoint frontier and a shared clock.
using EndpointClock=std::array<Clock,nodes>;
using EndpointFlags=std::array<bool,nodes>;

struct GridArc {
    int from,to;
    ChainGroup group;
    GroupBounds limits;
};

struct RankCut {
    std::bitset<nodes> visited;
    int count;
    bool before=false,after=false,polar=false;
};

std::vector<int> candidate_cuts(int n,int center,int step,int jitter,int tail) {
    std::vector<int> cuts{0,n};
    auto segment=[&](int lo,int hi) {
        const int count=std::max(1,int(std::round(double(hi-lo)/step)));
        for (int p=1;p<count;++p) {
            const int center=lo+(hi-lo)*p/count;
            for (int d=-jitter;d<=jitter;++d) if (lo<center+d && center+d<hi) cuts.push_back(center+d);
        }
    };
    segment(0,center);
    segment(center,n);
    if (tail && n-tail>center) cuts.push_back(n-tail);
    for (int d=-2*jitter-1;d<=2*jitter+1;++d) if (0<center+d && center+d<n) cuts.push_back(center+d);
    std::sort(cuts.begin(),cuts.end());
    cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
    return cuts;
}

std::vector<RankCut> joint_cuts(const Task& task,int step,int jitter,int tail) {
    std::vector<RankCut> result;
    const int gate_width=2*jitter+1;
    auto populate=[&](const auto& order,int center) {
        int total=0;
        std::bitset<nodes> visited;
        for (int cut:candidate_cuts(int(order.size()),center,step,jitter,tail)) {
            while (total<cut) visited.set(order[total++]);
            auto it=std::find_if(result.begin(),result.end(),[&](const RankCut& key){return key.visited==visited;});
            if (it==result.end()) {
                result.push_back({visited,cut});
                it=std::prev(result.end());
            }
            it->before|=cut<=center+gate_width;
            it->after|=cut>=center-gate_width;
            it->polar|=cut>0 && cut<int(order.size()) && std::abs(cut-center)<=gate_width;
        }
    };
    populate(task.order[0],task.center);
    for (const auto& [center,rank]:task.alternative_ranks) {
        if (center>4 && center<int(rank.size())-4) populate(rank,center);
    }
    std::stable_sort(result.begin(),result.end(),[](const auto& a,const auto& b){return a.count<b.count;});
    return result;
}

GroupBounds grid_relaxation(const GridArc& arc,const EndpointClock& next,const Profiles& atlas,int optional) {
    const auto& vertices=arc.group.vertices;
    const int n=int(vertices.size());
    GroupBounds bounds(n+1,PerVertex(n,empty_clock(unreachable)));
    for (int a=0;a<n;++a) bounds[n][a]=next[vertices[a]];
    for (int p=n-1;p>=1;--p) {
        for (int a=0;a<n;++a) for (int b=0;b<n;++b) if (a!=b) {
            chain_reverse(atlas,vertices[a],vertices[b],bounds[p+1][b],bounds[p][a],optional,false);
        }
    }
    return bounds;
}

PerVertex grid_entry(const GridArc& arc,const EndpointClock& from,const EndpointFlags& low,
                     const Profiles& atlas,int optional,Result& result) {
    const int n=int(arc.group.vertices.size());
    PerVertex initial(n,empty_clock(inf));
    for (int b=0;b<n;++b) {
        if (!arc.from) {
            if (arc.limits[1][b][optional]>=0.) initial[b][0]=0.;
            continue;
        }
        const int destination=arc.group.vertices[b];
        for (int a=0;a<nodes;++a) for (int e=0;e<=optional;++e) {
            if (!std::isfinite(from[a][e])) continue;
            const bool crossing=low[a]!=arc.group.inner;
            for (int special=int(crossing);special<=1;++special) {
                const int used=e+(crossing?0:special);
                if (used>optional || from[a][e]>=arc.limits[1][b][optional-used]) continue;
                ++result.lookups;
                const auto leg=lookup(profile(atlas,a,destination,special),from[a][e]);
                if (leg && leg->release<=arc.limits[1][b][optional-used]) {
                    initial[b][used]=std::min(initial[b][used],leg->release);
                }
            }
        }
    }
    return initial;
}

ChainStep grid_predecessor(const GridArc& arc,int b,double finish,int used,
                           const EndpointClock& from,const EndpointFlags& low,const Profiles& atlas) {
    for (int a=0;a<nodes;++a) {
        const bool crossing=low[a]!=arc.group.inner;
        for (int special=int(crossing);special<=1;++special) {
            const int cost=crossing?0:special;
            if (used<cost || !std::isfinite(from[a][used-cost])) continue;
            const auto leg=lookup(profile(atlas,a,b,special),from[a][used-cost]);
            if (leg && leg->release==finish) return {a,used-cost,leg->witness};
        }
    }
    std::abort();
}

Result optimize_grid(const Task& task,const Profiles& atlas,double deadline,int budget,int step,int jitter,int tail) {
    Result result;
    const auto& high=task.order[0];
    const int n=int(high.size()),center=task.center;
    if (task.blocks.size()!=3 || center<4 || center>n-4 || budget<4) return result;
    const int optional=budget-4;
    const auto cuts=joint_cuts(task,step,jitter,tail);
    const int terminal=2*int(cuts.size())+1;
    auto node=[](int consumed,int polar){return 1+2*consumed+polar;};
    std::vector<GridArc> edges;
    std::vector<std::vector<size_t>> outgoing(terminal+1);
    std::vector<EndpointFlags> possible(terminal+1);
    EndpointFlags low{};
    for (const auto& block:task.blocks) for (int a:block) low[a]=true;
    auto add=[&](int from,int to,const auto& before,const auto& after,bool inner) {
        outgoing[from].push_back(edges.size());
        std::vector<uint16_t> vertices(before,after);
        for (int a:vertices) possible[to][a]=true;
        edges.push_back({from,to,{std::move(vertices),inner},{}});
    };
    add(0,node(0,0),task.blocks[0].begin(),task.blocks[0].end(),true);
    for (size_t k=0;k<cuts.size();++k) {
        if (cuts[k].polar) {
            add(node(k,0),node(k,1),task.blocks[1].begin(),task.blocks[1].end(),true);
        }
        for (size_t next=k+1;next<cuts.size();++next) {
            const int size=cuts[next].count-cuts[k].count;
            if (size>std::max(20,tail)) break;
            if (size>20 && cuts[next].count!=n) continue;
            if (size<6 || (cuts[k].visited&~cuts[next].visited).any()) continue;
            const auto difference=cuts[next].visited&~cuts[k].visited;
            std::vector<uint16_t> group;
            for (int a:high) if (difference.test(a)) group.push_back(a);
            if (cuts[k].before && cuts[next].before) add(node(k,0),node(next,0),group.begin(),group.end(),false);
            if (cuts[k].after && cuts[next].after) add(node(k,1),node(next,1),group.begin(),group.end(),false);
        }
    }
    add(node(int(cuts.size())-1,1),terminal,task.blocks[2].begin(),task.blocks[2].end(),true);

    EndpointClock empty;
    empty.fill(empty_clock(unreachable));
    std::vector<EndpointClock> latest(terminal+1,empty);
    latest.back().fill(empty_clock(deadline));
    for (int from=terminal-1;from>=0;--from) for (size_t index:outgoing[from]) {
        auto& arc=edges[index];
        arc.limits=grid_relaxation(arc,latest[arc.to],atlas,optional);
        for (int a=0;a<nodes;++a) if (possible[from][a]) {
            for (size_t b=0;b<arc.group.vertices.size();++b) {
                chain_reverse(atlas,a,arc.group.vertices[b],arc.limits[1][b],latest[from][a],optional,
                              low[a]!=arc.group.inner);
            }
        }
    }

    empty.fill(empty_clock(inf));
    std::vector<EndpointClock> earliest(terminal+1,empty);
    using Parent=std::array<std::array<int,budgets>,nodes>;
    std::vector<Parent> parent(terminal+1);
    for (int from=0;from<terminal;++from) for (size_t index:outgoing[from]) {
        auto& arc=edges[index];
        const auto initial=grid_entry(arc,earliest[from],low,atlas,optional,result);
        if (std::none_of(initial.begin(),initial.end(),[](const Clock& c){return *std::min_element(c.begin(),c.end())<inf;})) continue;
        auto clocks=chain_subset(arc.group,atlas,initial,arc.limits,optional,result);
        const auto& vertices=arc.group.vertices;
        const uint32_t mask=(uint32_t(1)<<vertices.size())-1;
        for (size_t a=0;a<vertices.size();++a) for (int used=0;used<=optional;++used) {
            const double arrival=clocks.at(mask,int(a))[used];
            if (arrival>=earliest[arc.to][vertices[a]][used]) continue;
            earliest[arc.to][vertices[a]][used]=arrival;
            parent[arc.to][vertices[a]][used]=int(index);
            result.depth=std::max(result.depth,arc.to);
        }
    }
    int used=0,last=-1;
    for (int a=0;a<nodes;++a) for (int e=0;e<=optional;++e) if (earliest[terminal][a][e]<result.time) {
        result.time=earliest[terminal][a][e];
        last=a;
        used=e;
    }
    if (last<0) return result;
    result.exceptions=used+4;
    int current=terminal;
    while (current) {
        const auto& arc=edges[parent[current][last][used]];
        Result reconstruction;
        const auto initial=grid_entry(arc,earliest[arc.from],low,atlas,optional,reconstruction);
        auto clocks=chain_subset(arc.group,atlas,initial,arc.limits,optional,reconstruction);
        const auto& vertices=arc.group.vertices;
        const auto found=std::find(vertices.begin(),vertices.end(),last);
        if (found==vertices.end()) std::abort();
        int position=int(found-vertices.begin());
        trace_subset(arc.group,atlas,clocks,optional,position,used,result);
        if (arc.from) {
            const auto step=grid_predecessor(arc,vertices[position],initial[position][used],used,
                                             earliest[arc.from],low,atlas);
            last=step.endpoint;
            used=step.used;
            result.witnesses.push_back(step.witness);
        }
        current=arc.from;
    }
    std::reverse(result.route.begin(),result.route.end());
    std::reverse(result.witnesses.begin(),result.witnesses.end());
    return result;
}
