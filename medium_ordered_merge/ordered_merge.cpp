#include <omp.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
constexpr int nodes=181;
constexpr int max_streams=13;
constexpr int max_exceptions=6;
constexpr int budgets=max_exceptions+1;
constexpr auto missing=std::numeric_limits<uint32_t>::max();
constexpr auto inf=std::numeric_limits<double>::infinity();

struct Arc {
    double departure,release;
    uint32_t witness,padding;
};
static_assert(sizeof(Arc)==24);

using Profiles=std::array<std::vector<Arc>,2*nodes*nodes>;

struct Task {
    uint32_t id;
    int streams;
    std::array<std::vector<uint16_t>,max_streams> order;
    std::vector<std::vector<uint8_t>> blocks;
    int terminal=-1;
    int center=0;
    std::vector<std::pair<int,std::vector<uint16_t>>> alternative_ranks;
};

struct Label {
    double clock=inf;
    uint32_t witness=missing;
    uint8_t predecessor=255;
    uint8_t spent=0;
};
static_assert(sizeof(Label)==16);

struct Result {
    double time=inf;
    uint64_t states=0,lookups=0;
    int exceptions=0,depth=0;
    std::vector<int> route;
    std::vector<uint32_t> witnesses;
};

const std::vector<Arc>& profile(const Profiles& atlas,int a,int b,int extra) {
    return atlas[(extra*nodes+a)*nodes+b];
}

const Arc* lookup(const std::vector<Arc>& profile,double clock) {
    auto a=std::lower_bound(profile.begin(),profile.end(),clock,
                            [](const Arc& arc,double ready){return arc.departure<ready;});
    return a==profile.end()?nullptr:&*a;
}

int entry(const Task& task,int token) {
    return token<nodes?token:task.blocks[token-nodes].front();
}

int exit(const Task& task,int token) {
    return token<nodes?token:task.blocks[token-nodes].back();
}

using Clock=std::array<double,budgets>;
using LegParents=std::array<Label,budgets>;

Clock enter_block(const std::vector<uint8_t>& block,const Profiles& atlas,int incoming,
                  double ready,int spent,double limit,int budget,uint64_t& lookups,std::vector<LegParents>* trace=nullptr) {
    Clock now;
    now.fill(inf);
    now[spent]=ready;
    for (int b:block) {
        Clock next;
        next.fill(inf);
        LegParents parents;
        if (incoming<0) {
            next=now;
        } else {
            const auto& nominal=profile(atlas,incoming,b,0);
            const auto& extra=profile(atlas,incoming,b,1);
            if (!nominal.empty() || !extra.empty()) {
                double earlier=inf;
                for (int e=spent;e<=budget;++e) {
                    if (now[e]>=earlier) continue;
                    earlier=now[e];
                    auto accept=[&](const Arc* arc,int cost) {
                        if (!arc || arc->release>limit || arc->release>=next[e+cost]) return;
                        next[e+cost]=arc->release;
                        parents[e+cost]={arc->release,arc->witness,0,uint8_t(e)};
                    };
                    accept(lookup(nominal,now[e]),0);
                    ++lookups;
                    if (e<budget) {
                        accept(lookup(extra,now[e]),1);
                        ++lookups;
                    }
                }
            }
        }
        if (trace) trace->push_back(parents);
        if (std::all_of(next.begin(),next.end(),[](double v){return !std::isfinite(v);})) return next;
        incoming=b;
        now=next;
    }
    return now;
}

Result merge(const Task& task,const Profiles& atlas,double deadline,uint32_t cell_limit,int budget) {
    const int streams=task.streams;
    uint32_t cells=1;
    std::array<uint32_t,max_streams> stride{},length{},pos{};
    for (int r=0;r<streams;++r) {
        stride[r]=cells;
        length[r]=task.order[r].size();
        if (cells>cell_limit/(length[r]+1)) return {};
        cells*=length[r]+1;
    }
    std::vector<Label> table(size_t(cells)*streams*budgets);
    std::vector<uint8_t> active(cells,false);
    auto label=[&](uint32_t cell,int deck,int spent)->Label& {
        return table[(size_t(cell)*streams+deck)*budgets+spent];
    };
    Result result;
    for (int r=0;r<streams;++r) {
        int token=task.order[r][0];
        if (token==task.terminal && cells-1!=stride[r]) continue;
        if (token<nodes) {
            active[stride[r]]=true;
            label(stride[r],r,0).clock=0.;
        } else {
            const auto clocks=enter_block(task.blocks[token-nodes],atlas,-1,0.,0,deadline,budget,result.lookups);
            for (int e=0;e<=budget;++e) {
                if (!std::isfinite(clocks[e])) continue;
                active[stride[r]]=true;
                label(stride[r],r,e)={clocks[e],missing,255,0};
            }
        }
    }
    for (uint32_t cell=1;cell<cells-1;++cell) {
        if (!active[cell]) continue;
        ++result.states;
        for (int r=0;r<streams;++r) pos[r]=(cell/stride[r])%(length[r]+1);
        for (int from=0;from<streams;++from) {
            if (!pos[from]) continue;
            const auto a=exit(task,task.order[from][pos[from]-1]);
            for (int to=0;to<streams;++to) {
                if (pos[to]==length[to]) continue;
                const int token=task.order[to][pos[to]];
                const auto b=entry(task,token);
                const auto& normal=profile(atlas,a,b,0);
                const auto& special=profile(atlas,a,b,1);
                if (normal.empty() && special.empty()) continue;
                const uint32_t next=cell+stride[to];
                if (token==task.terminal && next!=cells-1) continue;
                double dominant=inf;
                for (int e=0;e<=budget;++e) {
                    const auto current=label(cell,from,e).clock;
                    if (current>=dominant) continue;
                    dominant=current;
                    if (token>=nodes) {
                        const auto clocks=enter_block(task.blocks[token-nodes],atlas,a,current,e,deadline,budget,result.lookups);
                        for (int used=e;used<=budget;++used) {
                            auto& destination=label(next,to,used);
                            if (clocks[used]>=destination.clock) continue;
                            destination={clocks[used],missing,uint8_t(from),uint8_t(e)};
                            active[next]=true;
                        }
                        continue;
                    }
                    result.lookups+=1+(e<budget);
                    const Arc* first=lookup(normal,current);
                    auto accept=[&](const Arc* event,int extra) {
                        if (!event || event->release>deadline) return;
                        auto& destination=label(next,to,e+extra);
                        if (event->release>=destination.clock) return;
                        destination={event->release,event->witness,uint8_t(from),uint8_t(e)};
                        active[next]=true;
                    };
                    accept(first,0);
                    if (e<budget) {
                        const Arc* second=lookup(special,current);
                        if (second && (!first || second->release<first->release)) accept(second,1);
                    }
                }
            }
        }
    }
    int last=-1;
    uint32_t cell=cells-1;
    for (int e=0;e<=budget;++e) for (int r=0;r<streams;++r) {
        if (label(cell,r,e).clock<result.time) {
            result.time=label(cell,r,e).clock;
            result.exceptions=e;
            last=r;
        }
    }
    int e=result.exceptions;
    while (last>=0 && cell) {
        pos[last]=(cell/stride[last])%(length[last]+1);
        const int token=task.order[last][pos[last]-1];
        const auto record=label(cell,last,e);
        const auto previous_cell=cell-stride[last];
        const int previous=record.predecessor==255?-1:record.predecessor;
        if (token<nodes) {
            result.route.push_back(token);
            if (record.witness!=missing) result.witnesses.push_back(record.witness);
        } else {
            int a=-1;
            double ready=0.;
            if (previous>=0) {
                const auto place=(previous_cell/stride[previous])%(length[previous]+1)-1;
                a=exit(task,task.order[previous][place]);
                ready=label(previous_cell,previous,record.spent).clock;
            }
            const auto& block=task.blocks[token-nodes];
            std::vector<LegParents> trace;
            const auto control=enter_block(block,atlas,a,ready,record.spent,deadline,budget,result.lookups,&trace);
            if (control[e]!=record.clock) std::abort();
            result.route.insert(result.route.end(),block.rbegin(),block.rend());
            for (auto leg=trace.rbegin();leg!=trace.rend();++leg) {
                const auto parent=(*leg)[e];
                if (parent.witness==missing) break;
                result.witnesses.push_back(parent.witness);
                e=parent.spent;
            }
        }
        cell=previous_cell;
        last=previous;
        e=record.spent;
    }
    std::reverse(result.route.begin(),result.route.end());
    std::reverse(result.witnesses.begin(),result.witnesses.end());
    return result;
}

constexpr double unreachable=-inf;

double latest_departure(const std::vector<Arc>& arcs,double deadline) {
    auto i=std::upper_bound(arcs.begin(),arcs.end(),deadline,
                            [](double time,const Arc& arc){return time<arc.release;});
    return i==arcs.begin()?unreachable:std::prev(i)->departure;
}

void propagate_back(const Profiles& atlas,int a,int b,const Clock& after,Clock& before,int budget) {
    const auto& normal=profile(atlas,a,b,0);
    const auto& exception=profile(atlas,a,b,1);
    if (normal.empty() && exception.empty()) return;
    for (int e=0;e<=budget;++e) {
        if (!normal.empty() && after[e]>before[e]) {
            before[e]=std::max(before[e],latest_departure(normal,after[e]));
        }
        if (e && !exception.empty() && after[e-1]>before[e]) {
            before[e]=std::max(before[e],latest_departure(exception,after[e-1]));
        }
    }
}

// A layered relaxation of the exact frontier. It keeps the count of high
// visits and the atomic blocks, but allows repeats inside the rank interval.
struct DeadlineTable {
    int full;
    std::vector<Clock> clocks;

    Clock& operator()(int visits,int flags,int last) {
        return clocks[(size_t(visits)*(full+1)+flags)*nodes+last];
    }
};

DeadlineTable backward_table(const Task& task,const Profiles& atlas,int width,int budget,double deadline) {
    const auto& order=task.order[0];
    const int high=int(order.size()), groups=int(task.blocks.size()), full=(1<<groups)-1;
    Clock absent;
    absent.fill(unreachable);
    DeadlineTable bound{full,std::vector<Clock>(size_t(high+1)*(full+1)*nodes,absent)};
    for (int a=0;a<nodes;++a) bound(high,full,a).fill(deadline);
    for (int j=high;j>=0;--j) for (int mask=full;mask>=0;--mask) {
        if (j==high && mask==full) continue;
        std::array<Clock,3> block_limits;
        std::array<int,3> block_tokens;
        int pending=0;
        for (int g=0;g<groups;++g) {
            if (mask&(1<<g)) continue;
            const auto& block=task.blocks[g];
            if (nodes+g==task.terminal && (j!=high || (mask|(1<<g))!=full)) continue;
            auto target=bound(j,mask|(1<<g),block.back());
            for (int p=int(block.size())-1;p>0;--p) {
                auto earlier=absent;
                propagate_back(atlas,block[p-1],block[p],target,earlier,budget);
                target=earlier;
            }
            if (!std::isfinite(target[budget])) continue;
            block_limits[pending]=target;
            block_tokens[pending++]=block.front();
        }
        auto from=[&](int a) {
            auto& latest=bound(j,mask,a);
            if (j<high) {
                const int end=std::min(high,j+width);
                for (int r=std::max(0,j-width+1);r<end;++r) {
                    const int b=order[r];
                    const auto& after=bound(j+1,mask,b);
                    if (a!=b && std::isfinite(after[budget])) propagate_back(atlas,a,b,after,latest,budget);
                }
            }
            for (int k=0;k<pending;++k) propagate_back(atlas,a,block_tokens[k],block_limits[k],latest,budget);
        };
        if (j) for (int r=std::max(0,j-width);r<std::min(high,j+width-1);++r) from(order[r]);
        for (int g=0;g<groups;++g) if (mask&(1<<g)) from(task.blocks[g].back());
    }
    return bound;
}

using FrontierKey=uint64_t;

FrontierKey frontier_key(uint32_t moved,int cursor,int flags,int endpoint,int spent) {
    return (uint64_t(moved)<<24)|(uint64_t(cursor)<<16)|(uint64_t(flags)<<13)|(uint64_t(endpoint)<<3)|spent;
}

struct FrontierLabel {
    double clock;
    uint32_t parent,witness;
    uint16_t token;
    uint8_t used;
};

Result frontier(const Task& task,const Profiles& atlas,double deadline,int budget,int width,int beam,double lag_weight) {
    const auto& order=task.order[0];
    const int groups=int(task.blocks.size()), full=(1<<groups)-1, high=int(order.size());
    if (groups>3 || task.streams!=groups+1 || width<1 || width>30) return {};
    const uint32_t window=(uint32_t(1)<<width)-1;
    auto bound=backward_table(task,atlas,width,budget,deadline);
    using Item=std::pair<FrontierKey,FrontierLabel>;
    std::vector<Item> active{{frontier_key(0,0,0,nodes,0),{0.,missing,missing,nodes,0}}};
    std::vector<FrontierLabel> trace;
    Result result;
    for (int level=0;level<high+groups && !active.empty();++level) {
        result.depth=level;
        std::unordered_map<FrontierKey,FrontierLabel> next;
        next.reserve(active.size()*3);
        for (const auto& [key,here]:active) {
            const auto parent=uint32_t(trace.size());
            trace.push_back(here);
            const int spent=key&7, last=(key>>3)&255, flags=(key>>13)&7, cursor=(key>>16)&255;
            const uint32_t moved=key>>24;
            const int j=level-__builtin_popcount(unsigned(flags));
            ++result.states;
            auto offer=[&](int token,int used,double clock,uint32_t witness,
                           uint32_t new_moved,int new_cursor,int new_flags,int new_j) {
                const int b=exit(task,token);
                if (!std::isfinite(clock) || clock>bound(new_j,new_flags,b)[budget-used]) return;
                const auto encoded=frontier_key(new_moved,new_cursor,new_flags,b,used);
                for (int e=0;e<used;++e) {
                    auto existing=next.find((encoded&~FrontierKey(7))|e);
                    if (existing!=next.end() && existing->second.clock<=clock) return;
                }
                const FrontierLabel proposed{clock,parent,witness,uint16_t(token),uint8_t(used)};
                auto [found,inserted]=next.try_emplace(encoded,proposed);
                if (!inserted && clock<found->second.clock) found->second=proposed;
            };
            uint32_t choices=window&~moved;
            while (choices) {
                const int bit=__builtin_ctz(choices);
                choices&=choices-1;
                if (cursor+bit>=high) break;
                const auto updated=moved|(uint32_t(1)<<bit);
                const int shift=__builtin_ctz(~updated);
                const int b=order[cursor+bit];
                if (last==nodes) {
                    offer(b,0,0.,missing,updated>>shift,cursor+shift,flags,j+1);
                    continue;
                }
                if (here.clock>=bound(j+1,flags,b)[budget-spent]) continue;
                ++result.lookups;
                const auto first=lookup(profile(atlas,last,b,0),here.clock);
                if (first) offer(b,spent,first->release,first->witness,updated>>shift,cursor+shift,flags,j+1);
                if (spent<budget) {
                    ++result.lookups;
                    const auto second=lookup(profile(atlas,last,b,1),here.clock);
                    if (second && (!first || second->release<first->release)) {
                        offer(b,spent+1,second->release,second->witness,updated>>shift,cursor+shift,flags,j+1);
                    }
                }
            }
            for (int g=0;g<groups;++g) {
                if (flags&(1<<g)) continue;
                if (nodes+g==task.terminal && level+1!=high+groups) continue;
                const int after=flags|(1<<g);
                const auto& block=task.blocks[g];
                const double limit=bound(j,after,block.back())[budget-spent];
                if (!std::isfinite(limit) || limit<here.clock) continue;
                const auto clocks=enter_block(block,atlas,last==nodes?-1:last,here.clock,spent,
                                              limit,budget,result.lookups);
                for (int used=spent;used<=budget;++used) {
                    offer(nodes+g,used,clocks[used],missing,moved,cursor,after,j);
                }
            }
        }
        constexpr int lag_classes=6;
        std::array<std::vector<Item>,8*lag_classes> buckets;
        for (const auto& item:next) {
            const int flags=(item.first>>13)&7, cursor=(item.first>>16)&255;
            const int deferred=level+1-__builtin_popcount(unsigned(flags))-cursor;
            const int group=flags*lag_classes+std::min(deferred,lag_classes-1);
            buckets[group].push_back(item);
        }
        active.clear();
        for (size_t i=0;i<buckets.size();++i) {
            auto& bucket=buckets[i];
            const int quota=std::max(1,beam/(lag_classes-1));
            // Keeping closed frontiers preserves every exact rank-order
            // solution, even when other labels encounter the beam limit.
            if (i%lag_classes && beam && int(bucket.size())>quota) {
                auto rank=[&](const Item& item) {
                    const int cursor=(item.first>>16)&255;
                    return item.second.clock-lag_weight*cursor+.018*item.second.used;
                };
                auto compare=[&](const Item& a,const Item& b) {
                    if (rank(a)!=rank(b)) return rank(a)<rank(b);
                    return a.first<b.first;
                };
                std::nth_element(bucket.begin(),bucket.begin()+quota,bucket.end(),compare);
                bucket.resize(quota);
            }
            active.insert(active.end(),bucket.begin(),bucket.end());
        }
    }
    if (active.empty()) return result;
    result.depth=high+groups;
    auto first=std::min_element(active.begin(),active.end(),[](const Item& a,const Item& b) {
        if (a.second.clock!=b.second.clock) return a.second.clock<b.second.clock;
        return a.first<b.first;
    });
    auto current=first->second;
    result.time=current.clock;
    result.exceptions=current.used;
    while (current.parent!=missing) {
        const auto& previous=trace[current.parent];
        if (current.token<nodes) {
            result.route.push_back(current.token);
            if (current.witness!=missing) result.witnesses.push_back(current.witness);
        } else {
            const auto& block=task.blocks[current.token-nodes];
            std::vector<LegParents> legs;
            const int a=previous.parent==missing?-1:exit(task,previous.token);
            const auto replay=enter_block(block,atlas,a,previous.clock,previous.used,current.clock,
                                          budget,result.lookups,&legs);
            if (replay[current.used]!=current.clock) std::abort();
            result.route.insert(result.route.end(),block.rbegin(),block.rend());
            int used=current.used;
            for (auto leg=legs.rbegin();leg!=legs.rend();++leg) {
                const auto point=(*leg)[used];
                if (point.witness==missing) break;
                result.witnesses.push_back(point.witness);
                used=point.spent;
            }
        }
        current=previous;
    }
    std::reverse(result.route.begin(),result.route.end());
    std::reverse(result.witnesses.begin(),result.witnesses.end());
    return result;
}

#include "subset_chain.hpp"
#include "partition_grid.hpp"
}

int main(int argc,char** argv) {
    if (argc!=7 && argc!=8 && argc!=11 && argc!=12) return 2;
    const double deadline=std::stod(argv[3]),seconds=std::stod(argv[6]);
    const uint32_t limit=std::stoul(argv[4]);
    const int budget=argc>=8?std::stoi(argv[7]):5;
    const int width=argc>=11?std::stoi(argv[8]):0,beam=argc>=11?std::stoi(argv[9]):0;
    const double lag_weight=argc>=11?std::stod(argv[10]):0.;
    const int tail=argc==12?std::stoi(argv[11]):0;
    if (budget<0 || budget>max_exceptions) return 2;
    if (tail<0 || tail>max_subset) return 2;
    omp_set_num_threads(std::stoi(argv[5]));
    omp_set_schedule(omp_sched_dynamic,width?1:12);
    std::ifstream data(argv[1],std::ios::binary);
    Profiles atlas;
    for (auto& set:atlas) {
        uint32_t count=0;
        data.read(reinterpret_cast<char*>(&count),sizeof(count));
        set.resize(count);
        data.read(reinterpret_cast<char*>(set.data()),set.size()*sizeof(Arc));
    }
    if (!data) return 3;
    std::ifstream input(argv[2]);
    std::vector<Task> tasks;
    Task task;
    while (input>>task.id>>task.streams) {
        task.blocks.clear();
        task.terminal=-1;
        if (task.streams<0) {
            task.streams=-task.streams;
            int count=0;
            input>>count;
            if (count<0 || count>20) return 4;
            task.blocks.resize(count);
            for (size_t idx=0;idx<task.blocks.size();++idx) {
                auto& block=task.blocks[idx];
                int len=0;
                input>>len;
                if (len<0) {
                    if (task.terminal>=0) return 4;
                    task.terminal=nodes+idx;
                    len=-len;
                }
                if (len<1 || len>nodes) return 4;
                block.resize(len);
                for (auto& val:block) {
                    int x;
                    if (!(input>>x) || x<0 || x>=nodes) return 4;
                    val=x;
                }
            }
        }
        if (task.streams<1 || task.streams>max_streams) return 4;
        std::array<bool,nodes> seen{};
        int total=0;
        auto include=[&](int value) {
            if (seen[value]) return false;
            seen[value]=true;
            ++total;
            return true;
        };
        for (int i=0;i<task.streams;++i) {
            int count=0;
            input>>count;
            if (count<1 || count>nodes) return 5;
            task.order[i].resize(count);
            for (auto& node:task.order[i]) {
                int value=0;
                input>>value;
                if (!input || value<0 || value>=nodes+int(task.blocks.size())) return 6;
                if (value<nodes) {
                    if (!include(value)) return 6;
                } else {
                    for (int x:task.blocks[value-nodes]) if (!include(x)) return 6;
                }
                node=value;
            }
        }
        if (total!=nodes) return 7;
        if (width<=-2 && !(input>>task.center)) return 8;
        task.alternative_ranks.clear();
        if (width==-3) {
            int count=0;
            if (!(input>>count) || count<0 || count>5) return 8;
            auto primary=task.order[0];
            std::sort(primary.begin(),primary.end());
            for (int j=0;j<count;++j) {
                int center=0;
                if (!(input>>center)) return 8;
                std::vector<uint16_t> rank(primary.size());
                for (auto& a:rank) if (!(input>>a)) return 8;
                auto ordered=rank;
                std::sort(ordered.begin(),ordered.end());
                if (ordered!=primary) return 8;
                task.alternative_ranks.emplace_back(center,std::move(rank));
            }
        }
        tasks.push_back(task);
    }
    const double begin=omp_get_wtime();
    #pragma omp parallel for schedule(runtime)
    for (size_t j=0;j<tasks.size();++j) {
        if (omp_get_wtime()-begin>=seconds) continue;
        const auto result=width<=-2?optimize_grid(tasks[j],atlas,deadline,budget,beam,int(lag_weight),tail)
                         :width<0?compose_subsets(tasks[j],atlas,deadline,budget)
                         :width>0?frontier(tasks[j],atlas,deadline,budget,width,beam,lag_weight)
                                 :merge(tasks[j],atlas,deadline,limit,budget);
        #pragma omp critical
        {
            if (width) std::cerr<<(width<=-2?"GRID ":width<0?"SUBSETS ":"FRONTIER ")<<tasks[j].id<<" depth "<<result.depth
                               <<" states "<<result.states<<" finish "<<result.time<<'\n';
            std::cout.precision(17);
            std::cout<<tasks[j].id<<' '<<result.time<<' '<<result.exceptions<<' '<<result.states<<' '<<result.lookups;
            if (std::isfinite(result.time)) {
                if (result.route.size()!=nodes || result.witnesses.size()!=nodes-1) std::abort();
                for (auto id:result.witnesses) std::cout<<' '<<id;
            }
            std::cout<<'\n';
            if (width) std::cout.flush();
        }
    }
    std::cerr<<"ENGINE "<<tasks.size()<<" tasks in "<<omp_get_wtime()-begin<<" seconds\n";
}
