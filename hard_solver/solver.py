"""Hard-instance solver with a bounded rolling Lambert lattice and orbital blocks."""
import argparse
from collections import Counter
from copy import copy
from functools import lru_cache
from itertools import pairwise
import json
import math
import resource
from pathlib import Path
import runpy
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pykep as pk
from scipy.optimize import minimize

from global_dp_easy import Grid
from pareto_easy import BudgetExpired

ROOT = Path(__file__).resolve().parents[1]
INSTANCE = ROOT / "data/spoc4/kttsp/problems/hard.kttsp"
EVALUATOR = Path(__file__).with_name("esa_large_original.py")
MU = 4.9048695e12


def official():
    udp = runpy.run_path(str(EVALUATOR))["udp"]
    if udp.n_tomatoes != 1051 or udp.file_path.resolve() != INSTANCE:
        raise ValueError("The evaluator did not load the 1,051-tomato Hard instance")
    return udp


def arrival(leg):
    return leg[2]+leg[3]


def save(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(f".hard-{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(data,allow_nan=False)+"\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def validate(udp, order, legs):
    n=udp.n_tomatoes
    if len(order)!=n or sorted(order)!=list(range(n)) or len(legs)!=n-1:
        raise ValueError("Schedule must visit each Hard tomato exactly once")
    if list(pairwise(order))!=[tuple(row[:2]) for row in legs]:
        raise ValueError("Transfers do not follow the visit order")
    for i, row in enumerate(legs):
        d,f=row[2:4]
        if not math.isfinite(d+f) or d<0 or f<udp.min_tof or d+f>udp.max_time or (
                i and d<arrival(legs[i-1])-1e-9):
            raise ValueError(f"Timing bounds fail at leg {i}")
    fit=list(map(float, udp.fitness([l[2] for l in legs]+[l[3] for l in legs]+list(order))))
    measured=[(*l[:4],float(udp.compute_transfer(*l[:4]))) for l in legs]
    if (fit[1:4]!=[0.,0.,0.] or fit[4]>0
            or max(l[4] for l in measured)>udp.dv_threshold_exception):
        raise ValueError(f"Original ESA Hard evaluator rejected schedule: {fit}")
    return fit,measured


def structure(udp):
    elements=udp.tomato_orbital_parameters
    a,e,i,raan=elements[:,:4].T
    low=a<8e6
    order=lambda subset: sorted(np.flatnonzero(subset).tolist(), key=lambda n:i[n])
    groups=[order(low & (abs(i-center)<.09)) for center in (0.,math.pi/2,math.pi)]
    high=order(~low)
    high_groups=np.split(high, np.flatnonzero(np.diff(i[high])>.014)+1)
    if sorted(map(len,groups))!=[150,150,150] or len(high)!=601:
        raise ValueError("Unexpected Hard cluster structure")
    normals=np.column_stack((np.sin(i)*np.sin(raan),-np.sin(i)*np.cos(raan),np.cos(i)))
    h=np.sqrt(MU*a*(1-e**2))[:,None]*normals
    apo=a*(1+e)

    def floor(x,y):
        return float((np.linalg.norm(h[x,None]-h[y],axis=-1)/
                     np.maximum(apo[x,None],apo[y])).min())

    gaps={"low_high_minimum":floor(np.flatnonzero(low),high),
          "between_low_groups":[floor(x,y) for k,x in enumerate(groups) for y in groups[k+1:]]}
    return groups, [tuple(x.tolist()) for x in high_groups], gaps


class RollingGrid(Grid):
    reverse_deadline=None

    def state_at(self,node,day):
        epoch=self.origin+day
        if self.reverse_deadline is None:
            return self.udp.tomatoes[node].eph(epoch)
        r,v=self.udp.tomatoes[node].eph(self.reverse_deadline-epoch)
        return r,tuple(-x for x in v)


class Search:
    def __init__(self, udp, stop, directory):
        self.udp=udp
        self.model=SimpleNamespace(udp=udp,pk=pk,MU_MOON=MU)
        self.stop=stop
        self.directory=directory
        self.checkpoint_name="checkpoint.json"
        self.template=RollingGrid(self.model,1.,0.,stop,directional=True,finish_day=1.)
        self.grids={}
        self.stats=Counter()
        self.best=math.inf
        self.record=None
        self.trials=[]
        self.progress={}
        self.active_plan=None
        self.phase=.0025
        self.rank_style=.8
        self.diverse_frontier=False
        self.reverse_deadline=None
        self.elements=udp.tomato_orbital_parameters
        self.groups,self.high,self.gaps=structure(udp)

    def grid(self, clock, step, phase, horizon):
        origin=math.floor(clock/3)*3
        key=origin,step,phase,horizon
        if key not in self.grids:
            if len(self.grids)>=3:
                expired=self.grids.pop(next(iter(self.grids)))
                expired.options.cache_clear()
                expired.ephemeris.cache_clear()
                expired.positions.clear()
            grid=copy(self.template)
            grid.step,grid.phase,grid.horizon=step,phase,horizon
            grid.positions={}
            grid.stats=Counter()
            grid.ephemeris=lru_cache(maxsize=16000)(grid._ephemeris)
            grid.options=lru_cache(maxsize=2200)(grid._options)
            grid.origin=origin
            grid.reverse_deadline=self.reverse_deadline
            if self.reverse_deadline is not None:
                grid.z_speed=-self.template.z_speed
            self.grids[key]=grid
        return self.grids[key]

    def measure(self,a,b,d,f):
        self.stats["official_transfer_calls"]+=1
        return float(self.udp.compute_transfer(a,b,float(d),float(f)))

    def choices(self,a,b,ready,cross,step,wide=False,compact=False):
        if time.monotonic()>=self.stop:
            raise BudgetExpired
        g=self.grid(ready,step,self.phase,20. if wide else 9.)
        wait,flight=(8.,8.) if wide else ((.48,1.05) if compact else ((2.4,2.4) if cross else (.9,2.2)))
        rows=[]
        for sample in g.edges(a,b,ready-g.origin,wait,flight,cross):
            if sample is None:
                continue
            _,_,epoch,f,_=sample
            d=g.origin+epoch
            if (d<ready-1e-10 or f<self.udp.min_tof or
                    self.reverse_deadline is not None and d+f>self.reverse_deadline):
                continue
            cost=self.measure(a,b,d,f)
            if cost<=(self.udp.dv_threshold_exception if cross else self.udp.dv_threshold):
                rows.append((a,b,d,f,cost))
        self.stats["window_queries"]+=1
        return rows

    def rank(self,a,remaining,clock,style):
        if self.reverse_deadline is not None:
            clock=self.reverse_deadline-clock
        r=np.asarray(self.udp.tomatoes[a].eph(clock)[0])
        scale=np.linalg.norm(r)
        ranked=[]
        for b in remaining:
            rb=np.asarray(self.udp.tomatoes[b].eph(clock)[0])
            separation=np.linalg.norm(r/scale-rb/np.linalg.norm(rb))
            plane=abs(self.elements[a,2]-self.elements[b,2])
            metric=(separation+style*plane,plane,b)
            ranked.append(metric)
        return [b for _,_,b in sorted(ranked)]

    def blocks(self, reverse, portion, width=1):
        high=self.high if not reverse else list(reversed(self.high))
        low=self.groups if not reverse else list(reversed(self.groups))
        polar=next(i for i,g in enumerate(high) if len(g)>100 and
                   abs(np.median(self.elements[list(g),2])-math.pi/2)<.08)
        count=round(len(high[polar])*portion)
        def bands(groups):
            pending=[]
            for group in groups:
                if len(group)==1:
                    pending.extend(group)
                    if len(pending)==width:
                        yield tuple(pending)
                        pending=[]
                else:
                    if pending:
                        yield tuple(pending)
                        pending=[]
                    yield group
            if pending:
                yield tuple(pending)

        return [tuple(low[0]),*bands(high[:polar]),high[polar][:count],tuple(low[1]),
                high[polar][count:],*bands(high[polar+1:]),tuple(low[2])]

    def traverse_corridor(self, a, members, ready, step, width, beam):
        """Carry an overlapping subset frontier along the inclination ranks."""
        labels={(0,a):(ready,())}
        entire=(1<<len(members))-1
        for depth in range(len(members)):
            new={}
            for (mask,node),(clock,chain) in labels.items():
                pending=entire^mask
                least=pending&-pending
                first=least.bit_length()-1
                # A bounded displacement keeps the beam from leaving isolated
                # targets far behind the active inclination neighborhood.
                pool=[first] if depth-first>=width-1 else [
                    j for j in range(first,min(len(members),first+width))
                    if pending&(1<<j)]
                for j in pool:
                    b=members[j]
                    preferred=self.choices(node,b,clock,False,step)
                    if not preferred and (j==first or not new):
                        preferred=self.choices(node,b,clock,False,step*.86,True)
                    for leg in preferred:
                        key=(mask|(1<<j),b)
                        end=arrival(leg)
                        if key not in new or end<new[key][0]:
                            new[key]=end,(*chain,leg)
            self.stats["corridor_labels"]+=len(new)
            if not new:
                return ()
            labels=dict(sorted(new.items(),key=lambda x:x[1][0])[:beam])
        return min(labels.values())[1]

    def adaptive_corridor(self, start, members, ready, step, width, beam, reserve, *,
                          anchors=None, sink=None, due=math.inf):
        """Keep coverage and exception labels over a wider phase-ranked frontier."""
        states={(0,start,0):(ready,())}
        entire=(1<<len(members))-1
        index={node:j for j,node in enumerate(members)}
        for depth in range(len(members)):
            update={}
            for (mask,node,used),(clock,chain) in states.items():
                pending=entire^mask
                first=(pending&-pending).bit_length()-1
                pool=[members[j] for j in range(first,min(len(members),first+width))
                      if pending&(1<<j)]
                oldest=members[first]
                if depth-first>=width-2:
                    ranked=[oldest]
                else:
                    ranked=self.rank(node,pool,clock,self.rank_style)[:5]
                    if oldest not in ranked:
                        ranked.append(oldest)
                for rank,b in enumerate(ranked):
                    if (b!=oldest and depth+1-first>=width-2 and (not reserve or used)
                            and self.template.plane_cost[b,oldest]>100.):
                        continue
                    options=self.choices(node,b,clock,False,step,compact=True)
                    if anchors:
                        anchor=anchors.get((node,b))
                        if anchor is not None and anchor[2]>=clock-1e-10 and anchor[4]<=100.:
                            options.append(anchor)
                    delay=min((arrival(leg)-clock for leg in options),default=math.inf)
                    if (not options or self.diverse_frontier and delay>1.12) and (rank<2 or b==oldest):
                        options.extend(self.choices(node,b,clock,False,step))
                    if not options and (b==oldest or not update):
                        options=self.choices(node,b,clock,False,step*.91,True)
                    first_arrival=min(map(arrival,options),default=math.inf)
                    if reserve and not used and (b==oldest or rank==0) and first_arrival-clock>1.75:
                        options.extend(self.choices(node,b,clock,True,step,compact=True))
                    for leg in options:
                        finish=arrival(leg)
                        if finish>=due:
                            continue
                        exception=used+int(leg[4]>100.)
                        key=(mask|(1<<index[b]),b,exception)
                        if key not in update or finish<update[key][0]:
                            update[key]=finish,(*chain,leg)
            self.stats["adaptive_labels"]+=len(update)
            if not update:
                return ()
            def merit(item):
                (mask,node,used),(clock,_) = item
                pending=entire^mask
                first=(pending&-pending).bit_length()-1 if pending else len(members)
                return clock+.11*(depth+1-first)+.23*used
            ranked=sorted(update.items(),key=merit)
            states=dict(ranked[:beam])
            if self.diverse_frontier and len(ranked)>beam:
                states.clear()
                endpoints=set()
                for key,label in ranked:
                    if key[1] in endpoints:
                        continue
                    endpoints.add(key[1])
                    states[key]=label
                    if len(states)==max(1,beam-1):
                        break
                for key,label in ranked:
                    states.setdefault(key,label)
                    if len(states)>=beam:
                        break
            # Retain a live alternative budget if the optional exception is enabled.
            if reserve and states:
                best_budget=next(iter(states))[2]
                other=next((item for item in ranked if item[0][2]!=best_budget),None)
                if other is not None and all(k[2]==best_budget for k in states):
                    states[other[0]]=other[1]
            if depth%15==14:
                self.progress={"corridor_visits":depth+1,"corridor_total":len(members),
                               "arrival":min(x[0] for x in states.values())}
                self.checkpoint()
        if sink is None:
            return min(states.values())[1]
        closed=[]
        for (mask,node,used),(clock,chain) in states.items():
            options=self.choices(node,sink,clock,False,step)
            if anchors:
                anchor=anchors.get((node,sink))
                if anchor is not None and anchor[2]>=clock-1e-10 and anchor[4]<=100.:
                    options.append(anchor)
            if not options:
                options=self.choices(node,sink,clock,False,step*.89,True)
            closed.extend((arrival(row),(*chain,row)) for row in options if arrival(row)<due)
        return min(closed)[1] if closed else ()

    def construct(self, reverse, portion, k, style, mesh, width=1, beam=0, *,
                  prefix=None, remaining_blocks=None, adaptive=False, allocate=0,
                  fallback=False, ready_after=0.):
        blocks=[b for b in (remaining_blocks if remaining_blocks is not None else
                            self.blocks(reverse,portion,200 if beam else width)) if b]
        if prefix is None:
            order,legs=[min(blocks[0])],[]
        else:
            order,legs=map(list,prefix)
        initial=len(legs)
        corridor=0
        for number, block in enumerate(blocks):
            remaining=set(block)
            remaining.discard(order[-1])
            if beam and 10<len(remaining)<100 and self.elements[order[-1],0]>8e6 and (
                    abs(self.elements[block[0],2]-self.elements[block[-1],2])>.3):
                members=tuple(b for b in block if b in remaining)
                corridor+=1
                if adaptive:
                    local=self.adaptive_corridor(order[-1],members,arrival(legs[-1]),mesh[1],
                                                 width,beam,allocate==corridor)
                    if not local and fallback:
                        self.stats["corridor_restarts"]+=1
                        local=self.traverse_corridor(order[-1],members,arrival(legs[-1]),mesh[1],5,2)
                else:
                    local=self.traverse_corridor(order[-1],members,arrival(legs[-1]),mesh[1],width,beam)
                if local:
                    order.extend(leg[1] for leg in local)
                    legs.extend(local)
                    continue
            while remaining:
                a=order[-1]
                ready=arrival(legs[-1]) if legs else 0.
                if len(legs)==initial:
                    ready=max(ready,ready_after)
                if ready>=self.udp.max_time:
                    return order,legs,"time horizon"
                cross=(self.elements[a,0]<8e6)!=(self.elements[next(iter(remaining)),0]<8e6)
                ranked=self.rank(a,remaining,ready,style) if len(remaining)>1 else list(remaining)
                step=mesh[0] if self.elements[a,0]<8e6 and not cross else mesh[1]
                rows=[]
                for b in ranked[:max(k,5) if cross else k]:
                    rows.extend(self.choices(a,b,ready,cross,step))
                if not rows:
                    for b in ranked[:max(k,7)]:
                        rows.extend(self.choices(a,b,ready,cross,step*.76,True))
                        if rows:
                            break
                if not rows:
                    return order,legs,f"blocked at {a} in block {number} ({len(remaining)} left)"
                leg=min(rows,key=arrival)
                order.append(leg[1])
                legs.append(leg)
                remaining.remove(leg[1])
                if len(legs)%100==0:
                    self.progress={"visited":len(order),"arrival":arrival(leg)}
                    self.checkpoint()
                    print("coverage",len(order),"day",round(arrival(leg),3),flush=True)
        return order,legs,"complete"

    def polish(self, leg, release, due):
        a,b,d,f,dv=leg
        cap=self.udp.dv_threshold_exception if dv>self.udp.dv_threshold else self.udp.dv_threshold
        if due-release<self.udp.min_tof:
            return leg

        def cost(x):
            if time.monotonic()>=self.stop:
                raise BudgetExpired
            return self.measure(a,b,*x)

        fit=minimize(lambda x:float(x[0]+x[1]),(d,f),method="SLSQP",
                     jac=lambda x:(1.,1.),
                     bounds=((max(release,d-.34),d+.14),(max(self.udp.min_tof,f-.55),f+.25)),
                     constraints=({"type":"ineq","fun":lambda x:cap-1e-5-cost(x)},
                                  {"type":"ineq","fun":lambda x:due-x[0]-x[1]}),
                     options={"maxiter":17,"ftol":1e-8})
        dep,tof=map(float,fit.x)
        actual=cost(fit.x)
        if actual<=cap and dep>=release and tof>=self.udp.min_tof and dep+tof<=min(due,d+f):
            return a,b,dep,tof,actual
        return leg

    def retime(self, order, previous, step, greed, spend_at=None, *, start_at=0, normal_only=()):
        result=[]
        start=min(start_at,spend_at) if start_at and spend_at is not None else (
            spend_at if spend_at is not None else start_at)
        if normal_only:
            start=min(start,min(normal_only))
        result.extend(previous[:start])
        for i,(a,b) in enumerate(pairwise(order)):
            if i<start:
                continue
            anchor=previous[i]
            ready=arrival(result[-1]) if result else 0.
            normal=anchor[4]<=100.
            allowed=(not normal or i==spend_at) and i not in normal_only
            options=[anchor] if anchor[2]>=ready-1e-10 and (normal or allowed) else []
            if not options or greed or i==spend_at:
                options.extend(self.choices(a,b,ready,allowed,step))
                if not options:
                    options.extend(self.choices(a,b,ready,allowed,step*.79,True))
            if not options:
                return None
            leg=min(options,key=arrival)
            if not greed or i==spend_at or i>=len(previous)-20:
                leg=self.polish(leg,ready,arrival(leg))
            result.append(leg)
        return result

    def submit(self, order, legs, plan):
        if len(order)!=1051:
            return
        fit,measured=validate(official(),order,legs)
        self.stats["valid_schedules"]+=1
        if fit[0]<self.best-1e-5:
            self.best=fit[0]
            self.record=self.directory/f"record_{fit[0]:.10f}_{uuid4().hex[:8]}.json"
            save(self.record,{"path":order,"transfers":measured,"arrival_day":fit[0],
                 "validation":{"fitness":fit,"source":"original ESA Large evaluator"},
                 "exceptions":sum(l[-1]>100. for l in measured),"method":plan})
            print("RECORD",fit,self.record,flush=True)
            return order,measured
        return None

    def run(self, seed=None, mode="mixed"):
        began=time.monotonic()
        self.started=began
        best=None
        if seed:
            prev=json.loads(seed.read_text())
            fit,measured=validate(official(),prev["path"],prev["transfers"])
            self.best,self.record=fit[0],seed
            self.stats["validated_seed"]+=1
            best=prev["path"],measured
            self.checkpoint()
        configs=[(False,.5,2,2.,(.008,.016),1,0),
                 (False,.62,3,1.,(.006,.012),4,0),
                 (False,.33,3,1.6,(.0055,.013),4,5),
                 (True,.5,4,2.,(.007,.014),5,0),
                 (True,.73,4,1.,(.0065,.012),7,0)]
        if mode=="corridor":
            configs=configs[1:]
        if mode=="wide":
            configs=[(True,.57,5,1.5,(.006,.014),8,0),
                     (False,.65,4,1.7,(.006,.014),7,2)]
        if mode=="adaptive":
            configs=[(True,.57,5,1.5,(.006,.014),10,3),
                     (False,.48,4,1.,(.006,.015),12,2)]
        if mode=="frontiers":
            configs=[(False,.53,5,1.1,(.005,.013),13,4),
                     (False,.43,4,1.1,(.007,.012),14,3),
                     (True,.46,4,1.2,(.006,.013),11,3)]
        if mode=="retime":
            configs=[]
        try:
            for index,(reverse,portion,k,style,mesh,width,beam) in enumerate(configs):
                if time.monotonic()>=self.stop:
                    break
                adaptive=mode in ("adaptive","frontiers")
                method="adaptive_corridor" if adaptive else "orbital_blocks"
                allocate=0
                if mode=="adaptive" and not reverse:
                    allocate=2
                if mode=="frontiers":
                    self.diverse_frontier=True
                    self.phase,self.rank_style,allocate=((.0045,.66,2),(.008,.58,1),(.0055,1.,2))[index]
                plan=[method,reverse,portion,k,style,mesh,width,beam]
                if adaptive:
                    plan.extend((allocate,self.phase,self.rank_style))
                self.active_plan=plan
                self.progress={}
                order,legs,status=self.construct(reverse,portion,k,style,mesh,width,beam,
                      adaptive=adaptive,allocate=allocate,fallback=mode=="frontiers")
                self.trials.append({"plan":plan,"visited":len(order),"status":status,
                                    "last_arrival":arrival(legs[-1]) if legs else 0.})
                print(plan,status,len(order),flush=True)
                result=self.submit(order,legs,plan)
                if result:
                    best=result
                self.active_plan=None
                self.checkpoint()
                if best and len(self.trials)<=2 and mode=="mixed":
                    best=self.improve(best,short=True)
            if best:
                self.improve(best,short=False)
        except BudgetExpired:
            print("Time budget reached",flush=True)
        finally:
            self.checkpoint()

    def improve(self, best, short):
        steps=(.014,.0105) if not short else (.015,)
        for step in steps:
            order,legs=best
            plan=["full_route_retime",step]
            self.active_plan=plan
            result=self.retime(order,legs,step,True)
            self.trials.append({"plan":plan,"complete":result is not None})
            if result:
                best=self.submit(order,result,plan) or best
            self.checkpoint()
        if not short and sum(l[-1]>100 for l in best[1])<5:
            ranked=sorted((i for i,row in enumerate(best[1]) if row[-1]<=100),
                          key=lambda j:-best[1][j][3])
            late=[i for i in ranked if i>=len(best[1])-350]
            pivots=list(dict.fromkeys([*late[:3],*ranked[:3]]))
            for i in pivots:
                plan=["exception_reallocation",i]
                self.active_plan=plan
                result=self.retime(*best,.014,True,spend_at=i)
                self.trials.append({"plan":plan,"complete":result is not None})
                if result:
                    best=self.submit(best[0],result,plan) or best
                if sum(l[-1]>100 for l in best[1])==5:
                    break
        if not short:
            self.active_plan=["continuous_retime"]
            result=self.retime(*best,.015,False)
            self.trials.append({"plan":["continuous_retime"],"complete":result is not None})
            if result:
                best=self.submit(best[0],result,["continuous_retime"]) or best
        self.active_plan=None
        return best

    def checkpoint(self):
        save(self.directory/self.checkpoint_name,{"best":self.best if self.record else None,
             "record":str(self.record) if self.record else None,"trials":self.trials,
             "counts":dict(self.stats),"wall_seconds":time.monotonic()-self.started,
             "geometry":self.gaps,"active_plan":self.active_plan,"progress":self.progress,
             "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def solve(*, seconds, directory, seed=None, mode="mixed", label=None):
    """Callable entry point for a future multi-instance launcher."""
    if not math.isfinite(seconds) or seconds<=0:
        raise ValueError("seconds must be finite and positive")
    if mode=="retime" and not seed:
        raise ValueError("Retime mode requires an ESA-validated seed")
    solver=Search(official(),time.monotonic()+seconds,Path(directory))
    if label:
        if not label.replace("-","").replace("_","").isalnum():
            raise ValueError("Label must contain only letters, digits, hyphens or underscores")
        solver.checkpoint_name=f"checkpoint_{label}.json"
        if (solver.directory/solver.checkpoint_name).exists():
            raise FileExistsError(solver.directory/solver.checkpoint_name)
    solver.run(Path(seed) if seed else None,mode)
    return solver.record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds",type=float,default=240.)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--seed",type=Path)
    p.add_argument("--verify",type=Path)
    p.add_argument("--label")
    p.add_argument("--mode",choices=("mixed","corridor","wide","adaptive","frontiers","retime"),default="mixed")
    args=p.parse_args()
    if args.verify:
        raw=json.loads(args.verify.read_text())
        print(validate(official(),raw["path"],raw["transfers"])[0])
    else:
        solve(seconds=args.seconds,directory=args.directory,seed=args.seed,mode=args.mode,label=args.label)


if __name__=="__main__":
    main()
