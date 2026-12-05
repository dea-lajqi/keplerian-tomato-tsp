"""Overlapping Hard corridor reconstruction followed by complete suffix timing."""
import argparse
import json
import math
import random
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from hard_solver.solver import Search, arrival, official, validate
from pareto_easy import BudgetExpired


class Repair(Search):
    def window(self, order, schedule, left, right, step, beam):
        a=order[left]
        sink=order[right]
        members=order[left+1:right]
        bound=arrival(schedule[right-1])
        need=(1<<len(members))-1
        old={tuple(row[:2]):row for row in schedule[left:right]}
        labels={(0,a):(arrival(schedule[left-1]),())}
        for i in range(len(members)+1):
            update={}
            for (mask,start),(clock,chain) in labels.items():
                pairs=[(0,sink)] if i==len(members) else [
                    (1<<index,node) for index,node in enumerate(members) if not mask&(1<<index)]
                for bit,b in pairs:
                    options=self.choices(start,b,clock,False,step)
                    anchor=old.get((start,b))
                    if anchor and anchor[2]>=clock-1e-10:
                        options.append(anchor)
                    if not options and i==len(members):
                        options=self.choices(start,b,clock,False,step*1.09,True)
                    for leg in options:
                        finish=arrival(leg)
                        if finish>bound+1e-9:
                            continue
                        key=(mask|bit,b)
                        if key not in update or finish<update[key][0]:
                            update[key]=finish,(*chain,leg)
            self.stats["repair_labels"]+=len(update)
            if not update:
                return ()
            labels=dict(sorted(update.items(),key=lambda row:row[1][0])[:beam])
        row=labels.get((need,sink))
        return row[1] if row and row[0]<bound-.001 else ()

    def joint_times(self, schedule, ready, stop):
        """Optimize all departure and flight times of a chronological block together."""
        count=len(schedule)
        initial=np.array([row[2:4] for row in schedule],dtype=float).ravel()
        start=np.arange(0,2*count,2)
        caps=np.array([600. if leg[4]>100. else 100. for leg in schedule])
        bounds=[]
        for leg in schedule:
            d,f=leg[2:4]
            bounds.extend(((max(ready,d-.95),d+.45),
                           (max(self.udp.min_tof,f-1.6),f+.65)))
        def impulses(x):
            if time.monotonic()>=stop:
                raise BudgetExpired
            return np.array([self.measure(*leg[:2],d,f)
                             for leg,d,f in zip(schedule,x[::2],x[1::2])])
        def jac(x):
            base=impulses(x)
            matrix=np.zeros((count,2*count))
            h=4e-7
            for i,(a,b,*_) in enumerate(schedule):
                d,f=x[2*i:2*i+2]
                matrix[i,2*i]=(self.measure(a,b,d+h,f)-base[i])/h
                matrix[i,2*i+1]=(self.measure(a,b,d,f+h)-base[i])/h
            return -matrix
        def chronology(x):
            return x[start[1:]]-x[start[:-1]]-x[start[:-1]+1]
        try:
            result=minimize(lambda x:sum(x[-2:]),initial,method="SLSQP",bounds=bounds,
                         constraints=({"type":"ineq","fun":lambda x:caps-1e-6-impulses(x),
                                       "jac":jac},{"type":"ineq","fun":chronology}),
                         options={"maxiter":85,"ftol":5e-9})
            if (np.min(chronology(result.x)) < -1e-9 or
                    sum(result.x[-2:])>=arrival(schedule[-1])-1e-5):
                return schedule
            measured=impulses(result.x)
            if np.any(measured>caps):
                return schedule
            return [(row[0],row[1],float(d),float(f),float(v)) for row,d,f,v in
                    zip(schedule,result.x[::2],result.x[1::2],measured)]
        except BudgetExpired:
            return schedule

    def region(self, order, legs, left, right, step):
        ready=arrival(legs[left-1])
        center=order[left+1:right]
        descending=self.elements[order[left],2]>self.elements[order[right],2]
        members=sorted(center,key=lambda n:self.elements[n,2],reverse=bool(descending))
        travel=self.adaptive_corridor(order[left],members,ready,step,10,3,False)
        original=legs[left:right]
        replacement=original
        if travel:
            end=travel[-1][1]
            clock=arrival(travel[-1])
            finish=self.choices(end,order[right],clock,False,step)
            if not finish and clock<arrival(original[-1]):
                finish=self.choices(end,order[right],clock,False,step,True)
            if finish:
                trial=[*travel,min(finish,key=arrival)]
                if arrival(trial[-1])<arrival(original[-1]):
                    replacement=trial
        return self.joint_times(replacement,ready,min(self.stop,time.monotonic()+3.5))

    def finish_from_prefix(self, order, prefix, crossing, tag):
        remaining=tuple(order[crossing+1:])
        for step,k in ((.0045,4),(.0035,3)):
            self.active_plan=[*tag,step,k]
            path,journey,status=self.construct(False,.5,k,1.5,(step,.013),
                prefix=(order[:crossing+1],prefix),remaining_blocks=[remaining])
            self.trials.append({"plan":self.active_plan,"status":status,"visited":len(path),
                                "last_arrival":arrival(journey[-1])})
            self.submit(path,journey,self.active_plan)
            self.checkpoint()

    def run_regions(self, seed):
        self.started=time.monotonic()
        raw=json.loads(seed.read_text())
        fit,base=validate(official(),raw["path"],raw["transfers"])
        self.best,self.record=fit[0],seed
        order=list(raw["path"])
        legs=list(base)
        shell=lambda n:self.elements[n,0]<8e6
        crossing=max(i for i,row in enumerate(legs) if shell(row[0])!=shell(row[1]))
        sparse={g[0] for g in self.high if len(g)==1}
        candidates=[]
        for left in range(1,crossing-18,4):
            for span in (13,18,24):
                right=left+span
                part=legs[left:right]
                count=sum(row[0] in sparse or row[1] in sparse for row in part)
                if count>=span*.70 and all(row[4]<=100 and not shell(row[0])
                                              and not shell(row[1]) for row in part):
                    elapsed=arrival(part[-1])-arrival(legs[left-1])
                    candidates.append((elapsed/span,left,right))
        half=self.started+.59*(self.stop-self.started)
        starts=[]
        try:
            for _,left,right in sorted(candidates,reverse=True):
                if time.monotonic()>=half:
                    break
                if any(max(old_left,left)<min(old_right,right)-4 for old_left,old_right in starts):
                    continue
                self.active_plan=["region",left,right]
                old_end=arrival(legs[right-1])
                fitted=self.region(order,legs,left,right,.015)
                gain=old_end-arrival(fitted[-1])
                self.trials.append({"plan":self.active_plan,"gain_at_window":gain})
                if gain>.001:
                    starts.append((left,right))
                    legs[left:right]=fitted
                    order[left+1:right]=[row[1] for row in fitted[:-1]]
                    print("REGION",left,right,gain,flush=True)
                self.checkpoint()
                if len(starts)>=10:
                    break
            if starts:
                tail=tuple(legs[:crossing])
                prefix=self.retime(order[:crossing+1],tail,.015,True,
                                   start_at=min(left for left,_ in starts))
                if prefix:
                    self.finish_from_prefix(order,prefix,crossing,
                                            ["joint_regions",[list(x) for x in starts]])
            current=json.loads(self.record.read_text())
            order=current["path"]
            legs=current["transfers"]
            crossing=max(i for i,row in enumerate(legs) if shell(row[0])!=shell(row[1]))
            optional=[i for i,row in enumerate(legs[:crossing]) if row[4]>100 and
                      not shell(row[0]) and not shell(row[1])]
            pivots=sorted((j for j,row in enumerate(legs[:crossing]) if row[4]<=100 and
                j>crossing-280 and (row[0] in sparse or row[1] in sparse)),
                key=lambda j:-legs[j][3])
            if len(optional)<=1:
                for at in pivots[:5]:
                    self.active_plan=["move_exception",optional,at]
                    prefix=self.retime(order[:crossing+1],legs[:crossing],.015,True,
                                       spend_at=at,normal_only=optional)
                    self.trials.append({"plan":self.active_plan,
                                        "prefix_arrival":arrival(prefix[-1]) if prefix else None})
                    self.checkpoint()
                    if prefix:
                        self.finish_from_prefix(order,prefix,crossing,["move_exception",optional,at])
        except BudgetExpired:
            print("Regional repair time budget reached",flush=True)
        finally:
            self.checkpoint()

    def proxy_order(self, nodes, source, sink, release, elapsed, direction, variant):
        """Generate a whole corridor order on epoch-conditioned geometric costs."""
        if not nodes:
            return ()
        randomizer=random.Random(98171+variant)
        ordered=tuple(sorted(nodes,key=lambda n:self.elements[n,2],reverse=bool(direction)))
        count=len(ordered)
        complete=(1<<count)-1
        positions={n:i for i,n in enumerate(ordered)}
        positions[source],positions[sink]=-1,count
        weight=(1.1,.75,1.5,.55,1.3)[variant%5]
        plane=self.template.plane_cost
        costs={}
        for a,ra in positions.items():
            for b,rb in positions.items():
                if a==b or b==source or a==sink or abs(ra-rb)>11 or plane[a,b]>100.:
                    continue
                t=release+max(0.,(ra+rb)/2)*elapsed/count
                r1=self.udp.tomatoes[a].eph(t)[0]
                r2=self.udp.tomatoes[b].eph(t)[0]
                angle=math.acos(max(-1.,min(1.,float(np.dot(r1,r2)/
                    (np.linalg.norm(r1)*np.linalg.norm(r2))))))
                costs[a,b]=((angle/math.pi)*1.9 + weight*(plane[a,b]/100.)**2 +
                            randomizer.uniform(0.,.18 if variant else 0.))
        states={(0,source):(0.,())}
        for depth in range(count):
            if time.monotonic()>=self.stop:
                raise BudgetExpired
            update={}
            for (mask,a),(value,prefix) in states.items():
                first=((complete^mask)&(mask+1)).bit_length()-1
                limit=min(count,first+10)
                allowed=[first] if depth-first>=8 else range(first,limit)
                for i in allowed:
                    b=ordered[i]
                    if mask&(1<<i) or (a,b) not in costs:
                        continue
                    key=mask|(1<<i),b
                    score=value+costs[a,b]
                    if key not in update or score<update[key][0]:
                        update[key]=score,(*prefix,b)
            if not update:
                return ()
            states=dict(sorted(update.items(),key=lambda p:p[1][0])[:170])
        final=min(((value+costs[a,sink],route) for (_,a),(value,route) in states.items()
                   if (a,sink) in costs),default=None)
        return final[1] if final else ()

    def decode_changed(self, source, route, clock, step, due, anchors):
        rows=[]
        for b in route:
            options=self.choices(source,b,clock,False,step)
            anchor=anchors.get((source,b))
            if anchor and anchor[2]>=clock-1e-10:
                options.append(anchor)
            if not options:
                options=self.choices(source,b,clock,False,step*.89,True)
            if not options:
                return rows
            leg=min(options,key=arrival)
            clock=arrival(leg)
            rows.append(leg)
            if clock>due:
                return rows
            source=b
        return rows

    def run_proxy(self, seed, direct=False):
        self.started=time.monotonic()
        raw=json.loads(seed.read_text())
        fit,base=validate(official(),raw["path"],raw["transfers"])
        self.best,self.record=fit[0],seed
        order=list(raw["path"])
        legs=list(base)
        sparse={g[0] for g in self.high if len(g)==1}
        ranges=[]
        for i,node in enumerate(order):
            if node in sparse:
                if ranges and i==ranges[-1][-1]+1:
                    ranges[-1].append(i)
                else:
                    ranges.append([i])
        corridors=[]
        for group in ranges:
            if len(group)<=30:
                continue
            left,right=group[0]-1,group[-1]+1
            for index in range(left,right):
                if legs[index][4]>100:
                    if index-left>=14:
                        corridors.append((left,index))
                    left=index+1
            if right-left>=14:
                corridors.append((left,right))
        changes=[]
        cutoff=self.started+.74*(self.stop-self.started)
        try:
            for left,right in corridors:
                if any(row[4]>100 for row in legs[left:right]):
                    continue
                baseline=arrival(legs[right-1])
                clock=arrival(legs[left-1])
                elapsed=baseline-clock
                current=legs[left:right]
                pending=order[left+1:right]
                anchors={row[:2]:row for row in current}
                unique=set()
                best_block=current
                for variant in range(2 if direct else 16):
                    if time.monotonic()>=cutoff:
                        break
                    kind="timed_corridor" if direct else "proxy_corridor"
                    self.active_plan=[kind,left,right,variant]
                    descending=bool(self.elements[order[left],2]>self.elements[order[right],2])
                    if direct:
                        width,beam,phase,step=((10,4,.0025,.015),(12,3,.004,.0125),
                                          (8,6,.007,.014),(12,5,.006,.016))[variant]
                        self.phase=phase
                        self.diverse_frontier=variant%2==0
                        members=sorted(pending,key=lambda node:self.elements[node,2],reverse=descending)
                        measured=self.adaptive_corridor(order[left],members,clock,step,width,beam,
                            False,anchors=anchors,sink=order[right],due=arrival(best_block[-1]))
                    else:
                        candidate=self.proxy_order(pending,order[left],order[right],clock,
                                                   elapsed,descending,variant)
                        if not candidate or candidate in unique:
                            continue
                        unique.add(candidate)
                        measured=self.decode_changed(order[left],(*candidate,order[right]),clock,
                                                     .014+(variant%3)*.0015,
                                                     arrival(best_block[-1]),anchors)
                    elapsed_measure=arrival(measured[-1]) if measured else clock
                    complete=len(measured)==len(pending)+1 and elapsed_measure<arrival(best_block[-1])
                    self.trials.append({"plan":self.active_plan,"covered":len(measured),
                                        "last_arrival":elapsed_measure,"accepted":complete})
                    if complete:
                        best_block=measured
                        print("PROXY BLOCK",left,right,baseline-elapsed_measure,flush=True)
                    self.checkpoint()
                if best_block is not current:
                    changes.append((left,right))
                    legs[left:right]=best_block
                    order[left+1:right]=[row[1] for row in best_block[:-1]]
            if changes:
                shell=lambda n:self.elements[n,0]<8e6
                crossing=max(i for i,row in enumerate(legs) if shell(row[0])!=shell(row[1]))
                prefix=self.retime(order[:crossing+1],legs[:crossing],.015,True,
                                   start_at=changes[0][0])
                if prefix:
                    self.finish_from_prefix(order,prefix,crossing,
                                            ["timed_corridors" if direct else "proxy_corridors",
                                             [list(x) for x in changes]])
        except BudgetExpired:
            print("Proxy time budget reached",flush=True)
        finally:
            self.checkpoint()

    def run_joint(self, seed):
        """Sweep overlapping timing windows and propagate each release through the route."""
        self.started=time.monotonic()
        raw=json.loads(seed.read_text())
        fit,legs=validate(official(),raw["path"],raw["transfers"])
        order=raw["path"]
        self.best,self.record=fit[0],seed
        self.checkpoint()
        for width,offset,budget in ((18,0,1.15),(22,9,1.45),(16,7,1.0)):
            if time.monotonic()>=self.stop:
                break
            current=list(legs)
            improved=0
            start=0
            before=arrival(current[-1])
            for end in (*range(width+offset,len(current),width-3),len(current)):
                if time.monotonic()>=self.stop:
                    break
                left=max(start,0)
                if end-left<2:
                    break
                ready=arrival(current[left-1]) if left else 0.
                batch=current[left:end]
                self.active_plan=["joint_clock_sweep",width,offset,left,end]
                candidate=self.joint_times(batch,ready,min(self.stop,time.monotonic()+budget))
                if arrival(candidate[-1])<arrival(batch[-1])-1e-5:
                    current[left:end]=candidate
                    improved+=1
                start=end-3
            plan=["joint_clock_sweep",width,offset]
            self.trials.append({"plan":plan,"improved_windows":improved,
                                "mission_gain":before-arrival(current[-1])})
            result=self.submit(order,current,plan)
            if result:
                order,legs=result
            self.checkpoint()
        self.active_plan=None
        self.checkpoint()

    def run_repair(self, seed):
        self.started=time.monotonic()
        raw=json.loads(seed.read_text())
        fit,base=validate(official(),raw["path"],raw["transfers"])
        self.best,self.record=fit[0],seed
        order=list(raw["path"])
        legs=list(base)
        changed=0
        self.checkpoint()
        try:
            candidates=sorted(range(5,len(legs)-7),key=lambda i:-legs[i][3])
            seen=set()
            arm_stop=self.started+.53*(self.stop-self.started)
            for i in candidates:
                if time.monotonic()>arm_stop or changed>=28:
                    break
                left,right=i-2,i+4
                previous=legs[left:right]
                if seen.intersection(range(left,right)) or any(
                        self.elements[row[0],0]<8e6 or self.elements[row[1],0]<8e6
                        or row[4]>100 for row in previous):
                    continue
                self.active_plan=["overlap",left,right]
                seen.update(range(left,right))
                attempt=time.monotonic()
                replacement=self.window(order,legs,left,right,.019,7)
                elapsed=time.monotonic()-attempt
                delta=arrival(previous[-1])-arrival(replacement[-1]) if replacement else 0.
                self.trials.append({"plan":self.active_plan,"gain_at_window":delta,"seconds":elapsed})
                if replacement:
                    legs[left:right]=replacement
                    order[left+1:right]=[row[1] for row in replacement[:-1]]
                    changed+=1
                    print("REBUILT",left,right,delta,flush=True)
                self.checkpoint()
            if changed:
                for step in (.014,.017):
                    self.active_plan=["overlap_and_propagate",changed,step]
                    output=self.retime(order,legs,step,True)
                    self.trials.append({"plan":self.active_plan,"complete":output is not None})
                    if output:
                        self.submit(order,output,self.active_plan)
                        if arrival(output[-1])<arrival(legs[-1]):
                            legs=output
                    self.checkpoint()
            if time.monotonic()<self.stop:
                result=json.loads(self.record.read_text())
                pivot_candidates=sorted((i for i,row in enumerate(result["transfers"])
                    if i>=len(legs)-360 and row[4]<=100 and
                    self.elements[row[0],0]>8e6 and self.elements[row[1],0]>8e6),
                    key=lambda i:-result["transfers"][i][3])
                if result["exceptions"]<5:
                    for pivot in pivot_candidates[:3]:
                        self.active_plan=["late_exception",pivot]
                        output=self.retime(result["path"],result["transfers"],.015,True,spend_at=pivot)
                        self.trials.append({"plan":self.active_plan,"complete":output is not None})
                        if output:
                            self.submit(result["path"],output,self.active_plan)
                        self.checkpoint()
                result=json.loads(self.record.read_text())
                self.improve((result["path"],result["transfers"]),short=False)
        except BudgetExpired:
            print("Repair time budget reached",flush=True)
        finally:
            self.checkpoint()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=Path,required=True)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=165.)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--regional",action="store_true")
    modes.add_argument("--proxy",action="store_true")
    modes.add_argument("--timed-corridors",action="store_true")
    modes.add_argument("--joint-clock",action="store_true")
    p.add_argument("--label")
    args=p.parse_args()
    if not math.isfinite(args.seconds) or args.seconds<=0:
        p.error("--seconds must be positive and finite")
    solver=Repair(official(),time.monotonic()+args.seconds,args.directory)
    if args.label:
        if not args.label.replace("-","").replace("_","").isalnum():
            p.error("Label must contain only letters, digits, hyphens or underscores")
        solver.checkpoint_name=f"checkpoint_{args.label}.json"
        if (args.directory/solver.checkpoint_name).exists():
            p.error("Checkpoint label already exists")
    if args.proxy or args.timed_corridors:
        solver.run_proxy(args.seed,direct=args.timed_corridors)
    elif args.regional:
        solver.run_regions(args.seed)
    elif args.joint_clock:
        solver.run_joint(args.seed)
    else:
        solver.run_repair(args.seed)
