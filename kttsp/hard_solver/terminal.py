"""Test fifth-exception placement with a freshly reconstructed final low shell."""
import argparse
import json
import math
from pathlib import Path
import time

from hard_solver.solver import Search, official, validate, arrival, save
from hard_solver.repair import Repair
from pareto_easy import BudgetExpired


class Terminal(Search):
    def run_late_forward(self, seed):
        """Keep the successful first passage, then diversify the second one."""
        self.started=time.monotonic()
        raw=json.loads(seed.read_text())
        order=raw["path"]
        fit,legs=validate(official(),order,raw["transfers"])
        self.best,self.record=fit[0],seed
        shell=lambda n:self.elements[n,0]<8e6
        crossings=[i for i,(a,b,*_) in enumerate(legs) if shell(a)!=shell(b)]
        if len(crossings)!=4:
            raise ValueError("Second-passage reconstruction requires four crossings")
        reverse=bool(self.elements[order[0],2]>math.pi/2)
        configs=((0,10,3,.0135,.0035,0.),(13,12,3,.014,.004,.25),
                 (4,12,2,.015,.0025,.72),(21,9,4,.0125,.008,1.13),
                 (5,8,0,.013,.0055,.32))
        try:
            for offset,width,beam,step,phase,hold in configs:
                if time.monotonic()>=self.stop:
                    break
                cut=crossings[2]+offset
                prefix=legs[:cut]
                missing=set(order[cut+1:])
                raw_blocks=self.blocks(reverse,.5,200 if beam else width)
                blocks=[]
                for block in raw_blocks:
                    group=tuple(n for n in block if n in missing)
                    if not group:
                        continue
                    if (blocks and len(group)>=2 and len(blocks[-1])>=2
                            and not shell(group[0]) and not shell(blocks[-1][0])
                            and abs(self.elements[group[0],2]-self.elements[group[-1],2])<.1
                            and abs(self.elements[blocks[-1][0],2]-self.elements[group[-1],2])<.11):
                        blocks[-1]=(*blocks[-1],*group)
                    else:
                        blocks.append(group)
                self.phase=phase
                self.diverse_frontier=offset%2==1
                spent=sum(row[4]>100 for row in prefix)
                mandatory=2 if shell(order[cut]) else 1
                allocate=int(spent+mandatory<5)
                plan=["late_forward_passage",cut,width,beam,step,phase,allocate,hold]
                self.active_plan=plan
                route,schedule,status=self.construct(reverse,.5,4,1.5,(.0048,step),
                    width,beam,prefix=(order[:cut+1],prefix),remaining_blocks=blocks,
                    adaptive=bool(beam),allocate=allocate,fallback=True,
                    ready_after=arrival(prefix[-1])+hold)
                self.trials.append({"plan":plan,"visited":len(route),"status":status,
                                    "last_arrival":arrival(schedule[-1])})
                self.submit(route,schedule,plan)
                print(plan,status,len(route),arrival(schedule[-1]),flush=True)
                self.checkpoint()
        except BudgetExpired:
            print("Late-passage time budget reached",flush=True)
        finally:
            self.checkpoint()

    def run_terminal(self, seed):
        self.started=time.monotonic()
        data=json.loads(seed.read_text())
        order=data["path"]
        fit,legs=validate(official(),order,data["transfers"])
        self.best,self.record=fit[0],seed
        crossing=max(i for i,(a,b,*_) in enumerate(legs)
                     if (self.elements[a,0]<8e6)!=(self.elements[b,0]<8e6))
        reserve=legs[:crossing]
        low=tuple(order[crossing+1:])
        pivot=sorted((i for i in range(max(0,crossing-260),crossing)
                  if legs[i][-1]<=100 and self.elements[legs[i][0],0]>8e6),
                  key=lambda i:-(legs[i][3]+max(0.,legs[i][2]-arrival(legs[i-1]))))[:5]
        options=[None]+(pivot if data["exceptions"]<5 else [])
        try:
            for position in options:
                if time.monotonic()>=self.stop:
                    break
                self.active_plan=["fresh_terminal",position]
                prefix=self.retime(order[:crossing+1],reserve,.015,True,spend_at=position)                     if position is not None else reserve
                if prefix is None:
                    self.trials.append({"plan":self.active_plan,"status":"prefix blocked"})
                    self.checkpoint()
                    continue
                self.trials.append({"plan":self.active_plan,"prefix_arrival":arrival(prefix[-1])})
                for step,k in ((.0045,4),(.0035,3),(.006,5)):
                    attempt=["fresh_terminal",position,step,k]
                    self.active_plan=attempt
                    route,journey,status=self.construct(False,.5,k,1.5,(step,.013),
                       prefix=(order[:crossing+1],prefix),remaining_blocks=[low])
                    self.trials.append({"plan":attempt,"status":status,"visited":len(route),
                        "last_arrival":arrival(journey[-1])})
                    self.submit(route,journey,attempt)
                    self.checkpoint()
        except BudgetExpired:
            print("Terminal time budget reached",flush=True)
        finally:
            self.checkpoint()


class DeadlineTerminal(Terminal):
    """Build the entire second passage backward from an actual target finish."""

    def measure(self,a,b,d,f):
        if self.reverse_deadline is None:
            return super().measure(a,b,d,f)
        return super().measure(b,a,self.reverse_deadline-d-f,f)

    def run_deadlines(self, seed, days):
        self.started=time.monotonic()
        raw=json.loads(seed.read_text())
        order=raw["path"]
        fit,legs=validate(official(),order,raw["transfers"])
        self.best,self.record=fit[0],seed
        shell=lambda n:self.elements[n,0]<8e6
        crossings=[i for i,row in enumerate(legs) if shell(row[0])!=shell(row[1])]
        if len(crossings)!=4:
            raise ValueError("Deadline reconstruction expects three low-shell visits")
        reverse=self.elements[order[0],2]<math.pi/2
        cut_configs=((9,12,2,.015,.0045),(23,11,2,.014,.0072),
                     (6,12,3,.0135,.0025))
        closest=math.inf
        try:
            for index,day in enumerate(days):
                if time.monotonic()>=self.stop:
                    break
                offset,width,beam,mesh,phase=cut_configs[index%len(cut_configs)]
                cut=crossings[2]+offset
                prefix=legs[:cut]
                missing=set(order[cut+1:])
                groups=[tuple(n for n in b if n in missing)
                        for b in self.blocks(reverse,.5,200)]
                groups=[b for b in groups if b]
                if not groups or any(not shell(n) for n in groups[0]):
                    raise RuntimeError("Expected an unvisited terminal low-shell group")
                anchor=order[cut]
                start=order[-1] if index%2==0 else groups[0][len(groups[0])//2]
                spent=sum(row[4]>100 for row in prefix)
                allocate=int(spent<4)
                self.reverse_deadline=day
                self.phase=phase
                self.diverse_frontier=True
                self.grids.clear()
                plan=["backward_second_passage",day,cut,width,beam,mesh,phase,allocate]
                self.active_plan=plan
                route,reverse_legs,status=self.construct(reverse,.5,4,1.1,(.0048,mesh),
                    width,beam,prefix=([start],[]),remaining_blocks=[*groups,(anchor,)],
                    adaptive=True,allocate=allocate,fallback=True)
                joined=False
                required=arrival(prefix[-1])
                latest=day-arrival(reverse_legs[-1]) if reverse_legs else day
                raw_gap=required-latest
                if status=="complete":
                    physical=[(b,a,day-d-f,f,dv) for a,b,d,f,dv in reversed(reverse_legs)]
                    physical_path=order[:cut]+list(reversed(route))
                    self.reverse_deadline=None
                    self.grids.clear()
                    if 0.<raw_gap<6.:
                        start=max(1, cut-125)
                        fitted=self.retime(order[:cut+1],prefix,.0115,True,start_at=start)
                        if fitted and arrival(fitted[-1])<required:
                            prefix=fitted
                            required=arrival(prefix[-1])
                        if required>latest:
                            window=cut-18
                            fitted=Repair.joint_times(self,prefix[window:],arrival(prefix[window-1]),
                                                      min(self.stop,time.monotonic()+5.))
                            prefix=[*prefix[:window],*fitted]
                            required=arrival(prefix[-1])
                    if latest>=required-1e-9:
                        self.submit(physical_path,[*prefix,*physical],plan)
                        joined=True
                    elif required-latest<min(closest,12.):
                        closest=required-latest
                        save(self.directory/f"near_{self.checkpoint_name}",{
                            "path":physical_path,"transfers":[*prefix,*physical],"gap":closest,
                            "latest":latest,"prefix_ready":required,"plan":plan})
                self.trials.append({"plan":plan,"covered":len(route),"status":status,
                    "latest":latest,"prefix_ready":required,
                    "raw_gap":raw_gap if status=="complete" else None,
                    "gap":required-latest if status=="complete" else None,"joined":joined})
                print(plan,status,len(route),"latest",latest,"prefix",required,flush=True)
                self.checkpoint()
        except BudgetExpired:
            print("Backward deadline time budget reached",flush=True)
        finally:
            self.reverse_deadline=None
            self.checkpoint()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=Path,required=True)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--seconds",type=float,default=110.)
    p.add_argument("--label")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--deadlines",type=float,nargs="+")
    mode.add_argument("--late-forward",action="store_true")
    args=p.parse_args()
    if not math.isfinite(args.seconds) or args.seconds<=0:
        p.error("--seconds must be positive and finite")
    if args.deadlines and any(not math.isfinite(day) or not 0<day<=3000 for day in args.deadlines):
        p.error("Deadlines must be finite and inside the official time bounds")
    cls=DeadlineTerminal if args.deadlines else Terminal
    solver=cls(official(),time.monotonic()+args.seconds,args.directory)
    if args.label:
        if not args.label.replace("-","").replace("_","").isalnum():
            p.error("Label must contain only letters, digits, hyphens or underscores")
        solver.checkpoint_name=f"checkpoint_{args.label}.json"
        if (args.directory/solver.checkpoint_name).exists():
            p.error("Checkpoint label already exists")
    if args.deadlines:
        solver.run_deadlines(args.seed,args.deadlines)
    elif args.late_forward:
        solver.run_late_forward(args.seed)
    else:
        solver.run_terminal(args.seed)
