#!/usr/bin/env python3
"""Medium: bidirectional, partitioned, inclination-corridor beam search.
Uses existing original ESA evaluator and SideGrid. No writes to existing records.
"""
from __future__ import annotations
import argparse, json, math, random, time, signal
from collections import Counter, defaultdict, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
import numpy as np
from medium_global_beam import Geometry, bits, maskof, save

ROOT=Path(__file__).resolve().parent
SEED=ROOT/'results/esa/medium/medium_172.824590446255_d69877b69bc8.json'

class Expired(Exception): pass

@dataclass(frozen=True)
class State:
    mask:int
    node:int
    used:int
    t:float  # elapsed in search direction
    rows:tuple  # physical transfer rows, in search order


def plan(elements, geo, seed_path, trial, rng):
    # Baseline membership control, then alternative inclination partitions.
    high=sorted(bits(geo.high),key=lambda n:elements[n,2])
    pieces=[[],[],[],[],[]]
    idx=0
    for n in seed_path:
        if bool(geo.high&(1<<n)) != bool(idx%2): idx+=1
        pieces[idx].append(n)
    assert idx==4 and list(map(len,pieces))[0::2]==[20,20,20]
    if trial==1:
        return tuple(tuple(x) for x in pieces),'incumbent-order',False
    rev=trial%4==0
    groups=[list(bits(g)) for g in geo.groups]
    if rev: high.reverse(); groups.reverse()
    # Include original split, balanced split, and splits farther into polar band.
    cut=[47,54,60,66,72,42,79][((trial-2)//2)%7]
    if trial%5==0:
        # Swap membership near the boundary, not arbitrary remote nodes.
        k=min(6,cut,len(high)-cut)
        band=high[cut-k:cut+k]; rng.shuffle(band); high[cut-k:cut+k]=band
    left=sorted(high[:cut],key=lambda n:elements[n,2],reverse=rev)
    right=sorted(high[cut:],key=lambda n:elements[n,2],reverse=rev)
    return tuple(map(tuple,[groups[0],left,groups[1],right,groups[2]])),f'inclination-{cut}-{121-cut}',rev


class Events:
    def __init__(self,udp,gridclass,anchors,due,stop,step,phase,expired):
        self.udp=udp;self.gridclass=gridclass;self.anchors=anchors;self.due=due
        self.stop=stop;self.step=step;self.phase=phase;self.expired=expired
        self.grids=OrderedDict();self.count=Counter()

    def check(self):
        if time.monotonic()>=self.stop: raise Expired

    def rows(self,a,b,t,reverse,extra,low=False,wide=False):
        self.check();self.count['queries']+=1
        # Rolling grids in elapsed coordinates; reverse epochs are due-elapsed.
        step=self.step*(.65 if low else 1.)*(.77 if wide else 1.)
        origin=math.floor(t/3.)*3.; span=min(18.,self.due-origin)
        if span<=0: return []
        phase=step*self.phase; key=(reverse,origin,step)
        if key not in self.grids:
            if len(self.grids)>=5:
                _,old=self.grids.popitem(last=False)
                old.options.cache_clear();old.ephemeris.cache_clear();old.positions.clear()
            if reverse:
                g=self.gridclass(self.udp,self.due-origin-span,self.due-origin,step,phase,self.stop,True)
            else:
                g=self.gridclass(self.udp,origin,origin+span,step,phase,self.stop,False)
            self.grids[key]=g
        g=self.grids[key]; self.grids.move_to_end(key)
        edge=(b,a) if reverse else (a,b)
        cap=self.udp.dv_threshold_exception if extra else self.udp.dv_threshold
        wait,flight=(3.5,7.) if wide else ((.7,1.4) if low else (1.8,4.5))
        out=[]
        for row in self.anchors.get(edge,()):
            dep,f,v=row[2:];end=dep+f
            start=self.due-end if reverse else dep
            finish=self.due-dep if reverse else end
            if start>=t-1e-10 and finish<=self.due and v<=cap: out.append((finish,row))
        try:
            samples=g.edges(a,b,t-origin+1e-6,wait,flight,extra)
        except self.expired as exc: raise Expired from exc
        for sample in samples:
            if sample is None: continue
            _,_,local,f,_=sample; elapsed=origin+local
            dep=self.due-elapsed-f if reverse else elapsed
            if dep<0 or f<self.udp.min_tof:continue
            start=self.due-(dep+f) if reverse else dep
            finish=self.due-dep if reverse else dep+f
            if start<t or finish>self.due: continue
            v=float(self.udp.compute_transfer(*edge,dep,f));self.count['replays']+=1
            if math.isfinite(v) and v<=cap:
                out.append((finish,(*edge,dep,f,v)))
        best={}
        for finish,row in out:
            k=int(row[4]>self.udp.dv_threshold)
            if k not in best or finish<best[k][0]: best[k]=(finish,row)
        return list(best.values())


def choose(states, width, geo, ordered, target, style):
    # Preserve endpoint and exception alternatives before filling the beam.
    positions={n:j for j,n in enumerate(ordered)}
    def merit(s):
        pending=target&~s.mask
        first=min((positions[n] for n in bits(pending)),default=len(ordered))
        progress=(s.mask&target).bit_count()
        return s.t+style*max(0,progress-first)+.15*s.used
    ranked=sorted(states.values(),key=merit); selected=[]; seen=set(); shapes=set()
    for s in ranked:
        shape=(s.node,s.used)
        if shape in shapes: continue
        shapes.add(shape);selected.append(s);seen.add((s.mask,s.node,s.used))
        if len(selected)>=width:return selected
    for s in ranked:
        if (s.mask,s.node,s.used) not in seen:selected.append(s)
        if len(selected)>=width:break
    return selected


def stage(frontier, members, geo, ev, *, reverse, width, band, branch, style,
          mandatory, allowance, low, control=False, next_members=(), log=None):
    """Cover exactly one assigned group; preserve several exit states."""
    members=tuple(members);target=maskof(members);nextmask=maskof(set(next_members))
    # All incoming states have the same coverage count for this block.
    remain=(target&~frontier[0].mask).bit_count()
    for depth in range(remain):
        ev.check();update={}
        for s in frontier:
            pending=target&~s.mask
            order=[n for n in members if pending&(1<<n)]
            if not order:continue
            entering=not bool(s.mask&target)
            required=mandatory if entering else 0
            # Keep the high corridor local to inclination ranks. Low groups
            # permit arbitrary order and rank candidates by orbital phase.
            pool=order[:(1 if control else len(order) if low else band)]
            if not control and not low and members.index(order[0])<=depth-band+2:
                pool=order[:1]
            physical=ev.due-s.t if reverse else s.t
            if not control:
                r=np.asarray(ev.udp.tomatoes[s.node].eph(physical)[0]);r/=np.linalg.norm(r)
                def metric(n):
                    v=np.asarray(ev.udp.tomatoes[n].eph(physical)[0]);v/=np.linalg.norm(v)
                    return float(np.linalg.norm(r-v))+.007*geo.floor[s.node,n]
                ranked=sorted(pool,key=metric)[:branch]
                if not low and pool[0] not in ranked:ranked.append(pool[0])
            else:ranked=pool
            for candidate_set,wide in ((ranked,False),(ranked,True),(pool,True)):
                local=False
                for b in candidate_set:
                    if s.used>=allowance and required:continue
                    extra=s.used<allowance and (required or not low)
                    # Future stage crossing is reserved by caller. Only permit
                    # geometrically possible arcs for this budget class.
                    if not ((geo.special if extra else geo.normal)[s.node]&(1<<b)):continue
                    left=pending^(1<<b)
                    if left and not ((geo.special if extra else geo.normal)[b]&left):continue
                    if not left and nextmask and not (geo.special[b]&nextmask):continue
                    for end,row in ev.rows(s.node,b,s.t,reverse,extra,low and not entering,wide):
                        used=s.used+int(row[4]>ev.udp.dv_threshold)
                        if used>allowance or (required and used==s.used):continue
                        # For identical mask/endpoint/budget, earlier elapsed wins.
                        key=(s.mask|(1<<b),b,used)
                        old=update.get(key)
                        if old is None or end<old.t:
                            update[key]=State(key[0],b,used,end,(*s.rows,row));local=True
                if local:break
        if not update:
            if log:log('BLOCKED',{'depth':depth,'block_size':len(members),'side':'back' if reverse else 'forward'})
            return []
        frontier=choose(update,width,geo,members,target,style)
        if log and ((depth+1)%10==0 or depth+1==remain):
            log('STAGE',{'side':'back' if reverse else 'forward','block_size':len(members),'covered':depth+1,'elapsed':min(s.t for s in frontier),'frontier':len(frontier),'queries':ev.count['queries']})
    return frontier


def build_side(blocks,geo,ev,reverse,width,band,branch,style,control,log,high_allowance=2):
    first=blocks[0];roots=first[-1:] if control and reverse else first[:1] if control else first
    # For the reverse control blocks are already reversed, so root is first.
    if control: roots=first[:1]
    front=[State(1<<n,n,0,0.,()) for n in roots]
    # Keep roots broad (at most twenty). The beam narrows after first expansion.
    for k,members in enumerate(blocks):
        if k==0 and not control:
            # Root masks differ, but all have exactly one member covered.
            pass
        future=blocks[k+1] if k+1<len(blocks) else ()
        allowance=0 if k==0 else high_allowance  # globally allocated crossing + optional exception
        front=stage(front,members,geo,ev,reverse=reverse,width=width,band=band,branch=branch,
                    style=style,mandatory=int(k>0),allowance=allowance,low=(k==0),
                    control=control,next_members=future,log=log)
        if not front:return []
    return front


def bridge(left,right,middle,geo,ev,width,band,branch,style,control,log):
    # Two outer crossings are already paid. Two more are necessary through
    # the central low group. Keep the total budget at five.
    best=None; middlemask=maskof(middle)
    for spend in sorted({s.used for s in left}):
        ls=[s for s in left if s.used==spend]
        rs=[s for s in right if spend+s.used+2<=5]
        if not rs:continue
        # Right labels carry fixed physical latest entry times.
        join_nodes=[s.node for s in rs]
        mid=stage(ls,middle,geo,ev,reverse=False,width=width,band=band,branch=branch,
                  style=style,mandatory=1,allowance=spend+1,low=True,control=control,
                  next_members=join_nodes,log=log)
        for f in mid:
            for b in rs:
                if f.used+b.used+1>5:continue
                if (f.mask&b.mask) or (f.mask|b.mask)!=((1<<181)-1):continue
                latest=ev.due-b.t
                if f.t>=latest or not (geo.special[f.node]&(1<<b.node)):continue
                for end,row in ev.rows(f.node,b.node,f.t,False,True,False,True):
                    if end>latest+1e-10 or row[4]<=ev.udp.dv_threshold:continue
                    chain=(*f.rows,row,*reversed(b.rows))
                    if len(chain)!=180:continue
                    score=chain[-1][2]+chain[-1][3]
                    if best is None or score<best[0]:best=score,chain
        log('JOIN',{'left_exceptions':spend,'left_labels':len(ls),'right_labels':len(rs),'middle_labels':len(mid),'candidate':None if best is None else best[0]})
    return best


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=Path,default=SEED);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=1800);p.add_argument('--trial-seconds',type=float,default=360)
    p.add_argument('--target',type=float,default=140.);p.add_argument('--beam',type=int,default=12)
    p.add_argument('--band',type=int,default=7);p.add_argument('--branch',type=int,default=4)
    p.add_argument('--random-seed',type=int,default=140);args=p.parse_args()
    if min(args.seconds,args.trial_seconds,args.beam,args.band,args.branch,args.target)<=0:p.error('positive settings required')
    from main import load_evaluator,read_record,audit,candidate_schedule
    from medium_coupled.meet import SideGrid
    from pareto_easy import BudgetExpired
    udp=load_evaluator('medium');_,seed,_=read_record('medium',args.seed);result,dvs=audit(udp,seed)
    if not result['strict_valid']:raise ValueError('Use the corrected strict Medium record')
    baseline=result['fitness'][0];best=baseline;geo=Geometry(udp.tomato_orbital_parameters)
    anchors=defaultdict(list)
    for a,b,d,f,v in zip(seed['path'],seed['path'][1:],seed['dep'],seed['tof'],dvs):anchors[a,b].append((a,b,d,f,v))
    args.out.mkdir(parents=True,exist_ok=True);stop=time.monotonic()+args.seconds
    trials=[];rng=random.Random(args.random_seed);trial=0
    def log(tag,data):print(tag,json.dumps(data,allow_nan=False),flush=True)
    def intr(*_):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,intr)
    print('START',baseline,'target',args.target,flush=True)
    try:
        while time.monotonic()<stop and best>args.target:
            trial+=1;control=trial==1
            blocks,kind,reverse=plan(udp.tomato_orbital_parameters,geo,seed['path'],trial,rng)
            # Control uses near-incumbent deadline to test complete reconstruction.
            # Other trials vary deadline; target is a goal, not a proof bound.
            due=baseline+.001 if control else min(best,max(args.target,[best,170.,best,165.,160.][(trial-2)%5]))
            left_budget,right_budget=(2,2) if control else ((1,2) if trial%2==0 else (2,1))
            step=.024 if control else [.019,.014,.026][(trial-2)%3]
            deadline=min(stop,time.monotonic()+args.trial_seconds)
            ev=Events(udp,SideGrid,anchors,due,deadline,step,.3 if control else rng.uniform(.15,.85),BudgetExpired)
            log('TRIAL',{'trial':trial,'plan':kind,'reverse_group_order':reverse,'sizes':list(map(len,blocks)),'due':due,'step':step,'beam':args.beam,'side_budgets':[left_budget,right_budget]})
            status='blocked';score=None
            try:
                # Construct backward first: reserve terminal clock independently.
                right=build_side([tuple(reversed(blocks[4])),tuple(reversed(blocks[3]))],geo,ev,True,args.beam,args.band,args.branch,.18,control,log,high_allowance=right_budget)
                left=build_side(blocks[:2],geo,ev,False,args.beam,args.band,args.branch,.18,control,log,high_allowance=left_budget) if right else []
                if left and right:
                    pairs=[(f,b) for f in left for b in right if f.used+b.used+2<=5]
                    slack=max((due-f.t-b.t for f,b in pairs),default=None)
                    log('JOIN_DIAGNOSTIC',{'forward_min':min(f.t for f in left),'backward_min':min(b.t for b in right),'compatible_pairs':len(pairs),'best_slack_days':slack,'left_usage':dict(Counter(f.used for f in left)),'right_usage':dict(Counter(b.used for b in right))})
                    joined=bridge(left,right,blocks[2],geo,ev,args.beam,args.band,args.branch,.18,control,log) if slack is not None and slack>0 else None
                    status='no_join' 
                    if joined:
                        _,rows=joined
                        sol={'path':[rows[0][0]]+[r[1] for r in rows],'dep':[r[2] for r in rows],'tof':[r[3] for r in rows]}
                        sol=candidate_schedule(sol)
                        if sol is not None:
                            checked,measured=audit(load_evaluator('medium'),sol)
                            if checked['strict_valid']:
                                score=checked['fitness'][0];status='valid'
                                if score<best-1e-7:
                                    best=score;path=sol['path'];rows=[[a,b,d,f,v] for a,b,d,f,v in zip(path,path[1:],sol['dep'],sol['tof'],measured)]
                                    record=args.out/'records'/f'medium_{best:.12f}_{uuid4().hex[:8]}.json'
                                    save(record,{'solution':sol,'path':path,'transfers':rows,'arrival_day':best,'exceptions':checked['exceptions'],'validation':checked,'provenance':{'method':'hierarchical_bidirectional_beam','plan':kind,'due':due,'trial':trial}})
                                    print('RECORD',best,record,flush=True)
                            else:status='strict_rejected'
            except Expired:status='time_limit'
            except ValueError as e:status='rejected';print('REJECTED',str(e),flush=True)
            trials.append({'trial':trial,'plan':kind,'status':status,'score':score,'queries':ev.count['queries']})
            log('TRIAL_DONE',trials[-1]);save(args.out/'summary.json',{'best':best,'trials':trials})
    except KeyboardInterrupt: print('INTERRUPTED',flush=True)
    finally: print('DONE',best,'trials',len(trials),flush=True)

if __name__=='__main__':main()
