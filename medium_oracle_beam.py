#!/usr/bin/env python3
"""Experimental hybrid oracle: sampled expansion, selective continuous refinement.
Run from repository root, alongside medium_hierarchical_v2.py. No in-place writes.
"""
from collections import defaultdict
import math
import sys
import time
import numpy as np
from scipy.optimize import minimize
import medium_hierarchical_v2 as v2
from medium_global_beam import bits, maskof

BaseEvents = v2.Events
base_plan = v2.plan


def refine(udp, edge, row, ready, due, reverse, radius, stop):
    """Refine in elapsed coordinates; evaluate in physical forward epochs.
    Return original row if the local numerical solve cannot improve it.
    """
    dep, tof, dv = row[2:]
    cap = udp.dv_threshold_exception if dv > udp.dv_threshold else udp.dv_threshold
    s0 = due-dep-tof if reverse else dep
    lower = max(ready, 0., s0-radius)
    upper = min(due-udp.min_tof, s0+radius)
    flo = max(udp.min_tof, tof-radius)
    fhi = min(due-lower, tof+radius)
    original = (s0+tof, tuple(row))
    if lower > upper or flo > fhi or s0 < ready-1e-10:
        return original
    cache = {}
    def cost(x):
        if time.monotonic() >= stop:
            raise v2.Expired
        s, f = map(float,x)
        d = due-s-f if reverse else s
        if d < 0 or f < udp.min_tof or s+f > due+1e-9:
            return 1e6
        key = (d,f)
        if key not in cache:
            try:
                val = float(udp.compute_transfer(*edge,d,f))
            except (RuntimeError, ValueError):
                val = math.inf
            cache[key] = val if math.isfinite(val) else 1e6
        return cache[key]
    x0 = [min(upper,max(lower,s0)), min(fhi,max(flo,tof))]
    try:
        result = minimize(lambda x: float(x[0]+x[1]), x0,
            method='SLSQP', bounds=[(lower,upper),(flo,fhi)],
            constraints=[{'type':'ineq','fun':lambda x: cap-1e-5-cost(x)},
                         {'type':'ineq','fun':lambda x: due-float(x[0]+x[1])}],
            options={'maxiter':18,'ftol':1e-9,'eps':1e-7})
        s,f = map(float,result.x); d = due-s-f if reverse else s
        actual_start = due-(d+f) if reverse else d
        finish = due-d if reverse else d+f
        val=cost([s,f])
        if (d>=0 and f>=udp.min_tof and actual_start>=ready and finish<=due
            and val<=cap and finish<original[0]-1e-9):
            return finish,(*edge,d,f,val)
    except (ValueError, FloatingPointError, RuntimeError):
        pass
    return original


class HybridEvents(BaseEvents):
    # Reuse genuine, individually replayed events during a trial. Do not store misses.
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.bank=defaultdict(list)
    def rows(self,a,b,t,reverse,extra,low=False,wide=False,refine_now=True):
        edge=(b,a) if reverse else (a,b)
        cap=self.udp.dv_threshold_exception if extra else self.udp.dv_threshold
        self.check()
        raw=super().rows(a,b,t,reverse,extra,low,wide)
        # An earlier result on the narrow lattice does not dominate unsearched wide events.
        # Spend the second query when missing or when a long transfer is found.
        if refine_now and not wide and (not raw or min(r[1][3] for r in raw)>2.5):
            raw+=super().rows(a,b,t,reverse,extra,low,True)
        for row in self.bank[edge]:
            d,f,v=row[2:]
            start=self.due-(d+f) if reverse else d
            end=self.due-d if reverse else d+f
            if start>=t and end<=self.due and v<=cap:
                raw.append((end,row))
        best={}
        for end,row in raw:
            k=int(row[4]>self.udp.dv_threshold)
            if k not in best or end<best[k][0]:best[k]=(end,row)
        # Refine only winning options, not every sampled cell.
        for k,(end,row) in (list(best.items()) if refine_now else []):
            self.check()
            pair=refine(self.udp,edge,row,t,self.due,reverse,
                        max(.04,self.step*3),self.stop)
            self.count['refines']+=1
            j=int(pair[1][4]>self.udp.dv_threshold)
            if j not in best or pair[0]<best[j][0]:best[j]=pair
        saved=self.bank[edge]
        for _,row in best.values():
            row=tuple(row)
            if row not in saved:saved.append(row)
        if len(saved)>64: del saved[:-64]
        return list(best.values())


def connected(adj,start,remaining):
    vertices=remaining|(1<<start)
    seen=1<<start; frontier=seen
    while frontier:
        new=0
        for a in bits(frontier):new|=adj[a]
        frontier=new&vertices&~seen
        seen|=frontier
    return seen==vertices


def stage(frontier,members,geo,ev,*,reverse,width,band,branch,style,mandatory,
          allowance,low,control=False,next_members=(),log=None):
    members=tuple(members);target=maskof(members);nextmask=maskof(set(next_members))
    positions={n:i for i,n in enumerate(members)}
    remain=(target&~frontier[0].mask).bit_count()
    for depth in range(remain):
        ev.check();update={}
        for s in frontier:
            pending=target&~s.mask
            entering=not bool(s.mask&target)
            required=mandatory if entering else 0
            if required and s.used>=allowance:continue
            extra=s.used<allowance and (required or not low)
            adj=geo.special if extra else geo.normal
            order=[n for n in members if pending&(1<<n)]
            pool=order[:1] if control else [n for n in order if adj[s.node]&(1<<n)]
            # No hard inclination cutoff. Only use optimistic geometry to reject
            # disconnected remaining graphs, never reject by phase alone.
            viable=[]
            for n in pool:
                left=pending^(1<<n)
                if left and (not adj[n]&left or not connected(adj,n,left)):continue
                if not left and nextmask and not geo.special[n]&nextmask:continue
                viable.append(n)
            pool=viable
            if not pool:continue
            if control:ranked=pool
            else:
                physical=ev.due-s.t if reverse else s.t
                r=np.asarray(ev.udp.tomatoes[s.node].eph(physical)[0]);r=r/np.linalg.norm(r)
                def metric(n):
                    v=np.asarray(ev.udp.tomatoes[n].eph(physical)[0]);v=v/np.linalg.norm(v)
                    # Soft corridor preference; no rank is forbidden.
                    return float(np.linalg.norm(r-v))+.007*geo.floor[s.node,n]+(.012*abs(positions[n]-depth) if not low else 0.)
                ranked=sorted(pool,key=metric)[:branch]
                if not low:
                    # Preserve earliest pending ranks and a constrained-degree alternative.
                    ranked=list(dict.fromkeys(ranked+pool[:2]+[min(pool,key=lambda n:(adj[n]&pending).bit_count())]))
            for candidates,wide in ((ranked,False),(ranked,True),(pool,True)):
                local=False
                for b in candidates:
                    for end,row in ev.rows(s.node,b,s.t,reverse,extra,low and not entering,wide,refine_now=control):
                        used=s.used+int(row[4]>ev.udp.dv_threshold)
                        if used>allowance or (required and used==s.used):continue
                        left=pending^(1<<b)
                        remaining_adj=geo.special if used<allowance and not low else geo.normal
                        if left and not connected(remaining_adj,b,left):continue
                        key=(s.mask|(1<<b),b,used)
                        old=update.get(key)
                        if old is None or end<old.t:
                            update[key]=v2.State(key[0],b,used,end,(*s.rows,row))
                        local=True
                if local:break
        if not update:
            if log:log('BLOCKED',{'depth':depth,'block_size':len(members),'side':'back' if reverse else 'forward'})
            return []
        if control:
            frontier=v2.choose(update,width,geo,members,target,style*.35)
        else:
            # First rank inexpensive sampled labels. Refine a bounded shortlist,
            # never every attempted arc. Keep each original feasible label.
            shortlist=v2.choose(update,width+max(2,width//2),geo,members,target,style*.35)
            selected={(q.mask,q.node,q.used):q for q in shortlist}
            for q in shortlist:
                ev.check()
                row=q.rows[-1]
                if len(q.rows)>1:
                    prev=q.rows[-2]
                    ready=ev.due-prev[2] if reverse else prev[2]+prev[3]
                else:
                    ready=0.
                finish,better=refine(ev.udp,tuple(row[:2]),row,ready,ev.due,
                                     reverse,max(.04,ev.step*3),ev.stop)
                ev.count['refines']+=1
                used=q.used-int(row[4]>ev.udp.dv_threshold)+int(better[4]>ev.udp.dv_threshold)
                if used==q.used and finish<q.t-1e-9:
                    key=(q.mask,q.node,used)
                    if key not in selected or finish<selected[key].t:
                        selected[key]=v2.State(q.mask,q.node,used,finish,(*q.rows[:-1],better))
                    saved=ev.bank[tuple(better[:2])]
                    if better not in saved:saved.append(better)
                    if len(saved)>64:del saved[:-64]
            frontier=v2.choose(selected,width,geo,members,target,style*.35)
        if log and ((depth+1)%10==0 or depth+1==remain):
            log('STAGE',{'side':'back' if reverse else 'forward','block_size':len(members),'covered':depth+1,'elapsed':min(s.t for s in frontier),'frontier':len(frontier),'queries':ev.count['queries'],'refines':ev.count['refines']})
    return frontier


def plan(elements,geo,seed_path,trial,rng):
    if trial==2:
        blocks,_,_=base_plan(elements,geo,seed_path,1,rng)
        return tuple(tuple(sorted(b,key=lambda n:elements[n,2])) if i%2 else b for i,b in enumerate(blocks)), 'incumbent-membership-flexible',False
    return base_plan(elements,geo,seed_path,trial,rng)


def probe():
    import argparse,json
    from main import load_evaluator,read_record,audit
    from medium_coupled.meet import SideGrid
    from pareto_easy import BudgetExpired
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=240);p.add_argument('--seed',default=v2.SEED)
    args=p.parse_args();u=load_evaluator('medium');_,s,_=read_record('medium',args.seed);check,dvs=audit(u,s)
    assert check['strict_valid']
    path,dep,tof=(s[k] for k in ('path','dep','tof'))
    due=check['fitness'][0]+.001;stop=time.monotonic()+args.seconds
    selected=[60,118,113,57,35,44,110,143,154,103]
    counts=defaultdict(int)
    for leg in selected:
        i=leg-1;a,b=path[i:i+2]
        for rev in (False,True):
            if time.monotonic()>=stop:print('PROBE_DONE',dict(counts),flush=True);return
            ready=due-(dep[i+1] if i+1<len(dep) else due) if rev else (dep[i-1]+tof[i-1] if i else 0.)
            ref=due-dep[i] if rev else dep[i]+tof[i]
            ev=HybridEvents(u,SideGrid,{},due,min(stop,time.monotonic()+10),.019,.3,BudgetExpired)
            try:
                rows=ev.rows(b if rev else a,a if rev else b,ready,rev,False,False,False)
                # In the benchmark always compare the explicit wider mode too.
                rows+=ev.rows(b if rev else a,a if rev else b,ready,rev,False,False,True)
                if rows:
                    end,row=min(rows,key=lambda r:r[0]);delay=end-ref
                    status='no_worse' if delay<=1e-8 else 'slower'
                else:delay=None;status='miss'
            except (v2.Expired,BudgetExpired):delay=None;status='timeout'
            counts[status]+=1
            print('PROBE',json.dumps({'leg':leg,'side':'back' if rev else 'forward','status':status,'delay_days':delay,'refines':ev.count['refines']}),flush=True)
    print('PROBE_DONE',dict(counts),flush=True)


if __name__=='__main__':
    if '--probe' in sys.argv:
        sys.argv.remove('--probe');probe()
    else:
        v2.Events=HybridEvents;v2.stage=stage;v2.plan=plan
        v2.main()
