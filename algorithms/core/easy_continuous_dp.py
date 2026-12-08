#!/usr/bin/env python3
"""Fixed-order continuous earliest-arrival search over exact GPU frontier.
The DP is exact over the returned transfer candidates, not over continuous physics.
No changes to solutions/easy.json; only strict improvements are saved.
"""
import argparse, json, math, time
from pathlib import Path
from uuid import uuid4
from decimal import Decimal
import numpy as np
from scipy.optimize import minimize


def group_bank(data,n):
    pairs=data[:,0].astype(np.int32)*n+data[:,1].astype(np.int32)
    if np.any(pairs[1:]<pairs[:-1]):
        idx=np.argsort(pairs,kind='stable');data=data[idx];pairs=pairs[idx]
    cuts=np.r_[0,np.flatnonzero(pairs[1:]!=pairs[:-1])+1,len(data)]
    return {(int(data[l,0]),int(data[l,1])):data[l:h,2:5] for l,h in zip(cuts[:-1],cuts[1:])}


def release_after(d,t):
    z=d+t+1e-9
    exact=Decimal(str(d))+Decimal(str(t))
    while Decimal(str(z))<exact:z=math.nextafter(z,math.inf)
    return z


class Oracle:
    def __init__(self,udp,groups,deadline,ceiling,starts):
        self.u=udp;self.g=groups;self.end=deadline;self.ceiling=ceiling;self.starts=starts
        self.calls=0
    def transfer(self,a,b,d,t):
        self.calls+=1
        try:v=float(self.u.compute_transfer(a,b,float(d),float(t)))
        except (ValueError,RuntimeError,OverflowError,FloatingPointError):return math.inf
        return v if math.isfinite(v) and v>=0 else math.inf
    def earliest(self,a,b,release,cap,anchor):
        # Validated candidates are accepted independently of optimizer status.
        best=None; min_t=float(self.u.min_tof); hi=min(self.ceiling,float(self.u.max_time))
        if release+min_t>hi or time.monotonic()>=self.end:return None
        def offer(d,t):
            nonlocal best
            d=float(d);t=float(t)
            if not (d>=release and t>=min_t and d+t<=hi and (best is None or d+t<best[0])):return
            v=self.transfer(a,b,d,t)
            if v<=cap:best=(d+t,d,t,v)
        r=self.g.get((a,b),np.empty((0,3)))
        r=r[r[:,2]<=cap]
        ends=r[:,0]+r[:,1]
        after=np.flatnonzero((r[:,0]>=release)&(ends<=hi))
        if len(after):
            i=after[np.argmin(ends[after])];offer(*r[i,:2])
        if anchor is not None:offer(*anchor)
        # Include earlier grid witnesses (whose continuous neighborhoods may
        # become feasible after the required release) and distinct future basins.
        pool=[]
        if anchor is not None:pool.append(tuple(anchor))
        if len(after):
            ii=after[np.argsort(ends[after])[:min(64,len(after))]]
            for i in ii:
                p=tuple(r[i,:2])
                if all(abs(p[0]-q[0])+abs(p[1]-q[1])>.04 for q in pool):pool.append(p)
                if len(pool)>=self.starts+1:break
        before=np.flatnonzero((r[:,0]<release)&(r[:,0]>=release-.6))
        if len(before):
            rank=ends[before]+np.maximum(0.,release-r[before,0])
            for i in before[np.argsort(rank)[:min(64,len(before))]]:
                p=tuple(r[i,:2])
                if all(abs(p[0]-q[0])+abs(p[1]-q[1])>.04 for q in pool):pool.append(p)
                if len(pool)>=2*self.starts+2:break
        if not pool:return best
        # Anchor may be far from this release; choose nearby useful witnesses first.
        pool.sort(key=lambda p:max(release,p[0])+p[1])
        selected=pool[:self.starts]
        if best is not None and not any(abs(best[1]-q[0])+abs(best[2]-q[1])<1e-9 for q in selected):
            selected=[(best[1],best[2])]+selected[:max(0,self.starts-1)]
        for d0,t0 in selected:
            if time.monotonic()>=self.end:break
            # Search a local continuous neighborhood, keeping release exact.
            dlo=max(release,d0-.35);dhi=min(hi-min_t,max(release,d0)+.35)
            if dlo>dhi:continue
            tlo=max(min_t,t0-.4);thi=min(hi-release,t0+.4)
            if tlo>thi:continue
            x0=np.array([np.clip(d0,dlo,dhi),np.clip(t0,tlo,thi)])
            def c(x):return (cap-1e-4-self.transfer(a,b,*x))/100.
            def cj(x):
                h=1e-6;out=[]
                for k in (0,1):
                    xp=x.copy();xm=x.copy();xp[k]+=h;xm[k]-=h
                    if k==1 and xm[k]<=0:xm[k]=x[k]
                    out.append((c(xp)-c(xm))/(xp[k]-xm[k]))
                return np.array(out)
            try:
                fit=minimize(lambda x:float(x.sum()),x0,jac=lambda x:np.ones(2),method='SLSQP',bounds=[(dlo,dhi),(tlo,thi)],constraints=[{'type':'ineq','fun':c,'jac':cj},{'type':'ineq','fun':lambda x:hi-x.sum(),'jac':lambda x:-np.ones(2)}],options={'maxiter':45,'ftol':1e-10})
                offer(*fit.x)
            except (ValueError,RuntimeError,FloatingPointError,OverflowError):pass
        return best


def schedule(u,oracle,sol):
    path=sol['path'];B=int(u.n_dv_exception);normal=float(u.dv_threshold);special=float(u.dv_threshold_exception)
    states={0:(0.,[],[])}
    for j,(a,b) in enumerate(zip(path,path[1:])):
        if time.monotonic()>=oracle.end:return None,j
        nxt={};anchor=(sol['dep'][j],sol['tof'][j])
        for ex,(arrival,ds,ts) in sorted(states.items()):
            release=0. if not ds else release_after(ds[-1],ts[-1])
            for cap in ([normal,special] if ex<B else [normal]):
                q=oracle.earliest(a,b,release,cap,anchor)
                if q is None:continue
                finish,d,t,v=q;k=ex+int(v>normal)
                if k<=B and (k not in nxt or finish<nxt[k][0]):nxt[k]=(finish,ds+[d],ts+[t])
        # An earlier arrival with fewer exceptions dominates a later arrival.
        states={};earliest=math.inf
        for k,q in sorted(nxt.items()):
            if q[0]<earliest:states[k]=q;earliest=q[0]
        if not states:return None,j
    _,ds,ts=min(states.values(),key=lambda q:q[0]);return {'path':path,'dep':ds,'tof':ts},len(path)-1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank',type=Path,required=True);p.add_argument('--proposals',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=float,default=600);p.add_argument('--starts',type=int,default=3);a=p.parse_args()
    from main_submission import load_evaluator,read_record,audit
    u=load_evaluator('easy');_,seed,_=read_record('easy');r,_=audit(u,seed)
    if not r['strict_valid']:raise ValueError('Expected strict seed')
    best=r['fitness'][0];a.out.mkdir(parents=True,exist_ok=True)
    with np.load(a.bank,allow_pickle=False) as f:
        if str(f['instance'].item())!='easy' or str(f['verification'].item())!='passed':raise ValueError('Invalid bank')
        groups=group_bank(f['events'],u.n_tomatoes)
    raw=json.loads(a.proposals.read_text());routes=[seed];seen={tuple(seed['path'])}
    for q in raw:
        sol=q['proposal'];key=tuple(sol['path'])
        if len(key)!=u.n_tomatoes or sorted(key)!=list(range(u.n_tomatoes)):raise ValueError('Invalid proposal order')
        if key not in seen:routes.append(sol);seen.add(key)
    start=time.monotonic();deadline=start+a.seconds
    print('ROUTES',len(routes),'BANK PAIRS',len(groups),'SEED',best,flush=True)
    for i,sol in enumerate(routes):
        left=deadline-time.monotonic()
        if left<=0:break
        # Give each distinct order an opportunity; reserve remaining time.
        limit=min(deadline,time.monotonic()+max(1,left/(len(routes)-i)))
        oracle=Oracle(u,groups,limit,best,a.starts)
        cand,depth=schedule(u,oracle,sol)
        print('ROUTE',i,'OF',len(routes)-1,'DEPTH',depth,'CALLS',oracle.calls,'FINISH',None if cand is None else cand['dep'][-1]+cand['tof'][-1],flush=True)
        if cand is None:continue
        try:r,dv=audit(u,cand)
        except (ValueError,RuntimeError) as exc:print('AUDIT ERROR',exc,flush=True);continue
        print('AUDIT',json.dumps(r),flush=True)
        if r['strict_valid'] and r['fitness'][0]<best-1e-9:
            best=r['fitness'][0];dest=a.out/f'easy_continuous_dp_{best:.12f}_{uuid4().hex[:8]}.json';tmp=dest.with_suffix('.tmp')
            tmp.write_text(json.dumps({'solution':cand,'path':cand['path'],'transfers':[[x,y,d,t,v] for x,y,d,t,v in zip(cand['path'],cand['path'][1:],cand['dep'],cand['tof'],dv)],'arrival_day':best,'validation':r},indent=2,allow_nan=False));tmp.replace(dest);print('NEW STRICT RECORD',best,dest,flush=True)
    print('DONE STRICT BEST',best,'elapsed',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':main()
