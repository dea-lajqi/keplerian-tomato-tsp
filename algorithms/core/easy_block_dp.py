#!/usr/bin/env python3
"""Exact sampled-event DP over three reorderable blocks, with strict seed events.
Does not modify the official record. Not a continuous or unrestricted optimum.
"""
import argparse, json, math, time
from decimal import Decimal
from pathlib import Path
from uuid import uuid4
import numpy as np


def release(d,t):
    z=d+t; exact=Decimal(str(d))+Decimal(str(t))
    while Decimal(str(z))<exact: z=math.nextafter(z, math.inf)
    return z

class Lookup:
    def __init__(self, data, extras, n, normal, special, min_t, horizon):
        self.tables={}; self.calls=0
        pairs=data[:,0].astype(np.int32)*n+data[:,1].astype(np.int32)
        if np.any(pairs[1:]<pairs[:-1]):
            ix=np.argsort(pairs,kind='stable'); data=data[ix]; pairs=pairs[ix]
        cuts=np.r_[0,np.flatnonzero(pairs[1:]!=pairs[:-1])+1,len(data)]
        groups={}
        for l,h in zip(cuts[:-1],cuts[1:]):
            if h>l: groups[tuple(map(int,data[l,:2]))]=data[l:h,2:5]
        for edge in set(groups)|set(extras):
            r=groups.get(edge,np.empty((0,3)))
            e=np.asarray(extras.get(edge,[]),dtype=float).reshape(-1,3)
            if len(e):r=np.concatenate((r,e))
            valid=np.all(np.isfinite(r),axis=1)&(r[:,0]>=0)&(r[:,1]>=min_t)&(r[:,2]>=0)&(r[:,2]<=special)&(r[:,0]+r[:,1]<=horizon)
            r=r[valid]
            for k,mask in enumerate((r[:,2]<=normal,r[:,2]>normal)):
                z=r[mask];
                if not len(z):continue
                z=z[np.argsort(z[:,0],kind='stable')]; ends=z[:,0]+z[:,1]; rel=ends.copy()
                off=np.flatnonzero((z[:,0]*64!=np.rint(z[:,0]*64))|(z[:,1]*64!=np.rint(z[:,1]*64)))
                for j in off: rel[j]=release(float(z[j,0]),float(z[j,1]))
                # Choose minimum required release, then float arrival. Suffix argmin.
                # Reverse cumulative minima, using latest index for ties.
                ix=np.empty(len(z),dtype=np.int32); best=len(z)-1
                for j in range(len(z)-1,-1,-1):
                    if (rel[j],ends[j])<(rel[best],ends[best]):best=j
                    ix[j]=best
                self.tables[(*edge,k)]=(z,rel,ix)
    def get(self,a,b,k,t):
        self.calls+=1
        table=self.tables.get((a,b,k))
        if table is None:return None
        z,rel,ix=table;j=int(np.searchsorted(z[:,0],t,side='left'))
        if j==len(z):return None
        j=ix[j];d,f,v=map(float,z[j]);return float(rel[j]),(a,b,d,f,v)

# state: (required next release, start node, tuple of transfers)
def keep(dst,key,st):
    old=dst.get(key)
    if old is None or st[0]<old[0]:dst[key]=st

def extend(L,states,b,B):
    out={}
    for (last,e),s in states.items():
        for k in range(min(1,B-e)+1):
            r=L.get(last,b,k,s[0])
            if r:keep(out,(b,e+k),(r[0],s[1],s[2]+(r[1],)))
    return out

def block(L,states,nodes,B,deadline=math.inf):
    n=len(nodes);full=(1<<n)-1;cur={}
    if states is None:
        for i,a in enumerate(nodes):cur[1<<i,a,0]=(0.,a,())
        begin=1
    else:
        cur={(0,a,e):s for (a,e),s in states.items()};begin=0
    for depth in range(begin,n):
        nxt={}
        for (mask,a,e),s in cur.items():
            if time.monotonic()>deadline:raise TimeoutError('Block deadline')
            remaining=full^mask
            while remaining:
                bit=remaining&-remaining;remaining^=bit;b=nodes[bit.bit_length()-1]
                for k in range(min(1,B-e)+1):
                    r=L.get(a,b,k,s[0])
                    if r:keep(nxt,(mask|bit,b,e+k),(r[0],s[1],s[2]+(r[1],)))
        cur=nxt
    return {(a,e):s for (_,a,e),s in cur.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank',type=Path,required=True);p.add_argument('--seed',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=float,default=180);a=p.parse_args()
    from main_submission import load_evaluator,read_record,audit
    u=load_evaluator('easy');_,sol,_=read_record('easy',a.seed);rep,dvs=audit(u,sol)
    if not rep['strict_valid']:raise ValueError('Need strict seed')
    best=rep['fitness'][0];path=sol['path'];B=u.n_dv_exception
    extras={}
    for x,y,d,t,v in zip(path,path[1:],sol['dep'],sol['tof'],dvs):extras.setdefault((x,y),[]).append((d,t,v))
    with np.load(a.bank,allow_pickle=False) as f:
        if str(f['instance'].item())!='easy' or str(f['verification'].item())!='passed':raise ValueError('Wrong bank')
        data=f['events']
    L=Lookup(data,extras,u.n_tomatoes,u.dv_threshold,u.dv_threshold_exception,u.min_tof,best);del data
    print('LOOKUP READY',len(L.tables),'class-pair tables',flush=True)
    deadline=time.monotonic()+a.seconds
    def report(label,st):
        d={}
        for (_,e),s in st.items():d[e]=min(d.get(e,math.inf),s[0])
        print(label,'states',len(st),'earliest_by_exceptions',json.dumps(d),'calls',L.calls,flush=True)
    # Control: every seed transfer is included, so seed must be reproducible.
    st={(path[0],0):(0.,path[0],())}
    for b in path[1:]:st=extend(L,st,b,B)
    if not st:raise RuntimeError('CONTROL FAIL: seed lost; do not trust search')
    control=min(st.values(),key=lambda s:s[2][-1][2]+s[2][-1][3]);print('CONTROL FINISH',control[2][-1][2]+control[2][-1][3],'seed',best,flush=True)
    if control[2][-1][2]+control[2][-1][3]>best+1e-9:raise RuntimeError('CONTROL FAIL: slower than seed')
    a.out.mkdir(parents=True,exist_ok=True)
    def publish(st,label):
        nonlocal best
        for s in sorted(st.values(),key=lambda s:s[2][-1][2]+s[2][-1][3]):
            r=s[2];finish=r[-1][2]+r[-1][3]
            if finish>=best-1e-9:break
            cand={'path':[s[1]]+[q[1] for q in r],'dep':[q[2] for q in r],'tof':[q[3] for q in r]}
            rr,dv=audit(u,cand);print('AUDIT',label,json.dumps(rr),flush=True)
            if rr['strict_valid'] and rr['fitness'][0]<best-1e-9:
                best=rr['fitness'][0];dest=a.out/f'easy_block_dp_{best:.12f}_{uuid4().hex[:8]}.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps({'solution':cand,'path':cand['path'],'arrival_day':best,'transfers':[[q[0],q[1],q[2],q[3],v] for q,v in zip(r,dv)],'validation':rr},indent=2,allow_nan=False));tmp.replace(dest);print('NEW STRICT RECORD',best,dest,flush=True)
    publish(st,'control')
    try:
        st=block(L,None,path[:6],B,deadline);st=extend(L,st,path[6],B);report('PREFIX AT 41',st)
        for b in path[7:19]:st=extend(L,st,b,B)
        report('MIDDLE ENTRY AT 37',st)
        st=block(L,st,path[19:30],B,deadline);st=extend(L,st,path[30],B);report('MIDDLE EXIT AT 19',st)
        for b in path[31:46]:st=extend(L,st,b,B)
        report('SUFFIX ENTRY AT 14',st)
        st=block(L,st,path[46:],B,deadline);report('COMPLETE',st);publish(st,'three blocks')
        print('DONE SAMPLED BLOCK SEARCH',best,'calls',L.calls,flush=True)
    except TimeoutError as exc:print('TIME LIMIT',str(exc),'best',best,flush=True)

if __name__=='__main__':main()
