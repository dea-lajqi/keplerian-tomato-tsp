"""Geometry-derived hierarchical construction, no incumbent order or epochs used.
Time-dependent earliest arrival beam with graph connectivity pruning in corridors.
Finite grid, bounded beam, fixed group sequence and exception stage: heuristic.
"""
import argparse,json,math,time,heapq
from functools import lru_cache
from decimal import Decimal
from pathlib import Path
import numpy as np
from numba import njit
from medium_deadline_dp import _orbital_states,_transfer,MU,DAY
from phase_lock import audit
@njit(cache=True)
def earliest(st,i,j,t,cap,h,look,maxflight):
 T=st.shape[1];mf=math.ceil(.010000001/h);calls=0
 for a in range(t+mf,min(T,t+look+1)):
  for d in range(max(t,a-maxflight),a-mf+1):
   calls+=1;v,_,_,_=_transfer(st[i,d],st[j,a],(a-d)*h*DAY,20,cap)
   if v<=cap:return d,a,v,calls
 return -1,-1,math.inf,calls

def main(a):
 x=np.loadtxt(a.instance,comments=('c','p'));u,e,i,r=x[:,:4].T;low=u<8e6;high=~low;hv=np.sqrt(MU*u*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));g=np.linalg.norm(hv[:,None]-hv[None,:],axis=-1)/np.maximum.outer(u*(1+e),u*(1+e));np.fill_diagonal(g,np.inf)
 groups=[np.flatnonzero(low&(i<.5)),np.flatnonzero(high&(i<.20)),np.flatnonzero(high&(i>=.20)&(i<1.42)),np.flatnonzero(high&(i>=1.42)&(i<1.785)),np.flatnonzero(low&(i>.5)&(i<2.5)),np.flatnonzero(high&(i>=1.785)&(i<2.985)),np.flatnonzero(high&(i>=2.985)),np.flatnonzero(low&(i>2.5))]
 # The central high group can be partitioned across its low-shell excursion.
 mid=groups[3];cut=a.midcut;order=sorted(mid,key=lambda j:i[j]);groups=groups[:3]+[np.array(order[:cut]),groups[4],np.array(order[cut:])]+groups[5:]
 # Tag both corridor groups so the same resource allocation works in reverse.
 tags=['L0','H0','C0','M0','L1','M1','C1','H2','L2'];pairs=[(t,list(map(int,z))) for t,z in zip(tags,groups) if len(z)]
 if a.reverse:pairs=pairs[::-1]
 print('GROUPS',[(t,len(z)) for t,z in pairs], 'exception',a.extra,flush=True)
 hs=a.high_step;ls=a.low_step;cs=a.cross_step;horizon=a.horizon;states={h:_orbital_states(np,x[:,None,:],np.arange(math.ceil(horizon/h)+1)[None,:]*h) for h in {hs,ls,cs}};calls=evals=0;t0=time.monotonic()
 @lru_cache(maxsize=400000)
 def cached(i,j,t,cap,h):
  nonlocal calls,evals;calls+=1;d,b,v,n=earliest(states[h],i,j,t,cap-.02,h,math.ceil((2.0 if low[i] and low[j] else a.look)/h),math.ceil((1.0 if low[i] and low[j] else 7.)/h));evals+=n
  return (d*h,b*h,float(v)) if d>=0 else None
 def query(i,j,t,cap):
  if g[i,j]>cap:return None
  h=ls if low[i] and low[j] else cs if low[i]!=low[j] else hs
  return cached(i,j,max(0,math.ceil((t+1e-10)/h)),cap,h)
 def bits(m):
  while m:
   b=m&-m;m-=b;yield b.bit_length()-1
 # rows are (i,j,departure,arrival,cost), path starts freely in first group.
 front=None
 for stage,(tag,nodes) in enumerate(pairs):
  n=len(nodes);full=(1<<n)-1;adj=[sum(1<<j for j in range(n) if g[u,nodes[j]]<=100) for u in nodes];is_corr=tag.startswith('C');allow=(tag==a.extra);nextnodes=pairs[stage+1][1] if stage+1<len(pairs) else [];nextcap=600 if nextnodes and low[nodes[0]]!=low[nextnodes[0]] else 100;endmask=sum(1<<k for k,u in enumerate(nodes) if not nextnodes or any(g[u,v]<=nextcap for v in nextnodes))
  @lru_cache(maxsize=100000)
  def connected(mask,u,extra):
   # Necessary reachability in residual induced normal graph plus up to one exceptional bridge.
   rem=full^mask
   if not rem:return bool(endmask>>u&1)
   if not (rem&endmask):return False
   avail=rem|1<<u;todo=avail;comps=0;forced=0
   while todo:
    b=todo&-todo;seen=b;wave=b
    while wave:
     z=0
     for k in bits(wave):z|=adj[k]
     wave=z&avail&~seen;seen|=wave
    todo&=~seen;comps+=1
    if comps>1+extra:return False
   if not extra:
    if not (adj[u]&rem):return False
    for k in bits(rem):
     deg=(adj[k]&avail).bit_count()
     if deg==0:return False
     if deg==1:
      if not (endmask>>k&1):return False
      forced+=1
    if forced>1:return False
   return True
  if front is None:cur={(1<<k,k,0):(0.,(u,),()) for k,u in enumerate(nodes)}
  else:
   cur={}
   for (_,u,ex),(clock,path,rs) in front.items():
    for j,v in enumerate(nodes):
     cap=600 if low[u]!=low[v] else 100;ev=query(u,v,clock,cap)
     if ev is None:continue
     d,b,c=ev;k=1<<j,j,ex
     if b<cur.get(k,(math.inf,))[0]:cur[k]=(b,path+(v,),rs+((u,v,d,b,c),))
  for depth in range(1,n):
   nxt={}
   for (mask,u,ex),(clock,path,rs) in cur.items():
    i0=nodes[u]
    for j in bits(full^mask):
     v=nodes[j];nm=mask|1<<j
     for extra in (0,1):
      if extra and (not allow or ex):continue
      ne=ex+extra
      if is_corr and not connected(nm,j,int(allow and not ne)):continue
      if nm==full and not(endmask>>j&1):continue
      ev=query(i0,v,clock,600 if extra else 100)
      if ev is None:continue
      d,b,c=ev
      if extra and c<=100:continue
      key=nm,j,ne
      if b<nxt.get(key,(math.inf,))[0]:nxt[key]=(b,path+(v,),rs+((i0,v,d,b,c),))
   if not nxt:print('BLOCKED',tag,depth,'calls',calls,'evals',evals,flush=True);return
   # Retain distinct masks and both exception strata to prevent premature allocation.
   width=a.width if is_corr else a.dense_width;ranked=heapq.nsmallest(width*3,nxt.items(),key=lambda kv:kv[1][0]+a.extra_price*kv[0][2]);cur={};seen=set()
   for k,z in ranked:
    key=k[0],k[2]
    if key not in seen:cur[k]=z;seen.add(key)
    if len(cur)>=max(1,width//2):break
   for k,z in ranked:
    if len(cur)>=width:break
    cur[k]=z
   if depth%5==0 or depth==n-1:print('DEPTH',tag,depth,'labels',len(nxt),'best',min(z[0] for z in cur.values()),'calls',calls,'evals',evals,'seconds',round(time.monotonic()-t0,2),flush=True)
   if time.monotonic()-t0>a.seconds:print('LIMIT',tag,depth,flush=True);return
  front={(mask,nodes[u],ex):z for (mask,u,ex),z in cur.items()};print('STAGE',tag,'best',min(z[0] for z in front.values()),'endpoints',len(front),flush=True)
 best,path,rs=min(front.values(),key=lambda z:z[0]);d=[r[2] for r in rs];f=[r[3]-r[2] for r in rs]
 for k in range(1,len(d)):
  exact=Decimal(str(d[k-1]))+Decimal(str(f[k-1]));b=d[k]+f[k]
  if d[k]<d[k-1]+f[k-1] or Decimal(str(d[k]))<exact:d[k]=max(d[k-1]+f[k-1],float(exact))+1e-10;f[k]=b-d[k]
 sol={'path':list(path),'dep':d,'tof':f};q=audit(x,sol);print('FINISH',q,'calls',calls,'evals',evals,'seconds',time.monotonic()-t0,flush=True);Path(a.out).write_text(json.dumps({'solution':sol,'official_validated':False,'independent_check':q},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--instance',default='medium.kttsp');p.add_argument('--reverse',action='store_true');p.add_argument('--extra',choices=['C0','C1'],default='C0');p.add_argument('--midcut',type=int,default=4);p.add_argument('--high-step',type=float,default=.0625);p.add_argument('--low-step',type=float,default=.015625);p.add_argument('--cross-step',type=float,default=.03125);p.add_argument('--width',type=int,default=40);p.add_argument('--dense-width',type=int,default=24);p.add_argument('--extra-price',type=float,default=1.0);p.add_argument('--look',type=float,default=9);p.add_argument('--horizon',type=float,default=230);p.add_argument('--seconds',type=float,default=45);p.add_argument('--out',default='sweep_candidate.json');main(p.parse_args())
