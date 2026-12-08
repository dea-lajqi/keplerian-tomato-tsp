"""Stagewise independent route construction using energy-coordinate phase atlas.
No incumbent route/time used. Group order, midcut, finite phase grid, bin thinning,
beam and flight/time windows are heuristic. All complete solutions are replayed.
"""
import argparse,json,math,time,heapq,bisect
from pathlib import Path
from functools import lru_cache
from decimal import Decimal
import numpy as np
from numba import set_num_threads
from energy_atlas import batch
from medium_deadline_dp import MU
from phase_lock import audit
from joint_terminal import mst

def bits(m):
 while m:
  b=m&-m;m-=b;yield b.bit_length()-1

def main(a):
 x=np.loadtxt(a.instance,comments=('c','p'));u,e,i,r=x[:,:4].T;low=u<8e6;high=~low;hv=np.sqrt(MU*u*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));g=np.linalg.norm(hv[:,None]-hv[None,:],axis=-1)/np.maximum.outer(u*(1+e),u*(1+e));np.fill_diagonal(g,np.inf)
 groups=[np.flatnonzero(low&(i<.5)),np.flatnonzero(high&(i<.20)),np.flatnonzero(high&(i>=.20)&(i<1.42)),np.flatnonzero(high&(i>=1.42)&(i<1.785)),np.flatnonzero(low&(i>.5)&(i<2.5)),np.flatnonzero(high&(i>=1.785)&(i<2.985)),np.flatnonzero(high&(i>=2.985)),np.flatnonzero(low&(i>2.5))];order=sorted(groups[3],key=lambda j:i[j]);groups=groups[:3]+[np.array(order[:a.midcut]),groups[4],np.array(order[a.midcut:])]+groups[5:];tags=['L0','H0','C0','M0','L1','M1','C1','H2','L2'];pairs=[(t,list(map(int,z))) for t,z in zip(tags,groups) if len(z)]
 if a.reverse:pairs=pairs[::-1]
 out=Path(a.out);out.mkdir(exist_ok=True);set_num_threads(a.threads);start=0;front=None;total_evals=0
 if a.resume:
  z=json.load(open(out/'checkpoint.json'));assert z['groups']==[[t,v] for t,v in pairs] and z['extra']==a.extra;start=z['stage']+1;front={(u,e):(t,tuple(p),tuple(tuple(r) for r in rs)) for u,e,t,p,rs in z['front']};total_evals=z['evals']
 print('GROUPS',[(t,len(z)) for t,z in pairs],'start',start,'extra',a.extra,flush=True)
 for stage in range(start,min(len(pairs),start+a.stages)):
  t0=time.monotonic();tag,nodes=pairs[stage];n=len(nodes);full=(1<<n)-1;is_corr=tag.startswith('C');allow=(tag==a.extra);nextnodes=pairs[stage+1][1] if stage+1<len(pairs) else [];nextcap=600 if nextnodes and low[nodes[0]]!=low[nextnodes[0]] else 100;endmask=sum(1<<k for k,u in enumerate(nodes) if not nextnodes or any(g[u,v]<=nextcap for v in nextnodes));adj=[sum(1<<j for j in range(n) if g[u,nodes[j]]<=100) for u in nodes]
  begin=0. if front is None else min(z[0] for z in front.values());latest=0. if front is None else max(z[0] for z in front.values());dur=(max(6,n*.32) if tag.startswith('L') else max(10,n*3.6) if is_corr else max(8,n*1.4));hi=min(a.horizon,latest+dur);lo=max(0,begin-1e-8);print('STAGE_START',stage,tag,'release',begin,latest,'atlas_window',lo,hi,flush=True)
  prof={};w=np.full((n,n),1e6);calls=np.zeros(4,np.int64);rows=0
  def generate(jobs,cap,phase,binw,limit,l,h):
   nonlocal rows,calls,total_evals
   if not jobs:return
   for k in range(0,len(jobs),a.batch):
    jj=jobs[k:k+a.batch];R,S=batch(x,np.array(jj,dtype=np.int64),phase,l,h,binw,cap,limit);calls+=S.sum(axis=0);total_evals+=int(S[:,3].sum())
    for (v,z),rr in zip(jj,R):
     ev=rr[np.isfinite(rr[:,2])];rows+=len(ev)
     if cap>100 and low[v]==low[z]:ev=ev[ev[:,2]>100]
     keep=[];end=math.inf
     for d,b,c in ev[::-1]:
      if b<end:keep.append((float(d),float(b),float(c)));end=b
     if keep:
      keep.reverse();prof[v,z,int(cap)]=([r[0] for r in keep],keep)
   print('ATLAS',tag,'cap',cap,'pairs',len(jobs),'rows',rows,'stats',calls.tolist(),'seconds',round(time.monotonic()-t0,2),flush=True)
  if front is not None:
   prev=sorted(set(u for u,e in front));cap=600. if low[prev[0]]!=low[nodes[0]] else 100.;jobs=[(v,z) for v in prev for z in nodes if g[v,z]<=cap];generate(jobs,cap,a.cross_phases if cap==600 else a.phases,a.low_bin if low[nodes[0]] else a.high_bin,4. if cap==600 else 8.,lo,min(hi,latest+12))
  jobs=[(v,z) for v in nodes for z in nodes if v!=z and g[v,z]<=100];generate(jobs,100.,a.low_phases if tag.startswith('L') else a.phases,a.low_bin if tag.startswith('L') else a.high_bin,1.5 if tag.startswith('L') else 8.,lo,hi)
  if allow:
   jobs=[(v,z) for v in nodes for z in nodes if v!=z and g[v,z]<=600];generate(jobs,600.,a.extra_phases,a.high_bin,5.,lo,hi)
  for j,v in enumerate(nodes):
   for k,z in enumerate(nodes):
    for cap in (100,600) if allow else (100,):
     if (v,z,cap) in prof:w[j,k]=min(w[j,k],min(b-d for d,b,c in prof[v,z,cap][1]))
  ww=np.minimum(w,w.T)
  @lru_cache(maxsize=200000)
  def bound(mask):return mst(mask,ww)
  def query(v,z,t,cap):
   ds,rs=prof.get((v,z,cap),([],[]));j=bisect.bisect_left(ds,t+1e-10);return rs[j] if j<len(rs) else None
  @lru_cache(maxsize=200000)
  def viable(mask,u,left):
   rem=full^mask
   if not rem:return bool(endmask>>u&1)
   if not(rem&endmask):return False
   avail=rem|1<<u;todo=avail;comps=0;defects=0
   for k in bits(avail):
    deg=(adj[k]&avail).bit_count();needed=1 if k==u else 2;defects+=max(0,needed-deg)
   # One endpoint may have degree one; each extra edge can repair two deficits.
   if defects>1+2*left:return False
   while todo:
    b=todo&-todo;seen=b;wave=b
    while wave:
     z=0
     for k in bits(wave):z|=adj[k]
     wave=z&avail&~seen;seen|=wave
    todo&=~seen;comps+=1
    if comps>1+left:return False
   return True
  if front is None:cur={(1<<k,k,0):(0.,(v,),()) for k,v in enumerate(nodes)}
  else:
   cur={}
   for (v,ex),(clock,path,rs) in front.items():
    for j,z in enumerate(nodes):
     cap=600 if low[v]!=low[z] else 100;ev=query(v,z,clock,cap)
     if ev is None:continue
     d,b,c=ev;key=1<<j,j,ex
     if b<cur.get(key,(math.inf,))[0]:cur[key]=(b,path+(z,),rs+((v,z,d,b,c),))
  if not cur:print('BLOCKED_ENTRY',tag,flush=True);return
  labels=0
  for depth in range(1,n):
   nxt={}
   for (mask,j,ex),(clock,path,rs) in cur.items():
    v=nodes[j]
    for k in bits(full^mask):
     z=nodes[k];nm=mask|1<<k
     for extra in (0,1) if allow and not ex else (0,):
      ne=ex+extra
      if is_corr and not viable(nm,k,int(allow and not ne)):continue
      if nm==full and not(endmask>>k&1):continue
      ev=query(v,z,clock,600 if extra else 100)
      if ev is None:continue
      d,b,c=ev;key=nm,k,ne
      if b<nxt.get(key,(math.inf,))[0]:nxt[key]=(b,path+(z,),rs+((v,z,d,b,c),))
   labels+=len(nxt)
   if not nxt:print('BLOCKED',tag,depth,'labels',labels,flush=True);return
   width=a.width if is_corr else a.dense_width
   def score(kv):
    (mask,u,ex),z=kv;return z[0]+a.mst_weight*bound((full^mask)|1<<u)+a.extra_price*ex
   if len(nxt)>width:
    ranked=heapq.nsmallest(width*2,nxt.items(),key=score);cur={};seen=set()
    for k,z in ranked:
     if (k[0],k[2]) not in seen:cur[k]=z;seen.add((k[0],k[2]))
     if len(cur)>=width//3:break
    # preserve both resource strata where present
    if allow:
     for resource in (0,1):
      for k,z in heapq.nsmallest(max(1,width//8),((k,z) for k,z in nxt.items() if k[2]==resource),key=score):cur[k]=z
    for k,z in ranked:
     if len(cur)>=width:break
     cur[k]=z
   else:cur=nxt
   if depth%5==0 or depth==n-1:print('DEPTH',tag,depth,'labels',len(nxt),'best',min(z[0] for z in cur.values()),'seconds',round(time.monotonic()-t0,2),flush=True)
  front={(nodes[j],e):z for (m,j,e),z in cur.items()};print('STAGE_DONE',tag,'best',min(z[0] for z in front.values()),'endpoints',len(front),'labels',labels,'seconds',round(time.monotonic()-t0,2),flush=True)
  tmp=out/'checkpoint.tmp';tmp.write_text(json.dumps({'stage':stage,'groups':pairs,'extra':a.extra,'evals':total_evals,'front':[[u,e,t,p,rs] for (u,e),(t,p,rs) in front.items()]}));tmp.replace(out/'checkpoint.json')
 if stage!=len(pairs)-1:return
 best,path,rs=min(front.values(),key=lambda z:z[0]);d=[r[2] for r in rs];f=[r[3]-r[2] for r in rs];sol={'path':list(path),'dep':d,'tof':f};q=audit(x,sol);print('COMPLETE',q,'replays',total_evals,flush=True);(out/'candidate.json').write_text(json.dumps({'solution':sol,'official_validated':False,'independent_check':q},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--instance',default='medium.kttsp');p.add_argument('--reverse',action='store_true');p.add_argument('--extra',choices=['C0','C1'],default='C0');p.add_argument('--midcut',type=int,default=4);p.add_argument('--phases',type=int,default=64);p.add_argument('--low-phases',type=int,default=64);p.add_argument('--extra-phases',type=int,default=48);p.add_argument('--cross-phases',type=int,default=64);p.add_argument('--low-bin',type=float,default=.003);p.add_argument('--high-bin',type=float,default=.02);p.add_argument('--width',type=int,default=900);p.add_argument('--dense-width',type=int,default=450);p.add_argument('--extra-price',type=float,default=1.5);p.add_argument('--mst-weight',type=float,default=1.);p.add_argument('--horizon',type=float,default=250);p.add_argument('--threads',type=int,default=4);p.add_argument('--batch',type=int,default=20);p.add_argument('--stages',type=int,default=2);p.add_argument('--resume',action='store_true');p.add_argument('--out',default='energy_sweep');main(p.parse_args())
