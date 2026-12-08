"""Finite-event global recombination with mask/endpoint/exception dominance.
Beam pruning and the rank corridor are heuristic. Never claims ESA validity.
"""
import argparse,json,math,bisect,time,heapq
from functools import lru_cache
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
import numpy as np
from medium_deadline_dp import check
from lattice import load

def profiles(rows):
 out=defaultdict(list)
 for (i,j),rr in rows.items():
  for b,lo,hi in ((0,0,100),(1,100,600)):
   keep=[];end=math.inf
   for d,a,c in sorted(set(map(tuple,rr)),reverse=True):
    if lo<c<=hi and d>=0 and a-d>=.00999999999 and a<end:
     keep.append((d,a,c));end=a
   if keep:
    keep.reverse();out[i].append((j,b,[z[0] for z in keep],keep,min(z[1]-z[0] for z in keep)))
 return out

def audit(x,s):
 q=check(x,s);d=s['dep'];f=s['tof'];dec=lambda x:Decimal(str(x));return {'visited':len(set(s['path'])),'exceptions':int(sum(q>100)),'max_dv':float(max(q)), 'ok':bool(sorted(s['path'])==list(range(len(x))) and np.isfinite(q).all() and max(q)<=600 and sum(q>100)<=5 and min(d)>=0 and min(f)>=.01 and all(d[k+1]>=d[k]+f[k] and dec(d[k+1])>=dec(d[k])+dec(f[k]) for k in range(len(d)-1)))}

def run(a):
 x,s,A,v,rows,clocks=load(a);p=s['path'];N=len(p);pos={j:k for k,j in enumerate(p)}
 for f in a.jsonl:
  for line in open(f):
   r=json.loads(line);rows[r['i'],r['j']].extend(r['events'])
 # Preserve exact incumbent TOFs for identical rows.
 tofs={(i,j,d,d+f):f for i,j,d,f in zip(p,p[1:],s['dep'],s['tof'])}
 prof=profiles(rows);print('PROFILES',sum(map(len,prof.values())),'eventrows',sum(map(len,rows.values())),flush=True)
 lo,hi=a.lo,a.hi if a.hi is not None else N-1;nodes=p[lo:hi+1];n=len(nodes);full=(1<<n)-1;ix={j:k for k,j in enumerate(nodes)}
 lowmask=sum(1<<k for k,j in enumerate(nodes) if x[j,0]<8e6);
 allowed={i:[(ix[j],b,ds,rr,lb) for j,b,ds,rr,lb in prof[i] if j in ix] for i in nodes};budget=int(sum(v[lo:hi]>100)) if a.budget is None else a.budget;upper=A[hi] if a.slack==0 else A[hi]+a.slack
 # Minimum measured outgoing/incoming duration is a bound only within finite profiles.
 mi=np.full(n,1e3);mo=np.full(n,1e3)
 for i in nodes:
  for j,b,ds,rr,lb in allowed[i]:mi[j]=min(mi[j],lb);mo[ix[i]]=min(mo[ix[i]],lb)
 mi[0]=0;mo[-1]=0
 if hi==N-1:mo[:]=0
 def bits(m):
  while m:
   z=m&-m;m-=z;yield z.bit_length()-1
 @lru_cache(maxsize=150000)
 def remaining(mask):
  rem=full^mask
  return sum(mi[j] for j in bits(rem)),sum(mo[j] for j in bits(rem))
 def rank(k,z):
  mask,u,e=k;t=z[0];l1,l2=remaining(mask)
  return t+a.lb*max(l1,l2+mo[u])+a.exprice*e
 st=time.monotonic();front={(1,0,0):(float(A[lo]),())};total=1
 for depth in range(1,n):
  nxt={};lower=max(0,depth-a.band);upperidx=min(n-1,depth+a.band);must=(1<<lower)-1
  for (mask,u,e),(t,rs) in front.items():
   for j,b,ds,rr,lb in allowed[nodes[u]]:
    if mask>>j&1 or e+b>budget or j>upperidx or (hi<N-1 and j==n-1 and depth<n-1):continue
    nm=mask|1<<j
    if nm&must!=must:continue
    if a.middle and not (lowmask>>j&1) and (nm&lowmask) not in (0,lowmask):continue
    k=bisect.bisect_left(ds,t)
    if k>=len(rr):continue
    d,ar,c=rr[k]
    if ar>upper:continue
    key=nm,j,e+b
    if ar<nxt.get(key,(math.inf,()))[0]:nxt[key]=(ar,rs+((nodes[u],nodes[j],d,ar,c),))
  # Force actual baseline witness to remain in search for a positive control.
  bm=(1<<(depth+1))-1;be=int(sum(v[lo:lo+depth]>100));bk=(bm,depth,be);br=tuple((p[k],p[k+1],s['dep'][k],s['dep'][k]+s['tof'][k],float(v[k])) for k in range(lo,lo+depth))
  if A[lo+depth]<=nxt.get(bk,(math.inf,()))[0]:nxt[bk]=(float(A[lo+depth]),br)
  total+=len(nxt)
  if not nxt:print('BLOCKED',depth,flush=True);return
  # Resource dominance across exception budgets.
  for k in list(nxt):
   if any(nxt.get((k[0],k[1],b),(math.inf,()))[0]<=nxt[k][0] for b in range(k[2])) and k!=bk:del nxt[k]
  if len(nxt)>a.width:
   ranked=heapq.nsmallest(a.width*2,nxt.items(),key=lambda kv:rank(*kv));chosen={};seen=set()
   if a.middle or a.resource_strata:
    strata=defaultdict(list)
    for k,z in nxt.items():strata[(((k[0]&lowmask).bit_count() if a.middle else 0),k[2])].append((k,z))
    for group in strata.values():
     for k,z in heapq.nsmallest(max(1,a.width//(3*len(strata))),group,key=lambda kv:rank(*kv)):chosen[k]=z
   for k,z in ranked:
    g=k[0],k[2]
    if g not in seen:chosen[k]=z;seen.add(g)
    if len(chosen)>=a.width//2:break
   for k,z in ranked:
    if len(chosen)>=a.width:break
    chosen[k]=z
   chosen[bk]=nxt[bk];front=chosen
  else:front=nxt
  if depth%5==0 or depth==n-1:print('DEPTH',depth,'labels',len(nxt),'beam',len(front),'best',min(z[0] for z in front.values()),'matched',min((nxt.get((bm,depth,b),(math.inf,()))[0] for b in range(be+1)),default=math.inf),'seed',A[lo+depth],'elapsed',round(time.monotonic()-st,2),flush=True)
  if time.monotonic()-st>a.seconds:print('LIMIT',depth,flush=True);return
 finals=[(z,k) for k,z in front.items() if k[0]==full and (hi==N-1 or k[1]==n-1)];(t,rs),k=min(finals);print('FINISH',t,'gain',A[hi]-t,'labels',total,flush=True)
 d=s['dep'][:lo]+[r[2] for r in rs]+s['dep'][hi:];f=s['tof'][:lo]+[tofs.get(tuple(r[:4]),r[3]-r[2]) for r in rs]+s['tof'][hi:];path=p[:lo+1]+[r[1] for r in rs]+p[hi+1:]
 # Strict chronological decimal repair, minimal and always rechecked.
 for k in range(1,len(d)):
  ar=Decimal(str(d[k-1]))+Decimal(str(f[k-1]));a0=d[k]+f[k]
  if Decimal(str(d[k]))<ar or d[k]<d[k-1]+f[k-1]:d[k]=max(float(ar),d[k-1]+f[k-1])+1e-10;f[k]=a0-d[k]
 new={'path':path,'dep':d,'tof':f};q=audit(x,new);print('AUDIT',q,'finish',d[-1]+f[-1],flush=True)
 Path(a.output).write_text(json.dumps({'solution':new,'numerical_audit':q,'official_validated':False,'local_gain':float(A[hi]-t),'labels':total},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('seed');p.add_argument('output');p.add_argument('--atlas',action='append',default=[]);p.add_argument('--anchor',action='append',default=[]);p.add_argument('--jsonl',action='append',default=[]);p.add_argument('--lo',type=int,default=0);p.add_argument('--hi',type=int);p.add_argument('--width',type=int,default=3000);p.add_argument('--band',type=int,default=32);p.add_argument('--seconds',type=float,default=50);p.add_argument('--lb',type=float,default=.8);p.add_argument('--exprice',type=float,default=.1);p.add_argument('--slack',type=float,default=0);p.add_argument('--middle',action='store_true');p.add_argument('--resource-strata',action='store_true');p.add_argument('--budget',type=int);run(p.parse_args())
