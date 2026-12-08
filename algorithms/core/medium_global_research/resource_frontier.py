"""Exact finite-atlas endpoint/resource frontier with safe graph pruning.
Scope: fixed vertex set and endpoints, finite events and supplied release. No beam.
"""
import argparse,json,math,time,bisect,heapq
from functools import lru_cache
from pathlib import Path
import numpy as np
from lattice import load
from recombine import profiles

def bits(m):
 while m:
  z=m&-m;m-=z;yield z.bit_length()-1

def run(a):
 x,s,A,v,rows,clocks=load(a);p=s['path'];nodes=p[a.lo:a.hi+1];n=len(nodes);ix={j:k for k,j in enumerate(nodes)};full=(1<<n)-1;end=n-1
 for f in a.jsonl:
  for line in open(f):
   r=json.loads(line)
   if r['i'] in ix and r['j'] in ix:rows[r['i'],r['j']].extend(r['events'])
 rows={k:z for k,z in rows.items() if k[0] in ix and k[1] in ix};pp=profiles(rows);prof={};normal=[0]*n;extra=[0]*n;und=[0]*n
 for i in nodes:
  u=ix[i]
  for j,b,ds,rr,lb in pp[i]:
   z=ix[j];prof[u,z,b]=ds,rr
   if b:extra[u]|=1<<z
   else:normal[u]|=1<<z;und[u]|=1<<z;und[z]|=1<<u
 @lru_cache(maxsize=600000)
 def viable(mask,u,left):
  rem=(full^mask)|(1<<u)
  if mask==full:return u==end
  if not rem>>end&1:return False
  defects=sum(max(0,(1 if z in (u,end) else 2)-(und[z]&rem).bit_count()) for z in bits(rem))
  if defects>2*left:return False
  todo=rem;count=0
  while todo:
   q=todo&-todo;reach=q
   while q:
    g=0
    for z in bits(q):g|=und[z]
    q=g&rem&~reach;reach|=q
   todo&=~reach;count+=1
   if count>left+1:return False
  return True
 st=time.monotonic();release=float(A[a.lo]-a.advance);front={(1,0,0):(release,None)};parents={};total=1;due=A[a.hi]+a.slack
 for depth in range(1,n):
  nxt={}
  for (mask,u,e),(clock,_) in front.items():
   if time.monotonic()-st>a.seconds or len(nxt)>a.limit:print('LIMIT',depth,'labels',total,flush=True);return
   rem=full^mask
   for b in range(2):
    ne=e+b
    if ne>a.budget:continue
    for z in bits(rem&(extra[u] if b else normal[u])):
     if z==end and depth<n-1:continue
     nm=mask|1<<z
     if not viable(nm,z,a.budget-ne):continue
     ds,rr=prof[u,z,b];k=bisect.bisect_left(ds,clock)
     if k>=len(rr):continue
     d,ar,c=rr[k]
     if ar>due:continue
     key=(nm,z,ne)
     if ar<nxt.get(key,(math.inf,None))[0]:nxt[key]=(ar,((mask,u,e),(nodes[u],nodes[z],d,ar,c)))
  for k in list(nxt):
   if k[2] and nxt.get((k[0],k[1],0),(math.inf,None))[0]<=nxt[k][0]:del nxt[k]
  if not nxt:print('BLOCKED',depth,'labels',total,flush=True);return
  total+=len(nxt)
  if a.width and len(nxt)>a.width:
   nxt=dict(heapq.nsmallest(a.width,nxt.items(),key=lambda kv:kv[1][0]+.8*((((1<<kv[0][1])-1)&(full^kv[0][0])).bit_count())))
  parents.update({k:z[1] for k,z in nxt.items()});front=nxt
  if depth%4==0 or depth==n-1:print('DEPTH',depth,'states',len(nxt),'total',total,'clock',min(z[0] for z in nxt.values()),'elapsed',round(time.monotonic()-st,2),flush=True)
 out=[]
 for k,z in front.items():
  route=[];e=k[2];t=z[0]
  while k in parents:k,r=parents[k];route.append(r)
  route.reverse();out.append({'exceptions':e,'arrival':t,'gain':float(A[a.hi]-t),'rows':route})
 print('COMPLETE',[(r['exceptions'],r['arrival'],r['gain']) for r in out],'labels',total,flush=True);Path(a.output).write_text(json.dumps({'release':release,'labels':total,'frontier':out},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('seed');p.add_argument('output');p.add_argument('--atlas',action='append',default=[]);p.add_argument('--anchor',action='append',default=[]);p.add_argument('--jsonl',action='append',default=[]);p.add_argument('--lo',type=int,required=True);p.add_argument('--hi',type=int,required=True);p.add_argument('--budget',type=int,default=1);p.add_argument('--advance',type=float,default=0);p.add_argument('--slack',type=float,default=9);p.add_argument('--seconds',type=float,default=20);p.add_argument('--limit',type=int,default=350000);p.add_argument('--width',type=int,default=0);run(p.parse_args())
