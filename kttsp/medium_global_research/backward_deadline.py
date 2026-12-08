"""Latest compatible release for a fixed target set and exit deadline.
Exact for retained event profiles if width=0 and all labels complete.
Width>0 is a heuristic; no continuous impossibility claim is made.
"""
import argparse,json,math,time,bisect,heapq
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import numpy as np
from medium_deadline_dp import check

def bits(m):
 while m:
  b=m&-m;m-=b;yield b.bit_length()-1

def main(a):
 x=np.loadtxt(a.instance,comments=('c','p'));s=json.load(open(a.seed))['solution'];p=s['path'];A=np.r_[0,np.array(s['dep'])+s['tof']];nodes=p[a.lo:a.hi+1];ix={j:k for k,j in enumerate(nodes)};n=len(nodes);full=(1<<n)-1;end=n-1;rows=defaultdict(list)
 def add(i,j,ev):
  if i in ix and j in ix:rows[ix[i],ix[j]].extend(ev)
 for f in a.atlas:
  for z in json.load(open(f)):add(z['i'],z['j'],z['events'])
 for f in a.jsonl:
  for line in open(f):
   z=json.loads(line);add(z['i'],z['j'],z['events'])
 for f in [a.seed]+a.anchor:
  q=json.load(open(f))['solution'];v=check(x,q)
  for i,j,d,t,c in zip(q['path'],q['path'][1:],q['dep'],q['tof'],v):add(i,j,[(d,d+t,float(c))])
 prof={};incoming=[[0]*n for _ in range(2)];und=[0]*n
 for (u,v),rr in rows.items():
  for b,lo,hi in [(0,0,100),(1,100,600)]:
   keep=[];last=-math.inf
   for d,ar,c in sorted(rr,key=lambda r:(r[1],-r[0])):
    if lo<=c<=hi and (not b or c>100) and d>=0 and ar-d>=.00999999999 and d>last:keep.append((d,ar,c));last=d
   if keep:prof[u,v,b]=([r[1] for r in keep],keep);incoming[b][v]|=1<<u
   if keep and not b:und[u]|=1<<v;und[v]|=1<<u
 print('PROFILES',len(prof),'rows',sum(len(z) for z in rows.values()),flush=True)
 @lru_cache(maxsize=800000)
 def viable(mask,u,left):
  rem=(full^mask)|1<<u
  if mask==full:return u==0
  if not rem&1:return False
  defects=sum(max(0,(1 if z in (u,0) else 2)-(und[z]&rem).bit_count()) for z in bits(rem))
  if defects>2*left:return False
  todo=rem;comps=0
  while todo:
   b=todo&-todo;seen=b;wave=b
   while wave:
    z=0
    for k in bits(wave):z|=und[k]
    wave=z&rem&~seen;seen|=wave
   todo&=~seen;comps+=1
   if comps>left+1:return False
  return True
 result=[]
 for shift in a.shifts:
  deadline=float(A[a.hi]-shift);t0=time.monotonic();front={(1<<end,end,0):(deadline,())};total=1;complete=True;pruned=False
  for depth in range(1,n):
   nxt={}
   for (mask,u,e),(latest,rs) in front.items():
    for b in range(2):
     if e+b>a.budget:continue
     for z in bits((full^mask)&incoming[b][u]):
      if z==0 and depth<n-1:continue
      nm=mask|1<<z;ne=e+b
      if not viable(nm,z,a.budget-ne):continue
      times,events=prof[z,u,b];k=bisect.bisect_right(times,latest)-1
      if k<0:continue
      d,ar,c=events[k];key=nm,z,ne
      if d>nxt.get(key,(-math.inf,()))[0]:nxt[key]=(d,((nodes[z],nodes[u],d,ar,c),)+rs)
   total+=len(nxt)
   if not nxt:front={};break
   if a.width and len(nxt)>a.width:pruned=True;nxt=dict(heapq.nlargest(a.width,nxt.items(),key=lambda kv:kv[1][0]-.8*(((full^kv[0][0])>>kv[0][1]).bit_count())))
   front=nxt
   if time.monotonic()-t0>a.seconds:complete=False;break
  fs=[(z,k) for k,z in front.items() if k[0]==full and k[1]==0];best=max(fs,key=lambda kv:kv[0][0]) if fs else None
  entry=None if best is None else best[0][0];rec={'shift_days':shift,'exit_deadline':deadline,'latest_entry':entry,'entry_advance_required':None if entry is None else float(A[a.lo]-entry),'labels':total,'completed':complete,'beam_pruned':pruned,'rows':None if best is None else best[0][1],'exceptions':None if best is None else best[1][2]};result.append(rec);print('DEADLINE',shift,'latest',entry,'required advance',rec['entry_advance_required'],'labels',total,'complete',complete,'beam_pruned',pruned,'seconds',round(time.monotonic()-t0,2),flush=True)
 Path(a.out).write_text(json.dumps(result,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--instance',default='medium.kttsp');p.add_argument('--seed',default='seed.json');p.add_argument('--atlas',action='append',default=[]);p.add_argument('--jsonl',action='append',default=[]);p.add_argument('--anchor',action='append',default=[]);p.add_argument('--lo',type=int,required=True);p.add_argument('--hi',type=int,required=True);p.add_argument('--budget',type=int,default=0);p.add_argument('--width',type=int,default=0);p.add_argument('--seconds',type=float,default=12);p.add_argument('--shifts',type=float,nargs='+',default=[0,3,5.348932865]);p.add_argument('--out',required=True);main(p.parse_args())
