import math,time,json,sys,argparse
from pathlib import Path
from decimal import Decimal
import numpy as np
from medium_deadline_dp import _orbital_states,scan,check,bits,MU

class Oracle:
 def __init__(self,x,s,v,step):
  self.step=step;self.n=math.ceil(154/step)+1;self.st=_orbital_states(np,x[:,None,:],np.arange(self.n)[None,:]*step);self.cache={};self.calls=0;self.scans=0
  self.anchor={(i,j):(d,d+f,float(c)) for i,j,d,f,c in zip(s['path'],s['path'][1:],s['dep'],s['tof'],v)}
 def get(self,i,j,t,cap,due):
  self.calls+=1;h=self.step;n=self.n;lo=max(0,math.ceil(t/h-1e-10));hi=min(n-1,math.floor(due/h+1e-10));key=(i,j,cap)
  best=None;ref=self.anchor.get((i,j));
  if ref and ref[0]>=t-1e-12 and ref[1]<=due+1e-12 and ref[2]<=cap+.019999999:best=ref[:2];hi=min(hi,math.ceil(ref[1]/h)-1)
  if hi<=lo:return best
  # Exact grid earliest scan with memoized covered release interval and explicit horizon.
  entries=self.cache.setdefault(key,[]);k=hi;known=None
  for L,R,d,a,H in entries:
   if L<=lo<=R and (a>=0 or H>=hi):
    if a>=0 and a<=hi:return (d*h,a*h)
    return best
   if L>lo and L<=k and a>=0 and a<=hi:known=(L,d,a);k=L-1;hi=min(hi,a-1)
  self.scans+=1;d,a=scan(self.st,i,j,lo,hi,k,cap,h,round(8/h)) if hi>lo else (-1,-1)
  if a<0 and known:d,a=known[1:]
  if a>=0:entries.append((lo,d,d,a,hi));return (d*h,a*h)
  entries.append((lo,lo,-1,-1,hi));return best

def solve(x,s,v,step,seconds,lo0,hi0,sizes,output):
 p=s['path'];D=s['dep'];F=s['tof'];ar=np.r_[0,np.array(D)+F];a,e,i,r=x[:,:4].T;h=np.sqrt(MU*a*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));floor=np.linalg.norm(h[:,None]-h[None,:],axis=-1)/np.maximum.outer(a*(1+e),a*(1+e));oracle=Oracle(x,s,v,step);st=time.monotonic();best=None;tested=0
 windows=[]
 for n in sizes:
  for l in range(lo0,hi0-n+2):
   r=l+n-1
   # prioritize expensive interiors and gaps, normalize by size
   score=(ar[r]-ar[l])/(n-1)
   windows.append((-score,l,r))
 windows.sort()
 for _,l,r in windows:
  if time.monotonic()-st>seconds:break
  nodes=p[l:r+1];n=len(nodes);full=(1<<n)-1;end=n-1;budget=int(np.sum(v[l:r]>100));due=ar[r];release=ar[l];adj=np.array([[floor[i,j] for j in nodes] for i in nodes]);front={(1,0,0):(release,())};complete=True
  for depth in range(1,n):
   nxt={}
   for (mask,u,ex),(clock,rows) in front.items():
    if time.monotonic()-st>seconds:complete=False;break
    for z in bits(full^mask):
     if (z==end)!=(depth==n-1):continue
     nm=mask|1<<z;remain=list(bits(full^nm));
     # connectivity/degrees on optimistic allowed graph, respecting remaining exception count only if zero.
     for extra in (0,1):
      ne=ex+extra;cap=599.98 if extra else 99.98
      if ne>budget or adj[u,z]>cap:continue
      if ne==budget and remain:
       rr=[z]+remain
       if any(sum(adj[k,t]<=100 for t in rr if t!=k)<(1 if k in (z,end) else 2) for k in rr):continue
      ev=oracle.get(nodes[u],nodes[z],clock,cap,due)
      if ev is None:continue
      d,aa=ev;key=(nm,z,ne)
      if aa<nxt.get(key,(math.inf,()))[0]-1e-12:nxt[key]=(aa,rows+((nodes[u],nodes[z],d,aa),))
   front=nxt
   if not complete or not front:break
  tested+=1
  if complete and front:
   aa,rows=min(front.values(),key=lambda z:z[0]);gain=due-aa
   if gain>1e-7:
    print('GAIN',l,r,'days',gain,'order',[rows[0][0]]+[t[1] for t in rows],flush=True)
    if best is None or gain>best[0]:
     new={'path':p[:l]+[rows[0][0]]+[t[1] for t in rows]+p[r+1:],'dep':D[:l]+[t[2] for t in rows]+D[r:],'tof':F[:l]+[t[3]-t[2] for t in rows]+F[r:]};q=check(x,new);w=np.array(new['dep'])-np.r_[0,(np.array(new['dep'])+new['tof'])[:-1]]
     if min(w)>=-1e-10 and np.isfinite(q).all() and max(q)<=600 and sum(q>100)<=5:
      best=(gain,l,r);Path(output).write_text(json.dumps({'solution':new,'local_gain':gain,'window':[l,r],'official_validated':False}));print('SAVED',best,flush=True)
  if tested%10==0:print('PROGRESS',tested,'window',l,r,'calls',oracle.calls,'scans',oracle.scans,'elapsed',round(time.monotonic()-st,2),flush=True)
 print('DONE',tested,'best',best,'elapsed',time.monotonic()-st,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('instance');ap.add_argument('seed');ap.add_argument('output');ap.add_argument('--step',type=float,default=1/64);ap.add_argument('--seconds',type=float,default=30);ap.add_argument('--lo',type=int,default=20);ap.add_argument('--hi',type=int,default=160);ap.add_argument('--sizes',type=int,nargs='+',default=[5,7,9]);a=ap.parse_args();x=np.loadtxt(a.instance,comments=('c','p'));s=json.load(open(a.seed))['solution'];v=check(x,s);solve(x,s,v,a.step,a.seconds,a.lo,a.hi,a.sizes,a.output)
