import math,time,json,argparse
from pathlib import Path
import numpy as np
from medium_deadline_dp import check,MU
from window_lns import Oracle

def run(x,s,args):
 p=s['path'];D=s['dep'];F=s['tof'];ar=np.r_[0,np.array(D)+F];v=check(x,s);N=len(p);a,e,i,r=x[:,:4].T;h=np.sqrt(MU*a*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));g=np.linalg.norm(h[:,None]-h[None,:],axis=-1)/np.maximum.outer(a*(1+e),a*(1+e));oldedges=set(zip(p,p[1:]));cost=dict(zip(zip(p,p[1:]),F));oldex=set(q for q,z in zip(zip(p,p[1:]),v) if z>100);moves=[];seen=set();t0=time.monotonic()
 def add(q,typ):
  key=tuple(q)
  if key in seen or q==p:return
  seen.add(key);edges=set(zip(q,q[1:]));new=edges-oldedges;rem=oldedges-edges
  if not new or any(g[i,j]>600 for i,j in new):return
  if sum(g[i,j]>100 for i,j in edges)>5:return
  idx=[k for k in range(N) if p[k]!=q[k]];l=max(0,min(idx)-1);r=min(N-1,max(idx)+1)
  if l<args.lo or r>args.hi:return
  # Prioritize elimination of long flights, with cheap angular momentum tie-breaker.
  rank=sum(cost[z] for z in rem)-sum(.5+.009*g[i,j] for i,j in new)-.02*(r-l)
  moves.append((-rank,l,r,q,typ))
 for i in range(1,N-1):
  for j in range(i+1,N-1):
   if j-i<3:continue
   if args.kind in ('all','reverse'):add(p[:i]+p[i:j+1][::-1]+p[j+1:],'reverse')
   if args.kind in ('all','move'):
    if abs(x[p[i],0]-x[p[j],0])<2e6:
     q=p.copy();q[i],q[j]=q[j],q[i];add(q,'swap')
     q=p.copy();z=q.pop(i);q.insert(j,z);add(q,'move-right')
     q=p.copy();z=q.pop(j);q.insert(i,z);add(q,'move-left')
 print('STRUCTURAL_EDITS',len(moves),'enumeration_seconds',time.monotonic()-t0,flush=True);moves.sort(key=lambda z:z[:3]);oracle=Oracle(x,s,v,args.step);st=time.monotonic();completed=0;best=None
 for rank,l,r,q,typ in moves:
  if time.monotonic()-st>args.seconds:break
  budget=int(sum(v[l:r]>100));states={0:(ar[l],())};due=D[r] if r<len(D) else ar[r]
  for k in range(l,r):
   nxt={};i,j=q[k:k+2];minfuture=sum(g[u,w]>100 for u,w in zip(q[k+1:r],q[k+2:r+1]));
   for ex,(clock,rows) in states.items():
    if time.monotonic()-st>args.seconds:break
    for extra in (0,1):
     cap=599.98 if extra else 99.98;ne=ex+extra
     if ne+minfuture>budget or g[i,j]>cap:continue
     ev=oracle.get(i,j,clock,cap,min(due,clock+8))
     if ev is None:continue
     d,aa=ev
     if aa<nxt.get(ne,(math.inf,()))[0]-1e-12:nxt[ne]=(aa,rows+((i,j,d,aa),))
   states=nxt
   if not states:break
  completed+=1
  if states and k==r-1:
   aa,rows=min(states.values(),key=lambda z:z[0]);gain=ar[r]-aa;print('JOIN',typ,l,r,'gain',gain,'rank',rank,flush=True)
   if gain>1e-8:
    new={'path':q,'dep':D[:l]+[z[2] for z in rows]+D[r:],'tof':F[:l]+[z[3]-z[2] for z in rows]+F[r:]};dv=check(x,new);wait=np.array(new['dep'])-np.r_[0,(np.array(new['dep'])+new['tof'])[:-1]]
    if np.isfinite(dv).all() and max(dv)<=600 and sum(dv>100)<=5 and min(wait)>=-1e-12:
     best=max(best or (0,0,0,""),(gain,l,r,typ));Path(args.output+f".{l}-{r}-{completed}.json").write_text(json.dumps({'solution':new,'local_gain':gain,'official_validated':False}));print('SAVED',best,flush=True)
  if completed%20==0:print('PROGRESS',completed,'calls',oracle.calls,'elapsed',time.monotonic()-st,flush=True)
 print('DONE',completed,'best',best,'seconds',time.monotonic()-st,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('instance');ap.add_argument('seed');ap.add_argument('output');ap.add_argument('--lo',type=int,default=0);ap.add_argument('--hi',type=int,default=180);ap.add_argument('--step',type=float,default=1/32);ap.add_argument('--seconds',type=float,default=15);ap.add_argument('--kind',default='all');a=ap.parse_args();run(np.loadtxt(a.instance,comments=('c','p')),json.load(open(a.seed))['solution'],a)
