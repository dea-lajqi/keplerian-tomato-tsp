"""Independent endpoint-revolution atlas. Numerical checks, not ESA validation."""
import argparse,json,math,time
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from numba import njit
from scipy.optimize import minimize
from medium_deadline_dp import _transfer,check,MU,DAY
from adaptive_minima import state,dv
@njit(cache=True)
def aliases(x,y,seeds,lo,hi,maxflight,cap):
 P=2*math.pi*math.sqrt(x[0]**3/MU)/DAY;Q=2*math.pi*math.sqrt(y[0]**3/MU)/DAY;rows=[];n=0
 for k in range(len(seeds)):
  d0,a0=seeds[k,0],seeds[k,1];u=state(x,d0);v=state(y,a0)
  for kd in range(math.ceil((lo-d0)/P-1e-10),math.floor((hi-d0)/P+1e-10)+1):
   d=d0+kd*P
   for ka in range(math.ceil((d+.010000001-a0)/Q),math.floor((d+maxflight-a0)/Q)+1):
    a=a0+ka*Q;n+=1;c,_,_,_=_transfer(u,v,(a-d)*DAY,20,cap+30)
    if c<=cap+22:rows.append((d,a,c))
 return rows,n

def refine(x,y,d,a,cap):
 def cons(z):return (cap-.006-dv(x,y,z[0],z[1]))/100
 def sep(z):return z[1]-z[0]-.01000001
 b=[(max(0,d-.08),d+.08),(max(.01,a-.08),a+.08)]
 r=minimize(lambda z:z[1]-.08*z[0],np.clip([d,a],[t[0] for t in b],[t[1] for t in b]),jac=lambda z:np.array([-.08,1.]),bounds=b,constraints=[{'type':'ineq','fun':cons},{'type':'ineq','fun':sep}],method='SLSQP',options={'maxiter':24,'ftol':1e-9})
 d,a=map(float,r.x);c=dv(x,y,d,a)
 return (d,a,c) if a-d>=.01 and c<=cap and d>=0 else None

def job(z):
 i,j,x,y,old,lo,hi,cap,step,maxflight,nref=z
 P=2*math.pi*math.sqrt(x[0]**3/MU)/DAY;Q=2*math.pi*math.sqrt(y[0]**3/MU)/DAY;seeds={}
 for d,a,c in old:
  if c>cap+22 or a-d<.01:continue
  k=(round((d%P)/step),round((a%Q)/step))
  if c<seeds.get(k,(0,0,math.inf))[2]:seeds[k]=(d,a,c)
 if not seeds:return i,j,[],0,0,0
 arr,n=aliases(x,y,np.array(list(seeds.values())),lo,hi,maxflight,cap);cells={}
 for d,a,c in arr:
  k=round(d/.06),round(a/.06)
  if c<cells.get(k,(0,0,math.inf))[2]:cells[k]=(d,a,c)
 cand=list(cells.values());valid=[r for r in cand if r[2]<=cap-.005];near=sorted(cand,key=lambda r:(r[1]+.012*max(0,r[2]-cap),r[2]));selected=[];seen=set()
 for d,a,c in near:
  k=(round(d/.24),round(a/.24))
  if k in seen:continue
  seen.add(k);selected.append((d,a,c))
  if len(selected)>=nref:break
 for d,a,c in selected:
  r=refine(x,y,d,a,cap)
  if r:valid.append(r)
 verified=[]
 for d,a,c in valid:
  c=dv(x,y,d,a)
  if c<=cap and a-d>=.01:verified.append((d,a,c))
 return i,j,verified,n,len(seeds),len(selected)

def load(args):
 x=np.loadtxt(args.instance,comments=('c','p'));s=json.load(open(args.seed))['solution'];p=s['path'];A=np.r_[0,np.array(s['dep'])+s['tof']];rows=defaultdict(list);clocks=dict(zip(p,A));v=check(x,s)
 for f in args.atlas:
  for r in json.load(open(f)):rows[r['i'],r['j']].extend(r['events'])
 for f in [args.seed]+args.anchor:
  q=json.load(open(f))['solution'];vv=check(x,q)
  for i,j,d,dt,c in zip(q['path'],q['path'][1:],q['dep'],q['tof'],vv):
   if np.isfinite(c) and c<=600:rows[i,j].append((d,d+dt,float(c)))
 return x,s,A,v,rows,clocks

def run(a):
 x,s,A,v,rows,clocks=load(a);jobs=[]
 for (i,j),ev in sorted(rows.items()):
  if not ev:continue
  caps=[100.] if any(r[2]<=100 for r in ev) else []
  if any(r[2]>100 for r in ev):caps.append(600.)
  for cap in caps:jobs.append((i,j,x[i],x[j],ev,max(0.,clocks[i]-a.span),clocks[i]+a.later,cap,a.phase_step,a.maxflight,a.refine))
 t=time.monotonic();tot=nn=ss=rr=0;print('JOBS',len(jobs),flush=True)
 with open(a.output,'x') as f,Pool(a.workers) as pool:
  for k,(i,j,ev,n,ns,nr) in enumerate(pool.imap_unordered(job,jobs)):
   f.write(json.dumps({'i':i,'j':j,'events':ev,'tested':n,'phase_seeds':ns,'refined':nr})+'\n');f.flush();tot+=len(ev);nn+=n;ss+=ns;rr+=nr
   if k%20==19 or k+1==len(jobs):print('ATLAS',k+1,'events',tot,'tests',nn,'seeds',ss,'refinements',rr,'elapsed',round(time.monotonic()-t,1),flush=True)
 print('COMPLETE',tot,nn,ss,rr,time.monotonic()-t,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('instance');p.add_argument('seed');p.add_argument('output');p.add_argument('--atlas',action='append',default=[]);p.add_argument('--anchor',action='append',default=[]);p.add_argument('--span',type=float,default=10);p.add_argument('--later',type=float,default=2);p.add_argument('--phase-step',type=float,default=.05);p.add_argument('--maxflight',type=float,default=8);p.add_argument('--refine',type=int,default=12);p.add_argument('--workers',type=int,default=4);run(p.parse_args())
