import sys,math,time,json,argparse
from pathlib import Path
from decimal import Decimal
import numpy as np
from scipy.optimize import minimize
from numba import njit
from medium_deadline_dp import _orbital_states,_transfer,check,MU,DAY
@njit(cache=True)
def state(el,t):
 a,e,inc,node,peri,m0=el;mean=(m0+math.sqrt(MU/a**3)*t*DAY)%(2*math.pi);ecc=mean
 for _ in range(8):ecc-=(ecc-e*math.sin(ecc)-mean)/(1-e*math.cos(ecc))
 c,s=math.cos(ecc),math.sin(ecc);b=math.sqrt(1-e*e);speed=math.sqrt(MU/a)/(1-e*c)
 pp=(math.cos(node)*math.cos(peri)-math.sin(node)*math.sin(peri)*math.cos(inc),math.sin(node)*math.cos(peri)+math.cos(node)*math.sin(peri)*math.cos(inc),math.sin(peri)*math.sin(inc))
 qq=(-math.cos(node)*math.sin(peri)-math.sin(node)*math.cos(peri)*math.cos(inc),-math.sin(node)*math.sin(peri)+math.cos(node)*math.cos(peri)*math.cos(inc),math.cos(peri)*math.sin(inc))
 out=np.empty(6)
 for k in range(3):out[k]=a*((c-e)*pp[k]+b*s*qq[k]);out[k+3]=speed*(-s*pp[k]+b*c*qq[k])
 return out
@njit(cache=True)
def dv(x,y,d,a):
 if a-d<.009999:return 1e6
 q,_,_,_= _transfer(state(x,d),state(y,a),(a-d)*DAY,20,1e7)
 return q if math.isfinite(q) else 1e6
@njit(cache=True)
def nominate(x,y,lo,hi,step,cap):
 n=int((hi-lo)/step)+1;st1=np.empty((n,6));st2=np.empty((n,6));val=np.full((n,n),1e6)
 for k in range(n):st1[k]=state(x,lo+k*step);st2[k]=state(y,lo+k*step)
 for a in range(1,n):
  for d in range(max(0,a-int(8/step)),a-math.ceil(.01/step)+1):
   q,_,_,_= _transfer(st1[d],st2[a],(a-d)*step*DAY,20,cap)
   if math.isfinite(q):val[a,d]=q
 return val

def early(x,y,release,dep,end,cap,step,limit):
 lo=release+1e-10;best=(dep,end);v=nominate(x,y,lo,end,step,cap+100);n=v.shape[0];seeds=[]
 # retain local 2D minima and best nominations in each arrival strip
 for a in range(1,n):
  for d in np.flatnonzero(v[a,:]<=cap+60):
   if v[a,d]<=np.min(v[max(0,a-1):a+2,max(0,d-1):d+2])+1e-10:seeds.append((float(v[a,d]),lo+d*step,lo+a*step))
 seeds.sort(key=lambda z:(z[2]+max(0,z[0]-cap)*.004,z[0]));opts=seeds[:limit];opts.append((0,dep,end));count=0
 for _,d,a in opts:
  if a>best[1]+.1:continue
  # local trust box around seed; objective first restore delta-v, then earliest arrival
  bounds=[(max(lo,d-.075),min(best[1]-.01,d+.075)),(max(lo+.01000001,a-.075),min(best[1],a+.075))]
  if any(b[1]<b[0] for b in bounds):continue
  def c(z):return (cap-.008-dv(x,y,z[0],z[1]))/100
  def sep(z):return z[1]-z[0]-.01000001
  z=np.clip([d,a],[b[0] for b in bounds],[b[1] for b in bounds]);res=minimize(lambda z:z[1],z,jac=lambda z:np.array([0.,1.]),bounds=bounds,constraints=[{'type':'ineq','fun':c},{'type':'ineq','fun':sep}],method='SLSQP',options={'maxiter':35,'ftol':1e-10});z=res.x;count+=1
  if z[1]<best[1]-1e-10 and sep(z)>=-1e-10 and c(z)>=-1e-8:best=tuple(z)
 return best,len(seeds),count

def run(x,s,a):
 p=s['path'];D=list(s['dep']);F=list(s['tof']);v=check(x,s);clock=0;st=time.monotonic();maxgain=0;count=0
 for k in range(len(D)):
  oldend=D[k]+F[k];cap=600 if v[k]>100 else 100;dep=D[k];end=oldend
  if (a.lo<=k<=a.hi and (F[k]>=a.minflight or clock< (0 if k==0 else s['dep'][k-1]+s['tof'][k-1])-.005)) and time.monotonic()-st<a.seconds:
   (dep,end),n,m=early(x[p[k]],x[p[k+1]],clock,D[k],oldend,cap,a.step,a.limit);count+=m
   if oldend-end>1e-5:print('GAIN',k,p[k:k+2],oldend-end,'seeds',n,'opt',m,'clock',end,flush=True)
  if dep!=D[k] or end!=oldend:
   if k:dep=max(dep,clock+1e-10,float(Decimal(str(D[k-1]))+Decimal(str(F[k-1])))+1e-10)
   D[k]=float(dep);F[k]=float(end-dep)
  clock=D[k]+F[k];maxgain=max(maxgain,oldend-clock)
  if k%20==0:print('PROGRESS',k,'gain',oldend-clock,'maxgain',maxgain,'optimizations',count,'elapsed',time.monotonic()-st,flush=True)
 new={'path':p,'dep':D,'tof':F};q=check(x,new);w=np.array(D)-np.r_[0,(np.array(D)+F)[:-1]];valid=np.isfinite(q).all() and max(q)<=600 and sum(q>100)<=5 and min(w)>=0 and min(F)>=.01 and all(Decimal(str(D[i+1]))>=Decimal(str(D[i]))+Decimal(str(F[i])) for i in range(len(D)-1));print('DONE',clock,valid,max(q),sum(q>100),'maxgain',maxgain,'optimizations',count,flush=True)
 if valid and clock<s['dep'][-1]+s['tof'][-1]:Path(a.output).write_text(json.dumps({'solution':new,'official_validated':False,'independent_check':{'valid':True,'max_dv_m_s':float(max(q)),'exceptions':int(sum(q>100))}}))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('instance');ap.add_argument('seed');ap.add_argument('output');ap.add_argument('--lo',type=int,default=0);ap.add_argument('--hi',type=int,default=179);ap.add_argument('--step',type=float,default=1/64);ap.add_argument('--minflight',type=float,default=2);ap.add_argument('--limit',type=int,default=30);ap.add_argument('--seconds',type=float,default=30);a=ap.parse_args();run(np.loadtxt(a.instance,comments=('c','p')),json.load(open(a.seed))['solution'],a)
