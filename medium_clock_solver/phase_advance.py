import sys,json,time,math
from medium_deadline_dp import _transfer,_orbital_states,check,MU,DAY
import numpy as np
from numba import njit
from scipy.optimize import minimize
from pathlib import Path
from decimal import Decimal
# reuse scalar ephemeris, not the LP loop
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
 if a-d<.0099:return 1e6
 q,_,_,_= _transfer(state(x,d),state(y,a),(a-d)*DAY,20,1e7)
 return q if math.isfinite(q) else 1e6
@njit(cache=True)
def grid(states,i,j,lo,hi,step,cap,maxf):
 for a in range(lo+math.ceil(.01/step),hi+1):
  for d in range(max(lo,a-maxf),a-math.ceil(.01/step)+1):
   v,_,_,_=_transfer(states[i,d],states[j,a],(a-d)*step*DAY,20,cap)
   if v<=cap:return d,a
 return -1,-1
if len(sys.argv)!=5:raise SystemExit('Usage: python phase_advance.py INSTANCE SEED STEP NEW_OUTPUT')
if Path(sys.argv[4]).exists():raise SystemExit('Output exists; choose a new file')
X=np.loadtxt(sys.argv[1],comments=('c','p'));seed=json.load(open(sys.argv[2]))['solution'];p=seed['path'];D=seed['dep'];F=seed['tof'];v=check(X,seed);step=float(sys.argv[3]);n=int(math.ceil(157/step))+1;states=_orbital_states(np,X[:,None,:],np.arange(n)[None,:]*step);t0=time.monotonic();dd=[];ff=[];clock=0;maxf=int(6/step)
for k,(i,j) in enumerate(zip(p,p[1:])):
 cap=600. if v[k]>100 else 100.;end=D[k]+F[k];lo=math.ceil(clock/step-1e-10);hi=math.floor(end/step+1e-10);best=(D[k],end)
 # leave a minute numerical margin for official replay
 low=clock+1e-10 if k else 0.
 # get earlier grid branch
 a,b=grid(states,i,j,lo,hi,step,cap-.01,maxf)
 if a>=0 and b*step<best[1]:best=(a*step,b*step)
 # optimize earliest arrival from seed or earliest discovered grid event
 def fun(z):return z[1]
 def c1(z):return (cap-.005-dv(X[i],X[j],z[0],z[1]))/100.
 def c2(z):return z[1]-z[0]-.0100001
 opts=[best,(D[k],end)]
 for de,ar in opts:
  if de<low-1e-9:continue
  # local box limits retain branch
  lower=max(low,de-.15);upper=min(end-.01,de+.15)
  if lower>upper:continue
  r=minimize(fun,[max(de,lower),ar],jac=lambda z:np.array([0.,1.]),bounds=[(lower,upper),(max(low+.0100001,ar-.15),min(end,ar+.02))],constraints=[{'type':'ineq','fun':c1},{'type':'ineq','fun':c2}],method='SLSQP',options={'maxiter':35,'ftol':1e-11})
  z=r.x
  if z[0]>=low-1e-12 and z[1]-z[0]>=.01000001 and dv(X[i],X[j],z[0],z[1])<=cap-.00001 and z[1]<best[1]-1e-9:best=tuple(z)
 de,ar=best
 if de<clock-1e-10:print('FAIL',k,clock,de,flush=True);break
 # preserve exact seed float values for unchanged transfers
 if de==D[k] and ar==end:tof=F[k]
 else:de=max(de,clock+1e-11);tof=ar-de
 if dd:
  last=Decimal(str(dd[-1]))+Decimal(str(ff[-1]));
  if Decimal(str(float(de)))<last or de<clock:
   de=max(float(last)+1e-11,clock+1e-11);tof=ar-de
 dd.append(float(de));ff.append(float(tof));clock=dd[-1]+ff[-1]
 if k%10==0 or k>=175:print(k,clock,'advance',end-clock,'elapsed',round(time.monotonic()-t0,2),flush=True)
if len(dd)==180:
 s={'path':p,'dep':dd,'tof':ff};v=check(X,s);dec=lambda a:Decimal(str(a));ok=np.isfinite(v).all() and max(v)<=600 and sum(v>100)<=5 and min(ff)>=.01 and all(dd[i+1]>=dd[i]+ff[i] and dec(dd[i+1])>=dec(dd[i])+dec(ff[i]) for i in range(179));print('FINISH',clock,ok,max(v),sum(v>100),flush=True)
 if ok:Path(sys.argv[4]).write_text(json.dumps({'solution':s,'independent_check':{'valid':bool(ok),'max_dv_m_s':float(max(v)),'exceptions':int(sum(v>100)),'official_validated':False}}))
