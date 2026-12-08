"""Exact fixed-order earliest-arrival search over synchronized orbital aliases.
Each leg samples incumbent endpoint phases (plus optional small independent phase offsets).
No official validation; all candidate epochs replayed independently.
"""
import argparse,json,math,time
from decimal import Decimal
from pathlib import Path
import numpy as np
from numba import njit
from medium_deadline_dp import _transfer,check,MU,DAY
from adaptive_minima import state
@njit(cache=True)
def oracle(x,y,d0,a0,release,deadline,cap,span,step,slack):
 P=2*math.pi*math.sqrt(x[0]**3/MU)/DAY;Q=2*math.pi*math.sqrt(y[0]**3/MU)/DAY
 best=deadline;bd=-1.;bv=1e6;calls=0
 for u in range(-span,span+1):
  dphase=d0+u*step;ss=state(x,dphase)
  for v in range(-span,span+1):
   aphase=a0+v*step;tt=state(y,aphase)
   for kd in range(math.ceil((release-dphase)/P),math.floor((min(best-.01,release+slack)-dphase)/P)+1):
    d=dphase+kd*P
    for ka in range(math.ceil((d+.01000001-aphase)/Q),math.floor((min(best-1e-12,d+8)-aphase)/Q)+1):
     a=aphase+ka*Q;calls+=1
     c,_,_,_=_transfer(ss,tt,(a-d)*DAY,20,cap)
     if c<=cap-.0005 and a<best:best=a;bd=d;bv=c
 return bd,best,bv,calls

def solve(x,s,span,step,slack,verbose=True):
 p=s['path'];D=s['dep'];F=s['tof'];v=check(x,s);clock=0.;ds=[];fs=[];calls=0
 for k,(i,j) in enumerate(zip(p,p[1:])):
  d0=D[k];a0=d0+F[k];cap=600. if v[k]>100 else 100.
  d,a,c,n=oracle(x[i],x[j],d0,a0,clock+1e-10,a0+1e-8,cap,span,step,slack);calls+=n
  if d<0 or a>=a0-1e-10:d,a=d0,a0;tof=F[k]
  else:tof=a-d
  if d<clock or (k and Decimal(str(d))<Decimal(str(ds[-1]))+Decimal(str(fs[-1]))):raise ValueError('chronology')
  ds.append(float(d));fs.append(float(tof));clock=d+tof
  if verbose and (a0-clock>.00001 or k%20==0):print('LEG',k,i,j,'arrival',clock,'advance',a0-clock,'calls',calls,flush=True)
 return {'path':p,'dep':ds,'tof':fs},calls

def audit(x,s):
 q=check(x,s);d=s['dep'];f=s['tof'];p=s['path'];w=[d[k+1]-d[k]-f[k] for k in range(len(d)-1)];exact=[Decimal(str(d[k+1]))-Decimal(str(d[k]))-Decimal(str(f[k])) for k in range(len(d)-1)]
 return dict(finish_days=d[-1]+f[-1],visited=len(set(p)),max_dv_m_s=float(max(q)),exceptions=int(sum(q>100)),negative_waits_float=sum(d[k+1]<d[k]+f[k] for k in range(len(d)-1)),negative_waits_decimal=sum(z<0 for z in exact),min_flight=min(f),valid=bool(sorted(p)==list(range(len(x))) and np.isfinite(q).all() and max(q)<=600 and sum(q>100)<=5 and min(d)>=0 and min(f)>=.01 and max(np.array(d)+f)<=500 and all(d[k+1]>=d[k]+f[k] for k in range(len(d)-1)) and min(exact)>=0))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--instance',default='medium.kttsp');a.add_argument('--seed',default='seed.json');a.add_argument('--out',default='alias_candidate.json');a.add_argument('--span',type=int,default=0);a.add_argument('--step',type=float,default=.002);a.add_argument('--slack',type=float,default=30);a.add_argument('--passes',type=int,default=1);a=a.parse_args();x=np.loadtxt(a.instance,comments=('c','p'));s=json.load(open(a.seed))['solution'];print('BASE',audit(x,s),flush=True)
 for k in range(a.passes):
  s,n=solve(x,s,a.span,a.step,a.slack);q=audit(x,s);print('PASS',k,n,q,flush=True)
  if q['valid']:Path(a.out).write_text(json.dumps({'solution':s,'independent_check':q,'official_validated':False}))
