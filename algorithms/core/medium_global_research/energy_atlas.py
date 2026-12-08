"""Lambert energy-coordinate feasibility atlas (phase samples, all integer aliases).
For elliptic transfers, evaluate impulse cost as a function of Izzo x before TOF.
Golden search and bisection find a sampled feasible interval, then revolution
aliases are screened by its TOF range. Every retained row is Lambert-replayed.
This is heuristic coverage, not an interval-arithmetic exclusion certificate.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
from numba import njit,prange,set_num_threads
from medium_deadline_dp import _transfer,_impulses,_time_of_flight,_derivatives,MU,DAY
from adaptive_minima import state
@njit(cache=True)
def cost(x,z):
 return _impulses(x,z[0],z[1],z[2],z[3],z[4],z[5],z[6],z[7],z[8],z[9],z[10],z[11])
@njit(cache=True)
def interval(z,cap):
 # Elliptic x only; sufficient for all high normal transfers by escape speed.
 l=-.999999;r=.999999;gr=.6180339887498949;a=r-gr*(r-l);b=l+gr*(r-l);fa=cost(a,z);fb=cost(b,z)
 for _ in range(29):
  if fa<fb:r=b;b=a;fb=fa;a=r-gr*(r-l);fa=cost(a,z)
  else:l=a;a=b;fa=fb;b=l+gr*(r-l);fb=cost(b,z)
 x=(l+r)*.5;v=cost(x,z)
 if v>cap:return 1.,-1.
 l=-.999999;r=x
 if cost(l,z)<=cap:lo=l
 else:
  for _ in range(25):
   m=(l+r)*.5
   if cost(m,z)<=cap:r=m
   else:l=m
  lo=r
 l=x;r=.999999
 if cost(r,z)<=cap:hi=r
 else:
  for _ in range(25):
   m=(l+r)*.5
   if cost(m,z)<=cap:l=m
   else:r=m
  hi=l
 return lo,hi
@njit(cache=True)
def coords(s,t,cap):
 r1=np.linalg.norm(s[:3]);r2=np.linalg.norm(t[:3]);c=np.linalg.norm(s[:3]-t[:3]);u=s[:3]/r1;v=t[:3]/r2;h=np.cross(u,v);n=np.linalg.norm(h)
 if n<1e-12 or c<1e-6:return np.empty(0),0.
 h/=n;w1=np.dot(s[3:],h);w2=np.dot(t[3:],h)
 if abs(w1)+abs(w2)>cap:return np.empty(0),0.
 p1=np.dot(s[3:],np.cross(h,u));p2=np.dot(t[3:],np.cross(h,v));sign=1. if p1+p2>0 else -1.
 if sign*p1< -cap or sign*p2< -cap:return np.empty(0),0.
 S=.5*(r1+r2+c);lam=sign*math.sqrt(max(0.,1-c/S));rho=(r1-r2)/c;sig=math.sqrt(max(0.,1-rho*rho));gamma=math.sqrt(.5*MU*S);scale=math.sqrt(S**3/(2*MU))/DAY
 return np.array([lam,gamma,rho,sig,r1,r2,np.dot(s[3:],u),sign*p1,w1,np.dot(t[3:],v),sign*p2,w2]),scale
@njit(cache=True)
def min_tof(l,r,lam,rev):
 a=_time_of_flight(l,lam,rev);b=_time_of_flight(r,lam,rev)
 if rev==0:return min(a,b),max(a,b)
 dl=_derivatives(l,lam,a)[0];dr=_derivatives(r,lam,b)[0]
 if dl>=0:return a,max(a,b)
 if dr<=0:return b,max(a,b)
 x=l;y=r
 for _ in range(22):
  m=(x+y)*.5;dt=_derivatives(m,lam,_time_of_flight(m,lam,rev))[0]
  if dt<0:x=m
  else:y=m
 return _time_of_flight((x+y)*.5,lam,rev),max(a,b)
@njit(cache=True)
def pair(x,y,phase_n,lo,hi,binw,cap,maxflight):
 P=2*math.pi*math.sqrt(x[0]**3/MU)/DAY;Q=2*math.pi*math.sqrt(y[0]**3/MU)/DAY
 # Uniform mean anomaly phases plus a staggered half-cell pass selected externally.
 st1=np.empty((phase_n,6));st2=np.empty((phase_n,6))
 for k in range(phase_n):st1[k]=state(x,k*P/phase_n);st2[k]=state(y,k*Q/phase_n)
 N=math.ceil((hi-lo)/binw)+1;out=np.full((N,3),np.inf);ngeom=0;nfeas=0;aliases=0;replay=0
 for i in range(phase_n):
  s=st1[i];d0=i*P/phase_n
  for j in range(phase_n):
   t=st2[j];a0=j*Q/phase_n;z,scale=coords(s,t,cap)
   if not len(z):continue
   ngeom+=1;l,r=interval(z,cap-.025)
   if l>r:continue
   nfeas+=1
   for rev in range(min(20,int(maxflight/(math.pi*scale))+1)+1):
    mn,mx=min_tof(l,r,z[0],rev);mn=max(.01000001,mn*scale);mx=min(maxflight,mx*scale)
    if mx<mn:continue
    for kd in range(math.ceil((lo-d0)/P),math.floor((hi-d0)/P)+1):
     d=d0+kd*P;k=min(N-1,max(0,int((d-lo)/binw)))
     if d+mn>=out[k,1]:continue
     ka0=math.ceil((d+mn-a0)/Q-1e-10);ka1=math.floor((min(d+mx,hi,out[k,1]-1e-12)-a0)/Q+1e-10)
     for ka in range(ka0,ka1+1):
      a=a0+ka*Q;aliases+=1
      if a>=out[k,1]:continue
      c,_,_,_=_transfer(s,t,(a-d)*DAY,20,cap);replay+=1
      if c<=cap-.015:out[k,0]=d;out[k,1]=a;out[k,2]=c
 return out,ngeom,nfeas,aliases,replay
@njit(cache=True,parallel=True)
def batch(x,jobs,n,lo,hi,binw,cap,mf):
 B=math.ceil((hi-lo)/binw)+1;R=np.full((len(jobs),B,3),np.inf);S=np.zeros((len(jobs),4),np.int64)
 for k in prange(len(jobs)):
  i,j=jobs[k];r,a,b,c,d=pair(x[i],x[j],n,lo,hi,binw,cap,mf);R[k]=r;S[k,0]=a;S[k,1]=b;S[k,2]=c;S[k,3]=d
 return R,S

def main(a):
 x=np.loadtxt(a.instance,comments=('c','p'));s=json.load(open(a.seed))['solution'];p=s['path'];A=np.r_[0,np.array(s['dep'])+s['tof']];u,e,i,r=x[:,:4].T;hv=np.sqrt(MU*u*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));g=np.linalg.norm(hv[:,None]-hv[None,:],axis=-1)/np.maximum.outer(u*(1+e),u*(1+e));nodes=p[a.lo:a.hi+1];jobs=np.array([(i,j) for i in nodes for j in nodes if i!=j and g[i,j]<=a.cap]);lo=max(0,A[a.lo]-a.advance);hi=A[a.hi]+a.later;set_num_threads(a.threads);print('JOBS',len(jobs),'phase_n',a.phases,'window',lo,hi,flush=True);t0=time.monotonic();tot=np.zeros(4,np.int64);count=0
 with open(a.out,'x') as f:
  for k in range(0,len(jobs),a.batch):
   R,S=batch(x,jobs[k:k+a.batch],a.phases,lo,hi,a.bin,a.cap,a.maxflight);tot+=S.sum(axis=0)
   for (i,j),rr in zip(jobs[k:k+a.batch],R):
    ev=rr[np.isfinite(rr[:,2])].tolist();count+=len(ev);f.write(json.dumps({'i':int(i),'j':int(j),'events':ev})+'\n')
   f.flush();print('BATCH',min(k+a.batch,len(jobs)),'rows',count,'stats',tot.tolist(),'seconds',round(time.monotonic()-t0,2),flush=True)
 print('DONE',count,tot.tolist(),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--instance',default='medium.kttsp');p.add_argument('--seed',default='seed.json');p.add_argument('--lo',type=int,default=41);p.add_argument('--hi',type=int,default=69);p.add_argument('--advance',type=float,default=12);p.add_argument('--later',type=float,default=2);p.add_argument('--phases',type=int,default=96);p.add_argument('--bin',type=float,default=.02);p.add_argument('--cap',type=float,default=100);p.add_argument('--maxflight',type=float,default=8);p.add_argument('--threads',type=int,default=4);p.add_argument('--batch',type=int,default=12);p.add_argument('--out',default='energy_c1.jsonl');main(p.parse_args())
