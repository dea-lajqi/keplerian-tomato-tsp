import sys;import medium_deadline_dp as m
import numpy as np,json,math
from scipy.optimize import minimize
from numba import njit
E=np.loadtxt('easy.kttsp',skiprows=5)
@njit(cache=True)
def st(e,t):
 a,ec,inc,node,peri,M=e;M=(M+math.sqrt(m.MU/a**3)*t*86400)%(2*math.pi);x=M
 for k in range(6): x-=(x-ec*math.sin(x)-M)/(1-ec*math.cos(x))
 c,s=math.cos(x),math.sin(x);cp,sp,ci,si,co,so=math.cos(peri),math.sin(peri),math.cos(inc),math.sin(inc),math.cos(node),math.sin(node)
 p=np.array([co*cp-so*sp*ci,so*cp+co*sp*ci,sp*si]);q=np.array([-co*sp-so*cp*ci,-so*sp+co*cp*ci,cp*si]);beta=math.sqrt(1-ec*ec);v=math.sqrt(m.MU/a)/(1-ec*c)
 out=np.empty(6);out[:3]=a*((c-ec)*p+beta*s*q);out[3:]=v*(-s*p+beta*c*q);return out
@njit(cache=True)
def cost(i,j,d,a):
 if a-d<.001:return 1e6
 v=m._transfer(st(E[i],d),st(E[j],a),(a-d)*86400,20,1e9)[0]
 return v if np.isfinite(v) else 1e6
@njit(cache=True)
def scan(i,j,lo,hi,alo,ahi,step):
 ds=np.arange(lo,hi+step/2,step);ars=np.arange(alo,ahi+step/2,step);r=np.empty((len(ds),len(ars)))
 for k in range(len(ds)):
  for l in range(len(ars)):r[k,l]=cost(i,j,ds[k],ars[l])
 return ds,ars,r
if __name__=='__main__':
 print('warm',cost(24,6,83.219711781,88.130808445),flush=True)
 for lo,hi,alo,ahi in [(82.5,83.6,87.5,88.5),(83.12,85.,88.5,89.8)]:
  ds,ars,v=scan(24,6,lo,hi,alo,ahi,.01); flat=np.argsort(v.ravel())[:60]; seen=[]
  for k,l in zip(*np.unravel_index(flat,v.shape)):
   res=minimize(lambda x:cost(24,6,*x),[ds[k],ars[l]],method='Nelder-Mead',options={'xatol':1e-10,'fatol':1e-8,'maxiter':200})
   if not any(np.linalg.norm(res.x-x)<.001 for x in seen): seen.append(res.x);print('MIN',res.x,res.fun,flush=True)
