"""Build finite phase atlas for all admissible terminal high/low and crossing pairs."""
import argparse,json,time,math
from pathlib import Path
import numpy as np
from numba import set_num_threads
from energy_atlas import batch
from medium_deadline_dp import MU

def main(a):
 x=np.loadtxt(a.instance,comments=('c','p'));s=json.load(open(a.seed))['solution'];p=s['path'];A=np.r_[0,np.array(s['dep'])+s['tof']];u,e,i,r=x[:,:4].T;hv=np.sqrt(MU*u*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));g=np.linalg.norm(hv[:,None]-hv[None,:],axis=-1)/np.maximum.outer(u*(1+e),u*(1+e));H=p[a.lo:161];L=p[161:];lo=A[a.lo];hi=A[-1];set_num_threads(a.threads);t0=time.monotonic();tot=np.zeros(4,np.int64);nr=0
 if a.kind=='high':jobs=[(i,j) for i in H for j in H if i!=j and g[i,j]<=100];cap=100.;binw=.012;mf=6.;ph=a.phases
 elif a.kind=='cross':jobs=[(i,j) for i in H for j in L if g[i,j]<=600];cap=600.;binw=.006;mf=2.;ph=a.phases;lo=max(lo,hi-9)
 else:jobs=[(i,j) for i in L for j in L if i!=j and g[i,j]<=100];cap=100.;binw=.002;mf=1.5;ph=a.phases;lo=max(lo,hi-8)
 print('START',a.kind,len(jobs),ph,lo,hi,flush=True)
 with open(a.out,'x') as f:
  for k in range(0,len(jobs),a.batch):
   R,S=batch(x,np.array(jobs[k:k+a.batch]),ph,lo,hi,binw,cap,mf);tot+=S.sum(axis=0)
   for (i,j),rr in zip(jobs[k:k+a.batch],R):
    rr=rr[np.isfinite(rr[:,2])];keep=[];end=math.inf
    for d,b,c in rr[::-1]:
     if b<end:keep.append((float(d),float(b),float(c)));end=b
    nr+=len(keep);f.write(json.dumps({'i':i,'j':j,'events':keep[::-1]})+'\n')
   f.flush();print('BATCH',min(len(jobs),k+a.batch),nr,tot.tolist(),round(time.monotonic()-t0,2),flush=True)
 print('DONE',a.kind,nr,tot.tolist(),time.monotonic()-t0,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--instance',default='medium.kttsp');p.add_argument('--seed',default='seed.json');p.add_argument('--lo',type=int,default=138);p.add_argument('--kind',choices=['high','cross','low'],required=True);p.add_argument('--phases',type=int,default=96);p.add_argument('--batch',type=int,default=20);p.add_argument('--threads',type=int,default=4);p.add_argument('--out',required=True);main(p.parse_args())
