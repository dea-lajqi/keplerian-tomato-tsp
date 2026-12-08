"""Unrestricted terminal high/low joint search with time-dependent profiles and MST ranking."""
import argparse,json,math,time,heapq,bisect
from pathlib import Path
from decimal import Decimal
from collections import defaultdict
from functools import lru_cache
import numpy as np
from numba import njit,prange,set_num_threads
from medium_deadline_dp import _orbital_states,_transfer,check,MU
from phase_lock import audit
@njit(cache=True,parallel=True)
def build(st,h,capmat,maxflight):
 n,T,_=st.shape; aa=np.full((n,n,T),-1,np.int32);dd=np.full_like(aa,-1);mf=math.ceil(.010000001/h);calls=np.zeros(n*n,np.int64)
 for ij in prange(n*n):
  i=ij//n;j=ij%n;cap=capmat[i,j]
  if cap<=0:continue
  best=T;de=-1
  for d in range(T-1,-1,-1):
   for a in range(d+mf,min(T,d+maxflight+1,best)):
    calls[ij]+=1;v,_,_,_=_transfer(st[i,d],st[j,a],(a-d)*h*86400,20,cap)
    if v<=cap:best=a;de=d;break
   if de>=0:aa[i,j,d]=best;dd[i,j,d]=de
 return dd,aa,calls.sum()
@njit(cache=True)
def mst(mask,w):
 n=w.shape[0];nodes=np.empty(n,np.int32);k=0
 for i in range(n):
  if mask & (1<<i):nodes[k]=i;k+=1
 if k<=1:return 0.
 best=np.full(k,1e6);used=np.zeros(k,np.bool_);best[0]=0.;tot=0.
 for _ in range(k):
  ix=-1;v=1e7
  for j in range(k):
   if not used[j] and best[j]<v:ix=j;v=best[j]
  if ix<0:return 1e6
  used[ix]=True;tot+=v
  for j in range(k):
   if not used[j] and w[nodes[ix],nodes[j]]<best[j]:best[j]=w[nodes[ix],nodes[j]]
 return tot

def main(a):
 x=np.loadtxt(a.instance,comments=('c','p'));s=json.load(open(a.seed))['solution'];p=s['path'];D=s['dep'];F=s['tof'];A=np.r_[0,np.array(D)+F];old=A[-1];lo=a.lo;split=161;nodes=p[lo:];H=split-lo;N=len(nodes);ix={j:k for k,j in enumerate(nodes)};origin=float(A[lo]);end=old;set_num_threads(a.threads);t0=time.monotonic();caps=np.zeros((N,N));u,e,i,r=x[:,:4].T;hv=np.sqrt(MU*u*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));g=np.linalg.norm(hv[:,None]-hv[None,:],axis=-1)/np.maximum.outer(u*(1+e),u*(1+e));
 for i in range(N):
  for j in range(1,N):
   if i!=j and not(i>=H and j<H):
    cap=600. if i<H<=j else 100.
    if g[nodes[i],nodes[j]]<=cap:caps[i,j]=cap-.015
 h=a.step;T=int((end-origin)/h)+1;st=_orbital_states(np,x[nodes,None,:],origin+np.arange(T)[None,:]*h)
 hc=caps.copy();hc[H:,:]=0;hc[:,H:]=0;print('START HIGH',H,T,np.count_nonzero(hc),flush=True);dh,ah,n=build(st,h,hc,int(6/h));print('HIGH ATLAS',n,'seconds',time.monotonic()-t0,flush=True)
 h2=a.low_step;origin2=max(origin,end-a.low_span);T2=int((end-origin2)/h2)+1;st2=_orbital_states(np,x[nodes,None,:],origin2+np.arange(T2)[None,:]*h2);lc=caps.copy();lc[:,:H]=0;dl,al,m=build(st2,h2,lc,int(1.5/h2));print('LOW ATLAS',m,'seconds',time.monotonic()-t0,flush=True)
 anchors=defaultdict(list)
 for fn in [a.seed]+a.anchor:
  z=json.load(open(fn))['solution'];q=check(x,z)
  for i,j,d,f,c in zip(z['path'],z['path'][1:],z['dep'],z['tof'],q):
   if i in ix and j in ix and caps[ix[i],ix[j]]>0 and c<=caps[ix[i],ix[j]]+.01500001 and d>=origin-1e-9 and d+f<=end+1e-9:anchors[ix[i],ix[j]].append((d,d+f,f))
 def query(i,j,t):
  best=None
  for d,b,f in anchors[i,j]:
   if d>=t and (best is None or b<best[1]):best=d,b,f
  if j<H:O,h0,dd,aa,TT=origin,h,dh,ah,T
  else:O,h0,dd,aa,TT=origin2,h2,dl,al,T2
  tick=max(0,math.ceil((t+1e-10-O)/h0))
  if tick<TT and aa[i,j,tick]>=0:
   d=O+int(dd[i,j,tick])*h0;b=O+int(aa[i,j,tick])*h0
   if best is None or b<best[1]:best=d,b,b-d
  return best
 w=np.full((N,N),1e6)
 for i in range(N):
  for j in range(N):
   if caps[i,j]==0:continue
   dd,aa,h0=(dh,ah,h) if j<H else (dl,al,h2);valid=aa[i,j]>=0
   if valid.any():w[i,j]=np.min(aa[i,j,valid]-dd[i,j,valid])*h0
   for d,b,f in anchors[i,j]:w[i,j]=min(w[i,j],f)
 wh=np.minimum(w[:H,:H],w[:H,:H].T);wl=np.minimum(w[H:,H:],w[H:,H:].T);full=(1<<H)-1;lfull=(1<<(N-H))-1
 @lru_cache(maxsize=300000)
 def msth(mask):return mst(mask,wh)
 @lru_cache(maxsize=300000)
 def mstl(mask):return mst(mask,wl)
 def bits(m):
  while m:
   b=m&-m;m-=b;yield b.bit_length()-1
 def rankh(k,z):
  mask,u=k;rem=full^mask
  return z[0]+a.weight*(msth(rem|1<<u)+min(w[j,H:].min() for j in bits(rem|1<<u)))
 def choose(nxt,width,rank,bk):
  if len(nxt)<=width:return nxt
  order=heapq.nsmallest(width*2,nxt.items(),key=lambda kv:rank(*kv));out={};masks=set()
  for k,z in order:
   if k[0] not in masks:out[k]=z;masks.add(k[0])
   if len(out)>=width//3:break
  for k,z in order:
   if len(out)>=width:break
   out[k]=z
  if bk in nxt:out[bk]=nxt[bk]
  return out
 front={(1,0):(origin,())};labels=0
 for dep in range(1,H):
  nxt={}
  for (mask,u),(clock,rs) in front.items():
   for j in bits(full^mask):
    if caps[u,j]==0:continue
    ev=query(u,j,clock)
    if ev is None:continue
    d,b,f=ev;k=mask|1<<j,j
    if b<nxt.get(k,(math.inf,()))[0]:nxt[k]=(b,rs+((j,d,f),))
  bk=(1<<(dep+1))-1,dep;br=tuple((j,D[lo+j-1],F[lo+j-1]) for j in range(1,dep+1))
  if A[lo+dep]<nxt.get(bk,(math.inf,()))[0]:nxt[bk]=(float(A[lo+dep]),br)
  labels+=len(nxt);front=choose(nxt,a.width,rankh,bk);print('HIGH',dep,len(nxt),len(front),min(z[0] for z in front.values()),'seed',A[lo+dep], 'elapsed',round(time.monotonic()-t0,2),flush=True)
 print('HIGH ENDPOINTS',[(nodes[u],z[0]) for (_,u),z in sorted(front.items(),key=lambda kv:kv[1][0])],flush=True)
 low={}
 for (_,u),(clock,rs) in front.items():
  for j in range(H,N):
   ev=query(u,j,clock)
   if ev is None:continue
   d,b,f=ev;k=1<<(j-H),j
   if b<low.get(k,(math.inf,()))[0]:low[k]=(b,rs+((j,d,f),))
 def rankl(k,z):
  mask,u=k;return z[0]+a.weight*mstl((lfull^mask)|1<<(u-H))
 for dep in range(1,N-H):
  nxt={}
  for (mask,u),(clock,rs) in low.items():
   for j0 in bits(lfull^mask):
    j=j0+H;ev=query(u,j,clock)
    if ev is None:continue
    d,b,f=ev;k=mask|1<<j0,j
    if b<nxt.get(k,(math.inf,()))[0]:nxt[k]=(b,rs+((j,d,f),))
  j=H+dep;bk=(1<<(dep+1))-1,j;br=tuple((k,D[lo+k-1],F[lo+k-1]) for k in range(1,j+1))
  if A[lo+j]<nxt.get(bk,(math.inf,()))[0]:nxt[bk]=(float(A[lo+j]),br)
  labels+=len(nxt);low=choose(nxt,a.low_width,rankl,bk);print('LOW',dep,len(nxt),len(low),min(z[0] for z in low.values()),'seed',A[lo+j], 'elapsed',round(time.monotonic()-t0,2),flush=True)
 best,rs=min(low.values(),key=lambda z:z[0]);new={'path':p[:lo+1]+[nodes[j] for j,d,f in rs],'dep':D[:lo]+[d for j,d,f in rs],'tof':F[:lo]+[f for j,d,f in rs]}
 for k in range(1,len(new['dep'])):
  d=new['dep'];f=new['tof'];exact=Decimal(str(d[k-1]))+Decimal(str(f[k-1]));oldend=d[k]+f[k]
  if d[k]<d[k-1]+f[k-1] or Decimal(str(d[k]))<exact:d[k]=max(d[k-1]+f[k-1],float(exact))+1e-10;f[k]=oldend-d[k]
 q=audit(x,new);print('DONE',best,'gain',old-best,'labels',labels,'evals',n+m,q,flush=True);Path(a.out).write_text(json.dumps({'solution':new,'official_validated':False,'independent_check':q,'labels':labels},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--instance',default='medium.kttsp');p.add_argument('--seed',default='seed.json');p.add_argument('--anchor',action='append',default=[]);p.add_argument('--lo',type=int,default=138);p.add_argument('--step',type=float,default=1/32);p.add_argument('--low-step',type=float,default=1/128);p.add_argument('--low-span',type=float,default=8);p.add_argument('--width',type=int,default=1800);p.add_argument('--low-width',type=int,default=3000);p.add_argument('--weight',type=float,default=1);p.add_argument('--threads',type=int,default=4);p.add_argument('--out',default='joint_terminal_candidate.json');main(p.parse_args())
