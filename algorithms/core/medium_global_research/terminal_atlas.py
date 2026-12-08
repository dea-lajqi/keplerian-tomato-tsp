"""Terminal-shell atlas, with backwards grid dominance and diverse subset beam.
The finite grid and beam are heuristic. ESA replay is required.
"""
import argparse,json,math,time
from decimal import Decimal
import numpy as np
from numba import njit,prange,set_num_threads
from medium_deadline_dp import _orbital_states,_transfer,check
@njit(cache=True,parallel=True)
def atlas(st,h,maxflight,normal,exception):
    n,T,_=st.shape;aa=np.full((n,n,T),-1,np.int32);dd=np.full_like(aa,-1);minflight=math.ceil(.01/h)
    for ij in prange(n*n):
        i=ij//n;j=ij%n
        if i==j or j==0:continue
        cap=exception if i==0 else normal;best=T;de=-1
        for d in range(T-1,-1,-1):
            for a in range(d+minflight,min(T,d+maxflight+1,best)):
                v,_,_,_=_transfer(st[i,d],st[j,a],(a-d)*h*86400,20,cap)
                if v<=cap:best=a;de=d;break
            if de>=0:aa[i,j,d]=best;dd[i,j,d]=de
    return dd,aa

def main(args):
    x=np.loadtxt(args.instance,comments=('c','p'));s=json.load(open(args.seed))['solution'];p=s['path'];D=s['dep'];F=s['tof'];v=check(x,s);ar=np.r_[0,np.array(D)+F];l=160;n=len(p)-l;nodes=p[l:];assert n==21;origin=ar[l];end=ar[-1];h=args.step;T=int((end-origin)/h)+1;st=_orbital_states(np,x[nodes,None,:],origin+np.arange(T)[None,:]*h);t0=time.monotonic();set_num_threads(args.threads);dd,aa=atlas(st,h,math.ceil(1.5/h),99.98,599.98);print('ATLAS',T,'profiles',np.sum(aa>=0),'elapsed',time.monotonic()-t0,flush=True)
    anchors={};index={u:i for i,u in enumerate(nodes)}
    for fn in [args.seed]+args.anchor:
        z=json.load(open(fn))['solution'];q=check(x,z)
        for i,j,d,f,c in zip(z['path'],z['path'][1:],z['dep'],z['tof'],q):
            if i not in index or j not in index or d<origin or d+f>end or not np.isfinite(c) or c>(600 if i==nodes[0] else 100):continue
            anchors.setdefault((index[i],index[j]),[]).append((d,d+f,f))
    front={(1,0):(origin,())};full=(1<<n)-1
    for depth in range(1,n):
        nxt={}
        for (mask,u),(clock,rows) in front.items():
            rem=full^mask;tick=max(0,math.ceil((clock-origin+1e-10)/h))
            while rem:
                bit=rem&-rem;rem^=bit;j=bit.bit_length()-1;best=None
                for d,a,f in anchors.get((u,j),()):
                    if d>=clock and (best is None or a<best[1]):best=d,a,f
                if tick<T and aa[u,j,tick]>=0:
                    d=origin+int(dd[u,j,tick])*h;a=origin+int(aa[u,j,tick])*h
                    if best is None or a<best[1]:best=d,a,a-d
                if best is None:continue
                d,a,f=best;k=mask|bit,j
                if a<nxt.get(k,(math.inf,()))[0]:nxt[k]=(a,rows+((nodes[j],d,a,f),))
        bm=(1<<(depth+1))-1;bk=bm,depth;br=tuple((p[k+1],D[k],D[k]+F[k],F[k]) for k in range(l,l+depth))
        if ar[l+depth]<nxt.get(bk,(math.inf,()))[0]:nxt[bk]=(ar[l+depth],br)
        ranked=sorted(nxt.items(),key=lambda z:z[1][0]);chosen={};seen=set()
        for k,val in ranked:
            if k[0] not in seen:chosen[k]=val;seen.add(k[0])
            if len(chosen)>=args.width//2:break
        for k,val in ranked:
            if len(chosen)>=args.width:break
            chosen[k]=val
        chosen[bk]=nxt[bk];front=chosen
        print('DEPTH',depth,'labels',len(nxt),'beam',len(front),'earliest',ranked[0][1][0],'baseline',ar[l+depth], 'elapsed',round(time.monotonic()-t0,2),flush=True)
    a,rows=min(front.values(),key=lambda z:z[0]);print('FINISH',a,'gain',end-a,flush=True)
    if a>=end-1e-9:return
    new={'path':p[:l+1]+[r[0] for r in rows],'dep':D[:l]+[r[1] for r in rows],'tof':F[:l]+[r[3] for r in rows]};q=check(x,new);dec=lambda a:Decimal(str(a));d=new['dep'];f=new['tof'];ok=np.isfinite(q).all() and max(q)<=600 and sum(q>100)<=5 and min(f)>=.01 and len(set(new['path']))==181 and all(d[k+1]>=d[k]+f[k] and dec(d[k+1])>=dec(d[k])+dec(f[k]) for k in range(179));print('CHECK',ok,max(q),sum(q>100),flush=True)
    if ok:
        with open(args.output,'x') as f:json.dump({'solution':new,'official_validated':False},f)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('instance');a.add_argument('seed');a.add_argument('output');a.add_argument('--step',type=float,default=1/256);a.add_argument('--width',type=int,default=5000);a.add_argument('--threads',type=int,default=4);a.add_argument('--anchor',action='append',default=[]);main(a.parse_args())
