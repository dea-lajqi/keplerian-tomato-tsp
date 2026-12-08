import math,time,json,argparse
from pathlib import Path
from decimal import Decimal
import numpy as np
from medium_deadline_dp import check,MU,bits
from window_lns import Oracle

def run(x,s,args):
 p=s['path'];D=s['dep'];F=s['tof'];ar=np.r_[0,np.array(D)+F];v=check(x,s);a,e,i,r=x[:,:4].T;h=np.sqrt(MU*a*(1-e*e))[:,None]*np.column_stack((np.sin(i)*np.sin(r),-np.sin(i)*np.cos(r),np.cos(i)));g=np.linalg.norm(h[:,None]-h[None,:],axis=-1)/np.maximum.outer(a*(1+e),a*(1+e));oracle=Oracle(x,s,v,args.step);st=time.monotonic();best=ar[-1]
 for n in args.sizes:
  if time.monotonic()-st>args.seconds:break
  l=len(p)-n;nodes=p[l:];full=(1<<n)-1;front={(1,0):(ar[l],())};done=True;due=best
  for depth in range(1,n):
   nxt={}
   for (mask,u),(clock,rows) in front.items():
    if time.monotonic()-st>args.seconds:done=False;break
    for j in bits(full^mask):
     if g[nodes[u],nodes[j]]>100:continue
     ev=oracle.get(nodes[u],nodes[j],clock,99.98,due)
     if ev is None:continue
     d,aa=ev;key=(mask|1<<j,j)
     if aa<nxt.get(key,(math.inf,()))[0]-1e-12:nxt[key]=(aa,rows+((nodes[u],nodes[j],d,aa),))
   if not done or not nxt:done=False;break
   # Diverse earliest states at each depth, no fixed terminal target.
   if len(nxt)>args.width:
    ranked=sorted(nxt.items(),key=lambda z:z[1][0]);new={};seen=set()
    for k,val in ranked:
     if k[1] not in seen:new[k]=val;seen.add(k[1])
    for k,val in ranked:
     if len(new)>=args.width:break
     new[k]=val
    nxt=new
   front=nxt
  if not done:print('INCOMPLETE',n,depth,'labels',len(front),flush=True);continue
  aa,rows=min(front.values(),key=lambda z:z[0]);print('COMPLETE',n,aa,'gain',ar[-1]-aa,'calls',oracle.calls,flush=True)
  if aa>=best-1e-9:continue
  new={'path':p[:l]+[rows[0][0]]+[z[1] for z in rows],'dep':D[:l]+[z[2] for z in rows],'tof':F[:l]+[z[3]-z[2] for z in rows]};q=check(x,new);wait=np.array(new['dep'])-np.r_[0,(np.array(new['dep'])+new['tof'])[:-1]];dec=lambda z:Decimal(str(z));ok=np.isfinite(q).all() and max(q)<=600 and sum(q>100)<=5 and min(wait)>=0 and min(new['tof'])>=.01 and all(dec(new['dep'][k+1])>=dec(new['dep'][k])+dec(new['tof'][k]) for k in range(len(q)-1))
  if ok:best=aa;Path(args.output).write_text(json.dumps({'solution':new,'official_validated':False,'independent_check':{'valid':True,'max_dv_m_s':float(max(q)),'exceptions':int(sum(q>100))}}));print('SAVED',aa,flush=True)
 print('DONE',best,'elapsed',time.monotonic()-st,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('instance');ap.add_argument('seed');ap.add_argument('output');ap.add_argument('--step',type=float,default=1/128);ap.add_argument('--seconds',type=float,default=15);ap.add_argument('--width',type=int,default=250);ap.add_argument('--sizes',type=int,nargs='+',default=[5,7,9,12,15,20]);a=ap.parse_args();run(np.loadtxt(a.instance,comments=('c','p')),json.load(open(a.seed))['solution'],a)
