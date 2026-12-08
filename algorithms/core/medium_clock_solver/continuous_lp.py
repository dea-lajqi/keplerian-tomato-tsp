import sys,json,time,math
from medium_deadline_dp import _transfer,_orbital_states,check,MU,DAY
import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from pathlib import Path
from decimal import Decimal, ROUND_CEILING
if len(sys.argv)!=4:raise SystemExit('Usage: python continuous_lp.py INSTANCE SEED NEW_OUTPUT')
if Path(sys.argv[3]).exists():raise SystemExit('Output exists; choose a new file')
X=np.loadtxt(sys.argv[1],comments=('c','p'));S=json.load(open(sys.argv[2]))['solution'];p=np.array(S['path']);n=len(p)-1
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
def evaluate(X,p,z,eps):
 n=len(p)-1;v=np.empty(n);g=np.empty((n,2))
 for k in range(n):
  d,a=z[2*k],z[2*k+1];x,y=X[p[k]],X[p[k+1]];v[k]=dv(x,y,d,a)
  g[k,0]=(dv(x,y,d+eps,a)-dv(x,y,d-eps,a))/(2*eps)
  g[k,1]=(dv(x,y,d,a+eps)-dv(x,y,d,a-eps))/(2*eps)
 return v,g
z=np.empty(n*2);z[::2]=S['dep'];z[1::2]=np.array(S['dep'])+S['tof'];vv=check(X,S);caps=np.where(vv>100,600.,100.);c=np.zeros(n*2);c[-1]=1;# small preference for earlier arrivals
c[1::2]+=0.0005
best=z.copy();bestv=z[-1];trust=.025;start=time.monotonic();stall=0
for it in range(350):
 v,g=evaluate(X,p,z,2e-6)
 rows=[];cols=[];data=[];rhs=[]
 def row(a,b,aa,bb,r):
  k=len(rhs);rows.extend([k,k]);cols.extend([a,b]);data.extend([aa,bb]);rhs.append(r)
 for k in range(n):
  # Normalize gradient rows for numerical conditioning.
  sc=max(1.,abs(g[k,0]),abs(g[k,1]));row(2*k,2*k+1,g[k,0]/sc,g[k,1]/sc,(caps[k]-.001-v[k])/sc)
  row(2*k,2*k+1,1.,-1.,z[2*k+1]-z[2*k]-.01000001)
  if k+1<n:row(2*k+1,2*k+2,1.,-1.,z[2*k+2]-z[2*k+1]-1e-9)
 A=coo_matrix((data,(rows,cols)),shape=(len(rhs),len(z))).tocsr();bounds=[(max(-trust,-z[k]+(1e-9 if k==0 else 0)),trust) for k in range(len(z))]
 r=linprog(c,A_ub=A,b_ub=rhs,bounds=bounds,method='highs')
 if not r.success:trust*=.5;stall+=1
 else:
  dz=r.x;accepted=False
  for alpha in (1.,.5,.25,.125,.0625,.03125,.015625):
   q=z+alpha*dz;val,_=evaluate(X,p,q,2e-6)
   if np.all(val<=caps-1e-6) and np.min(q[1::2]-q[::2])>=.01 and np.min(q[2::2]-q[1:-1:2])>=-1e-10 and q[0]>=0 and c@(q-z)<-1e-10:
    z=q;accepted=True;stall=0;trust=min(.1,trust*1.2 if alpha>=.5 else trust*.8);break
  if not accepted:trust*=.5;stall+=1
 if z[-1]<bestv-1e-7:
  best=z.copy();bestv=z[-1]
 if it%10==0:print(it,'finish',z[-1],'best',bestv,'trust',trust,'elapsed',round(time.monotonic()-start,1),flush=True)
 if trust<1e-7 or stall>=12 or time.monotonic()-start>45:break
# Convert to decimal-consistent chronology by using microsecond-scale positive guards.
D=lambda f:Decimal(str(float(f))); prev=Decimal(0);dd=[];ff=[]
for k in range(n):
 de=max(D(best[2*k]),prev+Decimal('0.000000000001'));a=D(best[2*k+1]);tf=a-de;dd.append(float(de));ff.append(float(tf));prev=D(dd[-1])+D(ff[-1])
 # protect both float and decimal sum by small advance of next departure
s={'path':p.tolist(),'dep':dd,'tof':ff};v=check(X,s);valid=np.isfinite(v).all() and np.all(v<=caps) and min(ff)>=.01 and all(dd[i+1]>=dd[i]+ff[i] and D(dd[i+1])>=D(dd[i])+D(ff[i]) for i in range(n-1));print('FINAL',dd[-1]+ff[-1],valid,max(v),sum(v>100),flush=True)
if valid and dd[-1]+ff[-1]<S['dep'][-1]+S['tof'][-1]-1e-8:Path(sys.argv[3]).write_text(json.dumps({'solution':s,'independent_check':{'valid':bool(valid),'max_dv_m_s':float(max(v)),'exceptions':int(sum(v>100)),'official_validated':False}}))
